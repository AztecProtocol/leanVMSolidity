//! Deterministic `F192`-native Stage-1 Verifier MicroVM (`T_S1_MICROVM`) executing 100% of
//! `stage1_bin::verify_stage1(expected_s1_vk, pub_in, stage1_proof)` over `GF(2^64)` / `GF(2^192)`.
//!
//! Each RAM slot holds an `F192` (`[u64; 3]`); scalar `u64`s sit in lane 0 (`[v, 0, 0]`).
//! Register file: `E0..E3` (`F192`) + `R0..R3` (`u64`, with `R3 = LR`).
//! External tables called: `T_KECCAK_S2` (`KeccakIoE`), `T_F192_MUL`, `T_F192_MUL_EK`,
//! `T_CLMUL64`, `T_XOR64`, `T_SQ8`, and `P_FIXED_S2` ROM.

use std::collections::{BTreeMap, HashMap};

/// Fixed RAM capacity (`F192` = `[u64; 3]` slots). Power of two <= `1 << 16`.
pub const MICROVM_RAM_SIZE: usize = 8192;
pub const NUM_EREGS: usize = 4;
pub const NUM_RREGS: usize = 6;
pub const R_ZERO: u8 = 6;
pub const S1_MAIN_LOG_VARS: usize = 23;
pub const MAX_STAGE1_KECCAKS: usize = 1024;

// ---- Stage 1 GF(2^64) & GF(2^192) Reference Arithmetic ----

#[inline]
pub fn clmul64_u128(a: u64, b: u64) -> (u64, u64) {
    let mut lo = 0u64;
    let mut hi = 0u64;
    for i in 0..64 {
        if ((b >> i) & 1) != 0 {
            if i == 0 {
                lo ^= a;
            } else {
                lo ^= a << i;
                hi ^= a >> (64 - i);
            }
        }
    }
    (lo, hi)
}

#[inline]
pub fn f64_reduce(lo: u64, hi: u64) -> u64 {
    let hi_top = hi >> 60;
    let t = hi ^ hi_top ^ (hi_top >> 1);
    lo ^ t ^ (t << 1) ^ (t << 3) ^ (t << 4)
}

#[inline]
pub fn f64_mul(a: u64, b: u64) -> u64 {
    let (lo, hi) = clmul64_u128(a, b);
    f64_reduce(lo, hi)
}

pub fn f64_pow(mut base: u64, mut exp: u128) -> u64 {
    let mut acc = 1u64;
    while exp > 0 {
        if (exp & 1) == 1 {
            acc = f64_mul(acc, base);
        }
        base = f64_mul(base, base);
        exp >>= 1;
    }
    acc
}

pub fn f64_inv(a: u64) -> u64 {
    assert_ne!(a, 0);
    f64_pow(a, (1u128 << 64) - 2)
}

#[inline]
pub fn f192_add(a: [u64; 3], b: [u64; 3]) -> [u64; 3] {
    [a[0] ^ b[0], a[1] ^ b[1], a[2] ^ b[2]]
}

#[inline]
pub fn f192_mul(a: [u64; 3], b: [u64; 3]) -> [u64; 3] {
    let (l0, h0) = clmul64_u128(a[0], b[0]);
    let (l1, h1) = clmul64_u128(a[1], b[1]);
    let (l2, h2) = clmul64_u128(a[2], b[2]);
    let (l01, h01) = clmul64_u128(a[0] ^ a[1], b[0] ^ b[1]);
    let (l02, h02) = clmul64_u128(a[0] ^ a[2], b[0] ^ b[2]);
    let (l12, h12) = clmul64_u128(a[1] ^ a[2], b[1] ^ b[2]);

    let d0_l = l0;
    let d0_h = h0;
    let d1_l = l01 ^ l0 ^ l1;
    let d1_h = h01 ^ h0 ^ h1;
    let d2_l = l02 ^ l0 ^ l2 ^ l1;
    let d2_h = h02 ^ h0 ^ h2 ^ h1;
    let d3_l = l12 ^ l1 ^ l2;
    let d3_h = h12 ^ h1 ^ h2;
    let d4_l = l2;
    let d4_h = h2;

    [
        f64_reduce(d0_l ^ d3_l, d0_h ^ d3_h),
        f64_reduce(d1_l ^ d3_l ^ d4_l, d1_h ^ d3_h ^ d4_h),
        f64_reduce(d2_l ^ d4_l, d2_h ^ d4_h),
    ]
}

#[inline]
pub fn f192_mul_ek(a: [u64; 3], k: u64) -> [u64; 3] {
    [f64_mul(a[0], k), f64_mul(a[1], k), f64_mul(a[2], k)]
}

#[inline]
pub fn f192_sq(a: [u64; 3]) -> [u64; 3] {
    let s0 = f64_mul(a[0], a[0]);
    let s1 = f64_mul(a[1], a[1]);
    let s2 = f64_mul(a[2], a[2]);
    [s0, s2, s1 ^ s2]
}

// ---- MicroVM Instruction Set & Execution ----

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MicroOp {
    SetImmR { rd: u8, imm: u64 },
    AddImmR { rd: u8, rs1: u8, imm: u64 },
    IntAddR { rd: u8, rs1: u8, rs2: u8 },
    IntSubR { rd: u8, rs1: u8, rs2: u8, imm: u64 },
    /// Split `R[rs1] = lo + (1 << bits) * hi` (`lo < 1 << bits`).
    SplitBitsR { rd_lo: u8, rd_hi: u8, rs1: u8, bits: u8 },
    /// `R[rd] = (R[rs1] << shift) + R[rs2]` (`R[rs2] < 1 << shift`, `R[rs1] < 1 << (64 - shift)`).
    PackShiftR { rd: u8, rs1: u8, rs2: u8, shift: u8 },

    SetImmEK { ed: u8, val: u64 },
    MovE { ed: u8, es: u8 },
    MovER { ed: u8, rs: u8 },
    MovRE { rd: u8, es: u8, lane: u8 },
    InsertLaneE { ed: u8, rs: u8, lane: u8 },
    LoadE { ed: u8, rbase: u8, imm: u64 },
    StoreE { rbase: u8, es: u8, imm: u64 },
    LoadR { rd: u8, rbase: u8, imm: u64 },
    StoreR { rbase: u8, rs: u8, imm: u64 },

    PubInReadR { rd: u8, idx: u8 },
    ReadProofU64 { rd: u8 },
    ReadProofE { ed: u8 },

    Xor64R { rd: u8, rs1: u8, rs2: u8 },
    F192Add { ed: u8, es1: u8, es2: u8 },
    F192AddOne { ed: u8, es1: u8 },
    F192Mul { ed: u8, es1: u8, es2: u8 },
    F192MulEK { ed: u8, es1: u8, rs2: u8 },
    F192Sq { ed: u8, es1: u8 },
    F64MulR { rd: u8, rs1: u8, rs2: u8 },
    F64SqR { rd: u8, rs1: u8 },

    KeccakIoE { is_out: bool, perm_reg: u8, group: u8, rbase: u8, imm: u64 },
    KeccakPermStep { perm_reg: u8 },

    BranchEqR { rs1: u8, rs2: u8, target_pc: usize },
    BranchLtR { rs1: u8, rs2: u8, target_pc: usize },
    BranchEqE { es1: u8, es2: u8, target_pc: usize },
    Call { target_pc: usize },
    Ret,
    AssertEqR { rs1: u8, rs2: u8 },
    AssertLeR { rs1: u8, rs2: u8 },
    AssertEqE { es1: u8, es2: u8 },
    Fail,
    HaltOk,
}

#[derive(Clone, Debug)]
pub struct MicroProgram {
    pub ops: Vec<MicroOp>,
    pub rom_words: usize,
}

pub const MICROOP_COUNT: usize = 40;

/// Canonical `(opcode: 0..40, arg0: 0..7, arg1: 0..7, arg2: 0..7, imm: u64)` tuple for `T_ROM` / `T_S1_MICROVM`.
/// Grouped so `0..14` (grp 0..1) have NO external bus calls and `16..40` (grp 2..4) ALL push to `SEP_BUS1`.
#[inline]
pub fn encode_microop(op: &MicroOp) -> (u8, u8, u8, u8, u64) {
    match *op {
        // Group 0: no-bus
        MicroOp::SetImmR { rd, imm } => (0, rd, 0, 0, imm),
        MicroOp::SetImmEK { ed, val } => (1, ed, 0, 0, val),
        MicroOp::MovE { ed, es } => (2, ed, es, 0, 0),
        MicroOp::MovER { ed, rs } => (3, ed, rs, 0, 0),
        MicroOp::MovRE { rd, es, lane } => (4, rd, es, lane, 0),
        MicroOp::InsertLaneE { ed, rs, lane } => (5, ed, rs, lane, 0),
        MicroOp::AssertEqR { rs1, rs2 } => (6, 0, rs1, rs2, 0),
        MicroOp::AssertEqE { es1, es2 } => (7, 0, es1, es2, 0),
        // Group 1: no-bus (14, 15 unused)
        MicroOp::BranchEqR { rs1, rs2, target_pc } => (8, 0, rs1, rs2, target_pc as u64),
        MicroOp::BranchEqE { es1, es2, target_pc } => (9, 0, es1, es2, target_pc as u64),
        MicroOp::Call { target_pc } => (10, 0, 0, 0, target_pc as u64),
        MicroOp::Ret => (11, 0, 0, 0, 0),
        MicroOp::HaltOk => (12, 0, 0, 0, 0),
        MicroOp::Fail => (13, 0, 0, 0, 0),
        // Group 2: bus (U64Op, F64SqR, SplitBitsR)
        MicroOp::AddImmR { rd, rs1, imm } => (16, rd, rs1, 0, imm),
        MicroOp::IntAddR { rd, rs1, rs2 } => (17, rd, rs1, rs2, 0),
        MicroOp::IntSubR { rd, rs1, rs2, imm } => (18, rd, rs1, rs2, imm),
        MicroOp::BranchLtR { rs1, rs2, target_pc } => (19, 0, rs1, rs2, target_pc as u64),
        MicroOp::F64SqR { rd, rs1 } => (20, rd, rs1, 0, 0),
        MicroOp::ReadProofU64 { rd } => (21, rd, 0, 0, 0),
        MicroOp::KeccakPermStep { perm_reg } => (22, perm_reg, perm_reg, 0, 0),
        MicroOp::SplitBitsR { rd_lo, rd_hi, rs1, bits } => (23, rd_lo, rs1, rd_hi, bits as u64),
        // Group 3: bus
        MicroOp::PackShiftR { rd, rs1, rs2, shift } => (24, rd, rs1, rs2, shift as u64),
        MicroOp::PubInReadR { rd, idx } => (25, rd, 0, 0, idx as u64),
        MicroOp::Xor64R { rd, rs1, rs2 } => (26, rd, rs1, rs2, 0),
        MicroOp::F192AddOne { ed, es1 } => (27, ed, es1, 0, 0),
        MicroOp::F192Mul { ed, es1, es2 } => (28, ed, es1, es2, 0),
        MicroOp::F192MulEK { ed, es1, rs2 } => (29, ed, es1, rs2, 0),
        MicroOp::F192Sq { ed, es1 } => (30, ed, es1, 0, 0),
        MicroOp::F64MulR { rd, rs1, rs2 } => (31, rd, rs1, rs2, 0),
        // Group 4: 32..=36 are mem ops (`is_mem=1`), 37..=38 are multi-leaf ops (`bus23_act = grp4 - is_mem`), 39 unused
        MicroOp::LoadE { ed, rbase, imm } => (32, ed, rbase, 0, imm),
        MicroOp::StoreE { rbase, es, imm } => (33, es, rbase, 0, imm),
        MicroOp::LoadR { rd, rbase, imm } => (34, rd, rbase, 0, imm),
        MicroOp::StoreR { rbase, rs, imm } => (35, rs, rbase, 0, imm),
        MicroOp::KeccakIoE { is_out, perm_reg, group, rbase, imm } => {
            (36, is_out as u8, perm_reg, rbase, imm | ((group as u64) << 16))
        }
        MicroOp::F192Add { ed, es1, es2 } => (37, ed, es1, es2, 0),
        MicroOp::ReadProofE { ed } => (38, ed, 0, 0, 0),
        MicroOp::AssertLeR { rs1, rs2 } => (39, 0, rs1, rs2, 0),
    }
}

/// Bit-pack `MicroOp` into `<= 79` bits `< P128`: `opcode + 2^6*arg0 + 2^9*arg1 + 2^12*arg2 + 2^15*imm`.
#[inline]
pub fn pack_microop_p128(op: &MicroOp) -> p128_whir::field::P128 {
    let (opcode, a0, a1, a2, imm) = encode_microop(op);
    debug_assert!(a0 <= 7 && a1 <= 7 && a2 <= 7);
    let val = (opcode as u128)
        | ((a0 as u128) << 6)
        | ((a1 as u128) << 9)
        | ((a2 as u128) << 12)
        | ((imm as u128) << 15);
    p128_whir::field::P128::from_u128(val)
}

#[derive(Clone, Debug, Default)]
pub struct MicroStats {
    pub total_cycles: usize,
    pub rom_len: usize,
    pub max_ram_addr: usize,
    pub f192_mul_calls: usize,
    pub f192_mul_ek_calls: usize,
    pub f192_sq_calls: usize,
    pub f64_mul_calls: usize,
    pub f64_sq_calls: usize,
    pub clmul64_total: usize,
    pub xor64_calls: usize,
    pub keccak_perms: usize,
    pub keccak_io_calls: usize,
    pub mem_loads: usize,
    pub mem_stores: usize,
    pub proof_bytes_read: usize,
}

#[derive(Clone, Debug)]
pub struct TraceEvent {
    pub pc: usize,
    pub op: MicroOp,
    pub eregs_before: [[u64; 3]; NUM_EREGS],
    pub rregs_before: [u64; NUM_RREGS],
    pub eregs_after: [[u64; 3]; NUM_EREGS],
    pub rregs_after: [u64; NUM_RREGS],
    pub mem_access: Option<(bool, usize, [u64; 3], usize)>,
    pub f192_mul_ev: Option<([u64; 3], [u64; 3], [u64; 3])>,
    pub f192_mul_ek_ev: Option<([u64; 3], u64, [u64; 3])>,
    pub f64_mul_ev: Option<(u64, u64, u64)>,
    pub xor64_evs: [(u64, u64, u64); 3],
    pub xor64_n: u8,
    pub sq64_evs: [(u64, u64); 3],
    pub sq64_n: u8,
    pub kec_io: Option<(usize, bool, usize, [u64; 3])>,
    pub pub_io: Option<(usize, u64)>,
}

#[derive(Clone, Debug)]
pub struct MicroExecution {
    pub stats: MicroStats,
    pub trace: Vec<TraceEvent>,
    pub keccak_states: Vec<([u64; 25], [u64; 25])>,
    pub final_eregs: [[u64; 3]; NUM_EREGS],
    pub final_rregs: [u64; NUM_RREGS],
}

#[inline]
fn read_rreg(rregs: &[u64; NUM_RREGS], idx: u8) -> u64 {
    if idx == R_ZERO { 0 } else { rregs[idx as usize] }
}

pub fn execute_microvm(
    prog: &MicroProgram,
    expected_s1_vk: [u8; 32],
    pub_in: [[u64; 3]; 2],
    stage1_proof: &[u8],
    max_cycles: usize,
    record_trace: bool,
) -> Result<MicroExecution, &'static str> {
    if stage1_proof.len() % 8 != 0 {
        return Err("stage1_proof len not multiple of 8");
    }
    let mut pub_io = [0u64; 10];
    for i in 0..4 {
        pub_io[i] = u64::from_le_bytes(expected_s1_vk[8 * i..8 * (i + 1)].try_into().unwrap());
    }
    pub_io[4..7].copy_from_slice(&pub_in[0]);
    pub_io[7..10].copy_from_slice(&pub_in[1]);

    let mut eregs = [[0u64; 3]; NUM_EREGS];
    let mut rregs = [0u64; NUM_RREGS];
    let mut mem = vec![[0u64; 3]; MICROVM_RAM_SIZE];
    let mut mem_ts = vec![0usize; MICROVM_RAM_SIZE];
    let mut pc = 0usize;
    let mut proof_pos = 0usize;
    let mut perm_states: Vec<([u64; 25], [u64; 25])> = Vec::new();
    let mut cur_in_state = [0u64; 25];
    let mut cur_out_state = [0u64; 25];
    let mut out_ready_for_perm: Option<usize> = None;

    let mut stats = MicroStats {
        rom_len: prog.ops.len(),
        ..Default::default()
    };
    let mut trace: Vec<TraceEvent> = if record_trace {
        Vec::with_capacity(max_cycles.min(131_072))
    } else {
        Vec::new()
    };

    for cycle in 0..max_cycles {
        let Some(&op) = prog.ops.get(pc) else {
            return Err("pc out of ROM bounds");
        };
        let eregs_before = eregs;
        let rregs_before = rregs;
        let ts = cycle + 1;
        let mut mem_access = None;
        let mut f192_mul_ev = None;
        let mut f192_mul_ek_ev = None;
        let mut f64_mul_ev = None;
        let mut xor64_evs = [(0u64, 0u64, 0u64); 3];
        let mut xor64_n = 0u8;
        let mut sq64_evs = [(0u64, 0u64); 3];
        let mut sq64_n = 0u8;
        let mut kec_io = None;
        let mut pub_ev = None;
        let mut next_pc = pc + 1;

        match op {
            MicroOp::SetImmR { rd, imm } => rregs[rd as usize] = imm,
            MicroOp::AddImmR { rd, rs1, imm } => rregs[rd as usize] = read_rreg(&rregs, rs1).wrapping_add(imm),
            MicroOp::IntAddR { rd, rs1, rs2 } => {
                rregs[rd as usize] = read_rreg(&rregs, rs1).wrapping_add(read_rreg(&rregs, rs2));
            }
            MicroOp::IntSubR { rd, rs1, rs2, imm } => {
                let lhs = read_rreg(&rregs, rs1);
                let rhs = read_rreg(&rregs, rs2).checked_add(imm).ok_or("IntSub overflow")?;
                if lhs < rhs {
                    return Err("IntSub underflow");
                }
                rregs[rd as usize] = lhs - rhs;
            }
            MicroOp::SplitBitsR { rd_lo, rd_hi, rs1, bits } => {
                let x = read_rreg(&rregs, rs1);
                assert!((1..=63).contains(&bits));
                let mask = (1u64 << bits) - 1;
                rregs[rd_lo as usize] = x & mask;
                rregs[rd_hi as usize] = x >> bits;
            }
            MicroOp::PackShiftR { rd, rs1, rs2, shift } => {
                let hi = read_rreg(&rregs, rs1);
                let lo = read_rreg(&rregs, rs2);
                assert!((1..=63).contains(&shift));
                if lo >= (1u64 << shift) || hi >= (1u64 << (64 - shift)) {
                    return Err("PackShift overflow");
                }
                rregs[rd as usize] = (hi << shift) | lo;
            }
            MicroOp::SetImmEK { ed, val } => eregs[ed as usize] = [val, 0, 0],
            MicroOp::MovE { ed, es } => eregs[ed as usize] = eregs[es as usize],
            MicroOp::MovER { ed, rs } => eregs[ed as usize] = [read_rreg(&rregs, rs), 0, 0],
            MicroOp::MovRE { rd, es, lane } => rregs[rd as usize] = eregs[es as usize][lane as usize],
            MicroOp::InsertLaneE { ed, rs, lane } => eregs[ed as usize][lane as usize] = read_rreg(&rregs, rs),
            MicroOp::LoadE { ed, rbase, imm } => {
                let addr = read_rreg(&rregs, rbase).wrapping_add(imm) as usize;
                if addr >= MICROVM_RAM_SIZE {
                    return Err("RAM LoadE out of bounds");
                }
                stats.max_ram_addr = stats.max_ram_addr.max(addr);
                stats.mem_loads += 1;
                let v = mem[addr];
                let prev_ts = mem_ts[addr];
                mem_ts[addr] = ts;
                eregs[ed as usize] = v;
                mem_access = Some((false, addr, v, prev_ts));
            }
            MicroOp::StoreE { rbase, es, imm } => {
                let addr = read_rreg(&rregs, rbase).wrapping_add(imm) as usize;
                if addr >= MICROVM_RAM_SIZE {
                    return Err("RAM StoreE out of bounds");
                }
                stats.max_ram_addr = stats.max_ram_addr.max(addr);
                stats.mem_stores += 1;
                let v = eregs[es as usize];
                let prev_ts = mem_ts[addr];
                mem[addr] = v;
                mem_ts[addr] = ts;
                mem_access = Some((true, addr, v, prev_ts));
            }
            MicroOp::LoadR { rd, rbase, imm } => {
                let addr = read_rreg(&rregs, rbase).wrapping_add(imm) as usize;
                if addr >= MICROVM_RAM_SIZE {
                    return Err("RAM LoadR out of bounds");
                }
                stats.max_ram_addr = stats.max_ram_addr.max(addr);
                stats.mem_loads += 1;
                let v = mem[addr];
                let prev_ts = mem_ts[addr];
                mem_ts[addr] = ts;
                rregs[rd as usize] = v[0];
                mem_access = Some((false, addr, v, prev_ts));
            }
            MicroOp::StoreR { rbase, rs, imm } => {
                let addr = read_rreg(&rregs, rbase).wrapping_add(imm) as usize;
                if addr >= MICROVM_RAM_SIZE {
                    return Err("RAM StoreR out of bounds");
                }
                stats.max_ram_addr = stats.max_ram_addr.max(addr);
                stats.mem_stores += 1;
                let v = [read_rreg(&rregs, rs), 0, 0];
                let prev_ts = mem_ts[addr];
                mem[addr] = v;
                mem_ts[addr] = ts;
                mem_access = Some((true, addr, v, prev_ts));
            }
            MicroOp::PubInReadR { rd, idx } => {
                if (idx as usize) >= 10 {
                    return Err("PubInReadR out of bounds");
                }
                let v = pub_io[idx as usize];
                rregs[rd as usize] = v;
                pub_ev = Some((idx as usize, v));
            }
            MicroOp::ReadProofU64 { rd } => {
                if proof_pos + 8 > stage1_proof.len() {
                    return Err("stage1_proof EOF (u64)");
                }
                let v = u64::from_le_bytes(stage1_proof[proof_pos..proof_pos + 8].try_into().unwrap());
                proof_pos += 8;
                rregs[rd as usize] = v;
            }
            MicroOp::ReadProofE { ed } => {
                if proof_pos + 24 > stage1_proof.len() {
                    return Err("stage1_proof EOF (E)");
                }
                let c0 = u64::from_le_bytes(stage1_proof[proof_pos..proof_pos + 8].try_into().unwrap());
                let c1 = u64::from_le_bytes(stage1_proof[proof_pos + 8..proof_pos + 16].try_into().unwrap());
                let c2 = u64::from_le_bytes(stage1_proof[proof_pos + 16..proof_pos + 24].try_into().unwrap());
                proof_pos += 24;
                eregs[ed as usize] = [c0, c1, c2];
            }
            MicroOp::Xor64R { rd, rs1, rs2 } => {
                let (a, b) = (read_rreg(&rregs, rs1), read_rreg(&rregs, rs2));
                let c = a ^ b;
                rregs[rd as usize] = c;
                stats.xor64_calls += 1;
                xor64_evs[0] = (a, b, c);
                xor64_n = 1;
            }
            MicroOp::F192Add { ed, es1, es2 } => {
                let (a, b) = (eregs[es1 as usize], eregs[es2 as usize]);
                let c = f192_add(a, b);
                eregs[ed as usize] = c;
                stats.xor64_calls += 3;
                for l in 0..3 {
                    xor64_evs[l] = (a[l], b[l], c[l]);
                }
                xor64_n = 3;
            }
            MicroOp::F192AddOne { ed, es1 } => {
                let a = eregs[es1 as usize];
                let c0 = a[0] ^ 1;
                eregs[ed as usize] = [c0, a[1], a[2]];
                stats.xor64_calls += 1;
                xor64_evs[0] = (a[0], 1, c0);
                xor64_n = 1;
            }
            MicroOp::F192Mul { ed, es1, es2 } => {
                let (a, b) = (eregs[es1 as usize], eregs[es2 as usize]);
                let c = f192_mul(a, b);
                eregs[ed as usize] = c;
                stats.f192_mul_calls += 1;
                stats.clmul64_total += 6;
                f192_mul_ev = Some((a, b, c));
            }
            MicroOp::F192MulEK { ed, es1, rs2 } => {
                let (a, k) = (eregs[es1 as usize], read_rreg(&rregs, rs2));
                let c = f192_mul_ek(a, k);
                eregs[ed as usize] = c;
                stats.f192_mul_ek_calls += 1;
                stats.clmul64_total += 3;
                f192_mul_ek_ev = Some((a, k, c));
            }
            MicroOp::F192Sq { ed, es1 } => {
                let a = eregs[es1 as usize];
                let (s0, s1, s2) = (f64_mul(a[0], a[0]), f64_mul(a[1], a[1]), f64_mul(a[2], a[2]));
                let c2 = s1 ^ s2;
                eregs[ed as usize] = [s0, s2, c2];
                stats.f192_sq_calls += 1;
                stats.f64_sq_calls += 3;
                stats.xor64_calls += 1;
                sq64_evs = [(a[0], s0), (a[1], s1), (a[2], s2)];
                sq64_n = 3;
                xor64_evs[0] = (s1, s2, c2);
                xor64_n = 1;
            }
            MicroOp::F64MulR { rd, rs1, rs2 } => {
                let (a, b) = (read_rreg(&rregs, rs1), read_rreg(&rregs, rs2));
                let c = f64_mul(a, b);
                rregs[rd as usize] = c;
                stats.f64_mul_calls += 1;
                stats.clmul64_total += 1;
                f64_mul_ev = Some((a, b, c));
            }
            MicroOp::F64SqR { rd, rs1 } => {
                let a = read_rreg(&rregs, rs1);
                let c = f64_mul(a, a);
                rregs[rd as usize] = c;
                stats.f64_sq_calls += 1;
                sq64_evs[0] = (a, c);
                sq64_n = 1;
            }
            MicroOp::KeccakIoE { is_out, perm_reg, group, rbase, imm } => {
                let perm = read_rreg(&rregs, perm_reg) as usize;
                let g = group as usize;
                let addr = read_rreg(&rregs, rbase).wrapping_add(imm) as usize;
                if perm >= MAX_STAGE1_KECCAKS || g >= 9 || addr >= MICROVM_RAM_SIZE {
                    return Err("KeccakIoE out of bounds");
                }
                stats.max_ram_addr = stats.max_ram_addr.max(addr);
                stats.keccak_io_calls += 1;
                let prev_ts = mem_ts[addr];
                if !is_out {
                    let v = mem[addr];
                    mem_ts[addr] = ts;
                    if g < 8 {
                        cur_in_state[3 * g] = v[0];
                        cur_in_state[3 * g + 1] = v[1];
                        cur_in_state[3 * g + 2] = v[2];
                    } else {
                        cur_in_state[24] = v[0];
                    }
                    mem_access = Some((false, addr, v, prev_ts));
                    kec_io = Some((perm, false, g, v));
                } else {
                    if out_ready_for_perm != Some(perm) {
                        cur_out_state = cur_in_state;
                        keccak256::keccak_f(&mut cur_out_state);
                        out_ready_for_perm = Some(perm);
                        if perm == perm_states.len() {
                            perm_states.push((cur_in_state, cur_out_state));
                        } else {
                            return Err("Keccak perm ordering error");
                        }
                    }
                    let v = if g < 8 {
                        [cur_out_state[3 * g], cur_out_state[3 * g + 1], cur_out_state[3 * g + 2]]
                    } else {
                        [cur_out_state[24], 0, 0]
                    };
                    mem[addr] = v;
                    mem_ts[addr] = ts;
                    mem_access = Some((true, addr, v, prev_ts));
                    kec_io = Some((perm, true, g, v));
                }
            }
            MicroOp::KeccakPermStep { perm_reg } => {
                let p = rregs[perm_reg as usize] as usize;
                if p + 1 > MAX_STAGE1_KECCAKS {
                    return Err("keccak_f_calls exceeded 1024");
                }
                rregs[perm_reg as usize] = (p + 1) as u64;
                stats.keccak_perms = stats.keccak_perms.max(p + 1);
                cur_in_state = [0u64; 25];
            }
            MicroOp::BranchEqR { rs1, rs2, target_pc } => {
                if read_rreg(&rregs, rs1) == read_rreg(&rregs, rs2) {
                    next_pc = target_pc;
                }
            }
            MicroOp::BranchLtR { rs1, rs2, target_pc } => {
                if read_rreg(&rregs, rs1) < read_rreg(&rregs, rs2) {
                    next_pc = target_pc;
                }
            }
            MicroOp::BranchEqE { es1, es2, target_pc } => {
                if eregs[es1 as usize] == eregs[es2 as usize] {
                    next_pc = target_pc;
                }
            }
            MicroOp::Call { target_pc } => {
                rregs[LR as usize] = (pc + 1) as u64;
                next_pc = target_pc;
            }
            MicroOp::Ret => next_pc = rregs[LR as usize] as usize,
            MicroOp::AssertEqR { rs1, rs2 } => {
                if read_rreg(&rregs, rs1) != read_rreg(&rregs, rs2) {
                    return Err("MicroVM AssertEqR failed");
                }
            }
            MicroOp::AssertLeR { rs1, rs2 } => {
                if read_rreg(&rregs, rs1) > read_rreg(&rregs, rs2) {
                    return Err("MicroVM AssertLeR failed");
                }
            }
            MicroOp::AssertEqE { es1, es2 } => {
                if eregs[es1 as usize] != eregs[es2 as usize] {
                    return Err("MicroVM AssertEqE failed");
                }
            }
            MicroOp::Fail => return Err("MicroVM hit Fail"),
            MicroOp::HaltOk => {
                if proof_pos != stage1_proof.len() {
                    return Err("trailing stage1_proof bytes");
                }
                stats.total_cycles = cycle + 1;
                stats.proof_bytes_read = proof_pos;
                if record_trace {
                    trace.push(TraceEvent {
                        pc,
                        op,
                        eregs_before,
                        rregs_before,
                        eregs_after: eregs,
                        rregs_after: rregs,
                        mem_access,
                        f192_mul_ev,
                        f192_mul_ek_ev,
                        f64_mul_ev,
                        xor64_evs,
                        xor64_n,
                        sq64_evs,
                        sq64_n,
                        kec_io,
                        pub_io: pub_ev,
                    });
                }
                return Ok(MicroExecution {
                    stats,
                    trace,
                    keccak_states: perm_states,
                    final_eregs: eregs,
                    final_rregs: rregs,
                });
            }
        }

        if record_trace {
            trace.push(TraceEvent {
                pc,
                op,
                eregs_before,
                rregs_before,
                eregs_after: eregs,
                rregs_after: rregs,
                mem_access,
                f192_mul_ev,
                f192_mul_ek_ev,
                f64_mul_ev,
                xor64_evs,
                xor64_n,
                sq64_evs,
                sq64_n,
                kec_io,
                pub_io: pub_ev,
            });
        }
        pc = next_pc;
    }

    Err("MicroVM exceeded max_cycles")
}

// ---- Static Stage-1 Constants & Descriptors ----

pub const KECCAK_RC: [u64; 24] = [
    0x0000000000000001, 0x0000000000008082, 0x800000000000808a, 0x8000000080008000,
    0x000000000000808b, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009,
    0x000000000000008a, 0x0000000000000088, 0x0000000080008009, 0x000000008000000a,
    0x000000008000808b, 0x800000000000008b, 0x8000000000008089, 0x8000000000008003,
    0x8000000000008002, 0x8000000000000080, 0x000000000000800a, 0x800000008000000a,
    0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008,
];

pub const KECCAK_RHO: [usize; 25] = [
    0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14,
];

pub const KECCAK_PI: [usize; 25] = [
    0, 10, 20, 5, 15, 16, 1, 11, 21, 6, 7, 17, 2, 12, 22, 23, 8, 18, 3, 13, 14, 24, 9, 19, 4,
];

pub const RMFE_EMBED: [u32; 16] = [
    0x40c50b, 0x7f79f2, 0x4b4e0a, 0x72740c, 0x5357da, 0x1d1c9e, 0x04be6e, 0x785246,
    0x097cdc, 0x109e7e, 0x1f1454, 0x213cfc, 0x4cfcc8, 0x775770, 0x187386, 0x818a16,
];

pub const RMFE_PROJECT: [u64; 16] = [
    0x1, 0x7fffffffffff, 0x274e9d3a74e9, 0x1d3a74e9d3a7,
    0x65cb972e5cb9, 0x5cb972e5cb97, 0x6690aec7cd21, 0x5d8f9a42bb1f,
    0x73485763e690, 0x3750967c6ea1, 0x12cf8dd4259f, 0x1ba84b3e3750,
    0x0ad0c9f715a1, 0x064fb8ad0c9f, 0x456864fb8ad0, 0x400000000000,
];

pub const KECCAK_ALONG3: [usize; 25] = [
    3, 4, 0, 1, 2, 8, 9, 5, 6, 7, 13, 14, 10, 11, 12, 18, 19, 15, 16, 17, 23, 24, 20, 21, 22,
];
pub const KECCAK_ALONG4: [usize; 25] = [
    4, 0, 1, 2, 3, 9, 5, 6, 7, 8, 14, 10, 11, 12, 13, 19, 15, 16, 17, 18, 24, 20, 21, 22, 23,
];

pub const S1_T_ARITH: usize = 0;
pub const S1_T_SET: usize = 1;
pub const S1_T_DEREF: usize = 2;
pub const S1_T_JUMP: usize = 3;
pub const S1_T_KECCAK: usize = 4;
pub const S1_N_TABLES: usize = 5;
pub const S1_TABLE_TAUS: [usize; 5] = [17, 15, 17, 13, 12];
pub const S1_TABLE_WIDTHS: [usize; 5] = [16, 8, 15, 14, 128];
pub const S1_GLOBAL_BASES: [usize; 5] = [6, 22, 30, 45, 59];
pub const S1_N_COLUMNS: usize = 59 + 128;

pub const S1_MEMORY_0: usize = 0;
pub const S1_MEMORY_1: usize = 1;
pub const S1_MEMORY_2: usize = 2;
pub const S1_MEMORY_FINAL_COUNTERS: usize = 3;
pub const S1_BYTECODE_FINAL_COUNTERS: usize = 4;
pub const S1_QKECCAK: usize = 5;

pub const S1_SEP_STATE: u64 = 1;
pub const S1_SEP_MEM: u64 = 2;
pub const S1_SEP_BYTECODE: u64 = 4;
pub const S1_OP_XOR: u64 = 1;
pub const S1_OP_MUL: u64 = 2;
pub const S1_OP_SET: u64 = 4;
pub const S1_OP_DEREF: u64 = 8;
pub const S1_OP_JUMP: u64 = 16;
pub const S1_OP_KECCAK: u64 = 32;

pub fn s1_gpow(k: u64) -> u64 {
    f64_pow(2, k as u128)
}

pub fn s1_subspace_roots_and_invs(max_mu: usize) -> (Vec<u64>, Vec<u64>) {
    let mut roots = vec![1u64];
    let mut layer: Vec<u64> = (1..=max_mu).map(|i| 1u64 << i).collect();
    for _ in 0..max_mu {
        let root = *roots.last().unwrap();
        for v in &mut layer {
            *v = f64_mul(*v, *v) ^ f64_mul(root, *v);
        }
        roots.push(layer.remove(0));
    }
    let invs = roots.iter().map(|&r| f64_inv(r)).collect();
    (roots, invs)
}

pub fn s1_output_word_windows() -> Vec<Vec<(usize, usize, usize, usize)>> {
    let mut res = Vec::with_capacity(35);
    for w in 0..35 {
        if w < 25 {
            res.push(vec![(w, 0, 64, 0)]);
        } else if w == 25 {
            res.push(vec![(2, 0, 16, 0)]);
        } else {
            let offs: [isize; 9] = [-6, -4, -2, 2, 4, 6, 10, 12, 14];
            let s = offs[w - 26];
            let from = s.max(0) as usize;
            let to = (s + 8).min(18) as usize;
            let at = (from as isize - s) as usize;
            let mut wins = Vec::new();
            let mut b = from;
            while b < to {
                let end = ((b / 8 + 1) * 8).min(to);
                wins.push((b / 8, 8 * (b % 8), 8 * (end - b), 8 * (at + b - from)));
                b = end;
            }
            res.push(wins);
        }
    }
    res
}

pub fn s1_input_word_windows() -> Vec<Vec<(usize, usize, usize, usize)>> {
    const FLAG_SENTINEL: usize = 1000;
    const FILL_SENTINEL: usize = 1001;
    let value_words: [(usize, usize); 5] = [(56, 58), (72, 76), (58, 66), (66, 74), (74, 76)];
    let mut res = Vec::with_capacity(21);
    for v in 0..21 {
        if v < 13 {
            res.push(vec![(FLAG_SENTINEL, v, 1, 0)]);
        } else if v < 18 {
            let (from, to) = value_words[v - 13];
            let mut wins = Vec::new();
            let mut b = from;
            while b < to {
                let end = ((b / 8 + 1) * 8).min(to);
                wins.push((b / 8, 8 * (b % 8), 8 * (end - b), 8 * (b - from)));
                b = end;
            }
            res.push(wins);
        } else {
            res.push(vec![(FILL_SENTINEL, 0, 16 * (v - 18 + 1), 0)]);
        }
    }
    res
}

pub fn s1_table_padding(t: usize) -> Vec<u64> {
    let mut pad = vec![0u64; S1_TABLE_WIDTHS[t]];
    if t == S1_T_KECCAK {
        let mut st = [0u64; 25];
        keccak256::keccak_f(&mut st);
        let out_wins = s1_output_word_windows();
        for w in 0..35 {
            let mut val = 0u64;
            for &(slot, from, len, to) in &out_wins[w] {
                let bits = st[slot] >> from;
                let bits = if len < 64 { bits & ((1u64 << len) - 1) } else { bits };
                val ^= bits << to;
            }
            pad[16 + 25 + w] = val;
        }
    }
    pad
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum S1Coord {
    Const(u64),
    Col(usize),
    GCol(usize, u32),
    Prod(usize, usize, u32),
    Prod3(usize, usize, usize, u32),
    Sum(Vec<S1Coord>),
    Index,
    Public(usize),
}

impl S1Coord {
    fn offset(self, base: usize) -> Self {
        match self {
            Self::Col(c) => Self::Col(base + c),
            Self::GCol(c, k) => Self::GCol(base + c, k),
            Self::Prod(a, b, k) => Self::Prod(base + a, base + b, k),
            Self::Prod3(a, b, c, k) => Self::Prod3(base + a, base + b, base + c, k),
            Self::Sum(cs) => Self::Sum(cs.into_iter().map(|c| c.offset(base)).collect()),
            other => other,
        }
    }

    fn eval_pad(&self, pad: &[u64], base: usize) -> u64 {
        match self {
            Self::Const(v) => *v,
            Self::Col(c) => pad[*c - base],
            Self::GCol(c, k) => f64_mul(pad[*c - base], s1_gpow(*k as u64)),
            Self::Prod(a, b, k) => {
                let p = f64_mul(pad[*a - base], pad[*b - base]);
                if *k == 0 { p } else { f64_mul(p, s1_gpow(*k as u64)) }
            }
            Self::Prod3(a, b, c, k) => {
                let p = f64_mul(f64_mul(pad[*a - base], pad[*b - base]), pad[*c - base]);
                if *k == 0 { p } else { f64_mul(p, s1_gpow(*k as u64)) }
            }
            Self::Sum(cs) => cs.iter().fold(0u64, |acc, s| acc ^ s.eval_pad(pad, base)),
            Self::Index | Self::Public(_) => 0,
        }
    }
}

#[derive(Clone, Debug)]
struct S1FlushCollector {
    push: Vec<Vec<Vec<S1Coord>>>,
    pull: Vec<Vec<Vec<S1Coord>>>,
}

impl S1FlushCollector {
    fn new() -> Self {
        Self { push: Vec::new(), pull: Vec::new() }
    }
    fn single(&mut self, push: Vec<S1Coord>, pull: Vec<S1Coord>) {
        self.push.push(vec![push]);
        self.pull.push(vec![pull]);
    }
    fn paired(&mut self, p1: Vec<S1Coord>, p2: Vec<S1Coord>, q1: Vec<S1Coord>, q2: Vec<S1Coord>) {
        self.push.push(vec![p1, p2]);
        self.pull.push(vec![q1, q2]);
    }
    fn memory(&mut self, addr: S1Coord, cnt: usize, vals: [S1Coord; 3]) {
        let mut push = vec![S1Coord::Const(S1_SEP_MEM), addr.clone(), S1Coord::GCol(cnt, 1)];
        let mut pull = vec![S1Coord::Const(S1_SEP_MEM), addr, S1Coord::Col(cnt)];
        push.extend(vals.clone());
        pull.extend(vals);
        self.single(push, pull);
    }
    fn memory_if_any(&mut self, flags: &[usize], addr: S1Coord, cnt: usize, vals: [S1Coord; 3]) {
        let mut counter = vec![S1Coord::Col(cnt)];
        for &f in flags {
            counter.push(S1Coord::Prod(f, cnt, 1));
            counter.push(S1Coord::Prod(f, cnt, 0));
        }
        let mut push = vec![S1Coord::Const(S1_SEP_MEM), addr.clone(), S1Coord::Sum(counter)];
        let mut pull = vec![S1Coord::Const(S1_SEP_MEM), addr, S1Coord::Col(cnt)];
        push.extend(vals.clone());
        pull.extend(vals);
        self.single(push, pull);
    }
}

const TOWER_LANES: [&[(usize, usize)]; 3] = [
    &[(0, 0), (1, 2), (2, 1)],
    &[(0, 1), (1, 0), (1, 2), (2, 1), (2, 2)],
    &[(0, 2), (1, 1), (2, 0), (2, 2)],
];

pub fn s1_table_flushes(t: usize) -> (Vec<Vec<Vec<S1Coord>>>, Vec<Vec<Vec<S1Coord>>>, Vec<usize>) {
    match t {
        S1_T_ARITH => {
            let mut fc = S1FlushCollector::new();
            let opcode = S1Coord::Sum(vec![
                S1Coord::Const(S1_OP_XOR),
                S1Coord::GCol(0, 1),
                S1Coord::GCol(0, 0),
            ]);
            let push_st = vec![S1Coord::Const(S1_SEP_STATE), S1Coord::GCol(1, 1), S1Coord::Col(2)];
            let pull_st = vec![S1Coord::Const(S1_SEP_STATE), S1Coord::Col(1), S1Coord::Col(2)];
            let bc_ops = [opcode, S1Coord::Col(3), S1Coord::Col(4), S1Coord::Col(5), S1Coord::Const(0), S1Coord::Const(0)];
            let mut push_bc = vec![S1Coord::Const(S1_SEP_BYTECODE), S1Coord::Col(1), S1Coord::GCol(15, 1)];
            let mut pull_bc = vec![S1Coord::Const(S1_SEP_BYTECODE), S1Coord::Col(1), S1Coord::Col(15)];
            push_bc.extend(bc_ops.clone());
            pull_bc.extend(bc_ops);
            fc.paired(push_st, push_bc, pull_st, pull_bc);
            fc.memory(S1Coord::Prod(2, 3, 0), 12, [S1Coord::Col(6), S1Coord::Col(7), S1Coord::Col(8)]);
            fc.memory(S1Coord::Prod(2, 4, 0), 13, [S1Coord::Col(9), S1Coord::Col(10), S1Coord::Col(11)]);
            let vc: [S1Coord; 3] = std::array::from_fn(|i| {
                let mut terms = vec![
                    S1Coord::Col(6 + i),
                    S1Coord::Col(9 + i),
                    S1Coord::Prod(0, 6 + i, 0),
                    S1Coord::Prod(0, 9 + i, 0),
                ];
                for &(j, k) in TOWER_LANES[i] {
                    terms.push(S1Coord::Prod3(0, 6 + j, 9 + k, 0));
                }
                S1Coord::Sum(terms)
            });
            fc.memory(S1Coord::Prod(2, 5, 0), 14, vc);
            (fc.push, fc.pull, vec![12, 13, 14, 15])
        }
        S1_T_SET => {
            let mut fc = S1FlushCollector::new();
            let push_st = vec![S1Coord::Const(S1_SEP_STATE), S1Coord::GCol(0, 1), S1Coord::Col(1)];
            let pull_st = vec![S1Coord::Const(S1_SEP_STATE), S1Coord::Col(0), S1Coord::Col(1)];
            let bc_ops = [S1Coord::Const(S1_OP_SET), S1Coord::Col(2), S1Coord::Col(3), S1Coord::Col(4), S1Coord::Col(5), S1Coord::Const(0)];
            let mut push_bc = vec![S1Coord::Const(S1_SEP_BYTECODE), S1Coord::Col(0), S1Coord::GCol(7, 1)];
            let mut pull_bc = vec![S1Coord::Const(S1_SEP_BYTECODE), S1Coord::Col(0), S1Coord::Col(7)];
            push_bc.extend(bc_ops.clone());
            pull_bc.extend(bc_ops);
            fc.paired(push_st, push_bc, pull_st, pull_bc);
            fc.memory(S1Coord::Prod(1, 2, 0), 6, [S1Coord::Col(3), S1Coord::Col(4), S1Coord::Col(5)]);
            (fc.push, fc.pull, vec![6, 7])
        }
        S1_T_DEREF => {
            let mut fc = S1FlushCollector::new();
            let push_st = vec![S1Coord::Const(S1_SEP_STATE), S1Coord::GCol(0, 1), S1Coord::Col(1)];
            let pull_st = vec![S1Coord::Const(S1_SEP_STATE), S1Coord::Col(0), S1Coord::Col(1)];
            let bc_ops = [S1Coord::Const(S1_OP_DEREF), S1Coord::Col(2), S1Coord::Col(3), S1Coord::Col(4), S1Coord::Col(5), S1Coord::Col(6)];
            let mut push_bc = vec![S1Coord::Const(S1_SEP_BYTECODE), S1Coord::Col(0), S1Coord::GCol(14, 1)];
            let mut pull_bc = vec![S1Coord::Const(S1_SEP_BYTECODE), S1Coord::Col(0), S1Coord::Col(14)];
            push_bc.extend(bc_ops.clone());
            pull_bc.extend(bc_ops);
            fc.paired(push_st, push_bc, pull_st, pull_bc);
            fc.memory(S1Coord::Prod(1, 2, 0), 11, [S1Coord::Col(7), S1Coord::Const(0), S1Coord::Const(0)]);
            let gated = |lane: usize| vec![S1Coord::Col(lane), S1Coord::Prod(5, lane, 0), S1Coord::Prod(6, lane, 0)];
            let mut lane0 = gated(8);
            lane0.push(S1Coord::Prod(5, 0, 2));
            lane0.push(S1Coord::Prod(6, 1, 0));
            fc.memory(
                S1Coord::Prod(7, 3, 0),
                12,
                [S1Coord::Sum(lane0), S1Coord::Sum(gated(9)), S1Coord::Sum(gated(10))],
            );
            fc.memory(S1Coord::Prod(1, 4, 0), 13, [S1Coord::Col(8), S1Coord::Col(9), S1Coord::Col(10)]);
            (fc.push, fc.pull, vec![11, 12, 13, 14])
        }
        S1_T_JUMP => {
            let mut fc = S1FlushCollector::new();
            let npc = S1Coord::Sum(vec![S1Coord::Prod(13, 6, 0), S1Coord::Prod(13, 0, 1), S1Coord::GCol(0, 1)]);
            let nfp = S1Coord::Sum(vec![S1Coord::Prod(13, 7, 0), S1Coord::Prod(13, 1, 0), S1Coord::Col(1)]);
            let push_st = vec![S1Coord::Const(S1_SEP_STATE), npc, nfp];
            let pull_st = vec![S1Coord::Const(S1_SEP_STATE), S1Coord::Col(0), S1Coord::Col(1)];
            let bc_ops = [S1Coord::Const(S1_OP_JUMP), S1Coord::Col(2), S1Coord::Col(3), S1Coord::Col(4), S1Coord::Const(0), S1Coord::Const(0)];
            let mut push_bc = vec![S1Coord::Const(S1_SEP_BYTECODE), S1Coord::Col(0), S1Coord::GCol(11, 1)];
            let mut pull_bc = vec![S1Coord::Const(S1_SEP_BYTECODE), S1Coord::Col(0), S1Coord::Col(11)];
            push_bc.extend(bc_ops.clone());
            pull_bc.extend(bc_ops);
            fc.paired(push_st, push_bc, pull_st, pull_bc);
            fc.memory(S1Coord::Prod(1, 2, 0), 8, [S1Coord::Col(5), S1Coord::Const(0), S1Coord::Const(0)]);
            fc.memory(S1Coord::Prod(1, 3, 0), 9, [S1Coord::Col(6), S1Coord::Const(0), S1Coord::Const(0)]);
            fc.memory(S1Coord::Prod(1, 4, 0), 10, [S1Coord::Col(7), S1Coord::Const(0), S1Coord::Const(0)]);
            (fc.push, fc.pull, vec![8, 9, 10, 11])
        }
        S1_T_KECCAK => {
            const K_OUT: usize = 41;
            const K_INW: usize = 76;
            const K_CNT: usize = 97;
            const K_CNT_BC: usize = 127;
            const VALUE_WORDS: [(usize, usize); 5] = [(56, 58), (72, 76), (58, 66), (66, 74), (74, 76)];
            let value_col = |from: usize, to: usize| -> Option<usize> {
                if from >= to {
                    None
                } else if from % 8 == 0 && to == from + 8 {
                    Some(16 + from / 8)
                } else {
                    let k = VALUE_WORDS.iter().position(|&(a, b)| a == from && b == to).unwrap();
                    Some(K_INW + 13 + k)
                }
            };
            let cell_lanes = |odd: bool| -> [(Option<usize>, Option<usize>); 13] {
                std::array::from_fn(|cell| match (odd, cell) {
                    (false, 0..8) => (Some(2 * cell), Some(2 * cell + 1)),
                    (false, 8) => (Some(16), None),
                    (_, 0) => (None, Some(0)),
                    _ => (Some(2 * cell - 1), Some(2 * cell)),
                })
            };
            let layout_limb = |even: Option<usize>, odd: Option<usize>, flag: usize, missing: Option<usize>| {
                let (a, b) = (even.or(missing), odd.or(missing));
                if a == b {
                    return a.map_or(S1Coord::Const(0), S1Coord::Col);
                }
                let mut terms = Vec::new();
                if let Some(a) = a {
                    terms.push(S1Coord::Col(a));
                    terms.push(S1Coord::Prod(flag, a, 0));
                }
                if let Some(b) = b {
                    terms.push(S1Coord::Prod(flag, b, 0));
                }
                S1Coord::Sum(terms)
            };

            let mut fc = S1FlushCollector::new();
            let flag = |k: usize| K_INW + k;
            let [in_odd, out_odd, out_two, out_all, val] = [0, 1, 2, 3, 4].map(flag);
            let place: [usize; 8] = std::array::from_fn(|c| flag(5 + c));

            let push_st = vec![S1Coord::Const(S1_SEP_STATE), S1Coord::GCol(0, 1), S1Coord::Col(1)];
            let pull_st = vec![S1Coord::Const(S1_SEP_STATE), S1Coord::Col(0), S1Coord::Col(1)];
            let mut bc_ops = vec![S1Coord::Const(S1_OP_KECCAK)];
            for i in 0..4 {
                bc_ops.push(S1Coord::Col(4 + i));
            }
            for c in [8, 9, 10, 11, 12, 13, 2] {
                bc_ops.push(S1Coord::Col(c));
            }
            let mut push_bc = vec![S1Coord::Const(S1_SEP_BYTECODE), S1Coord::Col(0), S1Coord::GCol(K_CNT_BC, 1)];
            let mut pull_bc = vec![S1Coord::Const(S1_SEP_BYTECODE), S1Coord::Col(0), S1Coord::Col(K_CNT_BC)];
            push_bc.extend(bc_ops.clone());
            pull_bc.extend(bc_ops);
            fc.paired(push_st, push_bc, pull_st, pull_bc);

            let (even, odd) = (cell_lanes(false), cell_lanes(true));
            for cell in 0..13 {
                let addr = match cell {
                    0..4 => S1Coord::Prod(1, 4 + cell, 0),
                    4..8 => S1Coord::Prod(1, 8, (cell - 4) as u32),
                    8 => S1Coord::Prod(1, 9, 0),
                    _ => S1Coord::Prod(1, 10, (cell - 9) as u32),
                };
                let limb = |e: Option<usize>, o: Option<usize>, high: bool| {
                    let base = layout_limb(e.map(|l| 16 + l), o.map(|l| 16 + l), in_odd, Some(14));
                    let (el, eh) = even[cell];
                    let lane_opt = if high { eh } else { el };
                    if let Some(lane) = lane_opt {
                        let from = (8 * lane).max(40);
                        let to = (8 * lane + 8).min(76);
                        if let Some(vc) = value_col(from, to) {
                            return S1Coord::Sum(vec![base, S1Coord::Prod(val, vc, 0)]);
                        }
                    }
                    base
                };
                fc.memory(
                    addr,
                    K_CNT + cell,
                    [limb(even[cell].0, odd[cell].0, false), limb(even[cell].1, odd[cell].1, true), S1Coord::Const(0)],
                );
            }
            for k in 0..4 {
                let (at, end) = (if k / 2 == 0 { 40 } else { 58 } + 16 * (k % 2), if k / 2 == 0 { 58 } else { 76 });
                let l0 = value_col(at, (at + 8).min(end)).map_or(S1Coord::Const(0), |vc| S1Coord::Prod(val, vc, 0));
                let l1 = value_col(at + 8, (at + 16).min(end)).map_or(S1Coord::Const(0), |vc| S1Coord::Prod(val, vc, 0));
                fc.memory(S1Coord::Prod(1, 12 + k / 2, (k % 2) as u32), K_CNT + 13 + k, [l0, l1, S1Coord::Const(0)]);
            }

            let out_win_word = |s: isize| -> usize {
                match s {
                    0 => K_OUT,
                    8 => K_OUT + 1,
                    16 => K_OUT + 25,
                    _ => {
                        const OFFS: [isize; 9] = [-6, -4, -2, 2, 4, 6, 10, 12, 14];
                        K_OUT + 26 + OFFS.iter().position(|&v| v == s).unwrap()
                    }
                }
            };
            let placed = |base: S1Coord, k: usize| {
                let mut terms = vec![base];
                for (c, &f) in place.iter().enumerate() {
                    terms.push(S1Coord::Prod(f, K_OUT + k, 0));
                    let o = 2 * (c % 4);
                    let fill_lo = |b: usize| (b > 0 && b < 8).then(|| K_INW + 18 + b / 2 - 1);
                    let fill1 = (o + 2 < 8).then_some(3usize);
                    let w = |s: isize| Some(out_win_word(s));
                    let limbs = [
                        [w(-(o as isize)), fill_lo(o), None],
                        [w(8 - o as isize), None, None],
                        [w(16 - o as isize), fill1, fill_lo(o + 2)],
                        [Some(15usize), None, None],
                    ];
                    let limb = match (c < 4, k) {
                        (true, _) => limbs[k],
                        (false, 0) => limbs[3],
                        (false, _) => limbs[k - 1],
                    };
                    for col in limb.into_iter().flatten() {
                        terms.push(S1Coord::Prod(f, col, 0));
                    }
                }
                S1Coord::Sum(terms)
            };

            let base_cnt = K_CNT + 17;
            for cell in 0..13 {
                let lo = layout_limb(even[cell].0.map(|l| K_OUT + l), odd[cell].0.map(|l| K_OUT + l), out_odd, None);
                let hi = layout_limb(even[cell].1.map(|l| K_OUT + l), odd[cell].1.map(|l| K_OUT + l), out_odd, None);
                let addr = S1Coord::Prod(1, 11, cell as u32);
                match cell {
                    0 => fc.memory(addr, base_cnt, [placed(lo, 0), placed(hi, 1), S1Coord::Const(0)]),
                    1 => fc.memory_if_any(&[out_two, out_all], addr, base_cnt + 1, [placed(lo, 2), placed(hi, 3), S1Coord::Const(0)]),
                    _ => fc.memory_if_any(&[out_all], addr, base_cnt + cell, [lo, hi, S1Coord::Const(0)]),
                }
            }
            let cnts: Vec<usize> = (K_CNT..K_CNT + 30).chain([K_CNT_BC]).collect();
            (fc.push, fc.pull, cnts)
        }
        _ => unreachable!(),
    }
}

#[derive(Clone)]
struct S1BusBlock {
    log_rows: usize,
    owner: Option<usize>,
    tuples: Vec<Vec<S1Coord>>,
}

fn s1_stack_offsets(kappas: &[usize]) -> (Vec<usize>, usize) {
    let mut order: Vec<usize> = (0..kappas.len()).collect();
    order.sort_by(|&a, &b| kappas[b].cmp(&kappas[a]).then(a.cmp(&b)));
    let mut offsets = vec![0usize; kappas.len()];
    let mut cursor = 0usize;
    for idx in order {
        offsets[idx] = cursor;
        cursor += 1usize << kappas[idx];
    }
    let depth = cursor.next_power_of_two().ilog2() as usize;
    (offsets, depth)
}

fn s1_build_bus_blocks(log_mem: usize, log_bc: usize) -> (Vec<S1BusBlock>, Vec<S1BusBlock>, Vec<S1BusBlock>, [Vec<usize>; 3], usize) {
    let mut push = Vec::new();
    let mut pull = Vec::new();
    let mut count = Vec::new();

    push.push(S1BusBlock { log_rows: 0, owner: None, tuples: vec![vec![S1Coord::Const(1), S1Coord::Const(1), S1Coord::Const(1)]] });
    pull.push(S1BusBlock { log_rows: 0, owner: None, tuples: vec![vec![S1Coord::Const(1), S1Coord::Const(0), S1Coord::Const(1)]] });
    push.push(S1BusBlock {
        log_rows: log_mem,
        owner: None,
        tuples: vec![vec![S1Coord::Const(2), S1Coord::Index, S1Coord::Const(1), S1Coord::Col(0), S1Coord::Col(1), S1Coord::Col(2)]],
    });
    pull.push(S1BusBlock {
        log_rows: log_mem,
        owner: None,
        tuples: vec![vec![S1Coord::Const(2), S1Coord::Index, S1Coord::Col(3), S1Coord::Col(0), S1Coord::Col(1), S1Coord::Col(2)]],
    });
    let mut bc_push = vec![S1Coord::Const(4), S1Coord::Index, S1Coord::Const(1)];
    let mut bc_pull = vec![S1Coord::Const(4), S1Coord::Index, S1Coord::Col(4)];
    for s in 3..16 {
        bc_push.push(S1Coord::Public(s));
        bc_pull.push(S1Coord::Public(s));
    }
    push.push(S1BusBlock { log_rows: log_bc, owner: None, tuples: vec![bc_push] });
    pull.push(S1BusBlock { log_rows: log_bc, owner: None, tuples: vec![bc_pull] });

    for t in 0..S1_N_TABLES {
        let (ps_t, pl_t, cnts) = s1_table_flushes(t);
        let base = S1_GLOBAL_BASES[t];
        for tups in ps_t {
            push.push(S1BusBlock {
                log_rows: S1_TABLE_TAUS[t],
                owner: Some(t),
                tuples: tups.into_iter().map(|cs| cs.into_iter().map(|c| c.offset(base)).collect()).collect(),
            });
        }
        for tups in pl_t {
            pull.push(S1BusBlock {
                log_rows: S1_TABLE_TAUS[t],
                owner: Some(t),
                tuples: tups.into_iter().map(|cs| cs.into_iter().map(|c| c.offset(base)).collect()).collect(),
            });
        }
        for c in cnts {
            count.push(S1BusBlock {
                log_rows: S1_TABLE_TAUS[t],
                owner: Some(t),
                tuples: vec![vec![S1Coord::Col(base + c)]],
            });
        }
    }
    let (p_off, p_dep) = s1_stack_offsets(&push.iter().map(|b| b.log_rows).collect::<Vec<_>>());
    let (q_off, q_dep) = s1_stack_offsets(&pull.iter().map(|b| b.log_rows).collect::<Vec<_>>());
    let (c_off, c_dep) = s1_stack_offsets(&count.iter().map(|b| b.log_rows).collect::<Vec<_>>());
    (push, pull, count, [p_off, q_off, c_off], p_dep.max(q_dep).max(c_dep))
}

pub fn s1_main_placements(log_mem: usize, log_bc: usize) -> Vec<Option<(usize, usize)>> {
    let mut out = vec![None; S1_N_COLUMNS];
    const UNIT: usize = 1 << 12;
    out[S1_QKECCAK] = Some((0, 21));
    out[S1_BYTECODE_FINAL_COUNTERS] = Some((448 * UNIT, log_bc));
    out[S1_GLOBAL_BASES[S1_T_ARITH]] = Some((416 * UNIT, 17));
    for j in 0..14 {
        let lane = 12 + (j / 2);
        let slot = 16 * lane + 12 + (j % 2) * 2;
        out[S1_GLOBAL_BASES[S1_T_JUMP] + j] = Some((slot * UNIT, 13));
    }
    for m in 0..4 {
        out[S1_MEMORY_0 + m] = Some(((512 + m * 128) * UNIT, log_mem));
    }
    let mut cursor = 1024 * UNIT;
    for d in 0..15 {
        out[S1_GLOBAL_BASES[S1_T_DEREF] + d] = Some((cursor, 17));
        cursor += 1 << 17;
    }
    out[S1_GLOBAL_BASES[S1_T_ARITH] + 1] = Some((cursor, 17));
    cursor += 1 << 17;
    for a in 2..16 {
        out[S1_GLOBAL_BASES[S1_T_ARITH] + a] = Some((cursor, 17));
        cursor += 1 << 17;
    }
    for s in 0..8 {
        out[S1_GLOBAL_BASES[S1_T_SET] + s] = Some((cursor, 15));
        cursor += 1 << 15;
    }
    let base_k = S1_GLOBAL_BASES[S1_T_KECCAK];
    for c in 0..128 {
        if (16..41).contains(&c) {
            let slot = 16 * (c - 16);
            out[base_k + c] = Some((slot << 12, 12));
        } else if c < 16 {
            let slot = 16 * (c / 4) + 12 + (c % 4);
            out[base_k + c] = Some((slot << 12, 12));
        } else if c >= 97 {
            let idx = 16 + (c - 97);
            let slot = 16 * (idx / 4) + 12 + (idx % 4);
            out[base_k + c] = Some((slot << 12, 12));
        } else {
            out[base_k + c] = None;
        }
    }
    out
}

// ---- MicroAssembler & Stage-1 Verifier ROM Compiler ----

const E0: u8 = 0;
const E1: u8 = 1;
const E2: u8 = 2;
const E3: u8 = 3;
const R0: u8 = 0;
const R1: u8 = 1;
const R2: u8 = 2;
const R3: u8 = 3;
const R4: u8 = 4;
const R5: u8 = 5;
const LR: u8 = R3;

struct Asm {
    ops: Vec<MicroOp>,
    patches: Vec<(usize, usize)>,
    labels: Vec<Option<usize>>,
    next_ram: u64,
}

impl Asm {
    fn new() -> Self {
        Self { ops: Vec::new(), patches: Vec::new(), labels: Vec::new(), next_ram: 0 }
    }
    fn alloc(&mut self, slots: usize) -> u64 {
        let base = self.next_ram;
        self.next_ram += slots as u64;
        assert!(self.next_ram as usize <= MICROVM_RAM_SIZE, "RAM overflow: {}", self.next_ram);
        base
    }
    fn new_label(&mut self) -> usize {
        let id = self.labels.len();
        self.labels.push(None);
        id
    }
    fn bind(&mut self, id: usize) {
        self.labels[id] = Some(self.ops.len());
    }
    fn emit(&mut self, op: MicroOp) -> usize {
        let idx = self.ops.len();
        self.ops.push(op);
        idx
    }
    fn set_r(&mut self, rd: u8, imm: u64) { self.emit(MicroOp::SetImmR { rd, imm }); }
    fn add_imm_r(&mut self, rd: u8, rs1: u8, imm: u64) { self.emit(MicroOp::AddImmR { rd, rs1, imm }); }
    fn add_r(&mut self, rd: u8, rs1: u8, rs2: u8) { self.emit(MicroOp::IntAddR { rd, rs1, rs2 }); }
    fn sub_r(&mut self, rd: u8, rs1: u8, rs2: u8, imm: u64) { self.emit(MicroOp::IntSubR { rd, rs1, rs2, imm }); }
    fn split_r(&mut self, lo: u8, hi: u8, rs1: u8, bits: u8) { self.emit(MicroOp::SplitBitsR { rd_lo: lo, rd_hi: hi, rs1, bits }); }
    fn pack_r(&mut self, rd: u8, hi: u8, lo: u8, shift: u8) { self.emit(MicroOp::PackShiftR { rd, rs1: hi, rs2: lo, shift }); }
    fn set_e(&mut self, ed: u8, val: [u64; 3]) {
        self.emit(MicroOp::SetImmEK { ed, val: val[0] });
        if val[1] != 0 {
            self.set_r(R2, val[1]);
            self.ins_lane(ed, R2, 1);
        }
        if val[2] != 0 {
            self.set_r(R2, val[2]);
            self.ins_lane(ed, R2, 2);
        }
    }
    fn mov_e(&mut self, ed: u8, es: u8) { if ed != es { self.emit(MicroOp::MovE { ed, es }); } }
    fn mov_er(&mut self, ed: u8, rs: u8) { self.emit(MicroOp::MovER { ed, rs }); }
    fn mov_re(&mut self, rd: u8, es: u8, lane: u8) { self.emit(MicroOp::MovRE { rd, es, lane }); }
    fn ins_lane(&mut self, ed: u8, rs: u8, lane: u8) { self.emit(MicroOp::InsertLaneE { ed, rs, lane }); }
    fn ld_e(&mut self, ed: u8, rbase: u8, imm: u64) { self.emit(MicroOp::LoadE { ed, rbase, imm }); }
    fn st_e(&mut self, rbase: u8, es: u8, imm: u64) { self.emit(MicroOp::StoreE { rbase, es, imm }); }
    fn ld_r(&mut self, rd: u8, rbase: u8, imm: u64) { self.emit(MicroOp::LoadR { rd, rbase, imm }); }
    fn st_r(&mut self, rbase: u8, rs: u8, imm: u64) { self.emit(MicroOp::StoreR { rbase, rs, imm }); }
    fn xor_r(&mut self, rd: u8, rs1: u8, rs2: u8) { self.emit(MicroOp::Xor64R { rd, rs1, rs2 }); }
    fn add_e(&mut self, ed: u8, es1: u8, es2: u8) { self.emit(MicroOp::F192Add { ed, es1, es2 }); }
    fn add1_e(&mut self, ed: u8, es1: u8) { self.emit(MicroOp::F192AddOne { ed, es1 }); }
    fn mul_e(&mut self, ed: u8, es1: u8, es2: u8) { self.emit(MicroOp::F192Mul { ed, es1, es2 }); }
    fn mul_ek(&mut self, ed: u8, es1: u8, rs2: u8) { self.emit(MicroOp::F192MulEK { ed, es1, rs2 }); }
    fn sq_e(&mut self, ed: u8, es1: u8) { self.emit(MicroOp::F192Sq { ed, es1 }); }
    fn mul_k(&mut self, rd: u8, rs1: u8, rs2: u8) { self.emit(MicroOp::F64MulR { rd, rs1, rs2 }); }
    fn sq_k(&mut self, rd: u8, rs1: u8) { self.emit(MicroOp::F64SqR { rd, rs1 }); }
    fn ld_abs_e(&mut self, ed: u8, addr: u64) { self.ld_e(ed, R_ZERO, addr); }
    fn st_abs_e(&mut self, addr: u64, es: u8) { self.st_e(R_ZERO, es, addr); }
    fn ld_abs_r(&mut self, rd: u8, addr: u64) { self.ld_r(rd, R_ZERO, addr); }
    fn st_abs_r(&mut self, addr: u64, rs: u8) { self.st_r(R_ZERO, rs, addr); }
    fn sub_imm_r(&mut self, rd: u8, rs1: u8, imm: u64) { self.sub_r(rd, rs1, R_ZERO, imm); }
    fn beq_zero(&mut self, rs1: u8, lbl: usize) { self.beq_r(rs1, R_ZERO, lbl); }
    fn jmp(&mut self, lbl: usize) {
        let i = self.emit(MicroOp::BranchEqR { rs1: R0, rs2: R0, target_pc: 0 });
        self.patches.push((i, lbl));
    }
    fn beq_r(&mut self, rs1: u8, rs2: u8, lbl: usize) {
        let i = self.emit(MicroOp::BranchEqR { rs1, rs2, target_pc: 0 });
        self.patches.push((i, lbl));
    }
    fn blt_r(&mut self, rs1: u8, rs2: u8, lbl: usize) {
        let i = self.emit(MicroOp::BranchLtR { rs1, rs2, target_pc: 0 });
        self.patches.push((i, lbl));
    }
    fn beq_e(&mut self, es1: u8, es2: u8, lbl: usize) {
        let i = self.emit(MicroOp::BranchEqE { es1, es2, target_pc: 0 });
        self.patches.push((i, lbl));
    }
    fn call(&mut self, lbl: usize) {
        let i = self.emit(MicroOp::Call { target_pc: 0 });
        self.patches.push((i, lbl));
    }
    fn ret(&mut self) { self.emit(MicroOp::Ret); }
    fn finish(mut self) -> MicroProgram {
        for (idx, lbl) in self.patches {
            let target = self.labels[lbl].expect("unbound label");
            match &mut self.ops[idx] {
                MicroOp::BranchEqR { target_pc, .. }
                | MicroOp::BranchLtR { target_pc, .. }
                | MicroOp::BranchEqE { target_pc, .. }
                | MicroOp::Call { target_pc } => *target_pc = target,
                _ => unreachable!(),
            }
        }
        let rom_words = self.ops.len();
        MicroProgram { ops: self.ops, rom_words }
    }
}

struct RamMap {
    sp_state: u64,
    sp_buf: u64,
    sp_pos: u64,
    perm_cnt: u64,
    lr_stack: u64,
    lr_sp: u64,
    m_tmp: u64,
    m_nodes_pos: u64,
    m_orig_pos: u64,
    m_nodes_h0: u64,
    m_nodes_h1: u64,
    m_row_buf: u64,      // 15 * 96 = 1440 scalar slots
    cfg_folds: u64,
    cfg_lirs: u64,
    cfg_queries: u64,
    cfg_pow: u64,
    cfg_levels: u64,
    hdr_log_mem: u64,
    hdr_rows: u64,
    root0_0: u64,
    root0_1: u64,
    cur_root_0: u64,
    cur_root_1: u64,
    ood_pt: u64,
    ood_val: u64,
    bus_weights: u64,
    bus_beta: u64,
    bus_point: u64,
    bus_totals: u64,
    bus_mem: u64,
    bus_mem_fin: u64,
    bus_bc_fin: u64,
    bus_bc_val: u64,
    t_chis: u64,
    t_evals: [u64; 5],
    k_out_w: u64,
    k_in_w: u64,
    k_at: u64,
    k_slices: u64,
    k_eq_z: u64,
    k_eq_z_prev: u64,
    k_eq_lane: u64,
    k_lane_w: u64,
    k_cur_mu: u64,
    k_cur_pt: u64,
    k_seg0: u64,
    k_segs: u64,
    k_prod: u64,
    k_tvals: u64,
    k_corr: u64,
    k_ra: u64,
    k_prod128: u64,
    sub_roots: u64,
    sub_invs: u64,
    w_f_ch: u64,
    w_g_ch: u64,
    w_ck: u64,
    w_folds: u64,
    w_point: u64,
    w_rot_pt: u64,
    w_rot_0: u64,
    w_rot_1: u64,
    w_glued_scalar: u64,
    w_glued_start: u64,
    w_glued_is_ood: u64,
    w_glued_ood: u64,
    w_glued_mu: u64,
    w_glued_nq: u64,
    w_glued_q: u64,
    w_glued_qw: u64,
    w_res: u64,
    sc_eqs: u64,
    sc_is_eq: u64,
    sc_pt: u64,
    sc_coeffs: u64,
    eq_k_out: u64,
    gp_ch: u64,
    gp_vals: u64,
    gp_y: u64,
    bus_sels_base: u64,  // 200 slots for table_sels[side][t][b]
    eq_suf_out: u64,     // 300 slots for eq_suffix memo
    t_weights: u64,      // 5 slots
    xi_pows: u64,        // 8 slots
    tmp: u64,            // 64 slots
    sub_tmp: u64,        // 64 slots (private to subroutines!)
    w_lambdas: u64,      // 140 slots (persistent WHIR batching powers)
    r_pi_slot: u64,      // 1 slot
    bus_bc_share: u64,   // 1 slot
    rmfe_proj_tbl: u64,  // 47 slots
    karat_ws: u64,       // 400 slots for Karatsuba workspace
}

impl RamMap {
    fn new(a: &mut Asm) -> Self {
        Self {
            sp_state: a.alloc(9),
            sp_buf: a.alloc(17),
            sp_pos: a.alloc(1),
            perm_cnt: a.alloc(1),
            lr_stack: a.alloc(32),
            lr_sp: a.alloc(1),
            m_tmp: a.alloc(9),
            m_nodes_pos: a.alloc(32),
            m_orig_pos: a.alloc(16),
            m_nodes_h0: a.alloc(32),
            m_nodes_h1: a.alloc(32),
            m_row_buf: a.alloc(16 * 96),
            cfg_folds: a.alloc(4),
            cfg_lirs: a.alloc(4),
            cfg_queries: a.alloc(4),
            cfg_pow: a.alloc(4),
            cfg_levels: a.alloc(1),
            hdr_log_mem: a.alloc(1),
            hdr_rows: a.alloc(5),
            root0_0: a.alloc(1),
            root0_1: a.alloc(1),
            cur_root_0: a.alloc(1),
            cur_root_1: a.alloc(1),
            ood_pt: a.alloc(23),
            ood_val: a.alloc(1),
            bus_weights: a.alloc(16),
            bus_beta: a.alloc(1),
            bus_point: a.alloc(21),
            bus_totals: a.alloc(3),
            bus_mem: a.alloc(3),
            bus_mem_fin: a.alloc(1),
            bus_bc_fin: a.alloc(1),
            bus_bc_val: a.alloc(1),
            t_chis: a.alloc(17),
            t_evals: [a.alloc(16), a.alloc(8), a.alloc(15), a.alloc(14), a.alloc(128)],
            k_out_w: a.alloc(35),
            k_in_w: a.alloc(21),
            k_at: a.alloc(21),
            k_slices: a.alloc(64),
            k_eq_z: a.alloc(64),
            k_eq_z_prev: a.alloc(64),
            k_eq_lane: a.alloc(25),
            k_lane_w: a.alloc(25),
            k_cur_mu: a.alloc(16),
            k_cur_pt: a.alloc(12),
            k_seg0: a.alloc(16),
            k_segs: a.alloc(16),
            k_prod: a.alloc(47),
            k_tvals: a.alloc(3),
            k_corr: a.alloc(64),
            k_ra: a.alloc(64),
            k_prod128: a.alloc(128),
            sub_roots: a.alloc(18),
            sub_invs: a.alloc(18),
            w_f_ch: a.alloc(8),
            w_g_ch: a.alloc(8),
            w_ck: a.alloc(64),
            w_folds: a.alloc(16),
            w_point: a.alloc(23),
            w_rot_pt: a.alloc(23),
            w_rot_0: a.alloc(23),
            w_rot_1: a.alloc(23),
            w_glued_scalar: a.alloc(4),
            w_glued_start: a.alloc(4),
            w_glued_is_ood: a.alloc(4),
            w_glued_ood: a.alloc(68),
            w_glued_mu: a.alloc(4),
            w_glued_nq: a.alloc(4),
            w_glued_q: a.alloc(64),
            w_glued_qw: a.alloc(64),
            w_res: a.alloc(128),
            sc_eqs: a.alloc(24),
            sc_is_eq: a.alloc(24),
            sc_pt: a.alloc(24),
            sc_coeffs: a.alloc(6),
            eq_k_out: a.alloc(64),
            gp_ch: a.alloc(12),
            gp_vals: a.alloc(3),
            gp_y: a.alloc(2),
            bus_sels_base: a.alloc(200),
            eq_suf_out: a.alloc(1024),
            t_weights: a.alloc(5),
            xi_pows: a.alloc(8),
            tmp: a.alloc(64),
            sub_tmp: a.alloc(64),
            w_lambdas: a.alloc(140),
            r_pi_slot: a.alloc(1),
            bus_bc_share: a.alloc(1),
            rmfe_proj_tbl: a.alloc(47),
            karat_ws: a.alloc(400),
        }
    }
}

fn push_lr(a: &mut Asm, m: &RamMap) {
    a.ld_abs_r(R1, m.lr_sp);
    a.set_r(R2, m.lr_stack);
    a.add_r(R2, R2, R1);
    a.st_r(R2, LR, 0);
    a.add_imm_r(R1, R1, 1);
    a.st_abs_r(m.lr_sp, R1);
}

fn pop_lr(a: &mut Asm, m: &RamMap) {
    a.ld_abs_r(R1, m.lr_sp);
    a.set_r(R2, 1);
    a.sub_r(R1, R1, R2, 0);
    a.st_abs_r(m.lr_sp, R1);
    a.set_r(R2, m.lr_stack);
    a.add_r(R2, R2, R1);
    a.ld_r(LR, R2, 0);
}

struct Labels {
    main: usize,
    keccak_sp: usize,
    keccak_sp_squeeze: usize,
    keccak_tmp: usize,
    keccak_tmp_digest: usize,
    keccak_node_2to1: usize,
    keccak_node_4to1: usize,
    abs_u64_unaligned5: usize,
    abs_u64_aligned: usize,
    abs_e_aligned: usize,
    sample_one: usize,
    samples_n: usize,
    next_u64: usize,
    next_e: usize,
    next_e_n: usize,
    verify_pow: usize,
    sample_queries: usize,
    verify_merkle: usize,
    fold_row: usize,
    verify_sc: usize,
    eq_kernel_n: usize,
    eq_eval: usize,
    poly_eval: usize,
    dot: usize,
    ml_eval: usize,
    karat64_corr: usize,
    eval_out_w: usize,
    eval_lin_tr: usize,
    rmfe_project: usize,
    rmfe_embed: usize,
}

impl Labels {
    fn new(a: &mut Asm) -> Self {
        Self {
            main: a.new_label(),
            keccak_sp: a.new_label(),
            keccak_sp_squeeze: a.new_label(),
            keccak_tmp: a.new_label(),
            keccak_tmp_digest: a.new_label(),
            keccak_node_2to1: a.new_label(),
            keccak_node_4to1: a.new_label(),
            abs_u64_unaligned5: a.new_label(),
            abs_u64_aligned: a.new_label(),
            abs_e_aligned: a.new_label(),
            sample_one: a.new_label(),
            samples_n: a.new_label(),
            next_u64: a.new_label(),
            next_e: a.new_label(),
            next_e_n: a.new_label(),
            verify_pow: a.new_label(),
            sample_queries: a.new_label(),
            verify_merkle: a.new_label(),
            fold_row: a.new_label(),
            verify_sc: a.new_label(),
            eq_kernel_n: a.new_label(),
            eq_eval: a.new_label(),
            poly_eval: a.new_label(),
            dot: a.new_label(),
            ml_eval: a.new_label(),
            karat64_corr: a.new_label(),
            eval_out_w: a.new_label(),
            eval_lin_tr: a.new_label(),
            rmfe_project: a.new_label(),
            rmfe_embed: a.new_label(),
        }
    }
}

fn emit_keccak_and_transcript(a: &mut Asm, m: &RamMap, l: &Labels) {
    a.bind(l.keccak_sp);
    for g in 0..6u64 {
        let base = m.sp_buf + 3 * g;
        a.ld_abs_r(R0, base);
        a.mov_er(E1, R0);
        if 3 * g + 1 < 17 {
            a.ld_abs_r(R0, base + 1);
            a.ins_lane(E1, R0, 1);
        }
        if 3 * g + 2 < 17 {
            a.ld_abs_r(R0, base + 2);
            a.ins_lane(E1, R0, 2);
        }
        a.ld_abs_e(E0, m.sp_state + g);
        a.add_e(E0, E0, E1);
        a.st_abs_e(m.sp_state + g, E0);
    }
    for i in 0..17u64 {
        a.st_abs_r(m.sp_buf + i, R_ZERO);
    }
    a.st_abs_r(m.sp_pos, R_ZERO);
    a.bind(l.keccak_sp_squeeze);
    a.ld_abs_r(R0, m.perm_cnt);
    for g in 0..9u8 {
        a.emit(MicroOp::KeccakIoE { is_out: false, perm_reg: R0, group: g, rbase: R_ZERO, imm: m.sp_state + g as u64 });
    }
    for g in 0..9u8 {
        a.emit(MicroOp::KeccakIoE { is_out: true, perm_reg: R0, group: g, rbase: R_ZERO, imm: m.sp_state + g as u64 });
    }
    a.emit(MicroOp::KeccakPermStep { perm_reg: R0 });
    a.st_abs_r(m.perm_cnt, R0);
    a.ret();

    // Leaf-tail digest: m_tmp[0..9] input, only m_tmp[0..2] output needed
    a.bind(l.keccak_tmp_digest);
    a.ld_abs_r(R0, m.perm_cnt);
    for g in 0..9u8 {
        a.emit(MicroOp::KeccakIoE { is_out: false, perm_reg: R0, group: g, rbase: R_ZERO, imm: m.m_tmp + g as u64 });
    }
    for g in 0..2u8 {
        a.emit(MicroOp::KeccakIoE { is_out: true, perm_reg: R0, group: g, rbase: R_ZERO, imm: m.m_tmp + g as u64 });
    }
    a.emit(MicroOp::KeccakPermStep { perm_reg: R0 });
    a.st_abs_r(m.perm_cnt, R0);
    a.ret();

    a.bind(l.keccak_tmp);
    a.ld_abs_r(R0, m.perm_cnt);
    for g in 0..9u8 {
        a.emit(MicroOp::KeccakIoE { is_out: false, perm_reg: R0, group: g, rbase: R_ZERO, imm: m.m_tmp + g as u64 });
    }
    for g in 0..9u8 {
        a.emit(MicroOp::KeccakIoE { is_out: true, perm_reg: R0, group: g, rbase: R_ZERO, imm: m.m_tmp + g as u64 });
    }
    a.emit(MicroOp::KeccakPermStep { perm_reg: R0 });
    a.st_abs_r(m.perm_cnt, R0);
    a.ret();

    // Leaf-tail digest: m_tmp[0..9] input, only m_tmp[0..2] output needed
    a.bind(l.keccak_tmp_digest);
    a.ld_abs_r(R0, m.perm_cnt);
    for g in 0..9u8 {
        a.emit(MicroOp::KeccakIoE { is_out: false, perm_reg: R0, group: g, rbase: R_ZERO, imm: m.m_tmp + g as u64 });
    }
    for g in 0..2u8 {
        a.emit(MicroOp::KeccakIoE { is_out: true, perm_reg: R0, group: g, rbase: R_ZERO, imm: m.m_tmp + g as u64 });
    }
    a.emit(MicroOp::KeccakPermStep { perm_reg: R0 });
    a.st_abs_r(m.perm_cnt, R0);
    a.ret();

    // Fast 2-to-1 Merkle node compression: m_tmp[0..3] = 64B pair + 0x01, m_tmp[5] = [0, 0x80<<56, 0]
    a.bind(l.keccak_node_2to1);
    a.ld_abs_r(R0, m.perm_cnt);
    for g in [0u8, 1, 2, 5] {
        a.emit(MicroOp::KeccakIoE { is_out: false, perm_reg: R0, group: g, rbase: R_ZERO, imm: m.m_tmp + g as u64 });
    }
    for g in [0u8, 1] {
        a.emit(MicroOp::KeccakIoE { is_out: true, perm_reg: R0, group: g, rbase: R_ZERO, imm: m.m_tmp + g as u64 });
    }
    a.emit(MicroOp::KeccakPermStep { perm_reg: R0 });
    a.st_abs_r(m.perm_cnt, R0);
    a.ret();

    // Fast 4-to-1 Merkle node compression: m_tmp[0..6] = 128B (4 digests) + [0, (0x80<<56)|1, 0]
    a.bind(l.keccak_node_4to1);
    a.ld_abs_r(R0, m.perm_cnt);
    for g in 0..6u8 {
        a.emit(MicroOp::KeccakIoE { is_out: false, perm_reg: R0, group: g, rbase: R_ZERO, imm: m.m_tmp + g as u64 });
    }
    for g in [0u8, 1] {
        a.emit(MicroOp::KeccakIoE { is_out: true, perm_reg: R0, group: g, rbase: R_ZERO, imm: m.m_tmp + g as u64 });
    }
    a.emit(MicroOp::KeccakPermStep { perm_reg: R0 });
    a.st_abs_r(m.perm_cnt, R0);
    a.ret();

    // Leaf-tail digest: m_tmp[0..9] input, only m_tmp[0..2] output needed
    a.bind(l.keccak_tmp_digest);
    a.ld_abs_r(R0, m.perm_cnt);
    for g in 0..9u8 {
        a.emit(MicroOp::KeccakIoE { is_out: false, perm_reg: R0, group: g, rbase: R_ZERO, imm: m.m_tmp + g as u64 });
    }
    for g in 0..2u8 {
        a.emit(MicroOp::KeccakIoE { is_out: true, perm_reg: R0, group: g, rbase: R_ZERO, imm: m.m_tmp + g as u64 });
    }
    a.emit(MicroOp::KeccakPermStep { perm_reg: R0 });
    a.st_abs_r(m.perm_cnt, R0);
    a.ret();

    // abs_u64_unaligned5: R0 = u64 word when sp_pos % 8 == 5
    a.bind(l.abs_u64_unaligned5);
    push_lr(a, m);
    a.split_r(R0, R1, R0, 24);
    a.st_abs_r(m.sub_tmp + 2, R1);
    a.ld_abs_r(R1, m.sp_pos);
    a.split_r(R2, R1, R1, 3);
    a.st_abs_r(m.sub_tmp + 3, R1);
    a.set_r(R2, m.sp_buf);
    a.add_r(R2, R2, R1);
    a.ld_r(R1, R2, 0);
    a.pack_r(R0, R0, R1, 40);
    a.st_r(R2, R0, 0);
    a.ld_abs_r(R0, m.sub_tmp + 3);
    a.add_imm_r(R0, R0, 1);
    a.set_r(R1, 17);
    let lbl_nowrap = a.new_label();
    a.blt_r(R0, R1, lbl_nowrap);
    a.call(l.keccak_sp);
    a.set_r(R0, 0);
    a.bind(lbl_nowrap);
    a.ld_abs_r(R1, m.sub_tmp + 2);
    a.set_r(R2, m.sp_buf);
    a.add_r(R2, R2, R0);
    a.st_r(R2, R1, 0);
    a.set_r(R1, 5);
    a.pack_r(R0, R0, R1, 3);
    a.st_abs_r(m.sp_pos, R0);
    pop_lr(a, m);
    a.ret();

    // abs_u64_aligned: R0 = u64 word when sp_pos % 8 == 0
    a.bind(l.abs_u64_aligned);
    a.ld_abs_r(R1, m.sp_pos);
    a.set_r(R2, 128);
    let lbl_u64_fast = a.new_label();
    a.blt_r(R1, R2, lbl_u64_fast);
    a.split_r(R2, R1, R1, 3);
    a.st_r(R1, R0, m.sp_buf);
    push_lr(a, m);
    a.call(l.keccak_sp);
    pop_lr(a, m);
    a.ret();
    a.bind(lbl_u64_fast);
    a.split_r(R2, R2, R1, 3); // R2 = word_idx
    a.st_r(R2, R0, m.sp_buf);
    a.add_imm_r(R1, R1, 8);
    a.st_abs_r(m.sp_pos, R1);
    a.ret();

    // abs_e_aligned: E0 = F192 when sp_pos % 8 == 0 (preserves E0? No, caller saves if needed; fast path when sp_pos < 120!)
    a.bind(l.abs_e_aligned);
    a.ld_abs_r(R0, m.sp_pos);
    a.set_r(R2, 112);
    let lbl_e_fast = a.new_label();
    a.blt_r(R0, R2, lbl_e_fast);
    push_lr(a, m);
    a.st_abs_e(m.sub_tmp + 4, E0);
    for lane in 0..3u8 {
        a.ld_abs_e(E0, m.sub_tmp + 4);
        a.mov_re(R0, E0, lane);
        a.call(l.abs_u64_aligned);
    }
    pop_lr(a, m);
    a.ret();
    a.bind(lbl_e_fast);
    a.split_r(R2, R1, R0, 3); // R1 = word_idx (0..=14)
    a.mov_re(R2, E0, 0); a.st_r(R1, R2, m.sp_buf);
    a.mov_re(R2, E0, 1); a.st_r(R1, R2, m.sp_buf + 1);
    a.mov_re(R2, E0, 2); a.st_r(R1, R2, m.sp_buf + 2);
    a.add_imm_r(R0, R0, 24);
    a.st_abs_r(m.sp_pos, R0);
    a.ret();

    a.bind(l.sample_one);
    a.ld_abs_r(R0, m.sp_pos);
    let lbl_s1_nz = a.new_label();
    let lbl_s1_got = a.new_label();
    a.beq_zero(R0, lbl_s1_got);
    a.jmp(lbl_s1_nz);
    // Fast squeeze: sp_pos == 0 and sp_buf == 0 -> XOR 0x01 and 0x80<<56 directly into sp_state (0 push/pop!)
    a.bind(lbl_s1_got);
    a.ld_abs_e(E0, m.sp_state);
    a.add1_e(E0, E0);
    a.st_abs_e(m.sp_state, E0);
    a.ld_abs_e(E0, m.sp_state + 5);
    a.set_r(R0, 0x80u64 << 56);
    a.mov_re(R1, E0, 1);
    a.xor_r(R0, R1, R0);
    a.ins_lane(E0, R0, 1);
    a.st_abs_e(m.sp_state + 5, E0);
    a.ld_abs_r(R0, m.perm_cnt);
    for g in 0..9u8 {
        a.emit(MicroOp::KeccakIoE { is_out: false, perm_reg: R0, group: g, rbase: R_ZERO, imm: m.sp_state + g as u64 });
    }
    for g in 0..9u8 {
        a.emit(MicroOp::KeccakIoE { is_out: true, perm_reg: R0, group: g, rbase: R_ZERO, imm: m.sp_state + g as u64 });
    }
    a.emit(MicroOp::KeccakPermStep { perm_reg: R0 });
    a.st_abs_r(m.perm_cnt, R0);
    a.ld_abs_e(E0, m.sp_state);
    a.ret();

    a.bind(lbl_s1_nz);
    push_lr(a, m);
    a.split_r(R1, R2, R0, 3);
    a.ld_r(R0, R2, m.sp_buf);
    let lbl_al = a.new_label();
    let lbl_pad_last = a.new_label();
    a.beq_zero(R1, lbl_al);
    a.set_r(R1, 0x01u64 << 40);
    a.xor_r(R0, R0, R1);
    a.st_r(R2, R0, m.sp_buf);
    a.jmp(lbl_pad_last);
    a.bind(lbl_al);
    a.set_r(R1, 0x01u64);
    a.xor_r(R0, R0, R1);
    a.st_r(R2, R0, m.sp_buf);
    a.bind(lbl_pad_last);
    // Fast path when word_idx <= 5 (sp_pos <= 45): sp_buf[6..17] are all 0!
    a.set_r(R0, 6);
    let lbl_s1_full = a.new_label();
    let lbl_s1_sqz = a.new_label();
    a.blt_r(R2, R0, lbl_s1_sqz);
    a.jmp(lbl_s1_full);
    a.bind(lbl_s1_sqz);
    for g in 0..2u64 {
        let base = m.sp_buf + 3 * g;
        a.ld_abs_r(R0, base); a.mov_er(E1, R0);
        a.ld_abs_r(R0, base + 1); a.ins_lane(E1, R0, 1);
        a.ld_abs_r(R0, base + 2); a.ins_lane(E1, R0, 2);
        a.ld_abs_e(E0, m.sp_state + g);
        a.add_e(E0, E0, E1);
        a.st_abs_e(m.sp_state + g, E0);
    }
    for i in 0..6u64 { a.st_abs_r(m.sp_buf + i, R_ZERO); }
    a.st_abs_r(m.sp_pos, R_ZERO);
    a.ld_abs_e(E0, m.sp_state + 5);
    a.set_r(R0, 0x80u64 << 56);
    a.mov_re(R1, E0, 1);
    a.xor_r(R0, R1, R0);
    a.ins_lane(E0, R0, 1);
    a.st_abs_e(m.sp_state + 5, E0);
    a.call(l.keccak_sp_squeeze);
    a.ld_abs_e(E0, m.sp_state);
    pop_lr(a, m);
    a.ret();

    a.bind(lbl_s1_full);
    a.ld_abs_r(R0, m.sp_buf + 16);
    a.set_r(R1, 0x80u64 << 56);
    a.xor_r(R0, R0, R1);
    a.st_abs_r(m.sp_buf + 16, R0);
    a.call(l.keccak_sp);
    a.ld_abs_e(E0, m.sp_state);
    pop_lr(a, m);
    a.ret();

    // samples_n: R0 = count, R1 = dst_ram (uses R4 = rem, R5 = dst, preserves them across keccak_sp)
    a.bind(l.samples_n);
    a.add_imm_r(R4, R0, 0); // rem
    a.add_imm_r(R5, R1, 0); // dst
    push_lr(a, m);
    let lbl_loop = a.new_label();
    let lbl_done_s = a.new_label();
    let lbl_sn_nz = a.new_label();
    let lbl_sn_sq = a.new_label();
    a.bind(lbl_loop);
    a.beq_zero(R4, lbl_done_s);
    a.ld_abs_r(R0, m.sp_pos);
    let lbl_sn_z = a.new_label();
    a.beq_zero(R0, lbl_sn_z);
    a.jmp(lbl_sn_nz);
    a.bind(lbl_sn_z);
    a.ld_abs_e(E0, m.sp_state);
    a.add1_e(E0, E0);
    a.st_abs_e(m.sp_state, E0);
    a.ld_abs_e(E0, m.sp_state + 5);
    a.set_r(R0, 0x80u64 << 56);
    a.mov_re(R1, E0, 1);
    a.xor_r(R0, R1, R0);
    a.ins_lane(E0, R0, 1);
    a.st_abs_e(m.sp_state + 5, E0);
    a.call(l.keccak_sp_squeeze);
    a.jmp(lbl_sn_sq);

    a.bind(lbl_sn_nz);
    a.split_r(R1, R2, R0, 3);
    a.ld_r(R0, R2, m.sp_buf);
    let lbl_sal = a.new_label();
    let lbl_slast = a.new_label();
    a.beq_zero(R1, lbl_sal);
    a.set_r(R1, 0x01u64 << 40);
    a.xor_r(R0, R0, R1);
    a.st_r(R2, R0, m.sp_buf);
    a.jmp(lbl_slast);
    a.bind(lbl_sal);
    a.set_r(R1, 0x01u64);
    a.xor_r(R0, R0, R1);
    a.st_r(R2, R0, m.sp_buf);
    a.bind(lbl_slast);
    a.ld_abs_r(R0, m.sp_buf + 16);
    a.set_r(R1, 0x80u64 << 56);
    a.xor_r(R0, R0, R1);
    a.st_abs_r(m.sp_buf + 16, R0);
    a.call(l.keccak_sp);
    a.bind(lbl_sn_sq);
    a.set_r(R0, 0); // k = 0..5
    let lbl_k = a.new_label();
    a.bind(lbl_k);
    a.beq_zero(R4, lbl_done_s);
    a.set_r(R1, 5);
    a.beq_r(R0, R1, lbl_loop);
    a.ld_e(E0, R0, m.sp_state);
    a.st_e(R5, E0, 0);
    a.add_imm_r(R5, R5, 1);
    a.add_imm_r(R0, R0, 1);
    a.sub_imm_r(R4, R4, 1);
    a.jmp(lbl_k);
    a.bind(lbl_done_s);
    pop_lr(a, m);
    a.ret();

    a.bind(l.next_u64);
    a.emit(MicroOp::ReadProofU64 { rd: R0 });
    a.ld_abs_r(R1, m.sp_pos);
    a.set_r(R2, 128);
    let lbl_nu_fast = a.new_label();
    a.blt_r(R1, R2, lbl_nu_fast);
    push_lr(a, m);
    a.st_abs_r(m.sub_tmp + 8, R0);
    a.call(l.abs_u64_aligned);
    a.ld_abs_r(R0, m.sub_tmp + 8);
    pop_lr(a, m);
    a.ret();
    a.bind(lbl_nu_fast);
    a.split_r(R2, R2, R1, 3);
    a.st_r(R2, R0, m.sp_buf);
    a.add_imm_r(R1, R1, 8);
    a.st_abs_r(m.sp_pos, R1);
    a.ret();

    a.bind(l.next_e);
    a.emit(MicroOp::ReadProofE { ed: E0 });
    a.ld_abs_r(R0, m.sp_pos);
    a.set_r(R2, 112);
    let lbl_ne_fast = a.new_label();
    a.blt_r(R0, R2, lbl_ne_fast);
    push_lr(a, m);
    a.st_abs_e(m.sub_tmp + 9, E0);
    a.call(l.abs_e_aligned);
    a.ld_abs_e(E0, m.sub_tmp + 9);
    pop_lr(a, m);
    a.ret();
    a.bind(lbl_ne_fast);
    a.split_r(R2, R1, R0, 3);
    a.mov_re(R2, E0, 0); a.st_r(R1, R2, m.sp_buf);
    a.mov_re(R2, E0, 1); a.st_r(R1, R2, m.sp_buf + 1);
    a.mov_re(R2, E0, 2); a.st_r(R1, R2, m.sp_buf + 2);
    a.add_imm_r(R0, R0, 24);
    a.st_abs_r(m.sp_pos, R0);
    a.ret();

    a.bind(l.next_e_n);
    a.add_imm_r(R4, R0, 0); // rem
    a.add_imm_r(R5, R1, 0); // dst
    push_lr(a, m);
    let lbl_n_lp = a.new_label();
    let lbl_n_dn = a.new_label();
    let lbl_n_fast = a.new_label();
    a.bind(lbl_n_lp);
    a.beq_zero(R4, lbl_n_dn);
    a.sub_imm_r(R4, R4, 1);
    a.emit(MicroOp::ReadProofE { ed: E0 });
    a.st_e(R5, E0, 0);
    a.add_imm_r(R5, R5, 1);
    a.ld_abs_r(R0, m.sp_pos);
    a.set_r(R2, 112);
    a.blt_r(R0, R2, lbl_n_fast);
    a.call(l.abs_e_aligned);
    a.jmp(lbl_n_lp);
    a.bind(lbl_n_fast);
    a.split_r(R2, R1, R0, 3);
    a.mov_re(R2, E0, 0); a.st_r(R1, R2, m.sp_buf);
    a.mov_re(R2, E0, 1); a.st_r(R1, R2, m.sp_buf + 1);
    a.mov_re(R2, E0, 2); a.st_r(R1, R2, m.sp_buf + 2);
    a.add_imm_r(R0, R0, 24);
    a.st_abs_r(m.sp_pos, R0);
    a.jmp(lbl_n_lp);
    a.bind(lbl_n_dn);
    pop_lr(a, m);
    a.ret();

    // verify_pow: R0 = bits
    a.bind(l.verify_pow);
    push_lr(a, m);
    a.st_abs_r(m.sub_tmp + 12, R0);
    a.emit(MicroOp::ReadProofU64 { rd: R1 });
    a.st_abs_r(m.sub_tmp + 13, R1);
    let lbl_skip_flush = a.new_label();
    a.ld_abs_r(R0, m.sp_pos);
    a.set_r(R1, 0);
    a.beq_r(R0, R1, lbl_skip_flush);
    a.split_r(R1, R2, R0, 3);
    a.set_r(R0, m.sp_buf);
    a.add_r(R0, R0, R2);
    a.ld_r(R2, R0, 0);
    a.set_r(R1, 0x04u64);
    a.xor_r(R2, R2, R1);
    a.st_r(R0, R2, 0);
    a.ld_abs_r(R0, m.sp_buf + 16);
    a.set_r(R1, 0x80u64 << 56);
    a.xor_r(R0, R0, R1);
    a.st_abs_r(m.sp_buf + 16, R0);
    a.call(l.keccak_sp);
    a.bind(lbl_skip_flush);
    for g in 0..9u64 {
        a.ld_abs_e(E0, m.sp_state + g);
        a.st_abs_e(m.m_tmp + g, E0);
    }
    a.ld_abs_e(E0, m.m_tmp);
    a.mov_re(R0, E0, 0);
    a.set_r(R1, 0x04u64);
    a.xor_r(R0, R0, R1);
    a.ins_lane(E0, R0, 0);
    a.st_abs_e(m.m_tmp, E0);
    a.ld_abs_e(E0, m.m_tmp + 1);
    a.mov_re(R0, E0, 1);
    a.ld_abs_r(R1, m.sub_tmp + 13);
    a.xor_r(R0, R0, R1);
    a.ins_lane(E0, R0, 1);
    a.st_abs_e(m.m_tmp + 1, E0);
    a.ld_abs_e(E0, m.m_tmp + 5);
    a.mov_re(R0, E0, 1);
    a.set_r(R1, 0x80u64 << 56);
    a.xor_r(R0, R0, R1);
    a.ins_lane(E0, R0, 1);
    a.st_abs_e(m.m_tmp + 5, E0);
    a.call(l.keccak_tmp);
    a.ld_abs_r(R0, m.m_tmp);
    a.ld_abs_r(R1, m.sub_tmp + 12);
    let lbl_pow_ok = a.new_label();
    for b in [29u8, 30] {
        let lbl_next_b = a.new_label();
        let lbl_is_b = a.new_label();
        a.set_r(R2, b as u64);
        a.beq_r(R1, R2, lbl_is_b);
        a.jmp(lbl_next_b);
        a.bind(lbl_is_b);
        a.split_r(R0, R2, R0, b);
        a.set_r(R1, 0);
        a.emit(MicroOp::AssertEqR { rs1: R0, rs2: R1 });
        a.jmp(lbl_pow_ok);
        a.bind(lbl_next_b);
    }
    a.emit(MicroOp::Fail);
    a.bind(lbl_pow_ok);
    for g in 0..9u64 {
        a.ld_abs_e(E0, m.m_tmp + g);
        a.st_abs_e(m.sp_state + g, E0);
    }
    pop_lr(a, m);
    a.ret();

    // sample_queries: R0 = depth, R1 = count -> sorted unique m_nodes_pos[0..count]
    // R4 = count, R5 = cnt (preserved across keccak_sp)
    a.bind(l.sample_queries);
    a.st_abs_r(m.sub_tmp + 14, R0); // depth
    a.add_imm_r(R4, R1, 0);         // count
    a.set_r(R5, 0);                 // cnt = 0
    push_lr(a, m);
    let lbl_sq_outer = a.new_label();
    let lbl_sq_done = a.new_label();
    a.bind(lbl_sq_outer);
    a.beq_r(R5, R4, lbl_sq_done);
    a.ld_abs_r(R0, m.sp_pos);
    a.split_r(R1, R2, R0, 3);
    a.set_r(R0, m.sp_buf);
    a.add_r(R0, R0, R2);
    a.ld_r(R2, R0, 0);
    a.set_r(R1, 0x01u64);
    a.xor_r(R2, R2, R1);
    a.st_r(R0, R2, 0);
    a.ld_abs_r(R0, m.sp_buf + 16);
    a.set_r(R1, 0x80u64 << 56);
    a.xor_r(R0, R0, R1);
    a.st_abs_r(m.sp_buf + 16, R0);
    a.call(l.keccak_sp);
    a.ld_abs_e(E0, m.sp_state);
    a.ld_abs_e(E1, m.sp_state + 1);
    a.st_abs_e(m.sub_tmp + 17, E0);
    a.mov_re(R0, E1, 0);
    a.st_abs_r(m.sub_tmp + 18, R0);
    a.set_r(R0, 0);
    a.st_abs_r(m.sub_tmp + 19, R0); // lane = 0
    let lbl_sq_lane = a.new_label();
    a.bind(lbl_sq_lane);
    a.beq_r(R5, R4, lbl_sq_done);
    a.ld_abs_r(R0, m.sub_tmp + 19);
    a.set_r(R1, 4);
    a.beq_r(R0, R1, lbl_sq_outer);
    a.set_r(R1, 3);
    let lbl_not3 = a.new_label();
    let lbl_got_lane = a.new_label();
    a.blt_r(R0, R1, lbl_not3);
    a.ld_abs_r(R0, m.sub_tmp + 18);
    a.jmp(lbl_got_lane);
    a.bind(lbl_not3);
    a.ld_abs_e(E0, m.sub_tmp + 17);
    let lbl_l1 = a.new_label();
    let lbl_l2 = a.new_label();
    a.set_r(R1, 0);
    a.beq_r(R0, R1, lbl_l1);
    a.set_r(R1, 1);
    a.beq_r(R0, R1, lbl_l2);
    a.mov_re(R0, E0, 2);
    a.jmp(lbl_got_lane);
    a.bind(lbl_l1);
    a.mov_re(R0, E0, 0);
    a.jmp(lbl_got_lane);
    a.bind(lbl_l2);
    a.mov_re(R0, E0, 1);
    a.bind(lbl_got_lane);
    a.ld_abs_r(R1, m.sub_tmp + 14);
    let lbl_masked = a.new_label();
    for d in [25u8, 26] {
        let lbl_nd = a.new_label();
        let lbl_isd = a.new_label();
        a.set_r(R2, d as u64);
        a.beq_r(R1, R2, lbl_isd);
        a.jmp(lbl_nd);
        a.bind(lbl_isd);
        a.split_r(R0, R2, R0, d);
        a.jmp(lbl_masked);
        a.bind(lbl_nd);
    }
    a.emit(MicroOp::Fail);
    a.bind(lbl_masked);
    // R0 = candidate q; R1 = pos (m_nodes_pos + 0..cnt), R3 = end (m_nodes_pos + cnt)
    a.set_r(R1, m.m_nodes_pos);
    a.add_r(R3, R1, R5);
    let lbl_find = a.new_label();
    let lbl_insert = a.new_label();
    let lbl_skip_dup = a.new_label();
    a.bind(lbl_find);
    a.beq_r(R1, R3, lbl_insert);
    a.ld_r(R2, R1, 0);
    a.beq_r(R0, R2, lbl_skip_dup);
    a.blt_r(R0, R2, lbl_insert);
    a.add_imm_r(R1, R1, 1);
    a.jmp(lbl_find);
    a.bind(lbl_insert);
    let lbl_sh = a.new_label();
    let lbl_sh_dn = a.new_label();
    a.bind(lbl_sh);
    a.beq_r(R3, R1, lbl_sh_dn);
    a.sub_imm_r(R2, R3, 1);
    a.ld_r(R2, R2, 0);
    a.st_r(R3, R2, 0);
    a.sub_imm_r(R3, R3, 1);
    a.jmp(lbl_sh);
    a.bind(lbl_sh_dn);
    a.st_r(R1, R0, 0);
    a.add_imm_r(R5, R5, 1);
    a.bind(lbl_skip_dup);
    a.ld_abs_r(R0, m.sub_tmp + 19);
    a.add_imm_r(R0, R0, 1);
    a.st_abs_r(m.sub_tmp + 19, R0);
    a.jmp(lbl_sq_lane);
    a.bind(lbl_sq_done);
    a.set_r(R0, 0);
    let lbl_cp_q = a.new_label();
    let lbl_cp_qdn = a.new_label();
    a.bind(lbl_cp_q);
    a.beq_r(R0, R4, lbl_cp_qdn);
    a.ld_r(R3, R0, m.m_nodes_pos);
    a.st_r(R0, R3, m.m_orig_pos);
    a.add_imm_r(R0, R0, 1);
    a.jmp(lbl_cp_q);
    a.bind(lbl_cp_qdn);
    pop_lr(a, m);
    a.ret();

    // verify_merkle: R0 = height, R1 = n_queries, m.sub_tmp + 21 = row_words
    a.bind(l.verify_merkle);
    a.st_abs_r(m.sub_tmp + 22, R0);
    a.st_abs_r(m.sub_tmp + 23, R1);
    push_lr(a, m);
    a.set_r(R0, 0);
    a.st_abs_r(m.sub_tmp + 24, R0);
    let lbl_leaf_lp = a.new_label();
    let lbl_leaf_dn = a.new_label();
    a.bind(lbl_leaf_lp);
    a.ld_abs_r(R0, m.sub_tmp + 24);
    a.ld_abs_r(R1, m.sub_tmp + 23);
    a.beq_r(R0, R1, lbl_leaf_dn);
    a.set_e(E0, [0, 0, 0]);
    for g in 0..9u64 {
        a.st_abs_e(m.m_tmp + g, E0);
    }
    // row_ptr = m.m_row_buf + 96 * q -> R5; rem = row_words -> R4
    a.set_r(R2, 0);
    a.pack_r(R3, R0, R2, 6);
    a.pack_r(R1, R0, R2, 5);
    a.add_r(R5, R1, R3);
    a.add_imm_r(R5, R5, m.m_row_buf);
    a.ld_abs_r(R4, m.sub_tmp + 21); // rem = row_words

    // Fast 17-word Keccak block loop while rem >= 17 (R4 = rem, R5 = row_ptr)
    let lbl_blk17 = a.new_label();
    let lbl_tail17 = a.new_label();
    a.bind(lbl_blk17);
    a.set_r(R1, 17);
    a.blt_r(R4, R1, lbl_tail17);
    a.sub_imm_r(R4, R4, 17);
    for g in 0..5u64 {
        a.emit(MicroOp::ReadProofE { ed: E1 });
        for lane in 0..3u8 {
            a.mov_re(R0, E1, lane);
            a.st_r(R5, R0, 3 * g + lane as u64);
        }
        a.ld_abs_e(E0, m.m_tmp + g);
        a.add_e(E0, E0, E1);
        a.st_abs_e(m.m_tmp + g, E0);
    }
    a.emit(MicroOp::ReadProofU64 { rd: R0 });
    a.st_r(R5, R0, 15);
    a.mov_er(E1, R0);
    a.emit(MicroOp::ReadProofU64 { rd: R0 });
    a.st_r(R5, R0, 16);
    a.ins_lane(E1, R0, 1);
    a.add_imm_r(R5, R5, 17);
    a.ld_abs_e(E0, m.m_tmp + 5);
    a.add_e(E0, E0, E1);
    a.st_abs_e(m.m_tmp + 5, E0);
    a.call(l.keccak_tmp);
    a.jmp(lbl_blk17);

    // Tail (< 17 words): R4 = rem, R5 = row_ptr, R1 = blk_ptr (m.sub_tmp + 35 .. +52)
    a.bind(lbl_tail17);
    a.set_r(R1, m.sub_tmp + 35);
    let lbl_rw_lp = a.new_label();
    let lbl_rw_dn = a.new_label();
    a.bind(lbl_rw_lp);
    a.beq_zero(R4, lbl_rw_dn);
    a.sub_imm_r(R4, R4, 1);
    a.emit(MicroOp::ReadProofU64 { rd: R0 });
    a.st_r(R5, R0, 0);
    a.add_imm_r(R5, R5, 1);
    a.st_r(R1, R0, 0);
    a.add_imm_r(R1, R1, 1);
    a.jmp(lbl_rw_lp);

    a.bind(lbl_rw_dn);
    a.set_r(R0, 0x01u64);
    a.st_r(R1, R0, 0);
    a.add_imm_r(R1, R1, 1);
    a.set_r(R2, m.sub_tmp + 35 + 17);
    let lbl_zpad = a.new_label();
    let lbl_zpad_dn = a.new_label();
    a.bind(lbl_zpad);
    a.beq_r(R1, R2, lbl_zpad_dn);
    a.st_r(R1, R_ZERO, 0);
    a.add_imm_r(R1, R1, 1);
    a.jmp(lbl_zpad);
    a.bind(lbl_zpad_dn);
    a.ld_abs_r(R0, m.sub_tmp + 35 + 16);
    a.set_r(R1, 0x80u64 << 56);
    a.xor_r(R0, R0, R1);
    a.st_abs_r(m.sub_tmp + 35 + 16, R0);
    for g in 0..6u64 {
        let base = m.sub_tmp + 35 + 3 * g;
        a.ld_abs_r(R0, base);
        a.mov_er(E1, R0);
        if 3 * g + 1 < 17 {
            a.ld_abs_r(R0, base + 1);
            a.ins_lane(E1, R0, 1);
        }
        if 3 * g + 2 < 17 {
            a.ld_abs_r(R0, base + 2);
            a.ins_lane(E1, R0, 2);
        }
        a.ld_abs_e(E0, m.m_tmp + g);
        a.add_e(E0, E0, E1);
        a.st_abs_e(m.m_tmp + g, E0);
    }
    a.call(l.keccak_tmp_digest);
    a.ld_abs_r(R0, m.sub_tmp + 24);
    a.ld_abs_e(E0, m.m_tmp);
    a.st_e(R0, E0, m.m_nodes_h0);
    a.ld_abs_r(R2, m.m_tmp + 1);
    a.st_r(R0, R2, m.m_nodes_h1);
    a.add_imm_r(R0, R0, 1);
    a.st_abs_r(m.sub_tmp + 24, R0);
    a.jmp(lbl_leaf_lp);

    // 4-ary Merkle tree bottom-up rounds (plus optional single 2-to-1 root step if height is odd)
    // with ping-pong src_off (0/16) & dst_off (16/0).
    a.bind(lbl_leaf_dn);
    a.ld_abs_r(R0, m.sub_tmp + 22); // height
    a.split_r(R0, R1, R0, 1);       // R0 = height & 1 (has_top_bin), R1 = height >> 1 (num_four)
    a.st_abs_r(m.sub_tmp + 25, R0);
    a.st_abs_r(m.sub_tmp + 22, R1);
    a.set_r(R0, 0);
    a.st_abs_r(m.sub_tmp + 24, R0); // lvl = 0
    a.st_abs_r(m.sub_tmp + 29, R0); // src_off = 0
    a.set_r(R0, 16);
    a.st_abs_r(m.sub_tmp + 30, R0); // dst_off = 16
    let lbl_mlvl_lp = a.new_label();
    let lbl_mlvl_dn = a.new_label();
    a.bind(lbl_mlvl_lp);
    a.ld_abs_r(R0, m.sub_tmp + 24);
    a.ld_abs_r(R1, m.sub_tmp + 22); // num_four
    a.beq_r(R0, R1, lbl_mlvl_dn);
    a.ld_abs_r(R4, m.sub_tmp + 29); // idx_slot = src_off
    a.ld_abs_r(R1, m.sub_tmp + 23); // n_nodes
    a.add_r(R1, R4, R1);
    a.st_abs_r(m.sub_tmp + 26, R1); // idx_end = src_off + n_nodes
    a.ld_abs_r(R5, m.sub_tmp + 30); // dst_slot = dst_off
    let lbl_grp_lp = a.new_label();
    let lbl_grp_dn = a.new_label();
    a.bind(lbl_grp_lp);
    a.ld_abs_r(R1, m.sub_tmp + 26); // idx_end
    a.beq_r(R4, R1, lbl_grp_dn);
    // p = nodes[R4].pos >> 2; store p into dst_slot, keep R2 = p << 2
    a.ld_r(R2, R4, m.m_nodes_pos);
    a.split_r(R0, R3, R2, 2);       // R3 = p = pos >> 2
    a.st_r(R5, R3, m.m_nodes_pos);
    a.set_r(R0, 0);
    a.pack_r(R2, R3, R0, 2);        // R2 = (p << 2) | 0

    let emit_fetch_child = |a: &mut Asm| {
        let lbl_got = a.new_label();
        let lbl_read = a.new_label();
        let lbl_have = a.new_label();
        a.ld_abs_r(R1, m.sub_tmp + 26); // idx_end
        a.beq_r(R4, R1, lbl_read);
        a.ld_r(R3, R4, m.m_nodes_pos);
        a.beq_r(R3, R2, lbl_got);
        a.jmp(lbl_read);
        a.bind(lbl_got);
        a.ld_e(E0, R4, m.m_nodes_h0);
        a.ld_r(R1, R4, m.m_nodes_h1);
        a.add_imm_r(R4, R4, 1);
        a.jmp(lbl_have);
        a.bind(lbl_read);
        a.emit(MicroOp::ReadProofE { ed: E0 });
        a.emit(MicroOp::ReadProofU64 { rd: R1 });
        a.bind(lbl_have);
    };

    // Slot 0 -> m_tmp[0] = E0, E2 = [c0_3, 0, 0]
    emit_fetch_child(a);
    a.st_abs_e(m.m_tmp, E0);
    a.mov_er(E2, R1);
    a.add_imm_r(R2, R2, 1);

    // Slot 1 -> m_tmp[1] = [c0_3, c1_0, c1_1], E2 = [c1_2, c1_3, 0]
    emit_fetch_child(a);
    a.mov_re(R0, E0, 0);
    a.ins_lane(E2, R0, 1);
    a.mov_re(R0, E0, 1);
    a.ins_lane(E2, R0, 2);
    a.st_abs_e(m.m_tmp + 1, E2);
    a.mov_re(R0, E0, 2);
    a.mov_er(E2, R0);
    a.ins_lane(E2, R1, 1);
    a.add_imm_r(R2, R2, 1);

    // Slot 2 -> m_tmp[2] = [c1_2, c1_3, c2_0], m_tmp[3] = [c2_1, c2_2, c2_3]
    emit_fetch_child(a);
    a.mov_re(R0, E0, 0);
    a.ins_lane(E2, R0, 2);
    a.st_abs_e(m.m_tmp + 2, E2);
    a.mov_re(R0, E0, 1);
    a.mov_er(E2, R0);
    a.mov_re(R0, E0, 2);
    a.ins_lane(E2, R0, 1);
    a.ins_lane(E2, R1, 2);
    a.st_abs_e(m.m_tmp + 3, E2);
    a.add_imm_r(R2, R2, 1);

    // Slot 3 -> m_tmp[4] = E0, m_tmp[5] = [c3_3, (0x80<<56)|1, 0]
    emit_fetch_child(a);
    a.st_abs_e(m.m_tmp + 4, E0);
    a.mov_er(E2, R1);
    a.set_r(R0, (0x80u64 << 56) | 1);
    a.ins_lane(E2, R0, 1);
    a.st_abs_e(m.m_tmp + 5, E2);
    a.call(l.keccak_node_4to1);
    a.ld_abs_e(E0, m.m_tmp);
    a.st_e(R5, E0, m.m_nodes_h0);
    a.ld_abs_r(R0, m.m_tmp + 1);
    a.st_r(R5, R0, m.m_nodes_h1);
    a.add_imm_r(R5, R5, 1);
    a.jmp(lbl_grp_lp);

    a.bind(lbl_grp_dn);
    a.ld_abs_r(R0, m.sub_tmp + 30); // old dst_off -> new src_off
    a.sub_r(R5, R5, R0, 0);         // new n_nodes = R5 - dst_off
    a.st_abs_r(m.sub_tmp + 23, R5);
    a.ld_abs_r(R1, m.sub_tmp + 29); // old src_off -> new dst_off
    a.st_abs_r(m.sub_tmp + 29, R0);
    a.st_abs_r(m.sub_tmp + 30, R1);
    a.ld_abs_r(R0, m.sub_tmp + 24);
    a.add_imm_r(R0, R0, 1);
    a.st_abs_r(m.sub_tmp + 24, R0);
    a.jmp(lbl_mlvl_lp);

    a.bind(lbl_mlvl_dn);
    a.ld_abs_r(R0, m.sub_tmp + 25); // has_top_bin
    let lbl_top_dn = a.new_label();
    a.beq_zero(R0, lbl_top_dn);
    // Clear lanes 9..14 (m_tmp[3], m_tmp[4]) dirtied by 4-to-1 before calling keccak_node_2to1
    a.set_e(E0, [0, 0, 0]);
    a.st_abs_e(m.m_tmp + 3, E0);
    a.st_abs_e(m.m_tmp + 4, E0);
    a.set_e(E3, [0, 0x80u64 << 56, 0]);
    a.st_abs_e(m.m_tmp + 5, E3);
    a.ld_abs_r(R4, m.sub_tmp + 29); // src_off
    a.ld_abs_r(R1, m.sub_tmp + 23); // n_nodes (1 or 2)
    a.add_r(R1, R4, R1);            // idx_end
    a.ld_abs_r(R5, m.sub_tmp + 30); // dst_off
    a.ld_e(E0, R4, m.m_nodes_h0);
    a.ld_r(R2, R4, m.m_nodes_h1);
    a.st_abs_r(m.sub_tmp + 54, R2);
    a.ld_r(R2, R4, m.m_nodes_pos);  // pos in {0, 1}
    a.add_imm_r(R4, R4, 1);
    let lbl_top_read = a.new_label();
    let lbl_top_have = a.new_label();
    a.beq_r(R4, R1, lbl_top_read);
    a.ld_e(E1, R4, m.m_nodes_h0);
    a.ld_r(R1, R4, m.m_nodes_h1);
    a.jmp(lbl_top_have);
    a.bind(lbl_top_read);
    a.emit(MicroOp::ReadProofE { ed: E1 });
    a.emit(MicroOp::ReadProofU64 { rd: R1 });
    a.bind(lbl_top_have);
    a.split_r(R0, R3, R2, 1);
    let lbl_top_ord = a.new_label();
    a.beq_zero(R0, lbl_top_ord);
    a.mov_e(E2, E0);
    a.mov_e(E0, E1);
    a.mov_e(E1, E2);
    a.ld_abs_r(R0, m.sub_tmp + 54);
    a.st_abs_r(m.sub_tmp + 54, R1);
    a.add_imm_r(R1, R0, 0);
    a.bind(lbl_top_ord);
    a.st_abs_e(m.m_tmp, E0);
    a.ld_abs_r(R2, m.sub_tmp + 54);
    a.mov_er(E2, R2);
    a.mov_re(R0, E1, 0);
    a.ins_lane(E2, R0, 1);
    a.mov_re(R0, E1, 1);
    a.ins_lane(E2, R0, 2);
    a.st_abs_e(m.m_tmp + 1, E2);
    a.mov_re(R0, E1, 2);
    a.mov_er(E2, R0);
    a.ins_lane(E2, R1, 1);
    a.set_r(R0, 0x01u64);
    a.ins_lane(E2, R0, 2);
    a.st_abs_e(m.m_tmp + 2, E2);
    a.call(l.keccak_node_2to1);
    a.ld_abs_e(E0, m.m_tmp);
    a.st_e(R5, E0, m.m_nodes_h0);
    a.ld_abs_r(R0, m.m_tmp + 1);
    a.st_r(R5, R0, m.m_nodes_h1);
    a.set_r(R0, 1);
    a.st_abs_r(m.sub_tmp + 23, R0); // n_nodes = 1
    a.st_abs_r(m.sub_tmp + 29, R5); // src_off = dst_off
    a.bind(lbl_top_dn);
    a.ld_abs_r(R0, m.sub_tmp + 23);
    a.set_r(R1, 1);
    a.emit(MicroOp::AssertEqR { rs1: R0, rs2: R1 });
    a.ld_abs_r(R2, m.sub_tmp + 29); // final src_off
    a.ld_e(E0, R2, m.m_nodes_h0);
    a.ld_abs_e(E1, m.cur_root_0);
    a.emit(MicroOp::AssertEqE { es1: E0, es2: E1 });
    a.ld_r(R0, R2, m.m_nodes_h1);
    a.ld_abs_r(R1, m.cur_root_1);
    a.emit(MicroOp::AssertEqR { rs1: R0, rs2: R1 });
    pop_lr(a, m);
    a.ret();
}

fn emit_field_and_sumcheck(a: &mut Asm, m: &RamMap, l: &Labels) {
    // poly_eval: R0 = coeffs_ptr, R1 = len (>0), E0 = x -> returns E0
    a.bind(l.poly_eval);
    a.mov_e(E1, E0); // E1 = x
    a.sub_imm_r(R1, R1, 1);
    a.add_r(R2, R0, R1);
    a.ld_e(E0, R2, 0); // acc = coeffs[len - 1]
    let lbl_pe_lp = a.new_label();
    let lbl_pe_dn = a.new_label();
    a.bind(lbl_pe_lp);
    a.beq_zero(R1, lbl_pe_dn);
    a.sub_imm_r(R1, R1, 1);
    a.mul_e(E0, E0, E1);
    a.add_r(R2, R0, R1);
    a.ld_e(E2, R2, 0);
    a.add_e(E0, E0, E2);
    a.jmp(lbl_pe_lp);
    a.bind(lbl_pe_dn);
    a.ret();

    // dot: R0 = a_ptr, R1 = b_ptr, R2 = len -> returns E0
    a.bind(l.dot);
    a.set_e(E0, [0, 0, 0]);
    let lbl_dt_lp = a.new_label();
    let lbl_dt_dn = a.new_label();
    a.bind(lbl_dt_lp);
    a.beq_zero(R2, lbl_dt_dn);
    a.ld_e(E1, R0, 0);
    a.ld_e(E2, R1, 0);
    a.mul_e(E1, E1, E2);
    a.add_e(E0, E0, E1);
    a.add_imm_r(R0, R0, 1);
    a.add_imm_r(R1, R1, 1);
    a.sub_imm_r(R2, R2, 1);
    a.jmp(lbl_dt_lp);
    a.bind(lbl_dt_dn);
    a.ret();

    // eq_eval: R0 = a_ptr, R1 = b_ptr, R2 = len -> returns E0
    a.bind(l.eq_eval);
    a.set_e(E0, [1, 0, 0]);
    let lbl_ee_lp = a.new_label();
    let lbl_ee_dn = a.new_label();
    a.bind(lbl_ee_lp);
    a.beq_zero(R2, lbl_ee_dn);
    a.ld_e(E1, R0, 0);
    a.ld_e(E2, R1, 0);
    a.add_e(E1, E1, E2);
    a.add1_e(E1, E1);
    a.mul_e(E0, E0, E1);
    a.add_imm_r(R0, R0, 1);
    a.add_imm_r(R1, R1, 1);
    a.sub_imm_r(R2, R2, 1);
    a.jmp(lbl_ee_lp);
    a.bind(lbl_ee_dn);
    a.ret();

    // eq_kernel_n: R0 = n_vars, R1 = limit, R2 = pt_addr, m.sub_tmp+44 = dst_addr (leaf: uses R4, R5)
    a.bind(l.eq_kernel_n);
    a.st_abs_r(m.sub_tmp + 40, R0); // n_vars
    a.st_abs_r(m.sub_tmp + 41, R1); // limit
    a.st_abs_r(m.sub_tmp + 42, R2); // pt_addr
    a.ld_abs_r(R4, m.sub_tmp + 44); // out_base
    a.set_e(E0, [1, 0, 0]);
    a.st_e(R4, E0, 0);              // out[0] = 1
    a.set_r(R0, 0);
    a.st_abs_r(m.sub_tmp + 45, R0); // k = 0
    a.set_r(R0, 1);
    a.st_abs_r(m.sub_tmp + 46, R0); // half = 1
    let lbl_ek_k = a.new_label();
    let lbl_ek_dn = a.new_label();
    a.bind(lbl_ek_k);
    a.ld_abs_r(R0, m.sub_tmp + 45);
    a.ld_abs_r(R1, m.sub_tmp + 40);
    a.beq_r(R0, R1, lbl_ek_dn);
    a.ld_abs_r(R1, m.sub_tmp + 42);
    a.add_r(R1, R1, R0);
    a.ld_e(E3, R1, 0);              // E3 = r = pt[k]
    a.ld_abs_r(R0, m.sub_tmp + 46); // half
    a.ld_abs_r(R1, m.sub_tmp + 41); // cap
    let lbl_branch_hi = a.new_label();
    a.blt_r(R0, R1, lbl_branch_hi);
    // half >= cap: out[0..cap] *= (1 + r); R2 = ptr, R5 = end
    a.add1_e(E3, E3);
    a.add_imm_r(R2, R4, 0);
    a.add_r(R5, R4, R1);
    let lbl_lo_lp = a.new_label();
    let lbl_next_k = a.new_label();
    a.bind(lbl_lo_lp);
    a.beq_r(R2, R5, lbl_next_k);
    a.ld_e(E0, R2, 0);
    a.mul_e(E0, E0, E3);
    a.st_e(R2, E0, 0);
    a.add_imm_r(R2, R2, 1);
    a.jmp(lbl_lo_lp);

    a.bind(lbl_branch_hi);
    // hi_len = min(cap - half, half) -> R2
    a.sub_r(R2, R1, R0, 0); // cap - half
    let lbl_got_hl = a.new_label();
    a.blt_r(R2, R0, lbl_got_hl);
    a.add_imm_r(R2, R0, 0);
    a.bind(lbl_got_hl);
    // R2 = hi_len; loop R2 = p0 (R4..R4+hi_len), R1 = p1 (R4+half..)
    a.split_r(R5, R1, R2, 1); // R5 = hi_len & 1 (do NOT clobber R3=LR!)
    let lbl_hi_even = a.new_label();
    let lbl_hi_lp = a.new_label();
    let lbl_hi_lp2 = a.new_label();
    let lbl_hi_rem = a.new_label();
    a.beq_zero(R5, lbl_hi_even);
    a.add_r(R5, R4, R2);    // end_hi = out_base + hi_len
    a.add_imm_r(R2, R4, 0); // p0 = out_base
    a.add_r(R1, R4, R0);    // p1 = out_base + half
    a.bind(lbl_hi_lp);
    a.beq_r(R2, R5, lbl_hi_rem);
    a.ld_e(E0, R2, 0);
    a.mul_e(E1, E0, E3);
    a.add_e(E0, E0, E1);
    a.st_e(R2, E0, 0);
    a.st_e(R1, E1, 0);
    a.add_imm_r(R2, R2, 1);
    a.add_imm_r(R1, R1, 1);
    a.jmp(lbl_hi_lp);

    a.bind(lbl_hi_even);
    a.add_r(R5, R4, R2);    // end_hi = out_base + hi_len
    a.add_imm_r(R2, R4, 0); // p0 = out_base
    a.add_r(R1, R4, R0);    // p1 = out_base + half
    a.bind(lbl_hi_lp2);
    a.beq_r(R2, R5, lbl_hi_rem);
    a.ld_e(E0, R2, 0);
    a.mul_e(E1, E0, E3);
    a.add_e(E0, E0, E1);
    a.st_e(R2, E0, 0);
    a.st_e(R1, E1, 0);
    a.ld_e(E0, R2, 1);
    a.mul_e(E1, E0, E3);
    a.add_e(E0, E0, E1);
    a.st_e(R2, E0, 1);
    a.st_e(R1, E1, 1);
    a.add_imm_r(R2, R2, 2);
    a.add_imm_r(R1, R1, 2);
    a.jmp(lbl_hi_lp2);

    a.bind(lbl_hi_rem);
    // R2 = out_base + hi_len, R5 = out_base + half
    a.add_r(R5, R4, R0);
    a.add1_e(E3, E3); // 1 + r
    let lbl_rem_lp = a.new_label();
    a.bind(lbl_rem_lp);
    a.beq_r(R2, R5, lbl_next_k);
    a.ld_e(E0, R2, 0);
    a.mul_e(E0, E0, E3);
    a.st_e(R2, E0, 0);
    a.add_imm_r(R2, R2, 1);
    a.jmp(lbl_rem_lp);

    a.bind(lbl_next_k);
    a.ld_abs_r(R0, m.sub_tmp + 45);
    a.add_imm_r(R0, R0, 1);
    a.st_abs_r(m.sub_tmp + 45, R0);
    a.ld_abs_r(R0, m.sub_tmp + 46);
    a.add_r(R0, R0, R0);
    a.st_abs_r(m.sub_tmp + 46, R0);
    a.jmp(lbl_ek_k);
    a.bind(lbl_ek_dn);
    a.ret();

    // verify_sc: E0 = claim, R0 = count (3..=5), R1 = n_rounds -> outputs E0 = final_claim, sc_pt[0..n_rounds]
    // R4 = round, R5 = n_rounds (note: next_e, sample_one, poly_eval never touch R4, R5 or E2, E3!)
    a.bind(l.verify_sc);
    a.st_abs_e(m.sub_tmp + 48, E0); // claim
    a.st_abs_r(m.sub_tmp + 49, R0); // count
    a.add_imm_r(R5, R1, 0);         // n_rounds
    a.set_r(R4, 0);                 // round = 0
    push_lr(a, m);
    a.set_r(R1, 3);
    let lbl_sc_gen = a.new_label();
    let lbl_sc3_lp = a.new_label();
    a.beq_r(R0, R1, lbl_sc3_lp);
    a.jmp(lbl_sc_gen);

    // `count == 4` vs `count == 5` fast paths (all Stage 1 sumchecks have count in {3, 4, 5})
    let lbl_sc_dn = a.new_label();
    let emit_unrolled_sc = |a: &mut Asm, cnt: u64, loop_lbl: usize| {
        a.bind(loop_lbl);
        a.beq_r(R4, R5, lbl_sc_dn);
        a.ld_r(R1, R4, m.sc_is_eq);
        let lbl_none = a.new_label();
        let lbl_eval = a.new_label();
        a.beq_zero(R1, lbl_none);
        // Some(eq_r): read c1..c_{cnt-1}, accumulate sum in E2
        a.set_e(E2, [0, 0, 0]);
        for c in 1..cnt {
            a.call(l.next_e);
            a.st_abs_e(m.sc_coeffs + c, E0);
            a.add_e(E2, E2, E0);
        }
        a.ld_e(E1, R4, m.sc_eqs);
        a.mul_e(E0, E2, E1);
        a.ld_abs_e(E1, m.sub_tmp + 48); // claim
        a.add_e(E0, E0, E1);
        a.st_abs_e(m.sc_coeffs, E0);
        a.jmp(lbl_eval);

        // None: read c0, read c2..c_{cnt-1}, c1 = claim + sum(tail)
        a.bind(lbl_none);
        a.call(l.next_e);
        a.st_abs_e(m.sc_coeffs, E0);
        a.ld_abs_e(E2, m.sub_tmp + 48); // claim
        for c in 2..cnt {
            a.call(l.next_e);
            a.st_abs_e(m.sc_coeffs + c, E0);
            a.add_e(E2, E2, E0);
        }
        a.st_abs_e(m.sc_coeffs + 1, E2);

        a.bind(lbl_eval);
        a.call(l.sample_one); // E0 = r
        a.st_e(R4, E0, m.sc_pt);
        a.ld_abs_e(E1, m.sc_coeffs + cnt - 1);
        for c in (0..cnt - 1).rev() {
            a.mul_e(E1, E1, E0);
            a.ld_abs_e(E2, m.sc_coeffs + c);
            a.add_e(E1, E1, E2);
        }
        a.st_abs_e(m.sub_tmp + 48, E1);
        a.add_imm_r(R4, R4, 1);
        a.jmp(loop_lbl);
    };

    // Specialized `count == 3` loop (zero `sc_coeffs` RAM ops, E3 = c2, E2 = c1, sub_tmp+52 = c0)
    a.bind(lbl_sc3_lp);
    a.beq_r(R4, R5, lbl_sc_dn);
    a.ld_r(R1, R4, m.sc_is_eq);
    let lbl_c3_none = a.new_label();
    let lbl_c3_eval = a.new_label();
    a.beq_zero(R1, lbl_c3_none);
    a.call(l.next_e); a.mov_e(E2, E0); // c1
    a.call(l.next_e); a.mov_e(E3, E0); // c2
    a.add_e(E0, E2, E3);
    a.ld_e(E1, R4, m.sc_eqs);
    a.mul_e(E0, E0, E1);
    a.ld_abs_e(E1, m.sub_tmp + 48);
    a.add_e(E0, E0, E1);
    a.st_abs_e(m.sub_tmp + 52, E0); // c0
    a.jmp(lbl_c3_eval);
    a.bind(lbl_c3_none);
    a.call(l.next_e);
    a.st_abs_e(m.sub_tmp + 52, E0); // c0
    a.call(l.next_e); a.mov_e(E3, E0); // c2
    a.ld_abs_e(E2, m.sub_tmp + 48);
    a.add_e(E2, E2, E3); // c1 = claim + c2
    a.bind(lbl_c3_eval);
    a.call(l.sample_one); // r in E0 (E2, E3 preserved!)
    a.st_e(R4, E0, m.sc_pt);
    a.mul_e(E3, E3, E0);
    a.add_e(E3, E3, E2);
    a.mul_e(E3, E3, E0);
    a.ld_abs_e(E1, m.sub_tmp + 52);
    a.add_e(E3, E3, E1);
    a.st_abs_e(m.sub_tmp + 48, E3);
    a.add_imm_r(R4, R4, 1);
    a.jmp(lbl_sc3_lp);

    a.bind(lbl_sc_gen);
    let lbl_sc4_lp = a.new_label();
    let lbl_sc5_lp = a.new_label();
    a.set_r(R1, 4);
    a.beq_r(R0, R1, lbl_sc4_lp);
    a.set_r(R1, 5);
    a.beq_r(R0, R1, lbl_sc5_lp);
    a.emit(MicroOp::Fail);
    emit_unrolled_sc(a, 4, lbl_sc4_lp);
    emit_unrolled_sc(a, 5, lbl_sc5_lp);

    a.bind(lbl_sc_dn);
    a.ld_abs_e(E0, m.sub_tmp + 48);
    pop_lr(a, m);
    a.ret();

    // ml_eval: R0 = evals_ptr, R1 = n_vars, R2 = pt_ptr -> returns E0 (uses karat_ws[0..128])
    a.bind(l.ml_eval);
    a.mov_er(E0, R2);
    a.st_abs_r(m.sub_tmp + 39, R0); // evals_ptr
    a.st_abs_r(m.sub_tmp + 40, R1); // n_vars
    a.mov_re(R0, E0, 0);
    a.st_abs_r(m.sub_tmp + 41, R0); // pt_ptr
    push_lr(a, m);
    a.ld_abs_r(R0, m.sub_tmp + 39);
    a.ld_abs_r(R1, m.sub_tmp + 40);
    // Copy 2^n_vars into karat_ws
    a.set_r(R2, 1);
    let lbl_p2 = a.new_label();
    let lbl_p2_dn = a.new_label();
    a.bind(lbl_p2);
    a.set_r(R3, 0);
    a.beq_r(R1, R3, lbl_p2_dn);
    a.add_r(R2, R2, R2);
    a.set_r(R3, 1);
    a.sub_r(R1, R1, R3, 0);
    a.jmp(lbl_p2);
    a.bind(lbl_p2_dn);
    a.add_imm_r(R1, R2, 0);
    a.st_abs_r(m.sub_tmp + 42, R1); // len
    a.ld_abs_r(R2, m.sub_tmp + 42);
    a.set_r(R1, 0);
    let lbl_cp = a.new_label();
    let lbl_cp_dn = a.new_label();
    a.bind(lbl_cp);
    a.beq_r(R1, R2, lbl_cp_dn);
    a.add_r(R3, R0, R1);
    a.ld_e(E0, R3, 0);
    a.set_r(R3, m.karat_ws);
    a.add_r(R3, R3, R1);
    a.st_e(R3, E0, 0);
    a.add_imm_r(R1, R1, 1);
    a.jmp(lbl_cp);
    a.bind(lbl_cp_dn);
    a.set_r(R0, 0);
    a.st_abs_r(m.sub_tmp + 43, R0); // var = 0
    let lbl_ml_v = a.new_label();
    let lbl_ml_dn = a.new_label();
    a.bind(lbl_ml_v);
    a.ld_abs_r(R0, m.sub_tmp + 43);
    a.ld_abs_r(R1, m.sub_tmp + 40);
    a.beq_r(R0, R1, lbl_ml_dn);
    a.ld_abs_r(R1, m.sub_tmp + 41);
    a.add_r(R1, R1, R0);
    a.ld_e(E3, R1, 0); // r
    a.ld_abs_r(R0, m.sub_tmp + 42);
    a.split_r(R1, R0, R0, 1); // half = len / 2
    a.st_abs_r(m.sub_tmp + 42, R0);
    a.set_r(R1, 0); // i = 0
    let lbl_ml_i = a.new_label();
    let lbl_ml_idn = a.new_label();
    a.bind(lbl_ml_i);
    a.beq_r(R1, R0, lbl_ml_idn);
    a.add_r(R2, R1, R1); // 2i
    a.add_imm_r(R2, R2, m.karat_ws);
    a.ld_e(E0, R2, 0);
    a.ld_e(E1, R2, 1);
    a.add_e(E1, E0, E1);
    a.mul_e(E1, E1, E3);
    a.add_e(E0, E0, E1);
    a.set_r(R2, m.karat_ws);
    a.add_r(R2, R2, R1);
    a.st_e(R2, E0, 0);
    a.add_imm_r(R1, R1, 1);
    a.jmp(lbl_ml_i);
    a.bind(lbl_ml_idn);
    a.ld_abs_r(R0, m.sub_tmp + 43);
    a.add_imm_r(R0, R0, 1);
    a.st_abs_r(m.sub_tmp + 43, R0);
    a.jmp(lbl_ml_v);
    a.bind(lbl_ml_dn);
    a.ld_abs_e(E0, m.karat_ws);
    pop_lr(a, m);
    a.ret();

    // karat64_corr: computes k_corr[0..64] from k_eq_z[0..64] and k_slices[0..64] via 4-level Karatsuba -> karat4
    a.bind(l.karat64_corr);
    push_lr(a, m);
    // Reverse k_eq_z into k_ra[z] = k_eq_z[63 - z]
    a.set_r(R0, 0);
    a.set_r(R1, 64);
    let lbl_rev = a.new_label();
    let lbl_rev_dn = a.new_label();
    a.bind(lbl_rev);
    a.beq_r(R0, R1, lbl_rev_dn);
    a.set_r(R2, 63);
    a.sub_r(R2, R2, R0, 0);
    a.ld_e(E0, R2, m.k_eq_z);
    a.st_e(R0, E0, m.k_ra);
    a.add_imm_r(R0, R0, 1);
    a.jmp(lbl_rev);
    a.bind(lbl_rev_dn);

    let lbl_karat4 = a.new_label();
    let lbl_karat8 = a.new_label();
    let lbl_karat16 = a.new_label();
    let lbl_karat32 = a.new_label();
    let lbl_karat64 = a.new_label();

    a.set_r(R0, m.k_ra);
    a.set_r(R1, m.k_slices);
    a.set_r(R2, m.k_prod128);
    a.call(lbl_karat64);

    // k_corr[0] = k_prod128[63]; k_corr[k] = k_prod128[63 + k] + k_prod128[k - 1] for k = 1..64
    a.ld_abs_e(E0, m.k_prod128 + 63);
    a.st_abs_e(m.k_corr, E0);
    a.set_r(R0, 1);
    a.set_r(R1, 64);
    let lbl_red = a.new_label();
    let lbl_red_dn = a.new_label();
    a.bind(lbl_red);
    a.beq_r(R0, R1, lbl_red_dn);
    a.ld_e(E0, R0, m.k_prod128 + 63);
    a.ld_e(E1, R0, m.k_prod128 - 1);
    a.add_e(E0, E0, E1);
    a.st_e(R0, E0, m.k_corr);
    a.add_imm_r(R0, R0, 1);
    a.jmp(lbl_red);
    a.bind(lbl_red_dn);
    pop_lr(a, m);
    a.ret();

    let emit_karat_level = |a: &mut Asm, my_lbl: usize, sub_lbl: usize, n: u64, ws_off: u64| {
        let h = n / 2;
        let ws_save = m.karat_ws + ws_off;
        let ws_a = ws_save + 3;
        let ws_b = ws_a + h;
        let ws_mid = ws_b + h;
        let ws_lo_hi = ws_mid + (n - 1);
        a.bind(my_lbl);
        a.st_abs_r(ws_save, R0);
        a.st_abs_r(ws_save + 1, R1);
        a.st_abs_r(ws_save + 2, R2);
        push_lr(a, m);
        a.ld_abs_r(R1, ws_save + 1);
        a.ld_abs_r(R2, ws_save + 2);
        a.call(sub_lbl); // lo -> o[0..n-1]

        a.ld_abs_r(R0, ws_save); a.add_imm_r(R0, R0, h);
        a.ld_abs_r(R1, ws_save + 1); a.add_imm_r(R1, R1, h);
        a.ld_abs_r(R2, ws_save + 2); a.add_imm_r(R2, R2, n);
        a.call(sub_lbl); // hi -> o[n..2n-1]

        // ws_a[i] = a[i] + a[h+i], ws_b[i] = b[i] + b[h+i]
        a.ld_abs_r(R0, ws_save);
        a.ld_abs_r(R1, ws_save + 1);
        a.set_r(R4, 0);
        a.set_r(R5, h);
        let lbl_sum = a.new_label();
        let lbl_sum_dn = a.new_label();
        a.bind(lbl_sum);
        a.beq_r(R4, R5, lbl_sum_dn);
        a.ld_e(E0, R0, 0); a.ld_e(E1, R0, h); a.add_e(E0, E0, E1); a.st_e(R4, E0, ws_a);
        a.ld_e(E0, R1, 0); a.ld_e(E1, R1, h); a.add_e(E0, E0, E1); a.st_e(R4, E0, ws_b);
        a.add_imm_r(R0, R0, 1);
        a.add_imm_r(R1, R1, 1);
        a.add_imm_r(R4, R4, 1);
        a.jmp(lbl_sum);
        a.bind(lbl_sum_dn);

        a.set_r(R0, ws_a);
        a.set_r(R1, ws_b);
        a.set_r(R2, ws_mid);
        a.call(sub_lbl); // mid -> ws_mid[0..n-1]

        a.ld_abs_r(R2, ws_save + 2); // o_ptr
        a.set_e(E0, [0, 0, 0]);
        a.st_e(R2, E0, n - 1); // o[n-1] = 0

        // Save o[h..n-1] into ws_lo_hi[0..h-1]
        a.set_r(R4, 0);
        a.set_r(R5, h - 1);
        a.add_imm_r(R0, R2, h);
        let lbl_sv = a.new_label();
        let lbl_sv_dn = a.new_label();
        a.bind(lbl_sv);
        a.beq_r(R4, R5, lbl_sv_dn);
        a.ld_e(E0, R0, 0);
        a.st_e(R4, E0, ws_lo_hi);
        a.add_imm_r(R0, R0, 1);
        a.add_imm_r(R4, R4, 1);
        a.jmp(lbl_sv);
        a.bind(lbl_sv_dn);

        // Pass 1: o[h + k] += o[k] + o[n + k] + ws_mid[k] for k = 0..h
        a.set_r(R4, 0);
        a.set_r(R5, h);
        a.add_imm_r(R0, R2, 0); // p = o_ptr + k
        let lbl_p1 = a.new_label();
        let lbl_p1_dn = a.new_label();
        a.bind(lbl_p1);
        a.beq_r(R4, R5, lbl_p1_dn);
        a.ld_e(E0, R0, 0);
        a.ld_e(E1, R0, h);
        a.add_e(E0, E0, E1);
        a.ld_e(E1, R0, n);
        a.add_e(E0, E0, E1);
        a.ld_e(E1, R4, ws_mid);
        a.add_e(E0, E0, E1);
        a.st_e(R0, E0, h);
        a.add_imm_r(R0, R0, 1);
        a.add_imm_r(R4, R4, 1);
        a.jmp(lbl_p1);
        a.bind(lbl_p1_dn);

        // Pass 2: o[n + k] += ws_lo_hi[k] + o[n + h + k] + ws_mid[h + k] for k = 0..(h - 1)
        a.set_r(R4, 0);
        a.set_r(R5, h - 1);
        a.add_imm_r(R0, R2, n); // p = o_ptr + n + k
        let lbl_p2 = a.new_label();
        let lbl_p2_dn = a.new_label();
        a.bind(lbl_p2);
        a.beq_r(R4, R5, lbl_p2_dn);
        a.ld_e(E0, R4, ws_lo_hi);
        a.ld_e(E1, R0, 0);
        a.add_e(E0, E0, E1);
        a.ld_e(E1, R0, h);
        a.add_e(E0, E0, E1);
        a.ld_e(E1, R4, ws_mid + h);
        a.add_e(E0, E0, E1);
        a.st_e(R0, E0, 0);
        a.add_imm_r(R0, R0, 1);
        a.add_imm_r(R4, R4, 1);
        a.jmp(lbl_p2);
        a.bind(lbl_p2_dn);

        pop_lr(a, m);
        a.ret();
    };
    emit_karat_level(a, lbl_karat8, lbl_karat4, 8, 55);
    emit_karat_level(a, lbl_karat16, lbl_karat8, 16, 76);
    emit_karat_level(a, lbl_karat32, lbl_karat16, 32, 117);
    emit_karat_level(a, lbl_karat64, lbl_karat32, 64, 198);

    // Leaf `karat4`: R0 = a_ptr, R1 = b_ptr, R2 = o_ptr (uses karat_ws+45..54, sub_tmp+54..57)
    a.bind(lbl_karat4);
    let emit_mul2 = |a: &mut Asm, ap: u64, bp: u64, op: u64| {
        a.ld_e(E0, R0, ap);
        a.ld_e(E1, R1, bp);
        a.mul_e(E2, E0, E1);
        a.st_e(R2, E2, op); // p0
        a.ld_e(E0, R0, ap + 1);
        a.ld_e(E1, R1, bp + 1);
        a.mul_e(E3, E0, E1);
        a.st_e(R2, E3, op + 2); // p2
        a.add_e(E2, E2, E3);    // p0 + p2
        a.ld_e(E3, R0, ap);
        a.add_e(E0, E0, E3);    // a0 + a1
        a.ld_e(E3, R1, bp);
        a.add_e(E1, E1, E3);    // b0 + b1
        a.mul_e(E0, E0, E1);
        a.add_e(E0, E0, E2);
        a.st_e(R2, E0, op + 1); // p1
    };
    emit_mul2(a, 0, 0, 0); // lo -> o[0..3]
    emit_mul2(a, 2, 2, 4); // hi -> o[4..7]
    a.st_abs_r(m.sub_tmp + 56, R2); // save o_ptr
    for i in 0..2u64 {
        a.ld_e(E0, R0, i);
        a.ld_e(E1, R0, i + 2);
        a.add_e(E0, E0, E1);
        a.st_abs_e(m.karat_ws + 48 + i, E0);
        a.ld_e(E0, R1, i);
        a.ld_e(E1, R1, i + 2);
        a.add_e(E0, E0, E1);
        a.st_abs_e(m.karat_ws + 50 + i, E0);
    }
    a.set_r(R0, m.karat_ws + 48);
    a.set_r(R1, m.karat_ws + 50);
    a.set_r(R2, m.karat_ws + 45);
    emit_mul2(a, 0, 0, 0); // mid -> ws+45..48
    a.ld_abs_r(R2, m.sub_tmp + 56); // restore o_ptr
    // Save old o[2] (lo[2]) -> ws+52, old o[4] (hi[0]) -> ws+53
    a.ld_e(E0, R2, 2); a.st_abs_e(m.karat_ws + 52, E0);
    a.ld_e(E1, R2, 4); a.st_abs_e(m.karat_ws + 53, E1);
    // o[2] = lo[2](ws+52) + mid[0](ws+45) + lo[0](o[0]) + hi[0](ws+53)
    a.ld_abs_e(E2, m.karat_ws + 45);
    a.add_e(E0, E0, E2);
    a.ld_e(E2, R2, 0);
    a.add_e(E0, E0, E2);
    a.add_e(E0, E0, E1);
    a.st_e(R2, E0, 2);
    // o[3] = mid[1](ws+46) + lo[1](o[1]) + hi[1](o[5])
    a.ld_abs_e(E0, m.karat_ws + 46);
    a.ld_e(E2, R2, 1);
    a.add_e(E0, E0, E2);
    a.ld_e(E2, R2, 5);
    a.add_e(E0, E0, E2);
    a.st_e(R2, E0, 3);
    // o[4] = hi[0](ws+53) + mid[2](ws+47) + lo[2](ws+52) + hi[2](o[6])
    a.ld_abs_e(E0, m.karat_ws + 53);
    a.ld_abs_e(E2, m.karat_ws + 47);
    a.add_e(E0, E0, E2);
    a.ld_abs_e(E2, m.karat_ws + 52);
    a.add_e(E0, E0, E2);
    a.ld_e(E2, R2, 6);
    a.add_e(E0, E0, E2);
    a.st_e(R2, E0, 4);
    a.ret();
}

fn s1_sel_offsets() -> ([[usize; S1_N_TABLES]; 3], usize) {
    let (push_b, pull_b, cnt_b, _, _) = s1_build_bus_blocks(19, 18);
    let mut sel_offsets = [[0usize; S1_N_TABLES]; 3];
    let mut c = 0usize;
    for (side_idx, side) in [&push_b, &pull_b, &cnt_b].into_iter().enumerate() {
        let mut per_t = [0usize; S1_N_TABLES];
        for blk in side {
            if let Some(t) = blk.owner { per_t[t] += 1; }
        }
        for t in 0..S1_N_TABLES {
            sel_offsets[side_idx][t] = c;
            c += per_t[t];
        }
    }
    (sel_offsets, c)
}

/// Emit static DAG computing `eq_above_memo` for all blocks and accumulating `bus_totals` + storing `table_sels`!
fn emit_bus_totals_and_sels(a: &mut Asm, m: &RamMap, l: &Labels, log_mem: usize) {
    let (push, pull, count, offs, gkr_depth) = s1_build_bus_blocks(log_mem, 18);
    assert_eq!(gkr_depth, 21);
    let paddings: [Vec<u64>; S1_N_TABLES] = std::array::from_fn(s1_table_padding);

    // 1. Compute static `eq_above_memo` DAG for all `(from_bit, sel_bits)` needed across all 3 sides!
    // Precompute `pt0[b] = 1 + bus_point[b]` and `pt1[b] = bus_point[b]` (`b = 0..21`) in tmp+0..21 / bus_point!
    for b in 0..21u64 {
        a.ld_abs_e(E0, m.bus_point + b);
        a.add1_e(E0, E0);
        a.st_abs_e(m.tmp + b, E0);
    }
    let mut memo_slot: HashMap<(usize, usize), u64> = HashMap::new();
    let mut next_slot = 0u64;
    fn alloc_eq_above(
        a: &mut Asm,
        m: &RamMap,
        from_bit: usize,
        sel_bits: usize,
        memo: &mut HashMap<(usize, usize), u64>,
        next_slot: &mut u64,
    ) -> u64 {
        if from_bit >= 21 {
            return u64::MAX; // constant 1
        }
        if let Some(&s) = memo.get(&(from_bit, sel_bits)) {
            return s;
        }
        let tail = alloc_eq_above(a, m, from_bit + 1, sel_bits >> 1, memo, next_slot);
        let bit_addr = if (sel_bits & 1) == 0 {
            m.tmp + from_bit as u64
        } else {
            m.bus_point + from_bit as u64
        };
        let dst = m.eq_suf_out + *next_slot;
        *next_slot += 1;
        assert!(*next_slot <= 1024);
        a.ld_abs_e(E0, bit_addr);
        if tail != u64::MAX {
            a.ld_abs_e(E1, tail);
            a.mul_e(E0, E0, E1);
        }
        a.st_abs_e(dst, E0);
        memo.insert((from_bit, sel_bits), dst);
        dst
    }

    // 2. Compute `pad_weights[0..5]` dynamically into `tmp+22..27`
    for t in 0..S1_N_TABLES {
        let tau = S1_TABLE_TAUS[t];
        a.ld_abs_r(R0, m.hdr_rows + t as u64);
        a.set_e(E0, [1, 0, 0]); // low = 1
        for k in 0..tau {
            a.split_r(R1, R0, R0, 1); // R1 = bk, R0 >>= 1
            a.ld_abs_e(E1, m.bus_point + k as u64); // r
            let lbl_bk1 = a.new_label();
            let lbl_bk_dn = a.new_label();
            a.set_r(R2, 1);
            a.beq_r(R1, R2, lbl_bk1);
            // bk == 0: low = r + (1 + r) * low
            a.add1_e(E2, E1);
            a.mul_e(E0, E0, E2);
            a.add_e(E0, E0, E1);
            a.jmp(lbl_bk_dn);
            a.bind(lbl_bk1);
            // bk == 1: low = r * low
            a.mul_e(E0, E0, E1);
            a.bind(lbl_bk_dn);
        }
        // Check bit `tau` of rows[t]
        a.split_r(R1, R0, R0, 1);
        let lbl_pw_ok = a.new_label();
        a.set_r(R2, 0);
        a.beq_r(R1, R2, lbl_pw_ok);
        a.set_e(E0, [0, 0, 0]);
        a.bind(lbl_pw_ok);
        a.st_abs_e(m.tmp + 22 + t as u64, E0);
    }

    // 3. Framework tuple fingerprints (`push_fw[0..3]`, `pull_fw[0..3]`) into `tmp+27..33`
    // Compute mem_index, bc_index -> store into tmp+33, tmp+34
    let emit_index_mle = |a: &mut Asm, pt_base: u64, len: usize, dst: u64| {
        a.set_e(E0, [1, 0, 0]);
        let mut gp = 2u64;
        for i in 0..len {
            a.ld_abs_e(E1, pt_base + i as u64);
            a.set_r(R0, 1 ^ gp); // 1 + gp in K
            a.mul_ek(E1, E1, R0);
            a.add1_e(E1, E1);
            a.mul_e(E0, E0, E1);
            gp = f64_mul(gp, gp);
        }
        a.st_abs_e(dst, E0);
    };
    emit_index_mle(a, m.bus_point, log_mem, m.tmp + 33); // mem_index
    emit_index_mle(a, m.bus_point, 18, m.tmp + 34);      // bc_index

    let final_pc = s1_gpow((1u64 << 18) - 1);
    let emit_eval_fw = |a: &mut Asm, is_pull: bool, out_base: u64| {
        // f_st = w[0]*1 + w[1]*pc + w[2]*1
        a.ld_abs_e(E0, m.bus_weights);
        a.ld_abs_e(E1, m.bus_weights + 2);
        a.add_e(E0, E0, E1);
        a.ld_abs_e(E1, m.bus_weights + 1);
        if is_pull {
            a.set_r(R0, final_pc);
            a.mul_ek(E1, E1, R0);
        }
        a.add_e(E0, E0, E1);
        a.st_abs_e(out_base, E0);

        // f_mem = w[0]*2 + w[1]*mem_index + w[2]*mem_cnt + w[3..6].dot(mem[0..3])
        a.ld_abs_e(E0, m.bus_weights);
        a.set_r(R0, 2);
        a.mul_ek(E0, E0, R0);
        a.ld_abs_e(E1, m.bus_weights + 1);
        a.ld_abs_e(E2, m.tmp + 33);
        a.mul_e(E1, E1, E2);
        a.add_e(E0, E0, E1);
        a.ld_abs_e(E1, m.bus_weights + 2);
        if is_pull {
            a.ld_abs_e(E2, m.bus_mem_fin);
            a.mul_e(E1, E1, E2);
        }
        a.add_e(E0, E0, E1);
        a.st_abs_e(out_base + 1, E0);
        a.set_r(R0, m.bus_weights + 3);
        a.set_r(R1, m.bus_mem);
        a.set_r(R2, 3);
        a.call(l.dot);
        a.ld_abs_e(E1, out_base + 1);
        a.add_e(E0, E0, E1);
        a.st_abs_e(out_base + 1, E0);

        // f_bc = w[0]*4 + w[1]*bc_index + w[2]*bc_cnt + bc_share
        a.ld_abs_e(E0, m.bus_weights);
        a.set_r(R0, 4);
        a.mul_ek(E0, E0, R0);
        a.ld_abs_e(E1, m.bus_weights + 1);
        a.ld_abs_e(E2, m.tmp + 34);
        a.mul_e(E1, E1, E2);
        a.add_e(E0, E0, E1);
        a.ld_abs_e(E1, m.bus_weights + 2);
        if is_pull {
            a.ld_abs_e(E2, m.bus_bc_fin);
            a.mul_e(E1, E1, E2);
        }
        a.add_e(E0, E0, E1);
        a.ld_abs_e(E1, m.bus_bc_share); // bc_share
        a.add_e(E0, E0, E1);
        a.st_abs_e(out_base + 2, E0);
    };
    emit_eval_fw(a, false, m.tmp + 27);
    emit_eval_fw(a, true, m.tmp + 30);

    // 4. Sum across blocks for side = 0, 1, 2
    let (sel_offsets, total_sels) = s1_sel_offsets();
    assert!(total_sels <= 200, "bus_sels_base overflow: {total_sels}");
    let sides: [(&[S1BusBlock], &[usize], Option<u64>, bool); 3] = [
        (&push, &offs[0], Some(m.tmp + 27), true),
        (&pull, &offs[1], Some(m.tmp + 30), true),
        (&count, &offs[2], None, false),
    ];
    for (side, (blocks, b_offs, fw_base, has_beta)) in sides.into_iter().enumerate() {
        a.set_e(E0, [0, 0, 0]);
        a.st_abs_e(m.tmp + 36, E0); // known = 0
        a.st_abs_e(m.tmp + 37, E0); // sel_sum = 0
        let mut fw_idx = 0u64;
        let mut pad_groups: [BTreeMap<u64, Vec<u64>>; S1_N_TABLES] = std::array::from_fn(|_| BTreeMap::new());
        // Actually `pad_eval` can depend on runtime `weights` and `beta`! Wait:
        // Look! In `gp_gkr.rs:1207`: `local_form.evaluate_f64(&paddings[t]) + 1`!
        //Wait: `paddings[t]` ONLY has nonzero entries for `T_KECCAK` (`pad[41..76]`), AND in `T_KECCAK`,
        // `KECCAK_OUT` (41..76) ONLY appears in `placed(lo)` / `lo` / `hi` which have `flag` columns `== 0` in padding (`0 * pad = 0`), EXCEPT `out_odd == 0` -> `lo`/`hi` FOR `cell 0` (`KECCAK_OUT + 0..2`)!
        // WAIT A SECOND!! CHECK `gp_gkr.rs:1207`!!
        // `pad_eval` of a BusBlock at `paddings[t]` IS A `E`-VALUED LINEAR FUNCTION OF `(beta, weights)`!
        // Let's check for EVERY table block `(side, t, b)`: what is `tup.eval_pad(paddings[t])`?
        // Notice `eval_pad` evaluates each `S1Coord` at `paddings[t] -> u64`!!
        // So `tup` at padding evaluates to a static `[u64; N_SLOTS]` vector!
        // For `T_ARITH, T_SET, T_DEREF, T_JUMP`, `paddings[t]` is ALL ZEROS, so ONLY `S1Coord::Const(c)` survives!
        // For `T_KECCAK`, `paddings[t]` has `out[0..35]` nonzero (note `out[0], out[1]` appear in `cell 0` memory write)!
        // Let's group `(tuples_pad_consts: Vec<Vec<(usize, u64)>>)` identically in Rust! Because TWO blocks with identical `(slot, u64)` constants at padding ALWAYS produce identical `diff` at runtime!
        let mut pad_sym_groups: [BTreeMap<Vec<Vec<(usize, u64)>>, Vec<u64>>; S1_N_TABLES] =
            std::array::from_fn(|_| BTreeMap::new());
        let mut per_t_cur = [0usize; S1_N_TABLES];

        for (block, &offset) in blocks.iter().zip(b_offs) {
            let sel_addr = alloc_eq_above(a, m, block.log_rows, offset >> block.log_rows, &mut memo_slot, &mut next_slot);
            if sel_addr != u64::MAX {
                a.ld_abs_e(E0, sel_addr);
            } else {
                a.set_e(E0, [1, 0, 0]);
            }
            a.ld_abs_e(E1, m.tmp + 37);
            a.add_e(E1, E1, E0);
            a.st_abs_e(m.tmp + 37, E1);

            if let Some(t) = block.owner {
                let dst_sel = m.bus_sels_base + (sel_offsets[side][t] + per_t_cur[t]) as u64;
                per_t_cur[t] += 1;
                a.st_abs_e(dst_sel, E0);
                // Extract static `(slot, eval_pad)` per tuple in block
                let mut key: Vec<Vec<(usize, u64)>> = Vec::new();
                for tup in &block.tuples {
                    let mut slots = Vec::new();
                    for (slot, c) in tup.iter().enumerate() {
                        let v = c.eval_pad(&paddings[t], S1_GLOBAL_BASES[t]);
                        if v != 0 {
                            slots.push((slot, v));
                        }
                    }
                    key.push(slots);
                }
                pad_sym_groups[t].entry(key).or_default().push(dst_sel);
            } else {
                let fb = fw_base.unwrap();
                a.ld_abs_e(E1, fb + fw_idx);
                fw_idx += 1;
                if has_beta {
                    a.ld_abs_e(E2, m.bus_beta);
                    a.add_e(E1, E1, E2);
                }
                a.mul_e(E0, E0, E1);
                a.ld_abs_e(E2, m.tmp + 36);
                a.add_e(E2, E2, E0);
                a.st_abs_e(m.tmp + 36, E2);
            }
        }
        let _ = &mut pad_groups;

        // Compute `padding_rows` for this side
        a.set_e(E0, [0, 0, 0]);
        a.st_abs_e(m.tmp + 38, E0); // padding_rows = 0
        for t in 0..S1_N_TABLES {
            if pad_sym_groups[t].is_empty() {
                continue;
            }
            a.set_e(E0, [0, 0, 0]);
            a.st_abs_e(m.tmp + 39, E0); // sum_for_t = 0
            for (tup_consts, sel_addrs) in pad_sym_groups[t].iter() {
                // Compute runtime `form_at_pad = prod_{tup} ((beta if has_beta) + sum_{(slot, v)} w[slot] * v)` (with slot=0 for count!)
                let eval_tup_pad = |a: &mut Asm, pairs: &[(usize, u64)]| {
                    if has_beta {
                        a.ld_abs_e(E0, m.bus_beta);
                    } else {
                        a.set_e(E0, [0, 0, 0]);
                    }
                    for &(slot, v) in pairs {
                        if !has_beta && slot != 0 {
                            continue; // count_weights[0] == 1, others == 0!
                        }
                        if has_beta {
                            a.ld_abs_e(E1, m.bus_weights + slot as u64);
                        } else {
                            a.set_e(E1, [1, 0, 0]);
                        }
                        if v != 1 {
                            a.set_r(R0, v);
                            a.mul_ek(E1, E1, R0);
                        }
                        a.add_e(E0, E0, E1);
                    }
                };
                if tup_consts.len() == 1 {
                    eval_tup_pad(a, &tup_consts[0]);
                } else {
                    eval_tup_pad(a, &tup_consts[0]);
                    a.st_abs_e(m.tmp + 56, E0);
                    eval_tup_pad(a, &tup_consts[1]);
                    a.ld_abs_e(E1, m.tmp + 56);
                    a.mul_e(E0, E0, E1);
                }
                a.add1_e(E0, E0); // diff = form_at_pad + 1
                a.st_abs_e(m.tmp + 56, E0);
                // Sum sel_addrs
                a.set_e(E1, [0, 0, 0]);
                for &sa in sel_addrs {
                    a.ld_abs_e(E2, sa);
                    a.add_e(E1, E1, E2);
                }
                a.ld_abs_e(E0, m.tmp + 56);
                a.mul_e(E0, E0, E1);
                a.ld_abs_e(E2, m.tmp + 39);
                a.add_e(E2, E2, E0);
                a.st_abs_e(m.tmp + 39, E2);
            }
            a.ld_abs_e(E0, m.tmp + 39);
            a.ld_abs_e(E1, m.tmp + 22 + t as u64); // pad_weights[t]
            a.mul_e(E0, E0, E1);
            a.ld_abs_e(E2, m.tmp + 38);
            a.add_e(E2, E2, E0);
            a.st_abs_e(m.tmp + 38, E2);
        }

        // totals[side] = gp_vals[side] + known + (sel_sum + 1) + padding_rows
        a.ld_abs_e(E0, m.gp_vals + side as u64);
        a.ld_abs_e(E1, m.tmp + 36); // known
        a.add_e(E0, E0, E1);
        a.ld_abs_e(E1, m.tmp + 37); // sel_sum
        a.add1_e(E1, E1);
        a.add_e(E0, E0, E1);
        a.ld_abs_e(E1, m.tmp + 38); // padding_rows
        a.add_e(E0, E0, E1);
        a.st_abs_e(m.bus_totals + side as u64, E0);
    }
}

/// Compile `eval_table_forms_weighted(t)` into straight-line MicroVM instructions returning E0.
fn emit_eval_table_forms_weighted(a: &mut Asm, m: &RamMap, t: usize, sel_offsets: &[[usize; S1_N_TABLES]; 3]) {
    let (push_t, pull_t, cnt_cols) = s1_table_flushes(t);
    let eval_base = m.t_evals[t];

    // Count tree: sum_b sel_count[b] * vals[cnt_cols[b]] -> multiplied by xi_bus[2] (xi_pows[5])
    a.set_e(E0, [0, 0, 0]);
    for (b, &col) in cnt_cols.iter().enumerate() {
        a.ld_abs_e(E1, m.bus_sels_base + (sel_offsets[2][t] + b) as u64);
        a.ld_abs_e(E2, eval_base + col as u64);
        a.mul_e(E1, E1, E2);
        a.add_e(E0, E0, E1);
    }
    a.ld_abs_e(E1, m.xi_pows + 5);
    a.mul_e(E0, E0, E1);
    a.st_abs_e(m.tmp + 52, E0); // total

    // Collect cached prod2, prod3 and slot_terms into tmp/RAM statically
    let mut prod2_map: HashMap<(usize, usize), u64> = HashMap::new();
    let mut prod3_map: HashMap<(usize, usize, usize), u64> = HashMap::new();
    let mut scratch_cursor = 0u64; // inside m.karat_ws (400 slots unused during table_sumcheck!)

    fn get_prod2(
        a: &mut Asm,
        eval_base: u64,
        ws: u64,
        a_col: usize,
        b_col: usize,
        p2: &mut HashMap<(usize, usize), u64>,
        cur: &mut u64,
    ) -> u64 {
        let key = (a_col.min(b_col), a_col.max(b_col));
        if let Some(&addr) = p2.get(&key) {
            return addr;
        }
        let dst = ws + *cur;
        *cur += 1;
        a.ld_abs_e(E0, eval_base + key.0 as u64);
        a.ld_abs_e(E1, eval_base + key.1 as u64);
        a.mul_e(E0, E0, E1);
        a.st_abs_e(dst, E0);
        p2.insert(key, dst);
        dst
    }

    fn emit_eval_coord(
        a: &mut Asm,
        c: &S1Coord,
        eval_base: u64,
        ws: u64,
        p2: &mut HashMap<(usize, usize), u64>,
        p3: &mut HashMap<(usize, usize, usize), u64>,
        cur: &mut u64,
    ) {
        match c {
            S1Coord::Const(k) => a.set_e(E0, [*k, 0, 0]),
            S1Coord::Col(col) => a.ld_abs_e(E0, eval_base + *col as u64),
            S1Coord::GCol(col, k) => {
                a.ld_abs_e(E0, eval_base + *col as u64);
                if *k != 0 {
                    a.set_r(R0, s1_gpow(*k as u64));
                    a.mul_ek(E0, E0, R0);
                }
            }
            S1Coord::Prod(x, y, k) => {
                let p = get_prod2(a, eval_base, ws, *x, *y, p2, cur);
                a.ld_abs_e(E0, p);
                if *k != 0 {
                    a.set_r(R0, s1_gpow(*k as u64));
                    a.mul_ek(E0, E0, R0);
                }
            }
            S1Coord::Prod3(x, y, z, k) => {
                let mut arr = [*x, *y, *z];
                arr.sort_unstable();
                let key = (arr[0], arr[1], arr[2]);
                let p = if let Some(&addr) = p3.get(&key) {
                    addr
                } else {
                    let p2a = get_prod2(a, eval_base, ws, key.0, key.1, p2, cur);
                    let dst = ws + *cur;
                    *cur += 1;
                    a.ld_abs_e(E0, p2a);
                    a.ld_abs_e(E1, eval_base + key.2 as u64);
                    a.mul_e(E0, E0, E1);
                    a.st_abs_e(dst, E0);
                    p3.insert(key, dst);
                    dst
                };
                a.ld_abs_e(E0, p);
                if *k != 0 {
                    a.set_r(R0, s1_gpow(*k as u64));
                    a.mul_ek(E0, E0, R0);
                }
            }
            S1Coord::Sum(cs) => {
                let dst = ws + *cur;
                *cur += 1;
                a.set_e(E0, [0, 0, 0]);
                a.st_abs_e(dst, E0);
                for sub in cs {
                    emit_eval_coord(a, sub, eval_base, ws, p2, p3, cur);
                    a.ld_abs_e(E1, dst);
                    a.add_e(E1, E1, E0);
                    a.st_abs_e(dst, E1);
                }
                a.ld_abs_e(E0, dst);
            }
            S1Coord::Index | S1Coord::Public(_) => unreachable!(),
        }
    }

    // Group single-tuple slot terms by `(slot, coord)` -> list of `(w_addr)` (`sp_w` or `sq_w`)!
    let mut slot_terms: [Vec<(S1Coord, Vec<u64>)>; 16] = std::array::from_fn(|_| Vec::new());
    let mut single_w_addrs: Vec<u64> = Vec::new();

    for b in 0..push_t.len() {
        let sp_w_addr = m.karat_ws + scratch_cursor;
        scratch_cursor += 1;
        a.ld_abs_e(E0, m.xi_pows + 3);
        a.ld_abs_e(E1, m.bus_sels_base + (sel_offsets[0][t] + b) as u64);
        a.mul_e(E0, E0, E1);
        a.st_abs_e(sp_w_addr, E0);

        let sq_w_addr = m.karat_ws + scratch_cursor;
        scratch_cursor += 1;
        a.ld_abs_e(E0, m.xi_pows + 4);
        a.ld_abs_e(E1, m.bus_sels_base + (sel_offsets[1][t] + b) as u64);
        a.mul_e(E0, E0, E1);
        a.st_abs_e(sq_w_addr, E0);

        let ps_tups = &push_t[b];
        let pl_tups = &pull_t[b];
        if ps_tups.len() == 2 && pl_tups.len() == 2 {
            // Compute fp_ps0, fp_pl0, fp_bc_base, fp_ps1, fp_pl1
            let eval_tup_fp = |a: &mut Asm, tup: &[S1Coord], p2: &mut _, p3: &mut _, cur: &mut u64, dst: u64| {
                a.ld_abs_e(E0, m.bus_beta);
                a.st_abs_e(dst, E0);
                for (slot, c) in tup.iter().enumerate() {
                    emit_eval_coord(a, c, eval_base, m.karat_ws, p2, p3, cur);
                    a.ld_abs_e(E1, m.bus_weights + slot as u64);
                    a.mul_e(E0, E0, E1);
                    a.ld_abs_e(E2, dst);
                    a.add_e(E2, E2, E0);
                    a.st_abs_e(dst, E2);
                }
            };
            let fp_ps0 = m.karat_ws + scratch_cursor; scratch_cursor += 1;
            let fp_pl0 = m.karat_ws + scratch_cursor; scratch_cursor += 1;
            let fp_bc_base = m.karat_ws + scratch_cursor; scratch_cursor += 1;
            eval_tup_fp(a, &ps_tups[0], &mut prod2_map, &mut prod3_map, &mut scratch_cursor, fp_ps0);
            eval_tup_fp(a, &pl_tups[0], &mut prod2_map, &mut prod3_map, &mut scratch_cursor, fp_pl0);

            // bc_common (`pl_tups[1]` except slot 2)
            a.ld_abs_e(E0, m.bus_beta);
            a.st_abs_e(fp_bc_base, E0);
            for (slot, c) in pl_tups[1].iter().enumerate() {
                if slot == 2 { continue; }
                emit_eval_coord(a, c, eval_base, m.karat_ws, &mut prod2_map, &mut prod3_map, &mut scratch_cursor);
                a.ld_abs_e(E1, m.bus_weights + slot as u64);
                a.mul_e(E0, E0, E1);
                a.ld_abs_e(E2, fp_bc_base);
                a.add_e(E2, E2, E0);
                a.st_abs_e(fp_bc_base, E2);
            }
            // fp_ps1 = fp_bc_base + w[2] * ps_tups[1][2]
            emit_eval_coord(a, &ps_tups[1][2], eval_base, m.karat_ws, &mut prod2_map, &mut prod3_map, &mut scratch_cursor);
            a.ld_abs_e(E1, m.bus_weights + 2);
            a.mul_e(E0, E0, E1);
            a.ld_abs_e(E2, fp_bc_base);
            a.add_e(E0, E0, E2);
            a.ld_abs_e(E1, fp_ps0);
            a.mul_e(E0, E0, E1);
            a.ld_abs_e(E1, sp_w_addr);
            a.mul_e(E0, E0, E1);
            a.ld_abs_e(E2, m.tmp + 52);
            a.add_e(E2, E2, E0);
            a.st_abs_e(m.tmp + 52, E2);

            // fp_pl1 = fp_bc_base + w[2] * pl_tups[1][2]
            emit_eval_coord(a, &pl_tups[1][2], eval_base, m.karat_ws, &mut prod2_map, &mut prod3_map, &mut scratch_cursor);
            a.ld_abs_e(E1, m.bus_weights + 2);
            a.mul_e(E0, E0, E1);
            a.ld_abs_e(E2, fp_bc_base);
            a.add_e(E0, E0, E2);
            a.ld_abs_e(E1, fp_pl0);
            a.mul_e(E0, E0, E1);
            a.ld_abs_e(E1, sq_w_addr);
            a.mul_e(E0, E0, E1);
            a.ld_abs_e(E2, m.tmp + 52);
            a.add_e(E2, E2, E0);
            a.st_abs_e(m.tmp + 52, E2);
        } else {
            let spq_w_addr = m.karat_ws + scratch_cursor;
            scratch_cursor += 1;
            a.ld_abs_e(E0, sp_w_addr);
            a.ld_abs_e(E1, sq_w_addr);
            a.add_e(E0, E0, E1);
            a.st_abs_e(spq_w_addr, E0);
            single_w_addrs.push(spq_w_addr);

            let ps0 = &ps_tups[0];
            let pl0 = &pl_tups[0];
            for slot in 0..ps0.len().max(pl0.len()) {
                let push_term = |terms: &mut Vec<(S1Coord, Vec<u64>)>, c: &S1Coord, w: u64| {
                    if let Some((_, ws)) = terms.iter_mut().find(|(pc, _)| pc == c) {
                        ws.push(w);
                    } else {
                        terms.push((c.clone(), vec![w]));
                    }
                };
                if slot < ps0.len() && slot < pl0.len() && ps0[slot] == pl0[slot] {
                    push_term(&mut slot_terms[slot], &ps0[slot], spq_w_addr);
                } else {
                    if slot < ps0.len() {
                        push_term(&mut slot_terms[slot], &ps0[slot], sp_w_addr);
                    }
                    if slot < pl0.len() {
                        push_term(&mut slot_terms[slot], &pl0[slot], sq_w_addr);
                    }
                }
            }
        }
    }
    assert!(scratch_cursor <= 400, "karat_ws scratch overflow: {scratch_cursor}");

    // single_sel_sum * beta
    if !single_w_addrs.is_empty() {
        a.set_e(E0, [0, 0, 0]);
        for &wa in &single_w_addrs {
            a.ld_abs_e(E1, wa);
            a.add_e(E0, E0, E1);
        }
        a.ld_abs_e(E1, m.bus_beta);
        a.mul_e(E0, E0, E1);
        a.ld_abs_e(E2, m.tmp + 52);
        a.add_e(E2, E2, E0);
        a.st_abs_e(m.tmp + 52, E2);
    }

    for (slot, terms) in slot_terms.iter().enumerate() {
        if terms.is_empty() {
            continue;
        }
        let slot_acc = m.tmp + 53;
        a.set_e(E0, [0, 0, 0]);
        a.st_abs_e(slot_acc, E0);
        for (c, w_addrs) in terms {
            if let S1Coord::Const(0) = c {
                continue;
            }
            a.set_e(E1, [0, 0, 0]);
            for &wa in w_addrs {
                a.ld_abs_e(E2, wa);
                a.add_e(E1, E1, E2);
            }
            a.st_abs_e(m.tmp + 54, E1); // w
            if let S1Coord::Const(k) = c {
                if *k != 1 {
                    a.set_r(R0, *k);
                    a.mul_ek(E1, E1, R0);
                }
                a.mov_e(E0, E1);
            } else {
                emit_eval_coord(a, c, eval_base, m.karat_ws, &mut prod2_map, &mut prod3_map, &mut scratch_cursor);
                a.ld_abs_e(E1, m.tmp + 54);
                a.mul_e(E0, E0, E1);
            }
            a.ld_abs_e(E2, slot_acc);
            a.add_e(E2, E2, E0);
            a.st_abs_e(slot_acc, E2);
        }
        a.ld_abs_e(E0, slot_acc);
        a.ld_abs_e(E1, m.bus_weights + slot as u64);
        a.mul_e(E0, E0, E1);
        a.ld_abs_e(E2, m.tmp + 52);
        a.add_e(E2, E2, E0);
        a.st_abs_e(m.tmp + 52, E2);
    }
    a.ld_abs_e(E0, m.tmp + 52);
}

fn emit_keccak_gkr(a: &mut Asm, m: &RamMap, l: &Labels) {
    // 1) word_samples = samples(6) -> tmp+0..6, word_eq = eq_kernel_n(6, 56) -> k_out_w (35) + k_in_w (21)
    a.set_r(R0, 6);
    a.set_r(R1, m.tmp);
    a.call(l.samples_n);
    a.set_r(R0, m.k_out_w);
    a.st_abs_r(m.sub_tmp + 44, R0);
    a.set_r(R0, 6);
    a.set_r(R1, 56);
    a.set_r(R2, m.tmp);
    a.call(l.eq_kernel_n);

    // output_value = dot(k_out_w, t_evals[4][41..76]), input_value = dot(k_in_w, t_evals[4][76..97])
    a.set_r(R0, m.k_out_w);
    a.set_r(R1, m.t_evals[4] + 41);
    a.set_r(R2, 35);
    a.call(l.dot);
    a.st_abs_e(m.tmp + 10, E0); // output_value

    a.set_r(R0, m.k_in_w);
    a.set_r(R1, m.t_evals[4] + 76);
    a.set_r(R2, 21);
    a.call(l.dot);
    a.st_abs_e(m.tmp + 11, E0); // input_value

    // segment = samples(4) -> tmp+12..16; k_cur_pt = [t_chis[4..12], segment[0..4]]
    a.set_r(R0, 4);
    a.set_r(R1, m.tmp + 12);
    a.call(l.samples_n);
    for i in 0..8u64 {
        a.ld_abs_e(E0, m.t_chis + 4 + i);
        a.st_abs_e(m.k_cur_pt + i, E0);
    }
    for i in 0..4u64 {
        a.ld_abs_e(E0, m.tmp + 12 + i);
        a.st_abs_e(m.k_cur_pt + 8 + i, E0);
    }
    a.call(l.next_e);
    a.st_abs_e(m.tmp + 16, E0); // committed

    // seg_eq_0 = eq_kernel_n(4, 12, tmp+12) -> k_seg0
    a.set_r(R0, m.k_seg0);
    a.st_abs_r(m.sub_tmp + 44, R0);
    a.set_r(R0, 4);
    a.set_r(R1, 12);
    a.set_r(R2, m.tmp + 12);
    a.call(l.eq_kernel_n);

    // cur_mu = eq_kernel_n(4, 16, t_chis[0..4]) -> k_cur_mu
    a.set_r(R0, m.k_cur_mu);
    a.st_abs_r(m.sub_tmp + 44, R0);
    a.set_r(R0, 4);
    a.set_r(R1, 16);
    a.set_r(R2, m.t_chis);
    a.call(l.eq_kernel_n);

    // cur_value = committed + seg_eq_0[11] * output_value -> tmp+17
    a.ld_abs_e(E0, m.k_seg0 + 11);
    a.ld_abs_e(E1, m.tmp + 10);
    a.mul_e(E0, E0, E1);
    a.ld_abs_e(E1, m.tmp + 16);
    a.add_e(E0, E0, E1);
    a.st_abs_e(m.tmp + 17, E0);

    // Precompute output_lane0_bits[0..64] -> karat_ws[0..64] (unused until karat64_corr!)
    a.set_e(E0, [0, 0, 0]);
    for z in 0..64u64 {
        a.st_abs_e(m.karat_ws + z, E0);
    }
    let out_wins = s1_output_word_windows();
    for (w, wins) in out_wins.iter().enumerate() {
        for &(slot, from, len, to) in wins {
            if slot == 0 {
                a.ld_abs_e(E1, m.k_out_w + w as u64);
                for z in 0..len {
                    a.set_r(R0, 1u64 << (to + z));
                    a.mul_ek(E0, E1, R0);
                    a.ld_abs_e(E2, m.karat_ws + (from + z) as u64);
                    a.add_e(E2, E2, E0);
                    a.st_abs_e(m.karat_ws + (from + z) as u64, E2);
                }
            }
        }
    }

    // Precompute RMFE projection/embedding bitmasks once
    for c in 0..47usize {
        let mut mask = 0u64;
        for i in 0..16usize {
            if ((RMFE_PROJECT[i] >> c) & 1) == 1 {
                mask |= 1u64 << i;
            }
        }
        a.set_r(R0, mask);
        a.st_abs_r(m.rmfe_proj_tbl + c as u64, R0);
    }

    // Two Keccak GKR depth steps (step = 0, 1)
    for step in 0..2usize {
        a.set_r(R0, 47);
        a.set_r(R1, m.k_prod);
        a.call(l.next_e_n);

        // projected = sum_{c=0..47} product[c] * sum_{i: RMFE_PROJECT[i]>>c & 1} cur_mu[i]
        a.call(l.rmfe_project);

        // segments = eq_kernel_n(4, 12, k_cur_pt + 8) -> k_segs
        a.set_r(R0, m.k_segs);
        a.st_abs_r(m.sub_tmp + 44, R0);
        a.set_r(R0, 4);
        a.set_r(R1, 12);
        a.set_r(R2, m.k_cur_pt + 8);
        a.call(l.eq_kernel_n);

        // iota_sum -> tmp+19
        a.set_e(E0, [0, 0, 0]);
        a.st_abs_e(m.tmp + 19, E0);
        if step == 0 {
            const RC_BITS: [usize; 7] = [0, 1, 3, 7, 15, 31, 63];
            for &z in &RC_BITS {
                a.set_e(E0, [0, 0, 0]);
                for seg in 0..12usize {
                    let rc = KECCAK_RC[2 * (seg + 1) - 1];
                    if ((rc >> z) & 1) == 1 {
                        a.ld_abs_e(E1, m.k_segs + seg as u64);
                        a.add_e(E0, E0, E1);
                    }
                }
                a.ld_abs_e(E1, m.karat_ws + z as u64);
                a.mul_e(E0, E0, E1);
                a.ld_abs_e(E2, m.tmp + 19);
                a.add_e(E2, E2, E0);
                a.st_abs_e(m.tmp + 19, E2);
            }
        } else {
            const RC_BITS: [usize; 7] = [0, 1, 3, 7, 15, 31, 63];
            let seg_z_base = m.tmp + 25; // 7 slots
            for (zi, &z) in RC_BITS.iter().enumerate() {
                a.set_e(E0, [0, 0, 0]);
                for seg in 0..12usize {
                    let rc = KECCAK_RC[2 * (seg + 1) - 2];
                    if ((rc >> z) & 1) == 1 {
                        a.ld_abs_e(E1, m.k_segs + seg as u64);
                        a.add_e(E0, E0, E1);
                    }
                }
                a.st_abs_e(seg_z_base + zi as u64, E0);
            }
            let mut lane_terms = [(0usize, 0usize); 11];
            lane_terms[0] = (0, 0);
            for y in 0..5 {
                lane_terms[1 + y] = (1 + 5 * y, 0);
                lane_terms[6 + y] = (4 + 5 * y, 1);
            }
            for &(src_lane, extra) in &lane_terms {
                let shift = (extra + KECCAK_RHO[src_lane]) & 63;
                a.set_e(E0, [0, 0, 0]);
                a.st_abs_e(m.tmp + 32, E0);
                for (zi, &z) in RC_BITS.iter().enumerate() {
                    a.ld_abs_e(E0, seg_z_base + zi as u64);
                    a.ld_abs_e(E1, m.k_eq_z_prev + ((z + shift) & 63) as u64);
                    a.mul_e(E0, E0, E1);
                    a.ld_abs_e(E2, m.tmp + 32);
                    a.add_e(E2, E2, E0);
                    a.st_abs_e(m.tmp + 32, E2);
                }
                a.ld_abs_e(E0, m.tmp + 32);
                a.ld_abs_e(E1, m.k_lane_w + KECCAK_PI[src_lane] as u64);
                a.mul_e(E0, E0, E1);
                a.ld_abs_e(E2, m.tmp + 19);
                a.add_e(E2, E2, E0);
                a.st_abs_e(m.tmp + 19, E2);
            }
        }

        // mu_sum = sum(cur_mu)
        a.set_e(E0, [0, 0, 0]);
        for i in 0..16u64 {
            a.ld_abs_e(E1, m.k_cur_mu + i);
            a.add_e(E0, E0, E1);
        }
        a.ld_abs_e(E1, m.tmp + 19);
        a.mul_e(E0, E0, E1);
        a.ld_abs_e(E1, m.tmp + 18); // projected
        a.add_e(E0, E0, E1);
        a.ld_abs_e(E1, m.tmp + 17); // cur_value
        a.emit(MicroOp::AssertEqE { es1: E0, es2: E1 });

        // s = (t^2 + t + (1<<61)) * (1 + y^2)
        a.call(l.sample_one); // E0 = t_ch
        a.sq_e(E1, E0);
        a.add_e(E0, E0, E1);
        a.set_e(E2, [1u64 << 61, 0, 0]);
        a.add_e(E0, E0, E2);
        a.set_e(E2, [1, 0, 1]);
        a.mul_e(E0, E0, E2); // E0 = s
        a.st_abs_e(m.tmp + 20, E0);

        // pow_s[0..24] -> tmp+25..49 -> build new mu[0..16] into k_cur_mu, kappa -> tmp+21
        a.set_e(E0, [1, 0, 0]);
        a.st_abs_e(m.tmp + 25, E0);
        a.ld_abs_e(E1, m.tmp + 20);
        for b in 1..24u64 {
            a.mul_e(E0, E0, E1);
            a.st_abs_e(m.tmp + 25 + b, E0);
        }
        a.call(l.rmfe_embed);

        // claim_val = poly_eval(k_prod, 47, s)
        a.set_r(R0, m.k_prod);
        a.set_r(R1, 47);
        a.ld_abs_e(E0, m.tmp + 20);
        a.call(l.poly_eval);

        // Sumcheck over cur_pt (len 12, count 3, equalities = Some(k_cur_pt))
        for i in 0..12u64 {
            a.set_r(R0, 1);
            a.st_abs_r(m.sc_is_eq + i, R0);
            a.ld_abs_e(E1, m.k_cur_pt + i);
            a.st_abs_e(m.sc_eqs + i, E1);
        }
        a.set_r(R0, 3);
        a.set_r(R1, 12);
        a.call(l.verify_sc);
        for i in 0..12u64 {
            a.ld_abs_e(E1, m.sc_pt + i);
            a.st_abs_e(m.k_cur_pt + i, E1);
        }

        // Local bit sumcheck (len 11, count 4, equalities = None)
        a.set_r(R1, 0);
        for i in 0..11u64 {
            a.st_abs_r(m.sc_is_eq + i, R1);
        }
        a.set_r(R0, 4);
        a.set_r(R1, 11);
        a.call(l.verify_sc);
        a.st_abs_e(m.tmp + 22, E0); // val_after_loc

        a.set_r(R0, 3);
        a.set_r(R1, m.k_tvals);
        a.call(l.next_e_n);

        // eq_z = eq_kernel_n(6, 64, sc_pt[0..6]), eq_lane = eq_kernel_n(5, 25, sc_pt[6..11])
        a.set_r(R0, m.k_eq_z);
        a.st_abs_r(m.sub_tmp + 44, R0);
        a.set_r(R0, 6);
        a.set_r(R1, 64);
        a.set_r(R2, m.sc_pt);
        a.call(l.eq_kernel_n);

        a.set_r(R0, m.k_eq_lane);
        a.st_abs_r(m.sub_tmp + 44, R0);
        a.set_r(R0, 5);
        a.set_r(R1, 25);
        a.set_r(R2, m.sc_pt + 6);
        a.call(l.eq_kernel_n);

        if step == 0 {
            // eval_output_weights_factored(k_out_w, k_eq_lane, k_eq_z)
            a.set_r(R0, m.k_eq_z);
            a.call(l.eval_out_w);
        } else {
            // eq_shift_corr64_masked(prev_r_z = k_eq_z_prev_r in tmp+25..31, r_z = sc_pt[0..6]) -> k_corr
            emit_eq_shift_corr64(a, m, m.tmp + 55, m.sc_pt);
            a.call(l.eval_lin_tr);
        }
        // Save r_z (`sc_pt[0..6]`) into tmp+55..61 BEFORE next step/opening, and save k_eq_z into k_eq_z_prev
        if step == 0 {
            for j in 0..6u64 {
                a.ld_abs_e(E1, m.sc_pt + j);
                a.st_abs_e(m.tmp + 55 + j, E1);
            }
            for z in 0..64u64 {
                a.ld_abs_e(E1, m.k_eq_z + z);
                a.st_abs_e(m.k_eq_z_prev + z, E1);
            }
        }
        // at_local in E0; check at_local * (kappa*t0 + (kappa + t1)*t2) == val_after_loc
        a.st_abs_e(m.tmp + 23, E0);
        a.ld_abs_e(E0, m.tmp + 21); // kappa
        a.ld_abs_e(E1, m.k_tvals);
        a.mul_e(E2, E0, E1);
        a.ld_abs_e(E1, m.k_tvals + 1);
        a.add_e(E0, E0, E1);
        a.ld_abs_e(E1, m.k_tvals + 2);
        a.mul_e(E0, E0, E1);
        a.add_e(E0, E0, E2);
        a.ld_abs_e(E1, m.tmp + 23);
        a.mul_e(E0, E0, E1);
        a.ld_abs_e(E1, m.tmp + 22);
        a.emit(MicroOp::AssertEqE { es1: E0, es2: E1 });

        // beta combine -> k_lane_w, cur_value (tmp+17)
        a.call(l.sample_one); // E0 = beta
        a.sq_e(E3, E0);       // beta_sq
        a.st_abs_e(m.tmp + 23, E0);
        a.st_abs_e(m.tmp + 24, E3);
        for lane in 0..25usize {
            a.ld_abs_e(E0, m.k_eq_lane + KECCAK_ALONG4[lane] as u64);
            a.ld_abs_e(E1, m.tmp + 23);
            a.mul_e(E0, E0, E1);
            a.ld_abs_e(E1, m.k_eq_lane + KECCAK_ALONG3[lane] as u64);
            a.ld_abs_e(E2, m.tmp + 24);
            a.mul_e(E1, E1, E2);
            a.add_e(E0, E0, E1);
            a.ld_abs_e(E1, m.k_eq_lane + lane as u64);
            a.add_e(E0, E0, E1);
            a.st_abs_e(m.k_lane_w + lane as u64, E0);
        }
        a.ld_abs_e(E0, m.tmp + 23); // beta
        a.ld_abs_e(E1, m.k_tvals + 2);
        a.mul_e(E0, E0, E1);
        a.ld_abs_e(E1, m.k_tvals + 1);
        a.add_e(E0, E0, E1);
        a.ld_abs_e(E1, m.tmp + 23);
        a.mul_e(E0, E0, E1);
        a.ld_abs_e(E1, m.k_tvals);
        a.add_e(E0, E0, E1);
        a.st_abs_e(m.tmp + 17, E0);
    }

    // Opening sumcheck (`12 + 9 = 21` rounds, count 3, None)
    a.call(l.sample_one);
    a.st_abs_e(m.tmp + 18, E0); // gamma
    a.ld_abs_e(E1, m.tmp + 11); // input_value
    a.mul_e(E1, E0, E1);
    a.ld_abs_e(E2, m.tmp + 16); // committed
    a.add_e(E1, E1, E2);
    a.mul_e(E0, E0, E1);
    a.ld_abs_e(E1, m.tmp + 17); // cur_value
    a.add_e(E0, E0, E1);        // open_target

    a.set_r(R1, 0);
    for i in 0..21u64 {
        a.st_abs_r(m.sc_is_eq + i, R1);
    }
    a.set_r(R0, 3);
    a.set_r(R1, 21);
    a.call(l.verify_sc);
    a.st_abs_e(m.tmp + 19, E0); // open_val
    for i in 0..21u64 {
        a.ld_abs_e(E1, m.sc_pt + i);
        a.st_abs_e(m.k_at + i, E1);
    }

    a.set_r(R0, 64);
    a.set_r(R1, m.k_slices);
    a.call(l.next_e_n);

    // on_inputs_low = ml_eval(k_cur_mu, 4, k_at[0..4]), on_inputs_pack = eq_eval(k_cur_pt[0..8], k_at[4..12])
    a.set_r(R0, m.k_cur_mu);
    a.set_r(R1, 4);
    a.set_r(R2, m.k_at);
    a.call(l.ml_eval);
    a.st_abs_e(m.tmp + 20, E0);

    a.set_r(R0, m.k_cur_pt);
    a.set_r(R1, m.k_at + 4);
    a.set_r(R2, 8);
    a.call(l.eq_eval);
    a.ld_abs_e(E1, m.tmp + 20);
    a.mul_e(E0, E0, E1);
    a.st_abs_e(m.tmp + 20, E0); // on_inputs

    // on_instance = eq_eval(t_chis[0..12], k_at[0..12])
    a.set_r(R0, m.t_chis);
    a.set_r(R1, m.k_at);
    a.set_r(R2, 12);
    a.call(l.eq_eval);
    a.st_abs_e(m.tmp + 21, E0); // on_instance

    // eq_seg_slot = eq_kernel_n(4, 16, k_at[12..16]) -> k_segs
    a.set_r(R0, m.k_segs);
    a.st_abs_r(m.sub_tmp + 44, R0);
    a.set_r(R0, 4);
    a.set_r(R1, 16);
    a.set_r(R2, m.k_at + 12);
    a.call(l.eq_kernel_n);

    // eq_lane_slot = eq_kernel_n(5, 25, k_at[16..21]) -> k_eq_lane
    a.set_r(R0, m.k_eq_lane);
    a.st_abs_r(m.sub_tmp + 44, R0);
    a.set_r(R0, 5);
    a.set_r(R1, 25);
    a.set_r(R2, m.k_at + 16);
    a.call(l.eq_kernel_n);

    // seg_inputs = eq_kernel_n(4, 12, k_cur_pt[8..12]) -> eq_k_out
    a.set_r(R0, m.eq_k_out);
    a.st_abs_r(m.sub_tmp + 44, R0);
    a.set_r(R0, 4);
    a.set_r(R1, 12);
    a.set_r(R2, m.k_cur_pt + 8);
    a.call(l.eq_kernel_n);

    // seg_in_dot = dot(eq_k_out, k_segs, 12) -> tmp+22
    a.set_r(R0, m.eq_k_out);
    a.set_r(R1, m.k_segs);
    a.set_r(R2, 12);
    a.call(l.dot);
    a.st_abs_e(m.tmp + 22, E0);

    // seg_comm_dot = dot(k_seg0[0..11], k_segs[1..12], 11) -> tmp+23
    a.set_r(R0, m.k_seg0);
    a.set_r(R1, m.k_segs + 1);
    a.set_r(R2, 11);
    a.call(l.dot);
    a.st_abs_e(m.tmp + 23, E0);

    // inputs_dot_slices = seg_in_dot * eval_linear_transpose_factored(k_lane_w, k_eq_lane, karat64_corr(k_eq_z, k_slices))
    a.call(l.karat64_corr);
    a.call(l.eval_lin_tr);
    a.ld_abs_e(E1, m.tmp + 22);
    a.mul_e(E0, E0, E1);
    a.st_abs_e(m.tmp + 24, E0); // inputs_dot_slices

    // comm_dot_slices = seg_comm_dot * eval_output_weights_factored(k_out_w, k_eq_lane, k_slices)
    a.set_r(R0, m.k_slices);
    a.call(l.eval_out_w);
    a.ld_abs_e(E1, m.tmp + 23);
    a.mul_e(E0, E0, E1);
    a.st_abs_e(m.tmp + 25, E0); // comm_dot_slices

    // words_dot_slices from input_word_windows
    a.ld_abs_e(E0, m.k_segs + 14);
    a.ld_abs_e(E1, m.k_eq_lane);
    a.mul_e(E0, E0, E1);
    a.st_abs_e(m.tmp + 26, E0); // slot_flag
    a.ld_abs_e(E0, m.k_segs + 15);
    a.mul_e(E0, E0, E1);
    a.st_abs_e(m.tmp + 27, E0); // slot_fill
    a.set_e(E0, [0, 0, 0]);
    a.st_abs_e(m.tmp + 28, E0); // slot0_words_dot
    a.st_abs_e(m.tmp + 29, E0); // aux_words_dot
    let in_wins = s1_input_word_windows();
    for (w_idx, wins) in in_wins.iter().enumerate() {
        a.set_e(E0, [0, 0, 0]);
        a.st_abs_e(m.tmp + 30, E0); // slot0_acc
        a.st_abs_e(m.tmp + 31, E0); // aux_acc
        for &(slot, from, len, to) in wins {
            a.set_e(E0, [0, 0, 0]);
            for z in 0..len {
                a.ld_abs_e(E1, m.k_slices + (from + z) as u64);
                a.set_r(R0, 1u64 << (to + z));
                a.mul_ek(E1, E1, R0);
                a.add_e(E0, E0, E1);
            }
            if slot == 1000 {
                a.ld_abs_e(E1, m.tmp + 26);
                a.mul_e(E0, E0, E1);
                a.ld_abs_e(E2, m.tmp + 31);
                a.add_e(E2, E2, E0);
                a.st_abs_e(m.tmp + 31, E2);
            } else if slot == 1001 {
                a.ld_abs_e(E1, m.tmp + 27);
                a.mul_e(E0, E0, E1);
                a.ld_abs_e(E2, m.tmp + 31);
                a.add_e(E2, E2, E0);
                a.st_abs_e(m.tmp + 31, E2);
            } else {
                a.ld_abs_e(E1, m.k_eq_lane + slot as u64);
                a.mul_e(E0, E0, E1);
                a.ld_abs_e(E2, m.tmp + 30);
                a.add_e(E2, E2, E0);
                a.st_abs_e(m.tmp + 30, E2);
            }
        }
        a.ld_abs_e(E0, m.k_in_w + w_idx as u64);
        a.ld_abs_e(E1, m.tmp + 30);
        a.mul_e(E1, E0, E1);
        a.ld_abs_e(E2, m.tmp + 28);
        a.add_e(E2, E2, E1);
        a.st_abs_e(m.tmp + 28, E2);

        a.ld_abs_e(E1, m.tmp + 31);
        a.mul_e(E1, E0, E1);
        a.ld_abs_e(E2, m.tmp + 29);
        a.add_e(E2, E2, E1);
        a.st_abs_e(m.tmp + 29, E2);
    }
    a.ld_abs_e(E0, m.tmp + 28);
    a.ld_abs_e(E1, m.k_segs);
    a.mul_e(E0, E0, E1);
    a.ld_abs_e(E1, m.tmp + 29);
    a.add_e(E0, E0, E1); // words_dot_slices

    // rhs = on_inputs * inputs_dot_slices + on_instance * gamma * (comm_dot_slices + gamma * words_dot_slices)
    a.ld_abs_e(E1, m.tmp + 18); // gamma
    a.mul_e(E0, E0, E1);
    a.ld_abs_e(E2, m.tmp + 25); // comm_dot_slices
    a.add_e(E0, E0, E2);
    a.mul_e(E0, E0, E1);
    a.ld_abs_e(E2, m.tmp + 21); // on_instance
    a.mul_e(E0, E0, E2);
    a.ld_abs_e(E1, m.tmp + 20); // on_inputs
    a.ld_abs_e(E2, m.tmp + 24); // inputs_dot_slices
    a.mul_e(E1, E1, E2);
    a.add_e(E0, E0, E1);
    a.ld_abs_e(E1, m.tmp + 19); // open_val
    a.emit(MicroOp::AssertEqE { es1: E0, es2: E1 });
    let lbl_after_ksubs = a.new_label();
    a.jmp(lbl_after_ksubs);
    a.bind(l.eval_out_w);
    emit_eval_output_weights_factored_sub(a, m);
    a.ret();
    a.bind(l.eval_lin_tr);
    emit_eval_linear_transpose_factored(a, m, m.k_eq_lane);
    a.ret();
    a.bind(l.rmfe_project);
    a.set_e(E2, [0, 0, 0]); // acc -> tmp+18
    a.set_r(R0, 0); // c = 0..47
    let lbl_rp_c = a.new_label();
    let lbl_rp_cdn = a.new_label();
    a.bind(lbl_rp_c);
    a.set_r(R1, 47);
    a.beq_r(R0, R1, lbl_rp_cdn);
    a.ld_r(R5, R0, m.rmfe_proj_tbl); // mask (0..16 bits)
    a.set_e(E0, [0, 0, 0]);
    a.set_r(R1, 0); // i = 0..16
    let lbl_rp_nib = a.new_label();
    let lbl_rp_idn = a.new_label();
    a.bind(lbl_rp_nib);
    a.beq_zero(R5, lbl_rp_idn);
    a.split_r(R4, R5, R5, 4); // R4 = low 4 bits
    let lbl_rp_nx4 = a.new_label();
    a.beq_zero(R4, lbl_rp_nx4);
    for b in 0..4u64 {
        a.split_r(R2, R4, R4, 1);
        let lbl_sk = a.new_label();
        a.beq_zero(R2, lbl_sk);
        a.ld_e(E1, R1, m.k_cur_mu + b);
        a.add_e(E0, E0, E1);
        a.bind(lbl_sk);
    }
    a.bind(lbl_rp_nx4);
    a.add_imm_r(R1, R1, 4);
    a.jmp(lbl_rp_nib);
    a.bind(lbl_rp_idn);
    a.ld_e(E1, R0, m.k_prod);
    a.mul_e(E0, E0, E1);
    a.add_e(E2, E2, E0);
    a.add_imm_r(R0, R0, 1);
    a.jmp(lbl_rp_c);
    a.bind(lbl_rp_cdn);
    a.st_abs_e(m.tmp + 18, E2);
    a.ret();

    a.bind(l.rmfe_embed);
    a.set_e(E2, [0, 0, 0]); // kappa -> tmp+21
    for (i, &emb) in RMFE_EMBED.iter().enumerate() {
        let mut first = true;
        for b in 0..24u64 {
            if ((emb >> b) & 1) == 1 {
                if first {
                    a.ld_abs_e(E0, m.tmp + 25 + b);
                    first = false;
                } else {
                    a.ld_abs_e(E1, m.tmp + 25 + b);
                    a.add_e(E0, E0, E1);
                }
            }
        }
        if first {
            a.set_e(E0, [0, 0, 0]);
        }
        a.st_abs_e(m.k_cur_mu + i as u64, E0);
        a.add_e(E2, E2, E0);
    }
    a.st_abs_e(m.tmp + 21, E2);
    a.ret();
    a.bind(lbl_after_ksubs);
}

fn emit_eval_output_weights_factored_sub(a: &mut Asm, m: &RamMap) {
    // Input: R0 = z_vec_base (clobbers R0..R2, saves base in tmp+39)
    a.st_abs_r(m.tmp + 39, R0);
    a.add_imm_r(R1, R0, 0); // keep R1 = z_vec_base throughout!
    // poly_z = sum_z z_vec[z] * x^z -> E3
    a.set_e(E3, [0, 0, 0]);
    for z in 0..64u64 {
        a.ld_e(E0, R1, z);
        a.set_r(R0, 1u64 << z);
        a.mul_ek(E0, E0, R0);
        a.add_e(E3, E3, E0);
    }
    a.st_abs_e(m.tmp + 33, E3);
    // lane_sum = sum_{l=0..25} k_out_w[l] * k_eq_lane[l] -> E3
    a.set_e(E3, [0, 0, 0]);
    for l_idx in 0..25u64 {
        a.ld_abs_e(E0, m.k_out_w + l_idx);
        a.ld_abs_e(E1, m.k_eq_lane + l_idx);
        a.mul_e(E0, E0, E1);
        a.add_e(E3, E3, E0);
    }
    a.ld_abs_e(E1, m.tmp + 33);
    a.mul_e(E0, E3, E1);
    a.st_abs_e(m.tmp + 35, E0); // acc

    // word 25 (piece: lane 2, 0..16)
    a.set_e(E3, [0, 0, 0]);
    a.ld_abs_r(R1, m.tmp + 39);
    for z in 0..16u64 {
        a.ld_e(E0, R1, z);
        a.set_r(R0, 1u64 << z);
        a.mul_ek(E0, E0, R0);
        a.add_e(E3, E3, E0);
    }
    a.ld_abs_e(E0, m.k_out_w + 25);
    a.ld_abs_e(E1, m.k_eq_lane + 2);
    a.mul_e(E0, E0, E1);
    a.mul_e(E0, E0, E3);
    a.ld_abs_e(E2, m.tmp + 35);
    a.add_e(E2, E2, E0);
    a.st_abs_e(m.tmp + 35, E2);

    let out_wins = s1_output_word_windows();
    a.ld_abs_r(R1, m.tmp + 39);
    for w in 26..35usize {
        a.set_e(E2, [0, 0, 0]);
        for &(slot, from, len, to) in &out_wins[w] {
            a.set_e(E3, [0, 0, 0]);
            for z in 0..len {
                a.ld_e(E0, R1, (from + z) as u64);
                a.set_r(R0, 1u64 << (to + z));
                a.mul_ek(E0, E0, R0);
                a.add_e(E3, E3, E0);
            }
            a.ld_abs_e(E1, m.k_eq_lane + slot as u64);
            a.mul_e(E0, E3, E1);
            a.add_e(E2, E2, E0);
        }
        a.ld_abs_e(E1, m.k_out_w + w as u64);
        a.mul_e(E0, E2, E1);
        a.ld_abs_e(E2, m.tmp + 35);
        a.add_e(E2, E2, E0);
        a.st_abs_e(m.tmp + 35, E2);
    }
    a.ld_abs_e(E0, m.tmp + 35);
}

fn emit_eq_shift_corr64(a: &mut Asm, m: &RamMap, r0_base: u64, r1_base: u64) {
    let shift_mask: u64 = {
        let mut mask = 0u64;
        for l in 0..25 {
            mask |= 1u64 << ((64 - KECCAK_RHO[l]) & 63);
            mask |= 1u64 << ((63 - KECCAK_RHO[l]) & 63);
        }
        mask
    };
    // Put dp tables cleanly inside m.karat_ws (unused here!)
    let mut ws = m.karat_ws;
    let bp_base = ws; ws += 24;
    for j in 0..6u64 {
        a.ld_abs_e(E0, r0_base + j);
        a.ld_abs_e(E1, r1_base + j);
        a.mul_e(E2, E0, E1); // p11
        a.st_abs_e(bp_base + j * 4 + 3, E2);
        a.add_e(E3, E0, E2);
        a.st_abs_e(bp_base + j * 4 + 2, E3);
        a.add_e(E3, E1, E2);
        a.st_abs_e(bp_base + j * 4 + 1, E3);
        a.add_e(E3, E0, E1);
        a.add_e(E3, E3, E2);
        a.add1_e(E3, E3);
        a.st_abs_e(bp_base + j * 4, E3);
    }
    let dp1_base = ws; ws += 6 * 8;
    for j in 0..6u64 {
        for s in 0..2u64 {
            for ci in 0..2u64 {
                let mut acc_co = [Vec::new(), Vec::new()];
                for z in 0..2u64 {
                    let sum = z + s + ci;
                    acc_co[(sum >> 1) as usize].push(bp_base + j * 4 + z * 2 + (sum & 1));
                }
                for co in 0..2u64 {
                    let dst = dp1_base + ((j * 8) + s * 4 + ci * 2 + co);
                    if acc_co[co as usize].is_empty() {
                        a.set_e(E0, [0, 0, 0]);
                    } else if acc_co[co as usize].len() == 1 {
                        a.ld_abs_e(E0, acc_co[co as usize][0]);
                    } else {
                        a.ld_abs_e(E0, acc_co[co as usize][0]);
                        a.ld_abs_e(E1, acc_co[co as usize][1]);
                        a.add_e(E0, E0, E1);
                    }
                    a.st_abs_e(dst, E0);
                }
            }
        }
    }
    let lo_base = ws; ws += 8;
    for k01 in 0..4u64 {
        for co in 0..2u64 {
            a.ld_abs_e(E0, dp1_base + (k01 & 1) * 4 + 0);
            a.ld_abs_e(E1, dp1_base + 8 + (k01 >> 1) * 4 + co);
            a.mul_e(E2, E0, E1);
            a.ld_abs_e(E0, dp1_base + (k01 & 1) * 4 + 1);
            a.ld_abs_e(E1, dp1_base + 8 + (k01 >> 1) * 4 + 2 + co);
            a.mul_e(E0, E0, E1);
            a.add_e(E0, E0, E2);
            a.st_abs_e(lo_base + k01 * 2 + co, E0);
        }
    }
    let mid_base = ws; ws += 16;
    for k23 in 0..4u64 {
        for ci in 0..2u64 {
            for co in 0..2u64 {
                a.ld_abs_e(E0, dp1_base + 16 + (k23 & 1) * 4 + ci * 2 + 0);
                a.ld_abs_e(E1, dp1_base + 24 + (k23 >> 1) * 4 + co);
                a.mul_e(E2, E0, E1);
                a.ld_abs_e(E0, dp1_base + 16 + (k23 & 1) * 4 + ci * 2 + 1);
                a.ld_abs_e(E1, dp1_base + 24 + (k23 >> 1) * 4 + 2 + co);
                a.mul_e(E0, E0, E1);
                a.add_e(E0, E0, E2);
                a.st_abs_e(mid_base + k23 * 4 + ci * 2 + co, E0);
            }
        }
    }
    let lo3_base = ws; ws += 32;
    for k03 in 0..16u64 {
        for co in 0..2u64 {
            a.ld_abs_e(E0, lo_base + (k03 & 3) * 2 + 0);
            a.ld_abs_e(E1, mid_base + (k03 >> 2) * 4 + co);
            a.mul_e(E2, E0, E1);
            a.ld_abs_e(E0, lo_base + (k03 & 3) * 2 + 1);
            a.ld_abs_e(E1, mid_base + (k03 >> 2) * 4 + 2 + co);
            a.mul_e(E0, E0, E1);
            a.add_e(E0, E0, E2);
            a.st_abs_e(lo3_base + k03 * 2 + co, E0);
        }
    }
    let hi_base = ws;
    for k45 in 0..4u64 {
        for ci in 0..2u64 {
            a.ld_abs_e(E0, dp1_base + 40 + (k45 >> 1) * 4 + 0);
            a.ld_abs_e(E1, dp1_base + 40 + (k45 >> 1) * 4 + 1);
            a.add_e(E0, E0, E1);
            a.ld_abs_e(E2, dp1_base + 32 + (k45 & 1) * 4 + ci * 2 + 0);
            a.mul_e(E3, E0, E2);
            a.ld_abs_e(E0, dp1_base + 40 + (k45 >> 1) * 4 + 2);
            a.ld_abs_e(E1, dp1_base + 40 + (k45 >> 1) * 4 + 3);
            a.add_e(E0, E0, E1);
            a.ld_abs_e(E2, dp1_base + 32 + (k45 & 1) * 4 + ci * 2 + 1);
            a.mul_e(E0, E0, E2);
            a.add_e(E0, E0, E3);
            a.st_abs_e(hi_base + k45 * 2 + ci, E0);
        }
    }
    for k in 0..64u64 {
        if ((shift_mask >> k) & 1) == 1 {
            a.ld_abs_e(E0, lo3_base + (k & 15) * 2 + 0);
            a.ld_abs_e(E1, hi_base + (k >> 4) * 2 + 0);
            a.mul_e(E2, E0, E1);
            a.ld_abs_e(E0, lo3_base + (k & 15) * 2 + 1);
            a.ld_abs_e(E1, hi_base + (k >> 4) * 2 + 1);
            a.mul_e(E0, E0, E1);
            a.add_e(E0, E0, E2);
            a.st_abs_e(m.k_corr + k, E0);
        }
    }
}

fn emit_eval_linear_transpose_factored(a: &mut Asm, m: &RamMap, alpha_lane_base: u64) {
    let col_sum_base = m.tmp + 33; // 5 slots
    for x in 0..5u64 {
        a.set_e(E0, [0, 0, 0]);
        for y in 0..5u64 {
            a.ld_abs_e(E1, alpha_lane_base + x + 5 * y);
            a.add_e(E0, E0, E1);
        }
        a.st_abs_e(col_sum_base + x, E0);
    }
    a.set_e(E3, [0, 0, 0]);
    for l_idx in 0..25usize {
        let x = l_idx % 5;
        let r = KECCAK_RHO[l_idx];
        let k_a = (64 - r) & 63;
        let k_b = (63 - r) & 63;
        let pi_l = KECCAK_PI[l_idx];

        a.ld_abs_e(E0, alpha_lane_base + l_idx as u64);
        a.ld_abs_e(E1, col_sum_base + ((x + 4) % 5) as u64);
        a.add_e(E0, E0, E1);
        a.ld_abs_e(E1, m.k_corr + k_a as u64);
        a.mul_e(E2, E0, E1);

        a.ld_abs_e(E0, col_sum_base + ((x + 1) % 5) as u64);
        a.ld_abs_e(E1, m.k_corr + k_b as u64);
        a.mul_e(E0, E0, E1);
        a.add_e(E0, E0, E2);

        a.ld_abs_e(E1, m.k_lane_w + pi_l as u64);
        a.mul_e(E0, E0, E1);
        a.add_e(E3, E3, E0);
    }
    a.mov_e(E0, E3);
}

fn emit_whir(a: &mut Asm, m: &RamMap, l: &Labels) {
    // Load sub_roots & sub_invs into RAM (mu <= 17)
    let (roots, invs) = s1_subspace_roots_and_invs(17);
    for (i, (&r, &inv)) in roots.iter().zip(&invs).enumerate() {
        a.set_r(R0, r);
        a.st_abs_r(m.sub_roots + i as u64, R0);
        a.set_r(R0, inv);
        a.st_abs_r(m.sub_invs + i as u64, R0);
    }

    // phi_ch = samples(16) -> w_f_ch[0..8], w_g_ch[0..8]; batch_lambda = sample()
    a.set_r(R0, 16);
    a.set_r(R1, m.w_f_ch);
    a.call(l.samples_n);
    a.call(l.sample_one);
    a.st_abs_e(m.tmp, E0); // batch_lambda

    // lambdas[0..135] = powers(batch_lambda, 135) -> store in m.w_lambdas[0..135]
    a.set_e(E1, [1, 0, 0]);
    a.st_abs_e(m.w_lambdas, E1);
    a.set_r(R0, 1);
    a.set_r(R1, 135);
    let lbl_lam_lp = a.new_label();
    let lbl_lam_dn = a.new_label();
    a.bind(lbl_lam_lp);
    a.beq_r(R0, R1, lbl_lam_dn);
    a.mul_e(E1, E1, E0);
    a.st_e(R0, E1, m.w_lambdas);
    a.add_imm_r(R0, R0, 1);
    a.jmp(lbl_lam_lp);
    a.bind(lbl_lam_dn);

    // Ring target via Phi(slices): Horner in x = 2 from s_idx = 63 down to 0
    a.set_e(E0, [0, 0, 0]);
    a.st_abs_e(m.tmp + 1, E0); // ring_target = 0
    a.set_r(R0, 64);
    a.set_r(R1, 2);
    let lbl_rt_lp = a.new_label();
    let lbl_rt_dn = a.new_label();
    a.bind(lbl_rt_lp);
    a.beq_zero(R0, lbl_rt_dn);
    a.sub_imm_r(R0, R0, 1);
    a.ld_e(E0, R0, m.k_slices);
    a.set_e(E2, [0, 0, 0]); // psi
    for b in 0..8u64 {
        a.ld_abs_e(E1, m.w_g_ch + b);
        a.mul_e(E1, E0, E1);
        a.add_e(E2, E2, E1);
        if b + 1 < 8 {
            a.sq_e(E0, E0);
        }
    }
    a.mov_e(E0, E2);
    a.set_e(E2, [0, 0, 0]); // phi
    for p in 0..8u64 {
        a.ld_abs_e(E1, m.w_f_ch + p);
        a.mul_e(E1, E0, E1);
        a.add_e(E2, E2, E1);
        if p + 1 < 8 {
            for _ in 0..8 {
                a.sq_e(E0, E0);
            }
        }
    }
    a.ld_abs_e(E1, m.tmp + 1);
    a.mul_ek(E1, E1, R1);
    a.add_e(E1, E1, E2);
    a.st_abs_e(m.tmp + 1, E1);
    a.jmp(lbl_rt_lp);
    a.bind(lbl_rt_dn);

    // Compute c_k[0..64] for ring_weight_ctr
    for b in 0..8u64 {
        a.ld_abs_e(E0, m.w_g_ch + b);
        a.st_abs_e(m.tmp + 10 + b, E0);
    }
    a.set_r(R0, 0); // p = 0..8
    let lbl_ck_p = a.new_label();
    let lbl_ck_pdn = a.new_label();
    a.bind(lbl_ck_p);
    a.set_r(R2, 8);
    a.beq_r(R0, R2, lbl_ck_pdn);
    a.ld_e(E3, R0, m.w_f_ch);
    a.set_r(R1, 0); // b = 0..8
    let lbl_ck_b = a.new_label();
    let lbl_ck_bdn = a.new_label();
    a.bind(lbl_ck_b);
    a.beq_r(R1, R2, lbl_ck_bdn);
    a.ld_e(E0, R1, m.tmp + 10);
    a.mul_e(E1, E3, E0);
    a.pack_r(R2, R0, R1, 3); // 8 * p + b
    a.st_e(R2, E1, m.w_ck);
    for _ in 0..8 {
        a.sq_e(E0, E0);
    }
    a.st_e(R1, E0, m.tmp + 10);
    a.add_imm_r(R1, R1, 1);
    a.set_r(R2, 8);
    a.jmp(lbl_ck_b);
    a.bind(lbl_ck_bdn);
    a.add_imm_r(R0, R0, 1);
    a.jmp(lbl_ck_p);
    a.bind(lbl_ck_pdn);

    // target = lambdas[0] * ring_target + sum point_lambdas * claim_values
    a.ld_abs_e(E0, m.w_lambdas);
    a.ld_abs_e(E1, m.tmp + 1);
    a.mul_e(E0, E0, E1);
    a.st_abs_e(m.tmp + 2, E0); // claim = target

    let r_pi_slot = m.r_pi_slot;
    let mut c_idx = 1u64;
    let add_claim_val = |a: &mut Asm, val_addr: u64, c_idx: &mut u64| {
        a.ld_abs_e(E0, val_addr);
        a.ld_abs_e(E1, m.w_lambdas + *c_idx);
        a.mul_e(E0, E0, E1);
        a.ld_abs_e(E2, m.tmp + 2);
        a.add_e(E2, E2, E0);
        a.st_abs_e(m.tmp + 2, E2);
        *c_idx += 1;
    };
    for i in 0..3u64 { add_claim_val(a, m.bus_mem + i, &mut c_idx); }
    add_claim_val(a, m.bus_mem_fin, &mut c_idx);
    add_claim_val(a, m.bus_bc_fin, &mut c_idx);
    for t in 0..S1_N_TABLES {
        for col in 0..S1_TABLE_WIDTHS[t] {
            if t == S1_T_KECCAK && (41..97).contains(&col) {
                continue; // Virtual
            }
            add_claim_val(a, m.t_evals[t] + col as u64, &mut c_idx);
        }
    }
    // 3 pi_limbs: pub_in[0] in PubInReadR(4,5,6), pub_in[1] in PubInReadR(7,8,9)
    a.ld_abs_e(E2, r_pi_slot); // r_pi
    a.add1_e(E3, E2);          // 1 + r_pi
    for limb in 0..3u8 {
        a.emit(MicroOp::PubInReadR { rd: R0, idx: 4 + limb });
        a.mul_ek(E0, E3, R0);
        a.emit(MicroOp::PubInReadR { rd: R0, idx: 7 + limb });
        a.mul_ek(E1, E2, R0);
        a.add_e(E0, E0, E1);
        a.ld_abs_e(E1, m.w_lambdas + c_idx);
        a.mul_e(E0, E0, E1);
        a.ld_abs_e(E1, m.tmp + 2);
        a.add_e(E1, E1, E0);
        a.st_abs_e(m.tmp + 2, E1);
        c_idx += 1;
    }
    add_claim_val(a, m.ood_val, &mut c_idx);
    assert_eq!(c_idx, 135);
    a.ld_abs_e(E0, m.tmp + 2);
    a.st_abs_e(m.tmp + 30, E0); // save initial target
    a.ld_abs_r(R0, m.hdr_log_mem);
    a.st_abs_r(m.tmp + 35, R0);

    // WHIR levels loop: level = 0..cfg_levels
    a.set_r(R0, 0);
    a.st_abs_r(m.tmp + 3, R0); // level = 0
    a.st_abs_r(m.tmp + 4, R0); // folds_len = 0
    a.st_abs_r(m.tmp + 5, R0); // glued_len = 0
    let lbl_w_lvl = a.new_label();
    let lbl_w_final = a.new_label();
    a.bind(lbl_w_lvl);
    a.ld_abs_r(R0, m.tmp + 3); // level
    a.set_r(R1, m.cfg_folds);
    a.add_r(R1, R1, R0);
    a.ld_r(R1, R1, 0);
    a.st_abs_r(m.tmp + 6, R1); // fold_count
    a.set_r(R1, m.cfg_lirs);
    a.add_r(R1, R1, R0);
    a.ld_r(R1, R1, 0);
    a.st_abs_r(m.tmp + 7, R1); // level_rate

    // verify_sumcheck(claim, 3, [None; fold_count])
    a.set_r(R0, 0);
    for i in 0..6u64 {
        a.st_abs_r(m.sc_is_eq + i, R0);
    }
    a.ld_abs_e(E0, m.tmp + 2);
    a.set_r(R0, 3);
    a.ld_abs_r(R1, m.tmp + 6);
    a.call(l.verify_sc);
    a.st_abs_e(m.tmp + 2, E0); // claim = folded
    // Append sc_pt[0..fold_count] to w_folds[folds_len..]
    a.ld_abs_r(R0, m.tmp + 6); // fold_count
    a.ld_abs_r(R1, m.tmp + 4); // folds_len
    a.set_r(R2, 0);
    let lbl_app = a.new_label();
    let lbl_app_dn = a.new_label();
    a.bind(lbl_app);
    a.beq_r(R2, R0, lbl_app_dn);
    a.set_r(R3, m.sc_pt);
    a.add_r(R3, R3, R2);
    a.ld_e(E0, R3, 0);
    a.set_r(R3, m.w_folds);
    a.add_r(R3, R3, R1);
    a.add_r(R3, R3, R2);
    a.st_e(R3, E0, 0);
    a.add_imm_r(R2, R2, 1);
    a.jmp(lbl_app);
    a.bind(lbl_app_dn);
    a.add_r(R1, R1, R0);
    a.st_abs_r(m.tmp + 4, R1); // folds_len += fold_count

    // mu = 23 - folds_len; depth = mu + level_rate; row_words = 64 if level==0 else (3 << fold_count)
    a.set_r(R0, 23);
    a.sub_r(R0, R0, R1, 0);
    a.st_abs_r(m.tmp + 8, R0); // mu
    a.ld_abs_r(R1, m.tmp + 7);
    a.add_r(R1, R0, R1);
    a.st_abs_r(m.tmp + 9, R1); // depth
    a.ld_abs_r(R0, m.tmp + 3); // level
    a.set_r(R1, 0);
    let lbl_rw_ext = a.new_label();
    let lbl_rw_set = a.new_label();
    let lbl_is0 = a.new_label();
    a.beq_r(R0, R1, lbl_is0);
    a.jmp(lbl_rw_ext);
    a.bind(lbl_is0);
    a.set_r(R0, 64);
    a.st_abs_r(m.sub_tmp + 21, R0);
    a.jmp(lbl_rw_set);
    a.bind(lbl_rw_ext);
    // fold_count is 4 or 5 -> row_words = 3 * 16 = 48 or 3 * 32 = 96!
    a.ld_abs_r(R0, m.tmp + 6);
    a.set_r(R1, 5);
    let lbl_rw48 = a.new_label();
    a.blt_r(R0, R1, lbl_rw48);
    a.set_r(R0, 96);
    a.st_abs_r(m.sub_tmp + 21, R0);
    a.jmp(lbl_rw_set);
    a.bind(lbl_rw48);
    a.set_r(R0, 48);
    a.st_abs_r(m.sub_tmp + 21, R0);
    a.bind(lbl_rw_set);

    // Check if level == cfg_levels - 1
    a.ld_abs_r(R0, m.tmp + 3);
    a.add_imm_r(R0, R0, 1);
    a.ld_abs_r(R1, m.cfg_levels);
    a.beq_r(R0, R1, lbl_w_final);

    // Intermediate level
    a.call(l.next_e);
    a.st_abs_e(m.tmp + 56, E0); // next_root[0..3]
    a.call(l.next_u64);
    a.st_abs_r(m.tmp + 57, R0); // next_root[3]
    // Wait: next_root is 32 bytes = 4 u64s! Calling next_e + next_u64 reads 24 + 8 = 32 bytes and absorbs all 32!
    // Store glued OOD at g_idx = glued_len
    a.ld_abs_r(R0, m.tmp + 8); // mu
    a.ld_abs_r(R1, m.tmp + 5); // glued_len
    // ood_pt dst = w_glued_ood + g_idx * 17
    a.set_r(R2, 0);
    a.pack_r(R3, R1, R2, 4);
    a.add_r(R1, R3, R1); // 17 * g_idx
    a.add_imm_r(R1, R1, m.w_glued_ood);
    a.call(l.samples_n);
    a.call(l.next_e);
    a.st_abs_e(m.tmp + 58, E0); // ood_value

    // verify_pow(cfg_pow[level])
    a.ld_abs_r(R0, m.tmp + 3);
    a.set_r(R1, m.cfg_pow);
    a.add_r(R1, R1, R0);
    a.ld_r(R0, R1, 0);
    a.call(l.verify_pow);

    // queries = sample_queries(depth, cfg_queries[level])
    a.ld_abs_r(R0, m.tmp + 3);
    a.set_r(R1, m.cfg_queries);
    a.add_r(R1, R1, R0);
    a.ld_r(R1, R1, 0);
    a.st_abs_r(m.tmp + 59, R1); // n_q
    a.ld_abs_r(R0, m.tmp + 9);  // depth
    a.call(l.sample_queries);

    // lambda = sample(); query_weights = powers(lambda, n_q) -> tmp+30..45? Use w_glued_qw + g1_idx*16!
    a.call(l.sample_one);
    a.st_abs_e(m.tmp + 60, E0); // lambda

    // verify_merkle(depth, n_q)
    a.ld_abs_r(R0, m.tmp + 9);
    a.ld_abs_r(R1, m.tmp + 59);
    a.call(l.verify_merkle);

    // batched = sum_q qw[q] * fold_row(...)
    a.ld_abs_e(E0, m.tmp + 60); // lambda
    a.ld_abs_r(R0, m.tmp + 5);  // g_idx (for OOD), g_idx + 1 (for queries)
    a.add_imm_r(R0, R0, 1);
    a.set_r(R2, 0);
    a.pack_r(R1, R0, R2, 4);    // 16 * (g_idx + 1)
    a.add_imm_r(R1, R1, m.w_glued_qw);
    a.st_abs_r(m.tmp + 61, R1); // qw_ptr
    a.set_e(E1, [1, 0, 0]);
    a.ld_abs_r(R2, m.tmp + 59); // n_q
    a.set_r(R3, 0);
    let lbl_pw_q = a.new_label();
    let lbl_pw_qdn = a.new_label();
    a.bind(lbl_pw_q);
    a.beq_r(R3, R2, lbl_pw_qdn);
    a.add_r(R0, R1, R3);
    a.st_e(R0, E1, 0);
    a.mul_e(E1, E1, E0);
    a.add_imm_r(R3, R3, 1);
    a.jmp(lbl_pw_q);
    a.bind(lbl_pw_qdn);

    // Fold each opened row and dot with qw_ptr -> m.tmp+62 (batched)
    a.set_e(E0, [0, 0, 0]);
    a.st_abs_e(m.tmp + 62, E0);
    a.set_r(R0, 0);
    a.st_abs_r(m.tmp + 63, R0); // q = 0
    let lbl_fold_q = a.new_label();
    let lbl_fold_qdn = a.new_label();
    a.bind(lbl_fold_q);
    a.ld_abs_r(R0, m.tmp + 63);
    a.ld_abs_r(R1, m.tmp + 59);
    a.beq_r(R0, R1, lbl_fold_qdn);
    a.call(l.fold_row); // folds row q using sc_pt[0..fold_count] -> E0
    a.ld_abs_r(R0, m.tmp + 63);
    a.ld_abs_r(R1, m.tmp + 61);
    a.add_r(R1, R1, R0);
    a.ld_e(E1, R1, 0);
    a.mul_e(E0, E0, E1);
    a.ld_abs_e(E2, m.tmp + 62);
    a.add_e(E2, E2, E0);
    a.st_abs_e(m.tmp + 62, E2);
    // Also save query index m_orig_pos[q] into w_glued_q + 16*(g_idx+1) + q
    a.ld_abs_r(R1, m.tmp + 5);
    a.add_imm_r(R1, R1, 1);
    a.set_r(R3, 0);
    a.pack_r(R1, R1, R3, 4);
    a.add_imm_r(R1, R1, m.w_glued_q);
    a.add_r(R1, R1, R0); // R1 = dst (R0 is q, still intact!)
    a.set_r(R3, m.m_orig_pos);
    a.add_r(R3, R3, R0);
    a.ld_r(R2, R3, 0);   // R2 = m_orig_pos[q]
    a.st_r(R1, R2, 0);
    a.add_imm_r(R0, R0, 1);
    a.st_abs_r(m.tmp + 63, R0);
    a.jmp(lbl_fold_q);
    a.bind(lbl_fold_qdn);

    // Update claim += lambda * ood_val + lambda^2 * batched, push 2 glued records, current_root = next_root
    a.ld_abs_e(E0, m.tmp + 60); // lambda
    a.ld_abs_e(E1, m.tmp + 58); // ood_val
    a.mul_e(E1, E0, E1);
    a.ld_abs_e(E2, m.tmp + 2);  // claim
    a.add_e(E2, E2, E1);
    a.sq_e(E3, E0);             // lambda^2
    a.ld_abs_e(E1, m.tmp + 62); // batched
    a.mul_e(E1, E3, E1);
    a.add_e(E2, E2, E1);
    a.st_abs_e(m.tmp + 2, E2);

    // Record OOD glued (at g_idx) & Query glued (at g_idx + 1)
    a.ld_abs_r(R0, m.tmp + 5); // g_idx
    a.set_r(R1, m.w_glued_scalar); a.add_r(R1, R1, R0);
    a.st_e(R1, E0, 0);
    a.st_e(R1, E3, 1);
    a.ld_abs_r(R2, m.tmp + 4); // folds_len
    a.set_r(R1, m.w_glued_start); a.add_r(R1, R1, R0);
    a.st_r(R1, R2, 0);
    a.st_r(R1, R2, 1);
    a.set_r(R1, m.w_glued_is_ood); a.add_r(R1, R1, R0);
    a.set_r(R2, 1); a.st_r(R1, R2, 0);
    a.set_r(R2, 0); a.st_r(R1, R2, 1);
    a.ld_abs_r(R2, m.tmp + 8); // mu
    a.set_r(R1, m.w_glued_mu); a.add_r(R1, R1, R0);
    a.st_r(R1, R2, 0);
    a.st_r(R1, R2, 1);
    a.ld_abs_r(R2, m.tmp + 59); // n_q
    a.set_r(R1, m.w_glued_nq); a.add_r(R1, R1, R0);
    a.st_r(R1, R2, 1);
    a.add_imm_r(R0, R0, 2);
    a.st_abs_r(m.tmp + 5, R0);

    a.ld_abs_e(E0, m.tmp + 56);
    a.st_abs_e(m.cur_root_0, E0);
    a.ld_abs_r(R0, m.tmp + 57);
    a.st_abs_r(m.cur_root_1, R0);
    a.ld_abs_r(R0, m.tmp + 3);
    a.add_imm_r(R0, R0, 1);
    a.st_abs_r(m.tmp + 3, R0);
    a.jmp(lbl_w_lvl);

    // ---- Final WHIR level ----
    a.bind(lbl_w_final);
    // res_len = 1 << mu
    a.ld_abs_r(R1, m.tmp + 8); // mu
    a.set_r(R0, 1);
    let lbl_rl = a.new_label();
    let lbl_rldn = a.new_label();
    a.bind(lbl_rl);
    a.set_r(R2, 0);
    a.beq_r(R1, R2, lbl_rldn);
    a.add_r(R0, R0, R0);
    a.set_r(R2, 1);
    a.sub_r(R1, R1, R2, 0);
    a.jmp(lbl_rl);
    a.bind(lbl_rldn);
    a.st_abs_r(m.tmp + 56, R0); // res_len
    a.set_r(R1, m.w_res);
    a.call(l.next_e_n);

    // verify_pow
    a.ld_abs_r(R0, m.tmp + 3);
    a.set_r(R1, m.cfg_pow);
    a.add_r(R1, R1, R0);
    a.ld_r(R0, R1, 0);
    a.call(l.verify_pow);

    // queries = sample_queries(depth, cfg_queries[level])
    a.ld_abs_r(R0, m.tmp + 3);
    a.set_r(R1, m.cfg_queries);
    a.add_r(R1, R1, R0);
    a.ld_r(R1, R1, 0);
    a.st_abs_r(m.tmp + 59, R1);
    a.ld_abs_r(R0, m.tmp + 9);
    a.call(l.sample_queries);
    a.ld_abs_r(R0, m.tmp + 9);
    a.ld_abs_r(R1, m.tmp + 59);
    a.call(l.verify_merkle);

    // Check final queries: fold_row(q) == novel_eval_ek(residual, novel_basis_at(subspace, q))
    a.set_r(R0, 0);
    a.st_abs_r(m.tmp + 63, R0);
    let lbl_fq = a.new_label();
    let lbl_fqdn = a.new_label();
    a.bind(lbl_fq);
    a.ld_abs_r(R0, m.tmp + 63);
    a.ld_abs_r(R1, m.tmp + 59);
    a.beq_r(R0, R1, lbl_fqdn);
    a.call(l.fold_row);
    a.st_abs_e(m.tmp + 60, E0); // lhs
    a.ld_abs_r(R0, m.tmp + 63);
    a.set_r(R1, m.m_orig_pos);
    a.add_r(R1, R1, R0);
    a.ld_r(R0, R1, 0); // q
    emit_novel_basis_at(a, m); // fills karat_ws[0..mu] (u64s)
    // Expand basis[0..res_len] into karat_ws[32..32+res_len] and dot with w_res
    a.set_r(R0, 1);
    a.st_abs_r(m.karat_ws + 32, R0); // basis[0] = 1
    a.set_r(R0, 0);
    a.st_abs_r(m.tmp + 61, R0);      // v_idx = 0
    a.set_r(R5, 1);                  // cur_n = 1
    let lbl_nb_v = a.new_label();
    let lbl_nb_vdn = a.new_label();
    a.bind(lbl_nb_v);
    a.ld_abs_r(R1, m.tmp + 56); // res_len
    a.beq_r(R5, R1, lbl_nb_vdn);
    a.ld_abs_r(R0, m.tmp + 61);
    a.ld_r(R4, R0, m.karat_ws); // what[v_idx]
    a.add_imm_r(R0, R0, 1);
    a.st_abs_r(m.tmp + 61, R0);
    a.set_r(R0, m.karat_ws + 32);    // src = karat_ws+32
    a.add_r(R2, R0, R5);             // dst = src + cur_n, end = dst!
    a.add_imm_r(R1, R2, 0);
    a.set_r(R3, 4);
    let lbl_nb_i4 = a.new_label();
    let lbl_nb_i = a.new_label();
    let lbl_nb_idn = a.new_label();
    a.blt_r(R5, R3, lbl_nb_i);
    a.bind(lbl_nb_i4);
    a.beq_r(R0, R1, lbl_nb_idn);
    for off in 0..4u64 {
        a.ld_r(R3, R0, off);
        a.mul_k(R3, R3, R4);
        a.st_r(R2, R3, off);
    }
    a.add_imm_r(R0, R0, 4);
    a.add_imm_r(R2, R2, 4);
    a.jmp(lbl_nb_i4);
    a.bind(lbl_nb_i);
    a.beq_r(R0, R1, lbl_nb_idn);
    a.ld_r(R3, R0, 0);
    a.mul_k(R3, R3, R4);
    a.st_r(R2, R3, 0);
    a.add_imm_r(R0, R0, 1);
    a.add_imm_r(R2, R2, 1);
    a.jmp(lbl_nb_i);
    a.bind(lbl_nb_idn);
    a.add_r(R5, R5, R5);
    a.jmp(lbl_nb_v);
    a.bind(lbl_nb_vdn);
    // rhs = sum w_res[i] * basis[i] (4x unrolled when res_len >= 4)
    a.set_e(E0, [0, 0, 0]);
    a.set_r(R4, m.w_res);
    a.set_r(R5, m.karat_ws + 32);
    a.add_r(R1, R4, R1); // end = m.w_res + res_len (R1 still holds res_len!)
    let lbl_nbe4 = a.new_label();
    let lbl_nbe = a.new_label();
    let lbl_nbedn = a.new_label();
    a.ld_abs_r(R2, m.tmp + 56);
    a.set_r(R3, 4);
    a.blt_r(R2, R3, lbl_nbe);
    a.bind(lbl_nbe4);
    a.beq_r(R4, R1, lbl_nbedn);
    for off in 0..4u64 {
        a.ld_e(E1, R4, off);
        a.ld_r(R2, R5, off);
        a.mul_ek(E1, E1, R2);
        a.add_e(E0, E0, E1);
    }
    a.add_imm_r(R4, R4, 4);
    a.add_imm_r(R5, R5, 4);
    a.jmp(lbl_nbe4);
    a.bind(lbl_nbe);
    a.beq_r(R4, R1, lbl_nbedn);
    a.ld_e(E1, R4, 0);
    a.ld_r(R2, R5, 0);
    a.mul_ek(E1, E1, R2);
    a.add_e(E0, E0, E1);
    a.add_imm_r(R4, R4, 1);
    a.add_imm_r(R5, R5, 1);
    a.jmp(lbl_nbe);
    a.bind(lbl_nbedn);
    a.ld_abs_e(E1, m.tmp + 60);
    a.emit(MicroOp::AssertEqE { es1: E0, es2: E1 });
    a.ld_abs_r(R0, m.tmp + 63);
    a.add_imm_r(R0, R0, 1);
    a.st_abs_r(m.tmp + 63, R0);
    a.jmp(lbl_fq);
    a.bind(lbl_fqdn);

    // Tail sumcheck over mu rounds (count 3, None) -> sc_pt[0..mu], sc_claim -> tmp+2
    a.set_r(R1, 0);
    for i in 0..8u64 {
        a.st_abs_r(m.sc_is_eq + i, R1);
    }
    a.ld_abs_e(E0, m.tmp + 2);
    a.set_r(R0, 3);
    a.ld_abs_r(R1, m.tmp + 8);
    a.call(l.verify_sc);
    a.st_abs_e(m.tmp + 2, E0); // sc_claim

    // point = [folds, tail] (len 23), rot_pt = [point[lane_folds..], point[..lane_folds]]
    a.ld_abs_r(R0, m.tmp + 4); // folds_len
    a.ld_abs_r(R1, m.tmp + 8); // mu
    a.set_r(R2, 0);
    let lbl_pt_f = a.new_label();
    let lbl_pt_fdn = a.new_label();
    a.bind(lbl_pt_f);
    a.beq_r(R2, R0, lbl_pt_fdn);
    a.set_r(R3, m.w_folds);
    a.add_r(R3, R3, R2);
    a.ld_e(E0, R3, 0);
    a.set_r(R3, m.w_point);
    a.add_r(R3, R3, R2);
    a.st_e(R3, E0, 0);
    a.add_imm_r(R2, R2, 1);
    a.jmp(lbl_pt_f);
    a.bind(lbl_pt_fdn);
    a.set_r(R2, 0);
    let lbl_pt_t = a.new_label();
    let lbl_pt_tdn = a.new_label();
    a.bind(lbl_pt_t);
    a.beq_r(R2, R1, lbl_pt_tdn);
    a.set_r(R3, m.sc_pt);
    a.add_r(R3, R3, R2);
    a.ld_e(E0, R3, 0);
    a.set_r(R3, m.w_point);
    a.add_r(R3, R3, R0);
    a.add_r(R3, R3, R2);
    a.st_e(R3, E0, 0);
    a.add_imm_r(R2, R2, 1);
    a.jmp(lbl_pt_t);
    a.bind(lbl_pt_tdn);

    // Rotate by cfg_folds[0] (5 or 6) -> w_rot_pt[0..23], w_rot_0[0..23] = 1 + rot_pt, w_rot_1 = rot_pt
    a.ld_abs_r(R0, m.cfg_folds); // lane_folds (5 or 6)
    a.set_r(R1, 0);
    let lbl_rot = a.new_label();
    let lbl_rotdn = a.new_label();
    a.bind(lbl_rot);
    a.set_r(R2, 23);
    a.beq_r(R1, R2, lbl_rotdn);
    a.add_r(R2, R1, R0); // (i + lf) % 23
    a.set_r(R3, 23);
    let lbl_nomod = a.new_label();
    a.blt_r(R2, R3, lbl_nomod);
    a.sub_r(R2, R2, R3, 0);
    a.bind(lbl_nomod);
    a.set_r(R3, m.w_point);
    a.add_r(R3, R3, R2);
    a.ld_e(E0, R3, 0);
    a.set_r(R3, m.w_rot_pt);
    a.add_r(R3, R3, R1);
    a.st_e(R3, E0, 0);
    a.set_r(R3, m.w_rot_1);
    a.add_r(R3, R3, R1);
    a.st_e(R3, E0, 0);
    a.add1_e(E0, E0);
    a.set_r(R3, m.w_rot_0);
    a.add_r(R3, R3, R1);
    a.st_e(R3, E0, 0);
    a.add_imm_r(R1, R1, 1);
    a.jmp(lbl_rot);
    a.bind(lbl_rotdn);

    // Compute `weight` = ring_claim + all point_claims + glued claims
    // 1) ring_weight_ctr(k_at[0..21], w_rot_pt[0..21], w_ck)
    for j in 0..21u64 {
        a.ld_abs_e(E0, m.k_at + j);
        a.st_abs_e(m.karat_ws + 150 + j, E0);
    }
    a.set_e(E3, [0, 0, 0]); // rw_total in E3
    a.set_r(R0, 0); // k = 0..64
    a.set_r(R1, 64);
    let lbl_rw_k = a.new_label();
    let lbl_rw_kdn = a.new_label();
    a.bind(lbl_rw_k);
    a.beq_r(R0, R1, lbl_rw_kdn);
    a.ld_e(E0, R0, m.w_ck);
    for j in 0..21u64 {
        a.ld_abs_e(E1, m.karat_ws + 150 + j);
        a.ld_abs_e(E2, m.w_rot_0 + j); // already 1 + w_rot_pt[j]!
        a.add_e(E2, E2, E1);
        a.mul_e(E0, E0, E2);
        a.sq_e(E1, E1);
        a.st_abs_e(m.karat_ws + 150 + j, E1);
    }
    a.add_e(E3, E3, E0);
    a.add_imm_r(R0, R0, 1);
    a.jmp(lbl_rw_k);
    a.bind(lbl_rw_kdn);
    a.st_abs_e(m.tmp + 10, E3);
    // eq_hi for ring_claim (offset=0, qk_vars=21 -> bits 21, 22 are 0!)
    a.ld_abs_e(E1, m.w_rot_0 + 21);
    a.mul_e(E0, E3, E1);
    a.ld_abs_e(E1, m.w_rot_0 + 22);
    a.mul_e(E0, E0, E1);
    a.ld_abs_e(E1, m.w_lambdas); // lambdas[0]
    a.mul_e(E0, E0, E1);
    a.st_abs_e(m.tmp + 11, E0); // total weight!

    a.ld_abs_e(E0, m.tmp + 11);
    a.st_abs_e(m.tmp + 31, E0); // ring_weight * lam0

    // 2) point_claims (single shared DAG for both log_mem == 18 and 19!)
    emit_whir_point_claims_weights(a, m, l);
    a.ld_abs_e(E0, m.tmp + 11);
    a.st_abs_e(m.tmp + 32, E0); // ring + point weight

    // 3) glued claims loop (0..glued_len)
    a.set_r(R0, 0);
    a.st_abs_r(m.tmp + 12, R0); // g = 0
    let lbl_gl = a.new_label();
    let lbl_gldn = a.new_label();
    a.bind(lbl_gl);
    a.ld_abs_r(R0, m.tmp + 12);
    a.ld_abs_r(R1, m.tmp + 5); // glued_len
    a.beq_r(R0, R1, lbl_gldn);
    a.set_r(R1, m.w_glued_mu); a.add_r(R1, R1, R0); a.ld_r(R1, R1, 0); a.st_abs_r(m.tmp + 13, R1); // mu
    a.set_r(R1, m.w_glued_start); a.add_r(R1, R1, R0); a.ld_r(R1, R1, 0); a.st_abs_r(m.tmp + 14, R1); // f_start
    a.set_r(R1, m.w_glued_is_ood); a.add_r(R1, R1, R0); a.ld_r(R1, R1, 0);
    a.set_r(R2, 0);
    let lbl_gq = a.new_label();
    let lbl_g_got = a.new_label();
    a.beq_r(R1, R2, lbl_gq);
    // OOD glued: eq_eval(w_glued_ood + g*17, w_point + f_start, mu)
    a.set_r(R2, 0);
    a.pack_r(R3, R0, R2, 4);
    a.add_r(R0, R3, R0);
    a.add_imm_r(R0, R0, m.w_glued_ood);
    a.ld_abs_r(R1, m.tmp + 14);
    a.add_imm_r(R1, R1, m.w_point);
    a.ld_abs_r(R2, m.tmp + 13);
    a.call(l.eq_eval);
    a.jmp(lbl_g_got);

    a.bind(lbl_gq);
    // induced_weight_ctr(mu, q, qw, w_point + f_start)
    a.set_r(R0, 0);
    a.st_abs_r(m.tmp + 15, R0); // i = 0
    a.set_e(E0, [0, 0, 0]);
    a.st_abs_e(m.tmp + 16, E0); // tot
    let lbl_iw = a.new_label();
    let lbl_iwdn = a.new_label();
    a.bind(lbl_iw);
    a.ld_abs_r(R0, m.tmp + 12); // g
    a.set_r(R1, m.w_glued_nq); a.add_r(R1, R1, R0); a.ld_r(R1, R1, 0);
    a.ld_abs_r(R2, m.tmp + 15);
    a.beq_r(R2, R1, lbl_iwdn);
    a.set_r(R3, 0);
    a.pack_r(R1, R0, R3, 4); // 16 * g
    a.add_r(R1, R1, R2);     // 16 * g + i
    a.st_abs_r(m.tmp + 17, R1);
    a.set_r(R3, m.w_glued_q); a.add_r(R3, R3, R1);
    a.ld_r(R0, R3, 0); // q
    a.ld_abs_r(R3, m.tmp + 13);
    a.st_abs_r(m.tmp + 8, R3); // emit_novel_basis_at uses m.tmp + 8 as mu!
    emit_novel_basis_at(a, m); // fills karat_ws[0..mu]
    a.ld_abs_r(R1, m.tmp + 17);
    a.set_r(R3, m.w_glued_qw); a.add_r(R3, R3, R1);
    a.ld_e(E0, R3, 0); // prod = qw[i]
    a.set_r(R0, 0); // k = 0
    a.ld_abs_r(R1, m.tmp + 13); // mu
    a.ld_abs_r(R4, m.tmp + 14); // f_start
    a.add_imm_r(R4, R4, m.w_point); // w_point + f_start + k
    let lbl_nk = a.new_label();
    let lbl_nkdn = a.new_label();
    a.bind(lbl_nk);
    a.beq_r(R0, R1, lbl_nkdn);
    a.ld_e(E1, R4, 0); // ch
    a.ld_r(R2, R0, m.karat_ws); // val
    a.mul_ek(E2, E1, R2);
    a.add_e(E1, E1, E2);
    a.add1_e(E1, E1);
    a.mul_e(E0, E0, E1);
    a.add_imm_r(R4, R4, 1);
    a.add_imm_r(R0, R0, 1);
    a.jmp(lbl_nk);
    a.bind(lbl_nkdn);
    a.ld_abs_e(E1, m.tmp + 16);
    a.add_e(E1, E1, E0);
    a.st_abs_e(m.tmp + 16, E1);
    a.ld_abs_r(R0, m.tmp + 15);
    a.add_imm_r(R0, R0, 1);
    a.st_abs_r(m.tmp + 15, R0);
    a.jmp(lbl_iw);
    a.bind(lbl_iwdn);
    a.ld_abs_e(E0, m.tmp + 16);

    a.bind(lbl_g_got);
    a.ld_abs_r(R0, m.tmp + 12);
    a.set_r(R1, m.w_glued_scalar); a.add_r(R1, R1, R0);
    a.ld_e(E1, R1, 0);
    a.mul_e(E0, E0, E1);
    a.ld_abs_e(E2, m.tmp + 11);
    a.add_e(E2, E2, E0);
    a.st_abs_e(m.tmp + 11, E2);
    a.add_imm_r(R0, R0, 1);
    a.st_abs_r(m.tmp + 12, R0);
    a.jmp(lbl_gl);
    a.bind(lbl_gldn);

    // res_eval = ml_eval(w_res, mu_final = 23 - folds_len, sc_pt)
    a.set_r(R0, 23);
    a.ld_abs_r(R1, m.tmp + 4);
    a.sub_r(R1, R0, R1, 0); // mu_final
    a.set_r(R0, m.w_res);
    a.set_r(R2, m.sc_pt);
    a.call(l.ml_eval);
    a.st_abs_e(m.tmp + 34, E0); // res_eval
    a.ld_abs_e(E1, m.tmp + 11); // weight
    a.mul_e(E0, E0, E1);
    a.ld_abs_e(E1, m.tmp + 2);  // sc_claim
    a.emit(MicroOp::AssertEqE { es1: E0, es2: E1 });
}

fn emit_fold_row(a: &mut Asm, m: &RamMap, l: &Labels) {
    // Folds m_row_buf[q*96 .. +row_words] using sc_pt[0..fold_count] -> E0
    // R4 = row_ptr (preserved across branches!)
    a.bind(l.fold_row);
    a.ld_abs_r(R0, m.tmp + 63); // q
    a.set_r(R2, 0);
    a.pack_r(R4, R0, R2, 6);
    a.pack_r(R1, R0, R2, 5);
    a.add_r(R4, R1, R4);
    a.add_imm_r(R4, R4, m.m_row_buf);

    a.ld_abs_r(R0, m.tmp + 3); // level
    let lbl_ext = a.new_label();
    let lbl_fold_vals = a.new_label();
    let lbl_k0 = a.new_label();
    a.beq_zero(R0, lbl_k0);
    a.jmp(lbl_ext);

    a.bind(lbl_k0);
    // First fold on reversed 64 K-words using a0 = sc_pt[0] -> 32 F192s in karat_ws[0..32] (2 pairs/iter!)
    a.ld_abs_e(E3, m.sc_pt); // a0
    a.add_imm_r(R4, R4, 60);
    a.set_r(R5, m.karat_ws);
    a.set_r(R0, m.karat_ws + 32);
    let lbl_k0_lp = a.new_label();
    let lbl_k0_dn = a.new_label();
    a.bind(lbl_k0_lp);
    a.beq_r(R5, R0, lbl_k0_dn);
    a.ld_r(R1, R4, 3);
    a.ld_r(R2, R4, 2);
    a.xor_r(R2, R1, R2);
    a.mul_ek(E0, E3, R2);
    a.mov_er(E1, R1);
    a.add_e(E0, E0, E1);
    a.st_e(R5, E0, 0);
    a.ld_r(R1, R4, 1);
    a.ld_r(R2, R4, 0);
    a.xor_r(R2, R1, R2);
    a.mul_ek(E0, E3, R2);
    a.mov_er(E1, R1);
    a.add_e(E0, E0, E1);
    a.st_e(R5, E0, 1);
    a.sub_imm_r(R4, R4, 4);
    a.add_imm_r(R5, R5, 2);
    a.jmp(lbl_k0_lp);
    a.bind(lbl_k0_dn);
    a.set_r(R0, 32); a.st_abs_r(m.tmp + 51, R0); // len = 32
    a.set_r(R0, 1);  a.st_abs_r(m.tmp + 52, R0); // alpha_idx = 1
    a.jmp(lbl_fold_vals);

    a.bind(lbl_ext);
    // Pack row_words/3 (16 or 32, always even!) F192s into karat_ws[0..n_e], 2 per iter!
    a.ld_abs_r(R0, m.sub_tmp + 21); // row_words (48 or 96)
    a.set_r(R1, 48);
    let lbl_e16 = a.new_label();
    let lbl_e_got = a.new_label();
    a.beq_r(R0, R1, lbl_e16);
    a.set_r(R0, 32);
    a.jmp(lbl_e_got);
    a.bind(lbl_e16);
    a.set_r(R0, 16);
    a.bind(lbl_e_got);
    a.st_abs_r(m.tmp + 51, R0); // n_e
    a.set_r(R5, m.karat_ws);
    a.add_r(R0, R5, R0);        // end = karat_ws + n_e
    let lbl_ep_lp = a.new_label();
    let lbl_ep_dn = a.new_label();
    a.bind(lbl_ep_lp);
    a.beq_r(R5, R0, lbl_ep_dn);
    a.ld_r(R2, R4, 0); a.mov_er(E0, R2);
    a.ld_r(R2, R4, 1); a.ins_lane(E0, R2, 1);
    a.ld_r(R2, R4, 2); a.ins_lane(E0, R2, 2);
    a.st_e(R5, E0, 0);
    a.ld_r(R2, R4, 3); a.mov_er(E0, R2);
    a.ld_r(R2, R4, 4); a.ins_lane(E0, R2, 1);
    a.ld_r(R2, R4, 5); a.ins_lane(E0, R2, 2);
    a.st_e(R5, E0, 1);
    a.add_imm_r(R4, R4, 6);
    a.add_imm_r(R5, R5, 2);
    a.jmp(lbl_ep_lp);
    a.bind(lbl_ep_dn);
    a.set_r(R0, 0);
    a.st_abs_r(m.tmp + 52, R0); // alpha_idx = 0

    a.bind(lbl_fold_vals);
    let lbl_fv_a = a.new_label();
    let lbl_fv_dn = a.new_label();
    a.bind(lbl_fv_a);
    a.ld_abs_r(R0, m.tmp + 52);
    a.ld_abs_r(R1, m.tmp + 6); // fold_count
    a.beq_r(R0, R1, lbl_fv_dn);
    a.ld_e(E3, R0, m.sc_pt); // alpha (R0 = alpha_idx, R1 = fold_count)
    a.add_imm_r(R4, R0, 2);
    a.ld_abs_r(R0, m.tmp + 51);
    a.split_r(R2, R0, R0, 1); // h = len / 2
    a.set_r(R2, 1);
    let lbl_fv_last = a.new_label();
    a.beq_r(R0, R2, lbl_fv_last);
    let lbl_fv_no2 = a.new_label();
    let lbl_fv_chk2 = a.new_label();
    let lbl_fv_last2 = a.new_label();
    a.set_r(R2, 2);
    a.beq_r(R0, R2, lbl_fv_chk2);
    a.jmp(lbl_fv_no2);
    a.bind(lbl_fv_chk2);
    a.beq_r(R4, R1, lbl_fv_last2);
    a.bind(lbl_fv_no2);
    a.st_abs_r(m.tmp + 51, R0);
    a.set_r(R5, m.karat_ws);    // dst
    a.set_r(R4, m.karat_ws);    // src (steps +4)
    a.add_r(R1, R5, R0);        // end = karat_ws + h (h is always even >= 2!)
    let lbl_fv_i = a.new_label();
    let lbl_fv_idn = a.new_label();
    a.bind(lbl_fv_i);
    a.beq_r(R5, R1, lbl_fv_idn);
    a.ld_e(E0, R4, 0);
    a.ld_e(E1, R4, 1);
    a.add_e(E1, E0, E1);
    a.mul_e(E1, E1, E3);
    a.add_e(E0, E0, E1);
    a.st_e(R5, E0, 0);
    a.ld_e(E0, R4, 2);
    a.ld_e(E1, R4, 3);
    a.add_e(E1, E0, E1);
    a.mul_e(E1, E1, E3);
    a.add_e(E0, E0, E1);
    a.st_e(R5, E0, 1);
    a.add_imm_r(R4, R4, 4);
    a.add_imm_r(R5, R5, 2);
    a.jmp(lbl_fv_i);
    a.bind(lbl_fv_idn);
    a.ld_abs_r(R0, m.tmp + 52);
    a.add_imm_r(R0, R0, 1);
    a.st_abs_r(m.tmp + 52, R0);
    a.jmp(lbl_fv_a);
    a.bind(lbl_fv_last2);
    a.ld_abs_e(E0, m.karat_ws);
    a.ld_abs_e(E1, m.karat_ws + 1);
    a.add_e(E1, E0, E1);
    a.mul_e(E1, E1, E3);
    a.add_e(E2, E0, E1);
    a.ld_abs_e(E0, m.karat_ws + 2);
    a.ld_abs_e(E1, m.karat_ws + 3);
    a.add_e(E1, E0, E1);
    a.mul_e(E1, E1, E3);
    a.add_e(E0, E0, E1);
    a.sub_imm_r(R4, R4, 1);
    a.ld_e(E3, R4, m.sc_pt);
    a.add_e(E0, E0, E2);
    a.mul_e(E0, E0, E3);
    a.add_e(E0, E0, E2);
    a.ret();
    a.bind(lbl_fv_last);
    a.ld_abs_e(E0, m.karat_ws);
    a.ld_abs_e(E1, m.karat_ws + 1);
    a.add_e(E1, E0, E1);
    a.mul_e(E1, E1, E3);
    a.add_e(E0, E0, E1);
    a.ret();
    a.bind(lbl_fv_dn);
    a.ld_abs_e(E0, m.karat_ws);
    a.ret();
}

fn emit_novel_basis_at(a: &mut Asm, m: &RamMap) {
    // Input: R0 = q, m.tmp + 8 = mu -> writes karat_ws[0..mu]
    a.st_abs_r(m.tmp + 53, R0); // basis = q
    a.set_r(R0, 0);
    a.st_abs_r(m.tmp + 54, R0); // i = 0
    let lbl_nb = a.new_label();
    let lbl_nbdn = a.new_label();
    a.bind(lbl_nb);
    a.ld_abs_r(R0, m.tmp + 54);
    a.ld_abs_r(R1, m.tmp + 8); // mu
    a.beq_r(R0, R1, lbl_nbdn);
    a.ld_r(R1, R0, m.sub_invs);
    a.ld_abs_r(R2, m.tmp + 53); // basis
    a.mul_k(R1, R2, R1);
    a.st_r(R0, R1, m.karat_ws);
    a.sq_k(R1, R2); // basis^2
    a.ld_r(R3, R0, m.sub_roots);
    a.mul_k(R2, R2, R3); // root * basis
    a.xor_r(R1, R1, R2);
    a.st_abs_r(m.tmp + 53, R1);
    a.add_imm_r(R0, R0, 1);
    a.st_abs_r(m.tmp + 54, R0);
    a.jmp(lbl_nb);
    a.bind(lbl_nbdn);
}

fn emit_whir_point_claims_weights(a: &mut Asm, m: &RamMap, l: &Labels) {
    // Build static DAG for eq_suffix_memo over w_rot_0/w_rot_1, and shared eq_evals!
    // Uses runtime `hdr_log_mem` (18 or 19); when 18, multiplies `tmp+20` (`mem_low`) and `tmp+27` (`pi_pt`)
    // by `w_rot_0[18]` so the exact same suffix memo tree `(off >> 19)` applies to MEMORY_0..3!
    a.ld_abs_r(R2, m.hdr_log_mem);
    a.set_r(R0, m.bus_point); a.set_r(R1, m.w_rot_pt); a.call(l.eq_eval); a.st_abs_e(m.tmp + 20, E0);
    a.set_r(R0, m.bus_point); a.set_r(R1, m.w_rot_pt); a.set_r(R2, 18); a.call(l.eq_eval); a.st_abs_e(m.tmp + 21, E0);
    for t in 0..S1_N_TABLES {
        a.set_r(R0, m.t_chis); a.set_r(R1, m.w_rot_pt); a.set_r(R2, S1_TABLE_TAUS[t] as u64); a.call(l.eq_eval);
        a.st_abs_e(m.tmp + 22 + t as u64, E0);
    }
    a.ld_abs_e(E0, m.r_pi_slot); // r_pi
    a.ld_abs_e(E1, m.w_rot_pt);
    a.add_e(E0, E0, E1);
    a.add1_e(E0, E0);
    a.set_r(R0, 1);
    a.ld_abs_r(R1, m.hdr_log_mem);
    let lbl_pi_lp = a.new_label();
    let lbl_pi_dn = a.new_label();
    a.bind(lbl_pi_lp);
    a.beq_r(R0, R1, lbl_pi_dn);
    a.ld_e(E1, R0, m.w_rot_0);
    a.mul_e(E0, E0, E1);
    a.add_imm_r(R0, R0, 1);
    a.jmp(lbl_pi_lp);
    a.bind(lbl_pi_dn);
    // If hdr_log_mem == 18, fold w_rot_0[18] into tmp+20 and tmp+27!
    a.ld_abs_r(R0, m.hdr_log_mem);
    a.set_r(R1, 19);
    let lbl_skip18 = a.new_label();
    a.beq_r(R0, R1, lbl_skip18);
    a.ld_abs_e(E1, m.w_rot_0 + 18);
    a.mul_e(E0, E0, E1);
    a.ld_abs_e(E2, m.tmp + 20);
    a.mul_e(E2, E2, E1);
    a.st_abs_e(m.tmp + 20, E2);
    a.bind(lbl_skip18);
    a.st_abs_e(m.tmp + 27, E0);
    a.set_r(R0, m.ood_pt); a.set_r(R1, m.w_rot_pt); a.set_r(R2, 23); a.call(l.eq_eval); a.st_abs_e(m.tmp + 28, E0);

    // Collect all 134 `(offset, lp_len, low_eq_addr, lam_idx)` using log_mem = 19 placements
    let placements = s1_main_placements(19, 18);
    let mut claims: Vec<(usize, usize, u64, usize)> = Vec::new();
    let mut idx = 1usize;
    for m_col in 0..4usize {
        let (off, vars) = placements[m_col].unwrap();
        claims.push((off, vars, m.tmp + 20, idx)); idx += 1;
    }
    {
        let (off, vars) = placements[S1_BYTECODE_FINAL_COUNTERS].unwrap();
        claims.push((off, vars, m.tmp + 21, idx)); idx += 1;
    }
    for t in 0..S1_N_TABLES {
        let base = S1_GLOBAL_BASES[t];
        for col in 0..S1_TABLE_WIDTHS[t] {
            if t == S1_T_KECCAK && (41..97).contains(&col) { continue; }
            let (off, vars) = placements[base + col].unwrap();
            claims.push((off, vars, m.tmp + 22 + t as u64, idx)); idx += 1;
        }
    }
    for m_col in 0..3usize {
        let (off, vars) = placements[m_col].unwrap();
        claims.push((off, vars, m.tmp + 27, idx)); idx += 1;
    }
    claims.push((0, 23, m.tmp + 28, idx)); idx += 1;
    assert_eq!(idx, 135);

    let mut memo: HashMap<(usize, usize), u64> = HashMap::new();
    let mut next_s = 0u64;
    fn alloc_suf(a: &mut Asm, m: &RamMap, bit_idx: usize, rem_off: usize, memo: &mut HashMap<(usize, usize), u64>, next_s: &mut u64) -> u64 {
        if bit_idx >= 23 { return u64::MAX; }
        if let Some(&s) = memo.get(&(bit_idx, rem_off)) { return s; }
        let tail = alloc_suf(a, m, bit_idx + 1, rem_off >> 1, memo, next_s);
        let factor = if (rem_off & 1) == 1 { m.w_rot_1 + bit_idx as u64 } else { m.w_rot_0 + bit_idx as u64 };
        let dst = m.eq_suf_out + *next_s;
        *next_s += 1;
        assert!(*next_s <= 1024, "eq_suf_out overflow: {next_s}");
        a.ld_abs_e(E0, factor);
        if tail != u64::MAX {
            a.ld_abs_e(E1, tail);
            a.mul_e(E0, E0, E1);
        }
        a.st_abs_e(dst, E0);
        memo.insert((bit_idx, rem_off), dst);
        dst
    }

    for (off, lp_len, low_addr, lam_idx) in claims {
        let hi_addr = alloc_suf(a, m, lp_len, off >> lp_len, &mut memo, &mut next_s);
        a.ld_abs_e(E0, low_addr);
        if hi_addr != u64::MAX {
            a.ld_abs_e(E1, hi_addr);
            a.mul_e(E0, E0, E1);
        }
        a.ld_abs_e(E1, m.w_lambdas + lam_idx as u64);
        a.mul_e(E0, E0, E1);
        a.ld_abs_e(E2, m.tmp + 11);
        a.add_e(E2, E2, E0);
        a.st_abs_e(m.tmp + 11, E2);
    }
}

/// Compile the complete `stage1_bin::verify_stage1` verifier program into a `MicroProgram`.
pub fn build_verify_stage1_program() -> MicroProgram {
    let mut a = Asm::new();
    let m = RamMap::new(&mut a);
    let l = Labels::new(&mut a);

    a.jmp(l.main);
    emit_keccak_and_transcript(&mut a, &m, &l);
    emit_field_and_sumcheck(&mut a, &m, &l);

    // ---- Main `verify_stage1` Control Flow ----
    a.bind(l.main);
    // 1. Absorb S1_DOMAIN_BYTES ("stage1_bin_v1", 13 bytes -> buf[0], buf[1], pos=13)
    a.set_r(R0, u64::from_le_bytes(*b"stage1_b"));
    a.st_abs_r(m.sp_buf, R0);
    a.set_r(R0, u64::from_le_bytes([b'i', b'n', b'_', b'v', b'1', 0, 0, 0]));
    a.st_abs_r(m.sp_buf + 1, R0);
    a.set_r(R0, 13);
    a.st_abs_r(m.sp_pos, R0);

    // 2. Absorb expected_s1_vk[0..4] and pub_in[0..6] from PubInReadR (unaligned offset 5!)
    for idx in 0..10u8 {
        a.emit(MicroOp::PubInReadR { rd: R0, idx });
        a.call(l.abs_u64_unaligned5);
    }

    // 3. Header: cfg_id, log_mem, log_bc, rows[0..5], root0[0..4] (also unaligned 5!)
    let next_u64_u5 = |a: &mut Asm| {
        a.emit(MicroOp::ReadProofU64 { rd: R0 });
        a.st_abs_r(m.tmp, R0);
        a.call(l.abs_u64_unaligned5);
        a.ld_abs_r(R0, m.tmp);
    };
    next_u64_u5(&mut a); // cfg_id == 0 (Stage 1 JB100 4-ary Keccak)
    a.set_r(R1, 0);
    a.emit(MicroOp::AssertEqR { rs1: R0, rs2: R1 });
    let folds = [6u64, 5, 5, 0];
    let lirs = [9u64, 13, 18, 0];
    let qs = [16u64, 11, 8, 0];
    let pows = [30u64, 30, 29, 0];
    a.set_r(R1, 3);
    a.st_abs_r(m.cfg_levels, R1);
    for lv in 0..4u64 {
        a.set_r(R1, folds[lv as usize]); a.st_abs_r(m.cfg_folds + lv, R1);
        a.set_r(R1, lirs[lv as usize]); a.st_abs_r(m.cfg_lirs + lv, R1);
        a.set_r(R1, qs[lv as usize]); a.st_abs_r(m.cfg_queries + lv, R1);
        a.set_r(R1, pows[lv as usize]); a.st_abs_r(m.cfg_pow + lv, R1);
    }

    next_u64_u5(&mut a); // log_mem
    a.st_abs_r(m.hdr_log_mem, R0);
    // Support log_mem in {18, 19} (exact for dev16k & 1m)
    let lbl_lm_ok = a.new_label();
    a.set_r(R1, 18); a.beq_r(R0, R1, lbl_lm_ok);
    a.set_r(R1, 19); a.beq_r(R0, R1, lbl_lm_ok);
    let lbl_fail = a.new_label();
    a.bind(lbl_fail);
    a.emit(MicroOp::Fail);
    a.bind(lbl_lm_ok);

    next_u64_u5(&mut a); // log_bc == 18
    a.set_r(R1, 18);
    a.emit(MicroOp::AssertEqR { rs1: R0, rs2: R1 });

    for t in 0..S1_N_TABLES {
        next_u64_u5(&mut a);
        a.set_r(R1, 1u64 << S1_TABLE_TAUS[t]);
        a.blt_r(R1, R0, lbl_fail);
        a.st_abs_r(m.hdr_rows + t as u64, R0);
    }

    // root0 (4 u64s)
    a.set_e(E3, [0, 0, 0]);
    for lane in 0..3u8 {
        next_u64_u5(&mut a);
        a.ins_lane(E3, R0, lane);
    }
    a.st_abs_e(m.root0_0, E3);
    a.st_abs_e(m.cur_root_0, E3);
    next_u64_u5(&mut a);
    a.st_abs_r(m.root0_1, R0);
    a.st_abs_r(m.cur_root_1, R0);

    // ood_pt = samples(23) -> sp_pos becomes 0 here and stays 8-byte aligned forever!
    a.set_r(R0, 23);
    a.set_r(R1, m.ood_pt);
    a.call(l.samples_n);
    a.call(l.next_e);
    a.st_abs_e(m.ood_val, E0);

    // 4. `verify_bus_balance`
    a.set_r(R0, 16);
    a.set_r(R1, m.bus_weights);
    a.call(l.samples_n);
    a.call(l.sample_one);
    a.st_abs_e(m.bus_beta, E0);

    // GKR grand products (`depth = 21`)
    a.call(l.next_e); // shared
    a.st_abs_e(m.gp_vals, E0);
    a.st_abs_e(m.gp_vals + 1, E0);
    a.call(l.next_e); // count
    a.st_abs_e(m.gp_vals + 2, E0);
    // Reject count_root == 0 immediately
    a.set_e(E1, [0, 0, 0]);
    let lbl_cr_nz = a.new_label();
    let lbl_cr_chk = a.new_label();
    a.beq_e(E0, E1, lbl_cr_chk);
    a.jmp(lbl_cr_nz);
    a.bind(lbl_cr_chk);
    a.emit(MicroOp::Fail);
    a.bind(lbl_cr_nz);

    a.set_r(R0, 0);
    a.st_abs_r(m.tmp + 10, R0); // point_len = 0
    let mut layer = 21usize;
    while layer > 0 {
        let step = if layer % 2 == 1 { 1usize } else { 2usize };
        a.call(l.sample_one);
        a.st_abs_e(m.tmp + 11, E0); // combiner
        // claim = values[0] + c * (values[1] + c * values[2])
        a.set_r(R0, m.gp_vals);
        a.set_r(R1, 3);
        a.call(l.poly_eval);
        // verify_sumcheck(claim, (1<<step)+1, point[0..point_len])
        a.ld_abs_r(R1, m.tmp + 10); // point_len
        a.set_r(R2, 0);
        a.set_r(R4, 1);
        let lbl_eq = a.new_label();
        let lbl_eqdn = a.new_label();
        a.bind(lbl_eq);
        a.beq_r(R2, R1, lbl_eqdn);
        a.ld_e(E1, R2, m.bus_point);
        a.st_e(R2, E1, m.sc_eqs);
        a.st_r(R2, R4, m.sc_is_eq);
        a.add_imm_r(R2, R2, 1);
        a.jmp(lbl_eq);
        a.bind(lbl_eqdn);
        a.set_r(R0, ((1 << step) + 1) as u64);
        a.call(l.verify_sc);
        a.st_abs_e(m.tmp + 12, E0); // sc_claim

        // Read 3 << step children into m.gp_ch
        a.set_r(R0, (3 << step) as u64);
        a.set_r(R1, m.gp_ch);
        a.call(l.next_e_n);
        // Products of each tree's 2 or 4 children -> m.tmp+13..16
        for t in 0..3usize {
            let base = m.gp_ch + (t << step) as u64;
            a.ld_abs_e(E0, base);
            for k in 1..(1 << step) {
                a.ld_abs_e(E1, base + k as u64);
                a.mul_e(E0, E0, E1);
            }
            a.st_abs_e(m.tmp + 13 + t as u64, E0);
        }
        a.set_r(R0, m.tmp + 13);
        a.set_r(R1, 3);
        a.ld_abs_e(E0, m.tmp + 11); // combiner
        a.call(l.poly_eval);
        a.ld_abs_e(E1, m.tmp + 12);
        a.emit(MicroOp::AssertEqE { es1: E0, es2: E1 });

        a.set_r(R0, step as u64);
        a.set_r(R1, m.gp_y);
        a.call(l.samples_n);
        // values[t] = interp(...)
        a.ld_abs_e(E3, m.gp_y); // y0
        for t in 0..3usize {
            let base = m.gp_ch + (t << step) as u64;
            a.ld_abs_e(E0, base);
            a.ld_abs_e(E1, base + 1);
            a.add_e(E1, E0, E1);
            a.mul_e(E1, E1, E3);
            a.add_e(E0, E0, E1);
            if step == 2 {
                a.st_abs_e(m.tmp + 16, E0);
                a.ld_abs_e(E0, base + 2);
                a.ld_abs_e(E1, base + 3);
                a.add_e(E1, E0, E1);
                a.mul_e(E1, E1, E3);
                a.add_e(E0, E0, E1);
                a.ld_abs_e(E1, m.tmp + 16);
                a.add_e(E0, E0, E1);
                a.ld_abs_e(E2, m.gp_y + 1);
                a.mul_e(E0, E0, E2);
                a.add_e(E0, E0, E1);
            }
            a.st_abs_e(m.gp_vals + t as u64, E0);
        }
        // point = [y[0..step], sc_pt[0..point_len]]
        a.ld_abs_r(R0, m.tmp + 10); // point_len
        let lbl_sh_pt = a.new_label();
        let lbl_sh_ptdn = a.new_label();
        a.bind(lbl_sh_pt);
        a.beq_zero(R0, lbl_sh_ptdn);
        a.sub_imm_r(R0, R0, 1);
        a.ld_e(E0, R0, m.sc_pt);
        a.st_e(R0, E0, m.bus_point + step as u64);
        a.jmp(lbl_sh_pt);
        a.bind(lbl_sh_ptdn);
        for k in 0..step as u64 {
            a.ld_abs_e(E0, m.gp_y + k);
            a.st_abs_e(m.bus_point + k, E0);
        }
        a.ld_abs_r(R0, m.tmp + 10);
        a.add_imm_r(R0, R0, step as u64);
        a.st_abs_r(m.tmp + 10, R0);
        layer -= step;
    }

    // mem[0..3], memory_final, bytecode_final
    a.set_r(R0, 3); a.set_r(R1, m.bus_mem); a.call(l.next_e_n);
    a.call(l.next_e); a.st_abs_e(m.bus_mem_fin, E0);
    a.call(l.next_e); a.st_abs_e(m.bus_bc_fin, E0);

    // bc_share sumcheck (`count = 3, 4 rounds`)
    a.call(l.next_e);
    a.st_abs_e(m.bus_bc_share, E0); // bc_share
    a.set_r(R1, 0);
    for i in 0..4u64 { a.st_abs_r(m.sc_is_eq + i, R1); }
    a.set_r(R0, 3);
    a.set_r(R1, 4);
    a.call(l.verify_sc);
    a.st_abs_e(m.tmp + 36, E0); // share_claim
    a.call(l.next_e);
    a.st_abs_e(m.bus_bc_val, E0);
    a.set_r(R0, m.eq_k_out); a.st_abs_r(m.sub_tmp + 44, R0);
    a.set_r(R0, 4); a.set_r(R1, 16); a.set_r(R2, m.sc_pt); a.call(l.eq_kernel_n);
    a.set_r(R0, m.eq_k_out); a.set_r(R1, m.bus_weights); a.set_r(R2, 16); a.call(l.dot);
    a.ld_abs_e(E1, m.bus_bc_val);
    a.mul_e(E0, E0, E1);
    a.ld_abs_e(E1, m.tmp + 36);
    a.emit(MicroOp::AssertEqE { es1: E0, es2: E1 });
    // Note: `emit_bus_totals_and_sels` overwrites `m.tmp+36`, NOT `m.tmp+35` until AFTER `emit_eval_fw`!
    // Wait: `emit_bus_totals_and_sels` uses `m.tmp+0..39`! Let's store `bc_share` in `m.karat_ws + 202` and read it in `emit_eval_fw`? Actually let's check what `emit_bus_totals_and_sels` reads for `bc_share`: it reads `m.tmp+35` INSIDE `emit_eval_fw` BEFORE loop `4` (which uses `m.tmp+36..39`), AND `emit_index_mle` only overwrites `m.tmp+33, 34`! So `m.tmp+35` IS STILL INTACT!!

    // bus_totals & table_sels for log_mem == 18 vs 19
    let lbl_bt18 = a.new_label();
    let lbl_bt_dn = a.new_label();
    a.ld_abs_r(R0, m.hdr_log_mem);
    a.set_r(R1, 18);
    a.beq_r(R0, R1, lbl_bt18);
    emit_bus_totals_and_sels(&mut a, &m, &l, 19);
    a.jmp(lbl_bt_dn);
    a.bind(lbl_bt18);
    emit_bus_totals_and_sels(&mut a, &m, &l, 18);
    a.bind(lbl_bt_dn);

    // 5. `verify_table_sumcheck`
    a.call(l.sample_one); // xi
    a.set_e(E1, [1, 0, 0]);
    a.st_abs_e(m.xi_pows, E1);
    for idx in 1..6u64 {
        a.mul_e(E1, E1, E0);
        a.st_abs_e(m.xi_pows + idx, E1);
    }
    a.set_r(R0, m.xi_pows + 3);
    a.set_r(R1, m.bus_totals);
    a.set_r(R2, 3);
    a.call(l.dot);
    a.set_r(R1, 0);
    for i in 0..17u64 { a.st_abs_r(m.sc_is_eq + i, R1); }
    a.set_r(R0, 5);
    a.set_r(R1, 17);
    a.call(l.verify_sc);
    a.st_abs_e(m.tmp, E0); // sc_claim
    for i in 0..17u64 {
        a.ld_abs_e(E0, m.sc_pt + (16 - i));
        a.st_abs_e(m.t_chis + i, E0);
    }

    // prefix_eq[0..18] -> tmp+1..19; suffix_r[12..18] -> tmp+20..26
    a.set_e(E0, [1, 0, 0]);
    a.st_abs_e(m.tmp + 1, E0);
    for var in 0..17u64 {
        a.ld_abs_e(E1, m.bus_point + var);
        a.ld_abs_e(E2, m.t_chis + var);
        a.add_e(E1, E1, E2);
        a.add1_e(E1, E1);
        a.mul_e(E0, E0, E1);
        a.st_abs_e(m.tmp + 2 + var, E0);
    }
    a.set_e(E0, [1, 0, 0]);
    a.st_abs_e(m.tmp + 20 + 17 - 12, E0);
    for var in (12..17usize).rev() {
        a.ld_abs_e(E1, m.t_chis + var as u64);
        a.mul_e(E0, E0, E1);
        a.st_abs_e(m.tmp + 20 + (var - 12) as u64, E0);
    }
    for (t, &tau) in S1_TABLE_TAUS.iter().enumerate() {
        a.ld_abs_e(E0, m.tmp + 1 + tau as u64);
        a.ld_abs_e(E1, m.tmp + 20 + (tau - 12) as u64);
        a.mul_e(E0, E0, E1);
        a.st_abs_e(m.t_weights + t as u64, E0);
    }

    // Read evals[t], evaluate constraints + weighted bus forms -> terminal (tmp+50)
    let (sel_offsets, _) = s1_sel_offsets();

    a.set_e(E0, [0, 0, 0]);
    a.st_abs_e(m.tmp + 50, E0); // terminal = 0
    for t in 0..S1_N_TABLES {
        a.set_r(R0, S1_TABLE_WIDTHS[t] as u64);
        a.set_r(R1, m.t_evals[t]);
        a.call(l.next_e_n);

        // c_part into tmp+51
        if t == S1_T_ARITH {
            a.ld_abs_e(E0, m.t_evals[0]); // is_mul
            a.add1_e(E1, E0);
            a.mul_e(E0, E0, E1);
            a.ld_abs_e(E1, m.xi_pows);
            a.mul_e(E0, E0, E1);
            a.st_abs_e(m.tmp + 51, E0);
        } else if t == S1_T_JUMP {
            a.ld_abs_e(E0, m.t_evals[3] + 5);  // cond
            a.ld_abs_e(E1, m.t_evals[3] + 12); // w
            a.ld_abs_e(E2, m.t_evals[3] + 13); // b
            a.mul_e(E1, E0, E1);
            a.add_e(E1, E1, E2);
            a.ld_abs_e(E3, m.xi_pows + 1);
            a.mul_e(E1, E1, E3);
            a.add1_e(E2, E2);
            a.mul_e(E0, E0, E2);
            a.ld_abs_e(E3, m.xi_pows + 2);
            a.mul_e(E0, E0, E3);
            a.add_e(E0, E0, E1);
            a.st_abs_e(m.tmp + 51, E0);
        } else {
            a.set_e(E0, [0, 0, 0]);
            a.st_abs_e(m.tmp + 51, E0);
        }

        emit_eval_table_forms_weighted(&mut a, &m, t, &sel_offsets); // returns E0 = f_part
        a.ld_abs_e(E1, m.tmp + 51);
        a.add_e(E0, E0, E1);
        a.ld_abs_e(E1, m.t_weights + t as u64);
        a.mul_e(E0, E0, E1);
        a.ld_abs_e(E2, m.tmp + 50);
        a.add_e(E2, E2, E0);
        a.st_abs_e(m.tmp + 50, E2);
    }
    a.ld_abs_e(E0, m.tmp + 50);
    a.ld_abs_e(E1, m.tmp); // sc_claim
    a.emit(MicroOp::AssertEqE { es1: E0, es2: E1 });

    // 6. `r_pi` + `verify_keccak_stage1`
    a.call(l.sample_one);
    a.st_abs_e(m.r_pi_slot, E0); // save r_pi persistently
    emit_keccak_gkr(&mut a, &m, &l);

    // 7. `verify_stack_with_precommit` (WHIR)
    emit_whir(&mut a, &m, &l);

    // 8. Final checks (`perm_cnt <= 1024`, `proof_pos == proof.len()` inside HaltOk)
    a.ld_abs_r(R0, m.perm_cnt);
    a.set_r(R1, MAX_STAGE1_KECCAKS as u64);
    a.blt_r(R1, R0, lbl_fail);
    a.emit(MicroOp::HaltOk);
    emit_fold_row(&mut a, &m, &l);

    a.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use primitives::field::{F64, F192};
    use std::time::Instant;

    #[test]
    fn descriptors_match_stage1_bin() {
        for t in 0..S1_N_TABLES {
            let (ps, pl, cnts) = s1_table_flushes(t);
            let (s_ps, s_pl, s_cnts) = stage1_bin::layout::table_flushes(t);
            assert_eq!(ps.len(), s_ps.len(), "t={t} push len");
            assert_eq!(pl.len(), s_pl.len(), "t={t} pull len");
            assert_eq!(cnts, s_cnts, "t={t} cnts");
            assert_eq!(s1_table_padding(t).into_iter().map(F64).collect::<Vec<_>>(), stage1_bin::layout::table_padding(t));
        }
        let p_ours = s1_main_placements(19, 18);
        let p_ref = stage1_bin::layout::main_placements(19, 18);
        for (i, (a, b)) in p_ours.iter().zip(&p_ref).enumerate() {
            // Note: s1_main_placements stores KECCAK slots in places where main_placements stores None (because keccak_column handles them)
            if i < S1_GLOBAL_BASES[S1_T_KECCAK] {
                assert_eq!(a.map(|(o, v)| (o, v)), b.map(|p| (p.offset, p.variables)), "col {i}");
            }
        }
    }

    #[test]
    fn microvm_verifies_stage1_dev16k_and_1m_and_rejects_tampers() {
        let prog = build_verify_stage1_program();
        eprintln!("Compiled MicroVM ROM: {} ops", prog.rom_words);

        for name in ["dev16k", "1m"] {
            let (expected_vk, pub_in, s1_proof) = crate::fixture_stage1(name);

            let t0 = Instant::now();
            let exec = execute_microvm(&prog, expected_vk, pub_in, &s1_proof, 1_000_000, true)
                .expect("microvm verify_stage1");
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            let st = &exec.stats;
            eprintln!(
                "[{name}] MicroVM OK in {ms:.2}ms | cycles={} rom={} max_ram={} keccak={} | f192_mul={} f192_ek={} f192_sq={} f64_mul={} clmul64={} xor64={} loads={} stores={}",
                st.total_cycles, st.rom_len, st.max_ram_addr, st.keccak_perms,
                st.f192_mul_calls, st.f192_mul_ek_calls, st.f192_sq_calls, st.f64_mul_calls,
                st.clmul64_total, st.xor64_calls, st.mem_loads, st.mem_stores,
            );
            // Profile trace ops
            let mut op_counts: std::collections::BTreeMap<&'static str, usize> = std::collections::BTreeMap::new();
            let mut sec_counts = [0usize; 6];
            let mut sec_fmul = [0usize; 6];
            let mut sec_fek = [0usize; 6];
            let mut sec_xor = [0usize; 6];
            let mut sec_mem = [0usize; 6];
            for ev in &exec.trace {
                let s = if ev.pc < 986 { 0 } else if ev.pc < 1912 { 1 } else if ev.pc < 11403 { 2 } else if ev.pc < 17638 { 3 } else if ev.pc < 27851 { 4 } else { 5 };
                sec_counts[s] += 1;
                if ev.f192_mul_ev.is_some() { sec_fmul[s] += 1; }
                if ev.f192_mul_ek_ev.is_some() { sec_fek[s] += 1; }
                sec_xor[s] += ev.xor64_n as usize;
                if ev.mem_access.is_some() { sec_mem[s] += 1; }
                let tag = match ev.op {
                    MicroOp::SetImmR { .. } => "SetImmR",
                    MicroOp::AddImmR { .. } => "AddImmR",
                    MicroOp::IntAddR { .. } => "IntAddR",
                    MicroOp::IntSubR { .. } => "IntSubR",
                    MicroOp::SplitBitsR { .. } => "SplitBitsR",
                    MicroOp::PackShiftR { .. } => "PackShiftR",
                    MicroOp::SetImmEK { .. } => "SetImmEK",
                    MicroOp::MovE { .. } => "MovE",
                    MicroOp::MovER { .. } => "MovER",
                    MicroOp::MovRE { .. } => "MovRE",
                    MicroOp::InsertLaneE { .. } => "InsertLaneE",
                    MicroOp::LoadE { .. } => "LoadE",
                    MicroOp::StoreE { .. } => "StoreE",
                    MicroOp::LoadR { .. } => "LoadR",
                    MicroOp::StoreR { .. } => "StoreR",
                    MicroOp::PubInReadR { .. } => "PubInReadR",
                    MicroOp::ReadProofU64 { .. } => "ReadProofU64",
                    MicroOp::ReadProofE { .. } => "ReadProofE",
                    MicroOp::Xor64R { .. } => "Xor64R",
                    MicroOp::F192Add { .. } => "F192Add",
                    MicroOp::F192AddOne { .. } => "F192AddOne",
                    MicroOp::F192Mul { .. } => "F192Mul",
                    MicroOp::F192MulEK { .. } => "F192MulEK",
                    MicroOp::F192Sq { .. } => "F192Sq",
                    MicroOp::F64MulR { .. } => "F64MulR",
                    MicroOp::F64SqR { .. } => "F64SqR",
                    MicroOp::KeccakIoE { .. } => "KeccakIoE",
                    MicroOp::KeccakPermStep { .. } => "KeccakPermStep",
                    MicroOp::BranchEqR { .. } => "BranchEqR",
                    MicroOp::BranchLtR { .. } => "BranchLtR",
                    MicroOp::BranchEqE { .. } => "BranchEqE",
                    MicroOp::Call { .. } => "Call",
                    MicroOp::Ret => "Ret",
                    MicroOp::AssertEqR { .. } => "AssertEqR",
                    MicroOp::AssertLeR { .. } => "AssertLeR",
                    MicroOp::AssertEqE { .. } => "AssertEqE",
                    MicroOp::Fail => "Fail",
                    MicroOp::HaltOk => "HaltOk",
                };
                *op_counts.entry(tag).or_default() += 1;
            }
            eprintln!("[{name}] sections [keccak_tr, field_sc, hdr+bus, table_sc, keccak_gkr, whir] cycles={sec_counts:?}");
            eprintln!("[{name}] sec f192_mul={sec_fmul:?} f192_ek={sec_fek:?} xor64={sec_xor:?} mem={sec_mem:?}");
            let mut fn_counts: std::collections::BTreeMap<&'static str, usize> = std::collections::BTreeMap::new();
            for ev in &exec.trace {
                let f = if ev.pc < 63 { "keccak_sp/tmp" }
                else if ev.pc < 150 { "abs_u64" }
                else if ev.pc < 240 { "sample_one/n" }
                else if ev.pc < 300 { "next_u64/e/n" }
                else if ev.pc < 395 { "verify_pow" }
                else if ev.pc < 530 { "sample_queries" }
                else if ev.pc < 992 { "verify_merkle" }
                else if ev.pc < 1030 { "poly_eval/dot/eq" }
                else if ev.pc < 1160 { "eq_kernel_n" }
                else if ev.pc < 1260 { "verify_sc" }
                else if ev.pc < 1330 { "ml_eval" }
                else if ev.pc < 1666 { "karat64_corr" }
                else { "main" };
                *fn_counts.entry(f).or_default() += 1;
            }
            let mut ftop: Vec<_> = fn_counts.into_iter().collect();
            ftop.sort_by(|a, b| b.1.cmp(&a.1));
            eprintln!("[{name}] fn_counts: {ftop:?}");
            let mut top: Vec<_> = op_counts.iter().map(|(&k, &v)| (k, v)).collect();
            top.sort_by(|a, b| b.1.cmp(&a.1));
            eprintln!("[{name}] top ops: {:?}", &top[..top.len().min(12)]);
            let u64_ops_cnt: usize = ["SplitBitsR", "PackShiftR", "IntSubR", "BranchLtR", "AssertLeR"]
                .iter().map(|k| op_counts.get(k).copied().unwrap_or(0)).sum();
            eprintln!("[{name}] u64_op_cnt={u64_ops_cnt} (Split={}, Pack={}, Sub={}, Blt={}, Ale={})",
                op_counts.get("SplitBitsR").copied().unwrap_or(0),
                op_counts.get("PackShiftR").copied().unwrap_or(0),
                op_counts.get("IntSubR").copied().unwrap_or(0),
                op_counts.get("BranchLtR").copied().unwrap_or(0),
                op_counts.get("AssertLeR").copied().unwrap_or(0),
            );
            let mut win_counts: std::collections::BTreeMap<usize, usize> = std::collections::BTreeMap::new();
            for ev in &exec.trace {
                *win_counts.entry(ev.pc / 100).or_default() += 1;
            }
            let mut wtop: Vec<_> = win_counts.into_iter().collect();
            wtop.sort_by(|a, b| b.1.cmp(&a.1));
            eprintln!("[{name}] top pc/100 windows: {:?}", &wtop[..wtop.len().min(15)]);

            // Tamper checks
            let mut bad_vk = expected_vk;
            bad_vk[0] ^= 1;
            assert!(execute_microvm(&prog, bad_vk, pub_in, &s1_proof, 1_000_000, false).is_err(), "[{name}] wrong vk must fail");
            let mut bad_pi = pub_in;
            bad_pi[0][0] ^= 1;
            assert!(execute_microvm(&prog, expected_vk, bad_pi, &s1_proof, 1_000_000, false).is_err(), "[{name}] wrong pub_in must fail");
            for pos in [8, s1_proof.len() / 2, s1_proof.len() - 1] {
                let mut bad = s1_proof.clone();
                bad[pos] ^= 1;
                assert!(execute_microvm(&prog, expected_vk, pub_in, &bad, 1_000_000, false).is_err(), "[{name}] proof tamper at {pos} must fail");
            }
            let _ = F192::ZERO;
        }
    }
}

