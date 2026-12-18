//! Stage-2 (`P128`) witness builders for `P_FIXED_S2`, `P_MAIN_S2`, and `P_AUX` (`M_out`, `M_in`).

use std::collections::HashMap;

use p128_whir::field::P128;

use crate::keccak_gkr::{
    KECCAK_SEGMENTS, KECCAK_STATES, KeccakGkrOutput, N_PERMS, PERM_VARS, Z_VARS, keccak_one_round_parts,
};
use crate::layout::{
    AUX_LEN, BUS1_TAG_F192_MUL, BUS1_TAG_F192_MUL_EK, BUS1_TAG_F192_SQ, BUS1_TAG_F64_MUL,
    BUS1_TAG_F64_SQ, BUS1_TAG_PUB_IO, BUS1_TAG_SHIFT64, BUS1_TAG_U64_OP, BUS1_TAG_XOR64,
    FIXED_LEN, FIXED_OFF_CLMUL8, FIXED_OFF_RED_STEP, FIXED_OFF_RED_TOP, FIXED_OFF_ROM,
    FIXED_OFF_SHIFT, FIXED_OFF_SQ, FIXED_OFF_XOR8, MAIN_LEN, MEM_INIT_ROWS, TableId, U64_OP_ADD,
    U64_OP_ASSERT_LE, U64_OP_CMPLT, U64_OP_RANGE, U64_OP_SUB, VM_TOTAL_ROWS, VmS2Layout,
};
use crate::microvm::{
    MICROVM_RAM_SIZE, MicroExecution, MicroOp, MicroProgram, NUM_EREGS, NUM_RREGS, R_ZERO,
    clmul64_u128, encode_microop, f64_mul, pack_microop_p128,
};
use crate::sumcheck_util::eval_eq_lsb;

#[inline]
pub fn clmul8_u16(x: u8, y: u8) -> u16 {
    let mut acc = 0u16;
    let xv = x as u16;
    for b in 0..8 {
        if ((y >> b) & 1) != 0 {
            acc ^= xv << b;
        }
    }
    acc
}

#[inline]
pub fn bit_spread16(b: u8) -> u16 {
    let mut out = 0u16;
    for i in 0..8 {
        if ((b >> i) & 1) != 0 {
            out |= 1u16 << (2 * i);
        }
    }
    out
}

#[inline]
pub fn f64_sq_byte_parts(k: usize, b: u8) -> (u8, u8, u8) {
    if k < 4 {
        let s = bit_spread16(b);
        ((s & 0xff) as u8, (s >> 8) as u8, 0)
    } else {
        let sq = f64_mul((b as u64) << (8 * k), (b as u64) << (8 * k));
        let bytes = sq.to_le_bytes();
        match k {
            4 => (bytes[0], bytes[1], bytes[2]),
            5 => (bytes[2], bytes[3], bytes[4]),
            6 => (bytes[4], bytes[5], bytes[6]),
            7 => (bytes[6], bytes[7], bytes[0]),
            _ => unreachable!(),
        }
    }
}

#[inline]
pub fn red_step_parts(u: u8) -> (u8, u8, u8) {
    let v = ((u as u32) << 1) ^ ((u as u32) << 3) ^ ((u as u32) << 4);
    let comb = u ^ ((v & 0xff) as u8);
    let r_hi = (v >> 8) as u8;
    let top = (u >> 4) ^ (u >> 5);
    (comb, r_hi, top)
}

#[inline]
pub fn shift_const_parts(s: usize) -> (u128, u64, u64, u64, u64) {
    debug_assert!(s < 64);
    let qb = s / 8;
    let rb = s % 8;
    let rem = 64 - s;
    let qh = rem / 8;
    let rh = rem % 8;
    let pow2_s = 1u128 << s;
    let b_lo = 1u64 << rb;
    let b_hi = 1u64 << rh;
    let lo_mask = 1u64 << qb;
    let hi_mask = 1u64 << qh;
    (pow2_s, b_lo, b_hi, lo_mask, hi_mask)
}

pub fn build_fixed_poly(prog: &MicroProgram) -> Vec<P128> {
    let mut p = vec![P128::ZERO; FIXED_LEN];
    for x in 0..256usize {
        for y in 0..256usize {
            let idx = (x << 8) | y;
            let xor_v = (x ^ y) as u64;
            let cl_v = clmul8_u16(x as u8, y as u8) as u64;
            p[FIXED_OFF_XOR8 + idx] =
                P128::from_u64((x as u64) + ((y as u64) << 8) + (xor_v << 16));
            p[FIXED_OFF_CLMUL8 + idx] =
                P128::from_u64((x as u64) + ((y as u64) << 8) + (cl_v << 16));
        }
    }
    let fail_packed = pack_microop_p128(&MicroOp::Fail);
    assert!(prog.ops.len() <= 32_768);
    for pc in 0..32_768 {
        p[FIXED_OFF_ROM + pc] = prog
            .ops
            .get(pc)
            .map(pack_microop_p128)
            .unwrap_or(fail_packed);
    }
    for k in 0..8usize {
        for b in 0..256usize {
            let (c0, c1, c2) = f64_sq_byte_parts(k, b as u8);
            let val = (k as u64)
                + ((b as u64) << 3)
                + ((c0 as u64) << 11)
                + ((c1 as u64) << 19)
                + ((c2 as u64) << 27);
            p[FIXED_OFF_SQ + (k << 8) + b] = P128::from_u64(val);
        }
    }
    for u in 0..256usize {
        let (comb, r_hi, top) = red_step_parts(u as u8);
        let val = (u as u64) + ((comb as u64) << 8) + ((r_hi as u64) << 16);
        p[FIXED_OFF_RED_STEP + u] = P128::from_u64(val);
        let top_val = (u as u64) + ((comb as u64) << 8) + ((top as u64) << 16);
        p[FIXED_OFF_RED_TOP + u] = P128::from_u64(top_val);
    }
    for s in 0..64usize {
        let (pow2_s, b_lo, b_hi, lo_mask, hi_mask) = shift_const_parts(s);
        let val = (s as u128)
            + (pow2_s << 6)
            + ((b_lo as u128) << 70)
            + ((b_hi as u128) << 79)
            + ((lo_mask as u128) << 88)
            + ((hi_mask as u128) << 96);
        p[FIXED_OFF_SHIFT + s] = P128::from_u128(val);
    }
    p
}

#[derive(Clone, Copy, Debug)]
pub struct KeccakChunkSlot {
    pub valid: bool,
    pub s: u8,
    pub lane: u8,
    pub z_hi: u8,
}

pub const KECCAK_IO_CHUNKS: usize = 42;

pub fn build_keccak_slot_map() -> [[KeccakChunkSlot; KECCAK_IO_CHUNKS]; 32] {
    let empty = KeccakChunkSlot {
        valid: false,
        s: 0,
        lane: 0,
        z_hi: 0,
    };
    let mut map = [[empty; KECCAK_IO_CHUNKS]; 32];
    for g in 0..8usize {
        for j in 0..3usize {
            let lane = (3 * g + j) as u8;
            for zh in 0..4usize {
                map[g][4 * j + zh] = KeccakChunkSlot {
                    valid: true,
                    s: 0,
                    lane,
                    z_hi: zh as u8,
                };
                map[9 + g][4 * j + zh] = KeccakChunkSlot {
                    valid: true,
                    s: 12,
                    lane,
                    z_hi: zh as u8,
                };
            }
        }
    }
    for zh in 0..4usize {
        map[8][zh] = KeccakChunkSlot {
            valid: true,
            s: 0,
            lane: 24,
            z_hi: zh as u8,
        };
        map[17][zh] = KeccakChunkSlot {
            valid: true,
            s: 12,
            lane: 24,
            z_hi: zh as u8,
        };
    }
    let mut rem_slots = Vec::with_capacity(1128);
    for sub in 18..32usize {
        for c in 0..12usize {
            rem_slots.push((sub, c));
        }
    }
    for sub in 0..32usize {
        for c in 12..KECCAK_IO_CHUNKS {
            rem_slots.push((sub, c));
        }
    }
    let mut idx = 0usize;
    for s in 1..=11u8 {
        for lane in 0..25u8 {
            for z_hi in 0..4u8 {
                let (sub, c) = rem_slots[idx];
                idx += 1;
                map[sub][c] = KeccakChunkSlot {
                    valid: true,
                    s,
                    lane,
                    z_hi,
                };
            }
        }
    }
    debug_assert_eq!(idx, 11 * 25 * 4);
    map
}

#[derive(Clone, Copy, Debug)]
pub enum U64OpKind {
    RangeU64 = 0,
    AddU64 = 1,
    SubU64 = 2,
    CmpLtU64 = 3,
    AssertLeU64 = 4,
}

#[derive(Clone, Debug)]
pub struct BuiltTraceCounts {
    pub mem_ops: usize,
    pub clmul64_unique: usize,
    pub xor64_unique: usize,
    pub f192_mul: usize,
    pub f192_mul_ek_unique: usize,
    pub f192_sq: usize,
    pub f64_mul: usize,
    pub f64_sq_unique: usize,
    pub f64_reduce_unique: usize,
    pub u64_op: usize,
    pub shift64: usize,
    pub keccak_perms: usize,
    pub vm_cycles: usize,
}

pub struct BuiltStage2Witness {
    pub p_fixed: Vec<P128>,
    pub p_main: Vec<P128>,
    pub s_states: Vec<[[u64; 25]; KECCAK_STATES]>,
    pub counts: BuiltTraceCounts,
    pub expected_s1_vk: [u8; 32],
    pub pub_in: [[u64; 3]; 2],
}

#[inline]
fn set_col(p_main: &mut [P128], col_offs: &[usize], row: usize, col: usize, val: P128) {
    p_main[col_offs[col] + row] = val;
}

#[inline]
fn set_col_u64(p_main: &mut [P128], col_offs: &[usize], row: usize, col: usize, val: u64) {
    p_main[col_offs[col] + row] = P128::from_u64(val);
}

#[inline]
fn push_bytes(
    p_main: &mut [P128],
    col_offs: &[usize],
    row: usize,
    base_col: usize,
    v: u64,
) -> [u8; 8] {
    let bs = v.to_le_bytes();
    for k in 0..8 {
        set_col_u64(p_main, col_offs, row, base_col + k, bs[k] as u64);
    }
    bs
}

#[inline]
fn record_xor8_w(mult_xor8: &mut [u64], a: u8, b: u8, w: u64) -> u8 {
    mult_xor8[((a as usize) << 8) | (b as usize)] += w;
    a ^ b
}

#[inline]
fn record_clmul8_w(mult_clmul8: &mut [u64], a: u8, b: u8, w: u64) -> (u8, u8) {
    mult_clmul8[((a as usize) << 8) | (b as usize)] += w;
    let p = clmul8_u16(a, b);
    ((p & 0xff) as u8, (p >> 8) as u8)
}

#[inline]
fn record_xor64_bytes_w(
    p_main: &mut [P128],
    col_offs: &[usize],
    row: usize,
    base_c: usize,
    mult_xor8: &mut [u64],
    a: [u8; 8],
    b: [u8; 8],
    w: u64,
) -> [u8; 8] {
    let mut c = [0u8; 8];
    for k in 0..8 {
        c[k] = record_xor8_w(mult_xor8, a[k], b[k], w);
        set_col_u64(p_main, col_offs, row, base_c + k, c[k] as u64);
    }
    c
}

#[allow(clippy::too_many_arguments)]
fn write_clmul64_row(
    p_main: &mut [P128],
    col_offs: &[usize],
    row: usize,
    mult: u64,
    a_u64: u64,
    b_u64: u64,
    mult_xor8: &mut [u64],
    mult_clmul8: &mut [u64],
) -> (u64, u64) {
    set_col_u64(p_main, col_offs, row, 0, mult);
    let a = a_u64.to_le_bytes();
    let b = b_u64.to_le_bytes();
    for k in 0..8 {
        set_col_u64(p_main, col_offs, row, 1 + k, a[k] as u64);
        set_col_u64(p_main, col_offs, row, 9 + k, b[k] as u64);
    }

    let mut in_xor_col = 17usize;
    let mut a_m = [0u8; 4];
    let mut b_m = [0u8; 4];
    for k in 0..4 {
        a_m[k] = record_xor8_w(mult_xor8, a[k], a[4 + k], mult);
        set_col_u64(p_main, col_offs, row, in_xor_col, a_m[k] as u64);
        in_xor_col += 1;
        b_m[k] = record_xor8_w(mult_xor8, b[k], b[4 + k], mult);
        set_col_u64(p_main, col_offs, row, in_xor_col, b_m[k] as u64);
        in_xor_col += 1;
    }
    let a32: [[u8; 4]; 3] = [[a[0], a[1], a[2], a[3]], a_m, [a[4], a[5], a[6], a[7]]];
    let b32: [[u8; 4]; 3] = [[b[0], b[1], b[2], b[3]], b_m, [b[4], b[5], b[6], b[7]]];

    let mut a16 = [[[0u8; 2]; 3]; 3];
    let mut b16 = [[[0u8; 2]; 3]; 3];
    for blk in 0..3 {
        let al = [a32[blk][0], a32[blk][1]];
        let ah = [a32[blk][2], a32[blk][3]];
        let am0 = record_xor8_w(mult_xor8, al[0], ah[0], mult);
        let am1 = record_xor8_w(mult_xor8, al[1], ah[1], mult);
        set_col_u64(p_main, col_offs, row, in_xor_col, am0 as u64);
        set_col_u64(p_main, col_offs, row, in_xor_col + 1, am1 as u64);
        in_xor_col += 2;
        a16[blk] = [al, [am0, am1], ah];

        let bl = [b32[blk][0], b32[blk][1]];
        let bh = [b32[blk][2], b32[blk][3]];
        let bm0 = record_xor8_w(mult_xor8, bl[0], bh[0], mult);
        let bm1 = record_xor8_w(mult_xor8, bl[1], bh[1], mult);
        set_col_u64(p_main, col_offs, row, in_xor_col, bm0 as u64);
        set_col_u64(p_main, col_offs, row, in_xor_col + 1, bm1 as u64);
        in_xor_col += 2;
        b16[blk] = [bl, [bm0, bm1], bh];
    }
    debug_assert_eq!(in_xor_col, 37);

    let mut cl_col = 37usize;
    let mut out_col = 109usize;
    let mut q16 = [[[0u8; 4]; 3]; 3];
    for blk in 0..3 {
        for sub in 0..3 {
            let u = a16[blk][sub];
            let v = b16[blk][sub];
            let (l00, h00) = record_clmul8_w(mult_clmul8, u[0], v[0], mult);
            let (l01, h01) = record_clmul8_w(mult_clmul8, u[0], v[1], mult);
            let (l10, h10) = record_clmul8_w(mult_clmul8, u[1], v[0], mult);
            let (l11, h11) = record_clmul8_w(mult_clmul8, u[1], v[1], mult);
            for &(lo, hi) in &[(l00, h00), (l01, h01), (l10, h10), (l11, h11)] {
                set_col_u64(p_main, col_offs, row, cl_col, lo as u64);
                set_col_u64(p_main, col_offs, row, cl_col + 1, hi as u64);
                cl_col += 2;
            }
            let t1 = record_xor8_w(mult_xor8, h00, l01, mult);
            let q1 = record_xor8_w(mult_xor8, t1, l10, mult);
            let t2 = record_xor8_w(mult_xor8, h01, h10, mult);
            let q2 = record_xor8_w(mult_xor8, t2, l11, mult);
            for z in [t1, q1, t2, q2] {
                set_col_u64(p_main, col_offs, row, out_col, z as u64);
                out_col += 1;
            }
            q16[blk][sub] = [l00, q1, q2, h11];
        }
    }
    debug_assert_eq!(cl_col, 109);

    let mut r32 = [[0u8; 8]; 3];
    for blk in 0..3 {
        let ql = q16[blk][0];
        let qm = q16[blk][1];
        let qh = q16[blk][2];
        let v0 = record_xor8_w(mult_xor8, ql[2], qh[0], mult);
        let u0 = record_xor8_w(mult_xor8, ql[0], qm[0], mult);
        let r2 = record_xor8_w(mult_xor8, v0, u0, mult);
        let w0 = record_xor8_w(mult_xor8, qm[2], qh[2], mult);
        let r4 = record_xor8_w(mult_xor8, v0, w0, mult);

        let v1 = record_xor8_w(mult_xor8, ql[3], qh[1], mult);
        let u1 = record_xor8_w(mult_xor8, ql[1], qm[1], mult);
        let r3 = record_xor8_w(mult_xor8, v1, u1, mult);
        let w1 = record_xor8_w(mult_xor8, qm[3], qh[3], mult);
        let r5 = record_xor8_w(mult_xor8, v1, w1, mult);
        for z in [v0, u0, r2, w0, r4, v1, u1, r3, w1, r5] {
            set_col_u64(p_main, col_offs, row, out_col, z as u64);
            out_col += 1;
        }
        r32[blk] = [ql[0], ql[1], r2, r3, r4, r5, qh[2], qh[3]];
    }

    let mut out16 = [0u8; 16];
    out16[0..4].copy_from_slice(&r32[0][0..4]);
    out16[12..16].copy_from_slice(&r32[2][4..8]);
    for j in 0..4 {
        let w = record_xor8_w(mult_xor8, r32[0][4 + j], r32[2][j], mult);
        let u = record_xor8_w(mult_xor8, r32[0][j], r32[1][j], mult);
        let o4 = record_xor8_w(mult_xor8, w, u, mult);
        let z = record_xor8_w(mult_xor8, r32[1][4 + j], r32[2][4 + j], mult);
        let o8 = record_xor8_w(mult_xor8, w, z, mult);
        out16[4 + j] = o4;
        out16[8 + j] = o8;
        for v in [w, u, o4, z, o8] {
            set_col_u64(p_main, col_offs, row, out_col, v as u64);
            out_col += 1;
        }
    }
    debug_assert_eq!(out_col, 195);

    let lo = u64::from_le_bytes(out16[0..8].try_into().unwrap());
    let hi = u64::from_le_bytes(out16[8..16].try_into().unwrap());
    (lo, hi)
}

#[allow(clippy::too_many_arguments)]
fn write_f64_reduce_tail(
    p_main: &mut [P128],
    col_offs: &[usize],
    row: usize,
    base: usize,
    lo: [u8; 8],
    hi: [u8; 8],
    mult: u64,
    mult_xor8: &mut [u64],
    mult_red_step: &mut [u64],
    mult_red_top: &mut [u64],
) -> u64 {
    let (c7, _rhi7, top7) = red_step_parts(hi[7]);
    mult_red_top[hi[7] as usize] += mult;
    let t0 = record_xor8_w(mult_xor8, hi[0], top7, mult);
    let (c0, rhi0, _) = red_step_parts(t0);
    mult_red_step[t0 as usize] += mult;
    set_col_u64(p_main, col_offs, row, base, t0 as u64);
    set_col_u64(p_main, col_offs, row, base + 1, top7 as u64);
    set_col_u64(p_main, col_offs, row, base + 2, c0 as u64);
    set_col_u64(p_main, col_offs, row, base + 2 + 7, c7 as u64);
    set_col_u64(p_main, col_offs, row, base + 10, rhi0 as u64);

    let mut combs = [0u8; 8];
    let mut rhis = [0u8; 7];
    combs[0] = c0;
    combs[7] = c7;
    rhis[0] = rhi0;
    for m in 1..7usize {
        let (cm, rhim, _) = red_step_parts(hi[m]);
        mult_red_step[hi[m] as usize] += mult;
        combs[m] = cm;
        rhis[m] = rhim;
        set_col_u64(p_main, col_offs, row, base + 2 + m, cm as u64);
        set_col_u64(p_main, col_offs, row, base + 10 + m, rhim as u64);
    }

    let mut out = [0u8; 8];
    out[0] = record_xor8_w(mult_xor8, lo[0], combs[0], mult);
    set_col_u64(p_main, col_offs, row, base + 24, out[0] as u64);
    for m in 1..8usize {
        let tmp = record_xor8_w(mult_xor8, combs[m], rhis[m - 1], mult);
        out[m] = record_xor8_w(mult_xor8, lo[m], tmp, mult);
        set_col_u64(p_main, col_offs, row, base + 17 + (m - 1), tmp as u64);
        set_col_u64(p_main, col_offs, row, base + 24 + m, out[m] as u64);
    }
    u64::from_le_bytes(out)
}

fn push_dedup<K: Eq + std::hash::Hash + Copy, V: Copy>(
    map: &mut HashMap<K, usize>,
    vec: &mut Vec<(K, V, u64)>,
    k: K,
    v: V,
    w: u64,
) {
    if let Some(&idx) = map.get(&k) {
        vec[idx].2 += w;
    } else {
        let idx = vec.len();
        map.insert(k, idx);
        vec.push((k, v, w));
    }
}

pub fn build_stage2_witness(
    layout: &VmS2Layout,
    prog: &MicroProgram,
    exec: &MicroExecution,
    expected_s1_vk: [u8; 32],
    pub_in: [[u64; 3]; 2],
) -> BuiltStage2Witness {
    let p_fixed = build_fixed_poly(prog);
    let mut p_main = vec![P128::ZERO; MAIN_LEN];

    let mut mult_xor8 = vec![0u64; 65_536];
    let mut mult_clmul8 = vec![0u64; 65_536];
    let mut mult_rom = vec![0u64; 32_768];
    let mut mult_sq = vec![0u64; 2_048];
    let mut mult_red_step = vec![0u64; 256];
    let mut mult_red_top = vec![0u64; 256];
    let mut mult_shift = vec![0u64; 64];
    let mut mult_pub_io = vec![0u64; 16];

    let mut mem_events: Vec<(bool, usize, u64, [u64; 3], usize, [u64; 3])> = Vec::new();
    let mut f192_mul_events: Vec<([u64; 3], [u64; 3], [u64; 3])> = Vec::new();
    let mut f192_sq_events: Vec<([u64; 3], [u64; 3])> = Vec::new();
    let mut f64_mul_events: Vec<(u64, u64, u64)> = Vec::new();
    let mut u64_op_events: Vec<(U64OpKind, u64, u64, u64, u64, u64)> = Vec::new();
    let mut shift64_events: Vec<(u64, u64, u64, u64, bool, P128, P128, P128, P128, P128)> =
        Vec::new();

    // Deduplicated tables:
    let mut ek_map: HashMap<([u64; 3], u64), usize> = HashMap::new();
    let mut ek_list: Vec<(([u64; 3], u64), [u64; 3], u64)> = Vec::new();
    let mut sq64_map: HashMap<u64, usize> = HashMap::new();
    let mut sq64_list: Vec<(u64, u64, u64)> = Vec::new();
    let mut xor64_map: HashMap<(u64, u64), usize> = HashMap::new();
    let mut xor64_list: Vec<((u64, u64), u64, u64)> = Vec::new();
    let mut clmul64_map: HashMap<(u64, u64), usize> = HashMap::new();
    let mut clmul64_list: Vec<((u64, u64), (u64, u64), u64)> = Vec::new();
    let mut red64_map: HashMap<(u64, u64), usize> = HashMap::new();
    let mut red64_list: Vec<((u64, u64), u64, u64)> = Vec::new();

    let mut ram_cur = vec![[0u64; 3]; MICROVM_RAM_SIZE];
    let mut ram_last_ts = vec![0usize; MICROVM_RAM_SIZE];
    let mut kec_io_used = vec![[false; 18]; N_PERMS];

    let vm_cycles = exec.trace.len();
    assert!(
        vm_cycles <= VM_TOTAL_ROWS,
        "MicroVM trace {} exceeds {}",
        vm_cycles,
        VM_TOTAL_ROWS
    );

    // 1. Fill segmented `T_S1_MICROVM` (`[17, 17, 14] = 278,528`).
    let vm_segs: Vec<_> = layout.segs_of(TableId::MicroVm).collect();
    let mut seg_idx = 0usize;
    let mut row_in_seg = 0usize;

    let advance_vm = |seg_idx: &mut usize, row_in_seg: &mut usize| {
        *row_in_seg += 1;
        while *seg_idx < vm_segs.len() && *row_in_seg >= vm_segs[*seg_idx].rows {
            *row_in_seg = 0;
            *seg_idx += 1;
        }
    };

    for (cyc, ev) in exec.trace.iter().enumerate() {
        let seg = vm_segs[seg_idx];
        let vm_offs = &seg.col_offsets;
        let r = row_in_seg;
        let ts = cyc + 1;
        let (opcode, a0, a1, a2, imm) = encode_microop(&ev.op);
        mult_rom[ev.pc] += 1;

        set_col_u64(&mut p_main, vm_offs, r, 0, ev.pc as u64);
        set_col_u64(&mut p_main, vm_offs, r, 1, 0);
        for j in 0..NUM_RREGS {
            set_col_u64(&mut p_main, vm_offs, r, 2 + j, ev.rregs_before[j]);
        }
        for k in 0..NUM_EREGS {
            for l in 0..3 {
                set_col_u64(&mut p_main, vm_offs, r, 8 + 3 * k + l, ev.eregs_before[k][l]);
            }
        }
        let grp = (opcode / 8) as usize;
        let sub = (opcode % 8) as usize;
        if grp < 4 {
            set_col_u64(&mut p_main, vm_offs, r, 20 + grp, 1);
        }
        for b in 0..3 {
            set_col_u64(&mut p_main, vm_offs, r, 24 + b, ((sub >> b) & 1) as u64);
        }
        set_col_u64(&mut p_main, vm_offs, r, 27, a0 as u64);
        set_col_u64(&mut p_main, vm_offs, r, 28, a1 as u64);
        set_col_u64(&mut p_main, vm_offs, r, 29, a2 as u64);
        set_col_u64(&mut p_main, vm_offs, r, 30, imm);

        let read_r_b = |idx: u8| -> u64 {
            if idx == R_ZERO {
                0
            } else {
                ev.rregs_before[idx as usize]
            }
        };

        let mut in_a = [P128::ZERO; 3];
        let mut in_b = [P128::ZERO; 3];
        let mut out = [P128::ZERO; 3];
        let mut bus1_tag = 0u64;
        let mut is_mem = 0u64;
        let mut is_kec_io = 0u64;

        match ev.op {
            MicroOp::SetImmR { .. } => {
                out[0] = P128::from_u64(imm);
            }
            MicroOp::AddImmR { rs1, imm: im, .. } => {
                let lhs = read_r_b(rs1);
                let res = lhs.wrapping_add(im);
                bus1_tag = BUS1_TAG_U64_OP;
                in_a[0] = P128::from_u64(lhs);
                in_a[2] = P128::from_u64(U64_OP_ADD);
                out[0] = P128::from_u64(res);
                u64_op_events.push((U64OpKind::AddU64, lhs, 0, im, res, 0));
            }
            MicroOp::IntAddR { rs1, rs2, .. } => {
                let lhs = read_r_b(rs1);
                let rhs = read_r_b(rs2);
                let res = lhs.wrapping_add(rhs);
                bus1_tag = BUS1_TAG_U64_OP;
                in_a[0] = P128::from_u64(lhs);
                in_a[2] = P128::from_u64(U64_OP_ADD);
                in_b[0] = P128::from_u64(rhs);
                out[0] = P128::from_u64(res);
                u64_op_events.push((U64OpKind::AddU64, lhs, rhs, 0, res, 0));
            }
            MicroOp::IntSubR {
                rs1, rs2, imm: im, ..
            } => {
                let lhs = read_r_b(rs1);
                let rhs = read_r_b(rs2);
                let res = lhs - (rhs + im);
                bus1_tag = BUS1_TAG_U64_OP;
                in_a[0] = P128::from_u64(lhs);
                in_a[2] = P128::from_u64(U64_OP_SUB);
                in_b[0] = P128::from_u64(rhs);
                out[0] = P128::from_u64(res);
                u64_op_events.push((U64OpKind::SubU64, lhs, rhs, im, res, 0));
            }
            MicroOp::SplitBitsR {
                rd_lo,
                rd_hi,
                rs1,
                bits,
            } => {
                let full = read_r_b(rs1);
                let mask = (1u64 << bits) - 1;
                let lo = full & mask;
                let hi = full >> bits;
                bus1_tag = BUS1_TAG_SHIFT64;
                in_a[0] = P128::from_u64(full);
                if rd_lo == rd_hi {
                    in_b[0] = P128::ONE;
                } else {
                    in_b[1] = (P128::from_u64(rd_lo as u64) - P128::from_u64(rd_hi as u64)).inv();
                }
                out[0] = P128::from_u64(lo);
                out[1] = P128::from_u64(hi);
                shift64_events.push((
                    full,
                    lo,
                    hi,
                    bits as u64,
                    false,
                    in_a[0],
                    in_b[0],
                    in_b[1],
                    out[0],
                    out[1],
                ));
            }
            MicroOp::PackShiftR {
                rs1, rs2, shift, ..
            } => {
                let hi = read_r_b(rs1);
                let lo = read_r_b(rs2);
                let full = (hi << shift) | lo;
                bus1_tag = BUS1_TAG_SHIFT64;
                in_a[0] = P128::from_u64(hi);
                in_a[2] = P128::ONE;
                in_b[0] = P128::from_u64(lo);
                out[0] = P128::from_u64(full);
                shift64_events.push((
                    full,
                    lo,
                    hi,
                    shift as u64,
                    true,
                    in_a[0],
                    in_b[0],
                    P128::ZERO,
                    out[0],
                    P128::ZERO,
                ));
            }
            MicroOp::SetImmEK { val, .. } => {
                out[0] = P128::from_u64(val);
            }
            MicroOp::MovE { es, .. } => {
                for l in 0..3 {
                    in_a[l] = P128::from_u64(ev.eregs_before[es as usize][l]);
                    out[l] = in_a[l];
                }
            }
            MicroOp::MovER { rs, .. } => {
                let v = read_r_b(rs);
                in_a[0] = P128::from_u64(v);
                out[0] = in_a[0];
            }
            MicroOp::MovRE { es, lane, .. } => {
                for l in 0..3 {
                    in_a[l] = P128::from_u64(ev.eregs_before[es as usize][l]);
                }
                out[0] = in_a[lane as usize];
            }
            MicroOp::InsertLaneE { ed, rs, lane } => {
                let rv = read_r_b(rs);
                for l in 0..3 {
                    in_a[l] = P128::from_u64(ev.eregs_before[ed as usize][l]);
                    out[l] = if l == lane as usize {
                        P128::from_u64(rv)
                    } else {
                        in_a[l]
                    };
                }
                in_b[0] = P128::from_u64(rv);
            }
            MicroOp::LoadE { rbase, imm: im, .. } | MicroOp::LoadR { rbase, imm: im, .. } => {
                let base = read_r_b(rbase);
                let addr = (base + im) as usize;
                let (is_w, maddr, mv, prev_ts) = ev.mem_access.unwrap();
                debug_assert!(!is_w && maddr == addr);
                is_mem = 1;
                in_a[0] = P128::ZERO;
                in_a[1] = P128::from_u64(addr as u64);
                in_a[2] = P128::from_u64(base);
                for l in 0..3 {
                    out[l] = P128::from_u64(mv[l]);
                }
                mem_events.push((false, addr, ts as u64, mv, prev_ts, ram_cur[addr]));
                ram_last_ts[addr] = ts;
            }
            MicroOp::StoreE { rbase, es, imm: im } => {
                let base = read_r_b(rbase);
                let addr = (base + im) as usize;
                let (is_w, maddr, mv, prev_ts) = ev.mem_access.unwrap();
                debug_assert!(is_w && maddr == addr);
                is_mem = 1;
                in_a[0] = P128::ONE;
                in_a[1] = P128::from_u64(addr as u64);
                in_a[2] = P128::from_u64(base);
                for l in 0..3 {
                    out[l] = P128::from_u64(ev.eregs_before[es as usize][l]);
                }
                mem_events.push((true, addr, ts as u64, mv, prev_ts, ram_cur[addr]));
                ram_cur[addr] = mv;
                ram_last_ts[addr] = ts;
            }
            MicroOp::StoreR { rbase, rs, imm: im } => {
                let base = read_r_b(rbase);
                let addr = (base + im) as usize;
                let (is_w, maddr, mv, prev_ts) = ev.mem_access.unwrap();
                debug_assert!(is_w && maddr == addr);
                is_mem = 1;
                in_a[0] = P128::ONE;
                in_a[1] = P128::from_u64(addr as u64);
                in_a[2] = P128::from_u64(base);
                out[0] = P128::from_u64(read_r_b(rs));
                mem_events.push((true, addr, ts as u64, mv, prev_ts, ram_cur[addr]));
                ram_cur[addr] = mv;
                ram_last_ts[addr] = ts;
            }
            MicroOp::PubInReadR { idx, .. } => {
                let (_, v) = ev.pub_io.unwrap();
                mult_pub_io[idx as usize] += 1;
                bus1_tag = BUS1_TAG_PUB_IO;
                out[0] = P128::from_u64(v);
            }
            MicroOp::ReadProofU64 { rd } => {
                let v = ev.rregs_after[rd as usize];
                bus1_tag = BUS1_TAG_U64_OP;
                in_a[2] = P128::from_u64(U64_OP_RANGE);
                out[0] = P128::from_u64(v);
                u64_op_events.push((U64OpKind::RangeU64, 0, 0, 0, v, 0));
            }
            MicroOp::ReadProofE { ed } => {
                let e = ev.eregs_after[ed as usize];
                bus1_tag = BUS1_TAG_U64_OP;
                in_a[2] = P128::from_u64(U64_OP_RANGE);
                for l in 0..3 {
                    out[l] = P128::from_u64(e[l]);
                    u64_op_events.push((U64OpKind::RangeU64, 0, 0, 0, e[l], 0));
                }
            }
            MicroOp::Xor64R { .. } => {
                let (a, b, c) = ev.xor64_evs[0];
                bus1_tag = BUS1_TAG_XOR64;
                in_a[0] = P128::from_u64(a);
                in_b[0] = P128::from_u64(b);
                out[0] = P128::from_u64(c);
                push_dedup(&mut xor64_map, &mut xor64_list, (a, b), c, 1);
            }
            MicroOp::F192Add { .. } => {
                bus1_tag = BUS1_TAG_XOR64;
                for l in 0..3 {
                    let (a, b, c) = ev.xor64_evs[l];
                    in_a[l] = P128::from_u64(a);
                    in_b[l] = P128::from_u64(b);
                    out[l] = P128::from_u64(c);
                    push_dedup(&mut xor64_map, &mut xor64_list, (a, b), c, 1);
                }
            }
            MicroOp::F192AddOne { .. } => {
                let (a0, _, c0) = ev.xor64_evs[0];
                bus1_tag = BUS1_TAG_XOR64;
                in_a[0] = P128::from_u64(a0);
                in_b[0] = P128::ONE;
                out[0] = P128::from_u64(c0);
                push_dedup(&mut xor64_map, &mut xor64_list, (a0, 1), c0, 1);
            }
            MicroOp::F192Mul { .. } => {
                let (a, b, c) = ev.f192_mul_ev.unwrap();
                bus1_tag = BUS1_TAG_F192_MUL;
                for l in 0..3 {
                    in_a[l] = P128::from_u64(a[l]);
                    in_b[l] = P128::from_u64(b[l]);
                    out[l] = P128::from_u64(c[l]);
                }
                f192_mul_events.push((a, b, c));
            }
            MicroOp::F192MulEK { .. } => {
                let (a, k, c) = ev.f192_mul_ek_ev.unwrap();
                bus1_tag = BUS1_TAG_F192_MUL_EK;
                for l in 0..3 {
                    in_a[l] = P128::from_u64(a[l]);
                    out[l] = P128::from_u64(c[l]);
                }
                in_b[0] = P128::from_u64(k);
                push_dedup(&mut ek_map, &mut ek_list, (a, k), c, 1);
            }
            MicroOp::F192Sq { es1, .. } => {
                let a = ev.eregs_before[es1 as usize];
                let (a0, s0) = ev.sq64_evs[0];
                let (a1, s1) = ev.sq64_evs[1];
                let (a2, s2) = ev.sq64_evs[2];
                let (_, _, c2) = ev.xor64_evs[0];
                bus1_tag = BUS1_TAG_F192_SQ;
                for l in 0..3 {
                    in_a[l] = P128::from_u64(a[l]);
                }
                out[0] = P128::from_u64(s0);
                out[1] = P128::from_u64(s2);
                out[2] = P128::from_u64(c2);
                push_dedup(&mut sq64_map, &mut sq64_list, a0, s0, 1);
                push_dedup(&mut sq64_map, &mut sq64_list, a1, s1, 1);
                push_dedup(&mut sq64_map, &mut sq64_list, a2, s2, 1);
                push_dedup(&mut xor64_map, &mut xor64_list, (s1, s2), c2, 1);
                f192_sq_events.push((a, [s0, s2, c2]));
            }
            MicroOp::F64MulR { .. } => {
                let (a, b, c) = ev.f64_mul_ev.unwrap();
                bus1_tag = BUS1_TAG_F64_MUL;
                in_a[0] = P128::from_u64(a);
                in_b[0] = P128::from_u64(b);
                out[0] = P128::from_u64(c);
                f64_mul_events.push((a, b, c));
            }
            MicroOp::F64SqR { .. } => {
                let (a, c) = ev.sq64_evs[0];
                bus1_tag = BUS1_TAG_F64_SQ;
                in_a[0] = P128::from_u64(a);
                out[0] = P128::from_u64(c);
                push_dedup(&mut sq64_map, &mut sq64_list, a, c, 1);
            }
            MicroOp::KeccakIoE {
                is_out,
                perm_reg,
                group: _,
                rbase,
                imm: ram_imm,
            } => {
                let perm = read_r_b(perm_reg);
                let base = read_r_b(rbase);
                let addr = (base + ram_imm) as usize;
                let (is_w, maddr, mv, prev_ts) = ev.mem_access.unwrap();
                debug_assert_eq!(is_w, is_out);
                debug_assert_eq!(maddr, addr);
                let r_lo = (ram_imm & 0xff) as u8;
                let r_hi = (ram_imm >> 8) as u8;
                let rx = record_xor8_w(&mut mult_xor8, r_lo, r_hi, 1);
                is_mem = 1;
                is_kec_io = 1;
                if let Some((kperm, kis_out, kg, _)) = ev.kec_io {
                    debug_assert_eq!(kperm, perm as usize);
                    debug_assert_eq!(kis_out, is_out);
                    let sub = if is_out { 9 + kg } else { kg };
                    debug_assert!(sub < 18 && !kec_io_used[kperm][sub]);
                    kec_io_used[kperm][sub] = true;
                }
                in_a[0] = P128::from_u64(is_out as u64);
                in_a[1] = P128::from_u64(addr as u64);
                in_a[2] = P128::from_u64(rx as u64);
                in_b[0] = P128::from_u64(perm);
                in_b[1] = P128::from_u64(r_lo as u64);
                in_b[2] = P128::from_u64(r_hi as u64);
                for l in 0..3 {
                    out[l] = P128::from_u64(mv[l]);
                }
                mem_events.push((is_out, addr, ts as u64, mv, prev_ts, ram_cur[addr]));
                if is_out {
                    ram_cur[addr] = mv;
                }
                ram_last_ts[addr] = ts;
            }
            MicroOp::KeccakPermStep { perm_reg } => {
                let p = read_r_b(perm_reg);
                bus1_tag = BUS1_TAG_U64_OP;
                in_a[0] = P128::from_u64(p);
                in_a[2] = P128::from_u64(U64_OP_ASSERT_LE);
                in_b[0] = P128::from_u64((N_PERMS - 1) as u64);
                u64_op_events.push((U64OpKind::AssertLeU64, p, (N_PERMS - 1) as u64, 0, 0, 0));
            }
            MicroOp::BranchEqR { rs1, rs2, .. } => {
                let v1 = read_r_b(rs1);
                let v2 = read_r_b(rs2);
                in_a[0] = P128::from_u64(v1);
                in_b[0] = P128::from_u64(v2);
                if v1 == v2 {
                    out[0] = P128::ONE;
                } else {
                    out[1] = (P128::from_u64(v1) - P128::from_u64(v2)).inv();
                }
            }
            MicroOp::BranchLtR {
                rs1,
                rs2,
                target_pc,
            } => {
                let v1 = read_r_b(rs1);
                let v2 = read_r_b(rs2);
                let taken = if v1 < v2 { 1u64 } else { 0u64 };
                bus1_tag = BUS1_TAG_U64_OP;
                in_a[0] = P128::from_u64(v1);
                in_a[2] = P128::from_u64(U64_OP_CMPLT);
                in_b[0] = P128::from_u64(v2);
                out[0] = P128::from_u64(taken);
                u64_op_events.push((
                    U64OpKind::CmpLtU64,
                    v1,
                    v2,
                    target_pc as u64,
                    0,
                    taken,
                ));
            }
            MicroOp::BranchEqE { es1, es2, .. } => {
                let e1 = ev.eregs_before[es1 as usize];
                let e2 = ev.eregs_before[es2 as usize];
                for l in 0..3 {
                    in_a[l] = P128::from_u64(e1[l]);
                    in_b[l] = P128::from_u64(e2[l]);
                }
                if e1 == e2 {
                    out[0] = P128::ONE;
                } else {
                    let d0 = in_a[0] - in_b[0];
                    let d1 = in_a[1] - in_b[1];
                    let d2 = in_a[2] - in_b[2];
                    if d0 != P128::ZERO {
                        out[1] = d0.inv();
                    } else if d1 != P128::ZERO {
                        out[2] = d1.inv();
                    } else {
                        out[1] = P128::ONE;
                        out[2] = d2.inv();
                    }
                }
            }
            MicroOp::Call { .. } | MicroOp::Ret | MicroOp::HaltOk | MicroOp::Fail => {}
            MicroOp::AssertEqR { rs1, rs2 } => {
                in_a[0] = P128::from_u64(read_r_b(rs1));
                in_b[0] = P128::from_u64(read_r_b(rs2));
            }
            MicroOp::AssertLeR { rs1, rs2 } => {
                let v1 = read_r_b(rs1);
                let v2 = read_r_b(rs2);
                bus1_tag = BUS1_TAG_U64_OP;
                in_a[0] = P128::from_u64(v1);
                in_a[2] = P128::from_u64(U64_OP_ASSERT_LE);
                in_b[0] = P128::from_u64(v2);
                u64_op_events.push((U64OpKind::AssertLeU64, v1, v2, 0, 0, 0));
            }
            MicroOp::AssertEqE { es1, es2 } => {
                for l in 0..3 {
                    in_a[l] = P128::from_u64(ev.eregs_before[es1 as usize][l]);
                    in_b[l] = P128::from_u64(ev.eregs_before[es2 as usize][l]);
                }
            }
        }

        for l in 0..3 {
            set_col(&mut p_main, vm_offs, r, 31 + l, in_a[l]);
            set_col(&mut p_main, vm_offs, r, 34 + l, in_b[l]);
            set_col(&mut p_main, vm_offs, r, 37 + l, out[l]);
        }
        set_col_u64(&mut p_main, vm_offs, r, 40, ts as u64);
        set_col_u64(&mut p_main, vm_offs, r, 41, bus1_tag);
        set_col_u64(&mut p_main, vm_offs, r, 42, is_mem);
        set_col_u64(&mut p_main, vm_offs, r, 43, is_kec_io);
        advance_vm(&mut seg_idx, &mut row_in_seg);
    }

    // Pad remaining MicroVM rows with `halted = 1`, monotonic `ts`, and zero regs / op fields.
    let mut pad_ts = vm_cycles + 1;
    while seg_idx < vm_segs.len() {
        let vm_offs = &vm_segs[seg_idx].col_offsets;
        set_col_u64(&mut p_main, vm_offs, row_in_seg, 1, 1);
        set_col_u64(&mut p_main, vm_offs, row_in_seg, 40, pad_ts as u64);
        pad_ts += 1;
        advance_vm(&mut seg_idx, &mut row_in_seg);
    }

    // 2. `T_MEM_INIT` & `T_MEM_LOG`
    {
        let mi_seg = layout.segs_of(TableId::MemInit).next().unwrap();
        let offs = &mi_seg.col_offsets;
        for addr in 0..MEM_INIT_ROWS {
            set_col_u64(&mut p_main, offs, addr, 0, ram_last_ts[addr] as u64);
            for l in 0..3 {
                set_col_u64(&mut p_main, offs, addr, 1 + l, ram_cur[addr][l]);
            }
        }
    }
    {
        let checks = [
            (TableId::MicroVm, vm_cycles),
            (TableId::MemLog, mem_events.len()),
            (TableId::F192Mul, f192_mul_events.len()),
            (TableId::F192MulEk, ek_list.len()),
            (TableId::F192Sq, f192_sq_events.len()),
            (TableId::F64Mul, f64_mul_events.len()),
            (TableId::Clmul64, clmul64_list.len()),
            (TableId::Xor64, xor64_list.len()),
            (TableId::F64Reduce, red64_list.len()),
            (TableId::F64Sq, sq64_list.len()),
            (TableId::U64Op, u64_op_events.len()),
            (TableId::Shift64, shift64_events.len()),
        ];
        if checks.iter().any(|&(t, u)| u > layout.table_total_rows[t as usize]) {
            for &(t, u) in &checks {
                let cap = layout.table_total_rows[t as usize];
                eprintln!("  {:<14} used={:<8} cap={:<8} {}", t.name(), u, cap, if u > cap { "OVERFLOW" } else { "ok" });
            }
        }
    }
    {
        let cap = layout.table_total_rows[TableId::MemLog as usize];
        assert!(mem_events.len() <= cap, "MemLog {} > {}", mem_events.len(), cap);
        let mut cur = 0usize;
        for seg in layout.segs_of(TableId::MemLog) {
            let offs = &seg.col_offsets;
            for r in 0..seg.rows {
                if cur < mem_events.len() {
                    let (is_w, addr, ts, new_v, prev_ts, prev_v) = mem_events[cur];
                    let diff = (ts as usize) - prev_ts - 1;
                    let b0 = (diff & 0xff) as u8;
                    let b1 = ((diff >> 8) & 0xff) as u8;
                    let b2 = ((diff >> 16) & 0xff) as u8;
                    debug_assert!(b2 < 8);
                    mult_xor8[((b0 as usize) << 8) | (b1 as usize)] += 1;
                    mult_xor8[((b2 as usize) << 8) | (b2 as usize + 248)] += 1;
                    set_col_u64(&mut p_main, offs, r, 0, 1);
                    set_col_u64(&mut p_main, offs, r, 1, is_w as u64);
                    set_col_u64(&mut p_main, offs, r, 2, addr as u64);
                    set_col_u64(&mut p_main, offs, r, 3, prev_ts as u64);
                    set_col_u64(&mut p_main, offs, r, 4, ts);
                    for l in 0..3 {
                        set_col_u64(&mut p_main, offs, r, 5 + l, prev_v[l]);
                        set_col_u64(&mut p_main, offs, r, 8 + l, new_v[l]);
                    }
                    set_col_u64(&mut p_main, offs, r, 11, b0 as u64);
                    set_col_u64(&mut p_main, offs, r, 12, b1 as u64);
                    set_col_u64(&mut p_main, offs, r, 13, b2 as u64);
                    set_col_u64(&mut p_main, offs, r, 14, (b0 ^ b1) as u64);
                }
                cur += 1;
            }
        }
    }

    // 3. `T_F192_MUL`
    {
        let cap = layout.table_total_rows[TableId::F192Mul as usize];
        assert!(f192_mul_events.len() <= cap, "F192Mul {} > {}", f192_mul_events.len(), cap);
        let mut cur = 0usize;
        for seg in layout.segs_of(TableId::F192Mul) {
            let offs = &seg.col_offsets;
            for r in 0..seg.rows {
                if cur < f192_mul_events.len() {
                    let (a, b, c_exp) = f192_mul_events[cur];
                    set_col_u64(&mut p_main, offs, r, 0, 1);
                    let ab = [
                        push_bytes(&mut p_main, offs, r, 1, a[0]),
                        push_bytes(&mut p_main, offs, r, 9, a[1]),
                        push_bytes(&mut p_main, offs, r, 17, a[2]),
                    ];
                    let bb = [
                        push_bytes(&mut p_main, offs, r, 25, b[0]),
                        push_bytes(&mut p_main, offs, r, 33, b[1]),
                        push_bytes(&mut p_main, offs, r, 41, b[2]),
                    ];
                    let ax01 = record_xor64_bytes_w(&mut p_main, offs, r, 49, &mut mult_xor8, ab[0], ab[1], 1);
                    let bx01 = record_xor64_bytes_w(&mut p_main, offs, r, 57, &mut mult_xor8, bb[0], bb[1], 1);
                    let ax02 = record_xor64_bytes_w(&mut p_main, offs, r, 65, &mut mult_xor8, ab[0], ab[2], 1);
                    let bx02 = record_xor64_bytes_w(&mut p_main, offs, r, 73, &mut mult_xor8, bb[0], bb[2], 1);
                    let ax12 = record_xor64_bytes_w(&mut p_main, offs, r, 81, &mut mult_xor8, ab[1], ab[2], 1);
                    let bx12 = record_xor64_bytes_w(&mut p_main, offs, r, 89, &mut mult_xor8, bb[1], bb[2], 1);

                    let pairs = [
                        (a[0], b[0]),
                        (a[1], b[1]),
                        (a[2], b[2]),
                        (u64::from_le_bytes(ax01), u64::from_le_bytes(bx01)),
                        (u64::from_le_bytes(ax02), u64::from_le_bytes(bx02)),
                        (u64::from_le_bytes(ax12), u64::from_le_bytes(bx12)),
                    ];
                    let mut p_bytes = [([0u8; 8], [0u8; 8]); 6];
                    for (pi, &(pa, pb)) in pairs.iter().enumerate() {
                        let (lo, hi) = clmul64_u128(pa, pb);
                        push_dedup(&mut clmul64_map, &mut clmul64_list, (pa, pb), (lo, hi), 1);
                        let lb = push_bytes(&mut p_main, offs, r, 97 + 16 * pi, lo);
                        let hb = push_bytes(&mut p_main, offs, r, 97 + 16 * pi + 8, hi);
                        p_bytes[pi] = (lb, hb);
                    }
                    let (l0, h0) = p_bytes[0];
                    let (l1, h1) = p_bytes[1];
                    let (l2, h2) = p_bytes[2];
                    let (l01, h01) = p_bytes[3];
                    let (l02, h02) = p_bytes[4];
                    let (l12, h12) = p_bytes[5];

                    let t01_l = record_xor64_bytes_w(&mut p_main, offs, r, 193, &mut mult_xor8, l0, l1, 1);
                    let t212_l = record_xor64_bytes_w(&mut p_main, offs, r, 201, &mut mult_xor8, l2, l12, 1);
                    let t012_l = record_xor64_bytes_w(&mut p_main, offs, r, 209, &mut mult_xor8, l0, l12, 1);
                    let r0_l = record_xor64_bytes_w(&mut p_main, offs, r, 217, &mut mult_xor8, t01_l, t212_l, 1);
                    let r1_l = record_xor64_bytes_w(&mut p_main, offs, r, 225, &mut mult_xor8, t012_l, l01, 1);
                    let r2_l = record_xor64_bytes_w(&mut p_main, offs, r, 233, &mut mult_xor8, t01_l, l02, 1);

                    let t01_h = record_xor64_bytes_w(&mut p_main, offs, r, 241, &mut mult_xor8, h0, h1, 1);
                    let t212_h = record_xor64_bytes_w(&mut p_main, offs, r, 249, &mut mult_xor8, h2, h12, 1);
                    let t012_h = record_xor64_bytes_w(&mut p_main, offs, r, 257, &mut mult_xor8, h0, h12, 1);
                    let r0_h = record_xor64_bytes_w(&mut p_main, offs, r, 265, &mut mult_xor8, t01_h, t212_h, 1);
                    let r1_h = record_xor64_bytes_w(&mut p_main, offs, r, 273, &mut mult_xor8, t012_h, h01, 1);
                    let r2_h = record_xor64_bytes_w(&mut p_main, offs, r, 281, &mut mult_xor8, t01_h, h02, 1);

                    let c0 = write_f64_reduce_tail(&mut p_main, offs, r, 289, r0_l, r0_h, 1, &mut mult_xor8, &mut mult_red_step, &mut mult_red_top);
                    let c1 = write_f64_reduce_tail(&mut p_main, offs, r, 321, r1_l, r1_h, 1, &mut mult_xor8, &mut mult_red_step, &mut mult_red_top);
                    let c2 = write_f64_reduce_tail(&mut p_main, offs, r, 353, r2_l, r2_h, 1, &mut mult_xor8, &mut mult_red_step, &mut mult_red_top);
                    debug_assert_eq!([c0, c1, c2], c_exp);
                }
                cur += 1;
            }
        }
    }

    // 4. `T_F192_MUL_EK` (dedup!)
    {
        let cap = layout.table_total_rows[TableId::F192MulEk as usize];
        assert!(ek_list.len() <= cap, "F192MulEk {} > {}", ek_list.len(), cap);
        let mut cur = 0usize;
        for seg in layout.segs_of(TableId::F192MulEk) {
            let offs = &seg.col_offsets;
            for r in 0..seg.rows {
                if cur < ek_list.len() {
                    let ((a, k), c, mult) = ek_list[cur];
                    set_col_u64(&mut p_main, offs, r, 0, mult);
                    for l in 0..3 {
                        set_col_u64(&mut p_main, offs, r, 1 + l, a[l]);
                    }
                    set_col_u64(&mut p_main, offs, r, 4, k);
                    for l in 0..3 {
                        set_col_u64(&mut p_main, offs, r, 5 + l, c[l]);
                        let (lo, hi) = clmul64_u128(a[l], k);
                        push_dedup(&mut clmul64_map, &mut clmul64_list, (a[l], k), (lo, hi), mult);
                        push_dedup(&mut red64_map, &mut red64_list, (lo, hi), c[l], mult);
                        set_col_u64(&mut p_main, offs, r, 8 + 2 * l, lo);
                        set_col_u64(&mut p_main, offs, r, 8 + 2 * l + 1, hi);
                    }
                }
                cur += 1;
            }
        }
    }

    // 5. `T_F192_SQ`
    {
        let cap = layout.table_total_rows[TableId::F192Sq as usize];
        assert!(f192_sq_events.len() <= cap, "F192Sq {} > {}", f192_sq_events.len(), cap);
        let mut cur = 0usize;
        for seg in layout.segs_of(TableId::F192Sq) {
            let offs = &seg.col_offsets;
            for r in 0..seg.rows {
                if cur < f192_sq_events.len() {
                    let (a, c) = f192_sq_events[cur];
                    let s1 = f64_mul(a[1], a[1]);
                    set_col_u64(&mut p_main, offs, r, 0, 1);
                    for l in 0..3 {
                        set_col_u64(&mut p_main, offs, r, 1 + l, a[l]);
                        set_col_u64(&mut p_main, offs, r, 4 + l, c[l]);
                    }
                    set_col_u64(&mut p_main, offs, r, 7, s1);
                }
                cur += 1;
            }
        }
    }

    // 6. `T_F64_MUL`
    {
        let cap = layout.table_total_rows[TableId::F64Mul as usize];
        assert!(f64_mul_events.len() <= cap, "F64Mul {} > {}", f64_mul_events.len(), cap);
        let mut cur = 0usize;
        for seg in layout.segs_of(TableId::F64Mul) {
            let offs = &seg.col_offsets;
            for r in 0..seg.rows {
                if cur < f64_mul_events.len() {
                    let (a, b, c) = f64_mul_events[cur];
                    let (lo, hi) = clmul64_u128(a, b);
                    push_dedup(&mut clmul64_map, &mut clmul64_list, (a, b), (lo, hi), 1);
                    push_dedup(&mut red64_map, &mut red64_list, (lo, hi), c, 1);
                    set_col_u64(&mut p_main, offs, r, 0, 1);
                    set_col_u64(&mut p_main, offs, r, 1, a);
                    set_col_u64(&mut p_main, offs, r, 2, b);
                    set_col_u64(&mut p_main, offs, r, 3, lo);
                    set_col_u64(&mut p_main, offs, r, 4, hi);
                    set_col_u64(&mut p_main, offs, r, 5, c);
                }
                cur += 1;
            }
        }
    }

    // 7. `T_CLMUL64` (dedup!)
    {
        let cap = layout.table_total_rows[TableId::Clmul64 as usize];
        assert!(clmul64_list.len() <= cap, "Clmul64 {} > {}", clmul64_list.len(), cap);
        let mut cur = 0usize;
        for seg in layout.segs_of(TableId::Clmul64) {
            let offs = &seg.col_offsets;
            for r in 0..seg.rows {
                if cur < clmul64_list.len() {
                    let ((a, b), (lo_exp, hi_exp), mult) = clmul64_list[cur];
                    let (lo, hi) = write_clmul64_row(
                        &mut p_main,
                        offs,
                        r,
                        mult,
                        a,
                        b,
                        &mut mult_xor8,
                        &mut mult_clmul8,
                    );
                    debug_assert_eq!((lo, hi), (lo_exp, hi_exp));
                }
                cur += 1;
            }
        }
    }

    // 8. `T_XOR64` (dedup!)
    {
        let cap = layout.table_total_rows[TableId::Xor64 as usize];
        assert!(xor64_list.len() <= cap, "Xor64 {} > {}", xor64_list.len(), cap);
        let mut cur = 0usize;
        for seg in layout.segs_of(TableId::Xor64) {
            let offs = &seg.col_offsets;
            for r in 0..seg.rows {
                if cur < xor64_list.len() {
                    let ((a, b), c_exp, mult) = xor64_list[cur];
                    set_col_u64(&mut p_main, offs, r, 0, mult);
                    let ab = push_bytes(&mut p_main, offs, r, 1, a);
                    let bb = push_bytes(&mut p_main, offs, r, 9, b);
                    let cb = record_xor64_bytes_w(&mut p_main, offs, r, 17, &mut mult_xor8, ab, bb, mult);
                    debug_assert_eq!(u64::from_le_bytes(cb), c_exp);
                }
                cur += 1;
            }
        }
    }

    // 9. `T_F64_REDUCE` (dedup!)
    {
        let cap = layout.table_total_rows[TableId::F64Reduce as usize];
        assert!(red64_list.len() <= cap, "F64Reduce {} > {}", red64_list.len(), cap);
        let mut cur = 0usize;
        for seg in layout.segs_of(TableId::F64Reduce) {
            let offs = &seg.col_offsets;
            for r in 0..seg.rows {
                if cur < red64_list.len() {
                    let ((lo, hi), out_exp, mult) = red64_list[cur];
                    set_col_u64(&mut p_main, offs, r, 0, mult);
                    let lb = push_bytes(&mut p_main, offs, r, 1, lo);
                    let hb = push_bytes(&mut p_main, offs, r, 9, hi);
                    let out = write_f64_reduce_tail(
                        &mut p_main,
                        offs,
                        r,
                        17,
                        lb,
                        hb,
                        mult,
                        &mut mult_xor8,
                        &mut mult_red_step,
                        &mut mult_red_top,
                    );
                    debug_assert_eq!(out, out_exp);
                }
                cur += 1;
            }
        }
    }

    // 10. `T_F64_SQ` (dedup!)
    {
        let cap = layout.table_total_rows[TableId::F64Sq as usize];
        assert!(sq64_list.len() <= cap, "F64Sq {} > {}", sq64_list.len(), cap);
        let mut cur = 0usize;
        for seg in layout.segs_of(TableId::F64Sq) {
            let offs = &seg.col_offsets;
            for r in 0..seg.rows {
                if cur < sq64_list.len() {
                    let (a, out_exp, mult) = sq64_list[cur];
                    set_col_u64(&mut p_main, offs, r, 0, mult);
                    let ab = push_bytes(&mut p_main, offs, r, 1, a);
                    let mut c0 = [0u8; 8];
                    let mut c1 = [0u8; 8];
                    let mut c2 = [0u8; 4];
                    for k in 0..8usize {
                        mult_sq[(k << 8) + ab[k] as usize] += mult;
                        let (p0, p1, p2) = f64_sq_byte_parts(k, ab[k]);
                        c0[k] = p0;
                        c1[k] = p1;
                        if k < 4 {
                            set_col_u64(&mut p_main, offs, r, 9 + 2 * k, p0 as u64);
                            set_col_u64(&mut p_main, offs, r, 9 + 2 * k + 1, p1 as u64);
                        } else {
                            c2[k - 4] = p2;
                            set_col_u64(&mut p_main, offs, r, 17 + 3 * (k - 4), p0 as u64);
                            set_col_u64(&mut p_main, offs, r, 17 + 3 * (k - 4) + 1, p1 as u64);
                            set_col_u64(&mut p_main, offs, r, 17 + 3 * (k - 4) + 2, p2 as u64);
                        }
                    }
                    let t0 = record_xor8_w(&mut mult_xor8, c0[0], c0[4], mult);
                    let o0 = record_xor8_w(&mut mult_xor8, t0, c2[3], mult);
                    let o1 = record_xor8_w(&mut mult_xor8, c1[0], c1[4], mult);
                    let t2 = record_xor8_w(&mut mult_xor8, c0[1], c2[0], mult);
                    let o2 = record_xor8_w(&mut mult_xor8, t2, c0[5], mult);
                    let o3 = record_xor8_w(&mut mult_xor8, c1[1], c1[5], mult);
                    let t4 = record_xor8_w(&mut mult_xor8, c0[2], c2[1], mult);
                    let o4 = record_xor8_w(&mut mult_xor8, t4, c0[6], mult);
                    let o5 = record_xor8_w(&mut mult_xor8, c1[2], c1[6], mult);
                    let t6 = record_xor8_w(&mut mult_xor8, c0[3], c2[2], mult);
                    let o6 = record_xor8_w(&mut mult_xor8, t6, c0[7], mult);
                    let o7 = record_xor8_w(&mut mult_xor8, c1[3], c1[7], mult);
                    let vals = [t0, o0, o1, t2, o2, o3, t4, o4, o5, t6, o6, o7];
                    for (i, &v) in vals.iter().enumerate() {
                        set_col_u64(&mut p_main, offs, r, 29 + i, v as u64);
                    }
                    let out = u64::from_le_bytes([o0, o1, o2, o3, o4, o5, o6, o7]);
                    debug_assert_eq!(out, out_exp);
                }
                cur += 1;
            }
        }
    }

    // 11. `T_U64_OP`
    {
        let cap = layout.table_total_rows[TableId::U64Op as usize];
        assert!(u64_op_events.len() <= cap, "U64Op {} > {}", u64_op_events.len(), cap);
        let mut cur = 0usize;
        for seg in layout.segs_of(TableId::U64Op) {
            let offs = &seg.col_offsets;
            for r in 0..seg.rows {
                if cur < u64_op_events.len() {
                    let (kind, lhs, rhs, imm, res, taken) = u64_op_events[cur];
                    set_col_u64(&mut p_main, offs, r, 0, 1);
                    let k = kind as usize;
                    if k < 4 {
                        set_col_u64(&mut p_main, offs, r, 1 + k, 1);
                    }
                    set_col_u64(&mut p_main, offs, r, 5, lhs);
                    set_col_u64(&mut p_main, offs, r, 6, rhs);
                    set_col_u64(&mut p_main, offs, r, 7, imm);
                    set_col_u64(&mut p_main, offs, r, 8, res);
                    set_col_u64(&mut p_main, offs, r, 9, taken);
                    let (carry, diff_val) = match kind {
                        U64OpKind::RangeU64 => (0u64, res),
                        U64OpKind::AddU64 => {
                            let s = (lhs as u128) + (rhs as u128) + (imm as u128);
                            let c = (s >> 64) as u64;
                            debug_assert_eq!(s as u64, res);
                            (c, res)
                        }
                        U64OpKind::SubU64 => (0u64, res),
                        U64OpKind::CmpLtU64 => {
                            let d = if taken == 1 { rhs - 1 - lhs } else { lhs - rhs };
                            (0u64, d)
                        }
                        U64OpKind::AssertLeU64 => (0u64, rhs - lhs),
                    };
                    set_col_u64(&mut p_main, offs, r, 10, carry);
                    let cb = push_bytes(&mut p_main, offs, r, 11, diff_val);
                    for p in 0..4usize {
                        let cx = record_xor8_w(&mut mult_xor8, cb[2 * p], cb[2 * p + 1], 1);
                        set_col_u64(&mut p_main, offs, r, 19 + p, cx as u64);
                    }
                }
                cur += 1;
            }
        }
    }

    // 12. `T_SHIFT64`
    {
        let cap = layout.table_total_rows[TableId::Shift64 as usize];
        assert!(shift64_events.len() <= cap, "Shift64 {} > {}", shift64_events.len(), cap);
        let mut cur = 0usize;
        for seg in layout.segs_of(TableId::Shift64) {
            let offs = &seg.col_offsets;
            for r in 0..seg.rows {
                if cur < shift64_events.len() {
                    let (full, lo, hi, s, is_pack, vm_ina0, vm_inb0, vm_inb1, vm_out0, vm_out1) =
                        shift64_events[cur];
                    let su = s as usize;
                    debug_assert!((1..=63).contains(&su));
                    mult_shift[su] += 1;
                    let (pow2_s, b_lo, b_hi, lo_mask, hi_mask) = shift_const_parts(su);
                    let qb = su / 8;
                    let qh = (64 - su) / 8;
                    set_col_u64(&mut p_main, offs, r, 0, 1);
                    set_col_u64(&mut p_main, offs, r, 1, s);
                    set_col(&mut p_main, offs, r, 2, P128::from_u128(pow2_s));
                    set_col_u64(&mut p_main, offs, r, 3, b_lo);
                    set_col_u64(&mut p_main, offs, r, 4, b_hi);
                    set_col_u64(&mut p_main, offs, r, 5, lo_mask);
                    set_col_u64(&mut p_main, offs, r, 6, hi_mask);
                    let lob = push_bytes(&mut p_main, offs, r, 7, lo);
                    let hib = push_bytes(&mut p_main, offs, r, 15, hi);
                    set_col_u64(&mut p_main, offs, r, 23 + qb, 1);
                    set_col_u64(&mut p_main, offs, r, 31 + qh, 1);
                    let lo_edge = lob[qb];
                    let hi_edge = hib[qh];
                    set_col_u64(&mut p_main, offs, r, 39, lo_edge as u64);
                    set_col_u64(&mut p_main, offs, r, 40, hi_edge as u64);
                    for p in 0..4usize {
                        let lx = record_xor8_w(&mut mult_xor8, lob[2 * p], lob[2 * p + 1], 1);
                        let hx = record_xor8_w(&mut mult_xor8, hib[2 * p], hib[2 * p + 1], 1);
                        set_col_u64(&mut p_main, offs, r, 41 + p, lx as u64);
                        set_col_u64(&mut p_main, offs, r, 45 + p, hx as u64);
                    }
                    let lo_cmp = lo_edge as u16 + (256 - b_lo as u16);
                    let hi_cmp = hi_edge as u16 + (256 - b_hi as u16);
                    debug_assert!(lo_cmp < 256 && hi_cmp < 256);
                    let elx = record_xor8_w(&mut mult_xor8, lo_edge, lo_cmp as u8, 1);
                    let ehx = record_xor8_w(&mut mult_xor8, hi_edge, hi_cmp as u8, 1);
                    set_col_u64(&mut p_main, offs, r, 49, elx as u64);
                    set_col_u64(&mut p_main, offs, r, 50, ehx as u64);
                    set_col_u64(&mut p_main, offs, r, 51, full);
                    set_col_u64(&mut p_main, offs, r, 52, is_pack as u64);
                    set_col(&mut p_main, offs, r, 53, vm_ina0);
                    set_col(&mut p_main, offs, r, 54, vm_inb0);
                    set_col(&mut p_main, offs, r, 55, vm_inb1);
                    set_col(&mut p_main, offs, r, 56, vm_out0);
                    set_col(&mut p_main, offs, r, 57, vm_out1);
                }
                cur += 1;
            }
        }
    }

    // 13. `s_states` + `T_KECCAK_S2`
    let mut s_states = vec![[[0u64; 25]; KECCAK_STATES]; N_PERMS];
    let actual_perms = exec.keccak_states.len();
    assert!(actual_perms <= N_PERMS);
    let mut zero_traj = [[0u64; 25]; KECCAK_STATES];
    for seg in 0..KECCAK_SEGMENTS {
        let (_, _, s1) = keccak_one_round_parts(&zero_traj[seg], 2 * seg);
        let (_, _, s2) = keccak_one_round_parts(&s1, 2 * seg + 1);
        zero_traj[seg + 1] = s2;
    }
    for p in 0..N_PERMS {
        if p < actual_perms {
            let (in_st, out_st) = exec.keccak_states[p];
            s_states[p][0] = in_st;
            for seg in 0..KECCAK_SEGMENTS {
                let (_, _, s1) = keccak_one_round_parts(&s_states[p][seg], 2 * seg);
                let (_, _, s2) = keccak_one_round_parts(&s1, 2 * seg + 1);
                s_states[p][seg + 1] = s2;
            }
            assert_eq!(s_states[p][KECCAK_SEGMENTS], out_st);
        } else {
            s_states[p] = zero_traj;
        }
    }

    let slot_map = build_keccak_slot_map();
    {
        let k_seg = layout.segs_of(TableId::KeccakS2).next().unwrap();
        let offs = &k_seg.col_offsets;
        for perm in 0..N_PERMS {
            for sub in 0..32usize {
                let r = (perm << 5) | sub;
                for c in 0..KECCAK_IO_CHUNKS {
                    let sl = slot_map[sub][c];
                    if sl.valid {
                        let v16 = (s_states[perm][sl.s as usize][sl.lane as usize]
                            >> (16 * sl.z_hi as usize))
                            & 0xffff;
                        set_col_u64(&mut p_main, offs, r, c, v16);
                    }
                }
                let io_act = if perm < actual_perms && sub < 18 && kec_io_used[perm][sub] {
                    1u64
                } else {
                    0u64
                };
                set_col_u64(&mut p_main, offs, r, 42, io_act);
            }
        }
    }

    // 14. Multiplicity tables
    let write_mult = |p_main: &mut [P128], tid: TableId, mults: &[u64]| {
        let seg = layout.segs_of(tid).next().unwrap();
        let off = seg.col_offsets[0];
        for (i, &m) in mults.iter().enumerate() {
            p_main[off + i] = P128::from_u64(m);
        }
    };
    write_mult(&mut p_main, TableId::Xor8Mult, &mult_xor8);
    write_mult(&mut p_main, TableId::Clmul8Mult, &mult_clmul8);
    write_mult(&mut p_main, TableId::RomMult, &mult_rom);
    write_mult(&mut p_main, TableId::FixedSqMult, &mult_sq);
    write_mult(&mut p_main, TableId::RedStepMult, &mult_red_step);
    write_mult(&mut p_main, TableId::RedTopMult, &mult_red_top);
    write_mult(&mut p_main, TableId::FixedShiftMult, &mult_shift);
    write_mult(&mut p_main, TableId::PubIoMult, &mult_pub_io);

    let counts = BuiltTraceCounts {
        mem_ops: mem_events.len(),
        clmul64_unique: clmul64_list.len(),
        xor64_unique: xor64_list.len(),
        f192_mul: f192_mul_events.len(),
        f192_mul_ek_unique: ek_list.len(),
        f192_sq: f192_sq_events.len(),
        f64_mul: f64_mul_events.len(),
        f64_sq_unique: sq64_list.len(),
        f64_reduce_unique: red64_list.len(),
        u64_op: u64_op_events.len(),
        shift64: shift64_events.len(),
        keccak_perms: actual_perms,
        vm_cycles,
    };

    BuiltStage2Witness {
        p_fixed,
        p_main,
        s_states,
        counts,
        expected_s1_vk,
        pub_in,
    }
}

pub fn build_aux_poly(
    s_states: &[[[u64; 25]; KECCAK_STATES]],
    gkr_out: &KeccakGkrOutput,
) -> (
    Vec<P128>,
    [P128; 25],
    [P128; 25],
    Vec<P128>,
    Vec<P128>,
    [P128; 4],
    [P128; 4],
) {
    let w_lane_out_all = eval_eq_lsb(&gkr_out.r_lane_out, P128::ONE);
    let w_lane_out: [P128; 25] = w_lane_out_all[0..25].try_into().unwrap();
    let eq_inst_out = eval_eq_lsb(&gkr_out.r_inst_out, P128::ONE);
    let eq_z_out_hi = eval_eq_lsb(&gkr_out.r_z_out[4..Z_VARS], P128::ONE);
    let eq_z_out_hi: [P128; 4] = eq_z_out_hi.try_into().unwrap();

    let w_lane_in_all = eval_eq_lsb(&gkr_out.r_lane_in, P128::ONE);
    let w_lane_in: [P128; 25] = w_lane_in_all[0..25].try_into().unwrap();
    let eq_inst_in = eval_eq_lsb(&gkr_out.r_inst_in, P128::ONE);
    let eq_z_in_hi = eval_eq_lsb(&gkr_out.r_z_in[4..Z_VARS], P128::ONE);
    let eq_z_in_hi: [P128; 4] = eq_z_in_hi.try_into().unwrap();

    use rayon::prelude::*;
    let p_aux: Vec<P128> = s_states
        .par_chunks(32)
        .enumerate()
        .map(|(chunk_idx, st_chunk)| {
            let mut local = vec![P128::ZERO; AUX_LEN];
            let base_perm = chunk_idx * 32;
            for (local_i, perm_states) in st_chunk.iter().enumerate() {
                let perm = base_perm + local_i;
                for seg in 0..KECCAK_SEGMENTS {
                    let inst = (seg << PERM_VARS) | perm;
                    let eo = eq_inst_out[inst];
                    let ei = eq_inst_in[inst];
                    let st_out = &perm_states[seg + 1];
                    let st_in = &perm_states[seg];
                    for l in 0..25 {
                        let wo = eo * w_lane_out[l];
                        let wi = ei * w_lane_in[l];
                        let xo = st_out[l];
                        let xi = st_in[l];
                        for zh in 0..4 {
                            let uo = ((xo >> (16 * zh)) & 0xffff) as usize;
                            let ui = ((xi >> (16 * zh)) & 0xffff) as usize;
                            local[uo] += wo * eq_z_out_hi[zh];
                            local[65_536 + ui] += wi * eq_z_in_hi[zh];
                        }
                    }
                }
            }
            local
        })
        .reduce(
            || vec![P128::ZERO; AUX_LEN],
            |mut a, b| {
                for (dst, &src) in a.iter_mut().zip(&b) {
                    *dst += src;
                }
                a
            },
        );
    (
        p_aux,
        w_lane_out,
        w_lane_in,
        eq_inst_out,
        eq_inst_in,
        eq_z_out_hi,
        eq_z_in_hi,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keccak_gkr::prove_keccak_gkr;
    use crate::layout::LOGUP_LEAVES;
    use crate::microvm::{build_verify_stage1_program, execute_microvm};

    #[test]
    fn build_and_audit_witness_on_1m_and_dev16k() {
        let layout = VmS2Layout::build();
        println!(
            "Layout: MAIN_USED={} / {} ({:.2}%), LOGUP_USED={} / {} ({:.2}%)",
            layout.main_used_cells,
            MAIN_LEN,
            100.0 * layout.main_used_cells as f64 / MAIN_LEN as f64,
            layout.logup_used_leaves,
            LOGUP_LEAVES,
            100.0 * layout.logup_used_leaves as f64 / LOGUP_LEAVES as f64
        );
        for tid in TableId::ALL {
            let rows = layout.table_total_rows[tid as usize];
            let cells = rows * tid.n_cols();
            let leaves = rows * tid.n_leaves_per_row();
            println!(
                "  {:<18} rows={:<8} cols={:<3} cells={:<10} leaves/r={:<3} leaves={:<10}",
                tid.name(),
                rows,
                tid.n_cols(),
                cells,
                tid.n_leaves_per_row(),
                leaves
            );
        }

        let prog = build_verify_stage1_program();

        for label in ["dev16k", "1m"] {
            let (expected_vk, pub_in, bytes) = crate::fixture_stage1(label);
            let s1_pub = [
                primitives::field::F192::new(pub_in[0][0], pub_in[0][1], pub_in[0][2]),
                primitives::field::F192::new(pub_in[1][0], pub_in[1][1], pub_in[1][2]),
            ];
            stage1_bin::verify_stage1(&expected_vk, s1_pub, &bytes).unwrap();
            let exec = execute_microvm(&prog, expected_vk, pub_in, &bytes, 327_680, true).unwrap();
            let wit = build_stage2_witness(&layout, &prog, &exec, expected_vk, pub_in);
            println!("[{label}] counts: {:?}", wit.counts);

            let mut sp = p128_whir::sponge::SpongeTranscript::new_stage2_p128();
            let (_gkr_p, gkr_out) = prove_keccak_gkr(&wit.s_states, &mut sp);
            let (p_aux, ..) = build_aux_poly(&wit.s_states, &gkr_out);
            let eq_z_out_lo = eval_eq_lsb(&gkr_out.r_z_out[0..4], P128::ONE);
            let eq_z_in_lo = eval_eq_lsb(&gkr_out.r_z_in[0..4], P128::ONE);
            let mut sum_out = P128::ZERO;
            let mut sum_in = P128::ZERO;
            for u in 0..65_536usize {
                let mut vo = P128::ZERO;
                let mut vi = P128::ZERO;
                for b in 0..16 {
                    if ((u >> b) & 1) == 1 {
                        vo += eq_z_out_lo[b];
                        vi += eq_z_in_lo[b];
                    }
                }
                sum_out += p_aux[u] * vo;
                sum_in += p_aux[65_536 + u] * vi;
            }
            assert_eq!(sum_out, gkr_out.b_out_claim);
            assert_eq!(sum_in, gkr_out.b_in_claim);
        }
    }
}
