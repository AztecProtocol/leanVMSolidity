//! Stage 1 binary-field layout (`P_MAIN_S1` of `2^23` `K = GF(2^64)` words, `0` `FIXED` Merkle tree, `0` `AUX` poly).

use primitives::field::{F64, F192, mul_by_g};
use std::collections::BTreeMap;
use verifier::layout as v_layout;

/// `P_MAIN_S1` log size: `2^23` `F64` words (`64 MiB`).
pub const MAIN_LOG_VARS: usize = 23;
pub const MAIN_LEN: usize = 1 << MAIN_LOG_VARS;

/// `KECCAK_DEPTH = 2`: `12` segments of `2` rounds each (`ROUNDS = 24`).
pub const KECCAK_DEPTH: usize = 2;
pub const KECCAK_SEGMENTS: usize = 24 / KECCAK_DEPTH; // 12
pub const KECCAK_SEG_BITS: usize = 4; // 12 <= 16
pub const KECCAK_MIN_STEPS_LOG: usize = 12; // 4,096 steps
pub const KECCAK_N_STEPS: usize = 1 << KECCAK_MIN_STEPS_LOG;

/// In `q_keccak`, slot index = `16 * lane + seg` (`lane in 0..25`, `seg in 0..12`).
/// Total slots in `QKECCAK` block = `512` (`slot_bits = 9`), so `QKECCAK` has `2^21` words (`2^12 * 2^9`).
pub const QKECCAK_SLOT_BITS: usize = 9;
pub const QKECCAK_SLOTS_TOTAL: usize = 1 << QKECCAK_SLOT_BITS; // 512

#[inline]
pub const fn qkeccak_state_slot(lane: usize, seg: usize) -> usize {
    16 * lane + seg
}

/// Spare slots `16 * 0 + 12..16`: `F` and `fill1` sit at `FLAG_SLOT = 14` and `FILL_SLOT = 15`.
pub const KECCAK_FLAG_SLOT: usize = 14;
pub const KECCAK_FILL_SLOT: usize = 15;

pub const BUS_BITS: usize = 4;

// Table indices (5 tables: XOR+MUL merged into T_ARITH)
pub const T_ARITH: usize = 0;
pub const T_SET: usize = 1;
pub const T_DEREF: usize = 2;
pub const T_JUMP: usize = 3;
pub const T_KECCAK: usize = 4;
pub const N_TABLES: usize = 5;

pub const TABLE_TAUS: [usize; N_TABLES] = [17, 15, 17, 13, 12];

// Global shared column IDs (5 shared columns + QKECCAK virtual root)
pub const MEMORY_0: usize = 0;
pub const MEMORY_1: usize = 1;
pub const MEMORY_2: usize = 2;
pub const MEMORY_FINAL_COUNTERS: usize = 3;
pub const BYTECODE_FINAL_COUNTERS: usize = 4;
pub const QKECCAK: usize = 5;
pub const NUM_GLOBAL_COLUMNS: usize = 6;

const fn g_pow_const(k: usize) -> F64 {
    let mut acc = F64::ONE;
    let mut i = 0;
    while i < k {
        acc = mul_by_g(acc);
        i += 1;
    }
    acc
}

pub fn gpow(k: u64) -> F192 {
    F192::from(F64::G.pow(k as u128))
}

pub const SEP_STATE: F64 = F64(v_layout::SEP_STATE.c0);
pub const SEP_MEM: F64 = F64(v_layout::SEP_MEM.c0);
pub const SEP_BYTECODE: F64 = F64(v_layout::SEP_BYTECODE.c0);
pub const OP_XOR: F64 = g_pow_const(v_layout::OP_XOR);
pub const OP_MUL: F64 = g_pow_const(v_layout::OP_MUL);
pub const OP_SET: F64 = g_pow_const(v_layout::OP_SET);
pub const OP_DEREF: F64 = g_pow_const(v_layout::OP_DEREF);
pub const OP_JUMP: F64 = g_pow_const(v_layout::OP_JUMP);
pub const OP_KECCAK: F64 = g_pow_const(v_layout::OP_KECCAK);

// ---- Column schemas per table ----
// T_ARITH (`16` cols, `tau = 17`):
// 0:is_mul, 1:pc, 2:fp, 3:o_a, 4:o_b, 5:o_c,
// 6:va_0, 7:va_1, 8:va_2, 9:vb_0, 10:vb_1, 11:vb_2,
// 12:cnt_a, 13:cnt_b, 14:cnt_c, 15:cnt_bc
pub const ARITH_WIDTH: usize = 16;
pub const ARITH_IS_MUL: usize = 0;
pub const ARITH_PC: usize = 1;
pub const ARITH_FP: usize = 2;
pub const ARITH_OA: usize = 3;
pub const ARITH_OB: usize = 4;
pub const ARITH_OC: usize = 5;
pub const ARITH_VA0: usize = 6;
pub const ARITH_VB0: usize = 9;
pub const ARITH_CNTA: usize = 12;
pub const ARITH_CNTB: usize = 13;
pub const ARITH_CNTC: usize = 14;
pub const ARITH_CNTBC: usize = 15;

// T_SET (`8` cols, `tau = 15`):
// 0:pc, 1:fp, 2:o, 3:k_0, 4:k_1, 5:k_2, 6:cnt, 7:cnt_bc
pub const SET_WIDTH: usize = 8;
pub const SET_PC: usize = 0;
pub const SET_FP: usize = 1;
pub const SET_O: usize = 2;
pub const SET_K0: usize = 3;
pub const SET_CNT: usize = 6;
pub const SET_CNTBC: usize = 7;

// T_DEREF (`15` cols, `tau = 17`):
// 0:pc, 1:fp, 2:o1, 3:o2, 4:o3, 5:f_pc, 6:f_fp, 7:ptr,
// 8:v3_0, 9:v3_1, 10:v3_2, 11:cnt_ptr, 12:cnt_target, 13:cnt_local, 14:cnt_bc
pub const DEREF_WIDTH: usize = 15;
pub const DEREF_PC: usize = 0;
pub const DEREF_FP: usize = 1;
pub const DEREF_O1: usize = 2;
pub const DEREF_O2: usize = 3;
pub const DEREF_O3: usize = 4;
pub const DEREF_FPC: usize = 5;
pub const DEREF_FFP: usize = 6;
pub const DEREF_PTR: usize = 7;
pub const DEREF_V3_0: usize = 8;
pub const DEREF_CNT_PTR: usize = 11;
pub const DEREF_CNT_TARGET: usize = 12;
pub const DEREF_CNT_LOCAL: usize = 13;
pub const DEREF_CNT_BC: usize = 14;

// T_JUMP (`14` cols, `tau = 13`):
// 0:pc, 1:fp, 2:o_c, 3:o_d, 4:o_f, 5:v_cond, 6:v_pc, 7:v_fp,
// 8:cnt_c, 9:cnt_d, 10:cnt_f, 11:cnt_bc, 12:w, 13:b
pub const JUMP_WIDTH: usize = 14;
pub const JUMP_PC: usize = 0;
pub const JUMP_FP: usize = 1;
pub const JUMP_OC: usize = 2;
pub const JUMP_OD: usize = 3;
pub const JUMP_OF: usize = 4;
pub const JUMP_COND: usize = 5;
pub const JUMP_DEST: usize = 6;
pub const JUMP_FRAME: usize = 7;
pub const JUMP_CNTC: usize = 8;
pub const JUMP_CNTD: usize = 9;
pub const JUMP_CNTF: usize = 10;
pub const JUMP_CNTBC: usize = 11;
pub const JUMP_W: usize = 12;
pub const JUMP_B: usize = 13;

// T_KECCAK (`47` committed cols + 25 virtual input lanes + 35 virtual output words + 20 virtual input words):
pub const KECCAK_HEAD_LEN: usize = 16;
pub const KECCAK_COUNTS: usize = v_layout::KECCAK_COUNTS; // 30
pub const KECCAK_COMMITTED_LEN: usize = KECCAK_HEAD_LEN + 1 + KECCAK_COUNTS; // 47 (head 16 + 30 counts + cnt_bc)
pub const KECCAK_IN: usize = KECCAK_HEAD_LEN;
pub const KECCAK_OUT: usize = KECCAK_IN + 25;
pub const KECCAK_INW: usize = KECCAK_OUT + verifier::keccak::OUTPUT_WORDS; // + 35 = 76
pub const KECCAK_CNT: usize = KECCAK_INW + verifier::keccak::INPUT_WORDS; // + 20 = 96
pub const KECCAK_CNT_BC: usize = KECCAK_CNT + KECCAK_COUNTS; // 126
pub const KECCAK_WIDTH: usize = KECCAK_CNT_BC + 1; // 127

// Local indices of KECCAK_HEAD (same order as verifier::layout::KECCAK_HEAD):
// 0:pc, 1:fp, 2:F, 3:fill1, 4..8:o_m0..3, 8:o_tail, 9:o_b8, 10:o_cap, 11:o_out, 12..14:o_x0..1, 14:fill, 15:fill0
pub const KECCAK_PC: usize = 0;
pub const KECCAK_FP: usize = 1;
pub const KECCAK_FLAG_COL: usize = 2;
pub const KECCAK_FILL1_COL: usize = 3;
pub const KECCAK_OM0: usize = 4;
pub const KECCAK_OTAIL: usize = 8;
pub const KECCAK_OB8: usize = 9;
pub const KECCAK_OCAP: usize = 10;
pub const KECCAK_OOUT: usize = 11;
pub const KECCAK_OX0: usize = 12;
pub const KECCAK_FILL_COL: usize = 14;
pub const KECCAK_FILL0_COL: usize = 15;

pub const TABLE_WIDTHS: [usize; N_TABLES] = [
    ARITH_WIDTH,
    SET_WIDTH,
    DEREF_WIDTH,
    JUMP_WIDTH,
    KECCAK_WIDTH,
];

pub const GLOBAL_COLUMN_BASES: [usize; N_TABLES] = {
    let mut b = [NUM_GLOBAL_COLUMNS; N_TABLES];
    let mut t = 1;
    while t < N_TABLES {
        b[t] = b[t - 1] + TABLE_WIDTHS[t - 1];
        t += 1;
    }
    b
};

pub const N_COLUMNS: usize = GLOBAL_COLUMN_BASES[N_TABLES - 1] + TABLE_WIDTHS[N_TABLES - 1];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeccakColumnKind {
    /// Slot `s` of `QKECCAK` (`0..512`).
    Slot(usize),
    /// Virtual word (`KECCAK_OUT..KECCAK_CNT`) proved by Keccak-GKR.
    Virtual,
}

/// Map a KECCAK local column `c in 0..KECCAK_WIDTH` to its committed slot in `QKECCAK` (or `Virtual`).
/// Note: slots `16 * 0 + 12..16` hold `[pc, fp, F, fill1]`, so `F` sits at `KECCAK_FLAG_SLOT = 14` and `fill1` at `15`!
pub const fn keccak_committed_slot(local: usize) -> Result<usize, ()> {
    if local < KECCAK_IN {
        // 0..16 -> spare slots of lanes 0..3: `16 * (idx / 4) + 12 + (idx % 4)`
        let idx = local;
        Ok(16 * (idx / 4) + 12 + (idx % 4))
    } else if local >= KECCAK_CNT && local < KECCAK_WIDTH {
        let idx = KECCAK_IN + (local - KECCAK_CNT); // 16..47 -> lanes 4..11
        Ok(16 * (idx / 4) + 12 + (idx % 4))
    } else {
        Err(())
    }
}

pub fn keccak_column(global_col: usize) -> Option<KeccakColumnKind> {
    let local = global_col.checked_sub(GLOBAL_COLUMN_BASES[T_KECCAK])?;
    if local >= KECCAK_WIDTH {
        return None;
    }
    if (KECCAK_IN..KECCAK_OUT).contains(&local) {
        let lane = local - KECCAK_IN;
        return Some(KeccakColumnKind::Slot(qkeccak_state_slot(lane, 0)));
    }
    if (KECCAK_OUT..KECCAK_CNT).contains(&local) {
        return Some(KeccakColumnKind::Virtual);
    }
    Some(KeccakColumnKind::Slot(keccak_committed_slot(local).unwrap()))
}

/// Placement of a committed column inside `P_MAIN_S1` (`2^23` words).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placement {
    pub offset: usize,
    pub variables: usize,
}

/// Compute exact aligned placements for every global column (`0..N_COLUMNS`) inside `P_MAIN_S1` (`2^23`).
pub fn main_placements(log_mem: usize, log_bc: usize) -> Vec<Option<Placement>> {
    assert!(log_mem <= 19, "Stage 1 supports memory up to 2^19 cells");
    assert_eq!(log_bc, 18, "compile_kbc6_full_verifier has 2^18 instructions");

    let mut out = vec![None; N_COLUMNS];
    const UNIT: usize = 1 << 12; // 4096

    // QKECCAK occupies [0 .. 512 * UNIT) = [0 .. 2^21)
    out[QKECCAK] = Some(Placement {
        offset: 0,
        variables: 21,
    });

    // KECCAK columns sit in spare slots inside QKECCAK (virtual / slot-aliased, so `keccak_column` reads QKECCAK)
    // Put BYTECODE_FINAL_COUNTERS inside QKECCAK slots [448..512) (`2^18`, aligned to 64 * UNIT)!
    out[BYTECODE_FINAL_COUNTERS] = Some(Placement {
        offset: 448 * UNIT,
        variables: log_bc,
    });

    // Put T_ARITH col 0 inside QKECCAK slots [416..448) (`2^17`, aligned to 32 * UNIT)!
    out[GLOBAL_COLUMN_BASES[T_ARITH]] = Some(Placement {
        offset: 416 * UNIT,
        variables: 17,
    });

    // Put T_JUMP (14 cols of 2^13 = 2 * UNIT) inside QKECCAK spare slots of lanes 12..19 (`16*lane + 12..16`)!
    for j in 0..JUMP_WIDTH {
        let lane = 12 + (j / 2);
        let slot = 16 * lane + 12 + (j % 2) * 2;
        debug_assert_eq!(slot % 2, 0);
        out[GLOBAL_COLUMN_BASES[T_JUMP] + j] = Some(Placement {
            offset: slot * UNIT,
            variables: 13,
        });
    }

    // Outside QKECCAK: blocks [512 .. 2048)
    // MEM: 4 cols of size `2^log_mem <= 2^19` inside [512 .. 1024), spaced by 128 * UNIT (`2^19`)
    for m in 0..4 {
        out[MEMORY_0 + m] = Some(Placement {
            offset: (512 + m * 128) * UNIT,
            variables: log_mem,
        });
    }

    // [1024 .. 1536): 15 cols of T_DEREF (`2^17` = 32*UNIT each) + T_ARITH col 1 (`32*UNIT`)
    let mut cursor = 1024 * UNIT;
    for d in 0..DEREF_WIDTH {
        out[GLOBAL_COLUMN_BASES[T_DEREF] + d] = Some(Placement {
            offset: cursor,
            variables: 17,
        });
        cursor += 1 << 17;
    }
    out[GLOBAL_COLUMN_BASES[T_ARITH] + 1] = Some(Placement {
        offset: cursor,
        variables: 17,
    });
    cursor += 1 << 17;
    assert_eq!(cursor, 1536 * UNIT);

    // [1536 .. 1984): remaining 14 cols of T_ARITH (`2^17`)
    for a in 2..ARITH_WIDTH {
        out[GLOBAL_COLUMN_BASES[T_ARITH] + a] = Some(Placement {
            offset: cursor,
            variables: 17,
        });
        cursor += 1 << 17;
    }
    assert_eq!(cursor, 1984 * UNIT);

    // [1984 .. 2048): 8 cols of T_SET (`2^15`)
    for s in 0..SET_WIDTH {
        out[GLOBAL_COLUMN_BASES[T_SET] + s] = Some(Placement {
            offset: cursor,
            variables: 15,
        });
        cursor += 1 << 15;
    }
    assert_eq!(cursor, 2048 * UNIT);

    out
}

/// Degree `<= 3` multivariate polynomial over local table columns (`E`-valued coefficients).
#[derive(Clone, Debug, Default)]
pub struct Form {
    /// Sorted monomial of up to 3 column indices -> coefficient.
    pub terms: BTreeMap<Vec<usize>, F192>,
}

impl Form {
    pub fn constant(c: F192) -> Self {
        let mut f = Self::default();
        if c != F192::ZERO {
            f.terms.insert(Vec::new(), c);
        }
        f
    }

    pub fn col(idx: usize, c: F192) -> Self {
        let mut f = Self::default();
        if c != F192::ZERO {
            f.terms.insert(vec![idx], c);
        }
        f
    }

    pub fn prod2(a: usize, b: usize, c: F192) -> Self {
        let mut f = Self::default();
        if c != F192::ZERO {
            f.terms.insert(vec![a.min(b), a.max(b)], c);
        }
        f
    }

    pub fn add_scaled(&mut self, other: &Form, w: F192) {
        if w == F192::ZERO {
            return;
        }
        for (m, &c) in &other.terms {
            let v = self.terms.entry(m.clone()).or_default();
            *v += w * c;
            if *v == F192::ZERO {
                self.terms.remove(m);
            }
        }
    }

    pub fn mul_form(&self, other: &Form) -> Form {
        let mut out = Form::default();
        for (m1, &c1) in &self.terms {
            for (m2, &c2) in &other.terms {
                let mut m = Vec::with_capacity(m1.len() + m2.len());
                m.extend_from_slice(m1);
                m.extend_from_slice(m2);
                m.sort_unstable();
                assert!(m.len() <= 3, "Stage 1 bus/table forms must stay degree <= 3 (got {})", m.len());
                let c = c1 * c2;
                let v = out.terms.entry(m).or_default();
                *v += c;
            }
        }
        out.terms.retain(|_, v| *v != F192::ZERO);
        out
    }

    pub fn evaluate_f64(&self, row: &[F64]) -> F192 {
        let mut acc = F192::ZERO;
        for (m, &c) in &self.terms {
            let mut prod = F64::ONE;
            for &idx in m {
                prod *= row[idx];
            }
            acc += c.mul_base(prod);
        }
        acc
    }

    pub fn evaluate_e(&self, vals: &[F192], ctr: &mut crate::field_ops::OpCounter) -> F192 {
        let mut acc = F192::ZERO;
        for (m, &c) in &self.terms {
            let mut prod = c;
            for &idx in m {
                prod = ctr.mul_ee(prod, vals[idx]);
            }
            acc += prod;
        }
        acc
    }
}

/// Symbolic coordinate of a bus tuple (over global or local column indices).
#[derive(Clone, Debug)]
pub enum Coord {
    Const(F64),
    Col(usize),
    GCol(usize, u32),
    Prod(usize, usize, u32),
    Index,
    Public(usize),
    Sum(Vec<Coord>),
    /// Degree-3 term `g^k * a * b * c` (used by `T_ARITH` `is_mul * va * vb`).
    Prod3(usize, usize, usize, u32),
}

impl Coord {
    pub fn offset(&self, base: usize) -> Self {
        match self {
            Self::Col(i) => Self::Col(base + i),
            Self::GCol(i, k) => Self::GCol(base + i, *k),
            Self::Prod(i, j, k) => Self::Prod(base + i, base + j, *k),
            Self::Prod3(i, j, l, k) => Self::Prod3(base + i, base + j, base + l, *k),
            Self::Sum(cs) => Self::Sum(cs.iter().map(|c| c.offset(base)).collect()),
            other => other.clone(),
        }
    }

    pub fn to_form(&self) -> Form {
        match self {
            Self::Const(v) => Form::constant(F192::from(*v)),
            Self::Col(i) => Form::col(*i, F192::ONE),
            Self::GCol(i, k) => Form::col(*i, gpow(*k as u64)),
            Self::Prod(i, j, k) => Form::prod2(*i, *j, gpow(*k as u64)),
            Self::Prod3(i, j, l, k) => {
                let mut m = vec![*i, *j, *l];
                m.sort_unstable();
                let mut f = Form::default();
                f.terms.insert(m, gpow(*k as u64));
                f
            }
            Self::Sum(cs) => {
                let mut out = Form::default();
                for c in cs {
                    out.add_scaled(&c.to_form(), F192::ONE);
                }
                out
            }
            Self::Index | Self::Public(_) => unreachable!("virtual coord cannot convert to table Form"),
        }
    }
}

/// A bus leaf block: either a single tuple `beta + sum_s w[s] t[s]` or a paired product
/// `(beta + sum_s w[s] t1[s]) * (beta + sum_s w[s] t2[s])` (saving 1 leaf block per row!).
#[derive(Clone, Debug)]
pub struct BusBlock {
    pub log_rows: usize,
    pub rows: usize,
    pub owner: Option<usize>,
    pub tuples: Vec<Vec<Coord>>, // 1 tuple (single) or 2 tuples (paired)
}

impl BusBlock {
    pub fn framework(log_rows: usize, coords: Vec<Coord>) -> Self {
        Self {
            log_rows,
            rows: 1 << log_rows,
            owner: None,
            tuples: vec![coords],
        }
    }

    pub fn build_form(&self, weights: &[F192], beta: F192) -> Form {
        let one_tuple = |coords: &[Coord]| {
            let mut f = Form::constant(beta);
            for (slot, c) in coords.iter().enumerate() {
                f.add_scaled(&c.to_form(), weights[slot]);
            }
            f
        };
        if self.tuples.len() == 1 {
            one_tuple(&self.tuples[0])
        } else {
            debug_assert_eq!(self.tuples.len(), 2);
            one_tuple(&self.tuples[0]).mul_form(&one_tuple(&self.tuples[1]))
        }
    }
}

const TOWER_LANES: [&[(usize, usize)]; 3] = [
    &[(0, 0), (1, 2), (2, 1)],
    &[(0, 1), (1, 0), (1, 2), (2, 1), (2, 2)],
    &[(0, 2), (1, 1), (2, 0), (2, 2)],
];

struct FlushCollector {
    push: Vec<Vec<Vec<Coord>>>, // each entry has 1 or 2 tuples
    pull: Vec<Vec<Vec<Coord>>>,
}

impl FlushCollector {
    fn new() -> Self {
        Self {
            push: Vec::new(),
            pull: Vec::new(),
        }
    }

    fn single(&mut self, push: Vec<Coord>, pull: Vec<Coord>) {
        self.push.push(vec![push]);
        self.pull.push(vec![pull]);
    }

    fn paired(&mut self, push1: Vec<Coord>, push2: Vec<Coord>, pull1: Vec<Coord>, pull2: Vec<Coord>) {
        self.push.push(vec![push1, push2]);
        self.pull.push(vec![pull1, pull2]);
    }

    fn memory(&mut self, addr: Coord, count: usize, vals: [Coord; 3]) {
        let mut push = vec![Coord::Const(SEP_MEM), addr.clone(), Coord::GCol(count, 1)];
        let mut pull = vec![Coord::Const(SEP_MEM), addr, Coord::Col(count)];
        push.extend(vals.clone());
        pull.extend(vals);
        self.single(push, pull);
    }

    fn memory_if_any(&mut self, flags: &[usize], addr: Coord, count: usize, vals: [Coord; 3]) {
        let mut counter = vec![Coord::Col(count)];
        for &f in flags {
            counter.push(Coord::Prod(f, count, 1));
            counter.push(Coord::Prod(f, count, 0));
        }
        let mut push = vec![Coord::Const(SEP_MEM), addr.clone(), Coord::Sum(counter)];
        let mut pull = vec![Coord::Const(SEP_MEM), addr, Coord::Col(count)];
        push.extend(vals.clone());
        pull.extend(vals);
        self.single(push, pull);
    }
}

fn arith_flushes() -> FlushCollector {
    let mut fc = FlushCollector::new();
    // Pair (state, bc): state is deg 1, bc is deg 1 (`opcode = OP_XOR + is_mul * (OP_MUL + OP_XOR)`!)
    let opcode = Coord::Sum(vec![
        Coord::Const(OP_XOR),
        Coord::GCol(ARITH_IS_MUL, v_layout::OP_MUL as u32),
        Coord::GCol(ARITH_IS_MUL, v_layout::OP_XOR as u32),
    ]);
    let push_st = vec![Coord::Const(SEP_STATE), Coord::GCol(ARITH_PC, 1), Coord::Col(ARITH_FP)];
    let pull_st = vec![Coord::Const(SEP_STATE), Coord::Col(ARITH_PC), Coord::Col(ARITH_FP)];
    let bc_ops = [
        opcode,
        Coord::Col(ARITH_OA),
        Coord::Col(ARITH_OB),
        Coord::Col(ARITH_OC),
        Coord::Const(F64::ZERO),
        Coord::Const(F64::ZERO),
    ];
    let mut push_bc = vec![Coord::Const(SEP_BYTECODE), Coord::Col(ARITH_PC), Coord::GCol(ARITH_CNTBC, 1)];
    let mut pull_bc = vec![Coord::Const(SEP_BYTECODE), Coord::Col(ARITH_PC), Coord::Col(ARITH_CNTBC)];
    push_bc.extend(bc_ops.clone());
    pull_bc.extend(bc_ops);
    fc.paired(push_st, push_bc, pull_st, pull_bc);

    fc.memory(
        Coord::Prod(ARITH_FP, ARITH_OA, 0),
        ARITH_CNTA,
        [Coord::Col(ARITH_VA0), Coord::Col(ARITH_VA0 + 1), Coord::Col(ARITH_VA0 + 2)],
    );
    fc.memory(
        Coord::Prod(ARITH_FP, ARITH_OB, 0),
        ARITH_CNTB,
        [Coord::Col(ARITH_VB0), Coord::Col(ARITH_VB0 + 1), Coord::Col(ARITH_VB0 + 2)],
    );
    // vc[i] = (1 + is_mul) * (va[i] + vb[i]) + is_mul * mul_lane[i] (degree 3!)
    let vc: [Coord; 3] = std::array::from_fn(|i| {
        let mut terms = vec![
            Coord::Col(ARITH_VA0 + i),
            Coord::Col(ARITH_VB0 + i),
            Coord::Prod(ARITH_IS_MUL, ARITH_VA0 + i, 0),
            Coord::Prod(ARITH_IS_MUL, ARITH_VB0 + i, 0),
        ];
        for &(j, k) in TOWER_LANES[i] {
            terms.push(Coord::Prod3(ARITH_IS_MUL, ARITH_VA0 + j, ARITH_VB0 + k, 0));
        }
        Coord::Sum(terms)
    });
    fc.memory(Coord::Prod(ARITH_FP, ARITH_OC, 0), ARITH_CNTC, vc);
    fc
}

fn set_flushes() -> FlushCollector {
    let mut fc = FlushCollector::new();
    let push_st = vec![Coord::Const(SEP_STATE), Coord::GCol(SET_PC, 1), Coord::Col(SET_FP)];
    let pull_st = vec![Coord::Const(SEP_STATE), Coord::Col(SET_PC), Coord::Col(SET_FP)];
    let bc_ops = [
        Coord::Const(OP_SET),
        Coord::Col(SET_O),
        Coord::Col(SET_K0),
        Coord::Col(SET_K0 + 1),
        Coord::Col(SET_K0 + 2),
        Coord::Const(F64::ZERO),
    ];
    let mut push_bc = vec![Coord::Const(SEP_BYTECODE), Coord::Col(SET_PC), Coord::GCol(SET_CNTBC, 1)];
    let mut pull_bc = vec![Coord::Const(SEP_BYTECODE), Coord::Col(SET_PC), Coord::Col(SET_CNTBC)];
    push_bc.extend(bc_ops.clone());
    pull_bc.extend(bc_ops);
    fc.paired(push_st, push_bc, pull_st, pull_bc);

    fc.memory(
        Coord::Prod(SET_FP, SET_O, 0),
        SET_CNT,
        [Coord::Col(SET_K0), Coord::Col(SET_K0 + 1), Coord::Col(SET_K0 + 2)],
    );
    fc
}

fn deref_flushes() -> FlushCollector {
    let mut fc = FlushCollector::new();
    let push_st = vec![Coord::Const(SEP_STATE), Coord::GCol(DEREF_PC, 1), Coord::Col(DEREF_FP)];
    let pull_st = vec![Coord::Const(SEP_STATE), Coord::Col(DEREF_PC), Coord::Col(DEREF_FP)];
    let bc_ops = [
        Coord::Const(OP_DEREF),
        Coord::Col(DEREF_O1),
        Coord::Col(DEREF_O2),
        Coord::Col(DEREF_O3),
        Coord::Col(DEREF_FPC),
        Coord::Col(DEREF_FFP),
    ];
    let mut push_bc = vec![Coord::Const(SEP_BYTECODE), Coord::Col(DEREF_PC), Coord::GCol(DEREF_CNT_BC, 1)];
    let mut pull_bc = vec![Coord::Const(SEP_BYTECODE), Coord::Col(DEREF_PC), Coord::Col(DEREF_CNT_BC)];
    push_bc.extend(bc_ops.clone());
    pull_bc.extend(bc_ops);
    fc.paired(push_st, push_bc, pull_st, pull_bc);

    fc.memory(
        Coord::Prod(DEREF_FP, DEREF_O1, 0),
        DEREF_CNT_PTR,
        [Coord::Col(DEREF_PTR), Coord::Const(F64::ZERO), Coord::Const(F64::ZERO)],
    );
    let gated = |lane: usize| {
        vec![
            Coord::Col(lane),
            Coord::Prod(DEREF_FPC, lane, 0),
            Coord::Prod(DEREF_FFP, lane, 0),
        ]
    };
    let mut lane0 = gated(DEREF_V3_0);
    lane0.push(Coord::Prod(DEREF_FPC, DEREF_PC, 2));
    lane0.push(Coord::Prod(DEREF_FFP, DEREF_FP, 0));
    fc.memory(
        Coord::Prod(DEREF_PTR, DEREF_O2, 0),
        DEREF_CNT_TARGET,
        [
            Coord::Sum(lane0),
            Coord::Sum(gated(DEREF_V3_0 + 1)),
            Coord::Sum(gated(DEREF_V3_0 + 2)),
        ],
    );
    fc.memory(
        Coord::Prod(DEREF_FP, DEREF_O3, 0),
        DEREF_CNT_LOCAL,
        [Coord::Col(DEREF_V3_0), Coord::Col(DEREF_V3_0 + 1), Coord::Col(DEREF_V3_0 + 2)],
    );
    fc
}

fn jump_flushes() -> FlushCollector {
    let mut fc = FlushCollector::new();
    // Pair (state, bc): state is deg 2 (`b*dest`), bc is deg 1 (`cnt_bc`) -> paired is deg 3!
    let npc = Coord::Sum(vec![
        Coord::Prod(JUMP_B, JUMP_DEST, 0),
        Coord::Prod(JUMP_B, JUMP_PC, 1),
        Coord::GCol(JUMP_PC, 1),
    ]);
    let nfp = Coord::Sum(vec![
        Coord::Prod(JUMP_B, JUMP_FRAME, 0),
        Coord::Prod(JUMP_B, JUMP_FP, 0),
        Coord::Col(JUMP_FP),
    ]);
    let push_st = vec![Coord::Const(SEP_STATE), npc, nfp];
    let pull_st = vec![Coord::Const(SEP_STATE), Coord::Col(JUMP_PC), Coord::Col(JUMP_FP)];
    let bc_ops = [
        Coord::Const(OP_JUMP),
        Coord::Col(JUMP_OC),
        Coord::Col(JUMP_OD),
        Coord::Col(JUMP_OF),
        Coord::Const(F64::ZERO),
        Coord::Const(F64::ZERO),
    ];
    let mut push_bc = vec![Coord::Const(SEP_BYTECODE), Coord::Col(JUMP_PC), Coord::GCol(JUMP_CNTBC, 1)];
    let mut pull_bc = vec![Coord::Const(SEP_BYTECODE), Coord::Col(JUMP_PC), Coord::Col(JUMP_CNTBC)];
    push_bc.extend(bc_ops.clone());
    pull_bc.extend(bc_ops);
    fc.paired(push_st, push_bc, pull_st, pull_bc);

    fc.memory(
        Coord::Prod(JUMP_FP, JUMP_OC, 0),
        JUMP_CNTC,
        [Coord::Col(JUMP_COND), Coord::Const(F64::ZERO), Coord::Const(F64::ZERO)],
    );
    fc.memory(
        Coord::Prod(JUMP_FP, JUMP_OD, 0),
        JUMP_CNTD,
        [Coord::Col(JUMP_DEST), Coord::Const(F64::ZERO), Coord::Const(F64::ZERO)],
    );
    fc.memory(
        Coord::Prod(JUMP_FP, JUMP_OF, 0),
        JUMP_CNTF,
        [Coord::Col(JUMP_FRAME), Coord::Const(F64::ZERO), Coord::Const(F64::ZERO)],
    );
    fc
}

fn keccak_flushes() -> FlushCollector {
    use verifier::keccak::window_word;
    use verifier::layout as vl;

    let mut fc = FlushCollector::new();
    let flag = |k: usize| KECCAK_INW + k;
    let [in_odd, out_odd, out_two, out_all, val] = [
        vl::KECCAK_FLAG_IN_ODD,
        vl::KECCAK_FLAG_OUT_ODD,
        vl::KECCAK_FLAG_OUT_TWO,
        vl::KECCAK_FLAG_OUT_ALL,
        vl::KECCAK_FLAG_VAL,
    ]
    .map(flag);
    let place: [usize; 8] = std::array::from_fn(|c| flag(vl::KECCAK_FLAG_PLACE + c));
    let input = |lane: usize| KECCAK_IN + lane;
    let out = |w: usize| KECCAK_OUT + w;

    let push_st = vec![Coord::Const(SEP_STATE), Coord::GCol(KECCAK_PC, 1), Coord::Col(KECCAK_FP)];
    let pull_st = vec![Coord::Const(SEP_STATE), Coord::Col(KECCAK_PC), Coord::Col(KECCAK_FP)];
    let mut bc_ops = vec![Coord::Const(OP_KECCAK)];
    for i in 0..4 {
        bc_ops.push(Coord::Col(KECCAK_OM0 + i));
    }
    bc_ops.push(Coord::Col(KECCAK_OTAIL));
    bc_ops.push(Coord::Col(KECCAK_OB8));
    bc_ops.push(Coord::Col(KECCAK_OCAP));
    bc_ops.push(Coord::Col(KECCAK_OOUT));
    bc_ops.push(Coord::Col(KECCAK_OX0));
    bc_ops.push(Coord::Col(KECCAK_OX0 + 1));
    bc_ops.push(Coord::Col(KECCAK_FLAG_COL));
    let mut push_bc = vec![Coord::Const(SEP_BYTECODE), Coord::Col(KECCAK_PC), Coord::GCol(KECCAK_CNT_BC, 1)];
    let mut pull_bc = vec![Coord::Const(SEP_BYTECODE), Coord::Col(KECCAK_PC), Coord::Col(KECCAK_CNT_BC)];
    push_bc.extend(bc_ops.clone());
    pull_bc.extend(bc_ops);
    fc.paired(push_st, push_bc, pull_st, pull_bc);

    let layout_limb = |even: Option<usize>, odd: Option<usize>, flag_col: usize, missing: Option<usize>| -> Coord {
        let (a, b) = (even.or(missing), odd.or(missing));
        if a == b {
            return a.map_or(Coord::Const(F64::ZERO), Coord::Col);
        }
        let mut terms = Vec::new();
        if let Some(a) = a {
            terms.push(Coord::Col(a));
            terms.push(Coord::Prod(flag_col, a, 0));
        }
        if let Some(b) = b {
            terms.push(Coord::Prod(flag_col, b, 0));
        }
        Coord::Sum(terms)
    };

    let (even, odd) = (vl::keccak_cell_lanes(false), vl::keccak_cell_lanes(true));
    for cell in 0..vl::KECCAK_STATE_CELLS {
        let addr = match cell {
            0..4 => Coord::Prod(KECCAK_FP, KECCAK_OM0 + cell, 0),
            4..8 => Coord::Prod(KECCAK_FP, KECCAK_OTAIL, (cell - 4) as u32),
            8 => Coord::Prod(KECCAK_FP, KECCAK_OB8, 0),
            _ => Coord::Prod(KECCAK_FP, KECCAK_OCAP, (cell - 9) as u32),
        };
        let limb = |e: Option<usize>, o: Option<usize>, high: bool| {
            let base = layout_limb(e.map(input), o.map(input), in_odd, Some(KECCAK_FILL_COL));
            if let Some(local_t) = vl::keccak_limb_terms(cell, high) {
                let adj = if local_t >= vl::KECCAK_INW {
                    KECCAK_INW + (local_t - vl::KECCAK_INW)
                } else {
                    KECCAK_IN + (local_t - vl::KECCAK_IN)
                };
                Coord::Sum(vec![base, Coord::Prod(val, adj, 0)])
            } else {
                base
            }
        };
        fc.memory(
            addr,
            KECCAK_CNT + cell,
            [
                limb(even[cell].0, odd[cell].0, false),
                limb(even[cell].1, odd[cell].1, true),
                Coord::Const(F64::ZERO),
            ],
        );
    }
    for k in 0..vl::KECCAK_SLOT_CELLS {
        let limbs = vl::keccak_slot_limbs(k).map(|opt| {
            opt.map_or(Coord::Const(F64::ZERO), |local_t| {
                let adj = if local_t >= vl::KECCAK_INW {
                    KECCAK_INW + (local_t - vl::KECCAK_INW)
                } else {
                    KECCAK_IN + (local_t - vl::KECCAK_IN)
                };
                Coord::Prod(val, adj, 0)
            })
        });
        let addr = Coord::Prod(KECCAK_FP, KECCAK_OX0 + k / 2, (k % 2) as u32);
        fc.memory(addr, KECCAK_CNT + vl::KECCAK_STATE_CELLS + k, [limbs[0].clone(), limbs[1].clone(), Coord::Const(F64::ZERO)]);
    }

    let placed = |base: Coord, k: usize| {
        let mut terms = vec![base];
        for (c, &f) in place.iter().enumerate() {
            terms.push(Coord::Prod(f, out(k), 0));
            for col in vl::keccak_place_limb(c, k) {
                let adj = if col == vl::KECCAK_FILL0_COL {
                    KECCAK_FILL0_COL
                } else if col == vl::KECCAK_FILL1_COL {
                    KECCAK_FILL1_COL
                } else if col >= vl::KECCAK_INW {
                    KECCAK_INW + (col - vl::KECCAK_INW)
                } else {
                    KECCAK_OUT + (col - vl::KECCAK_OUT)
                };
                terms.push(Coord::Prod(f, adj, 0));
            }
        }
        Coord::Sum(terms)
    };

    let base_cnt = KECCAK_CNT + vl::KECCAK_READ_CELLS;
    for cell in 0..vl::KECCAK_STATE_CELLS {
        let lo = layout_limb(even[cell].0.map(out), odd[cell].0.map(out), out_odd, None);
        let hi = layout_limb(even[cell].1.map(out), odd[cell].1.map(out), out_odd, None);
        let addr = Coord::Prod(KECCAK_FP, KECCAK_OOUT, cell as u32);
        match cell {
            0 => fc.memory(addr, base_cnt + cell, [placed(lo, 0), placed(hi, 1), Coord::Const(F64::ZERO)]),
            1 => fc.memory_if_any(
                &[out_two, out_all],
                addr,
                base_cnt + cell,
                [placed(lo, 2), placed(hi, 3), Coord::Const(F64::ZERO)],
            ),
            _ => fc.memory_if_any(&[out_all], addr, base_cnt + cell, [lo, hi, Coord::Const(F64::ZERO)]),
        }
    }
    let _ = window_word; // suppress unused warning if any
    fc
}

pub fn table_flushes(t: usize) -> (Vec<Vec<Vec<Coord>>>, Vec<Vec<Vec<Coord>>>, Vec<usize>) {
    match t {
        T_ARITH => {
            let fc = arith_flushes();
            (fc.push, fc.pull, vec![ARITH_CNTA, ARITH_CNTB, ARITH_CNTC, ARITH_CNTBC])
        }
        T_SET => {
            let fc = set_flushes();
            (fc.push, fc.pull, vec![SET_CNT, SET_CNTBC])
        }
        T_DEREF => {
            let fc = deref_flushes();
            (fc.push, fc.pull, vec![DEREF_CNT_PTR, DEREF_CNT_TARGET, DEREF_CNT_LOCAL, DEREF_CNT_BC])
        }
        T_JUMP => {
            let fc = jump_flushes();
            (fc.push, fc.pull, vec![JUMP_CNTC, JUMP_CNTD, JUMP_CNTF, JUMP_CNTBC])
        }
        T_KECCAK => {
            let fc = keccak_flushes();
            let mut cnts: Vec<usize> = (KECCAK_CNT..KECCAK_CNT + KECCAK_COUNTS).collect();
            cnts.push(KECCAK_CNT_BC);
            (fc.push, fc.pull, cnts)
        }
        _ => unreachable!(),
    }
}

pub fn table_padding(t: usize) -> Vec<F64> {
    let mut pad = vec![F64::ZERO; TABLE_WIDTHS[t]];
    if t == T_KECCAK {
        let mut st = [0u64; 25];
        keccak256::keccak_f(&mut st);
        for (slot, word) in pad[KECCAK_OUT..KECCAK_INW]
            .iter_mut()
            .zip(verifier::keccak::output_words(&st))
        {
            *slot = F64(word);
        }
    }
    pad
}

/// Number of degree `<= 2` identity constraints per table (`T_ARITH: 1`, `T_JUMP: 2`, others `0`).
pub fn n_table_constraints(t: usize) -> usize {
    match t {
        T_ARITH => 1,
        T_JUMP => 2,
        _ => 0,
    }
}

pub fn table_constraint_form(t: usize, xi_pows: &[F192]) -> Form {
    match t {
        T_ARITH => {
            // is_mul * (is_mul + 1) == 0
            let mut f = Form::prod2(ARITH_IS_MUL, ARITH_IS_MUL, xi_pows[0]);
            f.add_scaled(&Form::col(ARITH_IS_MUL, F192::ONE), xi_pows[0]);
            f
        }
        T_JUMP => {
            // b + cond * w == 0, cond * (b + 1) == 0
            let mut f = Form::col(JUMP_B, xi_pows[0]);
            f.add_scaled(&Form::prod2(JUMP_COND, JUMP_W, F192::ONE), xi_pows[0]);
            f.add_scaled(&Form::prod2(JUMP_COND, JUMP_B, F192::ONE), xi_pows[1]);
            f.add_scaled(&Form::col(JUMP_COND, F192::ONE), xi_pows[1]);
            f
        }
        _ => Form::default(),
    }
}

pub fn table_constraints_eval(t: usize, vals: &[F192], ctr: &mut crate::field_ops::OpCounter) -> Vec<F192> {
    match t {
        T_ARITH => {
            let m = vals[ARITH_IS_MUL];
            vec![ctr.mul_ee(m, m + F192::ONE)]
        }
        T_JUMP => {
            let cond = vals[JUMP_COND];
            let w = vals[JUMP_W];
            let b = vals[JUMP_B];
            vec![b + ctr.mul_ee(cond, w), ctr.mul_ee(cond, b + F192::ONE)]
        }
        _ => Vec::new(),
    }
}

/// Stacked offset helper (largest-first at aligned power-of-two offsets).
pub fn stack_offsets(kappas: &[usize]) -> (Vec<usize>, usize) {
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

pub struct BusLayout {
    pub depth: usize,
    pub framework: Vec<(usize, usize)>, // (offset, log_rows)
    pub tables: Vec<(usize, usize)>,
}

pub fn build_bus_layout(blocks: &[BusBlock]) -> BusLayout {
    let sizes: Vec<usize> = blocks.iter().map(|b| b.log_rows).collect();
    let (offsets, depth) = stack_offsets(&sizes);
    let fw: Vec<(usize, usize)> = offsets[..3.min(blocks.len())]
        .iter()
        .copied()
        .zip(blocks.iter().take(3).map(|b| b.log_rows))
        .collect();
    let tb: Vec<(usize, usize)> = offsets[3.min(blocks.len())..]
        .iter()
        .copied()
        .zip(blocks.iter().skip(3).map(|b| b.log_rows))
        .collect();
    BusLayout {
        depth,
        framework: fw,
        tables: tb,
    }
}

pub struct Stage1Layout {
    pub log_mem: usize,
    pub log_bc: usize,
    pub rows: [usize; N_TABLES],
    pub taus: [usize; N_TABLES],
    pub placements: Vec<Option<Placement>>,
    /// First 3 entries of `push` and `pull` are the framework blocks (`state`, `mem`, `bc`); the rest are table blocks (`owner = Some(t)`).
    pub push: Vec<BusBlock>,
    pub pull: Vec<BusBlock>,
    pub count: Vec<BusBlock>,
    pub gkr_depth: usize,
}

impl Stage1Layout {
    pub fn new(log_mem: usize, log_bc: usize, rows: [usize; N_TABLES]) -> Self {
        let taus = TABLE_TAUS;
        for t in 0..N_TABLES {
            assert!(rows[t] <= (1usize << taus[t]), "table {t} overflow: {} > 2^{}", rows[t], taus[t]);
        }
        let placements = main_placements(log_mem, log_bc);
        let one = F64::ONE;

        let mut push = Vec::new();
        let mut pull = Vec::new();
        let mut count = Vec::new();

        // Framework boundaries (first 3 blocks: state, memory, bytecode)
        let final_pc_f64 = F64::G.pow(((1usize << log_bc) - 1) as u128);
        push.push(BusBlock::framework(
            0,
            vec![Coord::Const(SEP_STATE), Coord::Const(one), Coord::Const(one)],
        ));
        pull.push(BusBlock::framework(
            0,
            vec![Coord::Const(SEP_STATE), Coord::Const(final_pc_f64), Coord::Const(one)],
        ));

        push.push(BusBlock::framework(
            log_mem,
            vec![
                Coord::Const(SEP_MEM),
                Coord::Index,
                Coord::Const(one),
                Coord::Col(MEMORY_0),
                Coord::Col(MEMORY_1),
                Coord::Col(MEMORY_2),
            ],
        ));
        pull.push(BusBlock::framework(
            log_mem,
            vec![
                Coord::Const(SEP_MEM),
                Coord::Index,
                Coord::Col(MEMORY_FINAL_COUNTERS),
                Coord::Col(MEMORY_0),
                Coord::Col(MEMORY_1),
                Coord::Col(MEMORY_2),
            ],
        ));

        let bc_block = |cnt: Coord| {
            let mut coords = vec![Coord::Const(SEP_BYTECODE), Coord::Index, cnt];
            coords.extend((3..1 << BUS_BITS).map(Coord::Public));
            BusBlock::framework(log_bc, coords)
        };
        push.push(bc_block(Coord::Const(one)));
        pull.push(bc_block(Coord::Col(BYTECODE_FINAL_COUNTERS)));

        for t in 0..N_TABLES {
            let (ps_t, pl_t, cnts) = table_flushes(t);
            let base = GLOBAL_COLUMN_BASES[t];
            let mk_block = |tuples: Vec<Vec<Coord>>| BusBlock {
                log_rows: taus[t],
                rows: rows[t],
                owner: Some(t),
                tuples: tuples
                    .into_iter()
                    .map(|cs| cs.into_iter().map(|c| c.offset(base)).collect())
                    .collect(),
            };
            push.extend(ps_t.into_iter().map(&mk_block));
            pull.extend(pl_t.into_iter().map(&mk_block));
            for c in cnts {
                count.push(BusBlock {
                    log_rows: taus[t],
                    rows: rows[t],
                    owner: Some(t),
                    tuples: vec![vec![Coord::Col(base + c)]],
                });
            }
        }

        let p_lay = build_bus_layout(&push);
        let q_lay = build_bus_layout(&pull);
        let c_lay = build_bus_layout(&count);
        let gkr_depth = p_lay.depth.max(q_lay.depth).max(c_lay.depth);
        assert!(
            gkr_depth <= 21,
            "expected GP-GKR depth <= 21, got {gkr_depth} (p={}, q={}, c={}, n_push={}, n_cnt={})",
            p_lay.depth,
            q_lay.depth,
            c_lay.depth,
            push.len(),
            count.len()
        );

        Self {
            log_mem,
            log_bc,
            rows,
            taus,
            placements,
            push,
            pull,
            count,
            gkr_depth,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placements_disjoint_and_fit_main() {
        let p = main_placements(19, 18);
        let mut used = vec![false; MAIN_LEN];
        for (col_id, slot) in p.iter().enumerate() {
            if let Some(kc) = keccak_column(col_id) {
                assert!(slot.is_none(), "keccak col {col_id} ({kc:?}) shouldn't have standalone placement");
                continue;
            }
            let pl = slot.expect("placed");
            assert_eq!(pl.offset % (1 << pl.variables), 0, "col {col_id} misaligned");
            assert!(pl.offset + (1 << pl.variables) <= MAIN_LEN, "col {col_id} overflow");
            // Check disjointness except QKECCAK vs cols packed inside QKECCAK!
            if col_id != QKECCAK {
                for i in pl.offset..pl.offset + (1 << pl.variables) {
                    assert!(!used[i], "overlap at word {i} for col {col_id}");
                    used[i] = true;
                }
            }
        }
        // Also check KECCAK state slots [0..300] and KECCAK committed cols don't overlap used[]!
        for lane in 0..25 {
            for seg in 0..KECCAK_SEGMENTS {
                let s = qkeccak_state_slot(lane, seg);
                for i in (s << 12)..((s + 1) << 12) {
                    assert!(!used[i], "keccak state slot {s} overlaps");
                    used[i] = true;
                }
            }
        }
        for c in 0..KECCAK_WIDTH {
            if let Ok(s) = keccak_committed_slot(c) {
                for i in (s << 12)..((s + 1) << 12) {
                    assert!(!used[i], "keccak col {c} slot {s} overlaps");
                    used[i] = true;
                }
            }
        }
    }

    #[test]
    fn bus_depth_is_21() {
        let l = Stage1Layout::new(19, 18, [127473, 18074, 81801, 7617, 4057]);
        assert_eq!(l.gkr_depth, 21);
    }
}
