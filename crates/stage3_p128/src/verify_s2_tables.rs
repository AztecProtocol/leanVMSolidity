//! Straight-line `GateBuilder` widgets for Stage 2 AIR table constraints,
//! `TableSumcheck` evaluation, and `VerifierEvalAcc` over `P128`.

use std::collections::HashMap;

use p128_whir::field::P128;
use stage2_p128::keccak_gkr::{
    INST_VARS, KECCAK_SEGMENTS, PERM_VARS, Z_VARS,
};
use stage2_p128::layout::{
    AUX_VARS, BUS1_TAG_F64_MUL, BUS1_TAG_F64_SQ, BUS1_TAG_F192_MUL, BUS1_TAG_F192_MUL_EK,
    BUS1_TAG_F192_SQ, BUS1_TAG_PUB_IO, BUS1_TAG_SHIFT64, BUS1_TAG_U64_OP, BUS1_TAG_XOR64,
    FIXED_OFF_CLMUL8, FIXED_OFF_RED_STEP, FIXED_OFF_RED_TOP, FIXED_OFF_ROM, FIXED_OFF_SHIFT,
    FIXED_OFF_SQ, FIXED_OFF_XOR8, FIXED_VARS, LOGUP_DEPTH, MAIN_VARS,
    MAX_TABLE_TAU, SEP_BUS1, SEP_CLMUL8, SEP_CLMUL64, SEP_F64_REDUCE, SEP_FIXED_SQ,
    SEP_KECCAK_IO, SEP_KECCAK_U16, SEP_MEM, SEP_MEM_OP, SEP_RED_STEP, SEP_RED_TOP, SEP_ROM,
    SEP_SHIFT_CONST, SEP_XOR8, TableId, U64_OP_ADD, U64_OP_ASSERT_LE, U64_OP_CMPLT,
    U64_OP_RANGE, U64_OP_SUB, VmS2Layout,
};
use stage2_p128::clmul_tables::{KECCAK_IO_CHUNKS, build_keccak_slot_map};

use crate::circuit::{GateBuilder, Wire};
use crate::sumcheck_util::INV_FACTS;

const INV_6_P128: P128 = P128::from_u64(6).inv();
const INV_2_P128: P128 = P128::from_u64(2).inv();

const fn compute_inv_den_7() -> [P128; 7] {
    let mut out = [P128::ONE; 7];
    let mut j = 0usize;
    while j < 7 {
        let mut prod = P128::ONE;
        let mut k = 0usize;
        while k < 7 {
            if k != j {
                let d = P128::from_u64(j as u64).sub_p128(P128::from_u64(k as u64));
                prod = prod.mul_p128(d);
            }
            k += 1;
        }
        out[j] = prod.inv();
        j += 1;
    }
    out
}

const INV_DEN_7: [P128; 7] = compute_inv_den_7();

const BUS1_TAGS_3X8: [u64; 24] = [
    BUS1_TAG_U64_OP,
    BUS1_TAG_U64_OP,
    BUS1_TAG_U64_OP,
    BUS1_TAG_U64_OP,
    BUS1_TAG_F64_SQ,
    BUS1_TAG_U64_OP,
    BUS1_TAG_U64_OP,
    BUS1_TAG_SHIFT64,
    BUS1_TAG_SHIFT64,
    BUS1_TAG_PUB_IO,
    BUS1_TAG_XOR64,
    BUS1_TAG_XOR64,
    BUS1_TAG_F192_MUL,
    BUS1_TAG_F192_MUL_EK,
    BUS1_TAG_F192_SQ,
    BUS1_TAG_F64_MUL,
    0,
    0,
    0,
    0,
    0,
    BUS1_TAG_XOR64,
    BUS1_TAG_U64_OP,
    0,
];

const KEC_CONSTR_COLS: [usize; 9] = [4, 5, 6, 7, 8, 9, 10, 11, 42];
const MEMLOG_CONSTR_COLS_13: [usize; 13] = [0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
const U64OP_CONSTR_COLS: [usize; 19] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
];
const SHIFT64_CONSTR_COLS_48: [usize; 48] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 51, 52, 53, 54, 55, 56, 57,
];
const VM_STATE_COLS: [usize; 21] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 40,
];
const VM_N_CUR_COLS: usize = 44;
const VM_N_SC_COLS: usize = VM_N_CUR_COLS + VM_STATE_COLS.len();

#[inline]
pub fn lin_sum(gb: &mut GateBuilder, raw_terms: &[(P128, Wire)], constant: P128) -> Wire {
    let mut terms: Vec<(P128, Wire)> = Vec::with_capacity(raw_terms.len());
    for &(c, w) in raw_terms {
        if c.is_zero() || w == gb.zero {
            continue;
        }
        if let Some(pos) = terms.iter().position(|x| x.1 == w) {
            terms[pos].0 += c;
        } else {
            terms.push((c, w));
        }
    }
    terms.retain(|x| !x.0.is_zero());

    if terms.is_empty() {
        return gb.constant(constant);
    }
    if terms.len() == 1 {
        let (c, w) = terms[0];
        if c == P128::ONE && constant.is_zero() {
            return w;
        }
        return gb.affine(c, w, constant);
    }
    // Group terms by identical coefficient `c` so repeated coefficients use `gb.add` (`T_SIMPLE_GATES`)!
    let mut groups: Vec<(P128, Vec<Wire>)> = Vec::new();
    for &(c, w) in &terms {
        if let Some(pos) = groups.iter().position(|g| g.0 == c) {
            groups[pos].1.push(w);
        } else {
            groups.push((c, vec![w]));
        }
    }
    let mut reduced: Vec<(P128, Wire)> = Vec::with_capacity(groups.len());
    for (c, ws) in groups {
        let mut s = ws[0];
        for &w in &ws[1..] {
            s = gb.add(s, w);
        }
        reduced.push((c, s));
    }
    // Put `+1` first, `-1` second
    reduced.sort_by_key(|&(c, _)| {
        if c == P128::ONE {
            0u8
        } else if c == P128::NEG_ONE {
            1u8
        } else {
            2u8
        }
    });
    if reduced.len() == 1 {
        let (c, w) = reduced[0];
        if c == P128::ONE && constant.is_zero() {
            return w;
        }
        return gb.affine(c, w, constant);
    }
    let mut acc = gb.lin_comb2(reduced[0].0, reduced[0].1, reduced[1].0, reduced[1].1, constant);
    for &(c, w) in &reduced[2..] {
        acc = gb.lin_comb2(P128::ONE, acc, c, w, P128::ZERO);
    }
    acc
}

pub fn powers_gb(gb: &mut GateBuilder, base: Wire, n: usize) -> Vec<Wire> {
    let mut out = Vec::with_capacity(n);
    if n == 0 {
        return out;
    }
    out.push(gb.one);
    for i in 1..n {
        if i == 1 {
            out.push(base);
        } else {
            let prev = out[i - 1];
            out.push(gb.mul(prev, base));
        }
    }
    out
}

pub fn verify_sumcheck_step_gb(
    gb: &mut GateBuilder,
    sent: &[Wire],
    target: Wire,
    r: Wire,
) -> Wire {
    let d = sent.len();
    assert!(d >= 2);
    if d == 2 {
        // Degree-2 fast path: `8` gates instead of `11`.
        // `c2 = (s2 + 3*s0 - 2*target) / 2`, `c1 = target - 2*s0 - c2`, `acc = (c2*r + c1)*r + s0`.
        let s0 = sent[0];
        let s2 = sent[1];
        let c3_inv2 = P128::from_u64(3) * INV_2_P128;
        let c2 = lin_sum(
            gb,
            &[(INV_2_P128, s2), (c3_inv2, s0), (P128::NEG_ONE, target)],
            P128::ZERO,
        );
        let c1 = lin_sum(
            gb,
            &[
                (P128::ONE, target),
                (P128::ZERO - P128::TWO, s0),
                (P128::NEG_ONE, c2),
            ],
            P128::ZERO,
        );
        let c2r = gb.mul(c2, r);
        let p = gb.add(c2r, c1);
        let pr = gb.mul(p, r);
        return gb.add(pr, s0);
    }
    let s1 = gb.sub(target, sent[0]);
    let mut c = Vec::with_capacity(d + 1);
    c.push(sent[0]);
    c.push(s1);
    c.extend_from_slice(&sent[1..]);

    for k in 1..=d {
        for i in (k..=d).rev() {
            let next = gb.sub(c[i], c[i - 1]);
            c[i] = next;
        }
    }

    let mut acc = gb.affine(INV_FACTS[d], c[d], P128::ZERO);
    for k in (0..d).rev() {
        let rk = gb.affine(P128::ONE, r, P128::ZERO - P128::from_u64(k as u64));
        let prod = gb.mul(acc, rk);
        acc = gb.lin_comb2(P128::ONE, prod, INV_FACTS[k], c[k], P128::ZERO);
    }
    acc
}

pub fn eq_eval_gb(gb: &mut GateBuilder, a: &[Wire], b: &[Wire]) -> Wire {
    assert_eq!(a.len(), b.len());
    if a.is_empty() {
        return gb.one;
    }
    let mut acc = gb.eq_bit(a[0], b[0]);
    for i in 1..a.len() {
        let term = gb.eq_bit(a[i], b[i]);
        acc = gb.mul(acc, term);
    }
    acc
}

pub fn eval_eq_lsb_gb(gb: &mut GateBuilder, r: &[Wire], scale: Wire) -> Vec<Wire> {
    if r.is_empty() {
        return vec![scale];
    }
    let mut start_idx = 0usize;
    let mut cur = if scale == gb.one {
        start_idx = 1;
        let v0 = gb.sub(gb.one, r[0]);
        vec![v0, r[0]]
    } else {
        vec![scale]
    };
    for &rb in &r[start_idx..] {
        let mut next = Vec::with_capacity(cur.len() * 2);
        let mut hi_vec = Vec::with_capacity(cur.len());
        let mut lo_vec = Vec::with_capacity(cur.len());
        for &v in &cur {
            let v1 = gb.mul(v, rb);
            let v0 = gb.sub(v, v1);
            lo_vec.push(v0);
            hi_vec.push(v1);
        }
        next.extend_from_slice(&lo_vec);
        next.extend_from_slice(&hi_vec);
        cur = next;
    }
    cur
}

pub fn eval_shifted_eq_gb(gb: &mut GateBuilder, r_sc: &[Wire], r_eval: &[Wire]) -> Wire {
    let tau = r_sc.len();
    assert_eq!(tau, r_eval.len());
    if tau == 0 {
        return gb.zero;
    }
    let mut suffix = vec![gb.one; tau + 1];
    for j in (0..tau).rev() {
        let eqj = gb.eq_bit(r_sc[j], r_eval[j]);
        suffix[j] = gb.mul(suffix[j + 1], eqj);
    }
    let mut prefix = gb.one;
    let mut acc = gb.zero;
    let one = gb.one;
    for k in 0..tau {
        let om_sc = gb.sub(one, r_sc[k]);
        let om_ev = gb.sub(one, r_eval[k]);
        let step_a = gb.mul(om_sc, r_eval[k]);
        let step_b = gb.mul(prefix, suffix[k + 1]);
        let term = gb.mul(step_a, step_b);
        acc = gb.add(acc, term);
        if k + 1 < tau {
            let p_step = gb.mul(r_sc[k], om_ev);
            prefix = gb.mul(prefix, p_step);
        }
    }
    acc
}

/// Memoizing `eq_const_lsb(&r[start..end], idx)` widget so prefix products are shared across all segments!
pub struct MemoEqConstLsb {
    r: Vec<Wire>,
    om_r: Vec<Wire>,
    cache: HashMap<(usize, usize, usize), Wire>, // (start, len, idx) -> Wire
}

impl MemoEqConstLsb {
    pub fn new(gb: &mut GateBuilder, r: Vec<Wire>) -> Self {
        let om_r: Vec<Wire> = r.iter().map(|&x| gb.affine(P128::NEG_ONE, x, P128::ONE)).collect();
        Self {
            r,
            om_r,
            cache: HashMap::with_capacity(4096),
        }
    }

    pub fn get(&mut self, gb: &mut GateBuilder, start: usize, len: usize, idx: usize) -> Wire {
        if len == 0 {
            debug_assert_eq!(idx, 0);
            return gb.one;
        }
        if len == 1 {
            return if (idx & 1) == 1 {
                self.r[start]
            } else {
                self.om_r[start]
            };
        }
        let key = (start, len, idx);
        if let Some(&w) = self.cache.get(&key) {
            return w;
        }
        // Recurse splitting off the LSB so upper prefixes `(start+1, len-1, idx>>1)` are shared heavily!
        let hi = self.get(gb, start + 1, len - 1, idx >> 1);
        let lo = if (idx & 1) == 1 {
            self.r[start]
        } else {
            self.om_r[start]
        };
        let w = gb.mul(hi, lo);
        self.cache.insert(key, w);
        w
    }
}

fn sub_one_hot_gb(gb: &mut GateBuilder, sb: &[Wire; 3]) -> [Wire; 8] {
    let one = gb.one;
    let z0 = gb.sub(one, sb[0]);
    let z1 = gb.sub(one, sb[1]);
    let z2 = gb.sub(one, sb[2]);
    let s01_00 = gb.mul(z0, z1);
    let s01_10 = gb.mul(sb[0], z1);
    let s01_01 = gb.mul(z0, sb[1]);
    let s01_11 = gb.mul(sb[0], sb[1]);
    [
        gb.mul(s01_00, z2),
        gb.mul(s01_10, z2),
        gb.mul(s01_01, z2),
        gb.mul(s01_11, z2),
        gb.mul(s01_00, sb[2]),
        gb.mul(s01_10, sb[2]),
        gb.mul(s01_01, sb[2]),
        gb.mul(s01_11, sb[2]),
    ]
}

fn lagrange_r_reg_gb(gb: &mut GateBuilder, idx: Wire) -> [Wire; 6] {
    let mut d = [Wire(0); 7];
    for k in 0..7 {
        d[k] = if k == 0 {
            idx
        } else {
            gb.affine(P128::ONE, idx, P128::ZERO - P128::from_u64(k as u64))
        };
    }
    let mut pref = [gb.one; 8];
    for k in 0..7 {
        pref[k + 1] = gb.mul(pref[k], d[k]);
    }
    let mut suff = [gb.one; 8];
    for k in (0..7).rev() {
        suff[k] = gb.mul(suff[k + 1], d[k]);
    }
    let mut out = [Wire(0); 6];
    for j in 0..6 {
        let p = gb.mul(pref[j], suff[j + 1]);
        out[j] = gb.affine(INV_DEN_7[j], p, P128::ZERO);
    }
    out
}

fn lagrange_e_reg_gb(gb: &mut GateBuilder, idx: Wire) -> [Wire; 4] {
    let d0 = idx;
    let d1 = gb.affine(P128::ONE, idx, P128::NEG_ONE);
    let d2 = gb.affine(P128::ONE, idx, P128::ZERO - P128::TWO);
    let d3 = gb.affine(P128::ONE, idx, P128::ZERO - P128::from_u64(3));
    let d23 = gb.mul(d2, d3);
    let d01 = gb.mul(d0, d1);
    let neg_inv6 = P128::ZERO - INV_6_P128;
    let t0 = gb.mul(d1, d23);
    let t1 = gb.mul(d0, d23);
    let t2 = gb.mul(d01, d3);
    let t3 = gb.mul(d01, d2);
    [
        gb.affine(neg_inv6, t0, P128::ZERO),
        gb.affine(INV_2_P128, t1, P128::ZERO),
        gb.affine(P128::ZERO - INV_2_P128, t2, P128::ZERO),
        gb.affine(INV_6_P128, t3, P128::ZERO),
    ]
}

fn lagrange_lane3_gb(gb: &mut GateBuilder, idx: Wire) -> [Wire; 3] {
    let d0 = idx;
    let d1 = gb.affine(P128::ONE, idx, P128::NEG_ONE);
    let d2 = gb.affine(P128::ONE, idx, P128::ZERO - P128::TWO);
    let p0 = gb.mul(d1, d2);
    let p1 = gb.mul(d0, d2);
    let p2 = gb.mul(d0, d1);
    [
        gb.affine(INV_2_P128, p0, P128::ZERO),
        gb.affine(P128::NEG_ONE, p1, P128::ZERO),
        gb.affine(INV_2_P128, p2, P128::ZERO),
    ]
}

fn dot6_gb(gb: &mut GateBuilder, w: &[Wire; 6], v: &[Wire; 6]) -> Wire {
    let p: Vec<(P128, Wire)> = (0..6).map(|i| (P128::ONE, gb.mul(w[i], v[i]))).collect();
    lin_sum(gb, &p, P128::ZERO)
}

fn dot4_gb(gb: &mut GateBuilder, w: &[Wire; 4], v: &[Wire; 4]) -> Wire {
    let p: Vec<(P128, Wire)> = (0..4).map(|i| (P128::ONE, gb.mul(w[i], v[i]))).collect();
    lin_sum(gb, &p, P128::ZERO)
}

fn eval_keccak_s2_row_gb(
    gb: &mut GateBuilder,
    v: &[Wire],
    is_io_sub: Wire,
    is_last_grp: Wire,
    alpha_pows: &[Wire],
) -> Wire {
    let one = gb.one;
    let io_act = v[8];
    let io_m1 = gb.sub(io_act, one);
    let c0 = gb.mul(io_act, io_m1);
    let one_m_io = gb.sub(one, is_io_sub);
    let c1 = gb.mul(one_m_io, io_act);
    let mut terms = vec![
        (P128::ONE, gb.mul(alpha_pows[0], c0)),
        (P128::ONE, gb.mul(alpha_pows[1], c1)),
    ];
    for c in 0..8 {
        let vc = gb.mul(is_last_grp, v[c]);
        terms.push((P128::ONE, gb.mul(alpha_pows[2 + c], vc)));
    }
    lin_sum(gb, &terms, P128::ZERO)
}

fn eval_mem_log_row_gb(gb: &mut GateBuilder, v: &[Wire], alpha_pows: &[Wire]) -> Wire {
    let one = gb.one;
    let act = v[0];
    let is_w = v[1];
    let prev_ts = v[2];
    let ts = v[3];
    let b0 = v[10];
    let b1 = v[11];
    let b2 = v[12];
    let act_m1 = gb.sub(act, one);
    let isw_m1 = gb.sub(is_w, one);
    let oma = gb.sub(one, act);
    let omw = gb.sub(one, is_w);
    let t0 = gb.mul(act, act_m1);
    let t1 = gb.mul(is_w, isw_m1);
    let t2 = gb.mul(oma, is_w);
    let mut terms = vec![
        (P128::ONE, gb.mul(alpha_pows[0], t0)),
        (P128::ONE, gb.mul(alpha_pows[1], t1)),
        (P128::ONE, gb.mul(alpha_pows[2], t2)),
    ];
    for l in 0..3 {
        let dv = gb.sub(v[7 + l], v[4 + l]);
        let p = gb.mul(omw, dv);
        terms.push((P128::ONE, gb.mul(alpha_pows[3 + l], p)));
    }
    let diff = lin_sum(
        gb,
        &[
            (P128::ONE, ts),
            (P128::NEG_ONE, prev_ts),
            (P128::NEG_ONE, b0),
            (P128::ZERO - P128::from_u64(256), b1),
            (P128::ZERO - P128::from_u64(65536), b2),
        ],
        P128::NEG_ONE,
    );
    let p6 = gb.mul(act, diff);
    terms.push((P128::ONE, gb.mul(alpha_pows[6], p6)));
    lin_sum(gb, &terms, P128::ZERO)
}

fn eval_u64_op_row_gb(gb: &mut GateBuilder, v: &[Wire], alpha_pows: &[Wire]) -> Wire {
    let one = gb.one;
    let act = v[0];
    let is_range = v[1];
    let is_add = v[2];
    let is_sub = v[3];
    let is_cmplt = v[4];
    let is_ale = lin_sum(
        gb,
        &[
            (P128::ONE, act),
            (P128::NEG_ONE, is_range),
            (P128::NEG_ONE, is_add),
            (P128::NEG_ONE, is_sub),
            (P128::NEG_ONE, is_cmplt),
        ],
        P128::ZERO,
    );
    let lhs = v[5];
    let rhs = v[6];
    let imm = v[7];
    let res = v[8];
    let taken = v[9];
    let carry = v[10];

    let mut diff_terms = Vec::with_capacity(8);
    let mut base = P128::ONE;
    let p256 = P128::from_u64(256);
    for k in 0..8 {
        diff_terms.push((base, v[11 + k]));
        base *= p256;
    }
    let diff_val = lin_sum(gb, &diff_terms, P128::ZERO);

    let mut terms = Vec::with_capacity(16);
    for (idx, w) in [
        act, is_add, is_sub, is_cmplt, is_ale, is_range, taken, carry,
    ]
    .into_iter()
    .enumerate()
    {
        let wm1 = gb.sub(w, one);
        let p = gb.mul(w, wm1);
        terms.push((P128::ONE, gb.mul(alpha_pows[idx], p)));
    }
    let om_cmplt = gb.sub(one, is_cmplt);
    let p8 = gb.mul(om_cmplt, taken);
    terms.push((P128::ONE, gb.mul(alpha_pows[8], p8)));
    let om_add = gb.sub(one, is_add);
    let p9 = gb.mul(om_add, carry);
    terms.push((P128::ONE, gb.mul(alpha_pows[9], p9)));

    let two64 = P128::from_u128(1u128 << 64);
    let c10 = lin_sum(
        gb,
        &[
            (P128::ONE, lhs),
            (P128::ONE, rhs),
            (P128::ONE, imm),
            (P128::NEG_ONE, res),
            (P128::ZERO - two64, carry),
        ],
        P128::ZERO,
    );
    let p10 = gb.mul(is_add, c10);
    terms.push((P128::ONE, gb.mul(alpha_pows[10], p10)));

    let c11 = lin_sum(
        gb,
        &[
            (P128::ONE, lhs),
            (P128::NEG_ONE, rhs),
            (P128::NEG_ONE, imm),
            (P128::NEG_ONE, res),
        ],
        P128::ZERO,
    );
    let p11 = gb.mul(is_sub, c11);
    terms.push((P128::ONE, gb.mul(alpha_pows[11], p11)));

    let ras = lin_sum(
        gb,
        &[(P128::ONE, is_range), (P128::ONE, is_add), (P128::ONE, is_sub)],
        P128::ZERO,
    );
    let r_md = gb.sub(res, diff_val);
    let p12 = gb.mul(ras, r_md);
    terms.push((P128::ONE, gb.mul(alpha_pows[12], p12)));

    let rhs_m1_mlhs = lin_sum(gb, &[(P128::ONE, rhs), (P128::NEG_ONE, lhs)], P128::NEG_ONE);
    let lhs_mrhs = gb.sub(lhs, rhs);
    let om_t = gb.sub(one, taken);
    let p_a = gb.mul(taken, rhs_m1_mlhs);
    let p_b = gb.mul(om_t, lhs_mrhs);
    let c13 = lin_sum(
        gb,
        &[(P128::ONE, p_a), (P128::ONE, p_b), (P128::NEG_ONE, diff_val)],
        P128::ZERO,
    );
    let p13 = gb.mul(is_cmplt, c13);
    terms.push((P128::ONE, gb.mul(alpha_pows[13], p13)));

    let c14 = lin_sum(
        gb,
        &[(P128::ONE, rhs), (P128::NEG_ONE, lhs), (P128::NEG_ONE, diff_val)],
        P128::ZERO,
    );
    let p14 = gb.mul(is_ale, c14);
    terms.push((P128::ONE, gb.mul(alpha_pows[14], p14)));

    let cmp_or_ale = gb.add(is_cmplt, is_ale);
    let p15 = gb.mul(cmp_or_ale, res);
    terms.push((P128::ONE, gb.mul(alpha_pows[15], p15)));

    lin_sum(gb, &terms, P128::ZERO)
}

fn eval_shift64_row_gb(gb: &mut GateBuilder, v: &[Wire], alpha_pows: &[Wire]) -> Wire {
    let one = gb.one;
    let act = v[0];
    let pow2_s = v[2];
    let lo_mask = v[5];
    let hi_mask = v[6];
    let lo_edge = v[39];
    let hi_edge = v[40];
    let full = v[41];
    let is_pack = v[42];
    let vm_ina0 = v[43];
    let vm_inb0 = v[44];
    let vm_inb1 = v[45];
    let vm_out0 = v[46];
    let vm_out1 = v[47];

    let mut terms = Vec::with_capacity(alpha_pows.len());
    let mut ai = 0usize;
    macro_rules! push_c {
        ($gb:expr, $expr:expr) => {{
            let e_w = $expr;
            terms.push((P128::ONE, $gb.mul(alpha_pows[ai], e_w)));
            ai += 1;
        }};
    }

    let act_m1 = gb.sub(act, one);
    push_c!(gb, gb.mul(act, act_m1));
    let ip_m1 = gb.sub(is_pack, one);
    push_c!(gb, gb.mul(is_pack, ip_m1));

    let mut sum_qb = Vec::with_capacity(8);
    let mut sum_qh = Vec::with_capacity(8);
    let mut mask_qb = Vec::with_capacity(8);
    let mut mask_qh = Vec::with_capacity(8);
    let mut edge_lo = Vec::with_capacity(8);
    let mut edge_hi = Vec::with_capacity(8);
    let mut p2 = P128::ONE;
    for k in 0..8 {
        let qb = v[23 + k];
        let qh = v[31 + k];
        let qb_m1 = gb.sub(qb, one);
        let qh_m1 = gb.sub(qh, one);
        push_c!(gb, gb.mul(qb, qb_m1));
        push_c!(gb, gb.mul(qh, qh_m1));
        sum_qb.push((P128::ONE, qb));
        sum_qh.push((P128::ONE, qh));
        mask_qb.push((p2, qb));
        mask_qh.push((p2, qh));
        edge_lo.push((P128::ONE, gb.mul(qb, v[7 + k])));
        edge_hi.push((P128::ONE, gb.mul(qh, v[15 + k])));
        p2 *= P128::TWO;
        for m in (k + 1)..8 {
            push_c!(gb, gb.mul(qb, v[7 + m]));
            push_c!(gb, gb.mul(qh, v[15 + m]));
        }
    }
    sum_qb.push((P128::NEG_ONE, act));
    let s_qb = lin_sum(gb, &sum_qb, P128::ZERO);
    push_c!(gb, s_qb);
    sum_qh.push((P128::NEG_ONE, act));
    let s_qh = lin_sum(gb, &sum_qh, P128::ZERO);
    push_c!(gb, s_qh);
    mask_qb.push((P128::NEG_ONE, lo_mask));
    let m_qb = lin_sum(gb, &mask_qb, P128::ZERO);
    push_c!(gb, m_qb);
    mask_qh.push((P128::NEG_ONE, hi_mask));
    let m_qh = lin_sum(gb, &mask_qh, P128::ZERO);
    push_c!(gb, m_qh);
    let e_lo_s = lin_sum(gb, &edge_lo, P128::ZERO);
    let le_d = gb.sub(lo_edge, e_lo_s);
    push_c!(gb, le_d);
    let e_hi_s = lin_sum(gb, &edge_hi, P128::ZERO);
    let he_d = gb.sub(hi_edge, e_hi_s);
    push_c!(gb, he_d);

    let mut lo_t = Vec::with_capacity(8);
    let mut hi_t = Vec::with_capacity(8);
    let mut b256 = P128::ONE;
    let p256 = P128::from_u64(256);
    for k in 0..8 {
        lo_t.push((b256, v[7 + k]));
        hi_t.push((b256, v[15 + k]));
        b256 *= p256;
    }
    let lo_val = lin_sum(gb, &lo_t, P128::ZERO);
    let hi_val = lin_sum(gb, &hi_t, P128::ZERO);
    let p2_hi = gb.mul(pow2_s, hi_val);
    let c_full = lin_sum(
        gb,
        &[(P128::ONE, full), (P128::NEG_ONE, p2_hi), (P128::NEG_ONE, lo_val)],
        P128::ZERO,
    );
    push_c!(gb, gb.mul(act, c_full));

    let not_pack = gb.sub(act, is_pack);
    let np_m1 = gb.sub(not_pack, one);
    push_c!(gb, gb.mul(not_pack, np_m1));
    let d1 = gb.sub(vm_ina0, full);
    push_c!(gb, gb.mul(not_pack, d1));
    let d2 = gb.sub(vm_out0, lo_val);
    push_c!(gb, gb.mul(not_pack, d2));
    let d3 = gb.sub(vm_out1, hi_val);
    push_c!(gb, gb.mul(not_pack, d3));

    let p1 = gb.sub(vm_ina0, hi_val);
    push_c!(gb, gb.mul(is_pack, p1));
    let p2_w = gb.sub(vm_inb0, lo_val);
    push_c!(gb, gb.mul(is_pack, p2_w));
    push_c!(gb, gb.mul(is_pack, vm_inb1));
    let p4 = gb.sub(vm_out0, full);
    push_c!(gb, gb.mul(is_pack, p4));
    push_c!(gb, gb.mul(is_pack, vm_out1));

    debug_assert_eq!(ai, alpha_pows.len());
    lin_sum(gb, &terms, P128::ZERO)
}

fn eval_microvm_row_gb(gb: &mut GateBuilder, v: &[Wire], alpha_pows: &[Wire]) -> Wire {
    debug_assert_eq!(v.len(), VM_N_SC_COLS);
    let one = gb.one;
    let mut terms = Vec::with_capacity(alpha_pows.len());
    let mut ai = 0usize;
    macro_rules! push_c {
        ($gb:expr, $expr:expr) => {{
            let e_w = $expr;
            terms.push((P128::ONE, $gb.mul(alpha_pows[ai], e_w)));
            ai += 1;
        }};
    }

    let pc = v[0];
    let halted = v[1];
    let r = [v[2], v[3], v[4], v[5], v[6], v[7]];
    let e = [
        [v[8], v[9], v[10]],
        [v[11], v[12], v[13]],
        [v[14], v[15], v[16]],
        [v[17], v[18], v[19]],
    ];
    let grp_oh = [v[20], v[21], v[22], v[23]];
    let sb = [v[24], v[25], v[26]];
    let a0 = v[27];
    let a1 = v[28];
    let a2 = v[29];
    let imm = v[30];
    let in_a = [v[31], v[32], v[33]];
    let in_b = [v[34], v[35], v[36]];
    let out = [v[37], v[38], v[39]];
    let ts = v[40];
    let bus1_tag = v[41];
    let is_mem = v[42];
    let is_kec_io = v[43];

    let pc_next = v[44];
    let halted_next = v[45];
    let r_next = [v[46], v[47], v[48], v[49], v[50], v[51]];
    let e_next = [
        [v[52], v[53], v[54]],
        [v[55], v[56], v[57]],
        [v[58], v[59], v[60]],
        [v[61], v[62], v[63]],
    ];
    let ts_next = v[64];

    let grp4 = lin_sum(
        gb,
        &[
            (P128::NEG_ONE, halted),
            (P128::NEG_ONE, grp_oh[0]),
            (P128::NEG_ONE, grp_oh[1]),
            (P128::NEG_ONE, grp_oh[2]),
            (P128::NEG_ONE, grp_oh[3]),
        ],
        P128::ONE,
    );
    let sub = sub_one_hot_gb(gb, &sb);

    // 1. Booleanity + forbidden ops
    let om_h = gb.sub(one, halted);
    push_c!(gb, gb.mul(halted, om_h));
    for g in 0..4 {
        let omg = gb.sub(one, grp_oh[g]);
        push_c!(gb, gb.mul(grp_oh[g], omg));
    }
    let omg4 = gb.sub(one, grp4);
    push_c!(gb, gb.mul(grp4, omg4));
    for b in 0..3 {
        let omb = gb.sub(one, sb[b]);
        push_c!(gb, gb.mul(sb[b], omb));
    }
    push_c!(gb, gb.mul(grp_oh[1], sub[5]));
    let sb12 = gb.mul(sb[1], sb[2]);
    push_c!(gb, gb.mul(grp_oh[1], sb12));
    push_c!(gb, gb.mul(grp4, sub[7]));

    // 2. Bus flags & bus1_tag
    let g4_mem_sub = lin_sum(
        gb,
        &[
            (P128::ONE, sub[0]),
            (P128::ONE, sub[1]),
            (P128::ONE, sub[2]),
            (P128::ONE, sub[3]),
            (P128::ONE, sub[4]),
        ],
        P128::ZERO,
    );
    let gm4 = gb.mul(grp4, g4_mem_sub);
    push_c!(gb, gb.sub(is_mem, gm4));
    let gs4 = gb.mul(grp4, sub[4]);
    push_c!(gb, gb.sub(is_kec_io, gs4));
    let mut exp_tag_terms = Vec::with_capacity(3);
    for g in 0..3 {
        let gv = if g < 2 { grp_oh[g + 2] } else { grp4 };
        let mut s_terms = Vec::new();
        for s in 0..8 {
            let t = BUS1_TAGS_3X8[g * 8 + s];
            if t != 0 {
                s_terms.push((P128::from_u64(t), sub[s]));
            }
        }
        let s_acc = lin_sum(gb, &s_terms, P128::ZERO);
        exp_tag_terms.push((P128::ONE, gb.mul(gv, s_acc)));
    }
    let exp_tag = lin_sum(gb, &exp_tag_terms, P128::ZERO);
    push_c!(gb, gb.sub(bus1_tag, exp_tag));

    // 3. Opcode selectors
    let s0 = grp_oh[0];
    let s1 = grp_oh[1];
    let s2 = grp_oh[2];
    let s3 = grp_oh[3];
    let s4 = grp4;
    let op_0 = gb.mul(s0, sub[0]);
    let op_1 = gb.mul(s0, sub[1]);
    let op_2 = gb.mul(s0, sub[2]);
    let op_3 = gb.mul(s0, sub[3]);
    let op_4 = gb.mul(s0, sub[4]);
    let op_5 = gb.mul(s0, sub[5]);
    let op_6 = gb.mul(s0, sub[6]);
    let op_7 = gb.mul(s0, sub[7]);

    let op_8 = gb.mul(s1, sub[0]);
    let op_9 = gb.mul(s1, sub[1]);
    let op_10 = gb.mul(s1, sub[2]);
    let op_11 = gb.mul(s1, sub[3]);
    let op_12 = gb.mul(s1, sub[4]);

    let op_16 = gb.mul(s2, sub[0]);
    let op_17 = gb.mul(s2, sub[1]);
    let op_18 = gb.mul(s2, sub[2]);
    let op_19 = gb.mul(s2, sub[3]);
    let op_20 = gb.mul(s2, sub[4]);
    let op_21 = gb.mul(s2, sub[5]);
    let op_22 = gb.mul(s2, sub[6]);
    let op_23 = gb.mul(s2, sub[7]);

    let op_24 = gb.mul(s3, sub[0]);
    let op_25 = gb.mul(s3, sub[1]);
    let op_26 = gb.mul(s3, sub[2]);
    let op_27 = gb.mul(s3, sub[3]);
    let op_28 = gb.mul(s3, sub[4]);
    let op_29 = gb.mul(s3, sub[5]);
    let op_30 = gb.mul(s3, sub[6]);
    let op_31 = gb.mul(s3, sub[7]);

    let op_32 = gb.mul(s4, sub[0]);
    let op_33 = gb.mul(s4, sub[1]);
    let op_34 = gb.mul(s4, sub[2]);
    let op_35 = gb.mul(s4, sub[3]);
    let op_36 = gb.mul(s4, sub[4]);
    let op_37 = gb.mul(s4, sub[5]);
    let op_38 = gb.mul(s4, sub[6]);

    // 4. Halt, ts, pc transitions
    let active_not_halt = lin_sum(
        gb,
        &[(P128::NEG_ONE, halted), (P128::NEG_ONE, op_12)],
        P128::ONE,
    );
    let hn_m1 = gb.sub(halted_next, one);
    push_c!(gb, gb.mul(halted, hn_m1));
    let hn_mop12 = gb.sub(halted_next, op_12);
    push_c!(gb, gb.mul(om_h, hn_mop12));
    let ts_d = lin_sum(
        gb,
        &[(P128::ONE, ts_next), (P128::NEG_ONE, ts)],
        P128::NEG_ONE,
    );
    push_c!(gb, gb.mul(active_not_halt, ts_d));

    let pc_p1 = gb.affine(P128::ONE, pc, P128::ONE);
    let br_sel = lin_sum(
        gb,
        &[(P128::ONE, op_8), (P128::ONE, op_9), (P128::ONE, op_19)],
        P128::ZERO,
    );
    let imm_mpc1 = gb.sub(imm, pc_p1);
    let out0_imm = gb.mul(out[0], imm_mpc1);
    let pc_delta_br = gb.mul(br_sel, out0_imm);
    let pc_delta_call = gb.mul(op_10, imm_mpc1);
    let r3_mpc1 = gb.sub(r[3], pc_p1);
    let pc_delta_ret = gb.mul(op_11, r3_mpc1);
    let pcn_mp1 = gb.sub(pc_next, pc_p1);
    let p_act = gb.mul(active_not_halt, pcn_mp1);
    let pc_chk = lin_sum(
        gb,
        &[
            (P128::ONE, p_act),
            (P128::NEG_ONE, pc_delta_br),
            (P128::NEG_ONE, pc_delta_call),
            (P128::NEG_ONE, pc_delta_ret),
        ],
        P128::ZERO,
    );
    push_c!(gb, pc_chk);

    // 5. Register read routing
    let la0 = lagrange_r_reg_gb(gb, a0);
    let la1 = lagrange_r_reg_gb(gb, a1);
    let la2 = lagrange_r_reg_gb(gb, a2);
    let ea0 = lagrange_e_reg_gb(gb, a0);
    let ea1 = lagrange_e_reg_gb(gb, a1);
    let ea2 = lagrange_e_reg_gb(gb, a2);

    let r_a0 = dot6_gb(gb, &la0, &r);
    let r_a1 = dot6_gb(gb, &la1, &r);
    let r_a2 = dot6_gb(gb, &la2, &r);
    let mut e_a0 = [Wire(0); 3];
    let mut e_a1 = [Wire(0); 3];
    let mut e_a2 = [Wire(0); 3];
    for l in 0..3 {
        let el = [e[0][l], e[1][l], e[2][l], e[3][l]];
        e_a0[l] = dot4_gb(gb, &ea0, &el);
        e_a1[l] = dot4_gb(gb, &ea1, &el);
        e_a2[l] = dot4_gb(gb, &ea2, &el);
    }

    let sel_ina0_ra1 = lin_sum(
        gb,
        &[
            op_3, op_6, op_8, op_16, op_17, op_18, op_19, op_20, op_23, op_24, op_26, op_31,
        ]
        .map(|w| (P128::ONE, w)),
        P128::ZERO,
    );
    let d_ina0_ra1 = gb.sub(in_a[0], r_a1);
    push_c!(gb, gb.mul(sel_ina0_ra1, d_ina0_ra1));
    let d_ina0_ra0 = gb.sub(in_a[0], r_a0);
    push_c!(gb, gb.mul(op_22, d_ina0_ra0));

    let sel_inb0_ra2 = lin_sum(
        gb,
        &[op_6, op_8, op_17, op_18, op_19, op_24, op_26, op_31, op_29]
            .map(|w| (P128::ONE, w)),
        P128::ZERO,
    );
    let d_inb0_ra2 = gb.sub(in_b[0], r_a2);
    push_c!(gb, gb.mul(sel_inb0_ra2, d_inb0_ra2));

    let sel_ina_ea1 = lin_sum(
        gb,
        &[op_2, op_4, op_7, op_9, op_28, op_29, op_30, op_37]
            .map(|w| (P128::ONE, w)),
        P128::ZERO,
    );
    let d_ina0_ea10 = gb.sub(in_a[0], e_a1[0]);
    push_c!(gb, gb.mul(op_27, d_ina0_ea10));
    for l in 0..3 {
        let dl1 = gb.sub(in_a[l], e_a1[l]);
        push_c!(gb, gb.mul(sel_ina_ea1, dl1));
        let dl0 = gb.sub(in_a[l], e_a0[l]);
        push_c!(gb, gb.mul(op_5, dl0));
    }
    let d_inb0_ra1 = gb.sub(in_b[0], r_a1);
    push_c!(gb, gb.mul(op_5, d_inb0_ra1));

    let sel_inb_ea2 = lin_sum(
        gb,
        &[op_7, op_9, op_28, op_37].map(|w| (P128::ONE, w)),
        P128::ZERO,
    );
    for l in 0..3 {
        let dl2 = gb.sub(in_b[l], e_a2[l]);
        push_c!(gb, gb.mul(sel_inb_ea2, dl2));
    }

    // 6. Per-op internal checks
    let op_01 = gb.add(op_0, op_1);
    let d_out0_imm = gb.sub(out[0], imm);
    push_c!(gb, gb.mul(op_01, d_out0_imm));
    for l in 0..3 {
        let dl = gb.sub(out[l], in_a[l]);
        push_c!(gb, gb.mul(op_2, dl));
    }
    let d_out0_ina0 = gb.sub(out[0], in_a[0]);
    push_c!(gb, gb.mul(op_3, d_out0_ina0));

    let lane_a2 = lagrange_lane3_gb(gb, a2);
    let a2_m1 = gb.affine(P128::ONE, a2, P128::NEG_ONE);
    let a2_m2 = gb.affine(P128::ONE, a2, P128::ZERO - P128::TWO);
    let a2_12 = gb.mul(a2_m1, a2_m2);
    let a2_lt3 = gb.mul(a2, a2_12);
    let op_45 = gb.add(op_4, op_5);
    push_c!(gb, gb.mul(op_45, a2_lt3));
    let pk0 = gb.mul(lane_a2[0], in_a[0]);
    let pk1 = gb.mul(lane_a2[1], in_a[1]);
    let pk2 = gb.mul(lane_a2[2], in_a[2]);
    let picked = lin_sum(
        gb,
        &[
            (P128::ONE, pk0),
            (P128::ONE, pk1),
            (P128::ONE, pk2),
        ],
        P128::ZERO,
    );
    let d_out0_pk = gb.sub(out[0], picked);
    push_c!(gb, gb.mul(op_4, d_out0_pk));
    for l in 0..3 {
        let oml = gb.sub(one, lane_a2[l]);
        let va = gb.mul(lane_a2[l], in_b[0]);
        let vb = gb.mul(oml, in_a[l]);
        let val = gb.add(va, vb);
        let d_ov = gb.sub(out[l], val);
        push_c!(gb, gb.mul(op_5, d_ov));
    }

    let d_ab0 = gb.sub(in_a[0], in_b[0]);
    push_c!(gb, gb.mul(op_6, d_ab0));
    for l in 0..3 {
        let d_abl = gb.sub(in_a[l], in_b[l]);
        push_c!(gb, gb.mul(op_7, d_abl));
    }

    // BranchEqR (8) & BranchEqE (9)
    let br_t = out[0];
    let br_t_m1 = gb.sub(br_t, one);
    let br_t_p = gb.mul(br_t, br_t_m1);
    push_c!(gb, gb.mul(br_sel, br_t_p));
    let op_89 = gb.add(op_8, op_9);
    let op_89_t = gb.mul(op_89, br_t);
    let d_ab0_2 = gb.sub(in_a[0], in_b[0]);
    push_c!(gb, gb.mul(op_89_t, d_ab0_2));
    let op9_t = gb.mul(op_9, br_t);
    let d_ab1 = gb.sub(in_a[1], in_b[1]);
    let d_ab2 = gb.sub(in_a[2], in_b[2]);
    push_c!(gb, gb.mul(op9_t, d_ab1));
    push_c!(gb, gb.mul(op9_t, d_ab2));
    let om_brt = gb.sub(one, br_t);
    let chk0_p = gb.mul(d_ab0_2, out[1]);
    let chk0 = gb.affine(P128::ONE, chk0_p, P128::NEG_ONE);
    let om_brt_c0 = gb.mul(om_brt, chk0);
    push_c!(gb, gb.mul(op_8, om_brt_c0));
    let chk1_p = gb.mul(d_ab1, out[2]);
    let chk1 = gb.affine(P128::ONE, chk1_p, P128::NEG_ONE);
    let chk2_p = gb.mul(d_ab2, out[2]);
    let chk2 = gb.affine(P128::ONE, chk2_p, P128::NEG_ONE);
    let c01 = gb.mul(chk0, chk1);
    let p_chk = gb.mul(c01, chk2);
    let om_brt_pc = gb.mul(om_brt, p_chk);
    push_c!(gb, gb.mul(op_9, om_brt_pc));

    // U64_OP kind in in_a[2]
    let op_1617 = gb.add(op_16, op_17);
    let u_add = gb.affine(P128::ONE, in_a[2], P128::ZERO - P128::from_u64(U64_OP_ADD));
    push_c!(gb, gb.mul(op_1617, u_add));
    let u_sub = gb.affine(P128::ONE, in_a[2], P128::ZERO - P128::from_u64(U64_OP_SUB));
    push_c!(gb, gb.mul(op_18, u_sub));
    let u_cmplt = gb.affine(P128::ONE, in_a[2], P128::ZERO - P128::from_u64(U64_OP_CMPLT));
    push_c!(gb, gb.mul(op_19, u_cmplt));
    let op_2138 = gb.add(op_21, op_38);
    let u_rng = gb.affine(P128::ONE, in_a[2], P128::ZERO - P128::from_u64(U64_OP_RANGE));
    push_c!(gb, gb.mul(op_2138, u_rng));
    let u_ale = gb.affine(P128::ONE, in_a[2], P128::ZERO - P128::from_u64(U64_OP_ASSERT_LE));
    push_c!(gb, gb.mul(op_22, u_ale));
    let u_max_perm = gb.affine(
        P128::ONE,
        in_b[0],
        P128::ZERO - P128::from_u64((stage2_p128::keccak_gkr::N_PERMS - 1) as u64),
    );
    push_c!(gb, gb.mul(op_22, u_max_perm));
    push_c!(gb, gb.mul(op_22, out[0]));

    // SplitBitsR (23) & PackShiftR (24)
    push_c!(gb, gb.mul(op_23, in_a[2]));
    let inb0_m1 = gb.sub(in_b[0], one);
    let inb0_p = gb.mul(in_b[0], inb0_m1);
    push_c!(gb, gb.mul(op_23, inb0_p));
    let a0_ma2 = gb.sub(a0, a2);
    let inb0_a = gb.mul(in_b[0], a0_ma2);
    push_c!(gb, gb.mul(op_23, inb0_a));
    let om_inb0 = gb.sub(one, in_b[0]);
    let split_nz_p = gb.mul(a0_ma2, in_b[1]);
    let split_nz = gb.affine(P128::ONE, split_nz_p, P128::NEG_ONE);
    let om_snz = gb.mul(om_inb0, split_nz);
    push_c!(gb, gb.mul(op_23, om_snz));
    let ina2_m1 = gb.sub(in_a[2], one);
    push_c!(gb, gb.mul(op_24, ina2_m1));

    // F192AddOne (27)
    let op27_d = gb.sub(in_b[0], one);
    push_c!(gb, gb.mul(op_27, op27_d));

    // Zeroing unused in_a / in_b / out slots
    let z_ina0 = lin_sum(gb, &[op_21, op_25, op_38].map(|w| (P128::ONE, w)), P128::ZERO);
    let z_ina1 = lin_sum(
        gb,
        &[op_16, op_17, op_18, op_19, op_20, op_21, op_22, op_23, op_24, op_25, op_26, op_27, op_31, op_38]
            .map(|w| (P128::ONE, w)),
        P128::ZERO,
    );
    let z_ina2 = lin_sum(
        gb,
        &[op_20, op_25, op_26, op_27, op_31].map(|w| (P128::ONE, w)),
        P128::ZERO,
    );
    let z_inb0 = lin_sum(
        gb,
        &[op_16, op_20, op_21, op_25, op_30, op_32, op_33, op_34, op_35, op_38]
            .map(|w| (P128::ONE, w)),
        P128::ZERO,
    );
    let z_inb1 = lin_sum(
        gb,
        &[op_16, op_17, op_18, op_19, op_20, op_21, op_22, op_24, op_25, op_26, op_27, op_29, op_30, op_31, op_32, op_33, op_34, op_35, op_38]
            .map(|w| (P128::ONE, w)),
        P128::ZERO,
    );
    let z_inb2 = gb.add(z_inb1, op_23);
    let z_out1 = lin_sum(
        gb,
        &[op_1, op_3, op_16, op_17, op_18, op_19, op_20, op_21, op_22, op_24, op_25, op_26, op_27, op_31, op_35]
            .map(|w| (P128::ONE, w)),
        P128::ZERO,
    );
    let z_out2 = gb.add(z_out1, op_23);
    push_c!(gb, gb.mul(z_ina0, in_a[0]));
    push_c!(gb, gb.mul(z_ina1, in_a[1]));
    push_c!(gb, gb.mul(z_ina2, in_a[2]));
    push_c!(gb, gb.mul(z_inb0, in_b[0]));
    push_c!(gb, gb.mul(z_inb1, in_b[1]));
    push_c!(gb, gb.mul(z_inb2, in_b[2]));
    push_c!(gb, gb.mul(z_out1, out[1]));
    push_c!(gb, gb.mul(z_out2, out[2]));

    // Memory ops
    let op_3234 = gb.add(op_32, op_34);
    let op_3335 = gb.add(op_33, op_35);
    let op_ls = gb.add(op_3234, op_3335);
    push_c!(gb, gb.mul(op_3234, in_a[0]));
    let ina0_m1 = gb.sub(in_a[0], one);
    push_c!(gb, gb.mul(op_3335, ina0_m1));
    let d_ina2_ra1 = gb.sub(in_a[2], r_a1);
    push_c!(gb, gb.mul(op_ls, d_ina2_ra1));
    let ina1_d = lin_sum(
        gb,
        &[(P128::ONE, in_a[1]), (P128::NEG_ONE, in_a[2]), (P128::NEG_ONE, imm)],
        P128::ZERO,
    );
    push_c!(gb, gb.mul(op_ls, ina1_d));
    for l in 0..3 {
        let dl = gb.sub(out[l], e_a0[l]);
        push_c!(gb, gb.mul(op_33, dl));
    }
    let d_out0_ra0 = gb.sub(out[0], r_a0);
    push_c!(gb, gb.mul(op_35, d_out0_ra0));

    // KeccakIoE (36)
    let oma0 = gb.sub(one, a0);
    let a0_oma0 = gb.mul(a0, oma0);
    push_c!(gb, gb.mul(op_36, a0_oma0));
    let d_ina0_a0 = gb.sub(in_a[0], a0);
    push_c!(gb, gb.mul(op_36, d_ina0_a0));
    let d_inb0_ra1_k = gb.sub(in_b[0], r_a1);
    push_c!(gb, gb.mul(op_36, d_inb0_ra1_k));
    let kec_addr_d = lin_sum(
        gb,
        &[
            (P128::ONE, in_a[1]),
            (P128::NEG_ONE, r_a2),
            (P128::NEG_ONE, in_b[1]),
            (P128::ZERO - P128::from_u64(256), in_b[2]),
        ],
        P128::ZERO,
    );
    push_c!(gb, gb.mul(op_36, kec_addr_d));

    // 7. R & E register transitions
    let write_r0_en = lin_sum(
        gb,
        &[op_0, op_4, op_16, op_17, op_18, op_20, op_21, op_24, op_25, op_26, op_31, op_34]
            .map(|w| (P128::ONE, w)),
        P128::ZERO,
    );
    let one_m_same = om_inb0;
    let op23_oms = gb.mul(op_23, one_m_same);
    for j in 0..6 {
        let r_diff = gb.sub(r_next[j], r[j]);
        let out0_mr = gb.sub(out[0], r[j]);
        let out1_mr = gb.sub(out[1], r[j]);
        let t_act = gb.mul(active_not_halt, r_diff);
        let wr0_l = gb.mul(write_r0_en, la0[j]);
        let t_wr0 = gb.mul(wr0_l, out0_mr);
        let op23_l2 = gb.mul(op_23, la2[j]);
        let t_sp_a = gb.mul(op23_l2, out1_mr);
        let op23oms_l0 = gb.mul(op23_oms, la0[j]);
        let t_sp_b = gb.mul(op23oms_l0, out0_mr);
        let t_kps = gb.mul(op_22, la0[j]);
        let mut lterms = vec![
            (P128::ONE, t_act),
            (P128::NEG_ONE, t_wr0),
            (P128::NEG_ONE, t_sp_a),
            (P128::NEG_ONE, t_sp_b),
            (P128::NEG_ONE, t_kps),
        ];
        if j == 3 {
            let pcp1_mr3 = gb.sub(pc_p1, r[3]);
            let t_call = gb.mul(op_10, pcp1_mr3);
            lterms.push((P128::NEG_ONE, t_call));
        }
        let s = lin_sum(gb, &lterms, P128::ZERO);
        push_c!(gb, s);
    }

    let write_e_12 = lin_sum(
        gb,
        &[op_1, op_2, op_3, op_5, op_28, op_29, op_30, op_32, op_37, op_38]
            .map(|w| (P128::ONE, w)),
        P128::ZERO,
    );
    let write_e_0 = gb.add(write_e_12, op_27);
    for k in 0..4 {
        let e0_diff = gb.sub(e_next[k][0], e[k][0]);
        let e0_act = gb.mul(active_not_halt, e0_diff);
        let we0_ea0 = gb.mul(write_e_0, ea0[k]);
        let o0_me0 = gb.sub(out[0], e[k][0]);
        let e0_wr = gb.mul(we0_ea0, o0_me0);
        let e0_c = gb.sub(e0_act, e0_wr);
        push_c!(gb, e0_c);
        for l in 1..3 {
            let el_diff = gb.sub(e_next[k][l], e[k][l]);
            let el_act = gb.mul(active_not_halt, el_diff);
            let w12_ea0 = gb.mul(write_e_12, ea0[k]);
            let ol_mel = gb.sub(out[l], e[k][l]);
            let el_wr = gb.mul(w12_ea0, ol_mel);
            let op27_ea0 = gb.mul(op_27, ea0[k]);
            let ea1_mel = gb.sub(e_a1[l], e[k][l]);
            let el_27 = gb.mul(op27_ea0, ea1_mel);
            let chk = lin_sum(
                gb,
                &[
                    (P128::ONE, el_act),
                    (P128::NEG_ONE, el_wr),
                    (P128::NEG_ONE, el_27),
                ],
                P128::ZERO,
            );
            push_c!(gb, chk);
        }
    }

    debug_assert_eq!(ai, alpha_pows.len());
    lin_sum(gb, &terms, P128::ZERO)
}

fn eval_seg_row_by_tid_gb(
    gb: &mut GateBuilder,
    tid: TableId,
    vals: &[Wire],
    tau: usize,
    r_sc_prefix: &[Wire],
    alpha_pows: &[Wire],
) -> Wire {
    let one = gb.one;
    match tid {
        TableId::PubIoMult => {
            let eq4 = eval_eq_lsb_gb(gb, r_sc_prefix, one);
            let mut w_terms = Vec::with_capacity(6);
            for idx in 10..16usize {
                w_terms.push((P128::ONE, eq4[idx]));
            }
            let active_pad = lin_sum(gb, &w_terms, P128::ZERO);
            let ap = gb.mul(alpha_pows[0], active_pad);
            gb.mul(ap, vals[0])
        }
        TableId::F192Sq | TableId::F64Mul => {
            let vm1 = gb.sub(vals[0], one);
            let v2 = gb.mul(vals[0], vm1);
            gb.mul(alpha_pows[0], v2)
        }
        TableId::KeccakS2 => {
            let eq5 = eval_eq_lsb_gb(gb, &r_sc_prefix[..5.min(tau)], one);
            let is_io_sub = lin_sum(
                gb,
                &(0..18usize).map(|s| (P128::ONE, eq5[s])).collect::<Vec<_>>(),
                P128::ZERO,
            );
            let is_last_grp = gb.add(eq5[8], eq5[17]);
            eval_keccak_s2_row_gb(gb, vals, is_io_sub, is_last_grp, alpha_pows)
        }
        TableId::MemLog => eval_mem_log_row_gb(gb, vals, alpha_pows),
        TableId::U64Op => eval_u64_op_row_gb(gb, vals, alpha_pows),
        TableId::Shift64 => eval_shift64_row_gb(gb, vals, alpha_pows),
        TableId::MicroVm => eval_microvm_row_gb(gb, vals, alpha_pows),
        _ => unreachable!(),
    }
}

pub fn eval_all_tables_at_point_gb(
    gb: &mut GateBuilder,
    layout: &VmS2Layout,
    table_col_evals: &[Wire],
    r_air_sc: &[Wire],
    r_table_sc: &[Wire],
    alpha_air: Wire,
) -> Wire {
    let eq_full = eq_eval_gb(gb, r_air_sc, r_table_sc);
    let mut off = 0usize;
    let total_constraints: usize = layout
        .segments
        .iter()
        .map(|s| stage2_p128::stage2_air::constrained_table_num_constraints_pub(TableId::ALL[s.table_id]))
        .sum();
    let all_alphas = powers_gb(gb, alpha_air, total_constraints);
    let mut alpha_off = 0usize;

    let one = gb.one;
    let om_r_table: Vec<Wire> = r_table_sc.iter().map(|&x| gb.sub(one, x)).collect();
    let mut w_hi_by_tau = [gb.one; MAX_TABLE_TAU + 1];
    for tau in (0..MAX_TABLE_TAU).rev() {
        w_hi_by_tau[tau] = gb.mul(w_hi_by_tau[tau + 1], om_r_table[tau]);
    }

    let mut sum_terms = Vec::new();
    for seg in &layout.segments {
        let tid = TableId::ALL[seg.table_id];
        let n_c = stage2_p128::stage2_air::constrained_table_num_constraints_pub(tid);
        if n_c == 0 {
            continue;
        }
        let ncols = stage2_p128::stage2_air::constrained_table_col_count_pub(tid);
        let vals = &table_col_evals[off..off + ncols];
        off += ncols;
        let alphas = &all_alphas[alpha_off..alpha_off + n_c];
        alpha_off += n_c;
        let raw_c = eval_seg_row_by_tid_gb(gb, tid, vals, seg.tau, &r_table_sc[..seg.tau], alphas);
        sum_terms.push((P128::ONE, gb.mul(raw_c, w_hi_by_tau[seg.tau])));
    }
    let sum = lin_sum(gb, &sum_terms, P128::ZERO);
    gb.mul(eq_full, sum)
}

pub struct GbEvalAcc {
    pub w_fixed_val: Wire,
    pub w_main_val: Wire,
    pub w_aux_val: Wire,
    pub const_sum: Wire,
    fixed_terms: Vec<(P128, Wire)>,
    main_terms: Vec<(P128, Wire)>,
    aux_terms: Vec<(P128, Wire)>,
    const_terms: Vec<(P128, Wire)>,
    eq_eval_memo: MemoEqConstLsb,
    eq_logup_memo: MemoEqConstLsb,
    eq_t: Vec<Wire>,
    eq_l: Vec<Wire>,
    eq_t_shifted: HashMap<usize, Wire>,
    pad_f: Wire,
    pad_a: Wire,
}

impl GbEvalAcc {
    pub fn new(gb: &mut GateBuilder, r_table_sc: &[Wire], r_logup: &[Wire], r_eval: Vec<Wire>) -> Self {
        let mut eq_t = Vec::with_capacity(MAX_TABLE_TAU + 1);
        eq_t.push(gb.one);
        for k in 0..MAX_TABLE_TAU {
            let eb = gb.eq_bit(r_table_sc[k], r_eval[k]);
            let prev = eq_t[k];
            eq_t.push(gb.mul(prev, eb));
        }
        let mut eq_l = Vec::with_capacity(MAX_TABLE_TAU + 1);
        eq_l.push(gb.one);
        for k in 0..MAX_TABLE_TAU {
            let eb = gb.eq_bit(r_logup[k], r_eval[k]);
            let prev = eq_l[k];
            eq_l.push(gb.mul(prev, eb));
        }
        let one = gb.one;
        let mut pad_f = one;
        for &x in &r_eval[FIXED_VARS..MAIN_VARS] {
            let omx = gb.sub(one, x);
            pad_f = gb.mul(pad_f, omx);
        }
        let mut pad_a = one;
        for &x in &r_eval[AUX_VARS..MAIN_VARS] {
            let omx = gb.sub(one, x);
            pad_a = gb.mul(pad_a, omx);
        }
        let eq_eval_memo = MemoEqConstLsb::new(gb, r_eval);
        let eq_logup_memo = MemoEqConstLsb::new(gb, r_logup.to_vec());
        Self {
            w_fixed_val: gb.zero,
            w_main_val: gb.zero,
            w_aux_val: gb.zero,
            const_sum: gb.zero,
            fixed_terms: Vec::with_capacity(256),
            main_terms: Vec::with_capacity(512),
            aux_terms: Vec::with_capacity(8),
            const_terms: Vec::with_capacity(256),
            eq_eval_memo,
            eq_logup_memo,
            eq_t,
            eq_l,
            eq_t_shifted: HashMap::new(),
            pad_f,
            pad_a,
        }
    }

    #[inline]
    #[allow(dead_code)]
    fn add_main_hi(&mut self, gb: &mut GateBuilder, col_off: usize, tau: usize, eq_pt: Wire, w: Wire) {
        let hi = self.eq_eval_memo.get(gb, tau, MAIN_VARS - tau, col_off >> tau);
        let wh = gb.mul(w, hi);
        self.main_terms.push((P128::ONE, gb.mul(wh, eq_pt)));
    }

    #[inline]
    fn add_main_cell(&mut self, gb: &mut GateBuilder, idx: usize, w: Wire) {
        let eq = self.eq_eval_memo.get(gb, 0, MAIN_VARS, idx);
        self.main_terms.push((P128::ONE, gb.mul(w, eq)));
    }

    #[inline]
    fn add_fixed_slice(&mut self, gb: &mut GateBuilder, fixed_off: usize, tau: usize, eq_pt: Wire, w: Wire) {
        let hi = self.eq_eval_memo.get(gb, tau, FIXED_VARS - tau, fixed_off >> tau);
        let weq = gb.mul(w, eq_pt);
        let wh = gb.mul(weq, hi);
        self.fixed_terms.push((P128::ONE, wh));
    }

    #[inline]
    fn add_aux_slice(&mut self, gb: &mut GateBuilder, aux_off: usize, tau: usize, eq_pt: Wire, w: Wire) {
        let hi = self.eq_eval_memo.get(gb, tau, AUX_VARS - tau, aux_off >> tau);
        let weq = gb.mul(w, eq_pt);
        let wh = gb.mul(weq, hi);
        self.aux_terms.push((P128::ONE, wh));
    }

    fn finalize(&mut self, gb: &mut GateBuilder) {
        let f_raw = lin_sum(gb, &self.fixed_terms, P128::ZERO);
        self.w_fixed_val = gb.mul(f_raw, self.pad_f);
        self.w_main_val = lin_sum(gb, &self.main_terms, P128::ZERO);
        let a_raw = lin_sum(gb, &self.aux_terms, P128::ZERO);
        self.w_aux_val = gb.mul(a_raw, self.pad_a);
        self.const_sum = lin_sum(gb, &self.const_terms, P128::ZERO);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn accumulate_s2_eval_terms_gb(
    gb: &mut GateBuilder,
    layout: &VmS2Layout,
    r_inst_out: &[Wire; INST_VARS],
    r_lane_out: &[Wire; 5],
    r_z_out: &[Wire; Z_VARS],
    r_inst_in: &[Wire; INST_VARS],
    r_lane_in: &[Wire; 5],
    r_z_in: &[Wire; Z_VARS],
    pub_io_wires: &[Wire; 16],
    gamma: Wire,
    beta: Wire,
    alpha_kec: Wire,
    r_table_sc: &[Wire],
    r_logup: &[Wire],
    r_eval: Vec<Wire>,
    w_num: Wire,
    w_den: Wire,
    w_bout: Wire,
    w_bin: Wire,
    gamma_pows: &[Wire],
) -> (Wire, Wire, Wire, Wire) {
    let mut acc = GbEvalAcc::new(gb, r_table_sc, r_logup, r_eval);

    // 1. TableSumcheck `table_col_evals`
    let mut vm_segs: Vec<&stage2_p128::layout::SegLayout> = layout.segs_of(TableId::MicroVm).collect();
    vm_segs.sort_by_key(|s| s.seg_idx);
    let vm_seg_lookup: HashMap<usize, usize> =
        vm_segs.iter().enumerate().map(|(i, s)| (s.seg_idx, i)).collect();

    let mut bp_idx = 0usize;
    let mut step_bp = || -> Wire {
        let cur = gamma_pows[bp_idx];
        bp_idx += 1;
        cur
    };

    for seg in &layout.segments {
        let tid = TableId::ALL[seg.table_id];
        let cols: &[usize] = match tid {
            TableId::PubIoMult | TableId::F192Sq | TableId::F64Mul => &[0],
            TableId::KeccakS2 => &KEC_CONSTR_COLS,
            TableId::MemLog => &MEMLOG_CONSTR_COLS_13,
            TableId::U64Op => &U64OP_CONSTR_COLS,
            TableId::Shift64 => &SHIFT64_CONSTR_COLS_48,
            TableId::MicroVm => {
                let mut cur_sum = Vec::with_capacity(VM_N_CUR_COLS);
                for c in 0..VM_N_CUR_COLS {
                    let bp = step_bp();
                    let hi = acc.eq_eval_memo.get(gb, seg.tau, MAIN_VARS - seg.tau, seg.col_offsets[c] >> seg.tau);
                    cur_sum.push((P128::ONE, gb.mul(bp, hi)));
                }
                let s_cur = lin_sum(gb, &cur_sum, P128::ZERO);
                acc.main_terms.push((P128::ONE, gb.mul(s_cur, acc.eq_t[seg.tau])));

                let vsi = vm_seg_lookup[&seg.seg_idx];
                let next_seg = if vsi + 1 < vm_segs.len() { Some(vm_segs[vsi + 1]) } else { None };
                let mut eq_last = gb.one;
                for &rt in &r_table_sc[..seg.tau] {
                    eq_last = gb.mul(eq_last, rt);
                }
                let eq_shift = *acc.eq_t_shifted.entry(seg.tau).or_insert_with(|| {
                    eval_shifted_eq_gb(gb, &r_table_sc[..seg.tau], &acc.eq_eval_memo.r[..seg.tau])
                });
                let mut sh_sum = Vec::with_capacity(VM_STATE_COLS.len());
                for &sc in &VM_STATE_COLS {
                    let bp = step_bp();
                    let hi = acc.eq_eval_memo.get(gb, seg.tau, MAIN_VARS - seg.tau, seg.col_offsets[sc] >> seg.tau);
                    sh_sum.push((P128::ONE, gb.mul(bp, hi)));
                    if let Some(ns) = next_seg {
                        let w_cell = gb.mul(bp, eq_last);
                        acc.add_main_cell(gb, ns.col_offsets[sc], w_cell);
                    } else if sc == 1 {
                        acc.const_terms.push((P128::ONE, gb.mul(bp, eq_last)));
                    }
                }
                let s_sh = lin_sum(gb, &sh_sum, P128::ZERO);
                acc.main_terms.push((P128::ONE, gb.mul(s_sh, eq_shift)));
                continue;
            }
            _ => continue,
        };
        let mut seg_sum = Vec::with_capacity(cols.len());
        for &c in cols {
            let bp = step_bp();
            let hi = acc.eq_eval_memo.get(gb, seg.tau, MAIN_VARS - seg.tau, seg.col_offsets[c] >> seg.tau);
            seg_sum.push((P128::ONE, gb.mul(bp, hi)));
        }
        let s_seg = lin_sum(gb, &seg_sum, P128::ZERO);
        acc.main_terms.push((P128::ONE, gb.mul(s_seg, acc.eq_t[seg.tau])));
    }

    // 2. MicroVm Initial State (`seg 0, row 0`) & Final Halt (`seg last, last`)
    let seg0 = vm_segs[0];
    for &sc in &VM_STATE_COLS {
        let bp = step_bp();
        acc.add_main_cell(gb, seg0.col_offsets[sc], bp);
        if sc == 40 {
            acc.const_terms.push((P128::NEG_ONE, bp));
        }
    }
    let seg_last = vm_segs[vm_segs.len() - 1];
    let bp_halt = step_bp();
    debug_assert_eq!(bp_idx, gamma_pows.len());
    acc.add_main_cell(gb, seg_last.col_offsets[1] + seg_last.rows - 1, bp_halt);
    acc.const_terms.push((P128::NEG_ONE, bp_halt));

    // 3. Keccak-GKR <-> P_AUX 16-var Inner Products
    let eq_z_out_lo = eval_eq_lsb_gb(gb, &r_z_out[0..4], gb.one);
    let eq_z_in_lo = eval_eq_lsb_gb(gb, &r_z_in[0..4], gb.one);
    for (aux_off, w_b, eq_lo) in [(0usize, w_bout, &eq_z_out_lo), (65_536usize, w_bin, &eq_z_in_lo)] {
        let mut ip_terms = Vec::with_capacity(16);
        for b in 0..16 {
            ip_terms.push((P128::ONE, gb.mul(acc.eq_eval_memo.r[b], eq_lo[b])));
        }
        let v = lin_sum(gb, &ip_terms, P128::ZERO);
        let hi = acc.eq_eval_memo.get(gb, 16, AUX_VARS - 16, aux_off >> 16);
        let wbv = gb.mul(w_b, v);
        let term = gb.mul(wbv, hi);
        acc.aux_terms.push((P128::ONE, term));
    }

    // 4. LogUp-GKR (`num_claim` and `den_claim`)
    let beta_pows = powers_gb(gb, beta, 16);
    let w_db: Vec<Wire> = (0..12)
        .map(|k| if k == 0 { w_den } else { gb.mul(w_den, beta_pows[k]) })
        .collect();
    let w_d_gamma = gb.mul(w_den, gamma);

    let slot_map = build_keccak_slot_map();
    let w_lane_out_all = eval_eq_lsb_gb(gb, r_lane_out, gb.one);
    let w_lane_in_all = eval_eq_lsb_gb(gb, r_lane_in, gb.one);
    let eq_z_out_hi = eval_eq_lsb_gb(gb, &r_z_out[4..Z_VARS], gb.one);
    let eq_z_in_hi = eval_eq_lsb_gb(gb, &r_z_in[4..Z_VARS], gb.one);

    let p256 = P128::from_u64(256);
    let p65536 = P128::from_u64(65_536);
    let p_2p6 = P128::from_u64(1u64 << 6);
    let p_2p9 = P128::from_u64(1u64 << 9);
    let p_2p12 = P128::from_u64(1u64 << 12);
    let p_2p15 = P128::from_u64(1u64 << 15);
    let p_2p32 = P128::from_u64(1u64 << 32);
    let p_2p48 = P128::from_u64(1u64 << 48);
    let p_inv_65536 = p65536.inv();

    let mut sum_used_slice_w_terms = Vec::with_capacity(600);

    let g_m_sep_kec = gb.affine(P128::ONE, gamma, P128::ZERO - P128::from_u64(SEP_KECCAK_U16));

    // 4a. AuxKeccakU16 (`tau = 16`)
    {
        let sw = acc.eq_logup_memo.get(gb, 16, LOGUP_DEPTH - 16, layout.aux_keccak_u16_leaf_offset >> 16);
        sum_used_slice_w_terms.push((P128::ONE, sw));
        let wn = gb.mul(w_num, sw);
        let wd = gb.mul(w_den, sw);
        let eq16 = acc.eq_l[16];
        let neg_wn = gb.sub(gb.zero, wn);
        acc.add_aux_slice(gb, 0, 16, eq16, neg_wn);
        let wn_ak = gb.mul(wn, alpha_kec);
        let neg_wn_ak = gb.sub(gb.zero, wn_ak);
        acc.add_aux_slice(gb, 65_536, 16, eq16, neg_wn_ak);
        acc.const_terms.push((P128::ONE, gb.mul(wd, g_m_sep_kec)));
        let u_eval = lin_sum(
            gb,
            &(0..16).map(|b| (P128::from_u64(1u64 << b), r_logup[b])).collect::<Vec<_>>(),
            P128::ZERO,
        );
        let wd_b = gb.mul(wd, beta);
        acc.const_terms.push((P128::NEG_ONE, gb.mul(wd_b, u_eval)));
    }

    // 4b. Segments
    for seg in &layout.segments {
        let tid = TableId::ALL[seg.table_id];
        let cols = &seg.col_offsets;
        let loffs = &seg.leaf_offsets;
        let tau = seg.tau;

        let mut sw_vec = Vec::with_capacity(loffs.len());
        for &lo in loffs {
            let sw = acc.eq_logup_memo.get(gb, tau, LOGUP_DEPTH - tau, lo >> tau);
            sw_vec.push(sw);
        }

        // Accumulate linear combinations of `sw_vec` in `col_num[c]` (mult by `w_num`),
        // `col_db[c][k]` (mult by `w_db[k]`), `seg_gamma` (mult by `w_d_gamma`),
        // `seg_den_c` (mult by `w_den`), and `seg_num_c` (mult by `w_num`).
        let mut col_num: Vec<Vec<(P128, Wire)>> = vec![Vec::new(); cols.len()];
        let mut col_db: Vec<Vec<(usize, P128, Wire)>> = vec![Vec::new(); cols.len()];
        let mut seg_gamma_terms: Vec<(P128, Wire)> = Vec::new();
        let mut seg_den_c_terms: Vec<(P128, Wire)> = Vec::new();
        let mut seg_num_c_terms: Vec<(P128, Wire)> = Vec::new();

        let add_pack8 = |col_db: &mut [Vec<(usize, P128, Wire)>], base: usize, k_bp: usize, coeff: P128, sw: Wire| {
            let mut m = P128::ONE;
            for j in 0..8 {
                col_db[base + j].push((k_bp, coeff * m, sw));
                m *= p256;
            }
        };
        let add_xor8 = |col_db: &mut [Vec<(usize, P128, Wire)>],
                        seg_gamma: &mut Vec<(P128, Wire)>,
                        seg_den_c: &mut Vec<(P128, Wire)>,
                        sw: Wire,
                        ca: usize,
                        cb: usize,
                        cx: usize| {
            seg_gamma.push((P128::ONE, sw));
            seg_den_c.push((P128::ZERO - P128::from_u64(SEP_XOR8), sw));
            col_db[ca].push((1, P128::NEG_ONE, sw));
            col_db[cb].push((1, P128::ZERO - p256, sw));
            col_db[cx].push((1, P128::ZERO - p65536, sw));
        };
        let add_clmul8 = |col_db: &mut [Vec<(usize, P128, Wire)>],
                          seg_gamma: &mut Vec<(P128, Wire)>,
                          seg_den_c: &mut Vec<(P128, Wire)>,
                          sw: Wire,
                          ca: usize,
                          cb: usize,
                          clo: usize,
                          chi: usize| {
            seg_gamma.push((P128::ONE, sw));
            seg_den_c.push((P128::ZERO - P128::from_u64(SEP_CLMUL8), sw));
            col_db[ca].push((1, P128::NEG_ONE, sw));
            col_db[cb].push((1, P128::ZERO - p256, sw));
            col_db[clo].push((1, P128::ZERO - p65536, sw));
            col_db[chi].push((1, P128::ZERO - p65536 * p256, sw));
        };

        match tid {
            TableId::Xor8Mult | TableId::Clmul8Mult | TableId::FixedSqMult | TableId::RedStepMult | TableId::RedTopMult | TableId::FixedShiftMult => {
                let sw = sw_vec[0];
                let (f_off, sep) = match tid {
                    TableId::Xor8Mult => (FIXED_OFF_XOR8, SEP_XOR8),
                    TableId::Clmul8Mult => (FIXED_OFF_CLMUL8, SEP_CLMUL8),
                    TableId::FixedSqMult => (FIXED_OFF_SQ, SEP_FIXED_SQ),
                    TableId::RedStepMult => (FIXED_OFF_RED_STEP, SEP_RED_STEP),
                    TableId::RedTopMult => (FIXED_OFF_RED_TOP, SEP_RED_TOP),
                    TableId::FixedShiftMult => (FIXED_OFF_SHIFT, SEP_SHIFT_CONST),
                    _ => unreachable!(),
                };
                col_num[0].push((P128::NEG_ONE, sw));
                seg_gamma_terms.push((P128::ONE, sw));
                seg_den_c_terms.push((P128::ZERO - P128::from_u64(sep), sw));
                let wdb_sw = gb.mul(w_db[1], sw);
                let w_f = gb.sub(gb.zero, wdb_sw);
                acc.add_fixed_slice(gb, f_off, tau, acc.eq_l[tau], w_f);
            }
            TableId::RomMult => {
                let sw = sw_vec[0];
                col_num[0].push((P128::NEG_ONE, sw));
                let wd = gb.mul(w_den, sw);
                seg_gamma_terms.push((P128::ONE, sw));
                seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_ROM), sw));
                let pc_eval = lin_sum(
                    gb,
                    &(0..tau).map(|b| (P128::from_u64(1u64 << b), r_logup[b])).collect::<Vec<_>>(),
                    P128::ZERO,
                );
                let wd_b = gb.mul(wd, beta);
                acc.const_terms.push((P128::NEG_ONE, gb.mul(wd_b, pc_eval)));
                let wdb2_sw = gb.mul(w_db[2], sw);
                let w_f = gb.sub(gb.zero, wdb2_sw);
                acc.add_fixed_slice(gb, FIXED_OFF_ROM, tau, acc.eq_l[tau], w_f);
            }
            TableId::PubIoMult => {
                let sw = sw_vec[0];
                col_num[0].push((P128::NEG_ONE, sw));
                let wd = gb.mul(w_den, sw);
                seg_gamma_terms.push((P128::ONE, sw));
                seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_BUS1), sw));
                let tag_term = gb.mul(w_db[1], sw);
                acc.const_terms.push((P128::ZERO - P128::from_u64(BUS1_TAG_PUB_IO), tag_term));
                let r_eval_idx = lin_sum(
                    gb,
                    &(0..4).map(|b| (P128::from_u64(1u64 << b), r_logup[b])).collect::<Vec<_>>(),
                    P128::ZERO,
                );
                let wd_b11 = gb.mul(wd, beta_pows[11]);
                acc.const_terms.push((P128::NEG_ONE, gb.mul(wd_b11, r_eval_idx)));
                let eq4 = eval_eq_lsb_gb(gb, &r_logup[..4], gb.one);
                let mut pio_terms = Vec::with_capacity(16);
                for i in 0..16 {
                    pio_terms.push((P128::ONE, gb.mul(eq4[i], pub_io_wires[i])));
                }
                let pio = lin_sum(gb, &pio_terms, P128::ZERO);
                let wdb8_sw = gb.mul(w_db[8], sw);
                acc.const_terms.push((P128::NEG_ONE, gb.mul(wdb8_sw, pio)));
            }
            TableId::KeccakS2 => {
                let eq_perm_out = eq_eval_gb(gb, &r_inst_out[0..PERM_VARS], &r_logup[5..5 + PERM_VARS]);
                let eq_perm_in = eq_eval_gb(gb, &r_inst_in[0..PERM_VARS], &r_logup[5..5 + PERM_VARS]);
                let eq_sub = eval_eq_lsb_gb(gb, &r_logup[0..5], gb.one);
                let eq_seg_out = eval_eq_lsb_gb(gb, &r_inst_out[PERM_VARS..INST_VARS], gb.one);
                let eq_seg_in = eval_eq_lsb_gb(gb, &r_inst_in[PERM_VARS..INST_VARS], gb.one);
                let mut w_out_sz = [[gb.zero; 4]; 13];
                let mut w_in_sz = [[gb.zero; 4]; KECCAK_SEGMENTS];
                for s in 1..13 {
                    let sp = gb.mul(eq_seg_out[s - 1], eq_perm_out);
                    for zh in 0..4 {
                        w_out_sz[s][zh] = gb.mul(sp, eq_z_out_hi[zh]);
                    }
                }
                for s in 0..KECCAK_SEGMENTS {
                    let sp = gb.mul(eq_seg_in[s], eq_perm_in);
                    let ak_sp = gb.mul(alpha_kec, sp);
                    for zh in 0..4 {
                        w_in_sz[s][zh] = gb.mul(ak_sp, eq_z_in_hi[zh]);
                    }
                }
                let mut kec_c_num_terms = Vec::new();
                for c in 0..KECCAK_IO_CHUNKS {
                    let sw = sw_vec[c];
                    sum_used_slice_w_terms.push((P128::ONE, sw));
                    let wn = gb.mul(w_num, sw);
                    let mut c_num_terms = Vec::new();
                    let mut any_valid = false;
                    let mut valid_mask_terms = Vec::new();
                    for sub in 0..32 {
                        let sl = slot_map[sub][c];
                        if sl.valid {
                            any_valid = true;
                            valid_mask_terms.push((P128::ONE, eq_sub[sub]));
                            let s = sl.s as usize;
                            let lane = sl.lane as usize;
                            let zh = sl.z_hi as usize;
                            let wo = if s >= 1 {
                                gb.mul(w_out_sz[s][zh], w_lane_out_all[lane])
                            } else {
                                gb.zero
                            };
                            let wi = if s < KECCAK_SEGMENTS {
                                gb.mul(w_in_sz[s][zh], w_lane_in_all[lane])
                            } else {
                                gb.zero
                            };
                            let w_comb = if s >= 1 && s < KECCAK_SEGMENTS {
                                gb.add(wo, wi)
                            } else if s >= 1 {
                                wo
                            } else {
                                wi
                            };
                            c_num_terms.push((P128::ONE, gb.mul(eq_sub[sub], w_comb)));
                        }
                    }
                    if !c_num_terms.is_empty() {
                        let c_num = lin_sum(gb, &c_num_terms, P128::ZERO);
                        kec_c_num_terms.push((P128::ONE, gb.mul(wn, c_num)));
                    }
                    if any_valid {
                        let w_valid_sub = lin_sum(gb, &valid_mask_terms, P128::ZERO);
                        let wd = gb.mul(w_den, sw);
                        let om_v = gb.sub(gb.one, w_valid_sub);
                        let wv_g = gb.mul(w_valid_sub, g_m_sep_kec);
                        let d_expr = gb.add(wv_g, om_v);
                        acc.const_terms.push((P128::ONE, gb.mul(wd, d_expr)));
                        col_db[c].push((1, P128::NEG_ONE, sw));
                    } else {
                        seg_den_c_terms.push((P128::ONE, sw));
                    }
                }
                if !kec_c_num_terms.is_empty() {
                    let s = lin_sum(gb, &kec_c_num_terms, P128::ZERO);
                    acc.const_terms.push((P128::ONE, s));
                }
                // Leaf 42: KeccakIo
                let sw42 = sw_vec[42];
                col_num[42].push((P128::NEG_ONE, sw42));
                seg_gamma_terms.push((P128::ONE, sw42));
                seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_KECCAK_IO), sw42));
                let perm_eval = lin_sum(
                    gb,
                    &(0..PERM_VARS).map(|b| (P128::from_u64(1u64 << b), r_logup[5 + b])).collect::<Vec<_>>(),
                    P128::ZERO,
                );
                let is_out_eval = lin_sum(
                    gb,
                    &(9..18).map(|s| (P128::ONE, eq_sub[s])).collect::<Vec<_>>(),
                    P128::ZERO,
                );
                let grp_eval = lin_sum(
                    gb,
                    &(0..18).map(|s| (P128::from_u64((s % 9) as u64), eq_sub[s])).collect::<Vec<_>>(),
                    P128::ZERO,
                );
                let wd42 = gb.mul(w_den, sw42);
                let wd42_b = gb.mul(wd42, beta);
                acc.const_terms.push((P128::NEG_ONE, gb.mul(wd42_b, perm_eval)));
                let wdb2_42 = gb.mul(w_db[2], sw42);
                acc.const_terms.push((P128::NEG_ONE, gb.mul(wdb2_42, is_out_eval)));
                let wdb3_42 = gb.mul(w_db[3], sw42);
                acc.const_terms.push((P128::NEG_ONE, gb.mul(wdb3_42, grp_eval)));
                for j in 0..3 {
                    let b = 4 * j;
                    col_db[b].push((4 + j, P128::NEG_ONE, sw42));
                    col_db[b + 1].push((4 + j, P128::ZERO - p65536, sw42));
                    col_db[b + 2].push((4 + j, P128::ZERO - p_2p32, sw42));
                    col_db[b + 3].push((4 + j, P128::ZERO - p_2p48, sw42));
                }
            }
            TableId::MicroVm => {
                // Leaf 0: ROM
                let sw0 = sw_vec[0];
                seg_num_c_terms.push((P128::ONE, sw0));
                col_num[1].push((P128::NEG_ONE, sw0));
                seg_gamma_terms.push((P128::ONE, sw0));
                seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_ROM), sw0));
                col_db[0].push((1, P128::NEG_ONE, sw0));
                col_db[0].push((2, P128::ZERO, sw0)); // unused placeholder
                acc.const_terms.push((P128::ZERO - P128::from_u64(32), gb.mul(w_db[2], sw0)));
                col_db[1].push((2, P128::from_u64(32), sw0));
                col_db[20].push((2, P128::from_u64(32), sw0));
                col_db[21].push((2, P128::from_u64(24), sw0));
                col_db[22].push((2, P128::from_u64(16), sw0));
                col_db[23].push((2, P128::from_u64(8), sw0));
                col_db[24].push((2, P128::NEG_ONE, sw0));
                col_db[25].push((2, P128::ZERO - P128::TWO, sw0));
                col_db[26].push((2, P128::ZERO - P128::from_u64(4), sw0));
                col_db[27].push((2, P128::ZERO - p_2p6, sw0));
                col_db[28].push((2, P128::ZERO - p_2p9, sw0));
                col_db[29].push((2, P128::ZERO - p_2p12, sw0));
                col_db[30].push((2, P128::ZERO - p_2p15, sw0));

                // Leaf 1: SEP_BUS1
                let sw1 = sw_vec[1];
                col_num[22].push((P128::ONE, sw1));
                col_num[23].push((P128::ONE, sw1));
                seg_gamma_terms.push((P128::ONE, sw1));
                seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_BUS1), sw1));
                col_db[41].push((1, P128::NEG_ONE, sw1));
                for i in 0..9 {
                    col_db[31 + i].push((2 + i, P128::NEG_ONE, sw1));
                }
                col_db[30].push((11, P128::NEG_ONE, sw1));

                // Leaves 2, 3, 7
                for (leaf_idx, lane) in [(2usize, 1usize), (3, 2), (7, 0)] {
                    let swl = sw_vec[leaf_idx];
                    seg_num_c_terms.push((P128::ONE, swl));
                    for c in [1usize, 20, 21, 22, 23, 42] {
                        col_num[c].push((P128::NEG_ONE, swl));
                    }
                    seg_gamma_terms.push((P128::ONE, swl));
                    seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_BUS1), swl));
                    col_db[41].push((1, P128::NEG_ONE, swl));
                    col_db[31 + lane].push((2, P128::NEG_ONE, swl));
                    col_db[34 + lane].push((5, P128::NEG_ONE, swl));
                    col_db[37 + lane].push((8, P128::NEG_ONE, swl));
                }

                // Leaf 4: MemOp
                let sw4 = sw_vec[4];
                col_num[42].push((P128::ONE, sw4));
                seg_gamma_terms.push((P128::ONE, sw4));
                seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_MEM_OP), sw4));
                col_db[40].push((1, P128::NEG_ONE, sw4));
                col_db[31].push((2, P128::NEG_ONE, sw4));
                col_db[32].push((3, P128::NEG_ONE, sw4));
                col_db[37].push((4, P128::NEG_ONE, sw4));
                col_db[38].push((5, P128::NEG_ONE, sw4));
                col_db[39].push((6, P128::NEG_ONE, sw4));

                // Leaf 5: KeccakIo
                let sw5 = sw_vec[5];
                col_num[43].push((P128::ONE, sw5));
                seg_gamma_terms.push((P128::ONE, sw5));
                seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_KECCAK_IO), sw5));
                col_db[34].push((1, P128::NEG_ONE, sw5));
                col_db[31].push((2, P128::NEG_ONE, sw5));
                col_db[30].push((3, P128::ZERO - p_inv_65536, sw5));
                col_db[35].push((3, p_inv_65536, sw5));
                col_db[36].push((3, p_inv_65536 * p256, sw5));
                col_db[37].push((4, P128::NEG_ONE, sw5));
                col_db[38].push((5, P128::NEG_ONE, sw5));
                col_db[39].push((6, P128::NEG_ONE, sw5));

                // Leaf 6: KeccakIo XOR8
                let sw6 = sw_vec[6];
                col_num[43].push((P128::ONE, sw6));
                add_xor8(&mut col_db, &mut seg_gamma_terms, &mut seg_den_c_terms, sw6, 35, 36, 33);
            }
            TableId::MemInit => {
                let addr_eval = lin_sum(
                    gb,
                    &(0..tau).map(|b| (P128::from_u64(1u64 << b), r_logup[b])).collect::<Vec<_>>(),
                    P128::ZERO,
                );
                let sw0 = sw_vec[0];
                seg_num_c_terms.push((P128::ONE, sw0));
                seg_gamma_terms.push((P128::ONE, sw0));
                seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_MEM), sw0));
                let wdb1_0 = gb.mul(w_db[1], sw0);
                acc.const_terms.push((P128::NEG_ONE, gb.mul(wdb1_0, addr_eval)));

                let sw1 = sw_vec[1];
                seg_num_c_terms.push((P128::NEG_ONE, sw1));
                seg_gamma_terms.push((P128::ONE, sw1));
                seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_MEM), sw1));
                let wdb1_1 = gb.mul(w_db[1], sw1);
                acc.const_terms.push((P128::NEG_ONE, gb.mul(wdb1_1, addr_eval)));
                col_db[0].push((2, P128::NEG_ONE, sw1));
                col_db[1].push((3, P128::NEG_ONE, sw1));
                col_db[2].push((4, P128::NEG_ONE, sw1));
                col_db[3].push((5, P128::NEG_ONE, sw1));
            }
            TableId::MemLog => {
                let sw0 = sw_vec[0];
                col_num[0].push((P128::NEG_ONE, sw0));
                seg_gamma_terms.push((P128::ONE, sw0));
                seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_MEM), sw0));
                col_db[2].push((1, P128::NEG_ONE, sw0));
                col_db[3].push((2, P128::NEG_ONE, sw0));
                col_db[5].push((3, P128::NEG_ONE, sw0));
                col_db[6].push((4, P128::NEG_ONE, sw0));
                col_db[7].push((5, P128::NEG_ONE, sw0));

                let sw1 = sw_vec[1];
                col_num[0].push((P128::ONE, sw1));
                seg_gamma_terms.push((P128::ONE, sw1));
                seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_MEM), sw1));
                col_db[2].push((1, P128::NEG_ONE, sw1));
                col_db[4].push((2, P128::NEG_ONE, sw1));
                col_db[8].push((3, P128::NEG_ONE, sw1));
                col_db[9].push((4, P128::NEG_ONE, sw1));
                col_db[10].push((5, P128::NEG_ONE, sw1));

                let sw2 = sw_vec[2];
                col_num[0].push((P128::NEG_ONE, sw2));
                seg_gamma_terms.push((P128::ONE, sw2));
                seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_MEM_OP), sw2));
                col_db[4].push((1, P128::NEG_ONE, sw2));
                col_db[1].push((2, P128::NEG_ONE, sw2));
                col_db[2].push((3, P128::NEG_ONE, sw2));
                col_db[8].push((4, P128::NEG_ONE, sw2));
                col_db[9].push((5, P128::NEG_ONE, sw2));
                col_db[10].push((6, P128::NEG_ONE, sw2));

                let sw3 = sw_vec[3];
                col_num[0].push((P128::ONE, sw3));
                add_xor8(&mut col_db, &mut seg_gamma_terms, &mut seg_den_c_terms, sw3, 11, 12, 14);

                let sw4 = sw_vec[4];
                col_num[0].push((P128::ONE, sw4));
                seg_gamma_terms.push((P128::ONE, sw4));
                seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_XOR8), sw4));
                acc.const_terms.push((
                    P128::ZERO - (P128::from_u64(248) * p256 + P128::from_u64(248) * p65536),
                    gb.mul(w_db[1], sw4),
                ));
                col_db[13].push((1, P128::ZERO - (P128::ONE + p256), sw4));
            }
            TableId::Clmul64 => {
                let mut li = 0usize;
                let sw0 = sw_vec[0];
                col_num[0].push((P128::NEG_ONE, sw0));
                seg_gamma_terms.push((P128::ONE, sw0));
                seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_CLMUL64), sw0));
                add_pack8(&mut col_db, 1, 1, P128::NEG_ONE, sw0);
                add_pack8(&mut col_db, 9, 2, P128::NEG_ONE, sw0);
                let lo_cols = [37, 110, 147, 152, 177, 182, 187, 192];
                let hi_cols = [179, 184, 189, 194, 169, 174, 144, 108];
                let mut m = P128::ONE;
                for k in 0..8 {
                    col_db[lo_cols[k]].push((3, P128::ZERO - m, sw0));
                    col_db[hi_cols[k]].push((4, P128::ZERO - m, sw0));
                    m *= p256;
                }
                li += 1;

                let a_m = [17, 19, 21, 23];
                let b_m = [18, 20, 22, 24];
                let a32 = [[1, 2, 3, 4], a_m, [5, 6, 7, 8]];
                let b32 = [[9, 10, 11, 12], b_m, [13, 14, 15, 16]];
                let mut a16 = [[[0usize; 2]; 3]; 3];
                let mut b16 = [[[0usize; 2]; 3]; 3];
                let mut xcol = 25usize;
                for blk in 0..3 {
                    a16[blk] = [[a32[blk][0], a32[blk][1]], [xcol, xcol + 1], [a32[blk][2], a32[blk][3]]];
                    xcol += 2;
                    b16[blk] = [[b32[blk][0], b32[blk][1]], [xcol, xcol + 1], [b32[blk][2], b32[blk][3]]];
                    xcol += 2;
                }
                let mut clc = 37usize;
                let mut qc = 109usize;
                let mut q16 = [[[0usize; 4]; 3]; 3];
                for blk in 0..3 {
                    for sub_b in 0..3 {
                        let u = a16[blk][sub_b];
                        let v = b16[blk][sub_b];
                        let pairs = [(u[0], v[0]), (u[0], v[1]), (u[1], v[0]), (u[1], v[1])];
                        let mut cl_res = [(0usize, 0usize); 4];
                        for (pi, &(ux, vx)) in pairs.iter().enumerate() {
                            let (lo_c, hi_c) = (clc, clc + 1);
                            clc += 2;
                            cl_res[pi] = (lo_c, hi_c);
                            col_num[0].push((P128::ONE, sw_vec[li]));
                            add_clmul8(&mut col_db, &mut seg_gamma_terms, &mut seg_den_c_terms, sw_vec[li], ux, vx, lo_c, hi_c);
                            li += 1;
                        }
                        let (l00, h00) = cl_res[0];
                        let (l01, h01) = cl_res[1];
                        let (l10, h10) = cl_res[2];
                        let (l11, h11) = cl_res[3];
                        let (t1, q1, t2, q2) = (qc, qc + 1, qc + 2, qc + 3);
                        qc += 4;
                        q16[blk][sub_b] = [l00, q1, q2, h11];
                        for (xa, xb, xc) in [(h00, l01, t1), (t1, l10, q1), (h01, h10, t2), (t2, l11, q2)] {
                            col_num[0].push((P128::ONE, sw_vec[li]));
                            add_xor8(&mut col_db, &mut seg_gamma_terms, &mut seg_den_c_terms, sw_vec[li], xa, xb, xc);
                            li += 1;
                        }
                    }
                }
                for k in 0..4 {
                    col_num[0].push((P128::ONE, sw_vec[li]));
                    add_xor8(&mut col_db, &mut seg_gamma_terms, &mut seg_den_c_terms, sw_vec[li], 1 + k, 5 + k, a_m[k]);
                    li += 1;
                    col_num[0].push((P128::ONE, sw_vec[li]));
                    add_xor8(&mut col_db, &mut seg_gamma_terms, &mut seg_den_c_terms, sw_vec[li], 9 + k, 13 + k, b_m[k]);
                    li += 1;
                }
                for blk in 0..3 {
                    for k in 0..2 {
                        col_num[0].push((P128::ONE, sw_vec[li]));
                        add_xor8(&mut col_db, &mut seg_gamma_terms, &mut seg_den_c_terms, sw_vec[li], a16[blk][0][k], a16[blk][2][k], a16[blk][1][k]);
                        li += 1;
                        col_num[0].push((P128::ONE, sw_vec[li]));
                        add_xor8(&mut col_db, &mut seg_gamma_terms, &mut seg_den_c_terms, sw_vec[li], b16[blk][0][k], b16[blk][2][k], b16[blk][1][k]);
                        li += 1;
                    }
                }
                let mut rc = 145usize;
                let mut r32 = [[0usize; 8]; 3];
                for blk in 0..3 {
                    let ql = q16[blk][0];
                    let qm = q16[blk][1];
                    let qh = q16[blk][2];
                    let (v0, u0, r2, w0, r4, v1, u1, r3, w1, r5) =
                        (rc, rc + 1, rc + 2, rc + 3, rc + 4, rc + 5, rc + 6, rc + 7, rc + 8, rc + 9);
                    rc += 10;
                    for (xa, xb, xc) in [
                        (ql[2], qh[0], v0), (ql[0], qm[0], u0), (v0, u0, r2), (qm[2], qh[2], w0), (v0, w0, r4),
                        (ql[3], qh[1], v1), (ql[1], qm[1], u1), (v1, u1, r3), (qm[3], qh[3], w1), (v1, w1, r5),
                    ] {
                        col_num[0].push((P128::ONE, sw_vec[li]));
                        add_xor8(&mut col_db, &mut seg_gamma_terms, &mut seg_den_c_terms, sw_vec[li], xa, xb, xc);
                        li += 1;
                    }
                    r32[blk] = [ql[0], ql[1], r2, r3, r4, r5, qh[2], qh[3]];
                }
                for j in 0..4 {
                    let (w, u, o4, z, o8) = (rc, rc + 1, rc + 2, rc + 3, rc + 4);
                    rc += 5;
                    for (xa, xb, xc) in [
                        (r32[0][4 + j], r32[2][j], w),
                        (r32[0][j], r32[1][j], u),
                        (w, u, o4),
                        (r32[1][4 + j], r32[2][4 + j], z),
                        (w, z, o8),
                    ] {
                        col_num[0].push((P128::ONE, sw_vec[li]));
                        add_xor8(&mut col_db, &mut seg_gamma_terms, &mut seg_den_c_terms, sw_vec[li], xa, xb, xc);
                        li += 1;
                    }
                }
            }
            TableId::Xor64 => {
                let sw0 = sw_vec[0];
                col_num[0].push((P128::NEG_ONE, sw0));
                seg_gamma_terms.push((P128::ONE, sw0));
                seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_BUS1), sw0));
                acc.const_terms.push((P128::ZERO - P128::from_u64(BUS1_TAG_XOR64), gb.mul(w_db[1], sw0)));
                add_pack8(&mut col_db, 1, 2, P128::NEG_ONE, sw0);
                add_pack8(&mut col_db, 9, 5, P128::NEG_ONE, sw0);
                add_pack8(&mut col_db, 17, 8, P128::NEG_ONE, sw0);
                for k in 0..8 {
                    let swk = sw_vec[1 + k];
                    col_num[0].push((P128::ONE, swk));
                    add_xor8(&mut col_db, &mut seg_gamma_terms, &mut seg_den_c_terms, swk, 1 + k, 9 + k, 17 + k);
                }
            }
            TableId::F192Mul => {
                let mut li = 0usize;
                let sw0 = sw_vec[0];
                col_num[0].push((P128::NEG_ONE, sw0));
                seg_gamma_terms.push((P128::ONE, sw0));
                seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_BUS1), sw0));
                acc.const_terms.push((P128::ZERO - P128::from_u64(BUS1_TAG_F192_MUL), gb.mul(w_db[1], sw0)));
                add_pack8(&mut col_db, 1, 2, P128::NEG_ONE, sw0);
                add_pack8(&mut col_db, 9, 3, P128::NEG_ONE, sw0);
                add_pack8(&mut col_db, 17, 4, P128::NEG_ONE, sw0);
                add_pack8(&mut col_db, 25, 5, P128::NEG_ONE, sw0);
                add_pack8(&mut col_db, 33, 6, P128::NEG_ONE, sw0);
                add_pack8(&mut col_db, 41, 7, P128::NEG_ONE, sw0);
                add_pack8(&mut col_db, 289 + 24, 8, P128::NEG_ONE, sw0);
                add_pack8(&mut col_db, 321 + 24, 9, P128::NEG_ONE, sw0);
                add_pack8(&mut col_db, 353 + 24, 10, P128::NEG_ONE, sw0);
                li += 1;

                macro_rules! x64_w {
                    ($li:expr, $ba:expr, $bb:expr, $bc:expr) => {{
                        for k in 0..8 {
                            let swk = sw_vec[$li];
                            col_num[0].push((P128::ONE, swk));
                            add_xor8(&mut col_db, &mut seg_gamma_terms, &mut seg_den_c_terms, swk, $ba + k, $bb + k, $bc + k);
                            $li += 1;
                        }
                    }};
                }
                x64_w!(li, 1, 9, 49);
                x64_w!(li, 25, 33, 57);
                x64_w!(li, 1, 17, 65);
                x64_w!(li, 25, 41, 73);
                x64_w!(li, 9, 17, 81);
                x64_w!(li, 33, 41, 89);

                let pa_b = [1, 9, 17, 49, 65, 81];
                let pb_b = [25, 33, 41, 57, 73, 89];
                for pi in 0..6 {
                    let sw = sw_vec[li];
                    col_num[0].push((P128::ONE, sw));
                    seg_gamma_terms.push((P128::ONE, sw));
                    seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_CLMUL64), sw));
                    add_pack8(&mut col_db, pa_b[pi], 1, P128::NEG_ONE, sw);
                    add_pack8(&mut col_db, pb_b[pi], 2, P128::NEG_ONE, sw);
                    add_pack8(&mut col_db, 97 + 16 * pi, 3, P128::NEG_ONE, sw);
                    add_pack8(&mut col_db, 97 + 16 * pi + 8, 4, P128::NEG_ONE, sw);
                    li += 1;
                }
                for (ba, bb, bc) in [
                    (97, 113, 193), (129, 177, 201), (97, 177, 209), (193, 201, 217), (209, 145, 225), (193, 161, 233),
                    (105, 121, 241), (137, 185, 249), (105, 185, 257), (241, 249, 265), (257, 153, 273), (241, 169, 281),
                ] {
                    x64_w!(li, ba, bb, bc);
                }
                for (lo_b, hi_b, tb) in [(217, 265, 289), (225, 273, 321), (233, 281, 353)] {
                    let swt = sw_vec[li];
                    col_num[0].push((P128::ONE, swt));
                    seg_gamma_terms.push((P128::ONE, swt));
                    seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_RED_TOP), swt));
                    col_db[hi_b + 7].push((1, P128::NEG_ONE, swt));
                    col_db[tb + 9].push((1, P128::ZERO - p256, swt));
                    col_db[tb + 1].push((1, P128::ZERO - p65536, swt));
                    li += 1;

                    let swx = sw_vec[li];
                    col_num[0].push((P128::ONE, swx));
                    add_xor8(&mut col_db, &mut seg_gamma_terms, &mut seg_den_c_terms, swx, hi_b, tb + 1, tb);
                    li += 1;

                    let sw0s = sw_vec[li];
                    col_num[0].push((P128::ONE, sw0s));
                    seg_gamma_terms.push((P128::ONE, sw0s));
                    seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_RED_STEP), sw0s));
                    col_db[tb].push((1, P128::NEG_ONE, sw0s));
                    col_db[tb + 2].push((1, P128::ZERO - p256, sw0s));
                    col_db[tb + 10].push((1, P128::ZERO - p65536, sw0s));
                    li += 1;

                    for m in 1..7 {
                        let sws = sw_vec[li];
                        col_num[0].push((P128::ONE, sws));
                        seg_gamma_terms.push((P128::ONE, sws));
                        seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_RED_STEP), sws));
                        col_db[hi_b + m].push((1, P128::NEG_ONE, sws));
                        col_db[tb + 2 + m].push((1, P128::ZERO - p256, sws));
                        col_db[tb + 10 + m].push((1, P128::ZERO - p65536, sws));
                        li += 1;
                    }
                    let swx2 = sw_vec[li];
                    col_num[0].push((P128::ONE, swx2));
                    add_xor8(&mut col_db, &mut seg_gamma_terms, &mut seg_den_c_terms, swx2, lo_b, tb + 2, tb + 24);
                    li += 1;
                    for m in 1..8 {
                        let swa = sw_vec[li];
                        col_num[0].push((P128::ONE, swa));
                        add_xor8(&mut col_db, &mut seg_gamma_terms, &mut seg_den_c_terms, swa, tb + 2 + m, tb + 10 + m - 1, tb + 17 + m - 1);
                        li += 1;
                        let swb = sw_vec[li];
                        col_num[0].push((P128::ONE, swb));
                        add_xor8(&mut col_db, &mut seg_gamma_terms, &mut seg_den_c_terms, swb, lo_b + m, tb + 17 + m - 1, tb + 24 + m);
                        li += 1;
                    }
                }
            }
            TableId::F192MulEk => {
                let sw0 = sw_vec[0];
                col_num[0].push((P128::NEG_ONE, sw0));
                seg_gamma_terms.push((P128::ONE, sw0));
                seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_BUS1), sw0));
                acc.const_terms.push((P128::ZERO - P128::from_u64(BUS1_TAG_F192_MUL_EK), gb.mul(w_db[1], sw0)));
                col_db[1].push((2, P128::NEG_ONE, sw0));
                col_db[2].push((3, P128::NEG_ONE, sw0));
                col_db[3].push((4, P128::NEG_ONE, sw0));
                col_db[4].push((5, P128::NEG_ONE, sw0));
                col_db[5].push((8, P128::NEG_ONE, sw0));
                col_db[6].push((9, P128::NEG_ONE, sw0));
                col_db[7].push((10, P128::NEG_ONE, sw0));
                for l in 0..3 {
                    let swl = sw_vec[1 + l];
                    col_num[0].push((P128::ONE, swl));
                    seg_gamma_terms.push((P128::ONE, swl));
                    seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_CLMUL64), swl));
                    col_db[1 + l].push((1, P128::NEG_ONE, swl));
                    col_db[4].push((2, P128::NEG_ONE, swl));
                    col_db[8 + 2 * l].push((3, P128::NEG_ONE, swl));
                    col_db[8 + 2 * l + 1].push((4, P128::NEG_ONE, swl));

                    let swr = sw_vec[4 + l];
                    col_num[0].push((P128::ONE, swr));
                    seg_gamma_terms.push((P128::ONE, swr));
                    seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_F64_REDUCE), swr));
                    col_db[8 + 2 * l].push((1, P128::NEG_ONE, swr));
                    col_db[8 + 2 * l + 1].push((2, P128::NEG_ONE, swr));
                    col_db[5 + l].push((3, P128::NEG_ONE, swr));
                }
            }
            TableId::F192Sq => {
                let sw0 = sw_vec[0];
                col_num[0].push((P128::NEG_ONE, sw0));
                seg_gamma_terms.push((P128::ONE, sw0));
                seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_BUS1), sw0));
                acc.const_terms.push((P128::ZERO - P128::from_u64(BUS1_TAG_F192_SQ), gb.mul(w_db[1], sw0)));
                col_db[1].push((2, P128::NEG_ONE, sw0));
                col_db[2].push((3, P128::NEG_ONE, sw0));
                col_db[3].push((4, P128::NEG_ONE, sw0));
                col_db[4].push((8, P128::NEG_ONE, sw0));
                col_db[5].push((9, P128::NEG_ONE, sw0));
                col_db[6].push((10, P128::NEG_ONE, sw0));
                let sq_out = [4, 7, 5];
                for l in 0..3 {
                    let swl = sw_vec[1 + l];
                    col_num[0].push((P128::ONE, swl));
                    seg_gamma_terms.push((P128::ONE, swl));
                    seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_BUS1), swl));
                    acc.const_terms.push((P128::ZERO - P128::from_u64(BUS1_TAG_F64_SQ), gb.mul(w_db[1], swl)));
                    col_db[1 + l].push((2, P128::NEG_ONE, swl));
                    col_db[sq_out[l]].push((8, P128::NEG_ONE, swl));
                }
                let sw4 = sw_vec[4];
                col_num[0].push((P128::ONE, sw4));
                seg_gamma_terms.push((P128::ONE, sw4));
                seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_BUS1), sw4));
                acc.const_terms.push((P128::ZERO - P128::from_u64(BUS1_TAG_XOR64), gb.mul(w_db[1], sw4)));
                col_db[7].push((2, P128::NEG_ONE, sw4));
                col_db[5].push((5, P128::NEG_ONE, sw4));
                col_db[6].push((8, P128::NEG_ONE, sw4));
            }
            TableId::F64Mul => {
                let sw0 = sw_vec[0];
                col_num[0].push((P128::NEG_ONE, sw0));
                seg_gamma_terms.push((P128::ONE, sw0));
                seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_BUS1), sw0));
                acc.const_terms.push((P128::ZERO - P128::from_u64(BUS1_TAG_F64_MUL), gb.mul(w_db[1], sw0)));
                col_db[1].push((2, P128::NEG_ONE, sw0));
                col_db[2].push((5, P128::NEG_ONE, sw0));
                col_db[5].push((8, P128::NEG_ONE, sw0));

                let sw1 = sw_vec[1];
                col_num[0].push((P128::ONE, sw1));
                seg_gamma_terms.push((P128::ONE, sw1));
                seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_CLMUL64), sw1));
                col_db[1].push((1, P128::NEG_ONE, sw1));
                col_db[2].push((2, P128::NEG_ONE, sw1));
                col_db[3].push((3, P128::NEG_ONE, sw1));
                col_db[4].push((4, P128::NEG_ONE, sw1));

                let sw2 = sw_vec[2];
                col_num[0].push((P128::ONE, sw2));
                seg_gamma_terms.push((P128::ONE, sw2));
                seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_F64_REDUCE), sw2));
                col_db[3].push((1, P128::NEG_ONE, sw2));
                col_db[4].push((2, P128::NEG_ONE, sw2));
                col_db[5].push((3, P128::NEG_ONE, sw2));
            }
            TableId::F64Sq => {
                let p2048 = P128::from_u64(1u64 << 11);
                let p2p19 = P128::from_u64(1u64 << 19);
                let p2p27 = P128::from_u64(1u64 << 27);
                let sw0 = sw_vec[0];
                col_num[0].push((P128::NEG_ONE, sw0));
                seg_gamma_terms.push((P128::ONE, sw0));
                seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_BUS1), sw0));
                acc.const_terms.push((P128::ZERO - P128::from_u64(BUS1_TAG_F64_SQ), gb.mul(w_db[1], sw0)));
                add_pack8(&mut col_db, 1, 2, P128::NEG_ONE, sw0);
                let out_cols = [30, 31, 33, 34, 36, 37, 39, 40];
                let mut m = P128::ONE;
                for k in 0..8 {
                    col_db[out_cols[k]].push((8, P128::ZERO - m, sw0));
                    m *= p256;
                }
                let mut c0 = [0usize; 8];
                let mut c1 = [0usize; 8];
                let mut c2 = [0usize; 4];
                for k in 0..8 {
                    let swk = sw_vec[1 + k];
                    col_num[0].push((P128::ONE, swk));
                    seg_gamma_terms.push((P128::ONE, swk));
                    seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_FIXED_SQ), swk));
                    acc.const_terms.push((P128::ZERO - P128::from_u64(k as u64), gb.mul(w_db[1], swk)));
                    col_db[1 + k].push((1, P128::ZERO - P128::from_u64(8), swk));
                    let (p0, p1, p2) = if k < 4 {
                        (9 + 2 * k, 9 + 2 * k + 1, None)
                    } else {
                        let b = 17 + 3 * (k - 4);
                        c2[k - 4] = b + 2;
                        (b, b + 1, Some(b + 2))
                    };
                    c0[k] = p0;
                    c1[k] = p1;
                    col_db[p0].push((1, P128::ZERO - p2048, swk));
                    col_db[p1].push((1, P128::ZERO - p2p19, swk));
                    if let Some(p2c) = p2 {
                        col_db[p2c].push((1, P128::ZERO - p2p27, swk));
                    }
                }
                let xors = [
                    (c0[0], c0[4], 29), (29, c2[3], 30), (c1[0], c1[4], 31),
                    (c0[1], c2[0], 32), (32, c0[5], 33), (c1[1], c1[5], 34),
                    (c0[2], c2[1], 35), (35, c0[6], 36), (c1[2], c1[6], 37),
                    (c0[3], c2[2], 38), (38, c0[7], 39), (c1[3], c1[7], 40),
                ];
                for (xi, &(xa, xb, xc)) in xors.iter().enumerate() {
                    let swx = sw_vec[9 + xi];
                    col_num[0].push((P128::ONE, swx));
                    add_xor8(&mut col_db, &mut seg_gamma_terms, &mut seg_den_c_terms, swx, xa, xb, xc);
                }
            }
            TableId::F64Reduce => {
                let mut li = 0usize;
                let sw0 = sw_vec[0];
                col_num[0].push((P128::NEG_ONE, sw0));
                seg_gamma_terms.push((P128::ONE, sw0));
                seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_F64_REDUCE), sw0));
                add_pack8(&mut col_db, 1, 1, P128::NEG_ONE, sw0);
                add_pack8(&mut col_db, 9, 2, P128::NEG_ONE, sw0);
                add_pack8(&mut col_db, 17 + 24, 3, P128::NEG_ONE, sw0);
                li += 1;
                let tb = 17usize;
                let swt = sw_vec[li];
                col_num[0].push((P128::ONE, swt));
                seg_gamma_terms.push((P128::ONE, swt));
                seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_RED_TOP), swt));
                col_db[9 + 7].push((1, P128::NEG_ONE, swt));
                col_db[tb + 9].push((1, P128::ZERO - p256, swt));
                col_db[tb + 1].push((1, P128::ZERO - p65536, swt));
                li += 1;
                let swx = sw_vec[li];
                col_num[0].push((P128::ONE, swx));
                add_xor8(&mut col_db, &mut seg_gamma_terms, &mut seg_den_c_terms, swx, 9, tb + 1, tb);
                li += 1;
                let sw0s = sw_vec[li];
                col_num[0].push((P128::ONE, sw0s));
                seg_gamma_terms.push((P128::ONE, sw0s));
                seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_RED_STEP), sw0s));
                col_db[tb].push((1, P128::NEG_ONE, sw0s));
                col_db[tb + 2].push((1, P128::ZERO - p256, sw0s));
                col_db[tb + 10].push((1, P128::ZERO - p65536, sw0s));
                li += 1;
                for m in 1..7 {
                    let sws = sw_vec[li];
                    col_num[0].push((P128::ONE, sws));
                    seg_gamma_terms.push((P128::ONE, sws));
                    seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_RED_STEP), sws));
                    col_db[9 + m].push((1, P128::NEG_ONE, sws));
                    col_db[tb + 2 + m].push((1, P128::ZERO - p256, sws));
                    col_db[tb + 10 + m].push((1, P128::ZERO - p65536, sws));
                    li += 1;
                }
                let swx2 = sw_vec[li];
                col_num[0].push((P128::ONE, swx2));
                add_xor8(&mut col_db, &mut seg_gamma_terms, &mut seg_den_c_terms, swx2, 1, tb + 2, tb + 24);
                li += 1;
                for m in 1..8 {
                    let swa = sw_vec[li];
                    col_num[0].push((P128::ONE, swa));
                    add_xor8(&mut col_db, &mut seg_gamma_terms, &mut seg_den_c_terms, swa, tb + 2 + m, tb + 10 + m - 1, tb + 17 + m - 1);
                    li += 1;
                    let swb = sw_vec[li];
                    col_num[0].push((P128::ONE, swb));
                    add_xor8(&mut col_db, &mut seg_gamma_terms, &mut seg_den_c_terms, swb, 1 + m, tb + 17 + m - 1, tb + 24 + m);
                    li += 1;
                }
            }
            TableId::U64Op => {
                let sw0 = sw_vec[0];
                col_num[0].push((P128::NEG_ONE, sw0));
                seg_gamma_terms.push((P128::ONE, sw0));
                seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_BUS1), sw0));
                acc.const_terms.push((P128::ZERO - P128::from_u64(BUS1_TAG_U64_OP), gb.mul(w_db[1], sw0)));
                col_db[5].push((2, P128::NEG_ONE, sw0));
                col_db[0].push((4, P128::ZERO - P128::from_u64(4), sw0));
                col_db[1].push((4, P128::from_u64(4), sw0));
                col_db[2].push((4, P128::from_u64(3), sw0));
                col_db[3].push((4, P128::TWO, sw0));
                col_db[4].push((4, P128::ONE, sw0));
                col_db[6].push((5, P128::NEG_ONE, sw0));
                col_db[8].push((8, P128::NEG_ONE, sw0));
                col_db[9].push((8, P128::NEG_ONE, sw0));
                col_db[7].push((11, P128::NEG_ONE, sw0));
                for p in 0..4 {
                    let swp = sw_vec[1 + p];
                    col_num[0].push((P128::ONE, swp));
                    add_xor8(&mut col_db, &mut seg_gamma_terms, &mut seg_den_c_terms, swp, 11 + 2 * p, 11 + 2 * p + 1, 19 + p);
                }
            }
            TableId::Shift64 => {
                let p2p70 = P128::from_u128(1u128 << 70);
                let p2p79 = P128::from_u128(1u128 << 79);
                let p2p88 = P128::from_u128(1u128 << 88);
                let p2p96 = P128::from_u128(1u128 << 96);
                let sw0 = sw_vec[0];
                col_num[0].push((P128::NEG_ONE, sw0));
                seg_gamma_terms.push((P128::ONE, sw0));
                seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_BUS1), sw0));
                acc.const_terms.push((P128::ZERO - P128::from_u64(BUS1_TAG_SHIFT64), gb.mul(w_db[1], sw0)));
                col_db[53].push((2, P128::NEG_ONE, sw0));
                col_db[52].push((4, P128::NEG_ONE, sw0));
                col_db[54].push((5, P128::NEG_ONE, sw0));
                col_db[55].push((6, P128::NEG_ONE, sw0));
                col_db[56].push((8, P128::NEG_ONE, sw0));
                col_db[57].push((9, P128::NEG_ONE, sw0));
                col_db[1].push((11, P128::NEG_ONE, sw0));

                let sw1 = sw_vec[1];
                col_num[0].push((P128::ONE, sw1));
                seg_gamma_terms.push((P128::ONE, sw1));
                seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_SHIFT_CONST), sw1));
                col_db[1].push((1, P128::NEG_ONE, sw1));
                col_db[2].push((1, P128::ZERO - p_2p6, sw1));
                col_db[3].push((1, P128::ZERO - p2p70, sw1));
                col_db[4].push((1, P128::ZERO - p2p79, sw1));
                col_db[5].push((1, P128::ZERO - p2p88, sw1));
                col_db[6].push((1, P128::ZERO - p2p96, sw1));

                for p in 0..4 {
                    let swa = sw_vec[2 + p];
                    col_num[0].push((P128::ONE, swa));
                    add_xor8(&mut col_db, &mut seg_gamma_terms, &mut seg_den_c_terms, swa, 7 + 2 * p, 7 + 2 * p + 1, 41 + p);
                    let swb = sw_vec[6 + p];
                    col_num[0].push((P128::ONE, swb));
                    add_xor8(&mut col_db, &mut seg_gamma_terms, &mut seg_den_c_terms, swb, 15 + 2 * p, 15 + 2 * p + 1, 45 + p);
                }

                let sw10 = sw_vec[10];
                col_num[0].push((P128::ONE, sw10));
                seg_gamma_terms.push((P128::ONE, sw10));
                seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_XOR8), sw10));
                acc.const_terms.push((P128::ZERO - p256 * p256, gb.mul(w_db[1], sw10)));
                col_db[39].push((1, P128::ZERO - (P128::ONE + p256), sw10));
                col_db[3].push((1, p256, sw10));
                col_db[49].push((1, P128::ZERO - p65536, sw10));

                let sw11 = sw_vec[11];
                col_num[0].push((P128::ONE, sw11));
                seg_gamma_terms.push((P128::ONE, sw11));
                seg_den_c_terms.push((P128::ZERO - P128::from_u64(SEP_XOR8), sw11));
                acc.const_terms.push((P128::ZERO - p256 * p256, gb.mul(w_db[1], sw11)));
                col_db[40].push((1, P128::ZERO - (P128::ONE + p256), sw11));
                col_db[4].push((1, p256, sw11));
                col_db[50].push((1, P128::ZERO - p65536, sw11));
            }
        }

        if !seg_gamma_terms.is_empty() {
            let sg = lin_sum(gb, &seg_gamma_terms, P128::ZERO);
            acc.const_terms.push((P128::ONE, gb.mul(sg, w_d_gamma)));
            sum_used_slice_w_terms.push((P128::ONE, sg));
            if matches!(
                tid,
                TableId::Clmul64
                    | TableId::F192Mul
                    | TableId::F192MulEk
                    | TableId::F192Sq
                    | TableId::F64Mul
                    | TableId::F64Sq
                    | TableId::F64Reduce
                    | TableId::U64Op
                    | TableId::Shift64
            ) {
                debug_assert_eq!(seg_gamma_terms.len(), sw_vec.len());
                col_num[0] = vec![(P128::ONE, sg), (P128::ZERO - P128::TWO, sw_vec[0])];
            }
        }
        if !seg_den_c_terms.is_empty() {
            let sdc = lin_sum(gb, &seg_den_c_terms, P128::ZERO);
            acc.const_terms.push((P128::ONE, gb.mul(sdc, w_den)));
        }
        if !seg_num_c_terms.is_empty() {
            let snc = lin_sum(gb, &seg_num_c_terms, P128::ZERO);
            acc.const_terms.push((P128::ONE, gb.mul(snc, w_num)));
        }

        let mut seg_main_terms = Vec::new();
        let mut by_k: [Vec<(P128, Wire)>; 12] = Default::default();
        let mut num_seg_hi_terms: Vec<(P128, Wire)> = Vec::new();
        for c in 0..cols.len() {
            let has_n = !col_num[c].is_empty();
            let has_d = col_db[c].iter().any(|x| !x.1.is_zero());
            if !has_n && !has_d {
                continue;
            }
            let eq_hi = acc.eq_eval_memo.get(gb, tau, MAIN_VARS - tau, cols[c] >> tau);
            let mut by_k_c: [Vec<(P128, Wire)>; 12] = Default::default();
            let mut n_active_k = 0usize;
            if has_d {
                for &(k, coeff, sw) in &col_db[c] {
                    if !coeff.is_zero() {
                        if by_k_c[k].is_empty() {
                            n_active_k += 1;
                        }
                        by_k_c[k].push((coeff, sw));
                    }
                }
            }
            let total_parts = (has_n as usize) + n_active_k;
            if total_parts >= 2 {
                let mut col_w_terms = Vec::with_capacity(total_parts);
                if has_n {
                    let cn = lin_sum(gb, &col_num[c], P128::ZERO);
                    col_w_terms.push((P128::ONE, gb.mul(w_num, cn)));
                }
                for k in 0..12 {
                    if !by_k_c[k].is_empty() {
                        let c_k = lin_sum(gb, &by_k_c[k], P128::ZERO);
                        col_w_terms.push((P128::ONE, gb.mul(w_db[k], c_k)));
                    }
                }
                let col_w = lin_sum(gb, &col_w_terms, P128::ZERO);
                seg_main_terms.push((P128::ONE, gb.mul(col_w, eq_hi)));
            } else {
                if has_n {
                    let cn = lin_sum(gb, &col_num[c], P128::ZERO);
                    num_seg_hi_terms.push((P128::ONE, gb.mul(cn, eq_hi)));
                }
                for k in 0..12 {
                    if !by_k_c[k].is_empty() {
                        let c_k = lin_sum(gb, &by_k_c[k], P128::ZERO);
                        by_k[k].push((P128::ONE, gb.mul(c_k, eq_hi)));
                    }
                }
            }
        }
        if !num_seg_hi_terms.is_empty() {
            let sn = lin_sum(gb, &num_seg_hi_terms, P128::ZERO);
            seg_main_terms.push((P128::ONE, gb.mul(sn, w_num)));
        }
        for k in 0..12 {
            if !by_k[k].is_empty() {
                let sk = lin_sum(gb, &by_k[k], P128::ZERO);
                seg_main_terms.push((P128::ONE, gb.mul(sk, w_db[k])));
            }
        }
        if !seg_main_terms.is_empty() {
            let sm = lin_sum(gb, &seg_main_terms, P128::ZERO);
            acc.main_terms.push((P128::ONE, gb.mul(sm, acc.eq_l[tau])));
        }
    }

    // Padding leaves (`logup_used_leaves..LOGUP_LEAVES`) have `num = 0, den = 1`
    let sum_used = lin_sum(gb, &sum_used_slice_w_terms, P128::ZERO);
    let unused_w = gb.sub(gb.one, sum_used);
    acc.const_terms.push((P128::ONE, gb.mul(w_den, unused_w)));

    acc.finalize(gb);
    (acc.w_fixed_val, acc.w_main_val, acc.w_aux_val, acc.const_sum)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::{NUM_PUB_GATES, execute_circuit_witness};
    use stage2_p128::keccak_gkr::KeccakGkrOutput;

    #[test]
    fn test_eval_acc_matches_stage2_ref() {
        let layout = VmS2Layout::build();
        let mut x = 0x1234_5678_9abc_def0u128;
        let mut next = || {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            P128::from_u128(x ^ (x >> 32))
        };
        let gkr_out = KeccakGkrOutput {
            r_z_out: std::array::from_fn(|_| next()),
            r_inst_out: std::array::from_fn(|_| next()),
            r_lane_out: std::array::from_fn(|_| next()),
            b_out_claim: next(),
            r_z_in: std::array::from_fn(|_| next()),
            r_inst_in: std::array::from_fn(|_| next()),
            r_lane_in: std::array::from_fn(|_| next()),
            b_in_claim: next(),
        };
        let pub_io: [u64; 16] = std::array::from_fn(|i| (i as u64 + 1) * 0x1111_2222);
        let gamma = next();
        let beta = next();
        let alpha_kec = next();
        let r_table_sc: Vec<P128> = (0..MAX_TABLE_TAU).map(|_| next()).collect();
        let r_logup: Vec<P128> = (0..LOGUP_DEPTH).map(|_| next()).collect();
        let r_eval: Vec<P128> = (0..MAIN_VARS).map(|_| next()).collect();
        let w_num = next();
        let w_den = next();
        let w_bout = next();
        let w_bin = next();
        let gamma_eval = next();

        // Check full layout match against Stage 2 ref
        for include_upto in [layout.segments.len()] {
            let mut sub_layout = layout.clone();
            sub_layout.segments = layout
                .segments
                .iter()
                .enumerate()
                .filter(|&(i, s)| i < include_upto || TableId::ALL[s.table_id] == TableId::MicroVm)
                .map(|(_, s)| s.clone())
                .collect();
            let ref_vals = stage2_p128::stage2_air::debug_eval_acc_vals(
                &sub_layout,
                &gkr_out,
                &pub_io,
                gamma,
                beta,
                alpha_kec,
                &r_table_sc,
                &r_logup,
                &r_eval,
                w_num,
                w_den,
                w_bout,
                w_bin,
                gamma_eval,
            );
            let mut gb = GateBuilder::new();
            let cw = |gb: &mut GateBuilder, v: P128| gb.constant(v);
            let r_inst_out_w: [Wire; INST_VARS] = gkr_out.r_inst_out.map(|v| cw(&mut gb, v));
            let r_lane_out_w: [Wire; 5] = gkr_out.r_lane_out.map(|v| cw(&mut gb, v));
            let r_z_out_w: [Wire; Z_VARS] = gkr_out.r_z_out.map(|v| cw(&mut gb, v));
            let r_inst_in_w: [Wire; INST_VARS] = gkr_out.r_inst_in.map(|v| cw(&mut gb, v));
            let r_lane_in_w: [Wire; 5] = gkr_out.r_lane_in.map(|v| cw(&mut gb, v));
            let r_z_in_w: [Wire; Z_VARS] = gkr_out.r_z_in.map(|v| cw(&mut gb, v));
            let pub_io_w: [Wire; 16] = pub_io.map(|v| cw(&mut gb, P128::from_u64(v)));
            let gamma_w = cw(&mut gb, gamma);
            let beta_w = cw(&mut gb, beta);
            let alpha_kec_w = cw(&mut gb, alpha_kec);
            let r_table_sc_w: Vec<Wire> = r_table_sc.iter().map(|&v| cw(&mut gb, v)).collect();
            let r_logup_w: Vec<Wire> = r_logup.iter().map(|&v| cw(&mut gb, v)).collect();
            let r_eval_w: Vec<Wire> = r_eval.iter().map(|&v| cw(&mut gb, v)).collect();
            let w_num_w = cw(&mut gb, w_num);
            let w_den_w = cw(&mut gb, w_den);
            let w_bout_w = cw(&mut gb, w_bout);
            let w_bin_w = cw(&mut gb, w_bin);
            let gamma_eval_w = cw(&mut gb, gamma_eval);
            let n_ce = stage2_p128::stage2_air::expected_table_col_evals_len(&sub_layout);
            let gamma_pows_w = powers_gb(&mut gb, gamma_eval_w, n_ce + 22);
            let (wf, wm, wa, cs) = accumulate_s2_eval_terms_gb(
                &mut gb,
                &sub_layout,
                &r_inst_out_w,
                &r_lane_out_w,
                &r_z_out_w,
                &r_inst_in_w,
                &r_lane_in_w,
                &r_z_in_w,
                &pub_io_w,
                gamma_w,
                beta_w,
                alpha_kec_w,
                &r_table_sc_w,
                &r_logup_w,
                r_eval_w,
                w_num_w,
                w_den_w,
                w_bout_w,
                w_bin_w,
                &gamma_pows_w,
            );
            let rw0 = cw(&mut gb, ref_vals[0]);
            let rw1 = cw(&mut gb, ref_vals[1]);
            let rw2 = cw(&mut gb, ref_vals[2]);
            let rw3 = cw(&mut gb, ref_vals[3]);
            let df = gb.sub(wf, rw0);
            let dm = gb.sub(wm, rw1);
            let da = gb.sub(wa, rw2);
            let dc = gb.sub(cs, rw3);
            let circuit = gb.finalize();
            let wit = execute_circuit_witness(&circuit, &[0u64; NUM_PUB_GATES], &[]);
            let read_w = |w: Wire| wit.gate_vals[(w.0 - crate::circuit::WIRE_GATE_BASE) as usize][2];
            let (ef, em, ea, ec) = (read_w(df), read_w(dm), read_w(da), read_w(dc));
            if ef != P128::ZERO || em != P128::ZERO || ea != P128::ZERO || ec != P128::ZERO {
                let tag = if include_upto == 0 {
                    "MicroVm_only".to_string()
                } else {
                    format!(
                        "seg[{}]={:?} (tau={})",
                        include_upto - 1,
                        TableId::ALL[layout.segments[include_upto - 1].table_id],
                        layout.segments[include_upto - 1].tau
                    )
                };
                panic!("MISMATCH at include_upto={include_upto} ({tag}): d_fixed={ef:?} d_main={em:?} d_aux={ea:?} d_const={ec:?}");
            }
        }
        println!("ALL 4 eval_acc values MATCHED Stage 2 ref!");
    }
}
