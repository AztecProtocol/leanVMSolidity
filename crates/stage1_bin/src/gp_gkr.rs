//! 3-tree Radix-4 Grand-Product GKR (`push`, `pull`, `count`, depth `21`) + framework/bus decomposition.

use crate::field_ops::{OpCounter, verify_sumcheck};
use crate::layout::{
    BUS_BITS, BYTECODE_FINAL_COUNTERS, Coord, Form, GLOBAL_COLUMN_BASES, MEMORY_0, MEMORY_1, MEMORY_2,
    MEMORY_FINAL_COUNTERS, N_TABLES, SEP_BYTECODE, SEP_MEM, SEP_STATE, Stage1Layout, build_bus_layout, gpow,
    table_padding,
};
use crate::transcript::{ProverTranscript, VerifierTranscript};
use primitives::cast_slice;
use primitives::field::{Acc8, F64, F64x8, F192, F192x8, mul_by_g};
use primitives::multilinear::{eq_table, interp};
use std::collections::HashMap;
use std::ops::Range;

pub const N_BUS_TREES: usize = 3;

const G_POWERS_8: [F64; 8] = {
    let mut p = [F64::ONE; 8];
    let mut i = 1;
    while i < 8 {
        p[i] = mul_by_g(p[i - 1]);
        i += 1;
    }
    p
};

#[inline(always)]
fn g_pow_u32(k: u32) -> F64 {
    F64(isa::g_pow(k))
}

#[inline(always)]
fn load_k8(slice: &[F64], at: usize, valid: usize) -> F64x8 {
    if at >= slice.len() || valid == 0 {
        return F64x8::ZERO;
    }
    let avail = valid.min(slice.len() - at);
    if avail >= 8 {
        F64x8::load(&slice[at..at + 8])
    } else {
        let mut arr = [F64::ZERO; 8];
        arr[..avail].copy_from_slice(&slice[at..at + avail]);
        F64x8::from_array(&arr)
    }
}

#[inline(always)]
fn load_e8(slice: &[F192], at: usize) -> F192x8 {
    if at >= slice.len() {
        return F192x8::ZERO;
    }
    let avail = slice.len() - at;
    if avail >= 8 {
        F192x8::load(&slice[at..at + 8])
    } else {
        let mut arr = [F192::ZERO; 8];
        arr[..avail].copy_from_slice(&slice[at..at + avail]);
        F192x8::from_array(&arr)
    }
}

/// Split `eq` table (`LO_BITS = 10`, fits in L1 cache).
struct SplitEq {
    lo: Vec<F192>,
    hi: Vec<F192>,
    lo_bits: usize,
}

impl SplitEq {
    const LO_BITS: usize = 10;

    fn new(point: &[F192]) -> Self {
        let lo_bits = point.len().min(Self::LO_BITS);
        Self {
            lo: eq_table(&point[..lo_bits]),
            hi: eq_table(&point[lo_bits..]),
            lo_bits,
        }
    }

    #[inline(always)]
    fn lanes(&self, k: usize) -> F192x8 {
        let block = (8 * k) >> self.lo_bits;
        let at = (8 * k) & (self.lo.len() - 1);
        match (self.hi.get(block), self.lo.get(at..at + 8)) {
            (Some(&hi), Some(lo)) => F192x8::load(lo) * F192x8::splat(hi),
            (Some(&hi), None) => {
                F192x8::from_array(&std::array::from_fn(|p| self.lo.get(at + p).map_or(F192::ZERO, |&lo| lo * hi)))
            }
            (None, _) => F192x8::ZERO,
        }
    }
}

pub(crate) fn eq_sums(point: &[F192], columns: &[&[F64]]) -> Vec<F192> {
    let SplitEq { lo, hi, lo_bits } = SplitEq::new(point);
    let row = |h: usize| -> Vec<F192> {
        let z0 = h << lo_bits;
        let sum_col = |column: &[F64]| -> F192 {
            (0..lo.len().div_ceil(8))
                .fold(Acc8::ZERO, |acc, v| {
                    let i = 8 * v;
                    let z = z0 + i;
                    let values = load_k8(column, z, column.len().saturating_sub(z));
                    acc + load_e8(&lo, i).mul_base_unreduced(values)
                })
                .sum()
        };
        columns.iter().map(|&c| hi[h] * sum_col(c)).collect()
    };
    let add = |mut a: Vec<F192>, b: Vec<F192>| {
        for (x, y) in a.iter_mut().zip(b) {
            *x += y;
        }
        a
    };
    if hi.len() * lo.len() < 8 * 4096 {
        (0..hi.len()).map(row).fold(vec![F192::ZERO; columns.len()], add)
    } else {
        parallel::map_reduce(hi.len(), || vec![F192::ZERO; columns.len()], row, add)
    }
}

type Ones = Vec<Range<usize>>;

fn coarsen(ones: &[Range<usize>], by: usize) -> Ones {
    ones.iter()
        .map(|r| r.start.div_ceil(by)..r.end / by)
        .filter(|r| !r.is_empty())
        .collect()
}

fn known_ones(ones: &[Range<usize>], from: usize, len: usize) -> bool {
    let idx = ones.partition_point(|r| r.start <= from);
    idx > 0 && from + len <= ones[idx - 1].end
}

fn radix4_products(values: &[F192], ones: &[Range<usize>]) -> Vec<F192> {
    let n_groups = values.len().div_ceil(4);
    let padded = |i: usize| values.get(i).copied().unwrap_or(F192::ONE);
    let chunk = (n_groups / 256).max(1024);
    parallel::map_collect(n_groups.div_ceil(chunk), |t| {
        let s = t * chunk;
        let e = ((t + 1) * chunk).min(n_groups);
        let mut out = vec![F192::ONE; e - s];
        for (j, g) in (s..e).enumerate() {
            if !known_ones(ones, g, 1) {
                out[j] = padded(4 * g) * padded(4 * g + 1) * padded(4 * g + 2) * padded(4 * g + 3);
            }
        }
        out
    })
    .into_iter()
    .flatten()
    .collect()
}

const GKR_GROUP: usize = 16;
type Messages = [[F192; 4]; N_BUS_TREES];

fn add_messages(a: Messages, b: Messages) -> Messages {
    std::array::from_fn(|t| std::array::from_fn(|c| a[t][c] + b[t][c]))
}

#[inline(always)]
fn padded_16(rows: &[F192], start: usize) -> [F192; 16] {
    if start + 16 <= rows.len() {
        rows[start..start + 16].try_into().unwrap()
    } else if start >= rows.len() {
        [F192::ONE; 16]
    } else {
        let mut out = [F192::ONE; 16];
        let avail = rows.len() - start;
        out[..avail].copy_from_slice(&rows[start..rows.len()]);
        out
    }
}

#[inline(always)]
fn padded_group(rows: &[F192], start: usize) -> [F192; 4 * GKR_GROUP] {
    if start + 4 * GKR_GROUP <= rows.len() {
        rows[start..start + 4 * GKR_GROUP].try_into().unwrap()
    } else if start >= rows.len() {
        [F192::ONE; 4 * GKR_GROUP]
    } else {
        let mut out = [F192::ONE; 4 * GKR_GROUP];
        let avail = rows.len() - start;
        out[..avail].copy_from_slice(&rows[start..rows.len()]);
        out
    }
}

#[inline(always)]
fn fold_rows_8(rows: &[F192], start: usize, r: F192x8, out: &mut [F192]) {
    for (i, out_chunk) in out.chunks_exact_mut(8).enumerate() {
        let pairs = padded_16(rows, start + 16 * i);
        let lo = F192x8::from_array(&std::array::from_fn(|l| pairs[8 * (l / 4) + (l % 4)]));
        let hi = F192x8::from_array(&std::array::from_fn(|l| pairs[8 * (l / 4) + 4 + (l % 4)]));
        let res = (lo + r * (lo + hi)).to_array();
        out_chunk.copy_from_slice(&res);
    }
}

#[inline(always)]
fn fold_group(rows: &[F192], k: usize, folds: &[F192x8], out: &mut [F192; 4 * GKR_GROUP]) {
    match *folds {
        [] => *out = padded_group(rows, 4 * GKR_GROUP * k),
        [r] => fold_rows_8(rows, 8 * GKR_GROUP * k, r, out),
        [r0, r1] => {
            let mut half = [F192::ONE; 8 * GKR_GROUP];
            fold_rows_8(rows, 16 * GKR_GROUP * k, r0, &mut half);
            fold_rows_8(&half, 0, r1, out);
        }
        _ => unreachable!(),
    }
}

#[inline(always)]
fn add_message(group: &[F192; 4 * GKR_GROUP], eq: F192x8, acc: &mut [Acc8; 4]) {
    let g: [F192x8; 8] = std::array::from_fn(|j| F192x8::from_array(&std::array::from_fn(|p| group[8 * p + j])));
    let a0 = eq * g[0];
    let d0 = eq * (g[0] + g[4]);
    let left0 = a0 * g[1];
    let left2 = d0 * (g[1] + g[5]);
    let left1 = (a0 + d0) * g[5] + left0 + left2;
    let right0 = g[2] * g[3];
    let right2 = (g[2] + g[6]) * (g[3] + g[7]);
    let right1 = g[6] * g[7] + right0 + right2;
    let c0 = left0.mul_unreduced(right0);
    let c4 = left2.mul_unreduced(right2);
    let middle = left1.mul_unreduced(right1);
    let at_one = (left0 + left1 + left2).mul_unreduced(right0 + right1 + right2);
    let cross_even = (left0 + left2).mul_unreduced(right0 + right2);
    let cross_high = (left1 + left2).mul_unreduced(right1 + right2);
    acc[0] += c0 + at_one;
    acc[1] += cross_even + c0 + c4 + middle;
    acc[2] += cross_high + middle + c4;
    acc[3] += c4;
}

struct GkrLayer {
    rows: [Vec<F192>; N_BUS_TREES],
    ones: [Ones; N_BUS_TREES],
    spare: [Vec<F192>; N_BUS_TREES],
    pending: Option<F192>,
}

impl GkrLayer {
    fn new(levels: [(Vec<F192>, Ones); N_BUS_TREES]) -> Self {
        let [a, b, c] = levels;
        Self {
            rows: [a.0, b.0, c.0],
            ones: [a.1, b.1, c.1],
            spare: Default::default(),
            pending: None,
        }
    }

    fn folds(&self, r: Option<F192>) -> Vec<F192x8> {
        self.pending.into_iter().chain(r).map(F192x8::splat).collect()
    }

    fn messages(&self, eq: &SplitEq) -> Messages {
        let folds = self.folds(None);
        let span = GKR_GROUP << folds.len();
        let groups = self.rows.each_ref().map(|rows| rows.len().div_ceil(4 * span));
        let first: [usize; N_BUS_TREES] = std::array::from_fn(|t| groups[..t].iter().sum());
        let total: usize = groups.iter().sum();
        let chunk = (total / 256).max(64);
        parallel::map_reduce(
            total.div_ceil(chunk),
            || [[F192::ZERO; 4]; N_BUS_TREES],
            |task| {
                std::array::from_fn(|t| {
                    let mut acc = [Acc8::ZERO; 4];
                    let start = (task * chunk).max(first[t]) - first[t];
                    let end = ((task + 1) * chunk).min(first[t] + groups[t]).saturating_sub(first[t]);
                    for k in start..end {
                        if !known_ones(&self.ones[t], span * k, span) {
                            let mut group = [F192::ONE; 4 * GKR_GROUP];
                            fold_group(&self.rows[t], k, &folds, &mut group);
                            add_message(&group, eq.lanes(k), &mut acc);
                        }
                    }
                    acc.map(Acc8::sum)
                })
            },
            add_messages,
        )
    }

    fn fold(&mut self, r: F192, next: Option<&SplitEq>) -> Messages {
        let folds = self.folds(Some(r));
        self.pending = None;
        let span = GKR_GROUP << folds.len();
        for (rows, spare) in self.rows.iter().zip(&mut self.spare) {
            let len = 4 * GKR_GROUP * rows.len().div_ceil(4 * span);
            if spare.len() < len {
                *spare = vec![F192::ONE; len];
            }
            spare.truncate(len);
        }
        let total_groups: usize = self.spare.iter().map(|s| s.len() / (4 * GKR_GROUP)).sum();
        let chunk = (total_groups / 256).max(64);
        let (rows, ones) = (&self.rows, &self.ones);
        let [s0, s1, s2] = self.spare.each_mut().map(|s| s.as_mut_slice());
        let messages = parallel::map_reduce_chunks_mut(
            [s0, s1, s2],
            [4 * GKR_GROUP * chunk; N_BUS_TREES],
            || [[F192::ZERO; 4]; N_BUS_TREES],
            |messages, task, outs| {
                for (t, out) in outs.into_iter().enumerate() {
                    let mut acc = [Acc8::ZERO; 4];
                    for (j, group_slice) in out.chunks_exact_mut(4 * GKR_GROUP).enumerate() {
                        let group: &mut [F192; 4 * GKR_GROUP] = group_slice.try_into().unwrap();
                        let k = task * chunk + j;
                        if known_ones(&ones[t], span * k, span) {
                            *group = [F192::ONE; 4 * GKR_GROUP];
                            continue;
                        }
                        fold_group(&rows[t], k, &folds, group);
                        if let Some(eq) = next {
                            add_message(group, eq.lanes(k), &mut acc);
                        }
                    }
                    for (m, a) in messages[t].iter_mut().zip(acc) {
                        *m += a.sum();
                    }
                }
            },
            add_messages,
        );
        std::mem::swap(&mut self.rows, &mut self.spare);
        for ones in &mut self.ones {
            *ones = coarsen(ones, 1 << folds.len());
        }
        messages
    }

    fn sumcheck(mut self, point: &[F192], lambda: F192, ps: &mut ProverTranscript) -> (Vec<F192>, [Vec<F192>; N_BUS_TREES]) {
        let rounds = point.len();
        let mut chi = Vec::with_capacity(rounds);
        let mut messages = match rounds {
            0 => [[F192::ZERO; 4]; N_BUS_TREES],
            _ => self.messages(&SplitEq::new(&point[1..])),
        };
        for j in 0..rounds {
            let mut coeffs: [F192; 4] = std::array::from_fn(|c| {
                messages.iter().rev().fold(F192::ZERO, |acc, m| m[c] + lambda * acc)
            });
            coeffs[0] = coeffs.iter().copied().sum();
            ps.add_scalars(&coeffs);
            let r = ps.sample();
            chi.push(r);
            let next = (j + 1 < rounds).then(|| SplitEq::new(&point[j + 2..]));
            messages = match (j, &next) {
                (0, Some(eq)) => {
                    self.pending = Some(r);
                    self.messages(eq)
                }
                _ => self.fold(r, next.as_ref()),
            };
        }
        (chi, self.rows)
    }
}

pub fn prove_products(
    leaves: [Vec<F192>; N_BUS_TREES],
    ones: [Ones; N_BUS_TREES],
    mu: usize,
    ps: &mut ProverTranscript,
) -> (Vec<F192>, [F192; N_BUS_TREES]) {
    assert!(leaves.iter().all(|t| !t.is_empty() && t.len() <= (1 << mu)));
    let mut trees = leaves.into_iter().zip(ones);
    let mut levels: [Vec<(Vec<F192>, Ones)>; N_BUS_TREES] = std::array::from_fn(|_| {
        let (lv, on) = trees.next().unwrap();
        let row_ones = |level: usize| coarsen(&on, 4 << (2 * level));
        let mut lvls = vec![(lv, row_ones(0))];
        while lvls.len() <= mu / 2 {
            let (vals, on_cur) = lvls.last().unwrap();
            let nxt = radix4_products(vals, on_cur);
            lvls.push((nxt, row_ones(lvls.len())));
        }
        lvls
    });

    let tops = levels.each_mut().map(|lvls| {
        let (mut top, _) = lvls.pop().unwrap();
        top.resize(1 << (mu % 2), F192::ONE);
        top
    });
    let roots: [F192; N_BUS_TREES] = tops.each_ref().map(|t| t.iter().copied().product());
    #[cfg(not(test))]
    assert_eq!(roots[0], roots[1], "push and pull grand products must match");
    ps.add_scalar(roots[0]);
    ps.add_scalar(roots[2]);

    let (mut point, mut values) = (Vec::new(), roots);
    if mu % 2 == 1 {
        let _: F192 = ps.sample();
        for top in &tops {
            ps.add_scalars(top);
        }
        let u = ps.sample();
        values = tops.each_ref().map(|top| interp(top[0], top[1], u));
        point = vec![u];
    }
    while !levels[0].is_empty() {
        let layer = GkrLayer::new(levels.each_mut().map(|lvls| lvls.pop().unwrap()));
        let lambda = ps.sample();
        let (chi, mut children) = layer.sumcheck(&point, lambda, ps);
        for ch in &mut children {
            ch.resize(4, F192::ONE);
            ps.add_scalars(ch);
        }
        let y = ps.samples(2);
        let (u0, u1) = (y[0], y[1]);
        values = children.each_ref().map(|c| interp(interp(c[0], c[1], u0), interp(c[2], c[3], u0), u1));
        point = [vec![u0, u1], chi].concat();
    }
    (point, values)
}

// ---- Leaf builder (supports single & paired deg-3 BusBlocks!) ----

enum Term<'a> {
    Col(usize),
    Prod2(usize, usize),
    Prod3(usize, usize, usize),
    Index,
    Public(&'a [F64]),
}

struct TupleFormula<'a> {
    constant: F192,
    terms: Vec<(Term<'a>, F192x8)>,
}

impl<'a> TupleFormula<'a> {
    fn from_coords(coords: &[Coord], weights: &[F192], beta: F192, public: &[&'a [F64]]) -> Self {
        let mut constant = beta;
        let mut raw_terms: Vec<(Term<'a>, F192)> = Vec::with_capacity(coords.len() * 2);
        for (c, &w) in coords.iter().zip(weights) {
            Self::add(c, w, public, &mut raw_terms, &mut constant);
        }
        Self {
            constant,
            terms: raw_terms.into_iter().map(|(t, w)| (t, F192x8::splat(w))).collect(),
        }
    }

    fn add(c: &Coord, w: F192, public: &[&'a [F64]], terms: &mut Vec<(Term<'a>, F192)>, constant: &mut F192) {
        if w == F192::ZERO {
            return;
        }
        match c {
            Coord::Const(v) => *constant += w.mul_base(*v),
            Coord::Col(i) => terms.push((Term::Col(*i), w)),
            Coord::GCol(i, k) => terms.push((Term::Col(*i), w.mul_base(g_pow_u32(*k)))),
            Coord::Prod(i, j, k) => terms.push((Term::Prod2(*i, *j), w.mul_base(g_pow_u32(*k)))),
            Coord::Prod3(i, j, l, k) => terms.push((Term::Prod3(*i, *j, *l), w.mul_base(g_pow_u32(*k)))),
            Coord::Index => terms.push((Term::Index, w)),
            Coord::Public(s) => terms.push((Term::Public(public[*s]), w)),
            Coord::Sum(cs) => {
                for sub in cs {
                    Self::add(sub, w, public, terms, constant);
                }
            }
        }
    }

    #[inline(always)]
    fn eval8(&self, cols: &[&[F64]], z: usize, n: usize) -> F192x8 {
        let sum = self.terms.iter().fold(Acc8::ZERO, |acc, (term, w)| {
            let v = match *term {
                Term::Col(i) => load_k8(cols[i], z, n),
                Term::Prod2(i, j) => load_k8(cols[i], z, n) * load_k8(cols[j], z, n),
                Term::Prod3(i, j, l) => load_k8(cols[i], z, n) * load_k8(cols[j], z, n) * load_k8(cols[l], z, n),
                Term::Index => F64x8::splat(g_pow_u32(z as u32)) * F64x8::from_array(&G_POWERS_8),
                Term::Public(p) => load_k8(p, z, n),
            };
            acc + w.mul_base_unreduced(v)
        });
        sum.reduce() + F192x8::splat(self.constant)
    }
}

struct BlockFormula<'a> {
    offset: usize,
    size: usize,
    rows: usize,
    f0: TupleFormula<'a>,
    f1: Option<TupleFormula<'a>>,
}

impl<'a> BlockFormula<'a> {
    fn leaves(&self, cols: &[&[F64]], z: usize) -> [F192; 8] {
        if z >= self.rows {
            return [F192::ONE; 8];
        }
        let n = self.rows - z;
        let v0 = self.f0.eval8(cols, z, n);
        let prod = match &self.f1 {
            Some(f1) => v0 * f1.eval8(cols, z, n),
            None => v0,
        };
        let mut out = prod.to_array();
        if n < 8 {
            out[n..].fill(F192::ONE);
        }
        out
    }
}

fn build_side_leaves(
    blocks: &[crate::layout::BusBlock],
    offsets: &[usize],
    cols: &[&[F64]],
    alpha: &[F192],
    beta: F192,
    public: &[&[F64]],
) -> (Vec<F192>, Ones) {
    let mut formulas: Vec<BlockFormula> = blocks
        .iter()
        .zip(offsets)
        .map(|(b, &offset)| {
            let f0 = TupleFormula::from_coords(&b.tuples[0], alpha, beta, public);
            let f1 = b.tuples.get(1).map(|t| TupleFormula::from_coords(t, alpha, beta, public));
            BlockFormula {
                offset,
                size: 1 << b.log_rows,
                rows: b.rows,
                f0,
                f1,
            }
        })
        .collect();
    formulas.sort_unstable_by_key(|f| f.offset);
    let len: usize = formulas.iter().map(|f| f.size).sum();
    let at = |i: usize| &formulas[formulas.partition_point(|f| f.offset <= i) - 1];
    let mut leaves: Vec<F192> = parallel::map_collect(len.div_ceil(8), |k| {
        let f = at(8 * k);
        if f.size >= 8 {
            f.leaves(cols, 8 * k - f.offset)
        } else {
            std::array::from_fn(|i| {
                let z = 8 * k + i;
                if z < len {
                    let fb = at(z);
                    fb.leaves(cols, z - fb.offset)[0]
                } else {
                    F192::ONE
                }
            })
        }
    })
    .into_iter()
    .flatten()
    .collect();
    leaves.truncate(len);

    let mut runs: Ones = blocks
        .iter()
        .zip(offsets)
        .filter(|(b, _)| b.rows < (1 << b.log_rows))
        .map(|(b, &off)| off + b.rows..off + (1 << b.log_rows))
        .collect();
    runs.sort_unstable_by_key(|r| r.start);
    (leaves, runs)
}

#[derive(Clone, Debug)]
pub struct ColumnClaim {
    pub col: usize,
    pub point: Vec<F192>,
    pub value: F192,
}

pub struct BusProof {
    pub claims: Vec<ColumnClaim>,
    pub point: Vec<F192>,
    /// `forms[tree][table]` with local column indices (`0..TABLE_WIDTHS[t]`).
    pub forms: [Vec<Form>; N_BUS_TREES],
}

fn shift_form_to_local(global_form: &Form, base: usize) -> Form {
    let mut out = Form::default();
    for (m, &c) in &global_form.terms {
        let local_m: Vec<usize> = m.iter().map(|&col| col - base).collect();
        out.terms.insert(local_m, c);
    }
    out
}

fn eval_bc_slots(stacked_bc: &[u64], zeta_lo: &[F192], weights: &[F192]) -> (Vec<F192>, F192) {
    let public: Vec<&[F64]> = cast_slice(stacked_bc)
        .chunks_exact(stacked_bc.len() >> BUS_BITS)
        .collect();
    let evals = eq_sums(zeta_lo, &public[3..16]);
    let mut slots = vec![F192::ZERO; 1 << BUS_BITS];
    slots[3..16].copy_from_slice(&evals);
    let share: F192 = weights.iter().zip(&slots).map(|(&w, &p)| w * p).sum();
    (slots, share)
}

/// Degree-2 product sumcheck matching `verify_sumcheck(..., count=3, &[None; BUS_BITS])`.
fn prove_deg2_product_sumcheck(ps: &mut ProverTranscript, mut a: Vec<F192>, mut b: Vec<F192>) -> (Vec<F192>, F192) {
    let vars = a.len().ilog2() as usize;
    let mut point = Vec::with_capacity(vars);
    for _ in 0..vars {
        let half = a.len() / 2;
        let mut c0 = F192::ZERO;
        let mut c2 = F192::ZERO;
        for i in 0..half {
            let (a0, a1) = (a[2 * i], a[2 * i + 1]);
            let (b0, b1) = (b[2 * i], b[2 * i + 1]);
            c0 += a0 * b0;
            c2 += (a0 + a1) * (b0 + b1);
        }
        ps.add_scalar(c0);
        ps.add_scalar(c2);
        let r = ps.sample();
        point.push(r);
        for i in 0..half {
            a[i] = interp(a[2 * i], a[2 * i + 1], r);
            b[i] = interp(b[2 * i], b[2 * i + 1], r);
        }
        a.truncate(half);
        b.truncate(half);
    }
    (point, b[0])
}

pub fn prove_bus_balance(
    layout: &Stage1Layout,
    cols: &[&[F64]],
    stacked_bc: &[u64],
    ps: &mut ProverTranscript,
) -> BusProof {
    let weights = ps.samples(1 << BUS_BITS);
    let beta = ps.sample();
    let mut count_weights = vec![F192::ZERO; 1 << BUS_BITS];
    count_weights[0] = F192::ONE;

    let p_lay = build_bus_layout(&layout.push);
    let q_lay = build_bus_layout(&layout.pull);
    let c_lay = build_bus_layout(&layout.count);

    let to_offsets = |lay: &crate::layout::BusLayout| -> Vec<usize> {
        lay.framework.iter().chain(&lay.tables).map(|&(off, _)| off).collect()
    };
    let p_off = to_offsets(&p_lay);
    let q_off = to_offsets(&q_lay);
    let c_off = to_offsets(&c_lay);

    let public: Vec<&[F64]> = cast_slice(stacked_bc)
        .chunks_exact(stacked_bc.len() >> BUS_BITS)
        .collect();

    let (p_leaves, p_ones) = build_side_leaves(&layout.push, &p_off, cols, &weights, beta, &public);
    let (q_leaves, q_ones) = build_side_leaves(&layout.pull, &q_off, cols, &weights, beta, &public);
    let (c_leaves, c_ones) = build_side_leaves(&layout.count, &c_off, cols, &count_weights, F192::ZERO, &public);

    let (point, _) = prove_products([p_leaves, q_leaves, c_leaves], [p_ones, q_ones, c_ones], layout.gkr_depth, ps);

    // Framework claims: memory[0..3] at memory_low, memory_final at memory_low, bytecode_final at bytecode_low
    let memory_low = &point[..layout.log_mem];
    let bytecode_low = &point[..layout.log_bc];
    let mem_vals = eq_sums(memory_low, &[cols[MEMORY_0], cols[MEMORY_1], cols[MEMORY_2], cols[MEMORY_FINAL_COUNTERS]]);
    let bc_final = eq_sums(bytecode_low, &[cols[BYTECODE_FINAL_COUNTERS]])[0];
    ps.add_scalars(&mem_vals);
    ps.add_scalar(bc_final);

    let claims = vec![
        ColumnClaim { col: MEMORY_0, point: memory_low.to_vec(), value: mem_vals[0] },
        ColumnClaim { col: MEMORY_1, point: memory_low.to_vec(), value: mem_vals[1] },
        ColumnClaim { col: MEMORY_2, point: memory_low.to_vec(), value: mem_vals[2] },
        ColumnClaim { col: MEMORY_FINAL_COUNTERS, point: memory_low.to_vec(), value: mem_vals[3] },
        ColumnClaim { col: BYTECODE_FINAL_COUNTERS, point: bytecode_low.to_vec(), value: bc_final },
    ];

    // Bytecode share & 4-round product sumcheck
    let (bc_slots, bc_share) = eval_bc_slots(stacked_bc, bytecode_low, &weights);
    ps.add_scalar(bc_share);
    let (_slot_pt, bc_val) = prove_deg2_product_sumcheck(ps, weights.clone(), bc_slots);
    ps.add_scalar(bc_val);

    // Build table forms (`forms[side][t]`) in local column indices using shared eq_above
    let mut eq_memo = HashMap::<(usize, usize), F192>::new();
    let mut forms: [Vec<Form>; N_BUS_TREES] = std::array::from_fn(|_| vec![Form::default(); N_TABLES]);
    let sides: [(&[crate::layout::BusBlock], &[usize], &[F192], F192); N_BUS_TREES] = [
        (&layout.push, &p_off, &weights, beta),
        (&layout.pull, &q_off, &weights, beta),
        (&layout.count, &c_off, &count_weights, F192::ZERO),
    ];
    for (side, (blocks, offsets, s_weights, s_beta)) in sides.into_iter().enumerate() {
        for (block, &offset) in blocks.iter().zip(offsets) {
            if let Some(t) = block.owner {
                let sel = eq_above_memo(&point[block.log_rows..], block.log_rows, offset >> block.log_rows, &mut eq_memo);
                let local_form = shift_form_to_local(&block.build_form(s_weights, s_beta), GLOBAL_COLUMN_BASES[t]);
                forms[side][t].add_scaled(&local_form, sel);
            }
        }
    }

    BusProof { claims, point, forms }
}

// ---- Verifier helpers ----

fn verify_gkr_grand_products(
    depth: usize,
    tr: &mut VerifierTranscript,
    ctr: &mut OpCounter,
) -> Result<(F192, Vec<F192>, [F192; N_BUS_TREES]), &'static str> {
    let shared = tr.next_scalar()?;
    let count = tr.next_scalar()?;
    let mut values = [shared, shared, count];
    let mut point: Vec<F192> = Vec::new();

    let mut layer = depth;
    while layer > 0 {
        let step = if layer % 2 == 1 { 1 } else { 2 };
        let combiner = tr.sample();
        let claim = ctr.poly_eval(&values, combiner);
        let equalities: Vec<Option<F192>> = point.iter().copied().map(Some).collect();
        let (x, sc_claim) = verify_sumcheck(tr, ctr, claim, (1 << step) + 1, &equalities)?;

        let mut children: [Vec<F192>; N_BUS_TREES] = [Vec::new(), Vec::new(), Vec::new()];
        for tree in 0..N_BUS_TREES {
            children[tree] = tr.next_scalars(1 << step)?;
        }
        let products: [F192; N_BUS_TREES] = std::array::from_fn(|t| {
            let mut p = children[t][0];
            for &c in &children[t][1..] {
                p = ctr.mul_ee(p, c);
            }
            p
        });
        if sc_claim != ctr.poly_eval(&products, combiner) {
            return Err("gp_gkr layer product check failed");
        }
        let y = tr.samples(step);
        values = std::array::from_fn(|t| {
            let ch = &children[t];
            if step == 1 {
                ctr.interp(ch[0], ch[1], y[0])
            } else {
                let l0 = ctr.interp(ch[0], ch[1], y[0]);
                let l1 = ctr.interp(ch[2], ch[3], y[0]);
                ctr.interp(l0, l1, y[1])
            }
        });
        point = [y, x].concat();
        layer -= step;
    }

    Ok((count, point, values))
}

fn eq_above_memo_ctr(
    suffix_pt: &[F192],
    from_bit: usize,
    sel_bits: usize,
    memo: &mut HashMap<(usize, usize), F192>,
    ctr: &mut OpCounter,
) -> F192 {
    if suffix_pt.is_empty() {
        return F192::ONE;
    }
    if suffix_pt.len() == 1 {
        return if (sel_bits & 1) == 0 {
            F192::ONE + suffix_pt[0]
        } else {
            suffix_pt[0]
        };
    }
    let key = (from_bit, sel_bits);
    if let Some(&v) = memo.get(&key) {
        return v;
    }
    let bit_factor = if (sel_bits & 1) == 0 {
        F192::ONE + suffix_pt[0]
    } else {
        suffix_pt[0]
    };
    let rest = eq_above_memo_ctr(&suffix_pt[1..], from_bit + 1, sel_bits >> 1, memo, ctr);
    let val = ctr.mul_ee(bit_factor, rest);
    memo.insert(key, val);
    val
}

fn eq_above_memo(
    suffix_pt: &[F192],
    from_bit: usize,
    sel_bits: usize,
    memo: &mut HashMap<(usize, usize), F192>,
) -> F192 {
    let mut dummy = OpCounter::default();
    eq_above_memo_ctr(suffix_pt, from_bit, sel_bits, memo, &mut dummy)
}

fn padding_weight_ctr(point: &[F192], n: u64, ctr: &mut OpCounter) -> F192 {
    let bit = |k: usize| F192::new((n >> k) & 1, 0, 0);
    let mut low = F192::ONE;
    for (k, &r) in point.iter().enumerate() {
        let bk = bit(k);
        // (1 + b_k) * r + (1 + b_k + r) * low
        let t1 = if bk == F192::ZERO { r } else { F192::ZERO };
        let t2 = ctr.mul_ee(F192::ONE + bk + r, low);
        low = t1 + t2;
    }
    if bit(point.len()) == F192::ONE {
        F192::ZERO
    } else {
        low
    }
}

fn index_mle_ctr(point: &[F192], ctr: &mut OpCounter) -> F192 {
    let mut res = F192::ONE;
    let mut gp = F192::from(F64::G);
    for &r in point {
        // res *= 1 + (1 + gp) * r
        let factor = F192::ONE + ctr.mul_ee(F192::ONE + gp, r);
        res = ctr.mul_ee(res, factor);
        gp = ctr.sq_e(gp);
    }
    res
}

pub struct BusVerifyResult {
    pub claims: Vec<ColumnClaim>,
    pub bytecode_point: Vec<F192>,
    pub bytecode_value: F192,
    pub point: Vec<F192>,
    pub totals: [F192; N_BUS_TREES],
    pub weights: Vec<F192>,
    pub beta: F192,
    pub table_sels: [[Vec<F192>; N_TABLES]; N_BUS_TREES],
}

fn coord_eq(a: &Coord, b: &Coord) -> bool {
    match (a, b) {
        (Coord::Const(x), Coord::Const(y)) => x == y,
        (Coord::Col(x), Coord::Col(y)) => x == y,
        (Coord::GCol(x, kx), Coord::GCol(y, ky)) => x == y && kx == ky,
        (Coord::Prod(a1, b1, k1), Coord::Prod(a2, b2, k2)) => a1 == a2 && b1 == b2 && k1 == k2,
        (Coord::Prod3(a1, b1, c1, k1), Coord::Prod3(a2, b2, c2, k2)) => {
            a1 == a2 && b1 == b2 && c1 == c2 && k1 == k2
        }
        (Coord::Sum(x), Coord::Sum(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(u, v)| coord_eq(u, v))
        }
        (Coord::Index, Coord::Index) => true,
        (Coord::Public(x), Coord::Public(y)) => x == y,
        _ => false,
    }
}

fn eval_coord_cached(
    c: &Coord,
    vals: &[F192],
    p2: &mut HashMap<(usize, usize), F192>,
    p3: &mut HashMap<(usize, usize, usize), F192>,
    ctr: &mut OpCounter,
) -> F192 {
    match c {
        Coord::Const(v) => F192::from(*v),
        Coord::Col(i) => vals[*i],
        Coord::GCol(i, k) => ctr.mul_ek(vals[*i], g_pow_u32(*k)),
        Coord::Prod(a, b, k) => {
            let key = ((*a).min(*b), (*a).max(*b));
            let ab = *p2.entry(key).or_insert_with(|| ctr.mul_ee(vals[key.0], vals[key.1]));
            if *k == 0 { ab } else { ctr.mul_ek(ab, g_pow_u32(*k)) }
        }
        Coord::Prod3(a, b, c_idx, k) => {
            let mut arr = [*a, *b, *c_idx];
            arr.sort_unstable();
            let key = (arr[0], arr[1], arr[2]);
            let abc = *p3.entry(key).or_insert_with(|| {
                let p2_key = (key.0, key.1);
                let ab = *p2.entry(p2_key).or_insert_with(|| ctr.mul_ee(vals[key.0], vals[key.1]));
                ctr.mul_ee(ab, vals[key.2])
            });
            if *k == 0 { abc } else { ctr.mul_ek(abc, g_pow_u32(*k)) }
        }
        Coord::Sum(cs) => {
            let mut acc = F192::ZERO;
            for sub in cs {
                acc += eval_coord_cached(sub, vals, p2, p3, ctr);
            }
            acc
        }
        Coord::Index | Coord::Public(_) => unreachable!(),
    }
}

impl BusVerifyResult {
    /// Evaluate `xi_0 * push_form_t + xi_1 * pull_form_t + xi_2 * count_form_t` with minimal `E * E` muls
    /// by merging identical `(slot, coord)` entries across push, pull, and all blocks!
    pub fn eval_table_forms_weighted(
        &self,
        t: usize,
        vals: &[F192],
        xi_bus: [F192; N_BUS_TREES],
        ctr: &mut OpCounter,
    ) -> F192 {
        let (push_t, pull_t, cnt_cols) = crate::layout::table_flushes(t);
        let mut count_eval = F192::ZERO;
        for (&col, &sel) in cnt_cols.iter().zip(&self.table_sels[2][t]) {
            count_eval += ctr.mul_ee(sel, vals[col]);
        }
        let mut total = ctr.mul_ee(xi_bus[2], count_eval);

        let mut prod2_cache = HashMap::<(usize, usize), F192>::new();
        let mut prod3_cache = HashMap::<(usize, usize, usize), F192>::new();
        let mut slot_terms: [Vec<(&Coord, F192)>; 1 << BUS_BITS] = std::array::from_fn(|_| Vec::new());
        fn add_slot_term<'a>(
            slot_terms: &mut [Vec<(&'a Coord, F192)>],
            slot: usize,
            c: &'a Coord,
            w: F192,
        ) {
            if w == F192::ZERO {
                return;
            }
            for (prev_c, prev_w) in &mut slot_terms[slot] {
                if coord_eq(prev_c, c) {
                    *prev_w += w;
                    return;
                }
            }
            slot_terms[slot].push((c, w));
        }

        let mut single_sel_sum = F192::ZERO;
        for b in 0..push_t.len() {
            let ps_tups = &push_t[b];
            let pl_tups = &pull_t[b];
            let sp_w = ctr.mul_ee(xi_bus[0], self.table_sels[0][t][b]);
            let sq_w = ctr.mul_ee(xi_bus[1], self.table_sels[1][t][b]);

            if ps_tups.len() == 2 && pl_tups.len() == 2 {
                let eval_tup = |tup: &[Coord], p2: &mut _, p3: &mut _, ctr: &mut _| -> Vec<F192> {
                    tup.iter().map(|c| eval_coord_cached(c, vals, p2, p3, ctr)).collect()
                };
                let ps0 = eval_tup(&ps_tups[0], &mut prod2_cache, &mut prod3_cache, ctr);
                let pl0 = eval_tup(&pl_tups[0], &mut prod2_cache, &mut prod3_cache, ctr);
                let mut bc_common = eval_tup(&pl_tups[1], &mut prod2_cache, &mut prod3_cache, ctr);
                let ps_bc_cnt = eval_coord_cached(&ps_tups[1][2], vals, &mut prod2_cache, &mut prod3_cache, ctr);
                let pl_bc_cnt = bc_common[2];

                let fp_ps0 = self.beta + ctr.dot(&self.weights[..ps0.len()], &ps0);
                let fp_pl0 = self.beta + ctr.dot(&self.weights[..pl0.len()], &pl0);
                bc_common[2] = F192::ZERO;
                let fp_bc_base = self.beta + ctr.dot(&self.weights[..bc_common.len()], &bc_common);
                let fp_ps1 = fp_bc_base + ctr.mul_ee(self.weights[2], ps_bc_cnt);
                let fp_pl1 = fp_bc_base + ctr.mul_ee(self.weights[2], pl_bc_cnt);

                let prod_ps = ctr.mul_ee(fp_ps0, fp_ps1);
                let prod_pl = ctr.mul_ee(fp_pl0, fp_pl1);
                total += ctr.mul_ee(sp_w, prod_ps);
                total += ctr.mul_ee(sq_w, prod_pl);
            } else {
                debug_assert_eq!(ps_tups.len(), 1);
                debug_assert_eq!(pl_tups.len(), 1);
                let ps0 = &ps_tups[0];
                let pl0 = &pl_tups[0];
                single_sel_sum += sp_w + sq_w;
                for slot in 0..ps0.len().max(pl0.len()) {
                    if slot < ps0.len() && slot < pl0.len() && coord_eq(&ps0[slot], &pl0[slot]) {
                        add_slot_term(&mut slot_terms, slot, &ps0[slot], sp_w + sq_w);
                    } else {
                        if slot < ps0.len() {
                            add_slot_term(&mut slot_terms, slot, &ps0[slot], sp_w);
                        }
                        if slot < pl0.len() {
                            add_slot_term(&mut slot_terms, slot, &pl0[slot], sq_w);
                        }
                    }
                }
            }
        }

        total += ctr.mul_ee(single_sel_sum, self.beta);
        for (slot, terms) in slot_terms.iter().enumerate() {
            if terms.is_empty() {
                continue;
            }
            let mut slot_acc = F192::ZERO;
            for &(c, w) in terms {
                if w == F192::ZERO {
                    continue;
                }
                match c {
                    Coord::Const(k) => {
                        if *k != F64::ZERO {
                            slot_acc += ctr.mul_ek(w, *k);
                        }
                    }
                    _ => {
                        let v = eval_coord_cached(c, vals, &mut prod2_cache, &mut prod3_cache, ctr);
                        slot_acc += ctr.mul_ee(w, v);
                    }
                }
            }
            if slot_acc != F192::ZERO {
                total += ctr.mul_ee(self.weights[slot], slot_acc);
            }
        }
        total
    }

    /// Evaluate `[push_form_t(vals), pull_form_t(vals), count_form_t(vals)]` for table `t` at `vals` (`TABLE_WIDTHS[t]`)
    /// with minimal `E * E` muls by caching shared products and factoring `weights` out of single-tuple block sums.
    pub fn eval_table_forms(
        &self,
        t: usize,
        vals: &[F192],
        ctr: &mut OpCounter,
    ) -> [F192; N_BUS_TREES] {
        let (push_t, pull_t, cnt_cols) = crate::layout::table_flushes(t);
        debug_assert_eq!(push_t.len(), self.table_sels[0][t].len());
        debug_assert_eq!(pull_t.len(), self.table_sels[1][t].len());
        debug_assert_eq!(cnt_cols.len(), self.table_sels[2][t].len());

        // Count tree: sum_b sel_count[b] * vals[cnt_cols[b]]
        let mut count_eval = F192::ZERO;
        for (&col, &sel) in cnt_cols.iter().zip(&self.table_sels[2][t]) {
            count_eval += ctr.mul_ee(sel, vals[col]);
        }

        // Cache `(a.min(b), a.max(b))` -> vals[a] * vals[b] and optionally triple products.
        let mut prod2_cache = HashMap::<(usize, usize), F192>::new();
        let mut prod3_cache = HashMap::<(usize, usize, usize), F192>::new();

        let eval_tuple_slots = |tup: &[Coord],
                                p2: &mut HashMap<(usize, usize), F192>,
                                p3: &mut HashMap<(usize, usize, usize), F192>,
                                ctr: &mut OpCounter|
         -> Vec<F192> {
            tup.iter().map(|c| eval_coord_cached(c, vals, p2, p3, ctr)).collect()
        };

        let mut push_eval = F192::ZERO;
        let mut pull_eval = F192::ZERO;

        // Accumulators for single-tuple blocks: `sum_b sel_b * coord_{b, slot}` per slot!
        let mut push_slot_acc = [F192::ZERO; 1 << BUS_BITS];
        let mut pull_slot_acc = [F192::ZERO; 1 << BUS_BITS];
        let mut single_sel_sum = [F192::ZERO; 2];
        let mul_sel_val = |sel: F192, c: &Coord, v: F192, ctr: &mut OpCounter| -> F192 {
            match c {
                Coord::Const(k) => {
                    if *k == F64::ZERO { F192::ZERO } else { ctr.mul_ek(sel, *k) }
                }
                _ => ctr.mul_ee(sel, v),
            }
        };

        for b in 0..push_t.len() {
            let ps_tups = &push_t[b];
            let pl_tups = &pull_t[b];
            let sel_p = self.table_sels[0][t][b];
            let sel_q = self.table_sels[1][t][b];

            if ps_tups.len() == 2 && pl_tups.len() == 2 {
                let ps0 = eval_tuple_slots(&ps_tups[0], &mut prod2_cache, &mut prod3_cache, ctr);
                let pl0 = eval_tuple_slots(&pl_tups[0], &mut prod2_cache, &mut prod3_cache, ctr);
                let mut bc_common = eval_tuple_slots(&pl_tups[1], &mut prod2_cache, &mut prod3_cache, ctr);
                let ps_bc_cnt = eval_coord_cached(&ps_tups[1][2], vals, &mut prod2_cache, &mut prod3_cache, ctr);
                let pl_bc_cnt = bc_common[2];

                let fp_ps0 = self.beta + ctr.dot(&self.weights[..ps0.len()], &ps0);
                let fp_pl0 = self.beta + ctr.dot(&self.weights[..pl0.len()], &pl0);
                bc_common[2] = F192::ZERO;
                let fp_bc_base = self.beta + ctr.dot(&self.weights[..bc_common.len()], &bc_common);
                let fp_ps1 = fp_bc_base + ctr.mul_ee(self.weights[2], ps_bc_cnt);
                let fp_pl1 = fp_bc_base + ctr.mul_ee(self.weights[2], pl_bc_cnt);

                let prod_ps = ctr.mul_ee(fp_ps0, fp_ps1);
                let prod_pl = ctr.mul_ee(fp_pl0, fp_pl1);
                push_eval += ctr.mul_ee(sel_p, prod_ps);
                pull_eval += ctr.mul_ee(sel_q, prod_pl);
            } else {
                debug_assert_eq!(ps_tups.len(), 1);
                debug_assert_eq!(pl_tups.len(), 1);
                let ps0 = &ps_tups[0];
                let pl0 = &pl_tups[0];
                single_sel_sum[0] += sel_p;
                single_sel_sum[1] += sel_q;

                for slot in 0..ps0.len().max(pl0.len()) {
                    if slot < ps0.len() && slot < pl0.len() && coord_eq(&ps0[slot], &pl0[slot]) {
                        let v = eval_coord_cached(&ps0[slot], vals, &mut prod2_cache, &mut prod3_cache, ctr);
                        push_slot_acc[slot] += mul_sel_val(sel_p, &ps0[slot], v, ctr);
                        pull_slot_acc[slot] += mul_sel_val(sel_q, &pl0[slot], v, ctr);
                    } else {
                        if slot < ps0.len() {
                            let v = eval_coord_cached(&ps0[slot], vals, &mut prod2_cache, &mut prod3_cache, ctr);
                            push_slot_acc[slot] += mul_sel_val(sel_p, &ps0[slot], v, ctr);
                        }
                        if slot < pl0.len() {
                            let v = eval_coord_cached(&pl0[slot], vals, &mut prod2_cache, &mut prod3_cache, ctr);
                            pull_slot_acc[slot] += mul_sel_val(sel_q, &pl0[slot], v, ctr);
                        }
                    }
                }
            }
        }

        push_eval += ctr.mul_ee(single_sel_sum[0], self.beta) + ctr.dot(&self.weights, &push_slot_acc);
        pull_eval += ctr.mul_ee(single_sel_sum[1], self.beta) + ctr.dot(&self.weights, &pull_slot_acc);

        [push_eval, pull_eval, count_eval]
    }
}

pub fn verify_bus_balance(
    layout: &Stage1Layout,
    tr: &mut VerifierTranscript,
    ctr: &mut OpCounter,
) -> Result<BusVerifyResult, &'static str> {
    let p_lay = build_bus_layout(&layout.push);
    let q_lay = build_bus_layout(&layout.pull);
    let c_lay = build_bus_layout(&layout.count);

    let weights = tr.samples(1 << BUS_BITS);
    let beta = tr.sample();
    let (count_root, point, tree_values) = verify_gkr_grand_products(layout.gkr_depth, tr, ctr)?;
    if count_root == F192::ZERO {
        return Err("bus count_root is zero");
    }

    let memory_low = &point[..layout.log_mem];
    let bytecode_low = &point[..layout.log_bc];
    let mem = tr.next_scalars(3)?;
    let memory_final = tr.next_scalar()?;
    let bytecode_final = tr.next_scalar()?;

    let claims = vec![
        ColumnClaim { col: MEMORY_0, point: memory_low.to_vec(), value: mem[0] },
        ColumnClaim { col: MEMORY_1, point: memory_low.to_vec(), value: mem[1] },
        ColumnClaim { col: MEMORY_2, point: memory_low.to_vec(), value: mem[2] },
        ColumnClaim { col: MEMORY_FINAL_COUNTERS, point: memory_low.to_vec(), value: memory_final },
        ColumnClaim { col: BYTECODE_FINAL_COUNTERS, point: bytecode_low.to_vec(), value: bytecode_final },
    ];

    let mem_index = index_mle_ctr(memory_low, ctr);
    let bc_index = index_mle_ctr(bytecode_low, ctr);

    let bc_share = tr.next_scalar()?;
    let (slot_point, share_claim) = verify_sumcheck(tr, ctr, bc_share, 3, &[None; BUS_BITS])?;
    let bytecode_value = tr.next_scalar()?;
    let bytecode_point = [bytecode_low, &slot_point].concat();
    let slot_eq = ctr.eq_kernel_n(&slot_point, 1 << BUS_BITS);
    let w_at_slot = ctr.dot(&slot_eq, &weights);
    if share_claim != ctr.mul_ee(w_at_slot, bytecode_value) {
        return Err("bytecode_share sumcheck failed");
    }

    let eval_fw = |pc: F192, mem_cnt: F192, bc_cnt: F192, ctr: &mut OpCounter| -> [F192; 3] {
        let f_st = ctr.dot(&weights[..3], &[F192::from(SEP_STATE), pc, F192::ONE]);
        let f_mem = ctr.dot(&weights[..6], &[F192::from(SEP_MEM), mem_index, mem_cnt, mem[0], mem[1], mem[2]]);
        let f_bc = ctr.dot(&weights[..3], &[F192::from(SEP_BYTECODE), bc_index, bc_cnt]) + bc_share;
        [f_st, f_mem, f_bc]
    };

    let final_pc = gpow(((1usize << layout.log_bc) - 1) as u64);
    let mut count_weights = vec![F192::ZERO; 1 << BUS_BITS];
    count_weights[0] = F192::ONE;

    let paddings: [Vec<F64>; N_TABLES] = std::array::from_fn(table_padding);
    let mut eq_memo = HashMap::<(usize, usize), F192>::new();
    let pad_weights: [F192; N_TABLES] = std::array::from_fn(|t| {
        padding_weight_ctr(&point[..layout.taus[t]], layout.rows[t] as u64, ctr)
    });

    let p_off: Vec<usize> = p_lay.framework.iter().chain(&p_lay.tables).map(|&(o, _)| o).collect();
    let q_off: Vec<usize> = q_lay.framework.iter().chain(&q_lay.tables).map(|&(o, _)| o).collect();
    let c_off: Vec<usize> = c_lay.framework.iter().chain(&c_lay.tables).map(|&(o, _)| o).collect();

    let sides: [(&[crate::layout::BusBlock], &[usize], Option<[F192; 3]>, &[F192], F192); N_BUS_TREES] = [
        (&layout.push, &p_off, Some(eval_fw(F192::ONE, F192::ONE, F192::ONE, ctr)), &weights, beta),
        (&layout.pull, &q_off, Some(eval_fw(final_pc, memory_final, bytecode_final, ctr)), &weights, beta),
        (&layout.count, &c_off, None, &count_weights, F192::ZERO),
    ];

    let mut table_sels: [[Vec<F192>; N_TABLES]; N_BUS_TREES] = std::array::from_fn(|_| std::array::from_fn(|_| Vec::new()));
    let mut totals = [F192::ZERO; N_BUS_TREES];

    for (side, (blocks, offsets, fw_fps, s_weights, s_beta)) in sides.into_iter().enumerate() {
        let mut known = F192::ZERO;
        let mut sel_sum = F192::ZERO;
        let mut fw_idx = 0usize;
        // Group identical `(pad_eval + 1)` terms per table `t` so `pad_weights[t]` multiplies only once per table!
        let mut table_pad_groups: [HashMap<[u64; 3], (F192, F192)>; N_TABLES] = std::array::from_fn(|_| HashMap::new());

        for (block, &offset) in blocks.iter().zip(offsets) {
            let sel = eq_above_memo_ctr(&point[block.log_rows..], block.log_rows, offset >> block.log_rows, &mut eq_memo, ctr);
            sel_sum += sel;
            if let Some(t) = block.owner {
                table_sels[side][t].push(sel);
                let local_form = shift_form_to_local(&block.build_form(s_weights, s_beta), GLOBAL_COLUMN_BASES[t]);
                let diff = local_form.evaluate_f64(&paddings[t]) + F192::ONE;
                if diff != F192::ZERO {
                    let key = [diff.c0, diff.c1, diff.c2];
                    table_pad_groups[t]
                        .entry(key)
                        .and_modify(|(_, s)| *s += sel)
                        .or_insert((diff, sel));
                }
            } else {
                let fps = fw_fps.expect("fw fingerprints");
                let shifted = s_beta + fps[fw_idx];
                fw_idx += 1;
                known += ctr.mul_ee(sel, shifted);
            }
        }
        let mut padding_rows = F192::ZERO;
        for t in 0..N_TABLES {
            let mut sum_for_t = F192::ZERO;
            for (_, (diff, s)) in table_pad_groups[t].drain() {
                sum_for_t += if diff == F192::ONE { s } else { ctr.mul_ee(diff, s) };
            }
            padding_rows += ctr.mul_ee(pad_weights[t], sum_for_t);
        }
        let ones_padding = sel_sum + F192::ONE;
        totals[side] = tree_values[side] + known + ones_padding + padding_rows;
    }

    Ok(BusVerifyResult {
        claims,
        bytecode_point,
        bytecode_value,
        point,
        totals,
        weights,
        beta,
        table_sels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::witness::build_witness;
    use std::path::Path;
    use std::time::Instant;

    #[derive(serde::Deserialize)]
    struct BcJson {
        stacked_bytecode_u64: Vec<u64>,
    }
    #[derive(serde::Deserialize)]
    struct MetaJson {
        public_input_bytes_hex: String,
    }
    fn hex_to_bytes32(hex_s: &str) -> [u8; 32] {
        (0..hex_s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex_s[i..i + 2], 16).unwrap())
            .collect::<Vec<u8>>()
            .try_into()
            .unwrap()
    }

    #[test]
    fn tiny_gkr_check() {
        for mu in [2usize, 3, 4, 5, 6] {
            let n = 1usize << mu;
            let l0: Vec<F192> = (0..n).map(|i| F192::new(i as u64 + 3, i as u64 * 7 + 1, 11)).collect();
            let mut l1 = l0.clone();
            let l2 = l0.clone();
            l1.reverse();
            let mut ps = ProverTranscript::new(b"tiny", &[0u8; 32], &[F192::ZERO; 2]);
            let (pt, vals) = prove_products([l0.clone(), l1.clone(), l2.clone()], [vec![], vec![], vec![]], mu, &mut ps);
            let proof = ps.proof;
            let mut tr = VerifierTranscript::new(b"tiny", &[0u8; 32], &[F192::ZERO; 2], &proof);
            let mut ctr = OpCounter::default();
            let (_cnt, vpt, vvals) = verify_gkr_grand_products(mu, &mut tr, &mut ctr).expect(&format!("tiny mu={mu}"));
            assert_eq!(pt, vpt);
            assert_eq!(vals, vvals);
        }
    }

    #[test]
    fn gp_gkr_bus_roundtrip_1m_rate4() {
        let prog = lean_agg::compile_kbc6_full_verifier();
        let sb = prog.stacked_bytecode();
        let dir_pb = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/stock_leanvm_1m_rate4");
        let dir = dir_pb.as_path();
        let bc: BcJson = serde_json::from_slice(&std::fs::read(Path::new(dir).join("bytecode.json")).unwrap()).unwrap();
        let meta: MetaJson = serde_json::from_slice(&std::fs::read(Path::new(dir).join("program_meta.json")).unwrap()).unwrap();
        let pi_bytes = hex_to_bytes32(meta.public_input_bytes_hex.trim());
        let proof_bytes = std::fs::read(Path::new(dir).join("proof.bin")).unwrap();
        let (witness_data, pub_in, _) = lean_agg::build_witness_and_pub(&bc.stacked_bytecode_u64, &pi_bytes, &proof_bytes).unwrap();
        let exec = crate::cpu_trace::execute(&prog, &witness_data, pub_in).unwrap();
        let w = build_witness(&prog, &exec);
        let cols = w.all_columns();

        let vk = [7u8; 32];
        let mut ps = ProverTranscript::new(b"stage1_gp_test", &vk, &pub_in);
        let t0 = Instant::now();
        let bus_p = prove_bus_balance(&w.layout, &cols, &sb, &mut ps);
        let prove_ms = t0.elapsed().as_secs_f64() * 1e3;
        let proof = ps.proof;

        let mut tr = VerifierTranscript::new(b"stage1_gp_test", &vk, &pub_in, &proof);
        let mut ctr = OpCounter::default();
        let t1 = Instant::now();
        let res = verify_bus_balance(&w.layout, &mut tr, &mut ctr).expect("verify_bus_balance");
        let ver_ms = t1.elapsed().as_secs_f64() * 1e3;
        assert!(tr.finish().is_ok());

        assert_eq!(bus_p.point, res.point);
        // Verify bytecode_point against verifier::Bytecode directly!
        let v_bc = verifier::Bytecode::new(&sb).unwrap();
        let pt_v: Vec<verifier::E> = res.bytecode_point.iter().map(|x| (*x).into()).collect();
        let got_v = v_bc.evaluate(&pt_v).unwrap();
        assert_eq!(F192::from(got_v), res.bytecode_value);

        // Verify table totals AND `eval_table_forms` against columns + eq(zeta)!
        let mut eval_ctr = OpCounter::default();
        let mut got_totals = [F192::ZERO; N_BUS_TREES];
        for t in 0..N_TABLES {
            let tau = w.layout.taus[t];
            let eq = eq_table(&res.point[..tau]);
            let base = GLOBAL_COLUMN_BASES[t];
            let width = crate::layout::TABLE_WIDTHS[t];
            // Evaluate columns at a random-ish point (via eq sumcheck or direct eval on table_sels vs bus_p.forms)
            let chi: Vec<F192> = (0..tau).map(|i| F192::new((i as u64) * 13 + 5, 19, 23)).collect();
            let col_evals = eq_sums(&chi, &cols[base..base + width]);
            let mut form_ctr = OpCounter::default();
            let got_f = res.eval_table_forms(t, &col_evals, &mut form_ctr);
            for side in 0..N_BUS_TREES {
                assert_eq!(got_f[side], bus_p.forms[side][t].evaluate_e(&col_evals, &mut eval_ctr), "eval_table_forms t={t} side={side}");
            }
            eval_ctr = form_ctr;
            let mut row_vals = vec![F64::ZERO; width];
            for r in 0..(1 << tau) {
                for c in 0..width {
                    row_vals[c] = cols[base + c][r];
                }
                for side in 0..N_BUS_TREES {
                    got_totals[side] += eq[r] * bus_p.forms[side][t].evaluate_f64(&row_vals);
                }
            }
            if t == N_TABLES - 1 {
                eprintln!("eval_table_forms(T_KECCAK) f192_muls={}", form_ctr.f192_muls);
            }
        }
        for side in 0..N_BUS_TREES {
            assert_eq!(got_totals[side], res.totals[side], "side {side} total mismatch");
        }

        eprintln!(
            "gp_gkr_1m: prove={prove_ms:.2}ms verify={ver_ms:.2}ms proof_bytes={} keccak_f_calls={} f192_muls={} e_k_muls={} clmul64={}",
            proof.len(),
            tr.sponge.keccak_f_calls,
            ctr.f192_muls,
            ctr.e_k_muls,
            ctr.clmul64_total(),
        );
        assert!(tr.sponge.keccak_f_calls <= 200);
        assert!(ctr.f192_muls <= 1300, "f192_muls={}", ctr.f192_muls);
    }
}
