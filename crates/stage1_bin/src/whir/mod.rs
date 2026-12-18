//! High-rate Binary Additive-NTT WHIR commitment & opening (`k = 23`, 1 Merkle tree, `keccak256::hash_many`).

pub mod basis;
pub mod merkle;
pub mod ntt;
pub mod ring_switch;
pub mod whir_induce;
pub mod whir_lanes;

use crate::field_ops::OpCounter;
use crate::transcript::{ProverTranscript, VerifierTranscript};
use merkle::{LeafHasher, MerkleTree, verify_merkle};
use ntt::AdditiveNttF64;
use primitives::field::{Acc8, F64, F192, F192x8, dot, powers};
use primitives::hash::OUT_LEN;
use primitives::multilinear::{eq_table, interp, mle_eval_par};
use ring_switch::{MAP_CHALLENGES, RingWeight, coordinate_weights};
use verifier::Subspace;
use whir_induce::{induce_basis, novel_basis_at};
use whir_lanes::LaneRounds;

const CHUNK: usize = 1 << 12;

pub(crate) fn collect_chunks<T: Send, const N: usize>(len: usize, chunk: impl Fn(usize) -> [T; N] + Sync) -> Vec<T> {
    let n_chunks = len.div_ceil(N);
    let cap = n_chunks * N;
    let mut v: Vec<T> = Vec::with_capacity(cap);
    let spare = &mut v.spare_capacity_mut()[..cap];
    parallel::chunks_mut(spare, N, |i, slot| {
        let vals = chunk(i);
        for (dst, src) in slot.iter_mut().zip(vals) {
            dst.write(src);
        }
    });
    // SAFETY: `spare` covers `0..cap >= len` and every slot is initialized above.
    unsafe { v.set_len(len) };
    v
}

#[derive(Clone, Debug)]
pub struct Stage1WhirConfig {
    pub log_n: usize,
    pub folds: Vec<usize>,
    pub log_inv_rates: Vec<usize>,
    pub queries: Vec<usize>,
    pub pow_bits: Vec<u32>,
}

impl Stage1WhirConfig {
    /// 3-level >= 124-bit Proven BCHKS25 Johnson-Bound schedule for `log_n = 23` with 4-ary Merkle trees:
    /// `folds = [6, 5, 5]`, `log_inv_rates = [9, 13, 18]` (depths = `[26, 25, 25]`),
    /// `queries = [21, 15, 11]`, `pow_bits = [30, 30, 30]`.
    pub fn jb124(log_n: usize) -> Self {
        assert_eq!(log_n, 23);
        Self {
            log_n,
            folds: vec![6, 5, 5],
            log_inv_rates: vec![9, 13, 18],
            queries: vec![21, 15, 11],
            pow_bits: vec![30, 30, 30],
        }
    }

    /// Tiny config for unit tests (`log_n >= 12`).
    #[cfg(test)]
    pub fn dev_test(log_n: usize) -> Self {
        assert!(log_n >= 12);
        Self {
            log_n,
            folds: vec![5, 4, 3],
            log_inv_rates: vec![6, 9, 12],
            queries: vec![12, 8, 6],
            pow_bits: vec![12, 12, 12],
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StackClaim {
    pub offset: usize,
    pub low_point: Vec<F192>,
}

#[derive(Clone, Debug)]
pub struct RingSwitchOpen {
    pub offset: usize,
    pub points: Vec<Vec<F192>>,
}

impl RingSwitchOpen {
    #[allow(dead_code)]
    pub(crate) fn qkeccak_vars(&self) -> usize {
        self.points.first().map_or(0, Vec::len)
    }
}

pub struct ProverData {
    codeword: Vec<F64>,
    row_words: usize,
    tree: MerkleTree,
}

impl ProverData {
    fn row(&self, q: usize) -> &[F64] {
        &self.codeword[q * self.row_words..][..self.row_words]
    }

    fn block_len(&self) -> usize {
        self.codeword.len() / self.row_words
    }

    pub fn root(&self) -> [u8; 32] {
        self.tree.root()
    }
}

pub struct Committed {
    pub prover_data: ProverData,
    pub config: Stage1WhirConfig,
    pub ood: StackClaim,
    pub ood_val: F192,
}

pub fn commit_stack(ps: &mut ProverTranscript, stack: &[F64], config: Stage1WhirConfig) -> Committed {
    let log_n = config.log_n;
    let fold0 = config.folds[0];
    let n_lanes = 1usize << fold0;
    let log_rows = log_n - fold0;
    assert_eq!(stack.len(), 1usize << log_n);
    let log_inv_rate = config.log_inv_rates[0];
    let log_domain = log_rows + log_inv_rate;

    let hasher = LeafHasher::new(n_lanes);
    let mut leaves = parallel::filled(1usize << log_domain, [0u8; OUT_LEN]);
    let codeword = AdditiveNttF64::standard(log_domain).encode_lane_major(
        stack,
        n_lanes,
        log_inv_rate,
        &mut leaves,
        |rows, out| hasher.hash(rows, out),
    );
    let tree = MerkleTree::from_leaves(leaves);
    let prover_data = ProverData {
        codeword,
        row_words: n_lanes,
        tree,
    };
    ps.add_bytes32(&prover_data.root());
    let low_point = ps.samples(log_n);
    let ood_val = mle_eval_par(stack, &low_point);
    ps.add_scalar(ood_val);

    Committed {
        prover_data,
        config,
        ood: StackClaim { offset: 0, low_point },
        ood_val,
    }
}

pub(crate) trait FoldRounds {
    fn message(&mut self) -> [F192; 2];
    fn fold(&mut self, alpha: F192);
}

fn fold_rounds(ps: &mut ProverTranscript, rounds: &mut impl FoldRounds, k: usize) {
    for _ in 0..k {
        let [zero, infinity] = rounds.message();
        // `c0 = zero`, `c2 = infinity`, matching `verify_sumcheck(..., 3, &[None; k])`
        ps.add_scalar(zero);
        ps.add_scalar(infinity);
        rounds.fold(ps.sample());
    }
}

fn pairs8(v: &[F192], q: usize) -> (F192x8, F192x8) {
    let at = |i: usize| v.get(i).copied().unwrap_or(F192::ZERO);
    let first = core::array::from_fn(|j| at(2 * (q + j)));
    let second = core::array::from_fn(|j| at(2 * (q + j) + 1));
    (F192x8::from_array(&first), F192x8::from_array(&second))
}

fn fold_pairs(x: &[F192], r: F192) -> Vec<F192> {
    let r = F192x8::splat(r);
    collect_chunks(x.len() / 2, |k| {
        let (lo, hi) = pairs8(x, 8 * k);
        (lo + r * (lo + hi)).to_array()
    })
}

fn dot_par(a: &[F192], b: &[F192]) -> F192 {
    assert_eq!(a.len(), b.len());
    let chunk = |t: usize| t * CHUNK..((t + 1) * CHUNK).min(a.len());
    parallel::map_reduce(
        a.len().div_ceil(CHUNK),
        || F192::ZERO,
        |t| dot(&a[chunk(t)], &b[chunk(t)]),
        |a, v| a + v,
    )
}

struct Dense {
    f: Vec<F192>,
    w: Vec<F192>,
}

impl FoldRounds for Dense {
    fn message(&mut self) -> [F192; 2] {
        let pairs = self.f.len() / 2;
        parallel::map_reduce(
            pairs.div_ceil(CHUNK),
            || [F192::ZERO; 2],
            |t| {
                let mut acc = [Acc8::ZERO; 2];
                for q in (t * CHUNK..((t + 1) * CHUNK).min(pairs)).step_by(8) {
                    let ((f0, f1), (w0, w1)) = (pairs8(&self.f, q), pairs8(&self.w, q));
                    acc[0] += w0.mul_unreduced(f0);
                    acc[1] += (w0 + w1).mul_unreduced(f0 + f1);
                }
                acc.map(Acc8::sum)
            },
            |a, b| [a[0] + b[0], a[1] + b[1]],
        )
    }

    fn fold(&mut self, alpha: F192) {
        self.f = fold_pairs(&self.f, alpha);
        self.w = fold_pairs(&self.w, alpha);
    }
}

fn commit_ext(message: &[F192], log_msg_cols: usize, log_lanes: usize, log_inv_rate: usize) -> ProverData {
    assert_eq!(message.len(), 1 << (log_msg_cols + log_lanes));
    let log_domain = log_msg_cols + log_inv_rate;
    let row_words = 3 << log_lanes;
    let hasher = LeafHasher::new(row_words);
    let mut leaves = parallel::filled(1usize << log_domain, [0u8; OUT_LEN]);
    let words = primitives::cast_slice(message);
    let codeword = AdditiveNttF64::standard(log_domain).encode_rows(
        words,
        row_words,
        log_inv_rate,
        &mut leaves,
        |rows, out| hasher.hash(rows, out),
    );
    let tree = MerkleTree::from_leaves(leaves);
    ProverData {
        codeword,
        row_words,
        tree,
    }
}

fn product_sumcheck_prover(ps: &mut ProverTranscript, mut p: Vec<F192>, mut w: Vec<F192>) {
    let vars = p.len().ilog2() as usize;
    for _ in 0..vars {
        let half = p.len() / 2;
        let mut c0 = F192::ZERO;
        let mut c2 = F192::ZERO;
        for i in 0..half {
            let (p0, p1) = (p[2 * i], p[2 * i + 1]);
            let (w0, w1) = (w[2 * i], w[2 * i + 1]);
            c0 += p0 * w0;
            c2 += (p0 + p1) * (w0 + w1);
        }
        ps.add_scalar(c0);
        ps.add_scalar(c2);
        let r = ps.sample();
        for i in 0..half {
            p[i] = interp(p[2 * i], p[2 * i + 1], r);
            w[i] = interp(w[2 * i], w[2 * i + 1], r);
        }
        p.truncate(half);
        w.truncate(half);
    }
}

pub fn open_stack(
    ps: &mut ProverTranscript,
    committed: Committed,
    stack: Vec<F64>,
    point_claims: &[StackClaim],
    ring: &RingSwitchOpen,
) {
    let Committed {
        prover_data,
        config,
        ood,
        ood_val: _,
    } = committed;
    let log_n = config.log_n;
    let all_claims = [point_claims, &[ood]].concat();
    let phi_ch: [F192; MAP_CHALLENGES] = ps.samples(MAP_CHALLENGES).try_into().unwrap();
    let phi = coordinate_weights(&phi_ch);
    let batch_lambda = ps.sample();
    let lambdas = powers(batch_lambda, ring.points.len() + all_claims.len());
    let (ring_lambdas, point_lambdas) = lambdas.split_at(ring.points.len());
    let rings: Vec<RingWeight> = ring
        .points
        .iter()
        .zip(ring_lambdas)
        .map(|(point, &lam)| RingWeight {
            phi: phi.map(|w| lam * w),
            point: point.clone(),
        })
        .collect();

    let lane_vars = log_n - config.folds[0];
    let (terms, a) = basis::initial_basis(log_n, lane_vars, &all_claims, point_lambdas, ring.offset, &rings);
    let mut level0 = LaneRounds::new(stack, terms, a);

    fold_rounds(ps, &mut level0, config.folds[0]);
    let (mut p, mut w) = level0.finish();
    let mut oracle = prover_data;
    let levels = config.folds.len();

    for level in 0..levels {
        if level > 0 {
            let mut dense = Dense { f: p, w };
            fold_rounds(ps, &mut dense, config.folds[level]);
            (p, w) = (dense.f, dense.w);
        }
        let mu = w.len().ilog2() as usize;
        let depth = oracle.block_len().trailing_zeros() as usize;

        if level == levels - 1 {
            ps.add_scalars(&p);
            ps.grind_pow(config.pow_bits[level]);
            let queries = ps.sample_queries(depth, config.queries[level]);
            oracle.tree.open_into(&queries, |q| oracle.row(q), ps);
            product_sumcheck_prover(ps, p, w);
            return;
        }

        let k_next = config.folds[level + 1];
        let next = commit_ext(&p, mu - k_next, k_next, config.log_inv_rates[level + 1]);
        ps.add_bytes32(&next.root());
        let eq = eq_table(&ps.samples(mu));
        ps.add_scalar(dot_par(&p, &eq));

        ps.grind_pow(config.pow_bits[level]);
        let queries = ps.sample_queries(depth, config.queries[level]);
        let lambda = ps.sample();
        oracle.tree.open_into(&queries, |q| oracle.row(q), ps);
        oracle = next;

        let scalars = &powers(lambda, queries.len() + 2)[2..];
        let induced = induce_basis(mu, &queries, scalars);
        parallel::chunks_mut(&mut w, CHUNK, |i, out_w| {
            let at = i * CHUNK;
            for (j, slot) in out_w.iter_mut().enumerate() {
                *slot += lambda * eq[at + j] + induced[at + j];
            }
        });
    }
}

// ---- Verifier ----

fn ext_row(words: &[F64]) -> Vec<F192> {
    words
        .chunks_exact(3)
        .map(|c| F192::new(c[0].0, c[1].0, c[2].0))
        .collect()
}

fn fold_row_k_first(row: &[F64], alphas: &[F192], ctr: &mut OpCounter) -> F192 {
    // Level 0: `row` is reversed `K`-words! First fold uses `E * K` (0 `f192_muls`), remaining use `mul_ee`!
    let mut rev: Vec<F64> = row.iter().copied().rev().collect();
    let half = rev.len() / 2;
    let a0 = alphas[0];
    let mut vals: Vec<F192> = (0..half)
        .map(|i| {
            let lo = rev[2 * i];
            let diff = lo + rev[2 * i + 1];
            F192::from(lo) + ctr.mul_ek(a0, diff)
        })
        .collect();
    let _ = &mut rev;
    for &alpha in &alphas[1..] {
        let h = vals.len() / 2;
        for i in 0..h {
            vals[i] = ctr.interp(vals[2 * i], vals[2 * i + 1], alpha);
        }
        vals.truncate(h);
    }
    vals[0]
}

fn fold_row_ext(mut vals: Vec<F192>, alphas: &[F192], ctr: &mut OpCounter) -> F192 {
    for &alpha in alphas {
        let h = vals.len() / 2;
        for i in 0..h {
            vals[i] = ctr.interp(vals[2 * i], vals[2 * i + 1], alpha);
        }
        vals.truncate(h);
    }
    vals[0]
}

fn novel_eval_ek(coeffs: &[F192], what: &[F64], ctr: &mut OpCounter) -> F192 {
    let mut basis = vec![F64::ONE];
    for &v in what {
        if basis.len() >= coeffs.len() {
            break;
        }
        let n = basis.len();
        for i in 0..n {
            let b = ctr.mul_kk(basis[i], v);
            basis.push(b);
        }
    }
    let mut acc = F192::ZERO;
    for (&c, &b) in coeffs.iter().zip(&basis) {
        acc += ctr.mul_ek(c, b);
    }
    acc
}

fn induced_weight_ctr(
    mu: usize,
    queries: &[usize],
    query_weights: &[F192],
    point: &[F192],
    ctr: &mut OpCounter,
) -> F192 {
    let subspace = Subspace::new(mu);
    let mut total = F192::ZERO;
    for (&w, &q) in query_weights.iter().zip(queries) {
        let what = novel_basis_at(&subspace, q);
        let mut prod = w;
        for (&ch, &val) in point.iter().zip(&what) {
            let term = F192::ONE + ch + ctr.mul_ek(ch, val);
            prod = ctr.mul_ee(prod, term);
        }
        total += prod;
    }
    total
}

/// Fast `ring_target` via precomputed `c_k` and `K`-basis `u_{k, j}` (`~64` `mul_ee`s on top of `c_k`).
fn ring_target_fast(slices: &[F192; 64], c_k: &[F192; 64], ctr: &mut OpCounter) -> F192 {
    let t_hat = ring_switch::transpose_s_hat(slices);
    let mut acc = F192::ZERO;
    let mut y1_pow = F192::Y;
    let mut y2_pow = F192::Y.square();
    let mut x_pow = F64::G; // x^{2^k} in K
    for k in 0..64 {
        let mut eval_k = |lane: &[F64]| -> F64 {
            let mut s = F64::ZERO;
            for &t in lane.iter().rev() {
                if s != F64::ZERO {
                    s = ctr.mul_kk(s, x_pow);
                }
                s += t;
            }
            s
        };
        let u0 = eval_k(&t_hat[0..64]);
        let u1 = eval_k(&t_hat[64..128]);
        let u2 = eval_k(&t_hat[128..192]);
        let inner = F192::from(u0) + ctr.mul_ek(y1_pow, u1) + ctr.mul_ek(y2_pow, u2);
        acc += ctr.mul_ee(c_k[k], inner);

        if k + 1 < 64 {
            x_pow = ctr.mul_kk(x_pow, x_pow);
            y1_pow = ctr.sq_e(y1_pow);
            y2_pow = ctr.sq_e(y2_pow);
        }
    }
    acc
}

fn ring_coefficients_ctr(f: &[F192], g: &[F192], ctr: &mut OpCounter) -> [F192; 64] {
    let mut c_k = [F192::ZERO; 64];
    let mut g_pows: Vec<F192> = g.to_vec();
    for (p, &f_p) in f.iter().enumerate() {
        for (b, &gp) in g_pows.iter().enumerate() {
            c_k[8 * p + b] = ctr.mul_ee(f_p, gp);
        }
        if p + 1 < f.len() {
            for gp in &mut g_pows {
                for _ in 0..8 {
                    *gp = ctr.sq_e(*gp);
                }
            }
        }
    }
    c_k
}

fn ring_weight_ctr(r: &[F192], r_prime: &[F192], c_k: &[F192; 64], ctr: &mut OpCounter) -> F192 {
    let mut total = F192::ZERO;
    let mut frob = r.to_vec();
    for k in 0..64 {
        let mut prod = c_k[k];
        for (v, &rp) in frob.iter_mut().zip(r_prime) {
            prod = ctr.mul_ee(prod, F192::ONE + *v + rp);
            if k + 1 < 64 {
                *v = ctr.sq_e(*v);
            }
        }
        total += prod;
    }
    total
}

struct GluedClaim {
    scalar: F192,
    fold_start: usize,
    ood_point: Option<Vec<F192>>,
    queries: Option<(usize, Vec<usize>, Vec<F192>)>,
}

pub fn verify_stack(
    tr: &mut VerifierTranscript,
    ctr: &mut OpCounter,
    config: &Stage1WhirConfig,
    point_claims: &[(StackClaim, F192)],
    ring_offset: usize,
    ring_claims: &[(Vec<F192>, [F192; 64])],
) -> Result<(), &'static str> {
    let root0 = tr.next_bytes32()?;
    let ood_pt = tr.samples(config.log_n);
    let ood_val = tr.next_scalar()?;
    verify_stack_with_precommit(tr, ctr, config, root0, ood_pt, ood_val, point_claims, ring_offset, ring_claims)
}

pub fn verify_stack_with_precommit(
    tr: &mut VerifierTranscript,
    ctr: &mut OpCounter,
    config: &Stage1WhirConfig,
    root0: [u8; 32],
    ood_pt: Vec<F192>,
    ood_val: F192,
    point_claims: &[(StackClaim, F192)],
    ring_offset: usize,
    ring_claims: &[(Vec<F192>, [F192; 64])],
) -> Result<(), &'static str> {
    let log_n = config.log_n;
    let mut all_claims: Vec<(StackClaim, F192)> = point_claims.to_vec();
    all_claims.push((StackClaim { offset: 0, low_point: ood_pt }, ood_val));

    let phi_ch = tr.samples(MAP_CHALLENGES);
    let (f_ch, g_ch) = phi_ch.split_at(8);
    let batch_lambda = tr.sample();
    let lambdas = ctr.powers(batch_lambda, ring_claims.len() + all_claims.len());
    let (ring_lambdas, point_lambdas) = lambdas.split_at(ring_claims.len());

    let mut target = F192::ZERO;
    let c_k = if !ring_claims.is_empty() {
        Some(ring_coefficients_ctr(f_ch, g_ch, ctr))
    } else {
        None
    };
    if let Some(ref ck) = c_k {
        for ((_, slices), &lam) in ring_claims.iter().zip(ring_lambdas) {
            let rt = ring_target_fast(slices, ck, ctr);
            target += ctr.mul_ee(lam, rt);
        }
    }
    for ((_, val), &lam) in all_claims.iter().zip(point_lambdas) {
        target += ctr.mul_ee(lam, *val);
    }

    let levels = config.folds.len();
    let mut claim = target;
    let mut folds = Vec::new();
    let mut glued: Vec<GluedClaim> = Vec::new();
    let mut current_root = root0;

    for level in 0..levels {
        let fold_count = config.folds[level];
        let level_rate = config.log_inv_rates[level];
        let (level_folds, folded) = crate::field_ops::verify_sumcheck(tr, ctr, claim, 3, &vec![None; fold_count])?;
        claim = folded;
        folds.extend(&level_folds);

        let mu = log_n - folds.len();
        let depth = mu + level_rate;
        let row_words = if level == 0 { 1 << fold_count } else { 3 << fold_count };

        if level == levels - 1 {
            let residual = tr.next_scalars(1 << mu)?;
            tr.verify_pow(config.pow_bits[level])?;
            let queries = tr.sample_queries(depth, config.queries[level]);
            let rows = verify_merkle(tr, current_root, depth, &queries, row_words)?;
            let subspace = Subspace::new(mu);
            for (&q, row) in queries.iter().zip(&rows) {
                let lhs = if level == 0 {
                    fold_row_k_first(row, &level_folds, ctr)
                } else {
                    fold_row_ext(ext_row(row), &level_folds, ctr)
                };
                let rhs = novel_eval_ek(&residual, &novel_basis_at(&subspace, q).into_iter().collect::<Vec<_>>(), ctr);
                if lhs != rhs {
                    return Err("whir final query check failed");
                }
            }
            let (tail, sc_claim) = crate::field_ops::verify_sumcheck(tr, ctr, claim, 3, &vec![None; mu])?;
            let point = [&folds[..], &tail].concat();
            let lane_folds = config.folds[0];
            let rot_point = [&point[lane_folds..], &point[..lane_folds]].concat();

            fn eq_suffix_memo(
                bit_idx: usize,
                rem_off: usize,
                rot_point: &[F192],
                memo: &mut std::collections::HashMap<(usize, usize), F192>,
                ctr: &mut OpCounter,
            ) -> F192 {
                if bit_idx >= rot_point.len() {
                    return F192::ONE;
                }
                if let Some(&v) = memo.get(&(bit_idx, rem_off)) {
                    return v;
                }
                let tail = eq_suffix_memo(bit_idx + 1, rem_off >> 1, rot_point, memo, ctr);
                let p = rot_point[bit_idx];
                let factor = if (rem_off & 1) == 1 { p } else { F192::ONE + p };
                let v = ctr.mul_ee(tail, factor);
                memo.insert((bit_idx, rem_off), v);
                v
            }
            let mut suffix_memo: std::collections::HashMap<(usize, usize), F192> =
                std::collections::HashMap::new();
            let mut weight = F192::ZERO;
            if let Some(ref c_k) = c_k {
                for ((r_pt, _), &lam) in ring_claims.iter().zip(ring_lambdas) {
                    let qk_vars = r_pt.len();
                    let eq_hi = eq_suffix_memo(
                        qk_vars,
                        ring_offset >> qk_vars,
                        &rot_point,
                        &mut suffix_memo,
                        ctr,
                    );
                    let rw = ring_weight_ctr(r_pt, &rot_point[..qk_vars], c_k, ctr);
                    let t_w = ctr.mul_ee(eq_hi, rw);
                    weight += ctr.mul_ee(lam, t_w);
                }
            }
            // Share prefix `eq_eval` and suffix `offset` tree across claims!
            let mut eq_cache: Vec<(&[F192], F192)> = Vec::new();
            for ((StackClaim { offset, low_point }, _), &lam) in all_claims.iter().zip(point_lambdas) {
                let lp = low_point.as_slice();
                let low_eq = if let Some((_, v)) = eq_cache.iter().find(|(prev, _)| *prev == lp) {
                    *v
                } else {
                    let best_prefix = eq_cache
                        .iter()
                        .filter(|(prev, _)| prev.len() < lp.len() && &lp[..prev.len()] == *prev)
                        .max_by_key(|(prev, _)| prev.len());
                    let v = if let Some((prev, prev_val)) = best_prefix {
                        let tail = ctr.eq_eval(&lp[prev.len()..], &rot_point[prev.len()..lp.len()]);
                        ctr.mul_ee(*prev_val, tail)
                    } else {
                        ctr.eq_eval(lp, &rot_point[..lp.len()])
                    };
                    eq_cache.push((lp, v));
                    v
                };
                let hi = eq_suffix_memo(lp.len(), offset >> lp.len(), &rot_point, &mut suffix_memo, ctr);
                let eq_hi = ctr.mul_ee(low_eq, hi);
                weight += ctr.mul_ee(lam, eq_hi);
            }
            for g in &glued {
                let pt = &point[g.fold_start..];
                let w_g = if let Some(ref ood_p) = g.ood_point {
                    ctr.eq_eval(ood_p, pt)
                } else if let Some((g_mu, ref g_q, ref g_qw)) = g.queries {
                    induced_weight_ctr(g_mu, g_q, g_qw, pt, ctr)
                } else {
                    unreachable!()
                };
                weight += ctr.mul_ee(g.scalar, w_g);
            }

            let res_eval = ctr.multilinear_eval(&residual, &tail);
            if ctr.mul_ee(weight, res_eval) != sc_claim {
                return Err("whir terminal check failed");
            }
            return Ok(());
        }

        let next_root = tr.next_bytes32()?;
        let ood_point = tr.samples(mu);
        let ood_value = tr.next_scalar()?;
        tr.verify_pow(config.pow_bits[level])?;
        let queries = tr.sample_queries(depth, config.queries[level]);
        let lambda = tr.sample();
        let query_weights = ctr.powers(lambda, queries.len());
        let rows = verify_merkle(tr, current_root, depth, &queries, row_words)?;

        let mut batched = F192::ZERO;
        for (row, &qw) in rows.iter().zip(&query_weights) {
            let f_val = if level == 0 {
                fold_row_k_first(row, &level_folds, ctr)
            } else {
                fold_row_ext(ext_row(row), &level_folds, ctr)
            };
            batched += ctr.mul_ee(qw, f_val);
        }

        claim += ctr.mul_ee(lambda, ood_value);
        glued.push(GluedClaim {
            scalar: lambda,
            fold_start: folds.len(),
            ood_point: Some(ood_point),
            queries: None,
        });
        let lambda2 = ctr.sq_e(lambda);
        claim += ctr.mul_ee(lambda2, batched);
        glued.push(GluedClaim {
            scalar: lambda2,
            fold_start: folds.len(),
            ood_point: None,
            queries: Some((mu, queries, query_weights)),
        });
        current_root = next_root;
    }

    Err("whir finished without terminal level")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn whir_dev_and_ring_roundtrip() {
        let log_n = 16;
        let qk_vars = 14;
        let cfg = Stage1WhirConfig::dev_test(log_n);
        let mut s = 0x1234_5678_9abc_def1u64;
        let mut nxt = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let stack: Vec<F64> = (0..(1 << log_n)).map(|_| F64(nxt())).collect();
        let vk = [3u8; 32];
        let pub_in = [F192::ONE, F192::Y];
        let mut ps = ProverTranscript::new(b"whir-unit", &vk, &pub_in);
        let comm = commit_stack(&mut ps, &stack, cfg.clone());

        let p0: Vec<F192> = (0..12).map(|_| F192::new(nxt(), nxt(), nxt())).collect();
        let v0 = mle_eval_par(&stack[..1 << 12], &p0);
        let c0 = StackClaim { offset: 0, low_point: p0 };

        let r_pt: Vec<F192> = (0..qk_vars).map(|_| F192::new(nxt(), nxt(), nxt())).collect();
        let eq_r = eq_table(&r_pt);
        let slices: [F192; 64] = std::array::from_fn(|bit| {
            (0..(1 << qk_vars))
                .filter(|&u| ((stack[u].0 >> bit) & 1) == 1)
                .map(|u| eq_r[u])
                .sum()
        });

        let ring = RingSwitchOpen {
            offset: 0,
            points: vec![r_pt.clone()],
        };
        open_stack(&mut ps, comm, stack, &[c0.clone()], &ring);
        let proof = ps.proof;

        let mut tr = VerifierTranscript::new(b"whir-unit", &vk, &pub_in, &proof);
        let mut ctr = OpCounter::default();
        verify_stack(&mut tr, &mut ctr, &cfg, &[(c0, v0)], 0, &[(r_pt, slices)]).expect("verify_stack");
        assert!(tr.finish().is_ok());
        eprintln!(
            "whir_dev(log=16): proof={}B keccak={} f192_muls={}",
            proof.len(),
            tr.sponge.keccak_f_calls,
            ctr.f192_muls
        );
    }

    #[test]
    fn whir_23_configs_benchmark() {
        let log_n = 23;
        let stack: Vec<F64> = (0..(1 << log_n)).map(|i| F64((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))).collect();
        let vk = [5u8; 32];
        let pub_in = [F192::ONE, F192::Y];
        for (name, cfg) in [("jb124", Stage1WhirConfig::jb124(log_n))] {
            let mut ps = ProverTranscript::new(b"whir-23", &vk, &pub_in);
            let t0 = Instant::now();
            let comm = commit_stack(&mut ps, &stack, cfg.clone());
            let c_ms = t0.elapsed().as_secs_f64() * 1e3;
            let p0: Vec<F192> = (0..17).map(|i| F192::new(i as u64 + 1, 2, 3)).collect();
            let v0 = mle_eval_par(&stack[..1 << 17], &p0);
            let c0 = StackClaim { offset: 0, low_point: p0 };
            let r_pt: Vec<F192> = (0..21).map(|i| F192::new(i as u64 + 7, 11, 13)).collect();
            let ring = RingSwitchOpen {
                offset: 0,
                points: vec![r_pt.clone()],
            };
            let eq_r = eq_table(&r_pt);
            let slices: [F192; 64] = std::array::from_fn(|bit| {
                (0..(1 << 21))
                    .filter(|&u| ((stack[u].0 >> bit) & 1) == 1)
                    .map(|u| eq_r[u])
                    .sum()
            });

            let t1 = Instant::now();
            open_stack(&mut ps, comm, stack.clone(), &[c0.clone()], &ring);
            let o_ms = t1.elapsed().as_secs_f64() * 1e3;
            let proof = ps.proof;

            let mut tr = VerifierTranscript::new(b"whir-23", &vk, &pub_in, &proof);
            let mut ctr = OpCounter::default();
            let t2 = Instant::now();
            verify_stack(&mut tr, &mut ctr, &cfg, &[(c0, v0)], 0, &[(r_pt, slices)]).expect("verify_stack");
            let v_ms = t2.elapsed().as_secs_f64() * 1e3;
            assert!(tr.finish().is_ok());
            eprintln!(
                "[{name}] commit={c_ms:.1}ms open={o_ms:.1}ms total={:.1}ms verify={v_ms:.2}ms proof={}B keccak={} f192_muls={} e_k={} clmul64={}",
                c_ms + o_ms,
                proof.len(),
                tr.sponge.keccak_f_calls,
                ctr.f192_muls,
                ctr.e_k_muls,
                ctr.clmul64_total(),
            );
        }
    }
}
