//! Multilinear & univariate sumcheck helpers over `P128`.

use rayon::prelude::*;

use p128_whir::field::P128;

pub const INV_TWO: P128 = P128::inv_two_pow(1);

const INV_FACT_MAX: usize = 16;

const fn build_inv_facts() -> [P128; INV_FACT_MAX + 1] {
    let mut out = [P128::ONE; INV_FACT_MAX + 1];
    let mut fact = P128::ONE;
    let mut k = 1usize;
    while k <= INV_FACT_MAX {
        fact = fact.mul_p128(P128::from_u64(k as u64));
        out[k] = fact.inv();
        k += 1;
    }
    out
}

pub const INV_FACTS: [P128; INV_FACT_MAX + 1] = build_inv_facts();

pub fn eval_eq_lsb(r: &[P128], scale: P128) -> Vec<P128> {
    if r.len() >= 17 {
        let eq_lo = eval_eq_lsb(&r[..16], scale);
        let eq_hi = eval_eq_lsb(&r[16..], P128::ONE);
        return (0..(1usize << r.len()))
            .into_par_iter()
            .with_min_len(4096)
            .map(|i| eq_hi[i >> 16] * eq_lo[i & 0xffff])
            .collect();
    }
    let mut eq = vec![scale; 1 << r.len()];
    for (b, &rb) in r.iter().enumerate() {
        let omr = P128::ONE - rb;
        let step = 1usize << b;
        let active_len = 2 * step;
        if b < 13 {
            for j in 0..step {
                let v = eq[j];
                eq[j] = v * omr;
                eq[j + step] = v * rb;
            }
        } else {
            let (lo, hi) = eq[0..active_len].split_at_mut(step);
            lo.par_iter_mut()
                .zip(hi.par_iter_mut())
                .for_each(|(l, h)| {
                    let v = *l;
                    *l = v * omr;
                    *h = v * rb;
                });
        }
    }
    eq
}

#[inline]
pub fn eq_eval(r: &[P128], s: &[P128]) -> P128 {
    assert_eq!(r.len(), s.len());
    let mut acc = P128::ONE;
    for (&ri, &si) in r.iter().zip(s.iter()) {
        acc *= ri * si + (P128::ONE - ri) * (P128::ONE - si);
    }
    acc
}

#[inline]
pub fn eq_const_lsb(r: &[P128], idx: usize) -> P128 {
    let mut acc = P128::ONE;
    for (b, &ri) in r.iter().enumerate() {
        acc *= if ((idx >> b) & 1) == 1 {
            ri
        } else {
            P128::ONE - ri
        };
    }
    acc
}

/// Newton forward-difference evaluation of degree-`d` polynomial specified by `evals[0..=d]` at `0..=d`.
pub fn eval_univariate_at(evals: &[P128], r: P128) -> P128 {
    let d = evals.len() - 1;
    assert!(d <= INV_FACT_MAX);
    let mut c = [P128::ZERO; INV_FACT_MAX + 1];
    c[..=d].copy_from_slice(evals);
    for k in 1..=d {
        for i in (k..=d).rev() {
            let prev = c[i - 1];
            c[i] -= prev;
        }
    }
    let mut acc = c[d] * INV_FACTS[d];
    for k in (0..d).rev() {
        acc = acc * (r - P128::from_u64(k as u64)) + c[k] * INV_FACTS[k];
    }
    acc
}

/// Reconstruct full `[g(0), g(1), g(2), ..., g(d)]` from `sent = [g(0), g(2), ..., g(d)]` and `target = g(0) + g(1)`,
/// evaluate at `r`, and return the new claim.
pub fn verify_sumcheck_step(sent: &[P128], target: P128, r: P128) -> P128 {
    let d = sent.len();
    assert!(d >= 1 && d <= INV_FACT_MAX);
    if d == 2 {
        let g0 = sent[0];
        let g2 = sent[1];
        let g1 = target - g0;
        let c2 = (g2 + g0 - g1 - g1) * INV_TWO;
        let c1 = g1 - g0 - c2;
        return g0 + r * (c1 + r * c2);
    }
    let mut full = [P128::ZERO; INV_FACT_MAX + 1];
    full[0] = sent[0];
    full[1] = target - sent[0];
    full[2..=d].copy_from_slice(&sent[1..]);
    eval_univariate_at(&full[..=d], r)
}
