// CREDIT: https://github.com/succinctlabs/flock (flock-core), MIT OR Apache-2.0.
// Copyright (c) 2026 Bain Capital Crypto, LP and Ron Rothblum
// Modifications copyright 2026 Succinct Labs, Benedikt Bunz, William Wang
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! The LCH novel basis over `K` (standard basis `v_i = x^i`), and the induction of a level's query weights onto the
//! message's coefficients.

use primitives::field::{Acc8, F64, F64x8, F192, F192x8};
use verifier::Subspace;

/// `basis_poly[j] = sum_i w_i X_j(q_i)` over the `2^log_msg_cols` coefficients `j`: the queries' column weights,
/// batched by `weights`.
///
/// `X_j` is the product of `What_k` over the bits `k` of `j`, so it splits into a factor `L(j_lo)` on the low bits
/// and `H(j_hi)` on the high ones, and a run of coefficients that share `j_hi` is `sum_i (w_i H_i(j_hi)) L_i(j_lo)`.
pub(crate) fn induce_basis(log_msg_cols: usize, queries: &[usize], weights: &[F192]) -> Vec<F192> {
    assert_eq!(queries.len(), weights.len());
    let lo = log_msg_cols / 2;
    let subspace = Subspace::new(log_msg_cols);
    let tables = parallel::map_collect(queries.len(), |i| {
        let what = novel_basis_at(&subspace, queries[i]);
        let mut low = tensor(&what[..lo]);
        // Whole lanes of eight, zero past the table.
        low.resize(low.len().next_multiple_of(8), F64::ZERO);
        (low, tensor(&what[lo..log_msg_cols]))
    });
    let mut basis = parallel::filled(1 << log_msg_cols, F192::ZERO);
    parallel::chunks_mut(&mut basis, 1 << lo, |j_hi, out| {
        let mut acc = vec![Acc8::ZERO; out.len().div_ceil(8)];
        for ((low, high), &w) in tables.iter().zip(weights) {
            let scale = F192x8::splat(w.mul_base(high[j_hi]));
            for (acc, low) in acc.iter_mut().zip(low.as_chunks::<8>().0) {
                *acc += scale.mul_base_unreduced(F64x8::from_array(low));
            }
        }
        for (o, acc) in out.chunks_mut(8).zip(acc) {
            o.copy_from_slice(&acc.reduce().to_array()[..o.len()]);
        }
    });
    basis
}

/// `t[j] = prod_k s[k]^(bit k of j)`.
fn tensor(s: &[F64]) -> Vec<F64> {
    let mut t = vec![F64::ONE];
    for &x in s {
        t.extend_from_within(..);
        let half = t.len() / 2;
        t[half..].iter_mut().for_each(|v| *v *= x);
    }
    t
}

/// `What_i(x)` for `i <= mu`, `subspace` being `Subspace::new(mu)`, at the domain point `x`, the integer's `K`
/// element.
pub(crate) fn novel_basis_at(subspace: &Subspace, x: usize) -> Vec<F64> {
    subspace
        .at(verifier::K(x as u64))
        .into_iter()
        .map(|k| F64(k.0))
        .collect()
}

