// CREDIT: https://github.com/succinctlabs/flock (flock-core), MIT OR Apache-2.0.
// CREDIT: https://github.com/binius-zk/binius64, Apache-2.0.
// Copyright 2025 The Binius Developers
// Copyright 2025 Irreducible, Inc.
// Modifications copyright 2026 Succinct Labs, Benedikt Bunz, William Wang
// SPDX-License-Identifier: Apache-2.0 OR MIT
//
// The rectangular (f = 64, e = 192) generalization of binius64's DP24 ring switch, and a port of its
// `crates/math/src/tensor_algebra.rs`.

//! Ring switching (Annex A): a claim on the bits of the packed witness, at an `E`-point, becomes a claim on the
//! packed `K` words against a transparent `E`-valued weight.
//!
//! A claim on `q_keccak`, `2^n` words of 64 bits each, is its 64 bit slices at a suffix point `r`,
//! `s_hat_v[i] = sum_y eq(r, y) bit_i(q[y])`, which the caller has sent and checked. Their tensor-algebra transpose is
//! 192 `K` elements `t_w` (`transpose_s_hat`). After the challenges of an F_2-linear map `Phi: E -> E`
//! (`coordinate_weights`), the claim is
//!
//! ```text
//!     sum_y Phi(eq(r, y)) q[y] = sum_w Phi(b_w) t_w
//! ```
//!
//! over the coordinate basis `b_w` of `E`: a weighted claim on the packed words, which the stacked opening proves. A
//! nonzero error in the slices survives with probability at most `2 / |E|` (`coordinate_weights`).

use primitives::field::{F64, F192};

/// The degree of `E` over F_2.
pub(crate) const DEGREE_E: usize = 192;

/// The challenges of the batching map: `f_0..f_7`, then `g_0..g_7`.
pub(crate) const MAP_CHALLENGES: usize = 16;

/// `Phi(b_w)` for every coordinate basis element `b_w = x^i y^j` of `E`, `w = 64 j + i` (the order of
/// [`transpose_s_hat`]), where
///
/// ```text
///     Psi(v) = sum_(b<8) g_b v^(2^b),    Phi(v) = sum_(p<8) f_p Psi(v)^(2^(8p)).
/// ```
///
/// `Phi` is F_2-linear, so `sum_w Phi(b_w) t_w = sum_j x^j Phi(y_j)` for the row view `y` and the column view `t` of
/// the same tensor-algebra element: a verifier evaluates the batched claim from the sixteen challenges, as the
/// recursion guest does. Expanding puts one term at every Frobenius exponent below 64:
/// `Phi(v) = sum_(k<64) C_k v^(2^k)` with `C_(8p+b) = f_p g_b^(2^(8p))`.
///
/// A nonzero error on the transposed slices survives the batched check with probability at most `2 / |E|` (Annex A,
/// `rs:map`).
pub(crate) fn coordinate_weights(challenges: &[F192; MAP_CHALLENGES]) -> [F192; DEGREE_E] {
    std::array::from_fn(|w| apply_map(F192::unit(w), challenges))
}

/// `Phi(value)` of [`coordinate_weights`], stage by stage.
fn apply_map(value: F192, challenges: &[F192; MAP_CHALLENGES]) -> F192 {
    let (f, g) = challenges.split_at(MAP_CHALLENGES / 2);
    let mut frobenius = value;
    let mut psi = F192::ZERO;
    for &g_b in g {
        psi += g_b * frobenius;
        frobenius = frobenius.square();
    }
    let mut phi = F192::ZERO;
    for &f_p in f {
        phi += f_p * psi;
        for _ in 0..8 {
            psi = psi.square();
        }
    }
    phi
}

/// The rectangular tensor-algebra transpose: the row view `s_hat_v` of a `K (x) E` element, 64 `E` elements, to its
/// column view, 192 `K` elements: bit `i` of `s_hat_u[w]` is bit `w` of `s_hat_v[i]`.
pub(crate) fn transpose_s_hat(s_hat_v: &[F192; 64]) -> [F64; DEGREE_E] {
    let mut s_hat_u = [F64::ZERO; DEGREE_E];
    for (i, elem) in s_hat_v.iter().enumerate() {
        for w in set_bits(*elem) {
            s_hat_u[w].0 |= 1u64 << i;
        }
    }
    s_hat_u
}

/// The positions `w = 64 j + i` of the set bits of an `E` element in the basis `x^i y^j`, ascending.
fn set_bits(value: F192) -> impl Iterator<Item = usize> {
    value.to_limbs().into_iter().enumerate().flat_map(|(j, mut limb)| {
        std::iter::from_fn(move || {
            (limb != 0).then(|| {
                let i = limb.trailing_zeros() as usize;
                limb &= limb - 1;
                64 * j + i
            })
        })
    })
}

/// A ring claim's weight `Phi(eq(point, y))` over its suffix domain, `Phi` an F_2-linear map given by its images of
/// the coordinate basis, the claim's batching scalar included.
pub(crate) struct RingWeight {
    pub(crate) phi: [F192; DEGREE_E],
    pub(crate) point: Vec<F192>,
}

impl RingWeight {
    /// `Phi(value)`.
    pub(crate) fn apply(&self, value: F192) -> F192 {
        set_bits(value).map(|w| self.phi[w]).sum()
    }
}

