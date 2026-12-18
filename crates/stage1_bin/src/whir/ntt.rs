// CREDIT: https://github.com/succinctlabs/flock (flock-core), MIT OR Apache-2.0.
//! The additive NTT (Lin-Chung-Han novel polynomial basis, Annex D), the Reed-Solomon encoder of every WHIR commitment.
//!
//! - A buffer is `2^log_d` rows of `num_ntts` words, and each word of a row is one lane: an independent transform.
//! - Layer `i` cuts the rows into `2^i` blocks and pairs each block's top half with its bottom half, row by row, under
//!   one twiddle per block: layer 0 pairs rows half the domain apart, the last layer adjacent rows.
//! - A codeword is `2^r` copies of the message, `r` the log inverse rate, transformed from layer `r` on.
//! - An `E` element is three `K` words and the twiddles lie in `K`, so an `E`-valued encode is the base transform over
//!   three times the lanes.
//!
//! A transform on the pool runs in two phases, so that a large buffer takes few passes over memory (the in-place
//! encode, on one thread, runs the second alone):
//!
//! 1. The layers with fewer blocks than the pool has tasks run together, in one pass.
//! 2. Then each block of the next layer runs the rest on its own, depth first: three layers per pass while the block is
//!    larger than a task's `CHUNK`, then one at a time, in cache. Once a block of at most `CHUNK` words has all its
//!    layers, it goes to the caller's sink while still in cache: the commitments hash it into Merkle leaves there.

use core::ops::{Add, Mul};

use primitives::field::{F64, F64x8};
use primitives::log2_strict_usize;

/// Words of a block that a task transforms in cache and hands to the sink.
const CHUNK: usize = 1 << 14;

/// Words of each block a multi-layer pass takes at a time, so that they stay in L1 through every layer.
const RUN: usize = 1 << 7;

/// Words of a codeword that its first, parallel write produces at a time.
const ITEM: usize = 1 << 12;

/// `u' = u + v t; v' = v + u'`.
#[inline(always)]
fn forward<T: Copy + Add<Output = T> + Mul<Output = T>>(u: T, v: T, t: T) -> (T, T) {
    let u = u + v * t;
    (u, v + u)
}

/// The inverse of [`forward`]: `v' = v + u; u' = u + v' t`.
#[inline(always)]
fn inverse<T: Copy + Add<Output = T> + Mul<Output = T>>(u: T, v: T, t: T) -> (T, T) {
    let v = v + u;
    (u + v * t, v)
}

/// `step` on every word pair of two rows under twiddle `t`: eight words at a time, then the rest one by one.
#[inline(always)]
fn zip_rows(
    top: &mut [F64],
    bot: &mut [F64],
    t: F64,
    step8: impl Fn(F64x8, F64x8, F64x8) -> (F64x8, F64x8),
    step: impl Fn(F64, F64, F64) -> (F64, F64),
) {
    let ((top8, top1), (bot8, bot1)) = (top.as_chunks_mut::<8>(), bot.as_chunks_mut::<8>());
    let t8 = F64x8::splat(t);
    for (u, v) in top8.iter_mut().zip(bot8) {
        let (eu, ev) = step8(F64x8::from_array(u), F64x8::from_array(v), t8);
        (*u, *v) = (eu.to_array(), ev.to_array());
    }
    for (u, v) in top1.iter_mut().zip(bot1) {
        (*u, *v) = step(*u, *v, t);
    }
}

/// [`forward`] over a pair of rows.
fn butterfly(top: &mut [F64], bot: &mut [F64], t: F64) {
    zip_rows(top, bot, t, forward, forward);
}

/// The words of `msg` repeated end to end, from word `at`, over `out`.
fn copy_cyclic(msg: &[F64], at: usize, mut out: &mut [F64]) {
    let mut at = at % msg.len();
    while !out.is_empty() {
        let n = out.len().min(msg.len() - at);
        out[..n].copy_from_slice(&msg[at..at + n]);
        (out, at) = (&mut out[n..], 0);
    }
}

/// A buffer of `len` words written once, by the pool, [`ITEM`] words at a time: `fill(w, out)` writes the words from
/// `w`, and may run past `len`. It saves the zero fill of a buffer then overwritten.
fn written(len: usize, fill: impl Fn(usize, &mut [F64]) + Sync) -> Vec<F64> {
    super::collect_chunks(len, |i| {
        let mut out = [F64::ZERO; ITEM];
        fill(i * ITEM, &mut out);
        out
    })
}

/// Additive NTT over `K` on the standard polynomial-basis subspace `{1, x, x^2, ...}`: the integers under their
/// natural encoding.
#[derive(Clone, Debug)]
pub struct AdditiveNttF64 {
    /// Row `i` holds the normalized subspace polynomial `s_i` at `x^j` for every `j > i`, rows end to end.
    rows: Vec<F64>,
    /// The basis dimension: the log of the largest domain.
    dim: usize,
}

impl AdditiveNttF64 {
    /// The transform on domains of up to `2^dim` points, `dim <= 63` so that the domain stays in `K`.
    pub fn standard(dim: usize) -> Self {
        assert!(dim <= 63, "standard NTT requires dim <= 63");
        // `s_0(v) = v` and `s_(i+1)(v) = s_i(v) (s_i(v) + s_i(x^i))`; row `i` is scaled so that `s_i(x^i) = 1`, which
        // it leaves out.
        let mut rows = Vec::with_capacity(dim * (dim + 1) / 2);
        let mut s: Vec<F64> = (0..dim).map(|j| F64(1 << j)).collect();
        while let Some((&first, rest)) = s.split_first() {
            let inv = first.inv();
            rows.extend(rest.iter().map(|&v| v * inv));
            s = rest.iter().map(|&v| v * (v + first)).collect();
        }
        Self { rows, dim }
    }

    /// Twiddle of one block at one layer: `s_i(sum_j bit_j(block) x^(i+1+j))`, `i = dim - layer - 1`. The normalized
    /// `s_i` is F_2-linear, so this is a subset sum of row `i`.
    pub fn twiddle(&self, layer: usize, block: usize) -> F64 {
        let i = self.dim - layer - 1;
        // Row `i` starts after `(dim - 1) + (dim - 2) + ... + (dim - i)` values.
        let row = &self.rows[i * self.dim - i * (i + 1) / 2..][..layer];
        row.iter()
            .enumerate()
            .filter(|(j, _)| (block >> j) & 1 == 1)
            .map(|(_, &s)| s)
            .sum()
    }

    /// Layers `start..log_d` over `data`, `2^log_d` rows of `num_ntts` words, handing `done` each block of finished
    /// rows while it is still in cache, with the run of `out`, one element per row, at the same place.
    fn transform<O: Send>(
        &self,
        data: &mut [F64],
        num_ntts: usize,
        start: usize,
        out: &mut [O],
        done: impl Fn(&[F64], &mut [O]) + Sync,
    ) {
        let log_d = log2_strict_usize(data.len() / num_ntts);
        // A table transforms exactly its own domain: a smaller one has other twiddles.
        assert!(log_d == self.dim && start <= log_d);
        assert_eq!(data.len(), out.len() * num_ntts, "one output per row");
        // The first layer with as many blocks as the pool has tasks, `start` for a buffer too small to share out.
        let tasks = 4 * parallel::num_threads();
        let split = if data.len() < CHUNK {
            start
        } else {
            (start..log_d).find(|&layer| 1 << layer >= tasks).unwrap_or(log_d)
        };
        self.top_layers(data, num_ntts << (log_d - split), start, split);
        let rows = 1 << (log_d - split);
        let mut blocks: Vec<_> = data
            .chunks_exact_mut(rows * num_ntts)
            .zip(out.chunks_exact_mut(rows))
            .collect();
        parallel::chunks_mut(&mut blocks, 1, |b, block| {
            let (block, out) = &mut block[0];
            self.transform_block(block, out, num_ntts, split, b, &done);
        });
    }

    /// Layers `start..split` in one pass, the blocks of `split` being `slab` words.
    ///
    /// Those layers pair rows at one place in different blocks of `split` inside one block of `start`, so a task takes
    /// the same run of words of each of those blocks and runs all the layers on it.
    fn top_layers(&self, data: &mut [F64], slab: usize, start: usize, split: usize) {
        let g = split - start;
        if g == 0 {
            return;
        }
        let run = (CHUNK >> g).max(64);
        let mut tasks = Vec::new();
        for (b, block) in data.chunks_exact_mut(slab << g).enumerate() {
            let mut slabs: Vec<_> = block.chunks_exact_mut(slab).map(|s| s.chunks_mut(run)).collect();
            for _ in 0..slab.div_ceil(run) {
                let runs: Vec<&mut [F64]> = slabs.iter_mut().map(|s| s.next().expect("equal slabs")).collect();
                tasks.push((b, runs));
            }
        }
        parallel::chunks_mut(&mut tasks, 1, |_, task| {
            let (b, runs) = &mut task[0];
            self.layers(runs, start, *b);
        });
    }

    /// Layers `layer..layer + g` over block `index` of `layer`, on equal runs of words at one place in each of its `2^g`
    /// blocks of `layer + g`, [`RUN`] words of each at a time.
    fn layers(&self, runs: &mut [&mut [F64]], layer: usize, index: usize) {
        let g = runs.len().ilog2() as usize;
        // `g <= 3` in recursive transform_block, up to `~10` in `top_layers`
        let mut pairs = [(0usize, 0usize, F64::ZERO); 64];
        let mut n_pairs = 0usize;
        for i in 0..g {
            let half = 1 << (g - 1 - i);
            for j in (0..(1usize << g)).filter(|j| j & half == 0) {
                let t = self.twiddle(layer + i, (index << i) | (j >> (g - i)));
                if n_pairs < pairs.len() {
                    pairs[n_pairs] = (j, half, t);
                    n_pairs += 1;
                }
            }
        }
        if (g << (g.saturating_sub(1))) <= pairs.len() {
            let len = runs[0].len();
            for at in (0..len).step_by(RUN) {
                let at = at..(at + RUN).min(len);
                for &(j, half, t) in &pairs[..n_pairs] {
                    let (lo, hi) = runs.split_at_mut(j + half);
                    butterfly(&mut lo[j][at.clone()], &mut hi[0][at.clone()], t);
                }
            }
            return;
        }
        let dyn_pairs: Vec<(usize, usize, F64)> = (0..g)
            .flat_map(|i| {
                let half = 1 << (g - 1 - i);
                (0..1usize << g)
                    .filter(move |j| j & half == 0)
                    .map(move |j| (j, half, self.twiddle(layer + i, index << i | j >> (g - i))))
            })
            .collect();
        let len = runs[0].len();
        for at in (0..len).step_by(RUN) {
            let at = at..(at + RUN).min(len);
            for &(j, half, t) in &dyn_pairs {
                let (lo, hi) = runs.split_at_mut(j + half);
                butterfly(&mut lo[j][at.clone()], &mut hi[0][at.clone()], t);
            }
        }
    }

    /// Layers `layer..` over block `index` of `layer`, depth first: three per pass while the block is larger than a
    /// task's [`CHUNK`], as each pass goes to memory, then the rest in cache, after which the block goes to `done`.
    fn transform_block<O>(
        &self,
        block: &mut [F64],
        out: &mut [O],
        num_ntts: usize,
        layer: usize,
        index: usize,
        done: &impl Fn(&[F64], &mut [O]),
    ) {
        let rows = block.len() / num_ntts;
        if block.len() <= CHUNK || rows == 1 {
            self.transform_in_cache(block, num_ntts, layer, index);
            return done(block, out);
        }
        let g = rows.ilog2().min(3) as usize;
        let sub = block.len() >> g;
        self.layers(&mut block.chunks_exact_mut(sub).collect::<Vec<_>>(), layer, index);
        for (j, (block, out)) in block
            .chunks_exact_mut(sub)
            .zip(out.chunks_exact_mut(rows >> g))
            .enumerate()
        {
            self.transform_block(block, out, num_ntts, layer + g, index << g | j, done);
        }
    }

    /// Layers `layer..` over block `index` of `layer`, one at a time, depth first.
    fn transform_in_cache(&self, block: &mut [F64], num_ntts: usize, layer: usize, index: usize) {
        if block.len() > num_ntts {
            let (top, bot) = block.split_at_mut(block.len() / 2);
            butterfly(top, bot, self.twiddle(layer, index));
            self.transform_in_cache(top, num_ntts, layer + 1, 2 * index);
            self.transform_in_cache(bot, num_ntts, layer + 1, 2 * index + 1);
        }
    }

    /// RS-encode the row-major message in the first `2^-log_inv_rate` of `data`, `num_ntts` lanes a row: every coset
    /// becomes a copy of it, then the transform runs from layer `log_inv_rate`, on one thread: each copy is a block of
    /// that layer, taken by the second phase alone.
    pub fn encode_interleaved_in_place(&self, data: &mut [F64], num_ntts: usize, log_inv_rate: usize) {
        assert_eq!(data.len() % num_ntts, 0, "whole rows");
        let log_d = log2_strict_usize(data.len() / num_ntts);
        // A table transforms exactly its own domain: a smaller one has other twiddles.
        assert!(log_d == self.dim && log_inv_rate <= log_d);
        let (msg, rest) = data.split_at_mut(data.len() >> log_inv_rate);
        copy_cyclic(msg, 0, rest);
        let (coset, rows) = (msg.len(), msg.len() / num_ntts);
        for (b, block) in data.chunks_exact_mut(coset).enumerate() {
            self.transform_block(block, &mut vec![(); rows], num_ntts, log_inv_rate, b, &|_, _| {});
        }
    }

    /// The codeword of a row-major message held apart, `num_ntts` lanes a row, each block of its rows handed to `done`
    /// once finished, with their outputs in `out`, one per row.
    pub(crate) fn encode_rows<O: Send>(
        &self,
        msg: &[F64],
        num_ntts: usize,
        log_inv_rate: usize,
        out: &mut [O],
        done: impl Fn(&[F64], &mut [O]) + Sync,
    ) -> Vec<F64> {
        let mut data = written(msg.len() << log_inv_rate, |w, out| copy_cyclic(msg, w, out));
        self.transform(&mut data, num_ntts, log_inv_rate, out, done);
        data
    }

    /// The codeword of a lane-major message, `n_lanes` blocks of `2^log_rows` words: a row of the codeword holds one
    /// word of every block, block `n_lanes - 1 - t` in lane `t`. Its rows go to `done` as in [`Self::encode_rows`].
    pub(crate) fn encode_lane_major<O: Send>(
        &self,
        msg: &[F64],
        n_lanes: usize,
        log_inv_rate: usize,
        out: &mut [O],
        done: impl Fn(&[F64], &mut [O]) + Sync,
    ) -> Vec<F64> {
        let msg_rows = msg.len() / n_lanes;
        assert!(
            msg.len() == n_lanes * msg_rows && msg_rows.is_power_of_two(),
            "the message is n_lanes lane blocks"
        );
        // A piece of the codeword reads each lane block along the rows it covers: the blocks lie a power of two apart,
        // and reading them across would keep evicting each other from the cache.
        let mut data = written(msg.len() << log_inv_rate, |w, out| {
            if w % n_lanes == 0 && out.len() % n_lanes == 0 && (out.len() / n_lanes) <= msg_rows {
                let row0 = (w / n_lanes) & (msg_rows - 1);
                let n_rows = out.len() / n_lanes;
                if row0 + n_rows <= msg_rows {
                    for (t, block) in msg.chunks_exact(msg_rows).rev().enumerate() {
                        let src = &block[row0..row0 + n_rows];
                        for (row, &val) in src.iter().enumerate() {
                            out[row * n_lanes + t] = val;
                        }
                    }
                    return;
                }
            }
            for (t, block) in msg.chunks_exact(msg_rows).rev().enumerate() {
                for r in w / n_lanes..(w + out.len()).div_ceil(n_lanes) {
                    if let Some(o) = (r * n_lanes + t).checked_sub(w).and_then(|i| out.get_mut(i)) {
                        *o = block[r & (msg_rows - 1)];
                    }
                }
            }
        });
        self.transform(&mut data, n_lanes, log_inv_rate, out, done);
        data
    }

    /// Recover novel-basis coefficients from evaluations, `num_ntts` lanes a row, on one thread.
    pub fn inverse_transform(&self, data: &mut [F64], num_ntts: usize) {
        let log_d = log2_strict_usize(data.len() / num_ntts);
        // A table transforms exactly its own domain: a smaller one has other twiddles.
        assert_eq!(log_d, self.dim);
        for layer in (0..log_d).rev() {
            let half = num_ntts << (log_d - layer - 1);
            for (b, block) in data.chunks_exact_mut(2 * half).enumerate() {
                let (top, bot) = block.split_at_mut(half);
                zip_rows(top, bot, self.twiddle(layer, b), inverse, inverse);
            }
        }
    }
}

