use std::sync::OnceLock;

use rayon::prelude::*;

use crate::field::P128;

/// Max NTT size cached in contiguous per-stage twiddle tables (`2^22` = 64 MiB).
const MAX_TABLE_LOG_N: usize = 22;

struct NttTables {
    /// `stage_twiddles[s]` has length `1 << s` containing `omega_{2^(s+1)}^j` for `j in 0..(1 << s)`.
    stage_twiddles: Vec<Vec<P128>>,
    /// Primitive 4th root of unity (`omega_4 = root_of_unity(2)`).
    omega_4: P128,
    /// `bit_rev_10[i]` = 10-bit reversal of `i in 0..1024`.
    bit_rev_10: Vec<u16>,
    /// `bit_rev_12[i]` = 12-bit reversal of `i in 0..4096`.
    bit_rev_12: Vec<u16>,
}

static NTT_TABLES: OnceLock<NttTables> = OnceLock::new();

fn tables() -> &'static NttTables {
    NTT_TABLES.get_or_init(|| {
        let mut stage_twiddles = Vec::with_capacity(MAX_TABLE_LOG_N);
        for s in 0..MAX_TABLE_LOG_N {
            let half = 1usize << s;
            let w = P128::root_of_unity(s + 1);
            let mut row = Vec::with_capacity(half);
            let mut cur = P128::ONE;
            for _ in 0..half {
                row.push(cur);
                cur *= w;
            }
            stage_twiddles.push(row);
        }
        let bit_rev_10 = (0..1024usize)
            .map(|i| (i.reverse_bits() >> (usize::BITS as usize - 10)) as u16)
            .collect();
        let bit_rev_12 = (0..4096usize)
            .map(|i| (i.reverse_bits() >> (usize::BITS as usize - 12)) as u16)
            .collect();
        NttTables {
            stage_twiddles,
            omega_4: P128::root_of_unity(2),
            bit_rev_10,
            bit_rev_12,
        }
    })
}

#[inline(always)]
pub fn bit_reverse(x: usize, log_n: usize) -> usize {
    if log_n == 0 {
        0
    } else {
        x.reverse_bits() >> (usize::BITS as usize - log_n)
    }
}

/// In-place bit-reversal permutation of a power-of-two slice.
pub fn bit_reverse_permute<T: Copy>(v: &mut [T]) {
    let n = v.len();
    let log_n = n.trailing_zeros() as usize;
    assert_eq!(1usize << log_n, n);
    for i in 0..n {
        let j = bit_reverse(i, log_n);
        if i < j {
            v.swap(i, j);
        }
    }
}

/// Parallel in-place inverse Möbius transform (`evals -> multilinear coeffs`) over `P128`.
/// Fuses the lowest 10 stages in L1-sized 1024-element (`16 KiB`) chunks before outer parallel passes.
pub fn evals_to_coeffs_p128(v: &mut [P128]) {
    let n = v.len().trailing_zeros() as usize;
    assert_eq!(1usize << n, v.len());
    let l1_stages = n.min(10);
    if v.len() >= (1 << 11) {
        v.par_chunks_mut(1 << l1_stages).for_each(|chunk| {
            for b in 0..l1_stages {
                let half = 1usize << b;
                for blk in chunk.chunks_exact_mut(2 * half) {
                    let (lo, hi) = blk.split_at_mut(half);
                    for i in 0..half {
                        hi[i] -= lo[i];
                    }
                }
            }
        });
    } else {
        for b in 0..l1_stages {
            let half = 1usize << b;
            for blk in v.chunks_exact_mut(2 * half) {
                let (lo, hi) = blk.split_at_mut(half);
                for i in 0..half {
                    hi[i] -= lo[i];
                }
            }
        }
    }

    for b in l1_stages..n {
        let half = 1usize << b;
        for blk in v.chunks_exact_mut(2 * half) {
            let (lo, hi) = blk.split_at_mut(half);
            hi.par_chunks_mut(2048)
                .zip(lo.par_chunks(2048))
                .for_each(|(h, l)| {
                    for i in 0..h.len() {
                        h[i] -= l[i];
                    }
                });
        }
    }
}

/// Run Radix-4 / Radix-2 DIT stages `s_start .. s_end` on `buf`, where `buf.len()` is a multiple of `1 << s_end`.
#[inline]
fn run_dit_stages_p128(buf: &mut [P128], s_start: usize, s_end: usize) {
    let tbl = tables();
    let omega_4 = tbl.omega_4;
    let mut s = s_start;

    if s == 0 && s_end >= 2 {
        for blk in buf.chunks_exact_mut(4) {
            let a0 = blk[0];
            let a1 = blk[1];
            let a2 = blk[2];
            let a3 = blk[3];
            let u0 = a0 + a1;
            let u1 = a0 - a1;
            let u2 = a2 + a3;
            let u3 = (a2 - a3) * omega_4;
            blk[0] = u0 + u2;
            blk[1] = u1 + u3;
            blk[2] = u0 - u2;
            blk[3] = u1 - u3;
        }
        s = 2;
    }

    while s + 1 < s_end {
        let q = 1usize << s;
        let step = 4 * q;
        if s + 1 < MAX_TABLE_LOG_N {
            let tw2 = &tbl.stage_twiddles[s];
            let tw4 = &tbl.stage_twiddles[s + 1];
            for blk in buf.chunks_exact_mut(step) {
                {
                    let a0 = blk[0];
                    let a1 = blk[q];
                    let a2 = blk[2 * q];
                    let a3 = blk[3 * q];
                    let u0 = a0 + a1;
                    let u1 = a0 - a1;
                    let u2 = a2 + a3;
                    let u3 = (a2 - a3) * omega_4;
                    blk[0] = u0 + u2;
                    blk[q] = u1 + u3;
                    blk[2 * q] = u0 - u2;
                    blk[3 * q] = u1 - u3;
                }
                for j in 1..q {
                    let w1 = tw4[j];
                    let w2 = tw2[j];
                    let w3 = w1 * w2;
                    let t0 = blk[j];
                    let t1 = blk[q + j] * w2;
                    let t2 = blk[2 * q + j] * w1;
                    let t3 = blk[3 * q + j] * w3;
                    let u0 = t0 + t1;
                    let u1 = t0 - t1;
                    let u2 = t2 + t3;
                    let u3 = (t2 - t3) * omega_4;
                    blk[j] = u0 + u2;
                    blk[q + j] = u1 + u3;
                    blk[2 * q + j] = u0 - u2;
                    blk[3 * q + j] = u1 - u3;
                }
            }
        } else {
            let w_step = P128::root_of_unity(s + 2);
            for blk in buf.chunks_exact_mut(step) {
                let mut w1 = P128::ONE;
                for j in 0..q {
                    let w2 = w1.square();
                    let w3 = w1 * w2;
                    let t0 = blk[j];
                    let t1 = blk[q + j] * w2;
                    let t2 = blk[2 * q + j] * w1;
                    let t3 = blk[3 * q + j] * w3;
                    let u0 = t0 + t1;
                    let u1 = t0 - t1;
                    let u2 = t2 + t3;
                    let u3 = (t2 - t3) * omega_4;
                    blk[j] = u0 + u2;
                    blk[q + j] = u1 + u3;
                    blk[2 * q + j] = u0 - u2;
                    blk[3 * q + j] = u1 - u3;
                    w1 *= w_step;
                }
            }
        }
        s += 2;
    }

    if s < s_end {
        let q = 1usize << s;
        if s < MAX_TABLE_LOG_N {
            let tw = &tbl.stage_twiddles[s];
            for blk in buf.chunks_exact_mut(2 * q) {
                let (lo, hi) = blk.split_at_mut(q);
                for j in 0..q {
                    let t = hi[j] * tw[j];
                    let u = lo[j];
                    lo[j] = u + t;
                    hi[j] = u - t;
                }
            }
        } else {
            let w_step = P128::root_of_unity(s + 1);
            for blk in buf.chunks_exact_mut(2 * q) {
                let (lo, hi) = blk.split_at_mut(q);
                let mut w = P128::ONE;
                for j in 0..q {
                    let t = hi[j] * w;
                    let u = lo[j];
                    lo[j] = u + t;
                    hi[j] = u - t;
                    w *= w_step;
                }
            }
        }
    }
}

/// Single-threaded L1/L2 cache-blocked Radix-4 + Radix-2 DIT NTT on a buffer ALREADY in bit-reversed order.
/// Computes `out[s] = sum_t in_natural[t] * root_of_unity(log_n)^{s * t}`.
pub fn ntt_dit_from_bitrev_p128(buf: &mut [P128]) {
    let n = buf.len();
    let log_n = n.trailing_zeros() as usize;
    assert_eq!(1usize << log_n, n);
    if log_n == 0 {
        return;
    }
    if log_n <= 10 {
        run_dit_stages_p128(buf, 0, log_n);
        return;
    }
    let b_l2 = log_n.min(14);
    for dst_l2 in buf.chunks_exact_mut(1 << b_l2) {
        for dst_l1 in dst_l2.chunks_exact_mut(1024) {
            run_dit_stages_p128(dst_l1, 0, 10);
        }
        if b_l2 > 10 {
            run_dit_stages_p128(dst_l2, 10, b_l2);
        }
    }
    if log_n > b_l2 {
        run_dit_stages_p128(buf, b_l2, log_n);
    }
}

/// Forward NTT in-place (`P128`): `out[s] = sum_t in[t] * root_of_unity(log_n)^{s * t}`.
pub fn ntt_p128(buf: &mut [P128]) {
    bit_reverse_permute(buf);
    ntt_dit_from_bitrev_p128(buf);
}

#[inline]
fn fill_coset_twisted_p128(src_bitrev: &[P128], dst: &mut [P128], coset_gen: P128, log_l: usize) {
    debug_assert_eq!(src_bitrev.len(), dst.len());
    debug_assert_eq!(dst.len(), 1 << log_l);
    if coset_gen == P128::ONE {
        dst.copy_from_slice(src_bitrev);
        return;
    }
    if log_l <= 10 {
        let mut pows = [P128::ONE; 1024];
        let mut cur = P128::ONE;
        for p in pows[..dst.len()].iter_mut() {
            *p = cur;
            cur *= coset_gen;
        }
        for i in 0..dst.len() {
            dst[i] = src_bitrev[i] * pows[bit_reverse(i, log_l)];
        }
        return;
    }
    if log_l <= 22 {
        let tbl = tables();
        let hi_bits = log_l - 10;
        let hi_len = 1usize << hi_bits;
        let shift_hi = 12 - hi_bits;

        let mut pow_hi = vec![P128::ONE; hi_len];
        let mut cur = P128::ONE;
        for p in pow_hi.iter_mut() {
            *p = cur;
            cur *= coset_gen;
        }

        let coset_step_lo = coset_gen.pow_u64(hi_len as u64);
        let mut pow_lo = [P128::ONE; 1024];
        cur = P128::ONE;
        for p in pow_lo.iter_mut() {
            *p = cur;
            cur *= coset_step_lo;
        }

        for hi in 0..hi_len {
            let br_hi = (tbl.bit_rev_12[hi] as usize) >> shift_hi;
            let w_hi = pow_hi[br_hi];
            let base = hi << 10;
            let src_blk = &src_bitrev[base..base + 1024];
            let dst_blk = &mut dst[base..base + 1024];
            for lo in 0..1024 {
                let br_lo = tbl.bit_rev_10[lo] as usize;
                dst_blk[lo] = src_blk[lo] * (w_hi * pow_lo[br_lo]);
            }
        }
        return;
    }

    for i in 0..dst.len() {
        dst[i] = src_bitrev[i] * coset_gen.pow_u64(bit_reverse(i, log_l) as u64);
    }
}

#[derive(Copy, Clone)]
struct SendMutPtr<T>(*mut T);
unsafe impl<T: Send> Send for SendMutPtr<T> {}
unsafe impl<T: Send> Sync for SendMutPtr<T> {}

/// Extract `M = 1 << fold` bit-reversed sub-polynomial slices `c_rev[m][i] = coeffs[m + M * bit_rev(i)]`.
/// Uses COBRA cache-blocked 3-step bit-reversal (`64 x B x 64`) when `log_l >= 14`.
pub fn build_bitrev_slices_p128(coeffs: &[P128], fold: usize) -> Vec<Vec<P128>> {
    let m_len = 1usize << fold;
    let k = coeffs.len();
    assert!(k.is_power_of_two() && k >= m_len);
    let l = k >> fold;
    let log_l = l.trailing_zeros() as usize;

    let mut slices: Vec<Vec<P128>> = (0..m_len).map(|_| vec![P128::ZERO; l]).collect();
    if log_l < 14 {
        slices.par_iter_mut().enumerate().for_each(|(m, dst)| {
            for i in 0..l {
                dst[i] = coeffs[m + m_len * bit_reverse(i, log_l)];
            }
        });
        return slices;
    }

    // COBRA: i = (a << (b_bits + 6)) | (b << 6) | c, a in 0..64, c in 0..64, b in 0..B
    let b_bits = log_l - 12;
    let b_len = 1usize << b_bits;
    let mut rev6 = [0usize; 64];
    for x in 0..64 {
        rev6[x] = bit_reverse(x, 6);
    }
    let slice_ptrs: Vec<SendMutPtr<P128>> = slices
        .iter_mut()
        .map(|v| SendMutPtr(v.as_mut_ptr()))
        .collect();

    (0..b_len).into_par_iter().for_each_init(
        || vec![P128::ZERO; m_len * 4096],
        |tile, b| {
            let rev_b = bit_reverse(b, b_bits);
            for c_rev in 0..64 {
                let t_base = (c_rev << (b_bits + 6)) | (rev_b << 6);
                let src_blk = &coeffs[t_base * m_len..(t_base + 64) * m_len];
                for a_rev in 0..64 {
                    let a = rev6[a_rev];
                    let row = &src_blk[a_rev * m_len..(a_rev + 1) * m_len];
                    let tile_col = c_rev * 64 + a;
                    for m in 0..m_len {
                        tile[m * 4096 + tile_col] = row[m];
                    }
                }
            }
            for a in 0..64 {
                let i_base = (a << (b_bits + 6)) | (b << 6);
                debug_assert!(i_base + 64 <= l);
                for m in 0..m_len {
                    let ptr = slice_ptrs[m];
                    // SAFETY: `(a, b)` ranges over disjoint `[i_base .. i_base + 64)` blocks for distinct `b`.
                    let dst = unsafe { core::slice::from_raw_parts_mut(ptr.0.add(i_base), 64) };
                    for c in 0..64 {
                        dst[c] = tile[m * 4096 + rev6[c] * 64 + a];
                    }
                }
            }
        },
    );

    slices
}

/// Compute ONE coset `e` of `M = 1 << fold` NTT slices of length `L = coeffs.len() >> fold`,
/// writing into preallocated `work[0..M][0..L]`.
pub fn eval_whir_coset_p128(
    c_rev: &[Vec<P128>],
    domain_log: usize,
    fold: usize,
    e: usize,
    work: &mut [Vec<P128>],
) {
    let m_len = 1usize << fold;
    let l = c_rev[0].len();
    let log_l = l.trailing_zeros() as usize;
    let gamma = P128::root_of_unity(domain_log - fold);
    let coset_gen = gamma.pow_u64(e as u64);

    debug_assert_eq!(c_rev.len(), m_len);
    debug_assert_eq!(work.len(), m_len);

    if log_l < 14 || log_l > 22 {
        work.par_iter_mut().enumerate().for_each(|(m, buf)| {
            fill_coset_twisted_p128(&c_rev[m], buf, coset_gen, log_l);
            ntt_dit_from_bitrev_p128(buf);
        });
        return;
    }

    let tbl = tables();
    let omega_4 = tbl.omega_4;

    let hi_bits = log_l - 10;
    let hi_len = 1usize << hi_bits;
    let shift_hi = 12 - hi_bits;
    let mut pow_hi = vec![P128::ONE; hi_len];
    if coset_gen != P128::ONE {
        let mut cur = P128::ONE;
        for p in pow_hi.iter_mut() {
            *p = cur;
            cur *= coset_gen;
        }
    }
    let coset_step_lo = coset_gen.pow_u64(hi_len as u64);
    let mut pow_lo_nat = vec![P128::ONE; 1024];
    if coset_gen != P128::ONE {
        let mut pow_lo = [P128::ONE; 1024];
        let mut cur = P128::ONE;
        for p in pow_lo.iter_mut() {
            *p = cur;
            cur *= coset_step_lo;
        }
        for lo in 0..1024 {
            pow_lo_nat[lo] = pow_lo[tbl.bit_rev_10[lo] as usize];
        }
    }

    // Phase 1: Flat parallel L1/L2/L3 blocks (`b_l3 = 18` when `log_l >= 21`, `16` when `>= 19`, else `14`)
    let l3_bits = if log_l >= 21 {
        18usize
    } else if log_l >= 19 {
        16usize
    } else {
        14usize
    };
    let b_l3 = 1usize << l3_bits;
    let l2_per_l3 = 1usize << (l3_bits - 14);
    let no_twist = coset_gen == P128::ONE;
    {
        let tasks: Vec<(usize, usize, &mut [P128])> = work
            .iter_mut()
            .enumerate()
            .flat_map(|(m, buf)| {
                buf.chunks_exact_mut(b_l3)
                    .enumerate()
                    .map(move |(blk_i, dst_l3)| (m, blk_i, dst_l3))
            })
            .collect();
        tasks.into_par_iter().for_each(|(m, blk_i, dst_l3)| {
            let src = &c_rev[m];
            let l3_base = blk_i << l3_bits;
            for l2_sub in 0..l2_per_l3 {
                let l2_off = l2_sub << 14;
                let dst_l2 = &mut dst_l3[l2_off..l2_off + (1usize << 14)];
                for sub in 0..16 {
                    let hi = ((blk_i * l2_per_l3 + l2_sub) << 4) | sub;
                    let off = sub << 10;
                    let src_sub = &src[l3_base + l2_off + off..l3_base + l2_off + off + 1024];
                    let dst_sub = &mut dst_l2[off..off + 1024];
                    if no_twist {
                        dst_sub.copy_from_slice(src_sub);
                    } else {
                        let br_hi = (tbl.bit_rev_12[hi] as usize) >> shift_hi;
                        let w_hi = pow_hi[br_hi];
                        for lo in 0..1024 {
                            dst_sub[lo] = (src_sub[lo] * w_hi) * pow_lo_nat[lo];
                        }
                    }
                    run_dit_stages_p128(dst_sub, 0, 10);
                }
                run_dit_stages_p128(dst_l2, 10, 14);
            }
            if l3_bits > 14 {
                run_dit_stages_p128(dst_l3, 14, l3_bits);
            }
        });
    }

    // Phase 2: Flat parallel outer Radix-4 / Radix-2 stages `l3_bits..log_l`
    let mut s = l3_bits;
    while s + 1 < log_l {
        let q = 1usize << s;
        let step = 4 * q;
        let num_blks = l / step;
        let tw2 = &tbl.stage_twiddles[s];
        let tw4 = &tbl.stage_twiddles[s + 1];
        if m_len * num_blks >= 64 {
            let blks: Vec<&mut [P128]> = work
                .iter_mut()
                .flat_map(|buf| buf.chunks_exact_mut(step))
                .collect();
            blks.into_par_iter().for_each(|blk| {
                for j in 0..q {
                    let w1 = tw4[j];
                    let w2 = tw2[j];
                    let w3 = w1 * w2;
                    let t0 = blk[j];
                    let t1 = blk[q + j] * w2;
                    let t2 = blk[2 * q + j] * w1;
                    let t3 = blk[3 * q + j] * w3;
                    let u0 = t0 + t1;
                    let u1 = t0 - t1;
                    let u2 = t2 + t3;
                    let u3 = (t2 - t3) * omega_4;
                    blk[j] = u0 + u2;
                    blk[q + j] = u1 + u3;
                    blk[2 * q + j] = u0 - u2;
                    blk[3 * q + j] = u1 - u3;
                }
            });
        } else {
            let j_chunk = (q / 32).clamp(256, 8192);
            let tasks: Vec<(usize, &mut [P128], &mut [P128], &mut [P128], &mut [P128])> = work
                .iter_mut()
                .flat_map(|buf| buf.chunks_exact_mut(step))
                .flat_map(|blk| {
                    let (p0, rest) = blk.split_at_mut(q);
                    let (p1, rest) = rest.split_at_mut(q);
                    let (p2, p3) = rest.split_at_mut(q);
                    p0.chunks_mut(j_chunk)
                        .zip(p1.chunks_mut(j_chunk))
                        .zip(p2.chunks_mut(j_chunk))
                        .zip(p3.chunks_mut(j_chunk))
                        .enumerate()
                        .map(move |(ci, (((c0, c1), c2), c3))| (ci * j_chunk, c0, c1, c2, c3))
                })
                .collect();
            tasks.into_par_iter().for_each(|(j0, c0, c1, c2, c3)| {
                for k in 0..c0.len() {
                    let j = j0 + k;
                    let w1 = tw4[j];
                    let w2 = tw2[j];
                    let w3 = w1 * w2;
                    let t0 = c0[k];
                    let t1 = c1[k] * w2;
                    let t2 = c2[k] * w1;
                    let t3 = c3[k] * w3;
                    let u0 = t0 + t1;
                    let u1 = t0 - t1;
                    let u2 = t2 + t3;
                    let u3 = (t2 - t3) * omega_4;
                    c0[k] = u0 + u2;
                    c1[k] = u1 + u3;
                    c2[k] = u0 - u2;
                    c3[k] = u1 - u3;
                }
            });
        }
        s += 2;
    }
    if s < log_l {
        let q = 1usize << s;
        let tw = &tbl.stage_twiddles[s];
        let j_chunk = (q / 32).clamp(256, 8192);
        let tasks: Vec<(usize, &mut [P128], &mut [P128])> = work
            .iter_mut()
            .flat_map(|buf| buf.chunks_exact_mut(2 * q))
            .flat_map(|blk| {
                let (lo, hi) = blk.split_at_mut(q);
                lo.chunks_mut(j_chunk)
                    .zip(hi.chunks_mut(j_chunk))
                    .enumerate()
                    .map(move |(ci, (l_c, h_c))| (ci * j_chunk, l_c, h_c))
            })
            .collect();
        tasks.into_par_iter().for_each(|(j0, l_c, h_c)| {
            for k in 0..l_c.len() {
                let t = h_c[k] * tw[j0 + k];
                let u = l_c[k];
                l_c[k] = u + t;
                h_c[k] = u - t;
            }
        });
    }
}

/// Shared coset twist computation for `eval_whir_coset_batch*_p128`.
fn compute_batch_twists(
    gamma: P128,
    e_start: usize,
    batch: usize,
    log_l: usize,
) -> (Vec<Vec<P128>>, Vec<[P128; 1024]>) {
    let tbl = tables();
    let hi_bits = log_l.saturating_sub(10);
    let hi_len = 1usize << hi_bits;
    (0..batch)
        .into_par_iter()
        .map(|b| {
            let coset_gen = gamma.pow_u64((e_start + b) as u64);
            let mut pow_hi = vec![P128::ONE; hi_len];
            let mut pow_lo_nat = [P128::ONE; 1024];
            if coset_gen != P128::ONE {
                if log_l <= 10 {
                    let n = 1usize << log_l;
                    let mut pows = [P128::ONE; 1024];
                    let mut cur = P128::ONE;
                    for p in pows[..n].iter_mut() {
                        *p = cur;
                        cur *= coset_gen;
                    }
                    for i in 0..n {
                        pow_lo_nat[i] = pows[bit_reverse(i, log_l)];
                    }
                } else {
                    let mut cur = P128::ONE;
                    for p in pow_hi.iter_mut() {
                        *p = cur;
                        cur *= coset_gen;
                    }
                    let coset_step_lo = coset_gen.pow_u64(hi_len as u64);
                    let mut pow_lo = [P128::ONE; 1024];
                    cur = P128::ONE;
                    for p in pow_lo.iter_mut() {
                        *p = cur;
                        cur *= coset_step_lo;
                    }
                    for lo in 0..1024 {
                        pow_lo_nat[lo] = pow_lo[tbl.bit_rev_10[lo] as usize];
                    }
                }
            }
            (pow_hi, pow_lo_nat)
        })
        .unzip()
}

#[inline]
fn run_twisted_dit_slice_p128(
    src_bitrev: &[P128],
    dst: &mut [P128],
    pow_hi: &[P128],
    pow_lo_nat: &[P128; 1024],
    no_twist: bool,
    log_l: usize,
) {
    if no_twist {
        dst.copy_from_slice(src_bitrev);
        ntt_dit_from_bitrev_p128(dst);
        return;
    }
    if log_l <= 10 {
        for i in 0..dst.len() {
            dst[i] = src_bitrev[i] * pow_lo_nat[i];
        }
        run_dit_stages_p128(dst, 0, log_l);
        return;
    }
    if log_l <= 22 {
        let tbl = tables();
        let hi_bits = log_l - 10;
        let shift_hi = 12 - hi_bits;
        let b_l2 = 1usize << log_l.min(14);
        let subs_per_l2 = b_l2 >> 10;
        for (blk_i, dst_l2) in dst.chunks_exact_mut(b_l2).enumerate() {
            let blk_base = blk_i * b_l2;
            for sub in 0..subs_per_l2 {
                let hi = blk_i * subs_per_l2 + sub;
                let off = sub << 10;
                let src_sub = &src_bitrev[blk_base + off..blk_base + off + 1024];
                let dst_sub = &mut dst_l2[off..off + 1024];
                let br_hi = (tbl.bit_rev_12[hi] as usize) >> shift_hi;
                let w_hi = pow_hi[br_hi];
                for lo in 0..1024 {
                    dst_sub[lo] = (src_sub[lo] * w_hi) * pow_lo_nat[lo];
                }
                run_dit_stages_p128(dst_sub, 0, 10);
            }
            if log_l > 10 {
                run_dit_stages_p128(dst_l2, 10, log_l.min(14));
            }
        }
        if log_l > 14 {
            run_dit_stages_p128(dst, 14, log_l);
        }
        return;
    }
    ntt_dit_from_bitrev_p128(dst);
}

/// Compute `batch` cosets `e_start .. e_start + batch` in parallel (`batch * M` independent NTTs).
pub fn eval_whir_coset_batch_p128(
    c_rev: &[Vec<P128>],
    domain_log: usize,
    fold: usize,
    e_start: usize,
    batch: usize,
    work: &mut [Vec<P128>],
) {
    let m_len = 1usize << fold;
    if batch == 1 {
        eval_whir_coset_p128(c_rev, domain_log, fold, e_start, work);
        return;
    }
    let l = c_rev[0].len();
    let log_l = l.trailing_zeros() as usize;
    let gamma = P128::root_of_unity(domain_log - fold);

    debug_assert_eq!(c_rev.len(), m_len);
    debug_assert_eq!(work.len(), batch * m_len);

    if log_l > 22 {
        let coset_gens: Vec<P128> = (0..batch)
            .map(|b| gamma.pow_u64((e_start + b) as u64))
            .collect();
        work.par_iter_mut().enumerate().for_each(|(idx, buf)| {
            let b = idx / m_len;
            let m = idx % m_len;
            fill_coset_twisted_p128(&c_rev[m], buf, coset_gens[b], log_l);
            ntt_dit_from_bitrev_p128(buf);
        });
        return;
    }

    let (pow_his, pow_los) = compute_batch_twists(gamma, e_start, batch, log_l);
    work.par_iter_mut().enumerate().for_each(|(idx, buf)| {
        let b = idx / m_len;
        let m = idx % m_len;
        let no_twist = e_start + b == 0;
        run_twisted_dit_slice_p128(&c_rev[m], buf, &pow_his[b], &pow_los[b], no_twist, log_l);
    });
}

/// Compute `batch` cosets `e_start .. e_start + batch` into one flat contiguous `work_flat` buffer
/// of length `batch * M * L`, eliminating per-slice heap Vec fragmentation and TLB thrashing.
pub fn eval_whir_coset_batch_flat_p128(
    c_rev: &[Vec<P128>],
    domain_log: usize,
    fold: usize,
    e_start: usize,
    batch: usize,
    work_flat: &mut [P128],
) {
    let m_len = 1usize << fold;
    let l = c_rev[0].len();
    let log_l = l.trailing_zeros() as usize;
    let gamma = P128::root_of_unity(domain_log - fold);

    debug_assert_eq!(c_rev.len(), m_len);
    debug_assert_eq!(work_flat.len(), batch * m_len * l);
    debug_assert!(log_l <= 22);

    let (pow_his, pow_los) = compute_batch_twists(gamma, e_start, batch, log_l);
    work_flat
        .par_chunks_exact_mut(l)
        .enumerate()
        .for_each(|(idx, buf)| {
            let b = idx / m_len;
            let m = idx % m_len;
            let no_twist = e_start + b == 0;
            run_twisted_dit_slice_p128(&c_rev[m], buf, &pow_his[b], &pow_los[b], no_twist, log_l);
        });
}

/// Direct WHIR leaf builder (`P128`), producing `1 << domain_log` elements (`num_leaves * M`).
/// Equivalent bit-for-bit to `expand_from_coeff -> stack_evaluations -> restructure_evaluations(ProverHelps)`.
pub fn direct_whir_leaves_p128(coeffs: &[P128], domain_log: usize, fold: usize) -> Vec<P128> {
    let k = coeffs.len();
    assert!(k.is_power_of_two());
    let m_len = 1usize << fold;
    let num_leaves = 1usize << (domain_log - fold);
    let mut leaves = vec![P128::ZERO; num_leaves * m_len];

    if k < m_len {
        leaves.par_chunks_exact_mut(m_len).for_each(|leaf| {
            leaf[..k].copy_from_slice(coeffs);
        });
        return leaves;
    }

    let l = k >> fold;
    assert!(num_leaves >= l, "domain too small for polynomial");
    let expansion = num_leaves / l;
    let c_rev = build_bitrev_slices_p128(coeffs, fold);
    let batch = expansion.min((32 / m_len).max(1));
    let mut work: Vec<Vec<P128>> = (0..batch * m_len).map(|_| vec![P128::ZERO; l]).collect();

    for e_start in (0..expansion).step_by(batch) {
        let cur_batch = (expansion - e_start).min(batch);
        eval_whir_coset_batch_p128(
            &c_rev,
            domain_log,
            fold,
            e_start,
            cur_batch,
            &mut work[..cur_batch * m_len],
        );
        for b in 0..cur_batch {
            let e = e_start + b;
            let slice_m = &work[b * m_len..(b + 1) * m_len];
            leaves
                .par_chunks_mut(expansion * m_len)
                .enumerate()
                .for_each(|(s, chunk)| {
                    let dst = &mut chunk[e * m_len..(e + 1) * m_len];
                    for m in 0..m_len {
                        dst[m] = slice_m[m][s];
                    }
                });
        }
    }
    leaves
}

/// Evaluate `leaf[q][0..M]` directly from `coeffs: &[P128]` for a small set of queried indices `q_idx`.
pub fn eval_whir_leaves_at_queries_p128(
    coeffs: &[P128],
    domain_log: usize,
    fold: usize,
    q_idx: &[usize],
) -> Vec<Vec<P128>> {
    let m_len = 1usize << fold;
    let n_q = q_idx.len();
    if n_q == 0 {
        return Vec::new();
    }
    if coeffs.len() < m_len {
        return vec![
            {
                let mut v = vec![P128::ZERO; m_len];
                v[..coeffs.len()].copy_from_slice(coeffs);
                v
            };
            n_q
        ];
    }

    let l = coeffs.len() >> fold;
    let gamma = P128::root_of_unity(domain_log - fold);
    let ys: Vec<P128> = q_idx.iter().map(|&q| gamma.pow_u64(q as u64)).collect();

    let chunk_t = (l / 64).clamp(64, 4096);
    let num_chunks = l.div_ceil(chunk_t);

    let partials: Vec<Vec<P128>> = (0..num_chunks)
        .into_par_iter()
        .map(|ci| {
            let t0 = ci * chunk_t;
            let t1 = ((ci + 1) * chunk_t).min(l);
            let mut acc = vec![P128::ZERO; n_q * m_len];
            for t in (t0..t1).rev() {
                let row = &coeffs[t * m_len..(t + 1) * m_len];
                for qi in 0..n_q {
                    let y = ys[qi];
                    let dst = &mut acc[qi * m_len..(qi + 1) * m_len];
                    for m in 0..m_len {
                        dst[m] = dst[m] * y + row[m];
                    }
                }
            }
            for qi in 0..n_q {
                let scale = ys[qi].pow_u64(t0 as u64);
                let dst = &mut acc[qi * m_len..(qi + 1) * m_len];
                for m in 0..m_len {
                    dst[m] *= scale;
                }
            }
            acc
        })
        .collect();

    let mut out = vec![vec![P128::ZERO; m_len]; n_q];
    for p in &partials {
        for qi in 0..n_q {
            let src = &p[qi * m_len..(qi + 1) * m_len];
            for m in 0..m_len {
                out[qi][m] += src[m];
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::P;
    use rand::{Rng, SeedableRng};

    fn naive_expand_stack_restructure_p128(
        coeffs: &[P128],
        domain_log: usize,
        fold: usize,
    ) -> Vec<P128> {
        let n = 1usize << domain_log;
        let m_len = 1usize << fold;
        let num_leaves = n / m_len;
        let g = P128::root_of_unity(domain_log);
        let g_inv = g.inv();
        let coset_gen_inv = g_inv.pow_u64(num_leaves as u64);
        let m_inv = P128::from_u64(m_len as u64).inv();

        // 1. expand_from_coeff
        let evals: Vec<P128> = (0..n)
            .into_par_iter()
            .map(|r| {
                let x = g.pow_u64(r as u64);
                let mut acc = P128::ZERO;
                for &c in coeffs.iter().rev() {
                    acc = acc * x + c;
                }
                acc
            })
            .collect();

        // 2. stack_evaluations
        let mut stacked = vec![P128::ZERO; n];
        for q in 0..num_leaves {
            for u in 0..m_len {
                stacked[q * m_len + u] = evals[q + num_leaves * u];
            }
        }

        // 3. restructure_evaluations(ProverHelps)
        let mut out = vec![P128::ZERO; n];
        for q in 0..num_leaves {
            let offset_inv = g_inv.pow_u64(q as u64);
            let mut scale = m_inv;
            for m in 0..m_len {
                let root_m = coset_gen_inv.pow_u64(m as u64);
                let mut acc = P128::ZERO;
                let mut w = P128::ONE;
                for u in 0..m_len {
                    acc += stacked[q * m_len + u] * w;
                    w *= root_m;
                }
                out[q * m_len + m] = acc * scale;
                scale *= offset_inv;
            }
        }
        out
    }

    #[test]
    fn direct_whir_leaves_matches_reference_bit_for_bit() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x1234_5678);
        for &(k, domain_log, fold) in &[
            (10usize, 14usize, 3usize),
            (10, 14, 4),
            (12, 16, 3),
            (12, 16, 4),
        ] {
            let coeffs: Vec<P128> = (0..(1 << k)).map(|_| P128(rng.random::<u128>() % P)).collect();
            let got = direct_whir_leaves_p128(&coeffs, domain_log, fold);
            let want = naive_expand_stack_restructure_p128(&coeffs, domain_log, fold);
            assert_eq!(got, want, "P128 mismatch for k={k}, d={domain_log}, fold={fold}");

            let m_len = 1usize << fold;
            let q_idx = [0usize, 3, 17, (1 << (domain_log - fold)) - 1];
            let queried = eval_whir_leaves_at_queries_p128(&coeffs, domain_log, fold, &q_idx);
            for (qi, &q) in q_idx.iter().enumerate() {
                assert_eq!(&queried[qi][..], &want[q * m_len..(q + 1) * m_len]);
            }
        }

        // Also test COBRA + L1/L2 blocked path (log_l = 15 >= 14): k = 18, fold = 3, domain_log = 20
        let coeffs: Vec<P128> = (0..(1 << 18)).map(|_| P128(rng.random::<u128>() % P)).collect();
        let leaves = direct_whir_leaves_p128(&coeffs, 20, 3);
        let q_idx = [0usize, 1, 5, 1234, (1 << 17) - 1];
        let queried = eval_whir_leaves_at_queries_p128(&coeffs, 20, 3, &q_idx);
        for (qi, &q) in q_idx.iter().enumerate() {
            assert_eq!(&queried[qi][..], &leaves[q * 8..(q + 1) * 8]);
        }
    }

    #[test]
    fn ntt_matches_naive_dft() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x9988_7766);
        for log_n in [1usize, 2, 3, 4, 5, 8, 9, 11] {
            let n = 1usize << log_n;
            let g = P128::root_of_unity(log_n);
            let a: Vec<P128> = (0..n).map(|_| P128(rng.random::<u128>() % P)).collect();
            let mut got = a.clone();
            ntt_p128(&mut got);
            for s in 0..n {
                let x = g.pow_u64(s as u64);
                let mut want = P128::ZERO;
                for &c in a.iter().rev() {
                    want = want * x + c;
                }
                assert_eq!(got[s], want, "P128 ntt mismatch log_n={log_n} s={s}");
            }
        }
    }
}
