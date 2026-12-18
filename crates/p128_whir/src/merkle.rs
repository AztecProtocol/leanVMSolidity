use std::collections::VecDeque;

use rayon::prelude::*;

use crate::field::P128;
use crate::ntt::{
    build_bitrev_slices_p128, direct_whir_leaves_p128, eval_whir_coset_batch_flat_p128,
    eval_whir_coset_batch_p128,
};

/// Reinterpret a `&[[u8; 32]]` slice as flat bytes.
#[inline(always)]
pub(crate) fn hashes_as_bytes(s: &[[u8; 32]]) -> &[u8] {
    // SAFETY: `[u8; 32]` has alignment 1 and size 32 with no padding.
    unsafe { core::slice::from_raw_parts(s.as_ptr().cast::<u8>(), s.len() * 32) }
}


#[inline]
pub fn hash_two_to_one(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut pair = [0u8; 64];
    pair[..32].copy_from_slice(left);
    pair[32..].copy_from_slice(right);
    keccak256::hash(&pair)
}

#[inline]
pub fn hash_leaf_p128(leaf: &[P128]) -> [u8; 32] {
    let mut bytes = Vec::with_capacity(leaf.len() * 16);
    for &x in leaf {
        bytes.extend_from_slice(&x.to_le16());
    }
    keccak256::hash(&bytes)
}

/// Allocate `len` uninitialized `[u8; 32]` slots (`len >= 1`), zeroing only slot `0`
/// so leaf hashing & `build_internal_uninit` perform the first parallel NUMA page touches.
#[inline]
pub(crate) fn alloc_uninit_nodes(len: usize) -> Vec<core::mem::MaybeUninit<[u8; 32]>> {
    let mut uninit: Vec<core::mem::MaybeUninit<[u8; 32]>> = Vec::with_capacity(len);
    // SAFETY: `MaybeUninit<[u8; 32]>` requires no initialization; every element `0..len` is
    // written before `assume_init_nodes_vec` converts it to `Vec<[u8; 32]>`.
    unsafe { uninit.set_len(len) };
    uninit[0] = core::mem::MaybeUninit::new([0u8; 32]);
    uninit
}

#[inline]
pub(crate) unsafe fn assume_init_nodes_vec(
    uninit: Vec<core::mem::MaybeUninit<[u8; 32]>>,
) -> Vec<[u8; 32]> {
    let len = uninit.len();
    let mut md = core::mem::ManuallyDrop::new(uninit);
    unsafe { Vec::from_raw_parts(md.as_mut_ptr().cast::<[u8; 32]>(), len, md.capacity()) }
}

#[inline]
fn hash_batch_leaves_bytes(
    in_bytes: &[u8],
    cnt: usize,
    leaf_bytes: usize,
    two_step_fold4: bool,
    mid_buf: &mut [u8],
    out_buf: &mut [u8],
) {
    if two_step_fold4 && leaf_bytes == 256 {
        keccak256::hash_many(in_bytes, 128, &mut mid_buf[..cnt * 64]);
        keccak256::hash_many(&mid_buf[..cnt * 64], 64, &mut out_buf[..cnt * 32]);
    } else {
        keccak256::hash_many(in_bytes, leaf_bytes, &mut out_buf[..cnt * 32]);
    }
}

pub(crate) fn hash_p128_leaves_into_uninit(
    evals: &[P128],
    fold: usize,
    two_step_fold4: bool,
    leaf_dst: &mut [core::mem::MaybeUninit<[u8; 32]>],
) {
    let leaf_len = 1usize << fold;
    assert_eq!(evals.len() % leaf_len, 0);
    let num_leaves = evals.len() / leaf_len;
    assert_eq!(leaf_dst.len(), num_leaves);
    let leaf_bytes = leaf_len * 16;

    #[cfg(target_endian = "little")]
    {
        let src = unsafe {
            core::slice::from_raw_parts(evals.as_ptr().cast::<u8>(), evals.len() * 16)
        };
        if num_leaves >= 256 {
            leaf_dst
                .par_chunks_mut(64)
                .zip(src.par_chunks(64 * leaf_bytes))
                .for_each_init(
                    || (vec![0u8; 64 * 64], vec![0u8; 64 * 32]),
                    |(mid_buf, out_buf), (d, s)| {
                        hash_batch_leaves_bytes(
                            s,
                            d.len(),
                            leaf_bytes,
                            two_step_fold4,
                            mid_buf,
                            out_buf,
                        );
                        unsafe {
                            core::ptr::copy_nonoverlapping(
                                out_buf.as_ptr(),
                                d.as_mut_ptr().cast::<u8>(),
                                d.len() * 32,
                            );
                        }
                    },
                );
        } else {
            let mut mid_buf = vec![0u8; if two_step_fold4 && leaf_bytes == 256 { num_leaves * 64 } else { 0 }];
            let mut out_buf = vec![0u8; num_leaves * 32];
            hash_batch_leaves_bytes(
                src,
                num_leaves,
                leaf_bytes,
                two_step_fold4,
                &mut mid_buf,
                &mut out_buf,
            );
            unsafe {
                core::ptr::copy_nonoverlapping(
                    out_buf.as_ptr(),
                    leaf_dst.as_mut_ptr().cast::<u8>(),
                    num_leaves * 32,
                );
            }
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        leaf_dst.par_iter_mut().enumerate().for_each(|(i, dst)| {
            let leaf = &evals[i * leaf_len..(i + 1) * leaf_len];
            let h = if two_step_fold4 && leaf_len == 16 {
                let hl = hash_leaf_p128(&leaf[0..8]);
                let hr = hash_leaf_p128(&leaf[8..16]);
                hash_two_to_one(&hl, &hr)
            } else {
                hash_leaf_p128(leaf)
            };
            dst.write(h);
        });
    }
}

pub(crate) fn compute_direct_leaves_uninit_p128(
    coeffs: &[P128],
    domain_log: usize,
    fold: usize,
    two_step_fold4: bool,
    leaf_dst: &mut [core::mem::MaybeUninit<[u8; 32]>],
) -> (f64, f64, f64, usize, bool) {
    let m_len = 1usize << fold;
    let num_leaves = 1usize << (domain_log - fold);
    assert_eq!(leaf_dst.len(), num_leaves);
    if coeffs.len() < m_len || (coeffs.len() >> fold) < 64 {
        let leaves = direct_whir_leaves_p128(coeffs, domain_log, fold);
        hash_p128_leaves_into_uninit(&leaves, fold, two_step_fold4, leaf_dst);
        return (0.0, 0.0, 0.0, 0, false);
    }

    let l = coeffs.len() >> fold;
    let expansion = num_leaves / l;
    let leaf_bytes = m_len * 16;
    let t0 = std::time::Instant::now();
    let c_rev = build_bitrev_slices_p128(coeffs, fold);
    let dt_rev = t0.elapsed().as_secs_f64();

    let small_l_rowwise = l < 1024 || (l <= (1 << 17) && expansion >= 64);
    let batch = if l >= (1 << 18) {
        1usize
    } else if small_l_rowwise {
        let raw = ((512usize << 20) / (m_len * l * 16)).clamp(16, 256).min(expansion);
        if raw >= 64 {
            (raw / 64) * 64
        } else {
            (raw / 4 * 4).max(1)
        }
    } else if l >= (1 << 15) {
        8usize.min(expansion)
    } else {
        16usize.min(expansion)
    };
    let (mut dt_ntt, mut dt_hash) = (0.0f64, 0.0f64);

    if small_l_rowwise {
        let mut work_flat = vec![P128::ZERO; batch * m_len * l];
        let s_blk = l.min(8);
        for e_start in (0..expansion).step_by(batch) {
            let cur_batch = (expansion - e_start).min(batch);
            let tn = std::time::Instant::now();
            eval_whir_coset_batch_flat_p128(
                &c_rev,
                domain_log,
                fold,
                e_start,
                cur_batch,
                &mut work_flat[..cur_batch * m_len * l],
            );
            dt_ntt += tn.elapsed().as_secs_f64();

            let th = std::time::Instant::now();
            leaf_dst
                .par_chunks_mut(s_blk * expansion)
                .enumerate()
                .for_each_init(
                    || (vec![0u128; s_blk * 64 * m_len], vec![0u8; 64 * 64], vec![0u8; 64 * 32]),
                    |(in_u128, mid_buf, out_buf), (bi_s, rows_chunk)| {
                        let s0 = bi_s * s_blk;
                        let row_stride = 64 * m_len;
                        for b0 in (0..cur_batch).step_by(64) {
                            let cnt = (cur_batch - b0).min(64);
                            for r in 0..cnt {
                                let coset_base = ((b0 + r) * m_len) * l + s0;
                                for m in 0..m_len {
                                    let src = &work_flat[coset_base + m * l..coset_base + m * l + s_blk];
                                    for k in 0..s_blk {
                                        in_u128[k * row_stride + r * m_len + m] =
                                            src[k].as_u128().to_le();
                                    }
                                }
                            }
                            for k in 0..s_blk {
                                let in_bytes = unsafe {
                                    core::slice::from_raw_parts(
                                        in_u128[k * row_stride..].as_ptr().cast::<u8>(),
                                        cnt * leaf_bytes,
                                    )
                                };
                                hash_batch_leaves_bytes(
                                    in_bytes,
                                    cnt,
                                    leaf_bytes,
                                    two_step_fold4,
                                    mid_buf,
                                    out_buf,
                                );
                                unsafe {
                                    core::ptr::copy_nonoverlapping(
                                        out_buf.as_ptr(),
                                        rows_chunk
                                            .as_mut_ptr()
                                            .add(k * expansion + e_start + b0)
                                            .cast::<u8>(),
                                        cnt * 32,
                                    );
                                }
                            }
                        }
                    },
                );
            dt_hash += th.elapsed().as_secs_f64();
        }
    } else {
        let mut work: Vec<Vec<P128>> = (0..batch * m_len).map(|_| vec![P128::ZERO; l]).collect();
        let s_tile = ((l / 128) & !3).clamp(4, 256);
        let tile_leaves = s_tile * expansion;
        let h_chunk = s_tile.min(64);

        for e_start in (0..expansion).step_by(batch) {
            let cur_batch = (expansion - e_start).min(batch);
            let tn = std::time::Instant::now();
            eval_whir_coset_batch_p128(
                &c_rev,
                domain_log,
                fold,
                e_start,
                cur_batch,
                &mut work[..cur_batch * m_len],
            );
            dt_ntt += tn.elapsed().as_secs_f64();

            let th = std::time::Instant::now();
            leaf_dst
                .par_chunks_mut(tile_leaves)
                .enumerate()
                .for_each_init(
                    || (vec![0u128; h_chunk * m_len], vec![0u8; h_chunk * 64], vec![0u8; h_chunk * 32]),
                    |(in_u128, mid_buf, out_buf), (ti, dst_tile)| {
                        let s0 = ti * s_tile;
                        for b in 0..cur_batch {
                            let e = e_start + b;
                            let slice_m = &work[b * m_len..(b + 1) * m_len];
                            for s_off in (0..s_tile).step_by(h_chunk) {
                                let s = s0 + s_off;
                                for m in 0..m_len {
                                    let src = &slice_m[m][s..s + h_chunk];
                                    for k in 0..h_chunk {
                                        in_u128[k * m_len + m] = src[k].as_u128().to_le();
                                    }
                                }
                                let in_bytes = unsafe {
                                    core::slice::from_raw_parts(
                                        in_u128.as_ptr().cast::<u8>(),
                                        h_chunk * leaf_bytes,
                                    )
                                };
                                hash_batch_leaves_bytes(
                                    in_bytes,
                                    h_chunk,
                                    leaf_bytes,
                                    two_step_fold4,
                                    mid_buf,
                                    out_buf,
                                );
                                for k in 0..h_chunk {
                                    let mut h = [0u8; 32];
                                    h.copy_from_slice(&out_buf[k * 32..(k + 1) * 32]);
                                    dst_tile[(s_off + k) * expansion + e].write(h);
                                }
                            }
                        }
                    },
                );
            dt_hash += th.elapsed().as_secs_f64();
        }
    }

    (dt_rev, dt_ntt, dt_hash, batch, small_l_rowwise)
}

/// Flat heap-indexed Keccak-256 binary Merkle tree (`nodes[1] = root`, `nodes[n..2n] = leaves`).
/// Uses 4-way AVX2 SIMD `keccak256::hash_many` for both `16 B` LE leaves and internal nodes.
pub struct KeccakMerkleTree {
    pub num_leaves: usize,
    pub depth: usize,
    pub nodes: Vec<[u8; 32]>,
}

impl KeccakMerkleTree {
    pub fn from_p128_leaves(evals: &[P128], fold: usize) -> Self {
        let leaf_len = 1usize << fold;
        assert_eq!(evals.len() % leaf_len, 0);
        let num_leaves = evals.len() / leaf_len;
        let depth = num_leaves.trailing_zeros() as usize;
        assert_eq!(1usize << depth, num_leaves);

        let mut nodes_uninit = alloc_uninit_nodes(2 * num_leaves);
        hash_p128_leaves_into_uninit(evals, fold, false, &mut nodes_uninit[num_leaves..2 * num_leaves]);

        Self::build_internal_uninit(&mut nodes_uninit, num_leaves, depth);
        // SAFETY: slot 0, leaves `num_leaves..2*num_leaves`, and internal `1..num_leaves` are all initialized.
        let nodes = unsafe { assume_init_nodes_vec(nodes_uninit) };
        Self {
            num_leaves,
            depth,
            nodes,
        }
    }

    /// Tile-streamed direct commitment for a `P128` polynomial (`coeffs` of len `2^k`),
    /// avoiding allocating the full `1 << domain_log` leaf array and hashing `64`-leaf
    /// L1-resident batches via AVX2 `keccak256::hash_many`.
    pub fn commit_direct_p128(coeffs: &[P128], domain_log: usize, fold: usize) -> Self {
        let m_len = 1usize << fold;
        let num_leaves = 1usize << (domain_log - fold);
        let depth = num_leaves.trailing_zeros() as usize;
        if coeffs.len() < m_len || (coeffs.len() >> fold) < 64 {
            let leaves = direct_whir_leaves_p128(coeffs, domain_log, fold);
            return Self::from_p128_leaves(&leaves, fold);
        }

        let prof = std::env::var_os("P128_PROFILE_MERKLE").is_some();
        let t_all = std::time::Instant::now();
        let l = coeffs.len() >> fold;
        let expansion = num_leaves / l;
        let t_alloc = std::time::Instant::now();
        let mut nodes_uninit = alloc_uninit_nodes(2 * num_leaves);
        let dt_alloc = t_alloc.elapsed().as_secs_f64();

        let (dt_rev, dt_ntt, dt_hash, batch, small_l_rowwise) = compute_direct_leaves_uninit_p128(
            coeffs,
            domain_log,
            fold,
            false,
            &mut nodes_uninit[num_leaves..2 * num_leaves],
        );

        let ti = std::time::Instant::now();
        Self::build_internal_uninit(&mut nodes_uninit, num_leaves, depth);
        // SAFETY: slot 0, leaves `num_leaves..2*num_leaves`, and internal `1..num_leaves` are all initialized.
        let nodes = unsafe { assume_init_nodes_vec(nodes_uninit) };
        let dt_int = ti.elapsed().as_secs_f64();
        if prof {
            eprintln!(
                "[merkle_prof l={l} exp={expansion} dom={domain_log} batch={batch} rowwise={small_l_rowwise}] total={:.3}s (bitrev={dt_rev:.3}s alloc={dt_alloc:.3}s ntt={dt_ntt:.3}s leaf_hash={dt_hash:.3}s internal={dt_int:.3}s)",
                t_all.elapsed().as_secs_f64()
            );
        }
        Self {
            num_leaves,
            depth,
            nodes,
        }
    }

    fn build_internal_uninit(
        nodes: &mut [core::mem::MaybeUninit<[u8; 32]>],
        _num_leaves: usize,
        depth: usize,
    ) {
        for lvl in (0..depth).rev() {
            let start = 1usize << lvl;
            let count = 1usize << lvl;
            let (upper, lower) = nodes.split_at_mut(2 * start);
            // SAFETY: `lower[0..2*count]` was initialized in `leaf_hash` or the previous `lvl + 1`.
            let src_hashes: &[[u8; 32]] = unsafe {
                core::slice::from_raw_parts(lower.as_ptr().cast::<[u8; 32]>(), 2 * count)
            };
            let src = hashes_as_bytes(src_hashes);
            let dst_uninit = &mut upper[start..start + count];
            if count >= 2048 {
                dst_uninit
                    .par_chunks_mut(1024)
                    .zip(src.par_chunks(1024 * 64))
                    .for_each_init(
                        || vec![0u8; 1024 * 32],
                        |out_buf, (d, s)| {
                            keccak256::hash_many(s, 64, &mut out_buf[..d.len() * 32]);
                            unsafe {
                                core::ptr::copy_nonoverlapping(
                                    out_buf.as_ptr(),
                                    d.as_mut_ptr().cast::<u8>(),
                                    d.len() * 32,
                                );
                            }
                        },
                    );
            } else {
                let mut out_buf = vec![0u8; count * 32];
                keccak256::hash_many(src, 64, &mut out_buf);
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        out_buf.as_ptr(),
                        dst_uninit.as_mut_ptr().cast::<u8>(),
                        count * 32,
                    );
                }
            }
        }
    }

    #[inline]
    pub fn root(&self) -> [u8; 32] {
        self.nodes[1]
    }

    /// Generate deduplicated descending-queue Merkle multiproof.
    pub fn prove_multi(&self, sorted_unique_indices: &[usize]) -> Vec<[u8; 32]> {
        assert!(!sorted_unique_indices.is_empty());
        let mut queue: VecDeque<usize> = VecDeque::with_capacity(sorted_unique_indices.len());
        for &idx in sorted_unique_indices.iter().rev() {
            assert!(idx < self.num_leaves);
            queue.push_back(self.num_leaves + idx);
        }
        let mut decommitments = Vec::new();
        while let Some(idx) = queue.pop_front() {
            if idx == 1 {
                assert!(queue.is_empty());
                break;
            }
            if (idx & 1) == 1 {
                if queue.front().copied() == Some(idx - 1) {
                    queue.pop_front();
                } else {
                    decommitments.push(self.nodes[idx - 1]);
                }
            } else {
                decommitments.push(self.nodes[idx + 1]);
            }
            queue.push_back(idx >> 1);
        }
        decommitments
    }

    /// Verify deduplicated descending-queue Merkle multiproof.
    pub fn verify_multi(
        root: [u8; 32],
        depth: usize,
        sorted_unique_indices: &[usize],
        leaf_hashes: &[[u8; 32]],
        decommitments: &[[u8; 32]],
    ) -> bool {
        if sorted_unique_indices.is_empty() || sorted_unique_indices.len() != leaf_hashes.len() {
            return false;
        }
        if sorted_unique_indices.windows(2).any(|w| w[0] >= w[1]) {
            return false;
        }
        let num_leaves = 1usize << depth;
        let mut queue: VecDeque<(usize, [u8; 32])> =
            VecDeque::with_capacity(sorted_unique_indices.len());
        for (&idx, &lh) in sorted_unique_indices.iter().zip(leaf_hashes.iter()).rev() {
            if idx >= num_leaves {
                return false;
            }
            queue.push_back((num_leaves + idx, lh));
        }
        let mut d_off = 0usize;
        while let Some((idx, hash)) = queue.pop_front() {
            if idx == 1 {
                return queue.is_empty() && d_off == decommitments.len() && hash == root;
            }
            let parent_hash = if (idx & 1) == 1 {
                let left = if queue.front().map(|&(ni, _)| ni) == Some(idx - 1) {
                    queue.pop_front().unwrap().1
                } else {
                    if d_off >= decommitments.len() {
                        return false;
                    }
                    let h = decommitments[d_off];
                    d_off += 1;
                    h
                };
                hash_two_to_one(&left, &hash)
            } else {
                if d_off >= decommitments.len() {
                    return false;
                }
                let right = decommitments[d_off];
                d_off += 1;
                hash_two_to_one(&hash, &right)
            };
            queue.push_back((idx >> 1, parent_hash));
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::P;
    use rand::{Rng, SeedableRng};
    use sha3::{Digest, Keccak256};

    #[test]
    fn merkle_matches_naive_sha3_and_multiproof_roundtrip() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x5544_3322);
        // k = 15 (`L = 2^12 >= 1024`), domain_log = 18, fold = 3 -> num_leaves = 2^15
        let coeffs: Vec<P128> = (0..(1 << 15))
            .map(|_| P128(rng.random::<u128>() % P))
            .collect();
        let leaves = direct_whir_leaves_p128(&coeffs, 18, 3);
        let t_leaves = KeccakMerkleTree::from_p128_leaves(&leaves, 3);
        let t_direct = KeccakMerkleTree::commit_direct_p128(&coeffs, 18, 3);
        assert_eq!(t_leaves.root(), t_direct.root());
        assert_eq!(t_leaves.nodes, t_direct.nodes);

        // Also verify small_l_rowwise (l = 2^14, exp = 64 -> k=17, dom=23) and l3_bits (k=19, dom=23)
        let coeffs_17: Vec<P128> = (0..(1 << 17))
            .map(|_| P128(rng.random::<u128>() % P))
            .collect();
        let leaves_17 = direct_whir_leaves_p128(&coeffs_17, 23, 3);
        let t17_ref = KeccakMerkleTree::from_p128_leaves(&leaves_17, 3);
        let t17_dir = KeccakMerkleTree::commit_direct_p128(&coeffs_17, 23, 3);
        assert_eq!(t17_ref.nodes, t17_dir.nodes, "small_l_rowwise parity mismatch");

        let coeffs_19: Vec<P128> = (0..(1 << 19))
            .map(|_| P128(rng.random::<u128>() % P))
            .collect();
        let leaves_19 = direct_whir_leaves_p128(&coeffs_19, 23, 3);
        let t19_ref = KeccakMerkleTree::from_p128_leaves(&leaves_19, 3);
        let t19_dir = KeccakMerkleTree::commit_direct_p128(&coeffs_19, 23, 3);
        assert_eq!(t19_ref.nodes, t19_dir.nodes, "l3_bits parity mismatch");

        // Smaller size verifying against naive sha3::Keccak256
        let coeffs_sm: Vec<P128> = (0..(1 << 10))
            .map(|_| P128(rng.random::<u128>() % P))
            .collect();
        let leaves_sm = direct_whir_leaves_p128(&coeffs_sm, 13, 3);
        let tree_sm = KeccakMerkleTree::commit_direct_p128(&coeffs_sm, 13, 3);
        let n_leaves = 1 << 10;
        let mut naive = vec![[0u8; 32]; 2 * n_leaves];
        for i in 0..n_leaves {
            let mut h = Keccak256::new();
            for m in 0..8 {
                h.update(leaves_sm[i * 8 + m].to_le16());
            }
            naive[n_leaves + i] = h.finalize().into();
        }
        for lvl in (0..10).rev() {
            let s = 1 << lvl;
            for i in s..2 * s {
                let mut h = Keccak256::new();
                h.update(naive[2 * i]);
                h.update(naive[2 * i + 1]);
                naive[i] = h.finalize().into();
            }
        }
        assert_eq!(tree_sm.nodes, naive);

        // Multiproof with adjacent pairs and edge indices
        let idxs = [0usize, 1, 2, 7, 8, 511, 512, 1022, 1023];
        let decommit = tree_sm.prove_multi(&idxs);
        let leaf_hashes: Vec<[u8; 32]> = idxs
            .iter()
            .map(|&i| hash_leaf_p128(&leaves_sm[i * 8..(i + 1) * 8]))
            .collect();
        assert!(KeccakMerkleTree::verify_multi(
            tree_sm.root(),
            tree_sm.depth,
            &idxs,
            &leaf_hashes,
            &decommit,
        ));

        // Tamper check
        let mut bad_decommit = decommit.clone();
        bad_decommit[0][0] ^= 1;
        assert!(!KeccakMerkleTree::verify_multi(
            tree_sm.root(),
            tree_sm.depth,
            &idxs,
            &leaf_hashes,
            &bad_decommit,
        ));
    }
}
