use rayon::prelude::*;

use crate::field::P128;
use crate::merkle::{
    alloc_uninit_nodes, assume_init_nodes_vec, compute_direct_leaves_uninit_p128,
    hash_p128_leaves_into_uninit, hash_two_to_one, hashes_as_bytes,
};
use crate::ntt::direct_whir_leaves_p128;
use crate::sponge::{record_keccak256, KeccakEventKind, KeccakTraceEvent};

#[inline]
pub fn hash_four_to_one(children: &[[u8; 32]; 4]) -> [u8; 32] {
    let mut buf = [0u8; 128];
    for i in 0..4 {
        buf[32 * i..32 * (i + 1)].copy_from_slice(&children[i]);
    }
    keccak256::hash(&buf)
}

/// Zero-XOR single-block leaf hashing for [`KeccakMerkle4Tree`]:
/// - When `leaf.len() == 16` (`fold = 4`): `h_l = keccak256(leaf[0..8])`, `h_r = keccak256(leaf[8..16])`,
///   `leaf_hash = keccak256(h_l || h_r)` (3 single-block calls `<= 128 B`, ZERO multi-block XOR64!).
/// - When `leaf.len() == 8` (`fold = 3`, `128 B`): 1 single-block `keccak256` call.
#[inline]
pub fn hash_leaf_merkle4_opt_trace(
    leaf: &[P128],
    trace: &mut Option<Vec<KeccakTraceEvent>>,
) -> [u8; 32] {
    if leaf.len() == 16 {
        let mut left = [0u8; 128];
        let mut right = [0u8; 128];
        for i in 0..8 {
            left[16 * i..16 * (i + 1)].copy_from_slice(&leaf[i].to_le16());
            right[16 * i..16 * (i + 1)].copy_from_slice(&leaf[8 + i].to_le16());
        }
        let hl = record_keccak256(trace, KeccakEventKind::MerkleLeaf, &left);
        let hr = record_keccak256(trace, KeccakEventKind::MerkleLeaf, &right);
        let mut pair = [0u8; 64];
        pair[..32].copy_from_slice(&hl);
        pair[32..].copy_from_slice(&hr);
        return record_keccak256(trace, KeccakEventKind::MerkleLeaf, &pair);
    }
    let mut bytes = [0u8; 128];
    let byte_len = leaf.len() * 16;
    assert!(byte_len <= 128, "unexpected merkle4 leaf byte_len {}", byte_len);
    for (i, &x) in leaf.iter().enumerate() {
        bytes[16 * i..16 * (i + 1)].copy_from_slice(&x.to_le16());
    }
    record_keccak256(trace, KeccakEventKind::MerkleLeaf, &bytes[..byte_len])
}

#[inline]
pub fn hash_leaf_merkle4(leaf: &[P128]) -> [u8; 32] {
    let mut none = None;
    hash_leaf_merkle4_opt_trace(leaf, &mut none)
}

/// 4-ary Keccak-256 Merkle tree with optional top binary root level when `depth` is odd
/// (`docs/PROTOCOL.md`).
///
/// - Leaves are stored in `levels.last()`, root at `levels[0][0]`.
/// - Bottom-up transitions: `(depth / 2)` 4-ary levels (`128 B = 1 Keccak perm`), followed by
///   1 binary root level (`64 B = 1 Keccak perm`) when `depth % 2 == 1`.
pub struct KeccakMerkle4Tree {
    pub num_leaves: usize,
    pub depth: usize,
    pub levels: Vec<Vec<[u8; 32]>>,
}

impl KeccakMerkle4Tree {
    #[inline]
    pub const fn siblings_per_query(depth: usize) -> usize {
        3 * (depth / 2) + (depth % 2)
    }

    #[inline]
    pub fn root(&self) -> [u8; 32] {
        self.levels[0][0]
    }

    fn build_from_leaf_vec(num_leaves: usize, depth: usize, leaves: Vec<[u8; 32]>) -> Self {
        let mut levels_bottom_up: Vec<Vec<[u8; 32]>> = Vec::with_capacity(depth / 2 + 2);
        levels_bottom_up.push(leaves);

        let num_four = depth / 2;
        for _ in 0..num_four {
            let child_level = levels_bottom_up.last().unwrap();
            let count = child_level.len() / 4;
            let src = hashes_as_bytes(child_level);
            let mut parent_uninit = alloc_uninit_nodes(count);
            if count >= 1024 {
                parent_uninit
                    .par_chunks_mut(1024)
                    .zip(src.par_chunks(1024 * 128))
                    .for_each_init(
                        || vec![0u8; 1024 * 32],
                        |out_buf, (d, s)| {
                            keccak256::hash_many(s, 128, &mut out_buf[..d.len() * 32]);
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
                keccak256::hash_many(src, 128, &mut out_buf);
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        out_buf.as_ptr(),
                        parent_uninit.as_mut_ptr().cast::<u8>(),
                        count * 32,
                    );
                }
            }
            let parent = unsafe { assume_init_nodes_vec(parent_uninit) };
            levels_bottom_up.push(parent);
        }

        if depth % 2 == 1 {
            let top_pair = levels_bottom_up.last().unwrap();
            assert_eq!(top_pair.len(), 2);
            let root = hash_two_to_one(&top_pair[0], &top_pair[1]);
            levels_bottom_up.push(vec![root]);
        } else {
            assert_eq!(levels_bottom_up.last().unwrap().len(), 1);
        }

        levels_bottom_up.reverse();
        Self {
            num_leaves,
            depth,
            levels: levels_bottom_up,
        }
    }

    pub fn from_p128_leaves(evals: &[P128], fold: usize) -> Self {
        let leaf_len = 1usize << fold;
        assert_eq!(evals.len() % leaf_len, 0);
        let num_leaves = evals.len() / leaf_len;
        let depth = num_leaves.trailing_zeros() as usize;
        assert_eq!(1usize << depth, num_leaves);

        let mut leaf_uninit = alloc_uninit_nodes(num_leaves);
        hash_p128_leaves_into_uninit(evals, fold, fold == 4, &mut leaf_uninit);
        let leaves = unsafe { assume_init_nodes_vec(leaf_uninit) };
        Self::build_from_leaf_vec(num_leaves, depth, leaves)
    }

    /// Tile-streamed direct commitment for a `P128` polynomial (`coeffs` of len `2^k`),
    /// reusing the L3-tiled NTT + AVX2 leaf hashing from [`crate::merkle`].
    /// When `fold == 4`, hashes via 2-to-1 single-block leaves (`h_l`, `h_r`, `h_l || h_r`).
    pub fn commit_direct_p128(coeffs: &[P128], domain_log: usize, fold: usize) -> Self {
        let m_len = 1usize << fold;
        let num_leaves = 1usize << (domain_log - fold);
        let depth = num_leaves.trailing_zeros() as usize;
        if coeffs.len() < m_len || (coeffs.len() >> fold) < 64 {
            let leaves = direct_whir_leaves_p128(coeffs, domain_log, fold);
            return Self::from_p128_leaves(&leaves, fold);
        }

        let mut leaf_uninit = alloc_uninit_nodes(num_leaves);
        let _ = compute_direct_leaves_uninit_p128(
            coeffs,
            domain_log,
            fold,
            fold == 4,
            &mut leaf_uninit,
        );
        let leaves = unsafe { assume_init_nodes_vec(leaf_uninit) };
        Self::build_from_leaf_vec(num_leaves, depth, leaves)
    }

    /// Generate fixed-length non-deduplicated per-query authentication paths.
    /// For each `q` in `indices` (must be `< num_leaves` and pairwise distinct), emits
    /// `3` siblings per 4-ary level (bottom-up, ascending slot order skipping `cur_idx & 3`),
    /// followed by `1` sibling for the top binary level if `depth` is odd.
    pub fn open_fixed_paths(&self, indices: &[usize]) -> Vec<[u8; 32]> {
        for i in 0..indices.len() {
            assert!(
                indices[i] < self.num_leaves,
                "merkle4 query index {} >= num_leaves {}",
                indices[i],
                self.num_leaves
            );
            for j in (i + 1)..indices.len() {
                assert_ne!(indices[i], indices[j], "merkle4 duplicate query index {}", indices[i]);
            }
        }

        let sibs_per_q = Self::siblings_per_query(self.depth);
        let mut out = Vec::with_capacity(indices.len() * sibs_per_q);
        let num_four = self.depth / 2;
        let leaf_lvl = self.levels.len() - 1;

        for &q in indices {
            let mut cur_idx = q;
            for step in 0..num_four {
                let lvl = leaf_lvl - step;
                let row = &self.levels[lvl];
                let child_pos = cur_idx & 3;
                let base = cur_idx & !3;
                for pos in 0..4 {
                    if pos != child_pos {
                        out.push(row[base + pos]);
                    }
                }
                cur_idx >>= 2;
            }
            if self.depth % 2 == 1 {
                let row = &self.levels[1];
                debug_assert_eq!(row.len(), 2);
                out.push(row[cur_idx ^ 1]);
            }
        }
        out
    }

    /// Verify fixed-length non-deduplicated per-query authentication paths.
    /// Checks non-empty matching lengths, `indices[i] < 1 << depth`, and pairwise distinctness.
    /// When `opt_keccak_trace` is `Some`, pushes exact [`KeccakTraceEvent`]s for every internal hash.
    pub fn verify_fixed_paths(
        root: [u8; 32],
        depth: usize,
        indices: &[usize],
        leaf_hashes: &[[u8; 32]],
        siblings: &[[u8; 32]],
        mut opt_keccak_trace: Option<&mut Vec<KeccakTraceEvent>>,
    ) -> bool {
        if indices.is_empty() || indices.len() != leaf_hashes.len() {
            return false;
        }
        let num_leaves = 1usize << depth;
        for i in 0..indices.len() {
            if indices[i] >= num_leaves {
                return false;
            }
            for j in (i + 1)..indices.len() {
                if indices[i] == indices[j] {
                    return false;
                }
            }
        }
        let sibs_per_q = Self::siblings_per_query(depth);
        if siblings.len() != indices.len() * sibs_per_q {
            return false;
        }

        let num_four = depth / 2;
        let has_top_bin = depth % 2 == 1;
        let mut s_off = 0usize;

        let mut trace_buf = opt_keccak_trace.take();

        for (&q, &lh) in indices.iter().zip(leaf_hashes.iter()) {
            let mut cur_idx = q;
            let mut cur_hash = lh;

            for _ in 0..num_four {
                let child_pos = cur_idx & 3;
                let mut buf = [0u8; 128];
                for pos in 0..4 {
                    let h = if pos == child_pos {
                        cur_hash
                    } else {
                        let sib = siblings[s_off];
                        s_off += 1;
                        sib
                    };
                    buf[32 * pos..32 * (pos + 1)].copy_from_slice(&h);
                }
                cur_hash = if let Some(t) = trace_buf.as_deref_mut() {
                    let mut opt = Some(core::mem::take(t));
                    let digest = record_keccak256(&mut opt, KeccakEventKind::MerkleInternal4, &buf);
                    *t = opt.unwrap();
                    digest
                } else {
                    keccak256::hash(&buf)
                };
                cur_idx >>= 2;
            }

            if has_top_bin {
                let child_pos = cur_idx & 1;
                let sib = siblings[s_off];
                s_off += 1;
                let mut pair = [0u8; 64];
                if child_pos == 0 {
                    pair[..32].copy_from_slice(&cur_hash);
                    pair[32..].copy_from_slice(&sib);
                } else {
                    pair[..32].copy_from_slice(&sib);
                    pair[32..].copy_from_slice(&cur_hash);
                }
                cur_hash = if let Some(t) = trace_buf.as_deref_mut() {
                    let mut opt = Some(core::mem::take(t));
                    let digest = record_keccak256(&mut opt, KeccakEventKind::MerkleInternal2, &pair);
                    *t = opt.unwrap();
                    digest
                } else {
                    keccak256::hash(&pair)
                };
                cur_idx >>= 1;
            }

            debug_assert_eq!(cur_idx, 0);
            if cur_hash != root {
                return false;
            }
        }

        s_off == siblings.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::P;
    use rand::{Rng, SeedableRng};
    use sha3::{Digest, Keccak256};

    fn naive_merkle4(leaves: &[P128], fold: usize) -> [u8; 32] {
        let leaf_len = 1usize << fold;
        let num_leaves = leaves.len() / leaf_len;
        let depth = num_leaves.trailing_zeros() as usize;
        let mut cur: Vec<[u8; 32]> = (0..num_leaves)
            .map(|i| {
                let leaf = &leaves[i * leaf_len..(i + 1) * leaf_len];
                if fold == 4 {
                    let mut hl = Keccak256::new();
                    for x in &leaf[0..8] {
                        hl.update(x.to_le16());
                    }
                    let hl_d: [u8; 32] = hl.finalize().into();
                    let mut hr = Keccak256::new();
                    for x in &leaf[8..16] {
                        hr.update(x.to_le16());
                    }
                    let hr_d: [u8; 32] = hr.finalize().into();
                    let mut h = Keccak256::new();
                    h.update(hl_d);
                    h.update(hr_d);
                    h.finalize().into()
                } else {
                    let mut h = Keccak256::new();
                    for x in leaf {
                        h.update(x.to_le16());
                    }
                    h.finalize().into()
                }
            })
            .collect();
        for _ in 0..(depth / 2) {
            cur = cur
                .chunks_exact(4)
                .map(|c| {
                    let mut h = Keccak256::new();
                    for item in c {
                        h.update(item);
                    }
                    h.finalize().into()
                })
                .collect();
        }
        if depth % 2 == 1 {
            let mut h = Keccak256::new();
            h.update(cur[0]);
            h.update(cur[1]);
            return h.finalize().into();
        }
        cur[0]
    }

    #[test]
    fn merkle4_even_and_odd_depths_match_naive_and_verify() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x6655_4433);
        // Even depth = 10 (k=10, dom=13, fold=3 -> 1024 leaves)
        // Odd depth = 11 (k=11, dom=15, fold=4 -> 2048 leaves)
        for &(k, dom, fold) in &[(10usize, 13usize, 3usize), (11, 15, 4), (17, 23, 3)] {
            let coeffs: Vec<P128> = (0..(1 << k)).map(|_| P128(rng.random::<u128>() % P)).collect();
            let leaves = direct_whir_leaves_p128(&coeffs, dom, fold);
            let t_leaves = KeccakMerkle4Tree::from_p128_leaves(&leaves, fold);
            let t_direct = KeccakMerkle4Tree::commit_direct_p128(&coeffs, dom, fold);
            assert_eq!(t_leaves.levels, t_direct.levels);

            if k <= 12 {
                let want_root = naive_merkle4(&leaves, fold);
                assert_eq!(t_direct.root(), want_root);
            }

            let m_len = 1usize << fold;
            // Unsorted distinct indices testing arbitrary order
            let q_idx = [t_direct.num_leaves - 1, 0, 7, 4, 255, 19];
            let sibs = t_direct.open_fixed_paths(&q_idx);
            assert_eq!(
                sibs.len(),
                q_idx.len() * KeccakMerkle4Tree::siblings_per_query(t_direct.depth)
            );

            let mut trace = Vec::new();
            let mut leaf_hashes = Vec::with_capacity(q_idx.len());
            let mut trace_opt = Some(Vec::new());
            for &qi in &q_idx {
                leaf_hashes.push(hash_leaf_merkle4_opt_trace(
                    &leaves[qi * m_len..(qi + 1) * m_len],
                    &mut trace_opt,
                ));
            }
            trace.extend(trace_opt.unwrap());

            assert!(KeccakMerkle4Tree::verify_fixed_paths(
                t_direct.root(),
                t_direct.depth,
                &q_idx,
                &leaf_hashes,
                &sibs,
                Some(&mut trace),
            ));

            let expected_leaf_perms = q_idx.len() * if fold == 3 { 1 } else { 3 };
            let expected_int_perms = q_idx.len() * ((t_direct.depth / 2) + (t_direct.depth % 2));
            assert_eq!(trace.len(), expected_leaf_perms + expected_int_perms);
            for ev in &trace {
                assert_eq!(ev.in_lanes[17..25], [0u64; 8], "zero-XOR invariant violated");
            }

            // Reject duplicate query index
            let dup_idx = [7usize, 0, 7, 4, 255, 19];
            assert!(!KeccakMerkle4Tree::verify_fixed_paths(
                t_direct.root(),
                t_direct.depth,
                &dup_idx,
                &leaf_hashes,
                &sibs,
                None,
            ));

            // Reject tampered sibling
            let mut bad_sibs = sibs.clone();
            bad_sibs[0][0] ^= 1;
            assert!(!KeccakMerkle4Tree::verify_fixed_paths(
                t_direct.root(),
                t_direct.depth,
                &q_idx,
                &leaf_hashes,
                &bad_sibs,
                None,
            ));
        }
    }
}
