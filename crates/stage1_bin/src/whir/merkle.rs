//! 4-ary Keccak-256 Merkle tree (`hash_many` prover + forward proof verification with exact `keccak_f` counting).

use crate::transcript::{ProverTranscript, VerifierTranscript};
use keccak256::{Hash, OUT_LEN, hash, hash_many, hash_pair, permutations};
use primitives::field::F64;

const CHUNK: usize = 1 << 10;

pub(crate) struct LeafHasher {
    row_bytes: usize,
}

impl LeafHasher {
    pub(crate) fn new(row_words: usize) -> Self {
        Self {
            row_bytes: 8 * row_words,
        }
    }

    pub(crate) fn hash(&self, rows: &[F64], out: &mut [Hash]) {
        let bytes: &[u8] = primitives::cast_slice(rows);
        debug_assert_eq!(bytes.len(), out.len() * self.row_bytes);
        hash_many(bytes, self.row_bytes, out.as_flattened_mut());
    }
}

pub(crate) struct MerkleTree {
    levels: Vec<Vec<Hash>>,
}

impl MerkleTree {
    pub(crate) fn from_leaves(leaves: Vec<Hash>) -> Self {
        assert!(leaves.len().is_power_of_two());
        let mut levels = vec![leaves];
        while let Some(children) = levels.last().filter(|lvl| lvl.len() > 1) {
            if children.len() == 2 {
                levels.push(vec![hash_pair(&children[0], &children[1])]);
            } else {
                assert!(children.len() >= 4 && children.len().is_multiple_of(4));
                let mut parents = vec![[0u8; OUT_LEN]; children.len() / 4];
                parallel::chunks_mut(&mut parents, CHUNK, |i, out| {
                    let ch = &children[4 * i * CHUNK..][..4 * out.len()];
                    hash_many(ch.as_flattened(), 4 * OUT_LEN, out.as_flattened_mut());
                });
                levels.push(parents);
            }
        }
        Self { levels }
    }

    pub(crate) fn root(&self) -> Hash {
        self.levels[self.levels.len() - 1][0]
    }

    /// Write distinct query rows (sorted ascending) then deduplicated sibling digests bottom-up (4-ary,
    /// with a single binary step at the top only if tree height is odd).
    pub(crate) fn open_into<'a>(
        &self,
        queries: &[usize],
        row: impl Fn(usize) -> &'a [F64],
        ps: &mut ProverTranscript,
    ) {
        let mut nodes = queries.to_vec();
        nodes.sort_unstable();
        nodes.dedup();
        for &q in &nodes {
            for &w in row(q) {
                ps.add_raw_bytes(&w.0.to_le_bytes());
            }
        }
        for level in 0..(self.levels.len() - 1) {
            let lvl_len = self.levels[level].len();
            if lvl_len == 2 {
                for &i in &nodes {
                    if nodes.binary_search(&(i ^ 1)).is_err() {
                        ps.add_raw_bytes(&self.levels[level][i ^ 1]);
                    }
                }
                nodes.dedup_by_key(|i| *i >> 1);
                for i in &mut nodes {
                    *i >>= 1;
                }
            } else {
                let mut next_nodes = Vec::with_capacity(nodes.len());
                let mut idx = 0;
                while idx < nodes.len() {
                    let p = nodes[idx] >> 2;
                    let mut end = idx + 1;
                    while end < nodes.len() && (nodes[end] >> 2) == p {
                        end += 1;
                    }
                    for slot in 0..4usize {
                        let c = (p << 2) | slot;
                        if !nodes[idx..end].contains(&c) {
                            ps.add_raw_bytes(&self.levels[level][c]);
                        }
                    }
                    next_nodes.push(p);
                    idx = end;
                }
                nodes = next_nodes;
            }
        }
    }
}

/// Verify deduplicated forward 4-ary Merkle paths, returning opened leaf rows aligned to `queries` order.
pub(crate) fn verify_merkle(
    tr: &mut VerifierTranscript,
    root: Hash,
    height: usize,
    queries: &[usize],
    row_words: usize,
) -> Result<Vec<Vec<F64>>, &'static str> {
    let mut positions = queries.to_vec();
    positions.sort_unstable();
    positions.dedup();

    let row_bytes = 8 * row_words;
    let leaf_perms = permutations(row_bytes);
    let mut rows: Vec<(usize, Vec<F64>)> = Vec::with_capacity(positions.len());
    let mut nodes: Vec<(usize, Hash)> = Vec::with_capacity(positions.len());

    for &q in &positions {
        let bytes = tr.read_bytes(row_bytes)?;
        let h = hash(bytes);
        tr.sponge.keccak_f_calls += leaf_perms;
        let row: Vec<F64> = bytes
            .chunks_exact(8)
            .map(|c| F64(u64::from_le_bytes(c.try_into().unwrap())))
            .collect();
        rows.push((q, row));
        nodes.push((q, h));
    }

    let mut rem_height = height;
    while rem_height >= 2 {
        rem_height -= 2;
        let mut parents = Vec::with_capacity(nodes.len());
        let mut idx = 0;
        let mut buf = [0u8; 4 * OUT_LEN];
        while idx < nodes.len() {
            let p = nodes[idx].0 >> 2;
            for slot in 0..4usize {
                let c = (p << 2) | slot;
                let dst = &mut buf[slot * OUT_LEN..(slot + 1) * OUT_LEN];
                if idx < nodes.len() && nodes[idx].0 == c {
                    dst.copy_from_slice(&nodes[idx].1);
                    idx += 1;
                } else {
                    let s = tr.read_bytes(OUT_LEN)?;
                    dst.copy_from_slice(s);
                }
            }
            parents.push((p, hash(&buf)));
            tr.sponge.keccak_f_calls += 1;
        }
        nodes = parents;
    }

    if rem_height == 1 {
        let mut parents = Vec::with_capacity(nodes.len());
        let mut idx = 0;
        while idx < nodes.len() {
            let (i, h_i) = nodes[idx];
            let sib_idx = i ^ 1;
            let h_sib = if idx + 1 < nodes.len() && nodes[idx + 1].0 == sib_idx {
                idx += 2;
                nodes[idx - 1].1
            } else {
                idx += 1;
                let s = tr.read_bytes(OUT_LEN)?;
                s.try_into().unwrap()
            };
            let (left, right) = if i & 1 == 0 { (&h_i, &h_sib) } else { (&h_sib, &h_i) };
            parents.push((i >> 1, hash_pair(left, right)));
            tr.sponge.keccak_f_calls += 1;
        }
        nodes = parents;
    }

    if nodes.len() != 1 || nodes[0].1 != root {
        return Err("whir merkle root mismatch");
    }

    Ok(queries
        .iter()
        .map(|q| {
            let p = rows.binary_search_by_key(q, |(idx, _)| *idx).unwrap();
            rows[p].1.clone()
        })
        .collect())
}
