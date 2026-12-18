use std::collections::BTreeSet;

use rayon::prelude::*;
use sha3::{Digest, Keccak256};

use crate::field::P128;

/// Canonical Stage-3 domain separator (`leanvm-pq-stage3-v1`).
pub const STAGE3_DOMAIN: &[u8] = b"leanvm-pq-stage3-v1";

/// Keccak-256 Fiat-Shamir transcript.
#[derive(Clone, Debug)]
pub struct Transcript {
    pub state: [u8; 32],
}

impl Transcript {
    pub fn new(domain: &[u8]) -> Self {
        let mut h = Keccak256::new();
        h.update(domain);
        let state: [u8; 32] = h.finalize().into();
        Self { state }
    }

    pub fn new_stage3() -> Self {
        Self::new(STAGE3_DOMAIN)
    }

    #[inline]
    pub fn absorb_bytes32(&mut self, val: &[u8; 32]) {
        let mut h = Keccak256::new();
        h.update(self.state);
        h.update(val);
        self.state = h.finalize().into();
    }

    #[inline]
    pub fn absorb_raw(&mut self, bytes: &[u8]) {
        let mut h = Keccak256::new();
        h.update(self.state);
        h.update(bytes);
        self.state = h.finalize().into();
    }

    #[inline]
    pub fn absorb_scalar(&mut self, s: P128) {
        let mut h = Keccak256::new();
        h.update(self.state);
        h.update(s.to_be16());
        self.state = h.finalize().into();
    }

    pub fn absorb_scalars(&mut self, scalars: &[P128]) {
        if scalars.is_empty() {
            return;
        }
        let mut h = Keccak256::new();
        h.update(self.state);
        for &s in scalars {
            h.update(s.to_be16());
        }
        self.state = h.finalize().into();
    }

    #[inline]
    pub fn squeeze_bytes32(&mut self) -> [u8; 32] {
        let mut h = Keccak256::new();
        h.update(self.state);
        self.state = h.finalize().into();
        self.state
    }

    #[inline]
    pub fn squeeze_scalar(&mut self) -> P128 {
        let word = self.squeeze_bytes32();
        P128::from_be32_mod(&word)
    }

    pub fn squeeze_scalars(&mut self, n: usize) -> Vec<P128> {
        (0..n).map(|_| self.squeeze_scalar()).collect()
    }

    pub fn squeeze_powers(&mut self, n: usize) -> Vec<P128> {
        let r = self.squeeze_scalar();
        let mut out = Vec::with_capacity(n);
        let mut cur = P128::ONE;
        for _ in 0..n {
            out.push(cur);
            cur *= r;
        }
        out
    }

    /// Squeeze `count` deduplicated & ascending-sorted indices in `0..domain_leaves` (`power of two`).
    pub fn squeeze_query_indices(&mut self, count: usize, domain_leaves: usize) -> Vec<usize> {
        assert!(domain_leaves.is_power_of_two() && domain_leaves >= count);
        let mask = domain_leaves - 1;
        let mut set = BTreeSet::new();
        while set.len() < count {
            let word = self.squeeze_bytes32();
            for lane in 0..4 {
                if set.len() >= count {
                    break;
                }
                let u = u64::from_be_bytes(word[lane * 8..(lane + 1) * 8].try_into().unwrap());
                set.insert((u as usize) & mask);
            }
        }
        set.into_iter().collect()
    }

    /// Grind `nonce: u64` such that `h = keccak256(state || nonce.to_le_bytes())` satisfies
    /// `u64::from_le_bytes(h[0..8]) & ((1 << pow_bits) - 1) == 0`, using AVX2 4-way
    /// `keccak256::first_nonce` parallelized across Rayon worker ranges. Updates `self.state = h`.
    pub fn prove_pow(&mut self, pow_bits: usize) -> u64 {
        assert!(pow_bits <= 64);
        if pow_bits == 0 {
            let ok = self.verify_pow(0, 0);
            debug_assert!(ok);
            return 0;
        }
        let mask = if pow_bits == 64 {
            u64::MAX
        } else {
            (1u64 << pow_bits) - 1
        };

        // Build Keccak-256 1-block template for 40-byte message: state[0..32] || nonce_le[32..40].
        let mut template = [0u64; keccak256::STATE_LANES];
        for i in 0..4 {
            template[i] = u64::from_le_bytes(self.state[8 * i..8 * i + 8].try_into().unwrap());
        }
        template[5] = keccak256::PAD_FIRST as u64;
        template[16] = keccak256::END_BIT;

        let task_chunk = 1u64 << 16; // 65,536 nonces per Rayon task (16,384 AVX2 4-way steps)
        let tasks_per_batch = if pow_bits <= 16 { 64u64 } else { 1024u64 };
        let batch_span = tasks_per_batch * task_chunk;

        let mut base = 0u64;
        loop {
            if let Some(found) = (0..tasks_per_batch).into_par_iter().find_map_any(|t| {
                let start = base.saturating_add(t * task_chunk);
                let end = start.saturating_add(task_chunk);
                if start == end {
                    return None;
                }
                keccak256::first_nonce(&template, 4, start..end, 0, mask)
            }) {
                assert!(
                    self.verify_pow(found, pow_bits),
                    "first_nonce mismatch against sha3::Keccak256!"
                );
                return found;
            }
            base = base.checked_add(batch_span).expect("PoW nonce space exhausted");
        }
    }

    /// Verify `h = keccak256(state || nonce.to_le_bytes())` has bottom `pow_bits` of
    /// `u64::from_le_bytes(h[0..8])` zero, and update `self.state = h`.
    pub fn verify_pow(&mut self, nonce: u64, pow_bits: usize) -> bool {
        assert!(pow_bits <= 64);
        let mut h = Keccak256::new();
        h.update(self.state);
        h.update(nonce.to_le_bytes());
        let out: [u8; 32] = h.finalize().into();
        let lo = u64::from_le_bytes(out[0..8].try_into().unwrap());
        let mask = if pow_bits == 64 {
            u64::MAX
        } else {
            (1u64 << pow_bits) - 1
        };
        self.state = out;
        (lo & mask) == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transcript_vectors_and_pow_match_sha3() {
        let mut t1 = Transcript::new_stage3();
        let mut t2 = Transcript::new_stage3();

        let init_want: [u8; 32] = Keccak256::digest(STAGE3_DOMAIN).into();
        assert_eq!(t1.state, init_want);

        let b = [0x42u8; 32];
        t1.absorb_bytes32(&b);
        t2.absorb_bytes32(&b);
        assert_eq!(t1.state, t2.state);

        let s = t1.squeeze_scalar();
        assert_eq!(s, t2.squeeze_scalar());
        t1.absorb_scalar(s);
        t2.absorb_scalars(&[s]);
        assert_eq!(t1.state, t2.state);

        let p = t1.squeeze_powers(4);
        assert_eq!(p[0], P128::ONE);
        assert_eq!(p[2], p[1] * p[1]);
        assert_eq!(p[3], p[2] * p[1]);

        for pow_bits in [0, 1, 7, 8, 12, 16, 19, 22] {
            let mut tp = t1.clone();
            let mut tv = t1.clone();
            let nonce = tp.prove_pow(pow_bits);
            assert!(tv.verify_pow(nonce, pow_bits), "pow_bits={pow_bits}");
            assert_eq!(tp.state, tv.state);

            let mut h = Keccak256::new();
            h.update(t1.state);
            h.update(nonce.to_le_bytes());
            let out: [u8; 32] = h.finalize().into();
            let lo = u64::from_le_bytes(out[0..8].try_into().unwrap());
            let mask = if pow_bits == 64 {
                u64::MAX
            } else {
                (1u64 << pow_bits) - 1
            };
            assert_eq!(lo & mask, 0);
            assert_eq!(tp.state, out);
        }

        let idxs = t1.squeeze_query_indices(30, 1 << 10);
        assert_eq!(idxs.len(), 30);
        assert!(idxs.windows(2).all(|w| w[0] < w[1]));
        assert!(idxs.iter().all(|&i| i < (1 << 10)));
    }
}
