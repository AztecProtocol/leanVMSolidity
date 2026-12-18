use rayon::prelude::*;

use crate::field::P128;
use crate::merkle::{hash_leaf_p128, KeccakMerkleTree};
use crate::merkle4::{hash_leaf_merkle4_opt_trace, KeccakMerkle4Tree};
use crate::ntt::{eval_whir_leaves_at_queries_p128, evals_to_coeffs_p128};
use crate::sponge::SpongeTranscript;
use crate::transcript::Transcript;

/// Batched 3-poly `P128` WHIR configuration `[FIXED, MAIN, AUX]` (`rest_rounds = 4`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WhirConfig {
    pub num_vars: usize,
    pub fixed_vars: usize,
    pub aux_vars: usize,
    pub fold_0: usize,
    pub fold_rest: usize,
    pub rest_rounds: usize,
    pub final_vars: usize,
    pub domain0_log: usize,
    pub domain_reductions: [usize; 4],
    pub pow_bits: [usize; 5],
    pub queries: [usize; 5],
    /// `[CWYZ26]` per-fold-round PoW grinding bits (for `(alpha, beta)`).
    pub fold_grind_bits: usize,
    /// `[CWYZ26]` OOD-point PoW grinding bits (for `ood_0` and `ood_1..`).
    pub ood_grind_bits: usize,
    /// `[CWYZ26]` Round-0 batching PoW grinding bits (for `(lam1, comb_0)`).
    pub batch_grind_bits: usize,
}

impl WhirConfig {
    /// Stage-2 3-poly >= 122-bit proven `[CWYZ26]` affine-combiner schedule (`SpongeTranscript` + `KeccakMerkle4Tree`, `k = 26`, `32x`):
    /// `doms = [31, 29, 27, 25, 23]`, `rates = [5, 6, 8, 10, 12]`, `pow = [30, 29, 29, 29, 29]`,
    /// `queries = [38, 32, 24, 19, 16]`, `fold_g = 10`, `ood_g = 18`, `batch_g = 16`.
    pub const fn stage2_jb122(num_vars: usize) -> Self {
        assert!(num_vars >= 20, "num_vars must be >= 20 (fold_0 + 4*fold_rest + 1)");
        Self {
            num_vars,
            fixed_vars: if num_vars >= 18 { 18 } else { num_vars },
            aux_vars: if num_vars >= 17 { 17 } else { num_vars },
            fold_0: 3,
            fold_rest: 4,
            rest_rounds: 4,
            final_vars: num_vars - 19,
            domain0_log: num_vars + 5,
            domain_reductions: [2, 2, 2, 2],
            pow_bits: [30, 29, 29, 29, 29],
            queries: [38, 32, 24, 19, 16],
            fold_grind_bits: 10,
            ood_grind_bits: 18,
            batch_grind_bits: 16,
        }
    }

    /// Stage-3 3-poly >= 122-bit proven `[CWYZ26]` affine-combiner `256x`-blowup schedule (`k = 23`, `fixed = 21`, `aux = 17`):
    /// `doms = [31, 29, 27, 25, 23]`, `rates = [8, 10, 12, 14, 16]`, `pow = [28, 26, 26, 26, 26]`,
    /// `queries = [24, 20, 17, 14, 13]`, `fold_g = 10`, `ood_g = 18`, `batch_g = 16`.
    pub const fn stage3_jb122_256x(num_vars: usize) -> Self {
        assert!(num_vars >= 20, "num_vars must be >= 20 (fold_0 + 4*fold_rest + 1)");
        Self {
            num_vars,
            fixed_vars: if num_vars >= 21 { 21 } else { num_vars },
            aux_vars: if num_vars >= 17 { 17 } else { num_vars },
            fold_0: 3,
            fold_rest: 4,
            rest_rounds: 4,
            final_vars: num_vars - 19,
            domain0_log: num_vars + 8,
            domain_reductions: [2, 2, 2, 2],
            pow_bits: [28, 26, 26, 26, 26],
            queries: [24, 20, 17, 14, 13],
            fold_grind_bits: 10,
            ood_grind_bits: 18,
            batch_grind_bits: 16,
        }
    }

    /// Fast dev/test 3-poly schedule for `k = 20` (`20 -> 17 -> 13 -> 9 -> 5 -> 1`).
    #[cfg(test)]
    pub const fn for_test3_k20() -> Self {
        Self {
            num_vars: 20,
            fixed_vars: 17,
            aux_vars: 17,
            fold_0: 3,
            fold_rest: 4,
            rest_rounds: 4,
            final_vars: 1,
            domain0_log: 24,
            domain_reductions: [2, 2, 2, 2],
            pow_bits: [10, 10, 10, 10, 10],
            queries: [19, 16, 11, 9, 7],
            fold_grind_bits: 4,
            ood_grind_bits: 6,
            batch_grind_bits: 6,
        }
    }

    #[cfg(test)]
    pub const fn for_test_odd_d0_k20() -> Self {
        Self {
            num_vars: 20,
            fixed_vars: 17,
            aux_vars: 17,
            fold_0: 3,
            fold_rest: 4,
            rest_rounds: 4,
            final_vars: 1,
            domain0_log: 25,
            domain_reductions: [2, 2, 2, 2],
            pow_bits: [10, 10, 10, 10, 10],
            queries: [22, 18, 15, 12, 11],
            fold_grind_bits: 4,
            ood_grind_bits: 6,
            batch_grind_bits: 6,
        }
    }

    #[inline]
    pub const fn leaf_len_0(&self) -> usize {
        1usize << self.fold_0
    }

    #[inline]
    pub const fn leaf_len_rest(&self) -> usize {
        1usize << self.fold_rest
    }

    #[inline]
    pub const fn final_coeffs_len(&self) -> usize {
        1usize << self.final_vars
    }

    #[inline]
    pub const fn round_domain_log(&self, round: usize) -> usize {
        let mut d = self.domain0_log;
        let mut i = 0;
        while i < round {
            d -= self.domain_reductions[i];
            i += 1;
        }
        d
    }

    #[inline]
    pub const fn round_log_inv_rate(&self, round: usize) -> usize {
        let vars = if round == 0 {
            self.num_vars
        } else {
            self.num_vars - self.fold_0 - (round - 1) * self.fold_rest
        };
        self.round_domain_log(round) - vars
    }

    pub fn validate(&self) {
        assert_eq!(self.fold_0, 3, "round 0 leaf size is fixed to 8 (fold_0 = 3)");
        assert_eq!(
            self.fold_rest, 4,
            "rest round leaf size is fixed to 16 (fold_rest = 4)"
        );
        assert!(
            self.rest_rounds == 3 || self.rest_rounds == 4,
            "rest_rounds must be 3 or 4"
        );
        assert_eq!(
            self.num_vars,
            self.fold_0 + self.rest_rounds * self.fold_rest + self.final_vars
        );
        assert!(self.fixed_vars <= self.num_vars);
        assert!(self.aux_vars <= self.num_vars);

        let mut d = self.domain0_log;
        let mut v = self.num_vars;
        assert!(d > v, "round 0 domain must exceed num_vars");
        assert!(d >= self.fold_0);
        assert!((1usize << (d - self.fold_0)) >= self.queries[0]);
        v -= self.fold_0;

        for r in 0..self.rest_rounds {
            let red = self.domain_reductions[r];
            assert!(d > red, "domain_reduction underflow at round {r}");
            d -= red;
            assert!(d > v, "rate must remain < 1 at round {}", r + 1);
            assert!(d >= self.fold_rest);
            assert!((1usize << (d - self.fold_rest)) >= self.queries[r + 1]);
            v -= self.fold_rest;
        }
    }
}

/// Precomputed `FIXED` polynomial + Round-0 Merkle tree (part of Stage 2 VK).
pub struct FixedWhirVk {
    pub coeffs: Vec<P128>,
    pub tree: KeccakMerkleTree,
    pub root: [u8; 32],
    pub fixed_vars: usize,
    pub domain0_log: usize,
    pub fold_0: usize,
}

/// Pre-committed `MAIN` polynomial `P_MAIN_S2` (`len = 1 << config.num_vars`).
pub struct MainCommit {
    pub coeffs: Vec<P128>,
    pub tree: KeccakMerkleTree,
    pub root: [u8; 32],
}

/// Pre-committed `AUX` polynomial `P_AUX` (`len = 1 << config.aux_vars`).
pub struct AuxCommit {
    pub coeffs: Vec<P128>,
    pub tree: KeccakMerkleTree,
    pub root: [u8; 32],
}

/// Precomputed Round-0 4-ary WHIR commitment for `FIXED` (Stage-2-for-S3 VK).
pub struct FixedWhir4Vk {
    pub coeffs: Vec<P128>,
    pub tree: KeccakMerkle4Tree,
    pub root: [u8; 32],
    pub fixed_vars: usize,
    pub domain0_log: usize,
    pub fold_0: usize,
}

/// Pre-committed `MAIN` polynomial using [`KeccakMerkle4Tree`].
pub struct Main4Commit {
    pub coeffs: Vec<P128>,
    pub tree: KeccakMerkle4Tree,
    pub root: [u8; 32],
}

/// Pre-committed `AUX` polynomial using [`KeccakMerkle4Tree`].
pub struct Aux4Commit {
    pub coeffs: Vec<P128>,
    pub tree: KeccakMerkle4Tree,
    pub root: [u8; 32],
}

/// One `[CWYZ26]` affine-combiner fold round message: `[t0, t_a2, t_b, t_ab]` + PoW nonce.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AffineFoldRound {
    pub coeffs: [P128; 4], // [t0, t_a2, t_b, t_ab]
    pub nonce: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WhirBatch3Round0Proof {
    pub ood0_nonce: u64,
    pub ood_ans: [P128; 3],
    pub batch_nonce: u64,
    pub init_sumcheck: Vec<AffineFoldRound>,
    pub init_high: Vec<P128>,
    pub nonce: u64,
    pub fixed_answers: Vec<[P128; 8]>,
    pub main_answers: Vec<[P128; 8]>,
    pub aux_answers: Vec<[P128; 8]>,
    pub fixed_merkle: Vec<[u8; 32]>,
    pub main_merkle: Vec<[u8; 32]>,
    pub aux_merkle: Vec<[u8; 32]>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WhirBatchRestRoundProof {
    pub root: [u8; 32],
    pub ood_nonce: u64,
    pub ood_ans: P128,
    pub nonce: u64,
    pub answers: Vec<[P128; 16]>,
    pub merkle: Vec<[u8; 32]>,
    pub sumcheck: Vec<AffineFoldRound>,
    pub high: Vec<P128>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WhirBatch3Proof {
    pub root_main: [u8; 32],
    pub root_aux: [u8; 32],
    pub round0: WhirBatch3Round0Proof,
    pub rounds: Vec<WhirBatchRestRoundProof>,
    pub final_coeffs: Vec<P128>,
    pub final_sumcheck: Vec<[P128; 2]>,
}

fn encode_affine_rounds(rounds: &[AffineFoldRound], out: &mut Vec<u8>) {
    for r in rounds {
        slice_to_be16(&r.coeffs, out);
        out.extend_from_slice(&r.nonce.to_le_bytes());
    }
}

fn decode_affine_rounds(
    count: usize,
    data: &[u8],
    off: &mut usize,
) -> Result<Vec<AffineFoldRound>, &'static str> {
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let coeffs = [
            read_p128_be(data, off)?,
            read_p128_be(data, off)?,
            read_p128_be(data, off)?,
            read_p128_be(data, off)?,
        ];
        let nonce = read_u64_le(data, off)?;
        out.push(AffineFoldRound { coeffs, nonce });
    }
    Ok(out)
}

fn encode_rest_and_final(
    rounds: &[WhirBatchRestRoundProof],
    final_coeffs: &[P128],
    final_sumcheck: &[[P128; 2]],
    out: &mut Vec<u8>,
) {
    let rest_len = rounds.len();
    for (r, rp) in rounds.iter().enumerate() {
        encode_affine_rounds(&rp.sumcheck, out);
        slice_to_be16(&rp.high, out);
        if r + 1 < rest_len {
            out.extend_from_slice(&rounds[r + 1].root);
            out.extend_from_slice(&rounds[r + 1].ood_nonce.to_le_bytes());
            out.extend_from_slice(&rounds[r + 1].ood_ans.to_be16());
        } else {
            slice_to_be16(final_coeffs, out);
        }
        out.extend_from_slice(&rp.nonce.to_le_bytes());
        for leaf in &rp.answers {
            slice_to_le16(leaf, out);
        }
        encode_merkle_slice(&rp.merkle, out);
    }
    for pair in final_sumcheck {
        slice_to_be16(pair, out);
    }
}

fn decode_rest_and_final(
    config: &WhirConfig,
    root1: [u8; 32],
    ood1_nonce: u64,
    ood1_ans: P128,
    data: &[u8],
    off: &mut usize,
) -> Result<(Vec<WhirBatchRestRoundProof>, Vec<P128>, Vec<[P128; 2]>), &'static str> {
    let mut roots = Vec::with_capacity(config.rest_rounds);
    let mut ood_nonces = Vec::with_capacity(config.rest_rounds);
    let mut ood_ans_rest = Vec::with_capacity(config.rest_rounds);
    roots.push(root1);
    ood_nonces.push(ood1_nonce);
    ood_ans_rest.push(ood1_ans);

    let mut rounds = Vec::with_capacity(config.rest_rounds);
    let mut final_coeffs = Vec::new();
    for r in 0..config.rest_rounds {
        let sumcheck = decode_affine_rounds(config.fold_rest, data, off)?;
        let mut high = Vec::with_capacity(config.fold_rest);
        for _ in 0..config.fold_rest {
            high.push(read_p128_be(data, off)?);
        }
        if r + 1 < config.rest_rounds {
            roots.push(read_bytes32(data, off)?);
            ood_nonces.push(read_u64_le(data, off)?);
            ood_ans_rest.push(read_p128_be(data, off)?);
        } else {
            let n_fc = config.final_coeffs_len();
            final_coeffs.reserve(n_fc);
            for _ in 0..n_fc {
                final_coeffs.push(read_p128_be(data, off)?);
            }
        }
        let nonce = read_u64_le(data, off)?;
        let qr = config.queries[r + 1];
        let mut answers = Vec::with_capacity(qr);
        for _ in 0..qr {
            answers.push(read_p128_leaf16(data, off)?);
        }
        let merkle = read_merkle_slice(data, off)?;
        rounds.push(WhirBatchRestRoundProof {
            root: roots[r],
            ood_nonce: ood_nonces[r],
            ood_ans: ood_ans_rest[r],
            nonce,
            answers,
            merkle,
            sumcheck,
            high,
        });
    }

    let mut final_sumcheck = Vec::with_capacity(config.final_vars);
    for _ in 0..config.final_vars {
        final_sumcheck.push([read_p128_be(data, off)?, read_p128_be(data, off)?]);
    }
    Ok((rounds, final_coeffs, final_sumcheck))
}

fn rest_and_final_encoded_len(
    rounds: &[WhirBatchRestRoundProof],
    final_coeffs: &[P128],
    final_sumcheck: &[[P128; 2]],
) -> (usize, usize, usize) {
    let mut rest_m = 0usize;
    let mut rest_a = 0usize;
    let mut len = 0usize;
    for (r, rp) in rounds.iter().enumerate() {
        len += rp.sumcheck.len() * (4 * 16 + 8) + rp.high.len() * 16;
        if r + 1 < rounds.len() {
            len += 32 + 8 + 16;
        } else {
            len += final_coeffs.len() * 16;
        }
        let m_bytes = rp.merkle.len() * 32;
        let a_bytes = rp.answers.len() * 16 * 16;
        rest_m += m_bytes;
        rest_a += a_bytes;
        len += 8 + a_bytes + 2 + m_bytes;
    }
    len += final_sumcheck.len() * 32;
    (len, rest_m, rest_a)
}

impl WhirBatch3Proof {
    /// Serialize the full self-contained 3-poly proof starting with `root_main (32 B) || root_aux (32 B)`.
    pub fn encode_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.root_main);
        out.extend_from_slice(&self.root_aux);
        self.encode_body_into(out);
    }

    /// Serialize the `[CWYZ26]` 3-poly WHIR opening proof body (omitting `root_main`, `root_aux`):
    /// `ood0_nonce (8 B)`, `ood_ans[3] (48 B)`, `batch_nonce (8 B)`, `init_sumcheck (3 * 72 B)`,
    /// `init_high (3 * 16 B)`, `root_1 (32 B)`, `ood_1_nonce (8 B)`, `ood_1_ans (16 B)`, `nonce (8 B)`,
    /// interleaved R0 query leaves (384 B/query), R0 Merkle slices, rest rounds, `final_sumcheck`.
    pub fn encode_body_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.round0.ood0_nonce.to_le_bytes());
        slice_to_be16(&self.round0.ood_ans, out);
        out.extend_from_slice(&self.round0.batch_nonce.to_le_bytes());
        encode_affine_rounds(&self.round0.init_sumcheck, out);
        slice_to_be16(&self.round0.init_high, out);
        assert!(!self.rounds.is_empty());
        out.extend_from_slice(&self.rounds[0].root);
        out.extend_from_slice(&self.rounds[0].ood_nonce.to_le_bytes());
        out.extend_from_slice(&self.rounds[0].ood_ans.to_be16());
        out.extend_from_slice(&self.round0.nonce.to_le_bytes());

        let q0 = self.round0.fixed_answers.len();
        for qi in 0..q0 {
            slice_to_le16(&self.round0.fixed_answers[qi], out);
            slice_to_le16(&self.round0.main_answers[qi], out);
            slice_to_le16(&self.round0.aux_answers[qi], out);
        }

        encode_merkle_slice(&self.round0.fixed_merkle, out);
        encode_merkle_slice(&self.round0.main_merkle, out);
        encode_merkle_slice(&self.round0.aux_merkle, out);
        encode_rest_and_final(&self.rounds, &self.final_coeffs, &self.final_sumcheck, out);
    }

    /// Decode a self-contained 3-poly proof written by `encode_into`.
    pub fn decode_from(
        config: &WhirConfig,
        data: &[u8],
    ) -> Result<(Self, usize), &'static str> {
        let mut off = 0usize;
        let root_main = read_bytes32(data, &mut off)?;
        let root_aux = read_bytes32(data, &mut off)?;
        let (proof, body_len) = Self::decode_body_from(config, root_main, root_aux, &data[off..])?;
        Ok((proof, off + body_len))
    }

    /// Decode 3-poly proof body written by `encode_body_into`.
    pub fn decode_body_from(
        config: &WhirConfig,
        root_main: [u8; 32],
        root_aux: [u8; 32],
        data: &[u8],
    ) -> Result<(Self, usize), &'static str> {
        config.validate();
        let mut off = 0usize;

        let ood0_nonce = read_u64_le(data, &mut off)?;
        let ood_ans = [
            read_p128_be(data, &mut off)?,
            read_p128_be(data, &mut off)?,
            read_p128_be(data, &mut off)?,
        ];
        let batch_nonce = read_u64_le(data, &mut off)?;
        let init_sumcheck = decode_affine_rounds(config.fold_0, data, &mut off)?;
        let mut init_high = Vec::with_capacity(config.fold_0);
        for _ in 0..config.fold_0 {
            init_high.push(read_p128_be(data, &mut off)?);
        }

        let root1 = read_bytes32(data, &mut off)?;
        let ood1_nonce = read_u64_le(data, &mut off)?;
        let ood1_ans = read_p128_be(data, &mut off)?;
        let r0_nonce = read_u64_le(data, &mut off)?;
        let q0 = config.queries[0];
        let mut fixed_answers = Vec::with_capacity(q0);
        let mut main_answers = Vec::with_capacity(q0);
        let mut aux_answers = Vec::with_capacity(q0);
        for _ in 0..q0 {
            fixed_answers.push(read_p128_leaf8(data, &mut off)?);
            main_answers.push(read_p128_leaf8(data, &mut off)?);
            aux_answers.push(read_p128_leaf8(data, &mut off)?);
        }
        let fixed_merkle = read_merkle_slice(data, &mut off)?;
        let main_merkle = read_merkle_slice(data, &mut off)?;
        let aux_merkle = read_merkle_slice(data, &mut off)?;

        let (rounds, final_coeffs, final_sumcheck) =
            decode_rest_and_final(config, root1, ood1_nonce, ood1_ans, data, &mut off)?;

        Ok((
            Self {
                root_main,
                root_aux,
                round0: WhirBatch3Round0Proof {
                    ood0_nonce,
                    ood_ans,
                    batch_nonce,
                    init_sumcheck,
                    init_high,
                    nonce: r0_nonce,
                    fixed_answers,
                    main_answers,
                    aux_answers,
                    fixed_merkle,
                    main_merkle,
                    aux_merkle,
                },
                rounds,
                final_coeffs,
                final_sumcheck,
            },
            off,
        ))
    }

    pub fn encoded_len(&self) -> usize {
        64 + self.encoded_body_len()
    }

    pub fn encoded_body_len(&self) -> usize {
        let mut len = 8
            + 3 * 16
            + 8
            + self.round0.init_sumcheck.len() * (4 * 16 + 8)
            + self.round0.init_high.len() * 16
            + 32
            + 8
            + 16
            + 8;
        len += self.round0.fixed_answers.len() * 3 * 8 * 16;
        len += 6
            + (self.round0.fixed_merkle.len()
                + self.round0.main_merkle.len()
                + self.round0.aux_merkle.len())
                * 32;
        let (rest_len, _, _) =
            rest_and_final_encoded_len(&self.rounds, &self.final_coeffs, &self.final_sumcheck);
        len + rest_len
    }

    pub fn breakdown_string(&self) -> String {
        let r0_m = (self.round0.fixed_merkle.len()
            + self.round0.main_merkle.len()
            + self.round0.aux_merkle.len())
            * 32;
        let r0_a = self.round0.fixed_answers.len() * 3 * 8 * 16;
        let (_, rest_m, rest_a) =
            rest_and_final_encoded_len(&self.rounds, &self.final_coeffs, &self.final_sumcheck);
        format!(
            "total={}B (body={}B; R0: m={}B[f={},m={},a={}] a={}B; R1..{}: m={}B a={}B; Fin: {}B)",
            self.encoded_len(),
            self.encoded_body_len(),
            r0_m,
            self.round0.fixed_merkle.len(),
            self.round0.main_merkle.len(),
            self.round0.aux_merkle.len(),
            r0_a,
            self.rounds.len(),
            rest_m,
            rest_a,
            self.final_coeffs.len() * 16 + self.final_sumcheck.len() * 32,
        )
    }
}

fn slice_to_be16(xs: &[P128], out: &mut Vec<u8>) {
    for &x in xs {
        out.extend_from_slice(&x.to_be16());
    }
}

fn slice_to_le16(xs: &[P128], out: &mut Vec<u8>) {
    for &x in xs {
        out.extend_from_slice(&x.to_le16());
    }
}

fn encode_merkle_slice(hashes: &[[u8; 32]], out: &mut Vec<u8>) {
    let n = u16::try_from(hashes.len()).expect("merkle proof exceeds u16::MAX");
    out.extend_from_slice(&n.to_be_bytes());
    for h in hashes {
        out.extend_from_slice(h);
    }
}

fn read_bytes32(data: &[u8], off: &mut usize) -> Result<[u8; 32], &'static str> {
    if *off + 32 > data.len() {
        return Err("unexpected EOF reading bytes32");
    }
    let out: [u8; 32] = data[*off..*off + 32].try_into().unwrap();
    *off += 32;
    Ok(out)
}

fn read_u64_le(data: &[u8], off: &mut usize) -> Result<u64, &'static str> {
    if *off + 8 > data.len() {
        return Err("unexpected EOF reading u64");
    }
    let out = u64::from_le_bytes(data[*off..*off + 8].try_into().unwrap());
    *off += 8;
    Ok(out)
}

fn read_p128_be(data: &[u8], off: &mut usize) -> Result<P128, &'static str> {
    if *off + 16 > data.len() {
        return Err("unexpected EOF reading P128 BE");
    }
    let b: [u8; 16] = data[*off..*off + 16].try_into().unwrap();
    *off += 16;
    P128::from_be16_canonical(&b).ok_or("non-canonical P128 BE scalar")
}

fn read_p128_le(data: &[u8], off: &mut usize) -> Result<P128, &'static str> {
    if *off + 16 > data.len() {
        return Err("unexpected EOF reading P128 LE");
    }
    let b: [u8; 16] = data[*off..*off + 16].try_into().unwrap();
    *off += 16;
    P128::from_le16_canonical(&b).ok_or("non-canonical P128 LE scalar")
}

fn read_p128_leaf8(data: &[u8], off: &mut usize) -> Result<[P128; 8], &'static str> {
    let mut out = [P128::ZERO; 8];
    for slot in &mut out {
        *slot = read_p128_le(data, off)?;
    }
    Ok(out)
}

fn read_p128_leaf16(data: &[u8], off: &mut usize) -> Result<[P128; 16], &'static str> {
    let mut out = [P128::ZERO; 16];
    for slot in &mut out {
        *slot = read_p128_le(data, off)?;
    }
    Ok(out)
}

fn read_merkle_slice(data: &[u8], off: &mut usize) -> Result<Vec<[u8; 32]>, &'static str> {
    if *off + 2 > data.len() {
        return Err("unexpected EOF reading merkle len");
    }
    let n = u16::from_be_bytes(data[*off..*off + 2].try_into().unwrap()) as usize;
    *off += 2;
    if *off + n * 32 > data.len() {
        return Err("unexpected EOF reading merkle hashes");
    }
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(read_bytes32(data, off)?);
    }
    Ok(out)
}

fn parallel_copy_p128(src: &[P128]) -> Vec<P128> {
    let mut out = vec![P128::ZERO; src.len()];
    if src.len() >= 4096 {
        out.par_chunks_mut(2048)
            .zip(src.par_chunks(2048))
            .for_each(|(d, s)| d.copy_from_slice(s));
    } else {
        out.copy_from_slice(src);
    }
    out
}

/// Precompute the Round-0 WHIR commitment for `FIXED` (`len = 1 << config.fixed_vars`).
pub fn build_fixed_vk(p_fixed_evals: &[P128], config: &WhirConfig) -> FixedWhirVk {
    config.validate();
    assert_eq!(p_fixed_evals.len(), 1usize << config.fixed_vars);
    let mut coeffs = parallel_copy_p128(p_fixed_evals);
    evals_to_coeffs_p128(&mut coeffs);
    let tree = KeccakMerkleTree::commit_direct_p128(&coeffs, config.domain0_log, config.fold_0);
    let root = tree.root();
    FixedWhirVk {
        coeffs,
        tree,
        root,
        fixed_vars: config.fixed_vars,
        domain0_log: config.domain0_log,
        fold_0: config.fold_0,
    }
}

/// Commit `MAIN` polynomial `p_main_evals` (`len = 1 << config.num_vars`).
pub fn commit_main(p_main_evals: &[P128], config: &WhirConfig) -> MainCommit {
    config.validate();
    let n = 1usize << config.num_vars;
    assert_eq!(p_main_evals.len(), n);
    let mut coeffs = parallel_copy_p128(p_main_evals);
    evals_to_coeffs_p128(&mut coeffs);
    let tree = KeccakMerkleTree::commit_direct_p128(&coeffs, config.domain0_log, config.fold_0);
    let root = tree.root();
    MainCommit { coeffs, tree, root }
}

/// Commit `AUX` polynomial `p_aux_evals` (`len = 1 << config.aux_vars`, e.g. `2^17`).
pub fn commit_aux(p_aux_evals: &[P128], config: &WhirConfig) -> AuxCommit {
    config.validate();
    assert!(config.aux_vars > 0, "aux_vars must be > 0 for commit_aux");
    assert_eq!(p_aux_evals.len(), 1usize << config.aux_vars);
    let mut coeffs = parallel_copy_p128(p_aux_evals);
    evals_to_coeffs_p128(&mut coeffs);
    let tree = KeccakMerkleTree::commit_direct_p128(&coeffs, config.domain0_log, config.fold_0);
    let root = tree.root();
    AuxCommit { coeffs, tree, root }
}

/// Precompute the Round-0 4-ary WHIR commitment for `FIXED` (Stage-2-for-S3 VK).
pub fn build_fixed4_vk(p_fixed_evals: &[P128], config: &WhirConfig) -> FixedWhir4Vk {
    config.validate();
    assert_eq!(p_fixed_evals.len(), 1usize << config.fixed_vars);
    let mut coeffs = parallel_copy_p128(p_fixed_evals);
    evals_to_coeffs_p128(&mut coeffs);
    let tree = KeccakMerkle4Tree::commit_direct_p128(&coeffs, config.domain0_log, config.fold_0);
    let root = tree.root();
    FixedWhir4Vk {
        coeffs,
        tree,
        root,
        fixed_vars: config.fixed_vars,
        domain0_log: config.domain0_log,
        fold_0: config.fold_0,
    }
}

/// Commit `MAIN` polynomial using [`KeccakMerkle4Tree`].
pub fn commit_main4(p_main_evals: &[P128], config: &WhirConfig) -> Main4Commit {
    config.validate();
    let n = 1usize << config.num_vars;
    assert_eq!(p_main_evals.len(), n);
    let mut coeffs = parallel_copy_p128(p_main_evals);
    evals_to_coeffs_p128(&mut coeffs);
    let tree = KeccakMerkle4Tree::commit_direct_p128(&coeffs, config.domain0_log, config.fold_0);
    let root = tree.root();
    Main4Commit { coeffs, tree, root }
}

/// Commit `AUX` polynomial using [`KeccakMerkle4Tree`].
pub fn commit_aux4(p_aux_evals: &[P128], config: &WhirConfig) -> Aux4Commit {
    config.validate();
    assert!(config.aux_vars > 0, "aux_vars must be > 0 for commit_aux4");
    assert_eq!(p_aux_evals.len(), 1usize << config.aux_vars);
    let mut coeffs = parallel_copy_p128(p_aux_evals);
    evals_to_coeffs_p128(&mut coeffs);
    let tree = KeccakMerkle4Tree::commit_direct_p128(&coeffs, config.domain0_log, config.fold_0);
    let root = tree.root();
    Aux4Commit { coeffs, tree, root }
}

/// Expand univariate `z` to `[z^{2^{n-1}}, ..., z^2, z]` (`MSB-first`).
pub fn expand_from_univariate_msb(z: P128, n: usize) -> Vec<P128> {
    let mut out = vec![P128::ZERO; n];
    let mut cur = z;
    for i in (0..n).rev() {
        out[i] = cur;
        cur = cur.square();
    }
    out
}

/// Evaluate `eq(a, b)` where `a` and `b` have the same coordinate ordering (`MSB-first` or `LSB-first`).
#[inline]
pub fn eq_eval(a: &[P128], b: &[P128]) -> P128 {
    assert_eq!(a.len(), b.len());
    let mut acc = P128::ONE;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xy = x * y;
        acc *= P128::ONE - x - y + xy + xy;
    }
    acc
}

fn eval_coeffs_slice_msb(coeffs: &[P128], pt_msb: &[P128]) -> P128 {
    match pt_msb {
        [] => coeffs[0],
        [x] => coeffs[0] + coeffs[1] * *x,
        [x0, tail @ ..] => {
            let (lo, hi) = coeffs.split_at(coeffs.len() / 2);
            let (v0, v1) = if coeffs.len() > 8192 {
                rayon::join(
                    || eval_coeffs_slice_msb(lo, tail),
                    || eval_coeffs_slice_msb(hi, tail),
                )
            } else {
                (
                    eval_coeffs_slice_msb(lo, tail),
                    eval_coeffs_slice_msb(hi, tail),
                )
            };
            v0 + v1 * *x0
        }
    }
}

/// Evaluate `coeffs` (zero-padded in upper vars if `coeffs.len() < 2^pt_msb.len()`) at `pt_msb` (`MSB-first`).
pub fn eval_coeffs_padded_msb(coeffs: &[P128], pt_msb: &[P128]) -> P128 {
    let k = coeffs.len().trailing_zeros() as usize;
    assert_eq!(1usize << k, coeffs.len());
    assert!(pt_msb.len() >= k);
    let skip = pt_msb.len() - k;
    eval_coeffs_slice_msb(coeffs, &pt_msb[skip..])
}

/// Evaluate hypercube `evals: &[P128]` at `r_lsb: &[P128]` (without mutating `evals`).
pub fn eval_poly_at_lsb(evals: &[P128], r_lsb: &[P128]) -> P128 {
    let n = r_lsb.len();
    assert_eq!(evals.len(), 1usize << n);
    let lo_bits = n.min(11);
    let hi_bits = n - lo_bits;
    let lo_len = 1usize << lo_bits;
    let lo_tbl = eval_eq_table_lsb_small(&r_lsb[..lo_bits], P128::ONE);
    let hi_tbl = eval_eq_table_lsb_small(&r_lsb[lo_bits..], P128::ONE);

    (0..(1usize << hi_bits))
        .into_par_iter()
        .map(|hi| {
            let chunk = &evals[hi * lo_len..(hi + 1) * lo_len];
            let mut acc = P128::ZERO;
            for lo in 0..lo_len {
                acc += lo_tbl[lo] * chunk[lo];
            }
            acc * hi_tbl[hi]
        })
        .reduce(|| P128::ZERO, |a, b| a + b)
}

#[inline]
pub fn eval_leaf_msb(answers: &[P128], pt_msb: &[P128]) -> P128 {
    eval_coeffs_slice_msb(answers, pt_msb)
}

fn eval_eq_table_lsb_small(pt_lsb: &[P128], scale: P128) -> Vec<P128> {
    let mut table = vec![scale];
    for &r in pt_lsb {
        let cur_len = table.len();
        let mut next = vec![P128::ZERO; cur_len * 2];
        for i in 0..cur_len {
            let v = table[i];
            let vr = v * r;
            next[i] = v - vr;
            next[cur_len + i] = vr;
        }
        table = next;
    }
    table
}

fn eval_monomial_table_lsb_small(pt_lsb: &[P128], scale: P128) -> Vec<P128> {
    let mut table = vec![scale];
    for &r in pt_lsb {
        let cur_len = table.len();
        let mut next = vec![P128::ZERO; cur_len * 2];
        for i in 0..cur_len {
            let v = table[i];
            next[i] = v;
            next[cur_len + i] = v * r;
        }
        table = next;
    }
    table
}

fn build_combined_monomial_msb(pt0_msb: &[P128], s0: P128, pt1_msb: &[P128], s1: P128) -> Vec<P128> {
    let n = pt0_msb.len();
    assert_eq!(n, pt1_msb.len());
    let lo_bits = n.min(11);
    let lo_len = 1usize << lo_bits;

    let pt0_lsb: Vec<P128> = pt0_msb.iter().copied().rev().collect();
    let pt1_lsb: Vec<P128> = pt1_msb.iter().copied().rev().collect();
    let lo0 = eval_monomial_table_lsb_small(&pt0_lsb[..lo_bits], P128::ONE);
    let hi0 = eval_monomial_table_lsb_small(&pt0_lsb[lo_bits..], s0);
    let lo1 = eval_monomial_table_lsb_small(&pt1_lsb[..lo_bits], P128::ONE);
    let hi1 = eval_monomial_table_lsb_small(&pt1_lsb[lo_bits..], s1);

    let mut out = vec![P128::ZERO; 1usize << n];
    out.par_chunks_exact_mut(lo_len)
        .enumerate()
        .for_each(|(hi, dst)| {
            let h0 = hi0[hi];
            let h1 = hi1[hi];
            for lo in 0..lo_len {
                dst[lo] = h0 * lo0[lo] + h1 * lo1[lo];
            }
        });
    out
}

fn add_stir_monomials_msb(cur_u: &mut [P128], pts_msb: &[Vec<P128>], weights: &[P128]) {
    let n = cur_u.len().trailing_zeros() as usize;
    assert_eq!(1usize << n, cur_u.len());
    if pts_msb.is_empty() {
        return;
    }
    let lo_bits = n.min(11);
    let lo_len = 1usize << lo_bits;

    let tables: Vec<(Vec<P128>, Vec<P128>)> = pts_msb
        .iter()
        .zip(weights.iter())
        .map(|(pt_msb, &wt)| {
            assert_eq!(pt_msb.len(), n);
            let pt_lsb: Vec<P128> = pt_msb.iter().copied().rev().collect();
            let lo = eval_monomial_table_lsb_small(&pt_lsb[..lo_bits], P128::ONE);
            let hi = eval_monomial_table_lsb_small(&pt_lsb[lo_bits..], wt);
            (lo, hi)
        })
        .collect();

    cur_u
        .par_chunks_exact_mut(lo_len)
        .enumerate()
        .for_each(|(hi, dst)| {
            for (lo_tbl, hi_tbl) in &tables {
                let h = hi_tbl[hi];
                for lo in 0..lo_len {
                    dst[lo] += h * lo_tbl[lo];
                }
            }
        });
}

fn combine_coeffs_3(
    fixed_coeffs: &[P128],
    main_coeffs: &[P128],
    aux_coeffs: &[P128],
    lam1: P128,
    lam2: P128,
) -> Vec<P128> {
    let n = main_coeffs.len();
    let f_len = fixed_coeffs.len();
    let a_len = aux_coeffs.len();
    let mut out = vec![P128::ZERO; n];
    out.par_chunks_mut(2048)
        .enumerate()
        .for_each(|(ci, dst)| {
            let base = ci * 2048;
            for j in 0..dst.len() {
                let i = base + j;
                let mut v = lam1 * main_coeffs[i];
                if i < f_len {
                    v += fixed_coeffs[i];
                }
                if i < a_len {
                    v += lam2 * aux_coeffs[i];
                }
                dst[j] = v;
            }
        });
    out
}

#[inline]
pub fn eval_poly_horner(coeffs: &[P128], z: P128) -> P128 {
    let mut acc = P128::ZERO;
    for &c in coeffs.iter().rev() {
        acc = acc * z + c;
    }
    acc
}

/// Evaluate one `[CWYZ26]` affine-combiner fold round update:
/// `t_a = target - 2*t0 - t_a2`,
/// `next_target = t0 + alpha*(t_a + alpha*t_a2) + beta*(t_b + alpha*t_ab)`.
#[inline]
pub fn verify_affine_fold_step(coeffs: &[P128; 4], target: P128, alpha: P128, beta: P128) -> P128 {
    let [t0, t_a2, t_b, t_ab] = *coeffs;
    let t_a = target - t0 - t0 - t_a2;
    t0 + alpha * (t_a + alpha * t_a2) + beta * (t_b + alpha * t_ab)
}

/// Fold a query leaf (`len = 8` or `16`) using `[CWYZ26]` affine challenges `alpha_j + beta_j * z`,
/// then subtract `z^(2^mu) * eval_poly_horner(high, z)` to recover `f_low(z)`.
#[inline]
pub fn fold_leaf_affine(
    leaf: &[P128],
    z: P128,
    fold_ab_lsb: &[(P128, P128)],
    high: &[P128],
    mu: usize,
) -> P128 {
    let mut buf = [P128::ZERO; 16];
    let mut len = leaf.len();
    assert!(len <= 16 && len == (1usize << fold_ab_lsb.len()));
    buf[..len].copy_from_slice(leaf);
    for &(alpha, beta) in fold_ab_lsb {
        let comb = alpha + beta * z;
        let half = len / 2;
        for m in 0..half {
            buf[m] = buf[2 * m] + comb * buf[2 * m + 1];
        }
        len = half;
    }
    let mut z_pow = z;
    for _ in 0..mu {
        z_pow = z_pow.square();
    }
    buf[0] - z_pow * eval_poly_horner(high, z)
}

fn powers_from(r: P128, len: usize) -> Vec<P128> {
    let mut out = Vec::with_capacity(len);
    let mut cur = P128::ONE;
    for _ in 0..len {
        out.push(cur);
        cur *= r;
    }
    out
}

const INV_TWO: P128 = P128::inv_two_pow(1);

#[inline]
pub fn verify_sumcheck_step(sent: &[P128; 2], target: P128, r: P128) -> P128 {
    let g0 = sent[0];
    let g2 = sent[1];
    let g1 = target - g0;
    let c2 = (g2 + g0 - g1 - g1) * INV_TWO;
    let c1 = g1 - g0 - c2;
    g0 + r * (c1 + r * c2)
}

/// Run `k` `[CWYZ26]` affine-combiner fold rounds directly in coefficient basis.
/// Returns `(fold_rounds, ab_lsb, next_coeffs_low, high_k, next_u_low, next_target)`.
fn run_affine_fold_rounds_with(
    cur_coeffs: Vec<P128>,
    cur_u: Vec<P128>,
    k: usize,
    mut target: P128,
    mut step_challenge: impl FnMut(&[P128; 4]) -> (u64, P128, P128),
) -> (
    Vec<AffineFoldRound>,
    Vec<(P128, P128)>,
    Vec<P128>,
    Vec<P128>,
    Vec<P128>,
    P128,
) {
    let n_len = cur_coeffs.len();
    assert_eq!(n_len, cur_u.len());
    let m_init = 1usize << k;
    let l_len = n_len / m_init;
    assert_eq!(l_len * m_init, n_len);

    // Deinterleave `cur_coeffs[m + m_init * i]` and `cur_u[m + m_init * i]` into lane buffers.
    let mut lanes: Vec<Vec<P128>> = (0..m_init)
        .into_par_iter()
        .map(|m| {
            let mut v = Vec::with_capacity(l_len + k);
            for i in 0..l_len {
                v.push(cur_coeffs[m + m_init * i]);
            }
            v
        })
        .collect();
    let mut u_lanes: Vec<Vec<P128>> = (0..m_init)
        .into_par_iter()
        .map(|m| {
            let mut v = Vec::with_capacity(l_len);
            for i in 0..l_len {
                v.push(cur_u[m + m_init * i]);
            }
            v
        })
        .collect();
    drop(cur_coeffs);
    drop(cur_u);

    let mut rounds = Vec::with_capacity(k);
    let mut ab_lsb = Vec::with_capacity(k);
    let mut cur_m = m_init;

    for _ in 0..k {
        let pairs = cur_m / 2;
        let (t0, t_a2, t_b, t_ab) = (0..pairs)
            .into_par_iter()
            .map(|p| {
                let ce = &lanes[2 * p];
                let co = &lanes[2 * p + 1];
                let u0 = &u_lanes[2 * p];
                let u1 = &u_lanes[2 * p + 1];
                if l_len >= 4096 {
                    let chunk = 2048;
                    (0..l_len)
                        .into_par_iter()
                        .step_by(chunk)
                        .map(|start| {
                            let end = (start + chunk).min(l_len);
                            let mut lt0 = P128::ZERO;
                            let mut lta2 = P128::ZERO;
                            let mut ltb = P128::ZERO;
                            let mut ltab = P128::ZERO;
                            for i in start..end {
                                let a = u0[i] - u1[i];
                                let b = u1[i] + u1[i] - u0[i];
                                lt0 += a * ce[i];
                                lta2 += b * co[i];
                                if i > 0 {
                                    let cp = co[i - 1];
                                    ltb += a * cp;
                                    ltab += b * cp;
                                }
                            }
                            (lt0, lta2, ltb, ltab)
                        })
                        .reduce(
                            || (P128::ZERO, P128::ZERO, P128::ZERO, P128::ZERO),
                            |x, y| (x.0 + y.0, x.1 + y.1, x.2 + y.2, x.3 + y.3),
                        )
                } else {
                    let mut lt0 = P128::ZERO;
                    let mut lta2 = P128::ZERO;
                    let mut ltb = P128::ZERO;
                    let mut ltab = P128::ZERO;
                    for i in 0..l_len {
                        let a = u0[i] - u1[i];
                        let b = u1[i] + u1[i] - u0[i];
                        lt0 += a * ce[i];
                        lta2 += b * co[i];
                        if i > 0 {
                            let cp = co[i - 1];
                            ltb += a * cp;
                            ltab += b * cp;
                        }
                    }
                    (lt0, lta2, ltb, ltab)
                }
            })
            .reduce(
                || (P128::ZERO, P128::ZERO, P128::ZERO, P128::ZERO),
                |x, y| (x.0 + y.0, x.1 + y.1, x.2 + y.2, x.3 + y.3),
            );

        let coeffs = [t0, t_a2, t_b, t_ab];
        let (nonce, alpha, beta) = step_challenge(&coeffs);
        target = verify_affine_fold_step(&coeffs, target, alpha, beta);
        rounds.push(AffineFoldRound { coeffs, nonce });
        ab_lsb.push((alpha, beta));

        let next_lane_len = lanes[0].len() + 1;
        let next_lanes: Vec<Vec<P128>> = (0..pairs)
            .into_par_iter()
            .map(|p| {
                let ce = &lanes[2 * p];
                let co = &lanes[2 * p + 1];
                let mut nxt = vec![P128::ZERO; next_lane_len];
                if next_lane_len >= 4096 {
                    nxt.par_chunks_mut(2048)
                        .enumerate()
                        .for_each(|(ci, dst)| {
                            let base = ci * 2048;
                            for j in 0..dst.len() {
                                let i = base + j;
                                let mut v = if i < ce.len() {
                                    ce[i] + alpha * co[i]
                                } else {
                                    P128::ZERO
                                };
                                if i > 0 {
                                    v += beta * co[i - 1];
                                }
                                dst[j] = v;
                            }
                        });
                } else {
                    for i in 0..next_lane_len {
                        let mut v = if i < ce.len() {
                            ce[i] + alpha * co[i]
                        } else {
                            P128::ZERO
                        };
                        if i > 0 {
                            v += beta * co[i - 1];
                        }
                        nxt[i] = v;
                    }
                }
                nxt
            })
            .collect();
        let next_u_lanes: Vec<Vec<P128>> = (0..pairs)
            .into_par_iter()
            .map(|p| {
                let u0 = &u_lanes[2 * p];
                let u1 = &u_lanes[2 * p + 1];
                let mut nu = vec![P128::ZERO; l_len];
                if l_len >= 4096 {
                    nu.par_chunks_mut(2048)
                        .enumerate()
                        .for_each(|(ci, dst)| {
                            let base = ci * 2048;
                            for j in 0..dst.len() {
                                let i = base + j;
                                let a = u0[i] - u1[i];
                                let b = u1[i] + u1[i] - u0[i];
                                dst[j] = a + alpha * b;
                            }
                        });
                } else {
                    for i in 0..l_len {
                        let a = u0[i] - u1[i];
                        let b = u1[i] + u1[i] - u0[i];
                        nu[i] = a + alpha * b;
                    }
                }
                nu
            })
            .collect();
        lanes = next_lanes;
        u_lanes = next_u_lanes;
        cur_m = pairs;
    }

    let mut f_full = lanes.pop().unwrap();
    let high = f_full.split_off(l_len);
    debug_assert_eq!(high.len(), k);
    let next_u = u_lanes.pop().unwrap();
    (rounds, ab_lsb, f_full, high, next_u, target)
}

/// Run `k` tail degree-2 sumcheck rounds directly in coefficient basis `(cur_coeffs, cur_u)`.
/// Wire format matches standard `[g(0), g(2)]` sumcheck steps.
fn run_tail_sumcheck_rounds_with(
    cur_coeffs: &mut [P128],
    cur_u: &mut [P128],
    k: usize,
    mut target: P128,
    mut step_challenge: impl FnMut(&[P128; 2]) -> P128,
) -> (Vec<[P128; 2]>, Vec<P128>, P128) {
    let mut polys = Vec::with_capacity(k);
    let mut r_lsb = Vec::with_capacity(k);
    let mut half = cur_coeffs.len() / 2;
    for _ in 0..k {
        let mut t0 = P128::ZERO;
        let mut t_a2 = P128::ZERO;
        for i in 0..half {
            let ce = cur_coeffs[2 * i];
            let co = cur_coeffs[2 * i + 1];
            let u0 = cur_u[2 * i];
            let u1 = cur_u[2 * i + 1];
            let a = u0 - u1;
            let b = u1 + u1 - u0;
            t0 += a * ce;
            t_a2 += b * co;
        }
        let t_a = target - t0 - t0 - t_a2;
        let g0 = t0;
        let g2 = t0 + t_a + t_a + t_a2 + t_a2 + t_a2 + t_a2;
        let sent = [g0, g2];
        let r = step_challenge(&sent);
        target = verify_sumcheck_step(&sent, target, r);
        polys.push(sent);
        r_lsb.push(r);

        for i in 0..half {
            let ce = cur_coeffs[2 * i];
            let co = cur_coeffs[2 * i + 1];
            cur_coeffs[i] = ce + r * co;
            let u0 = cur_u[2 * i];
            let u1 = cur_u[2 * i + 1];
            let a = u0 - u1;
            let b = u1 + u1 - u0;
            cur_u[i] = a + r * b;
        }
        half /= 2;
    }
    r_lsb.reverse();
    (polys, r_lsb, target)
}

#[derive(Clone, Debug, Default)]
pub struct WhirProfile {
    pub ood_and_setup_secs: f64,
    pub whir_commit_secs: f64,
    pub sumcheck_secs: f64,
    pub pow_secs: f64,
    pub query_eval_and_merkle_secs: f64,
}

fn to_arr8(rows: Vec<Vec<P128>>) -> Vec<[P128; 8]> {
    rows.into_iter()
        .map(|r| r.try_into().expect("leaf len 8"))
        .collect()
}

fn prove_whir_rest_and_final(
    config: &WhirConfig,
    mut cur_coeffs: Vec<P128>,
    mut cur_u: Vec<P128>,
    mut cur_vars: usize,
    mut cur_target: P128,
    mut domain_log: usize,
    mut cur_tree: KeccakMerkleTree,
    mut cur_root: [u8; 32],
    mut cur_ood_nonce: u64,
    mut cur_ood_ans: P128,
    mut prev_stir_pts: Vec<Vec<P128>>,
    mut prev_stir_vals: Vec<P128>,
    mut next_comb_r: P128,
    tr: &mut Transcript,
    mut profile: Option<&mut WhirProfile>,
) -> (Vec<WhirBatchRestRoundProof>, Vec<P128>, Vec<[P128; 2]>) {
    use std::time::Instant;
    let mut rounds = Vec::with_capacity(config.rest_rounds);
    let mut final_coeffs = vec![P128::ZERO; config.final_coeffs_len()];

    for round_i in 0..config.rest_rounds {
        let t_sc = Instant::now();
        let comb_r = powers_from(next_comb_r, 1 + prev_stir_pts.len());
        let weights: Vec<P128> = comb_r[1..].to_vec();
        for (&wt, &val) in weights.iter().zip(prev_stir_vals.iter()) {
            cur_target += wt * val;
        }
        add_stir_monomials_msb(&mut cur_u, &prev_stir_pts, &weights);

        let (sumcheck, ab_lsb, next_coeffs, high, next_u, next_target) =
            run_affine_fold_rounds_with(
                cur_coeffs.clone(),
                cur_u,
                config.fold_rest,
                cur_target,
                |coeffs| {
                    tr.absorb_scalars(coeffs);
                    let nonce = tr.prove_pow(config.fold_grind_bits);
                    let alpha = tr.squeeze_scalar();
                    let beta = tr.squeeze_scalar();
                    (nonce, alpha, beta)
                },
            );
        cur_u = next_u;
        cur_target = next_target;
        cur_vars -= config.fold_rest;
        if let Some(p) = profile.as_deref_mut() {
            p.sumcheck_secs += t_sc.elapsed().as_secs_f64();
        }

        let t_c = Instant::now();
        tr.absorb_scalars(&high);

        let next_state = if round_i + 1 < config.rest_rounds {
            let next_dom_log = domain_log - config.domain_reductions[round_i + 1];
            let next_tree = KeccakMerkleTree::commit_direct_p128(
                &next_coeffs,
                next_dom_log,
                config.fold_rest,
            );
            let next_root = next_tree.root();
            tr.absorb_bytes32(&next_root);
            let next_ood_nonce = tr.prove_pow(config.ood_grind_bits);
            let next_ood = tr.squeeze_scalar();
            let next_ood_pt = expand_from_univariate_msb(next_ood, cur_vars);
            let next_ood_ans = eval_coeffs_padded_msb(&next_coeffs, &next_ood_pt);
            tr.absorb_scalars(&[next_ood_ans]);
            Some((
                next_dom_log,
                next_tree,
                next_root,
                next_ood_nonce,
                next_ood_pt,
                next_ood_ans,
            ))
        } else {
            assert_eq!(cur_vars, config.final_vars);
            final_coeffs.copy_from_slice(&next_coeffs[..config.final_coeffs_len()]);
            tr.absorb_scalars(&final_coeffs);
            None
        };
        if let Some(p) = profile.as_deref_mut() {
            p.whir_commit_secs += t_c.elapsed().as_secs_f64();
        }

        let t_pow = Instant::now();
        let nonce = tr.prove_pow(config.pow_bits[round_i + 1]);
        if let Some(p) = profile.as_deref_mut() {
            p.pow_secs += t_pow.elapsed().as_secs_f64();
        }
        let d_cur = domain_log - config.fold_rest;
        let q_idx = tr.squeeze_query_indices(config.queries[round_i + 1], 1usize << d_cur);
        if round_i + 1 < config.rest_rounds {
            next_comb_r = tr.squeeze_scalar();
        }
        let t_q = Instant::now();
        let answers_raw =
            eval_whir_leaves_at_queries_p128(&cur_coeffs, domain_log, config.fold_rest, &q_idx);
        let answers: Vec<[P128; 16]> = answers_raw
            .into_iter()
            .map(|r| r.try_into().expect("leaf len 16"))
            .collect();
        let merkle = cur_tree.prove_multi(&q_idx);
        if let Some(p) = profile.as_deref_mut() {
            p.query_eval_and_merkle_secs += t_q.elapsed().as_secs_f64();
        }

        let exp_gen = P128::root_of_unity(d_cur);
        if let Some((
            next_dom_log,
            next_tree,
            next_root,
            next_ood_nonce,
            next_ood_pt,
            next_ood_ans,
        )) = next_state
        {
            prev_stir_pts = Vec::with_capacity(1 + q_idx.len());
            prev_stir_vals = Vec::with_capacity(1 + q_idx.len());
            prev_stir_pts.push(next_ood_pt);
            prev_stir_vals.push(next_ood_ans);
            for (qi, &q) in q_idx.iter().enumerate() {
                let z = exp_gen.pow_u64(q as u64);
                prev_stir_vals.push(fold_leaf_affine(&answers[qi], z, &ab_lsb, &high, cur_vars));
                prev_stir_pts.push(expand_from_univariate_msb(z, cur_vars));
            }
            rounds.push(WhirBatchRestRoundProof {
                root: cur_root,
                ood_nonce: cur_ood_nonce,
                ood_ans: cur_ood_ans,
                nonce,
                answers,
                merkle,
                sumcheck,
                high,
            });
            domain_log = next_dom_log;
            cur_coeffs = next_coeffs;
            cur_tree = next_tree;
            cur_root = next_root;
            cur_ood_nonce = next_ood_nonce;
            cur_ood_ans = next_ood_ans;
        } else {
            for (qi, &q) in q_idx.iter().enumerate() {
                let z = exp_gen.pow_u64(q as u64);
                let lhs = fold_leaf_affine(&answers[qi], z, &ab_lsb, &high, cur_vars);
                let rhs = eval_poly_horner(&final_coeffs, z);
                assert_eq!(lhs, rhs, "final round leaf consistency mismatch");
            }
            rounds.push(WhirBatchRestRoundProof {
                root: cur_root,
                ood_nonce: cur_ood_nonce,
                ood_ans: cur_ood_ans,
                nonce,
                answers,
                merkle,
                sumcheck,
                high,
            });
            cur_coeffs = next_coeffs;
        }
    }

    let t_sc = Instant::now();
    let (final_sumcheck, final_fold_msb, final_target) =
        run_tail_sumcheck_rounds_with(&mut cur_coeffs, &mut cur_u, config.final_vars, cur_target, |sent| {
            tr.absorb_scalars(sent);
            tr.squeeze_scalar()
        });
    assert_eq!(
        final_target,
        cur_u[0] * eval_coeffs_padded_msb(&final_coeffs, &final_fold_msb),
        "WHIR final sumcheck identity mismatch"
    );
    if let Some(p) = profile.as_deref_mut() {
        p.sumcheck_secs += t_sc.elapsed().as_secs_f64();
    }

    (rounds, final_coeffs, final_sumcheck)
}

fn verify_whir_rest_and_final(
    config: &WhirConfig,
    rounds: &[WhirBatchRestRoundProof],
    final_coeffs: &[P128],
    final_sumcheck: &[[P128; 2]],
    mut cur_vars: usize,
    mut domain_log: usize,
    mut cur_target: P128,
    mut all_claims: Vec<(usize, Vec<P128>, P128)>,
    mut fold_chunks_msb: Vec<Vec<P128>>,
    mut prev_stir_pts: Vec<Vec<P128>>,
    mut prev_stir_vals: Vec<P128>,
    mut next_comb_r: P128,
    tr: &mut Transcript,
) -> Result<(), &'static str> {
    for round_i in 0..config.rest_rounds {
        let rp = &rounds[round_i];
        if rp.sumcheck.len() != config.fold_rest || rp.high.len() != config.fold_rest {
            return Err("invalid rest affine sumcheck/high len");
        }
        let comb_r = powers_from(next_comb_r, 1 + prev_stir_pts.len());
        for (idx_p, (pt, &val)) in prev_stir_pts.iter().zip(prev_stir_vals.iter()).enumerate() {
            let wt = comb_r[1 + idx_p];
            cur_target += wt * val;
            all_claims.push((cur_vars, pt.clone(), wt));
        }

        let mut ab_lsb = Vec::with_capacity(config.fold_rest);
        let mut r_fold_lsb = Vec::with_capacity(config.fold_rest);
        for fr in &rp.sumcheck {
            tr.absorb_scalars(&fr.coeffs);
            if !tr.verify_pow(fr.nonce, config.fold_grind_bits) {
                return Err("rest affine fold PoW failed");
            }
            let alpha = tr.squeeze_scalar();
            let beta = tr.squeeze_scalar();
            cur_target = verify_affine_fold_step(&fr.coeffs, cur_target, alpha, beta);
            ab_lsb.push((alpha, beta));
            r_fold_lsb.push(alpha);
        }
        let fold_msb: Vec<P128> = r_fold_lsb.into_iter().rev().collect();
        fold_chunks_msb.push(fold_msb);
        cur_vars -= config.fold_rest;

        tr.absorb_scalars(&rp.high);

        let next_ood_info = if round_i + 1 < config.rest_rounds {
            let next_rp = &rounds[round_i + 1];
            tr.absorb_bytes32(&next_rp.root);
            if !tr.verify_pow(next_rp.ood_nonce, config.ood_grind_bits) {
                return Err("rest OOD PoW failed");
            }
            let next_ood = tr.squeeze_scalar();
            let next_ood_pt = expand_from_univariate_msb(next_ood, cur_vars);
            tr.absorb_scalars(&[next_rp.ood_ans]);
            Some((next_ood_pt, next_rp.ood_ans))
        } else {
            tr.absorb_scalars(final_coeffs);
            None
        };

        if !tr.verify_pow(rp.nonce, config.pow_bits[round_i + 1]) {
            return Err("round PoW failed");
        }
        let d_cur = domain_log - config.fold_rest;
        let q_idx = tr.squeeze_query_indices(config.queries[round_i + 1], 1usize << d_cur);
        if round_i + 1 < config.rest_rounds {
            next_comb_r = tr.squeeze_scalar();
        }
        if rp.answers.len() != q_idx.len() {
            return Err("round answer len mismatch");
        }
        let leaf_hashes: Vec<[u8; 32]> = rp.answers.iter().map(|a| hash_leaf_p128(a)).collect();
        if !KeccakMerkleTree::verify_multi(rp.root, d_cur, &q_idx, &leaf_hashes, &rp.merkle) {
            return Err("round merkle verify failed");
        }

        let exp_gen = P128::root_of_unity(d_cur);
        if let Some((next_ood_pt, next_ood_ans)) = next_ood_info {
            prev_stir_pts = Vec::with_capacity(1 + q_idx.len());
            prev_stir_vals = Vec::with_capacity(1 + q_idx.len());
            prev_stir_pts.push(next_ood_pt);
            prev_stir_vals.push(next_ood_ans);
            for (qi, &q) in q_idx.iter().enumerate() {
                let z = exp_gen.pow_u64(q as u64);
                prev_stir_vals.push(fold_leaf_affine(
                    &rp.answers[qi],
                    z,
                    &ab_lsb,
                    &rp.high,
                    cur_vars,
                ));
                prev_stir_pts.push(expand_from_univariate_msb(z, cur_vars));
            }
            domain_log -= config.domain_reductions[round_i + 1];
        } else {
            for (qi, &q) in q_idx.iter().enumerate() {
                let z = exp_gen.pow_u64(q as u64);
                let lhs = fold_leaf_affine(&rp.answers[qi], z, &ab_lsb, &rp.high, cur_vars);
                let rhs = eval_poly_horner(final_coeffs, z);
                if lhs != rhs {
                    return Err("final round leaf consistency mismatch");
                }
            }
        }
    }

    let mut r_final_lsb = Vec::with_capacity(config.final_vars);
    for sent in final_sumcheck {
        tr.absorb_scalars(sent);
        let r = tr.squeeze_scalar();
        cur_target = verify_sumcheck_step(sent, cur_target, r);
        r_final_lsb.push(r);
    }
    let r_final_msb: Vec<P128> = r_final_lsb.into_iter().rev().collect();
    fold_chunks_msb.push(r_final_msb.clone());

    let mut r_all_msb = Vec::with_capacity(config.num_vars);
    for chunk in fold_chunks_msb.iter().rev() {
        r_all_msb.extend_from_slice(chunk);
    }
    if r_all_msb.len() != config.num_vars {
        return Err("r_all_msb length mismatch");
    }

    let mut eq_w_val = P128::ZERO;
    for (vars_k, pt_msb, wt) in &all_claims {
        eq_w_val += *wt * eq_eval(pt_msb, &r_all_msb[0..*vars_k]);
    }
    let expected = eq_w_val * eval_coeffs_padded_msb(final_coeffs, &r_final_msb);
    if cur_target != expected {
        return Err("WHIR final identity mismatch");
    }

    Ok(())
}

/// Prove Stage-3 3-poly WHIR opening (`polys = [p_fixed, p_main, p_aux]`,
/// `eval_sums = [eval_fixed, eval_main, eval_aux]`) assuming `main_commit` & `aux_commit` are already built.
pub fn prove_whir_batch3_with_commits(
    config: &WhirConfig,
    fixed_vk: &FixedWhirVk,
    polys: [&[P128]; 3],
    main_commit: MainCommit,
    aux_commit: AuxCommit,
    r_eval_lsb: &[P128],
    eval_sums: [P128; 3],
    tr: &mut Transcript,
) -> WhirBatch3Proof {
    prove_whir_batch3_with_commits_profiled(
        config,
        fixed_vk,
        polys,
        main_commit,
        aux_commit,
        r_eval_lsb,
        eval_sums,
        tr,
        None,
    )
}

/// Profiled variant of `prove_whir_batch3_with_commits`.
pub fn prove_whir_batch3_with_commits_profiled(
    config: &WhirConfig,
    fixed_vk: &FixedWhirVk,
    polys: [&[P128]; 3],
    main_commit: MainCommit,
    aux_commit: AuxCommit,
    r_eval_lsb: &[P128],
    eval_sums: [P128; 3],
    tr: &mut Transcript,
    mut profile: Option<&mut WhirProfile>,
) -> WhirBatch3Proof {
    use std::time::Instant;
    let t_setup = Instant::now();
    config.validate();
    assert!(config.aux_vars > 0, "aux_vars must be > 0 for 3-poly WHIR");
    let n = 1usize << config.num_vars;
    let fixed_len = 1usize << config.fixed_vars;
    let aux_len = 1usize << config.aux_vars;
    assert!(polys[0].len() == fixed_len || polys[0].len() == n);
    assert_eq!(polys[1].len(), n);
    assert!(polys[2].len() == aux_len || polys[2].len() == n);
    assert_eq!(r_eval_lsb.len(), config.num_vars);
    assert_eq!(fixed_vk.domain0_log, config.domain0_log);
    assert_eq!(fixed_vk.fold_0, config.fold_0);

    let ood0_nonce = tr.prove_pow(config.ood_grind_bits);
    let ood_0 = tr.squeeze_scalar();
    let ood_0_pt_msb = expand_from_univariate_msb(ood_0, config.num_vars);
    let ood_ans = [
        eval_coeffs_padded_msb(&fixed_vk.coeffs, &ood_0_pt_msb),
        eval_coeffs_padded_msb(&main_commit.coeffs, &ood_0_pt_msb),
        eval_coeffs_padded_msb(&aux_commit.coeffs, &ood_0_pt_msb),
    ];
    tr.absorb_scalars(&ood_ans);

    let batch_nonce = tr.prove_pow(config.batch_grind_bits);
    let lam1 = tr.squeeze_scalar();
    let lam2 = lam1.square();
    let comb_0 = tr.squeeze_scalar();
    let r_whir_msb: Vec<P128> = r_eval_lsb.iter().copied().rev().collect();

    let comb_vals = |v: [P128; 3]| v[0] + lam1 * v[1] + lam2 * v[2];
    let init_target = comb_vals(ood_ans) + comb_0 * comb_vals(eval_sums);

    let cur_coeffs_0 = combine_coeffs_3(
        &fixed_vk.coeffs,
        &main_commit.coeffs,
        &aux_commit.coeffs,
        lam1,
        lam2,
    );
    let cur_u_0 = build_combined_monomial_msb(&ood_0_pt_msb, P128::ONE, &r_whir_msb, comb_0);
    if let Some(p) = profile.as_deref_mut() {
        p.ood_and_setup_secs += t_setup.elapsed().as_secs_f64();
    }

    let t_sc = Instant::now();
    let (init_sumcheck, ab_0_lsb, cur_coeffs, init_high, cur_u, cur_target) =
        run_affine_fold_rounds_with(cur_coeffs_0, cur_u_0, config.fold_0, init_target, |coeffs| {
            tr.absorb_scalars(coeffs);
            let nonce = tr.prove_pow(config.fold_grind_bits);
            let alpha = tr.squeeze_scalar();
            let beta = tr.squeeze_scalar();
            (nonce, alpha, beta)
        });
    if let Some(p) = profile.as_deref_mut() {
        p.sumcheck_secs += t_sc.elapsed().as_secs_f64();
    }

    let cur_vars = config.num_vars - config.fold_0;
    let domain_log = config.domain0_log - config.domain_reductions[0];

    let t_c = Instant::now();
    tr.absorb_scalars(&init_high);
    let cur_tree = KeccakMerkleTree::commit_direct_p128(&cur_coeffs, domain_log, config.fold_rest);
    let cur_root = cur_tree.root();
    tr.absorb_bytes32(&cur_root);
    let cur_ood_nonce = tr.prove_pow(config.ood_grind_bits);
    let cur_ood = tr.squeeze_scalar();
    let cur_ood_pt = expand_from_univariate_msb(cur_ood, cur_vars);
    let cur_ood_ans = eval_coeffs_padded_msb(&cur_coeffs, &cur_ood_pt);
    tr.absorb_scalars(&[cur_ood_ans]);
    if let Some(p) = profile.as_deref_mut() {
        p.whir_commit_secs += t_c.elapsed().as_secs_f64();
    }

    let t_pow = Instant::now();
    let r0_nonce = tr.prove_pow(config.pow_bits[0]);
    if let Some(p) = profile.as_deref_mut() {
        p.pow_secs += t_pow.elapsed().as_secs_f64();
    }
    let d0 = config.domain0_log - config.fold_0;
    let q0_idx = tr.squeeze_query_indices(config.queries[0], 1usize << d0);
    let next_comb_r = tr.squeeze_scalar();

    let t_q = Instant::now();
    let fixed_raw = eval_whir_leaves_at_queries_p128(
        &fixed_vk.coeffs,
        config.domain0_log,
        config.fold_0,
        &q0_idx,
    );
    let main_raw = eval_whir_leaves_at_queries_p128(
        &main_commit.coeffs,
        config.domain0_log,
        config.fold_0,
        &q0_idx,
    );
    let aux_raw = eval_whir_leaves_at_queries_p128(
        &aux_commit.coeffs,
        config.domain0_log,
        config.fold_0,
        &q0_idx,
    );
    let fixed_merkle = fixed_vk.tree.prove_multi(&q0_idx);
    let main_merkle = main_commit.tree.prove_multi(&q0_idx);
    let aux_merkle = aux_commit.tree.prove_multi(&q0_idx);
    if let Some(p) = profile.as_deref_mut() {
        p.query_eval_and_merkle_secs += t_q.elapsed().as_secs_f64();
    }

    let root_main = main_commit.root;
    let root_aux = aux_commit.root;
    drop(main_commit);
    drop(aux_commit);

    let fixed_answers = to_arr8(fixed_raw);
    let main_answers = to_arr8(main_raw);
    let aux_answers = to_arr8(aux_raw);

    let exp_gen0 = P128::root_of_unity(d0);
    let mut prev_stir_pts: Vec<Vec<P128>> = Vec::with_capacity(1 + q0_idx.len());
    let mut prev_stir_vals: Vec<P128> = Vec::with_capacity(1 + q0_idx.len());
    prev_stir_pts.push(cur_ood_pt);
    prev_stir_vals.push(cur_ood_ans);
    for (qi, &q) in q0_idx.iter().enumerate() {
        let mut leaf_comb = [P128::ZERO; 8];
        for j in 0..8 {
            leaf_comb[j] = fixed_answers[qi][j]
                + lam1 * main_answers[qi][j]
                + lam2 * aux_answers[qi][j];
        }
        let z = exp_gen0.pow_u64(q as u64);
        prev_stir_vals.push(fold_leaf_affine(
            &leaf_comb,
            z,
            &ab_0_lsb,
            &init_high,
            cur_vars,
        ));
        prev_stir_pts.push(expand_from_univariate_msb(z, cur_vars));
    }

    let round0 = WhirBatch3Round0Proof {
        ood0_nonce,
        ood_ans,
        batch_nonce,
        init_sumcheck,
        init_high,
        nonce: r0_nonce,
        fixed_answers,
        main_answers,
        aux_answers,
        fixed_merkle,
        main_merkle,
        aux_merkle,
    };

    let (rounds, final_coeffs, final_sumcheck) = prove_whir_rest_and_final(
        config,
        cur_coeffs,
        cur_u,
        cur_vars,
        cur_target,
        domain_log,
        cur_tree,
        cur_root,
        cur_ood_nonce,
        cur_ood_ans,
        prev_stir_pts,
        prev_stir_vals,
        next_comb_r,
        tr,
        profile,
    );

    WhirBatch3Proof {
        root_main,
        root_aux,
        round0,
        rounds,
        final_coeffs,
        final_sumcheck,
    }
}

/// Standalone 3-poly WHIR batch prover (`polys = [p_fixed, p_main, p_aux]`).
pub fn prove_whir_batch3(
    config: &WhirConfig,
    fixed_vk: &FixedWhirVk,
    polys: [&[P128]; 3],
    r_eval_lsb: &[P128],
    eval_sums: [P128; 3],
    tr: &mut Transcript,
) -> WhirBatch3Proof {
    let main_commit = commit_main(polys[1], config);
    tr.absorb_bytes32(&main_commit.root);
    let aux_len = 1usize << config.aux_vars;
    let aux_commit = commit_aux(&polys[2][..aux_len], config);
    tr.absorb_bytes32(&aux_commit.root);
    prove_whir_batch3_with_commits(
        config,
        fixed_vk,
        polys,
        main_commit,
        aux_commit,
        r_eval_lsb,
        eval_sums,
        tr,
    )
}

/// Standalone 3-poly WHIR batch verifier (absorbs `proof.root_main` and `proof.root_aux`, then verifies).
pub fn verify_whir_batch3_standalone(
    config: &WhirConfig,
    expected_root_fixed: [u8; 32],
    proof: &WhirBatch3Proof,
    r_eval_lsb: &[P128],
    eval_sums: [P128; 3],
    tr: &mut Transcript,
) -> Result<(), &'static str> {
    tr.absorb_bytes32(&proof.root_main);
    tr.absorb_bytes32(&proof.root_aux);
    verify_whir_batch3(
        config,
        expected_root_fixed,
        proof,
        r_eval_lsb,
        eval_sums,
        tr,
    )
}

/// Integrated Stage-2 3-poly WHIR batch verifier (`tr` positioned right after Table+Eval sumchecks).
pub fn verify_whir_batch3(
    config: &WhirConfig,
    expected_root_fixed: [u8; 32],
    proof: &WhirBatch3Proof,
    r_eval_lsb: &[P128],
    eval_sums: [P128; 3],
    tr: &mut Transcript,
) -> Result<(), &'static str> {
    config.validate();
    assert!(config.aux_vars > 0, "aux_vars must be > 0 for 3-poly WHIR");
    if r_eval_lsb.len() != config.num_vars {
        return Err("r_eval_lsb len mismatch");
    }
    if proof.rounds.len() != config.rest_rounds {
        return Err("invalid WHIR rest rounds len");
    }
    if proof.final_coeffs.len() != config.final_coeffs_len() {
        return Err("invalid final_coeffs len");
    }
    if proof.round0.init_sumcheck.len() != config.fold_0
        || proof.round0.init_high.len() != config.fold_0
    {
        return Err("invalid init_sumcheck/init_high len");
    }
    if proof.final_sumcheck.len() != config.final_vars {
        return Err("invalid final_sumcheck len");
    }

    if !tr.verify_pow(proof.round0.ood0_nonce, config.ood_grind_bits) {
        return Err("round 0 ood0 PoW failed");
    }
    let ood_0 = tr.squeeze_scalar();
    let ood_0_pt_msb = expand_from_univariate_msb(ood_0, config.num_vars);
    tr.absorb_scalars(&proof.round0.ood_ans);

    if !tr.verify_pow(proof.round0.batch_nonce, config.batch_grind_bits) {
        return Err("round 0 batch PoW failed");
    }
    let lam1 = tr.squeeze_scalar();
    let lam2 = lam1.square();
    let comb_0 = tr.squeeze_scalar();
    let r_whir_msb: Vec<P128> = r_eval_lsb.iter().copied().rev().collect();

    let comb_vals = |v: [P128; 3]| v[0] + lam1 * v[1] + lam2 * v[2];
    let mut cur_target = comb_vals(proof.round0.ood_ans) + comb_0 * comb_vals(eval_sums);

    let mut ab_0_lsb = Vec::with_capacity(config.fold_0);
    let mut r_fold_0_lsb = Vec::with_capacity(config.fold_0);
    for fr in &proof.round0.init_sumcheck {
        tr.absorb_scalars(&fr.coeffs);
        if !tr.verify_pow(fr.nonce, config.fold_grind_bits) {
            return Err("round 0 affine fold PoW failed");
        }
        let alpha = tr.squeeze_scalar();
        let beta = tr.squeeze_scalar();
        cur_target = verify_affine_fold_step(&fr.coeffs, cur_target, alpha, beta);
        ab_0_lsb.push((alpha, beta));
        r_fold_0_lsb.push(alpha);
    }
    let fold_0_msb: Vec<P128> = r_fold_0_lsb.into_iter().rev().collect();

    let cur_vars = config.num_vars - config.fold_0;
    let domain_log = config.domain0_log - config.domain_reductions[0];

    tr.absorb_scalars(&proof.round0.init_high);
    tr.absorb_bytes32(&proof.rounds[0].root);
    if !tr.verify_pow(proof.rounds[0].ood_nonce, config.ood_grind_bits) {
        return Err("round 1 OOD PoW failed");
    }
    let ood_1 = tr.squeeze_scalar();
    let cur_ood_pt = expand_from_univariate_msb(ood_1, cur_vars);
    let cur_ood_ans = proof.rounds[0].ood_ans;
    tr.absorb_scalars(&[cur_ood_ans]);

    if !tr.verify_pow(proof.round0.nonce, config.pow_bits[0]) {
        return Err("round 0 PoW failed");
    }
    let d0 = config.domain0_log - config.fold_0;
    let q0_idx = tr.squeeze_query_indices(config.queries[0], 1usize << d0);
    let next_comb_r = tr.squeeze_scalar();

    let r0 = &proof.round0;
    if r0.fixed_answers.len() != q0_idx.len()
        || r0.main_answers.len() != q0_idx.len()
        || r0.aux_answers.len() != q0_idx.len()
    {
        return Err("round 0 answer count mismatch");
    }

    let f_hashes: Vec<[u8; 32]> = r0.fixed_answers.iter().map(|a| hash_leaf_p128(a)).collect();
    let m_hashes: Vec<[u8; 32]> = r0.main_answers.iter().map(|a| hash_leaf_p128(a)).collect();
    let a_hashes: Vec<[u8; 32]> = r0.aux_answers.iter().map(|a| hash_leaf_p128(a)).collect();

    if !KeccakMerkleTree::verify_multi(
        expected_root_fixed,
        d0,
        &q0_idx,
        &f_hashes,
        &r0.fixed_merkle,
    ) {
        return Err("round 0 FIXED merkle verify failed");
    }
    if !KeccakMerkleTree::verify_multi(
        proof.root_main,
        d0,
        &q0_idx,
        &m_hashes,
        &r0.main_merkle,
    ) {
        return Err("round 0 MAIN merkle verify failed");
    }
    if !KeccakMerkleTree::verify_multi(proof.root_aux, d0, &q0_idx, &a_hashes, &r0.aux_merkle) {
        return Err("round 0 AUX merkle verify failed");
    }

    let exp_gen0 = P128::root_of_unity(d0);
    let mut prev_stir_pts: Vec<Vec<P128>> = Vec::with_capacity(1 + q0_idx.len());
    let mut prev_stir_vals: Vec<P128> = Vec::with_capacity(1 + q0_idx.len());
    prev_stir_pts.push(cur_ood_pt);
    prev_stir_vals.push(cur_ood_ans);
    for (qi, &q) in q0_idx.iter().enumerate() {
        let mut leaf_comb = [P128::ZERO; 8];
        for j in 0..8 {
            leaf_comb[j] = r0.fixed_answers[qi][j]
                + lam1 * r0.main_answers[qi][j]
                + lam2 * r0.aux_answers[qi][j];
        }
        let z = exp_gen0.pow_u64(q as u64);
        prev_stir_vals.push(fold_leaf_affine(
            &leaf_comb,
            z,
            &ab_0_lsb,
            &r0.init_high,
            cur_vars,
        ));
        prev_stir_pts.push(expand_from_univariate_msb(z, cur_vars));
    }

    let all_claims = vec![
        (config.num_vars, ood_0_pt_msb, P128::ONE),
        (config.num_vars, r_whir_msb, comb_0),
    ];
    let mut fold_chunks_msb: Vec<Vec<P128>> = Vec::with_capacity(2 + config.rest_rounds);
    fold_chunks_msb.push(fold_0_msb);

    verify_whir_rest_and_final(
        config,
        &proof.rounds,
        &proof.final_coeffs,
        &proof.final_sumcheck,
        cur_vars,
        domain_log,
        cur_target,
        all_claims,
        fold_chunks_msb,
        prev_stir_pts,
        prev_stir_vals,
        next_comb_r,
        tr,
    )
}

#[inline]
fn hash_leaf_p128_opt_trace(leaf: &[P128], sp: &mut SpongeTranscript) -> [u8; 32] {
    hash_leaf_merkle4_opt_trace(leaf, sp.trace_mut())
}

fn affine_coeffs_to_le64(coeffs: &[P128; 4]) -> [u8; 64] {
    let mut buf = [0u8; 64];
    for i in 0..4 {
        buf[16 * i..16 * (i + 1)].copy_from_slice(&coeffs[i].to_le16());
    }
    buf
}

fn prove_whir_rest_and_final_sponge_merkle4(
    config: &WhirConfig,
    mut cur_coeffs: Vec<P128>,
    mut cur_u: Vec<P128>,
    mut cur_vars: usize,
    mut cur_target: P128,
    mut domain_log: usize,
    mut cur_tree: KeccakMerkle4Tree,
    mut cur_root: [u8; 32],
    mut cur_ood_nonce: u64,
    mut cur_ood_ans: P128,
    mut prev_stir_pts: Vec<Vec<P128>>,
    mut prev_stir_vals: Vec<P128>,
    mut next_comb_r: P128,
    sp: &mut SpongeTranscript,
    mut profile: Option<&mut WhirProfile>,
) -> (Vec<WhirBatchRestRoundProof>, Vec<P128>, Vec<[P128; 2]>) {
    use std::time::Instant;
    let mut rounds = Vec::with_capacity(config.rest_rounds);
    let mut final_coeffs = vec![P128::ZERO; config.final_coeffs_len()];

    for round_i in 0..config.rest_rounds {
        let t_sc = Instant::now();
        let comb_r = powers_from(next_comb_r, 1 + prev_stir_pts.len());
        let weights: Vec<P128> = comb_r[1..].to_vec();
        for (&wt, &val) in weights.iter().zip(prev_stir_vals.iter()) {
            cur_target += wt * val;
        }
        add_stir_monomials_msb(&mut cur_u, &prev_stir_pts, &weights);

        let (sumcheck, ab_lsb, next_coeffs, high, next_u, next_target) =
            run_affine_fold_rounds_with(
                cur_coeffs.clone(),
                cur_u,
                config.fold_rest,
                cur_target,
                |coeffs| {
                    let payload = affine_coeffs_to_le64(coeffs);
                    sp.prove_step_absorb_and_pow_squeeze_2(&payload, config.fold_grind_bits)
                },
            );
        cur_u = next_u;
        cur_target = next_target;
        cur_vars -= config.fold_rest;
        if let Some(p) = profile.as_deref_mut() {
            p.sumcheck_secs += t_sc.elapsed().as_secs_f64();
        }

        let t_c = Instant::now();
        sp.step_absorb_scalars(&high);

        let next_state = if round_i + 1 < config.rest_rounds {
            let next_dom_log = domain_log - config.domain_reductions[round_i + 1];
            let next_tree = KeccakMerkle4Tree::commit_direct_p128(
                &next_coeffs,
                next_dom_log,
                config.fold_rest,
            );
            let next_root = next_tree.root();
            let (next_ood_nonce, next_ood) =
                sp.prove_step_absorb_and_pow_squeeze_1(&next_root, config.ood_grind_bits);
            let next_ood_pt = expand_from_univariate_msb(next_ood, cur_vars);
            let next_ood_ans = eval_coeffs_padded_msb(&next_coeffs, &next_ood_pt);
            sp.step_absorb_scalar(next_ood_ans);
            Some((
                next_dom_log,
                next_tree,
                next_root,
                next_ood_nonce,
                next_ood_pt,
                next_ood_ans,
            ))
        } else {
            assert_eq!(cur_vars, config.final_vars);
            final_coeffs.copy_from_slice(&next_coeffs[..config.final_coeffs_len()]);
            sp.step_absorb_scalars(&final_coeffs);
            None
        };
        if let Some(p) = profile.as_deref_mut() {
            p.whir_commit_secs += t_c.elapsed().as_secs_f64();
        }

        let t_pow = Instant::now();
        let nonce = sp.prove_pow(config.pow_bits[round_i + 1]);
        if let Some(p) = profile.as_deref_mut() {
            p.pow_secs += t_pow.elapsed().as_secs_f64();
        }
        let d_cur = domain_log - config.fold_rest;
        let q_idx = sp.step_squeeze_query_indices(config.queries[round_i + 1], 1usize << d_cur);
        if round_i + 1 < config.rest_rounds {
            next_comb_r = sp.step_squeeze_1();
        }
        let t_q = Instant::now();
        let answers_raw =
            eval_whir_leaves_at_queries_p128(&cur_coeffs, domain_log, config.fold_rest, &q_idx);
        let answers: Vec<[P128; 16]> = answers_raw
            .into_iter()
            .map(|r| r.try_into().expect("leaf len 16"))
            .collect();
        let merkle = cur_tree.open_fixed_paths(&q_idx);
        if let Some(p) = profile.as_deref_mut() {
            p.query_eval_and_merkle_secs += t_q.elapsed().as_secs_f64();
        }

        let exp_gen = P128::root_of_unity(d_cur);
        if let Some((
            next_dom_log,
            next_tree,
            next_root,
            next_ood_nonce,
            next_ood_pt,
            next_ood_ans,
        )) = next_state
        {
            prev_stir_pts = Vec::with_capacity(1 + q_idx.len());
            prev_stir_vals = Vec::with_capacity(1 + q_idx.len());
            prev_stir_pts.push(next_ood_pt);
            prev_stir_vals.push(next_ood_ans);
            for (qi, &q) in q_idx.iter().enumerate() {
                let z = exp_gen.pow_u64(q as u64);
                prev_stir_vals.push(fold_leaf_affine(&answers[qi], z, &ab_lsb, &high, cur_vars));
                prev_stir_pts.push(expand_from_univariate_msb(z, cur_vars));
            }
            rounds.push(WhirBatchRestRoundProof {
                root: cur_root,
                ood_nonce: cur_ood_nonce,
                ood_ans: cur_ood_ans,
                nonce,
                answers,
                merkle,
                sumcheck,
                high,
            });
            domain_log = next_dom_log;
            cur_coeffs = next_coeffs;
            cur_tree = next_tree;
            cur_root = next_root;
            cur_ood_nonce = next_ood_nonce;
            cur_ood_ans = next_ood_ans;
        } else {
            for (qi, &q) in q_idx.iter().enumerate() {
                let z = exp_gen.pow_u64(q as u64);
                let lhs = fold_leaf_affine(&answers[qi], z, &ab_lsb, &high, cur_vars);
                let rhs = eval_poly_horner(&final_coeffs, z);
                assert_eq!(lhs, rhs, "final round leaf consistency mismatch");
            }
            rounds.push(WhirBatchRestRoundProof {
                root: cur_root,
                ood_nonce: cur_ood_nonce,
                ood_ans: cur_ood_ans,
                nonce,
                answers,
                merkle,
                sumcheck,
                high,
            });
            cur_coeffs = next_coeffs;
        }
    }

    let t_sc = Instant::now();
    let (final_sumcheck, final_fold_msb, final_target) =
        run_tail_sumcheck_rounds_with(&mut cur_coeffs, &mut cur_u, config.final_vars, cur_target, |sent| {
            sp.step_absorb_scalars_and_squeeze_1(sent)
        });
    assert_eq!(
        final_target,
        cur_u[0] * eval_coeffs_padded_msb(&final_coeffs, &final_fold_msb),
        "WHIR final sumcheck identity mismatch"
    );
    if let Some(p) = profile.as_deref_mut() {
        p.sumcheck_secs += t_sc.elapsed().as_secs_f64();
    }

    (rounds, final_coeffs, final_sumcheck)
}

fn verify_whir_rest_and_final_sponge_merkle4(
    config: &WhirConfig,
    rounds: &[WhirBatchRestRoundProof],
    final_coeffs: &[P128],
    final_sumcheck: &[[P128; 2]],
    mut cur_vars: usize,
    mut domain_log: usize,
    mut cur_target: P128,
    mut all_claims: Vec<(usize, Vec<P128>, P128)>,
    mut fold_chunks_msb: Vec<Vec<P128>>,
    mut prev_stir_pts: Vec<Vec<P128>>,
    mut prev_stir_vals: Vec<P128>,
    mut next_comb_r: P128,
    sp: &mut SpongeTranscript,
) -> Result<(), &'static str> {
    for round_i in 0..config.rest_rounds {
        let rp = &rounds[round_i];
        if rp.sumcheck.len() != config.fold_rest || rp.high.len() != config.fold_rest {
            return Err("invalid rest affine sumcheck/high len");
        }
        let comb_r = powers_from(next_comb_r, 1 + prev_stir_pts.len());
        for (idx_p, (pt, &val)) in prev_stir_pts.iter().zip(prev_stir_vals.iter()).enumerate() {
            let wt = comb_r[1 + idx_p];
            cur_target += wt * val;
            all_claims.push((cur_vars, pt.clone(), wt));
        }

        let mut ab_lsb = Vec::with_capacity(config.fold_rest);
        let mut r_fold_lsb = Vec::with_capacity(config.fold_rest);
        for fr in &rp.sumcheck {
            let payload = affine_coeffs_to_le64(&fr.coeffs);
            let (alpha, beta) = sp
                .step_absorb_and_pow_squeeze_2(&payload, fr.nonce, config.fold_grind_bits)
                .ok_or("rest affine fold PoW failed")?;
            cur_target = verify_affine_fold_step(&fr.coeffs, cur_target, alpha, beta);
            ab_lsb.push((alpha, beta));
            r_fold_lsb.push(alpha);
        }
        let fold_msb: Vec<P128> = r_fold_lsb.into_iter().rev().collect();
        fold_chunks_msb.push(fold_msb);
        cur_vars -= config.fold_rest;

        sp.step_absorb_scalars(&rp.high);

        let next_ood_info = if round_i + 1 < config.rest_rounds {
            let next_rp = &rounds[round_i + 1];
            let next_ood = sp
                .step_absorb_and_pow_squeeze_1(
                    &next_rp.root,
                    next_rp.ood_nonce,
                    config.ood_grind_bits,
                )
                .ok_or("rest OOD PoW failed")?;
            let next_ood_pt = expand_from_univariate_msb(next_ood, cur_vars);
            sp.step_absorb_scalar(next_rp.ood_ans);
            Some((next_ood_pt, next_rp.ood_ans))
        } else {
            sp.step_absorb_scalars(final_coeffs);
            None
        };

        if !sp.step_pow(rp.nonce, config.pow_bits[round_i + 1]) {
            return Err("round PoW failed");
        }
        let d_cur = domain_log - config.fold_rest;
        let q_idx = sp.step_squeeze_query_indices(config.queries[round_i + 1], 1usize << d_cur);
        if round_i + 1 < config.rest_rounds {
            next_comb_r = sp.step_squeeze_1();
        }
        if rp.answers.len() != q_idx.len() {
            return Err("round answer len mismatch");
        }
        let leaf_hashes: Vec<[u8; 32]> = rp
            .answers
            .iter()
            .map(|a| hash_leaf_p128_opt_trace(a, sp))
            .collect();
        if !KeccakMerkle4Tree::verify_fixed_paths(
            rp.root,
            d_cur,
            &q_idx,
            &leaf_hashes,
            &rp.merkle,
            sp.trace_mut().as_mut(),
        ) {
            return Err("round merkle4 verify failed");
        }

        let exp_gen = P128::root_of_unity(d_cur);
        if let Some((next_ood_pt, next_ood_ans)) = next_ood_info {
            prev_stir_pts = Vec::with_capacity(1 + q_idx.len());
            prev_stir_vals = Vec::with_capacity(1 + q_idx.len());
            prev_stir_pts.push(next_ood_pt);
            prev_stir_vals.push(next_ood_ans);
            for (qi, &q) in q_idx.iter().enumerate() {
                let z = exp_gen.pow_u64(q as u64);
                prev_stir_vals.push(fold_leaf_affine(
                    &rp.answers[qi],
                    z,
                    &ab_lsb,
                    &rp.high,
                    cur_vars,
                ));
                prev_stir_pts.push(expand_from_univariate_msb(z, cur_vars));
            }
            domain_log -= config.domain_reductions[round_i + 1];
        } else {
            for (qi, &q) in q_idx.iter().enumerate() {
                let z = exp_gen.pow_u64(q as u64);
                let lhs = fold_leaf_affine(&rp.answers[qi], z, &ab_lsb, &rp.high, cur_vars);
                let rhs = eval_poly_horner(final_coeffs, z);
                if lhs != rhs {
                    return Err("final round leaf consistency mismatch");
                }
            }
        }
    }

    let mut r_final_lsb = Vec::with_capacity(config.final_vars);
    for sent in final_sumcheck {
        let r = sp.step_absorb_scalars_and_squeeze_1(sent);
        cur_target = verify_sumcheck_step(sent, cur_target, r);
        r_final_lsb.push(r);
    }
    let r_final_msb: Vec<P128> = r_final_lsb.into_iter().rev().collect();
    fold_chunks_msb.push(r_final_msb.clone());

    let mut r_all_msb = Vec::with_capacity(config.num_vars);
    for chunk in fold_chunks_msb.iter().rev() {
        r_all_msb.extend_from_slice(chunk);
    }
    if r_all_msb.len() != config.num_vars {
        return Err("r_all_msb length mismatch");
    }

    let mut eq_w_val = P128::ZERO;
    for (vars_k, pt_msb, wt) in &all_claims {
        eq_w_val += *wt * eq_eval(pt_msb, &r_all_msb[0..*vars_k]);
    }
    let expected = eq_w_val * eval_coeffs_padded_msb(final_coeffs, &r_final_msb);
    if cur_target != expected {
        return Err("WHIR final identity mismatch");
    }

    Ok(())
}

/// Prove Stage-2-for-S3 3-poly WHIR opening using [`SpongeTranscript`] + [`KeccakMerkle4Tree`]
/// assuming `main_commit` and `aux_commit` are already built.
pub fn prove_whir3_sponge_merkle4_with_commits(
    config: &WhirConfig,
    fixed_vk: &FixedWhir4Vk,
    polys: [&[P128]; 3],
    main_commit: Main4Commit,
    aux_commit: Aux4Commit,
    r_eval_lsb: &[P128],
    eval_sums: [P128; 3],
    sp: &mut SpongeTranscript,
) -> WhirBatch3Proof {
    prove_whir3_sponge_merkle4_with_commits_profiled(
        config,
        fixed_vk,
        polys,
        main_commit,
        aux_commit,
        r_eval_lsb,
        eval_sums,
        sp,
        None,
    )
}

/// Profiled variant of [`prove_whir3_sponge_merkle4_with_commits`].
pub fn prove_whir3_sponge_merkle4_with_commits_profiled(
    config: &WhirConfig,
    fixed_vk: &FixedWhir4Vk,
    polys: [&[P128]; 3],
    main_commit: Main4Commit,
    aux_commit: Aux4Commit,
    r_eval_lsb: &[P128],
    eval_sums: [P128; 3],
    sp: &mut SpongeTranscript,
    mut profile: Option<&mut WhirProfile>,
) -> WhirBatch3Proof {
    use std::time::Instant;
    let t_setup = Instant::now();
    config.validate();
    assert!(config.aux_vars > 0, "aux_vars must be > 0 for 3-poly WHIR");
    let n = 1usize << config.num_vars;
    let fixed_len = 1usize << config.fixed_vars;
    let aux_len = 1usize << config.aux_vars;
    assert!(polys[0].len() == fixed_len || polys[0].len() == n);
    assert_eq!(polys[1].len(), n);
    assert!(polys[2].len() == aux_len || polys[2].len() == n);
    assert_eq!(r_eval_lsb.len(), config.num_vars);
    assert_eq!(fixed_vk.domain0_log, config.domain0_log);
    assert_eq!(fixed_vk.fold_0, config.fold_0);

    let (ood0_nonce, ood_0) = sp.prove_step_absorb_and_pow_squeeze_1(&[], config.ood_grind_bits);
    let ood_0_pt_msb = expand_from_univariate_msb(ood_0, config.num_vars);
    let ood_ans = [
        eval_coeffs_padded_msb(&fixed_vk.coeffs, &ood_0_pt_msb),
        eval_coeffs_padded_msb(&main_commit.coeffs, &ood_0_pt_msb),
        eval_coeffs_padded_msb(&aux_commit.coeffs, &ood_0_pt_msb),
    ];
    sp.step_absorb_scalars(&ood_ans);

    let (batch_nonce, lam1, comb_0) =
        sp.prove_step_absorb_and_pow_squeeze_2(&[], config.batch_grind_bits);
    let lam2 = lam1.square();
    let r_whir_msb: Vec<P128> = r_eval_lsb.iter().copied().rev().collect();

    let comb_vals = |v: [P128; 3]| v[0] + lam1 * v[1] + lam2 * v[2];
    let init_target = comb_vals(ood_ans) + comb_0 * comb_vals(eval_sums);

    let cur_coeffs_0 = combine_coeffs_3(
        &fixed_vk.coeffs,
        &main_commit.coeffs,
        &aux_commit.coeffs,
        lam1,
        lam2,
    );
    let cur_u_0 = build_combined_monomial_msb(&ood_0_pt_msb, P128::ONE, &r_whir_msb, comb_0);
    if let Some(p) = profile.as_deref_mut() {
        p.ood_and_setup_secs += t_setup.elapsed().as_secs_f64();
    }

    let t_sc = Instant::now();
    let (init_sumcheck, ab_0_lsb, cur_coeffs, init_high, cur_u, cur_target) =
        run_affine_fold_rounds_with(cur_coeffs_0, cur_u_0, config.fold_0, init_target, |coeffs| {
            let payload = affine_coeffs_to_le64(coeffs);
            sp.prove_step_absorb_and_pow_squeeze_2(&payload, config.fold_grind_bits)
        });
    if let Some(p) = profile.as_deref_mut() {
        p.sumcheck_secs += t_sc.elapsed().as_secs_f64();
    }

    let cur_vars = config.num_vars - config.fold_0;
    let domain_log = config.domain0_log - config.domain_reductions[0];

    let t_c = Instant::now();
    sp.step_absorb_scalars(&init_high);
    let cur_tree = KeccakMerkle4Tree::commit_direct_p128(&cur_coeffs, domain_log, config.fold_rest);
    let cur_root = cur_tree.root();
    let (cur_ood_nonce, cur_ood) =
        sp.prove_step_absorb_and_pow_squeeze_1(&cur_root, config.ood_grind_bits);
    let cur_ood_pt = expand_from_univariate_msb(cur_ood, cur_vars);
    let cur_ood_ans = eval_coeffs_padded_msb(&cur_coeffs, &cur_ood_pt);
    sp.step_absorb_scalar(cur_ood_ans);
    if let Some(p) = profile.as_deref_mut() {
        p.whir_commit_secs += t_c.elapsed().as_secs_f64();
    }

    let t_pow = Instant::now();
    let r0_nonce = sp.prove_pow(config.pow_bits[0]);
    if let Some(p) = profile.as_deref_mut() {
        p.pow_secs += t_pow.elapsed().as_secs_f64();
    }
    let d0 = config.domain0_log - config.fold_0;
    let q0_idx = sp.step_squeeze_query_indices(config.queries[0], 1usize << d0);
    let next_comb_r = sp.step_squeeze_1();

    let t_q = Instant::now();
    let fixed_raw = eval_whir_leaves_at_queries_p128(
        &fixed_vk.coeffs,
        config.domain0_log,
        config.fold_0,
        &q0_idx,
    );
    let main_raw = eval_whir_leaves_at_queries_p128(
        &main_commit.coeffs,
        config.domain0_log,
        config.fold_0,
        &q0_idx,
    );
    let aux_raw = eval_whir_leaves_at_queries_p128(
        &aux_commit.coeffs,
        config.domain0_log,
        config.fold_0,
        &q0_idx,
    );
    let fixed_merkle = fixed_vk.tree.open_fixed_paths(&q0_idx);
    let main_merkle = main_commit.tree.open_fixed_paths(&q0_idx);
    let aux_merkle = aux_commit.tree.open_fixed_paths(&q0_idx);
    if let Some(p) = profile.as_deref_mut() {
        p.query_eval_and_merkle_secs += t_q.elapsed().as_secs_f64();
    }

    let root_main = main_commit.root;
    let root_aux = aux_commit.root;
    drop(main_commit);
    drop(aux_commit);

    let fixed_answers = to_arr8(fixed_raw);
    let main_answers = to_arr8(main_raw);
    let aux_answers = to_arr8(aux_raw);

    let exp_gen0 = P128::root_of_unity(d0);
    let mut prev_stir_pts: Vec<Vec<P128>> = Vec::with_capacity(1 + q0_idx.len());
    let mut prev_stir_vals: Vec<P128> = Vec::with_capacity(1 + q0_idx.len());
    prev_stir_pts.push(cur_ood_pt);
    prev_stir_vals.push(cur_ood_ans);
    for (qi, &q) in q0_idx.iter().enumerate() {
        let mut leaf_comb = [P128::ZERO; 8];
        for j in 0..8 {
            leaf_comb[j] = fixed_answers[qi][j]
                + lam1 * main_answers[qi][j]
                + lam2 * aux_answers[qi][j];
        }
        let z = exp_gen0.pow_u64(q as u64);
        prev_stir_vals.push(fold_leaf_affine(
            &leaf_comb,
            z,
            &ab_0_lsb,
            &init_high,
            cur_vars,
        ));
        prev_stir_pts.push(expand_from_univariate_msb(z, cur_vars));
    }

    let round0 = WhirBatch3Round0Proof {
        ood0_nonce,
        ood_ans,
        batch_nonce,
        init_sumcheck,
        init_high,
        nonce: r0_nonce,
        fixed_answers,
        main_answers,
        aux_answers,
        fixed_merkle,
        main_merkle,
        aux_merkle,
    };

    let (rounds, final_coeffs, final_sumcheck) = prove_whir_rest_and_final_sponge_merkle4(
        config,
        cur_coeffs,
        cur_u,
        cur_vars,
        cur_target,
        domain_log,
        cur_tree,
        cur_root,
        cur_ood_nonce,
        cur_ood_ans,
        prev_stir_pts,
        prev_stir_vals,
        next_comb_r,
        sp,
        profile,
    );

    WhirBatch3Proof {
        root_main,
        root_aux,
        round0,
        rounds,
        final_coeffs,
        final_sumcheck,
    }
}

/// Standalone Stage-2-for-S3 3-poly WHIR prover (`SpongeTranscript` + `KeccakMerkle4Tree`).
pub fn prove_whir3_sponge_merkle4(
    config: &WhirConfig,
    fixed_vk: &FixedWhir4Vk,
    polys: [&[P128]; 3],
    r_eval_lsb: &[P128],
    eval_sums: [P128; 3],
    sp: &mut SpongeTranscript,
) -> WhirBatch3Proof {
    let main_commit = commit_main4(polys[1], config);
    sp.step_absorb_bytes32(&main_commit.root);
    let aux_len = 1usize << config.aux_vars;
    let aux_commit = commit_aux4(&polys[2][..aux_len], config);
    sp.step_absorb_bytes32(&aux_commit.root);
    prove_whir3_sponge_merkle4_with_commits(
        config,
        fixed_vk,
        polys,
        main_commit,
        aux_commit,
        r_eval_lsb,
        eval_sums,
        sp,
    )
}

/// Standalone Stage-2-for-S3 verifier (absorbs `proof.root_main` and `proof.root_aux`, then verifies).
pub fn verify_whir3_sponge_merkle4_standalone(
    config: &WhirConfig,
    expected_root_fixed: [u8; 32],
    proof: &WhirBatch3Proof,
    r_eval_lsb: &[P128],
    eval_sums: [P128; 3],
    sp: &mut SpongeTranscript,
) -> Result<(), &'static str> {
    sp.step_absorb_bytes32(&proof.root_main);
    sp.step_absorb_bytes32(&proof.root_aux);
    verify_whir3_sponge_merkle4(
        config,
        expected_root_fixed,
        proof,
        r_eval_lsb,
        eval_sums,
        sp,
    )
}

/// Integrated Stage-2-for-S3 WHIR verifier (`sp` positioned right after eval sumcheck;
/// if `sp` has tracing enabled, records all Sponge, PoW, Leaf, and Merkle4 Keccak-f[1600] calls).
pub fn verify_whir3_sponge_merkle4(
    config: &WhirConfig,
    expected_root_fixed: [u8; 32],
    proof: &WhirBatch3Proof,
    r_eval_lsb: &[P128],
    eval_sums: [P128; 3],
    sp: &mut SpongeTranscript,
) -> Result<(), &'static str> {
    config.validate();
    assert!(config.aux_vars > 0, "aux_vars must be > 0 for 3-poly WHIR");
    if r_eval_lsb.len() != config.num_vars {
        return Err("r_eval_lsb len mismatch");
    }
    if proof.rounds.len() != config.rest_rounds {
        return Err("invalid WHIR rest rounds len");
    }
    if proof.final_coeffs.len() != config.final_coeffs_len() {
        return Err("invalid final_coeffs len");
    }
    if proof.round0.init_sumcheck.len() != config.fold_0
        || proof.round0.init_high.len() != config.fold_0
    {
        return Err("invalid init_sumcheck/init_high len");
    }
    if proof.final_sumcheck.len() != config.final_vars {
        return Err("invalid final_sumcheck len");
    }

    let ood_0 = sp
        .step_absorb_and_pow_squeeze_1(&[], proof.round0.ood0_nonce, config.ood_grind_bits)
        .ok_or("round 0 ood0 PoW failed")?;
    let ood_0_pt_msb = expand_from_univariate_msb(ood_0, config.num_vars);
    sp.step_absorb_scalars(&proof.round0.ood_ans);

    let (lam1, comb_0) = sp
        .step_absorb_and_pow_squeeze_2(&[], proof.round0.batch_nonce, config.batch_grind_bits)
        .ok_or("round 0 batch PoW failed")?;
    let lam2 = lam1.square();
    let r_whir_msb: Vec<P128> = r_eval_lsb.iter().copied().rev().collect();

    let comb_vals = |v: [P128; 3]| v[0] + lam1 * v[1] + lam2 * v[2];
    let mut cur_target = comb_vals(proof.round0.ood_ans) + comb_0 * comb_vals(eval_sums);

    let mut ab_0_lsb = Vec::with_capacity(config.fold_0);
    let mut r_fold_0_lsb = Vec::with_capacity(config.fold_0);
    for fr in &proof.round0.init_sumcheck {
        let payload = affine_coeffs_to_le64(&fr.coeffs);
        let (alpha, beta) = sp
            .step_absorb_and_pow_squeeze_2(&payload, fr.nonce, config.fold_grind_bits)
            .ok_or("round 0 affine fold PoW failed")?;
        cur_target = verify_affine_fold_step(&fr.coeffs, cur_target, alpha, beta);
        ab_0_lsb.push((alpha, beta));
        r_fold_0_lsb.push(alpha);
    }
    let fold_0_msb: Vec<P128> = r_fold_0_lsb.into_iter().rev().collect();

    let cur_vars = config.num_vars - config.fold_0;
    let domain_log = config.domain0_log - config.domain_reductions[0];

    sp.step_absorb_scalars(&proof.round0.init_high);
    let ood_1 = sp
        .step_absorb_and_pow_squeeze_1(
            &proof.rounds[0].root,
            proof.rounds[0].ood_nonce,
            config.ood_grind_bits,
        )
        .ok_or("round 1 OOD PoW failed")?;
    let cur_ood_pt = expand_from_univariate_msb(ood_1, cur_vars);
    let cur_ood_ans = proof.rounds[0].ood_ans;
    sp.step_absorb_scalar(cur_ood_ans);

    if !sp.step_pow(proof.round0.nonce, config.pow_bits[0]) {
        return Err("round 0 PoW failed");
    }
    let d0 = config.domain0_log - config.fold_0;
    let q0_idx = sp.step_squeeze_query_indices(config.queries[0], 1usize << d0);
    let next_comb_r = sp.step_squeeze_1();

    let r0 = &proof.round0;
    if r0.fixed_answers.len() != q0_idx.len()
        || r0.main_answers.len() != q0_idx.len()
        || r0.aux_answers.len() != q0_idx.len()
    {
        return Err("round 0 answer count mismatch");
    }

    let f_hashes: Vec<[u8; 32]> = r0
        .fixed_answers
        .iter()
        .map(|a| hash_leaf_p128_opt_trace(a, sp))
        .collect();
    let m_hashes: Vec<[u8; 32]> = r0
        .main_answers
        .iter()
        .map(|a| hash_leaf_p128_opt_trace(a, sp))
        .collect();
    let a_hashes: Vec<[u8; 32]> = r0
        .aux_answers
        .iter()
        .map(|a| hash_leaf_p128_opt_trace(a, sp))
        .collect();

    if !KeccakMerkle4Tree::verify_fixed_paths(
        expected_root_fixed,
        d0,
        &q0_idx,
        &f_hashes,
        &r0.fixed_merkle,
        sp.trace_mut().as_mut(),
    ) {
        return Err("round 0 FIXED merkle4 verify failed");
    }
    if !KeccakMerkle4Tree::verify_fixed_paths(
        proof.root_main,
        d0,
        &q0_idx,
        &m_hashes,
        &r0.main_merkle,
        sp.trace_mut().as_mut(),
    ) {
        return Err("round 0 MAIN merkle4 verify failed");
    }
    if !KeccakMerkle4Tree::verify_fixed_paths(
        proof.root_aux,
        d0,
        &q0_idx,
        &a_hashes,
        &r0.aux_merkle,
        sp.trace_mut().as_mut(),
    ) {
        return Err("round 0 AUX merkle4 verify failed");
    }

    let exp_gen0 = P128::root_of_unity(d0);
    let mut prev_stir_pts: Vec<Vec<P128>> = Vec::with_capacity(1 + q0_idx.len());
    let mut prev_stir_vals: Vec<P128> = Vec::with_capacity(1 + q0_idx.len());
    prev_stir_pts.push(cur_ood_pt);
    prev_stir_vals.push(cur_ood_ans);
    for (qi, &q) in q0_idx.iter().enumerate() {
        let mut leaf_comb = [P128::ZERO; 8];
        for j in 0..8 {
            leaf_comb[j] = r0.fixed_answers[qi][j]
                + lam1 * r0.main_answers[qi][j]
                + lam2 * r0.aux_answers[qi][j];
        }
        let z = exp_gen0.pow_u64(q as u64);
        prev_stir_vals.push(fold_leaf_affine(
            &leaf_comb,
            z,
            &ab_0_lsb,
            &r0.init_high,
            cur_vars,
        ));
        prev_stir_pts.push(expand_from_univariate_msb(z, cur_vars));
    }

    let all_claims = vec![
        (config.num_vars, ood_0_pt_msb, P128::ONE),
        (config.num_vars, r_whir_msb, comb_0),
    ];
    let mut fold_chunks_msb: Vec<Vec<P128>> = Vec::with_capacity(2 + config.rest_rounds);
    fold_chunks_msb.push(fold_0_msb);

    verify_whir_rest_and_final_sponge_merkle4(
        config,
        &proof.rounds,
        &proof.final_coeffs,
        &proof.final_sumcheck,
        cur_vars,
        domain_log,
        cur_target,
        all_claims,
        fold_chunks_msb,
        prev_stir_pts,
        prev_stir_vals,
        next_comb_r,
        sp,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::P;
    use rand::{Rng, SeedableRng};

    fn run_roundtrip3_and_tamper(cfg: WhirConfig) {
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x3026_1216 ^ (cfg.num_vars as u64));

        let p_fixed: Vec<P128> = (0..(1 << cfg.fixed_vars))
            .map(|_| P128(rng.random::<u128>() % P))
            .collect();
        let p_main: Vec<P128> = (0..(1 << cfg.num_vars))
            .map(|_| P128(rng.random::<u128>() % P))
            .collect();
        let p_aux: Vec<P128> = (0..(1 << cfg.aux_vars))
            .map(|_| P128(rng.random::<u128>() % P))
            .collect();

        let fixed_vk = build_fixed_vk(&p_fixed, &cfg);
        let mask_f = (1usize << cfg.fixed_vars) - 1;
        let mask_a = (1usize << cfg.aux_vars) - 1;
        let p_fixed_padded: Vec<P128> = (0..(1 << cfg.num_vars))
            .map(|i| p_fixed[i & mask_f])
            .collect();
        let p_aux_padded: Vec<P128> = (0..(1 << cfg.num_vars))
            .map(|i| p_aux[i & mask_a])
            .collect();

        let r_eval_lsb: Vec<P128> = (0..cfg.num_vars)
            .map(|_| P128(rng.random::<u128>() % P))
            .collect();

        let eval_sums = [
            eval_poly_at_lsb(&p_fixed_padded, &r_eval_lsb),
            eval_poly_at_lsb(&p_main, &r_eval_lsb),
            eval_poly_at_lsb(&p_aux_padded, &r_eval_lsb),
        ];

        let mut tp = Transcript::new_stage3();
        let proof = prove_whir_batch3(
            &cfg,
            &fixed_vk,
            [&p_fixed, &p_main, &p_aux],
            &r_eval_lsb,
            eval_sums,
            &mut tp,
        );

        let mut encoded = Vec::new();
        proof.encode_into(&mut encoded);
        assert_eq!(encoded.len(), proof.encoded_len());
        let (decoded, used) = WhirBatch3Proof::decode_from(&cfg, &encoded).expect("decode_from");
        assert_eq!(used, encoded.len());
        assert_eq!(decoded, proof);

        let mut body = Vec::new();
        proof.encode_body_into(&mut body);
        assert_eq!(body.len(), proof.encoded_body_len());
        let (decoded_body, body_used) =
            WhirBatch3Proof::decode_body_from(&cfg, proof.root_main, proof.root_aux, &body)
                .expect("decode_body_from");
        assert_eq!(body_used, body.len());
        assert_eq!(decoded_body, proof);

        let mut tv = Transcript::new_stage3();
        verify_whir_batch3_standalone(
            &cfg,
            fixed_vk.root,
            &decoded,
            &r_eval_lsb,
            eval_sums,
            &mut tv,
        )
        .expect("verify_whir_batch3_standalone");
        assert_eq!(tp.state, tv.state);

        // Negative tamper tests
        let mut bad_root = fixed_vk.root;
        bad_root[0] ^= 1;
        assert!(verify_whir_batch3_standalone(
            &cfg,
            bad_root,
            &decoded,
            &r_eval_lsb,
            eval_sums,
            &mut Transcript::new_stage3(),
        )
        .is_err());

        let mut bad_aux_root = decoded.clone();
        bad_aux_root.root_aux[0] ^= 1;
        assert!(verify_whir_batch3_standalone(
            &cfg,
            fixed_vk.root,
            &bad_aux_root,
            &r_eval_lsb,
            eval_sums,
            &mut Transcript::new_stage3(),
        )
        .is_err());

        let mut bad_sum = eval_sums;
        bad_sum[2] += P128::ONE;
        assert!(verify_whir_batch3_standalone(
            &cfg,
            fixed_vk.root,
            &decoded,
            &r_eval_lsb,
            bad_sum,
            &mut Transcript::new_stage3(),
        )
        .is_err());

        let mut bad_proof = decoded.clone();
        bad_proof.round0.aux_answers[0][0] += P128::ONE;
        assert!(verify_whir_batch3_standalone(
            &cfg,
            fixed_vk.root,
            &bad_proof,
            &r_eval_lsb,
            eval_sums,
            &mut Transcript::new_stage3(),
        )
        .is_err());
    }

    #[test]
    fn whir3_k20_and_k23_roundtrip_encode_decode_and_tamper() {
        run_roundtrip3_and_tamper(WhirConfig::for_test3_k20());

        let mut s3_jb = WhirConfig::stage3_jb122_256x(23);
        s3_jb.pow_bits = [10, 10, 10, 10, 10];
        run_roundtrip3_and_tamper(s3_jb);
    }

    fn run_roundtrip3_sponge_merkle4_and_tamper(cfg: WhirConfig) -> usize {
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x6616_2026 ^ (cfg.num_vars as u64));

        let p_fixed: Vec<P128> = (0..(1 << cfg.fixed_vars))
            .map(|_| P128(rng.random::<u128>() % P))
            .collect();
        let p_main: Vec<P128> = (0..(1 << cfg.num_vars))
            .map(|_| P128(rng.random::<u128>() % P))
            .collect();
        let p_aux: Vec<P128> = (0..(1 << cfg.aux_vars))
            .map(|_| P128(rng.random::<u128>() % P))
            .collect();

        let fixed_vk = build_fixed4_vk(&p_fixed, &cfg);
        let mask_f = (1usize << cfg.fixed_vars) - 1;
        let mask_a = (1usize << cfg.aux_vars) - 1;
        let p_fixed_padded: Vec<P128> = (0..(1 << cfg.num_vars))
            .map(|i| p_fixed[i & mask_f])
            .collect();
        let p_aux_padded: Vec<P128> = (0..(1 << cfg.num_vars))
            .map(|i| p_aux[i & mask_a])
            .collect();

        let r_eval_lsb: Vec<P128> = (0..cfg.num_vars)
            .map(|_| P128(rng.random::<u128>() % P))
            .collect();

        let eval_sums = [
            eval_poly_at_lsb(&p_fixed_padded, &r_eval_lsb),
            eval_poly_at_lsb(&p_main, &r_eval_lsb),
            eval_poly_at_lsb(&p_aux_padded, &r_eval_lsb),
        ];

        let mut sp = SpongeTranscript::new_stage2_p128();
        let proof = prove_whir3_sponge_merkle4(
            &cfg,
            &fixed_vk,
            [&p_fixed, &p_main, &p_aux],
            &r_eval_lsb,
            eval_sums,
            &mut sp,
        );

        let mut encoded = Vec::new();
        proof.encode_into(&mut encoded);
        assert_eq!(encoded.len(), proof.encoded_len());
        let (decoded, used) = WhirBatch3Proof::decode_from(&cfg, &encoded).expect("decode_from");
        assert_eq!(used, encoded.len());
        assert_eq!(decoded, proof);

        let mut sv = SpongeTranscript::new_stage2_p128().with_tracing();
        verify_whir3_sponge_merkle4_standalone(
            &cfg,
            fixed_vk.root,
            &decoded,
            &r_eval_lsb,
            eval_sums,
            &mut sv,
        )
        .expect("verify_whir3_sponge_merkle4_standalone");
        assert_eq!(sp.state, sv.state);
        for ev in sv.trace().unwrap() {
            assert_eq!(ev.in_lanes[17..25], [0u64; 8], "WHIR trace must have zero capacity / zero multi-block XOR64");
        }
        let perm_count = sv.trace_len();

        let mut bad_root = fixed_vk.root;
        bad_root[0] ^= 1;
        assert!(verify_whir3_sponge_merkle4_standalone(
            &cfg,
            bad_root,
            &decoded,
            &r_eval_lsb,
            eval_sums,
            &mut SpongeTranscript::new_stage2_p128(),
        )
        .is_err());

        let mut bad_proof = decoded.clone();
        bad_proof.round0.main_merkle[0][0] ^= 1;
        assert!(verify_whir3_sponge_merkle4_standalone(
            &cfg,
            fixed_vk.root,
            &bad_proof,
            &r_eval_lsb,
            eval_sums,
            &mut SpongeTranscript::new_stage2_p128(),
        )
        .is_err());

        perm_count
    }

    #[test]
    fn whir3_sponge_merkle4_stage2_jb122_roundtrip_and_tamper() {
        let mut s2_odd = WhirConfig::for_test_odd_d0_k20();
        s2_odd.pow_bits = [10, 10, 10, 10, 10];
        assert!(run_roundtrip3_sponge_merkle4_and_tamper(s2_odd) > 0);

        let mut s2_jb = WhirConfig::stage2_jb122(26);
        s2_jb.pow_bits = [10, 10, 10, 10, 10];
        let perms_jb = run_roundtrip3_sponge_merkle4_and_tamper(s2_jb);
        assert!(perms_jb > 0);
    }
}
