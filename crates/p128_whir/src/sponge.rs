use rayon::prelude::*;

use crate::field::P128;

/// Canonical domain separator for Stage 2 (`leanvm-pq-stage2-v1`).
pub const STAGE2_DOMAIN: &[u8] = b"leanvm-pq-stage2-v1";

/// Exact `2^128 mod P128` Solinas constant (`0x8ffffffff`).
pub const C_SOLINAS: u128 = 0x8_ffff_ffff;

/// Kind of Keccak-f[1600] invocation recorded in a Stage 2 / Stage 3 trace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeccakEventKind {
    SpongeStep,
    SpongePow,
    MerkleLeaf,
    MerkleInternal2,
    MerkleInternal4,
    GenericKeccak,
}

/// Complete single-permutation trace event for `keccak_f[1600]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeccakTraceEvent {
    pub kind: KeccakEventKind,
    pub in_lanes: [u64; 25],
    pub out_lanes: [u64; 25],
    pub in_136: [u8; 136],
    pub out_136: [u8; 136],
    pub payload_len: u8,
}

#[inline(always)]
fn lanes_to_136(lanes: &[u64; 25]) -> [u8; 136] {
    let mut out = [0u8; 136];
    for i in 0..17 {
        out[8 * i..8 * i + 8].copy_from_slice(&lanes[i].to_le_bytes());
    }
    out
}

/// Execute standard Keccak-256 on `input` (`136`-byte rate, `10*1` padding) and optionally push
/// exact per-permutation [`KeccakTraceEvent`] entries into `trace`.
pub fn record_keccak256(
    trace: &mut Option<Vec<KeccakTraceEvent>>,
    kind: KeccakEventKind,
    input: &[u8],
) -> [u8; 32] {
    if trace.is_none() {
        return keccak256::hash(input);
    }

    let mut lanes = [0u64; 25];
    let mut off = 0usize;
    while off + 136 <= input.len() {
        let blk = &input[off..off + 136];
        for i in 0..17 {
            lanes[i] ^= u64::from_le_bytes(blk[8 * i..8 * i + 8].try_into().unwrap());
        }
        let in_lanes = lanes;
        let in_136 = lanes_to_136(&in_lanes);
        keccak256::keccak_f(&mut lanes);
        let out_136 = lanes_to_136(&lanes);
        if let Some(t) = trace.as_mut() {
            t.push(KeccakTraceEvent {
                kind,
                in_lanes,
                out_lanes: lanes,
                in_136,
                out_136,
                payload_len: 136,
            });
        }
        off += 136;
    }

    let rem = input.len() - off;
    let mut tail = [0u8; 136];
    tail[..rem].copy_from_slice(&input[off..]);
    tail[rem] = 0x01;
    tail[135] |= 0x80;
    for i in 0..17 {
        lanes[i] ^= u64::from_le_bytes(tail[8 * i..8 * i + 8].try_into().unwrap());
    }
    let in_lanes = lanes;
    let in_136 = lanes_to_136(&in_lanes);
    keccak256::keccak_f(&mut lanes);
    let out_136 = lanes_to_136(&lanes);
    if let Some(t) = trace.as_mut() {
        t.push(KeccakTraceEvent {
            kind,
            in_lanes,
            out_lanes: lanes,
            in_136,
            out_136,
            payload_len: rem as u8,
        });
    }

    let mut digest = [0u8; 32];
    digest.copy_from_slice(&out_136[0..32]);
    digest
}

/// Zero-XOR Keccak-f[1600] Hash-Chain XOF Transcript (`docs/PROTOCOL.md`).
///
/// Every [`Self::step`] runs 1 `keccak_f[1600]` call with **zero capacity** (`lanes[17..25] = 0`)
/// on `[prev_state (32 B) || payload (<= 103 B) || 0x01 || 0* || 0x80]`.
/// Absorbed `P128` scalars use `16 B LE` (`to_le16()`), next state is `out[0..32]`, and up to 3
/// independent `P128` challenges are extracted from `out[32..64]`, `out[64..96]`, `out[96..128]`
/// as LE 256-bit integers reduced via `d_lo + C_SOLINAS * d_hi mod P128`.
#[derive(Clone, Debug)]
pub struct SpongeTranscript {
    pub state: [u8; 32],
    trace: Option<Vec<KeccakTraceEvent>>,
}

impl SpongeTranscript {
    pub fn new(domain_sep: &[u8]) -> Self {
        Self {
            state: keccak256::hash(domain_sep),
            trace: None,
        }
    }

    pub fn new_stage2_p128() -> Self {
        Self::new(STAGE2_DOMAIN)
    }

    pub fn with_tracing(mut self) -> Self {
        self.enable_trace();
        self
    }

    pub fn enable_trace(&mut self) {
        if self.trace.is_none() {
            self.trace = Some(Vec::new());
        }
    }

    pub fn disable_trace(&mut self) {
        self.trace = None;
    }

    pub fn trace(&self) -> Option<&[KeccakTraceEvent]> {
        self.trace.as_deref()
    }

    pub fn trace_mut(&mut self) -> &mut Option<Vec<KeccakTraceEvent>> {
        &mut self.trace
    }

    pub fn take_trace(&mut self) -> Vec<KeccakTraceEvent> {
        self.trace.take().unwrap_or_default()
    }

    pub fn trace_len(&self) -> usize {
        self.trace.as_ref().map_or(0, Vec::len)
    }

    /// Extract independent challenge `j in 0..3` from `out_136[32 + 32*j .. 64 + 32*j]` as
    /// LE 256-bit `(d_lo + C_SOLINAS * d_hi) mod P128`.
    #[inline]
    pub fn extract_p128(out_136: &[u8; 136], j: usize) -> P128 {
        debug_assert!(j < 3);
        let base = 32 + 32 * j;
        let d_lo = u128::from_le_bytes(out_136[base..base + 16].try_into().unwrap());
        let d_hi = u128::from_le_bytes(out_136[base + 16..base + 32].try_into().unwrap());
        P128::reduce_u256(d_hi, d_lo)
    }

    /// Execute one zero-XOR hash-chain XOF step on `payload` (`payload.len() <= 103`),
    /// updating `self.state = out[0..32]` and returning the 136-byte rate output.
    #[inline]
    pub fn step(&mut self, payload: &[u8]) -> [u8; 136] {
        self.step_with_kind(payload, KeccakEventKind::SpongeStep)
    }

    fn step_with_kind(&mut self, payload: &[u8], kind: KeccakEventKind) -> [u8; 136] {
        assert!(
            payload.len() <= 103,
            "SpongeTranscript payload len {} exceeds 103 bytes",
            payload.len()
        );
        let mut buf = [0u8; 136];
        buf[0..32].copy_from_slice(&self.state);
        buf[32..32 + payload.len()].copy_from_slice(payload);
        buf[32 + payload.len()] = 0x01;
        buf[135] |= 0x80;

        let mut lanes = [0u64; 25];
        for i in 0..17 {
            lanes[i] = u64::from_le_bytes(buf[8 * i..8 * i + 8].try_into().unwrap());
        }
        let in_lanes = lanes;
        keccak256::keccak_f(&mut lanes);
        let out_136 = lanes_to_136(&lanes);
        self.state.copy_from_slice(&out_136[0..32]);

        if let Some(t) = self.trace.as_mut() {
            t.push(KeccakTraceEvent {
                kind,
                in_lanes,
                out_lanes: lanes,
                in_136: buf,
                out_136,
                payload_len: payload.len() as u8,
            });
        }
        out_136
    }

    /// Absorb arbitrary bytes, chaining in `<= 103 B` chunks (empty slice still steps once).
    pub fn step_absorb(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            self.step(&[]);
            return;
        }
        for chunk in bytes.chunks(103) {
            self.step(chunk);
        }
    }

    #[inline]
    pub fn step_absorb_bytes32(&mut self, val: &[u8; 32]) {
        self.step(val);
    }

    /// Absorb `32` bytes and squeeze 1 `P128` challenge in a single Keccak permutation.
    #[inline]
    pub fn step_absorb_bytes32_and_squeeze_1(&mut self, val: &[u8; 32]) -> P128 {
        let out = self.step(val);
        Self::extract_p128(&out, 0)
    }

    #[inline]
    pub fn step_absorb_scalar(&mut self, x: P128) {
        self.step(&x.to_le16());
    }

    /// Absorb `P128` scalars encoded as 16 B LE, chunked into groups of `<= 6` scalars (`<= 96 B <= 103 B`).
    pub fn step_absorb_scalars(&mut self, xs: &[P128]) {
        if xs.is_empty() {
            return;
        }
        let mut buf = [0u8; 96];
        for chunk in xs.chunks(6) {
            for (i, &x) in chunk.iter().enumerate() {
                buf[16 * i..16 * (i + 1)].copy_from_slice(&x.to_le16());
            }
            self.step(&buf[..chunk.len() * 16]);
        }
    }

    #[inline]
    pub fn step_squeeze_1(&mut self) -> P128 {
        let out = self.step(&[]);
        Self::extract_p128(&out, 0)
    }

    #[inline]
    pub fn step_squeeze_3(&mut self) -> [P128; 3] {
        let out = self.step(&[]);
        [
            Self::extract_p128(&out, 0),
            Self::extract_p128(&out, 1),
            Self::extract_p128(&out, 2),
        ]
    }

    /// Absorb `<= 6` LE-16 scalars and squeeze 1 `P128` challenge in a single Keccak permutation.
    /// If `xs.len() > 6`, earlier full chunks of 6 are absorbed first and the final chunk squeezes.
    pub fn step_absorb_scalars_and_squeeze_1(&mut self, xs: &[P128]) -> P128 {
        if xs.is_empty() {
            return self.step_squeeze_1();
        }
        let mut buf = [0u8; 96];
        let mut chunks = xs.chunks(6).peekable();
        while let Some(chunk) = chunks.next() {
            for (i, &x) in chunk.iter().enumerate() {
                buf[16 * i..16 * (i + 1)].copy_from_slice(&x.to_le16());
            }
            let out = self.step(&buf[..chunk.len() * 16]);
            if chunks.peek().is_none() {
                return Self::extract_p128(&out, 0);
            }
        }
        unreachable!()
    }

    /// Squeeze 1 challenge `r` and return `[1, r, r^2, ..., r^{n-1}]`.
    pub fn step_squeeze_powers(&mut self, n: usize) -> Vec<P128> {
        let r = self.step_squeeze_1();
        let mut out = Vec::with_capacity(n);
        let mut cur = P128::ONE;
        for _ in 0..n {
            out.push(cur);
            cur *= r;
        }
        out
    }

    /// Verify and advance one zero-XOR PoW step on `nonce.to_le_bytes()` (`8 B` at `lanes[4]`),
    /// checking that output `lanes[4] & ((1u64 << pow_bits) - 1) == 0`.
    pub fn step_pow(&mut self, nonce: u64, pow_bits: usize) -> bool {
        assert!(pow_bits <= 64);
        let out = self.step_with_kind(&nonce.to_le_bytes(), KeccakEventKind::SpongePow);
        if pow_bits == 0 {
            return true;
        }
        let lane4 = u64::from_le_bytes(out[32..40].try_into().unwrap());
        let mask = if pow_bits == 64 {
            u64::MAX
        } else {
            (1u64 << pow_bits) - 1
        };
        (lane4 & mask) == 0
    }

    /// Grind `nonce: u64` using AVX2 4-way `keccak256::first_nonce` such that `step_pow(nonce, pow_bits)`
    /// succeeds, advancing `self.state` (and recording the `SpongePow` trace event if enabled).
    pub fn prove_pow(&mut self, pow_bits: usize) -> u64 {
        assert!(pow_bits <= 64);
        if pow_bits == 0 {
            let ok = self.step_pow(0, 0);
            debug_assert!(ok);
            return 0;
        }
        let mask = if pow_bits == 64 {
            u64::MAX
        } else {
            (1u64 << pow_bits) - 1
        };

        let mut template = [0u64; keccak256::STATE_LANES];
        for i in 0..4 {
            template[i] = u64::from_le_bytes(self.state[8 * i..8 * i + 8].try_into().unwrap());
        }
        template[5] = keccak256::PAD_FIRST as u64;
        template[16] = keccak256::END_BIT;

        let task_chunk = 1u64 << 16;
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
                keccak256::first_nonce(&template, 4, start..end, 4, mask)
            }) {
                assert!(
                    self.step_pow(found, pow_bits),
                    "first_nonce mismatch against SpongeTranscript::step_pow!"
                );
                return found;
            }
            base = base
                .checked_add(batch_span)
                .expect("SpongeTranscript PoW nonce space exhausted");
        }
    }

    /// Verify one zero-XOR step absorbing `payload (<= 88 B, mult of 8) || nonce.to_le_bytes()`,
    /// checking `out_lanes[4] & ((1 << pow_bits) - 1) == 0`, and returning two unbiased challenges
    /// extracted from `out[64..96]` and `out[96..128]` (disjoint from `out_lanes[4]`).
    pub fn step_absorb_and_pow_squeeze_2(
        &mut self,
        payload: &[u8],
        nonce: u64,
        pow_bits: usize,
    ) -> Option<(P128, P128)> {
        assert!(payload.len() <= 88 && payload.len() % 8 == 0);
        assert!(pow_bits <= 64);
        let mut buf = [0u8; 96];
        buf[..payload.len()].copy_from_slice(payload);
        buf[payload.len()..payload.len() + 8].copy_from_slice(&nonce.to_le_bytes());
        let out = self.step_with_kind(&buf[..payload.len() + 8], KeccakEventKind::SpongePow);
        if pow_bits > 0 {
            let lane4 = u64::from_le_bytes(out[32..40].try_into().unwrap());
            let mask = if pow_bits == 64 {
                u64::MAX
            } else {
                (1u64 << pow_bits) - 1
            };
            if (lane4 & mask) != 0 {
                return None;
            }
        }
        Some((Self::extract_p128(&out, 1), Self::extract_p128(&out, 2)))
    }

    /// Grind `nonce: u64` for [`Self::step_absorb_and_pow_squeeze_2`], advancing `self.state`.
    pub fn prove_step_absorb_and_pow_squeeze_2(
        &mut self,
        payload: &[u8],
        pow_bits: usize,
    ) -> (u64, P128, P128) {
        assert!(payload.len() <= 88 && payload.len() % 8 == 0);
        assert!(pow_bits <= 64);
        if pow_bits == 0 {
            let (c0, c1) = self
                .step_absorb_and_pow_squeeze_2(payload, 0, 0)
                .expect("pow_bits=0 always succeeds");
            return (0, c0, c1);
        }
        let mask = if pow_bits == 64 {
            u64::MAX
        } else {
            (1u64 << pow_bits) - 1
        };
        let n_lanes = payload.len() / 8;
        let nonce_lane = 4 + n_lanes;
        let mut template = [0u64; keccak256::STATE_LANES];
        for i in 0..4 {
            template[i] = u64::from_le_bytes(self.state[8 * i..8 * i + 8].try_into().unwrap());
        }
        for i in 0..n_lanes {
            template[4 + i] =
                u64::from_le_bytes(payload[8 * i..8 * i + 8].try_into().unwrap());
        }
        template[nonce_lane + 1] |= keccak256::PAD_FIRST as u64;
        template[16] |= keccak256::END_BIT;

        let task_chunk = 1u64 << 16;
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
                keccak256::first_nonce(&template, nonce_lane, start..end, 4, mask)
            }) {
                let (c0, c1) = self
                    .step_absorb_and_pow_squeeze_2(payload, found, pow_bits)
                    .expect("first_nonce mismatch against step_absorb_and_pow_squeeze_2!");
                return (found, c0, c1);
            }
            base = base
                .checked_add(batch_span)
                .expect("SpongeTranscript fused PoW nonce space exhausted");
        }
    }

    /// Verify one zero-XOR step absorbing `payload || nonce.to_le_bytes()`, checking `pow_bits`
    /// on `out_lanes[4]`, and returning 1 unbiased challenge from `out[64..96]`.
    #[inline]
    pub fn step_absorb_and_pow_squeeze_1(
        &mut self,
        payload: &[u8],
        nonce: u64,
        pow_bits: usize,
    ) -> Option<P128> {
        self.step_absorb_and_pow_squeeze_2(payload, nonce, pow_bits)
            .map(|(c0, _)| c0)
    }

    /// Grind `nonce: u64` for [`Self::step_absorb_and_pow_squeeze_1`], advancing `self.state`.
    #[inline]
    pub fn prove_step_absorb_and_pow_squeeze_1(
        &mut self,
        payload: &[u8],
        pow_bits: usize,
    ) -> (u64, P128) {
        let (nonce, c0, _) = self.prove_step_absorb_and_pow_squeeze_2(payload, pow_bits);
        (nonce, c0)
    }

    /// Squeeze `count` pairwise distinct query indices in `0..domain_leaves` (`power of two`),
    /// extracting up to `6` 64-bit indices per step from `out[32 + 16*j .. 40 + 16*j]` (`out[32..128]`),
    /// masked to `domain_leaves - 1`, deduplicating in squeeze order and stepping again if needed.
    pub fn step_squeeze_query_indices(&mut self, count: usize, domain_leaves: usize) -> Vec<usize> {
        assert!(domain_leaves.is_power_of_two() && domain_leaves >= count);
        let mask = domain_leaves - 1;
        let mut out = Vec::with_capacity(count);
        while out.len() < count {
            let blk = self.step(&[]);
            for j in 0..6 {
                if out.len() >= count {
                    break;
                }
                let off = 32 + 16 * j;
                let u = u64::from_le_bytes(blk[off..off + 8].try_into().unwrap());
                let idx = (u as usize) & mask;
                if !out.contains(&idx) {
                    out.push(idx);
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::P;
    use sha3::{Digest, Keccak256};

    #[test]
    fn sponge_domain_and_zero_xor_padding_boundaries() {
        let mut sp = SpongeTranscript::new_stage2_p128().with_tracing();
        let expected_init: [u8; 32] = Keccak256::digest(STAGE2_DOMAIN).into();
        assert_eq!(sp.state, expected_init);

        // Test payload lengths 0, 1, 32, 96, and exact max 103 bytes.
        for len in [0usize, 1, 32, 96, 103] {
            let prev = sp.state;
            let payload: Vec<u8> = (0..len).map(|i| (i as u8).wrapping_mul(37).wrapping_add(5)).collect();
            let out = sp.step(&payload);

            // Reference block with 10*1 padding and zero capacity.
            let mut blk = [0u8; 136];
            blk[0..32].copy_from_slice(&prev);
            blk[32..32 + len].copy_from_slice(&payload);
            blk[32 + len] = 0x01;
            blk[135] |= 0x80;

            let mut lanes = [0u64; 25];
            for i in 0..17 {
                lanes[i] = u64::from_le_bytes(blk[8 * i..8 * i + 8].try_into().unwrap());
            }
            let in_lanes_ref = lanes;
            keccak256::keccak_f(&mut lanes);
            let mut out_ref = [0u8; 136];
            for i in 0..17 {
                out_ref[8 * i..8 * i + 8].copy_from_slice(&lanes[i].to_le_bytes());
            }
            assert_eq!(out, out_ref);
            assert_eq!(sp.state, out_ref[0..32]);

            let ev = sp.trace().unwrap().last().unwrap();
            assert_eq!(ev.in_lanes, in_lanes_ref);
            assert_eq!(ev.in_lanes[17..25], [0u64; 8]);
            assert_eq!(ev.out_lanes, lanes);
            assert_eq!(ev.in_136, blk);
            assert_eq!(ev.out_136, out_ref);
            assert_eq!(ev.payload_len as usize, len);
        }
    }

    #[test]
    fn sponge_solinas_challenge_extraction_exact() {
        let mut sp = SpongeTranscript::new_stage2_p128();
        let out = sp.step(b"challenge-test");
        let two128_mod_p = (u128::MAX - P) + 1;
        assert_eq!(two128_mod_p, C_SOLINAS);

        for j in 0..3 {
            let base = 32 + 32 * j;
            let d_lo = u128::from_le_bytes(out[base..base + 16].try_into().unwrap());
            let d_hi = u128::from_le_bytes(out[base + 16..base + 32].try_into().unwrap());
            // Exact overflow-free schoolbook mod P using (d_lo % P + C * (d_hi % P)) % P
            let d_hi_mod = d_hi % P;
            let hi_hi = d_hi_mod >> 64;
            let hi_lo = d_hi_mod as u64 as u128;
            let mut sh = (hi_hi * C_SOLINAS) % P;
            for _ in 0..64 {
                sh = if sh >= P - sh { sh - (P - sh) } else { sh + sh };
            }
            let lo_term = (hi_lo * C_SOLINAS) % P;
            let prod = if sh >= P - lo_term {
                sh - (P - lo_term)
            } else {
                sh + lo_term
            };
            let d_lo_mod = d_lo % P;
            let sum = if d_lo_mod >= P - prod {
                d_lo_mod - (P - prod)
            } else {
                d_lo_mod + prod
            };
            let want = P128(sum);
            assert_eq!(SpongeTranscript::extract_p128(&out, j), want);
        }
    }

    #[test]
    fn sponge_pow_matches_sha3_and_lane4_mask() {
        for pow_bits in [1usize, 8, 16, 20] {
            let mut p = SpongeTranscript::new_stage2_p128().with_tracing();
            p.step_absorb_bytes32(&[0x42u8; 32]);
            let mut v = p.clone();
            v.take_trace();
            v.enable_trace();

            let state_before = p.state;
            let nonce = p.prove_pow(pow_bits);
            assert!(v.step_pow(nonce, pow_bits));
            assert_eq!(p.state, v.state);
            assert_eq!(p.trace().unwrap().last(), v.trace().unwrap().last());

            // Verify raw block against Keccak-f and lane 4 mask directly.
            let ev = p.trace().unwrap().last().unwrap();
            assert_eq!(ev.kind, KeccakEventKind::SpongePow);
            assert_eq!(&ev.in_136[0..32], &state_before);
            assert_eq!(&ev.in_136[32..40], &nonce.to_le_bytes());
            let mask = (1u64 << pow_bits) - 1;
            assert_eq!(ev.out_lanes[4] & mask, 0);

            // Wrong nonce must fail (at least one nearby nonce fails).
            let mut bad_found = false;
            for delta in 1..64u64 {
                let mut v2 = SpongeTranscript::new_stage2_p128();
                v2.state = state_before;
                if !v2.step_pow(nonce ^ delta, pow_bits) {
                    bad_found = true;
                    break;
                }
            }
            assert!(bad_found);
        }
    }

    #[test]
    fn sponge_query_indices_pairwise_distinct_and_bounded() {
        let mut sp = SpongeTranscript::new_stage2_p128();
        for &(count, dom) in &[(18usize, 1 << 26), (15, 1 << 23), (8, 1 << 17), (16, 16)] {
            let idxs = sp.step_squeeze_query_indices(count, dom);
            assert_eq!(idxs.len(), count);
            for i in 0..count {
                assert!(idxs[i] < dom);
                for j in (i + 1)..count {
                    assert_ne!(idxs[i], idxs[j]);
                }
            }
        }
    }

    #[test]
    fn record_keccak256_matches_sha3_all_boundary_lengths() {
        for len in [0usize, 1, 64, 128, 135, 136, 137, 255, 256, 271, 272, 273] {
            let data: Vec<u8> = (0..len).map(|i| (i as u8).wrapping_mul(131).wrapping_add(7)).collect();
            let mut trace = Some(Vec::new());
            let got = record_keccak256(&mut trace, KeccakEventKind::GenericKeccak, &data);
            let want: [u8; 32] = Keccak256::digest(&data).into();
            assert_eq!(got, want, "record_keccak256 mismatch at len={len}");
            let expected_blocks = (len / 136) + 1;
            assert_eq!(trace.unwrap().len(), expected_blocks);
        }
    }
}
