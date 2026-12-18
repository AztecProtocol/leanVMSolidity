use keccak256::{RATE, STATE_LANES, first_nonce, keccak_f};
use primitives::field::F192;

/// Number of `u64` lanes in Keccak-256 rate (136 bytes = 17 lanes).
const RATE_LANES: usize = RATE / 8;
const DS_ABSORB_SQUEEZE: u8 = 0x01;
const DS_POW: u8 = 0x04;

/// Duplex Keccak-256 sponge with byte-aligned 136-byte rate and explicit `keccak_f` call tracking.
///
/// Every `F192` scalar absorbs as 24 LE bytes (`c0, c1, c2`), fitting 5.66 scalars per `keccak_f`!
#[derive(Clone, Debug)]
pub struct Sponge {
    state: [u64; STATE_LANES],
    buf: [u8; RATE],
    pos: usize,
    pub keccak_f_calls: usize,
}

impl Sponge {
    pub fn new(domain: &[u8], expected_s1_vk: &[u8; 32], pub_in: &[F192; 2]) -> Self {
        let mut s = Self {
            state: [0u64; STATE_LANES],
            buf: [0u8; RATE],
            pos: 0,
            keccak_f_calls: 0,
        };
        s.absorb_bytes(domain);
        s.absorb_bytes(expected_s1_vk);
        for &w in pub_in {
            s.absorb_scalar(w);
        }
        s
    }

    #[inline]
    fn permute(&mut self) {
        for (i, chunk) in self.buf.chunks_exact(8).enumerate() {
            self.state[i] ^= u64::from_le_bytes(chunk.try_into().unwrap());
        }
        self.buf.fill(0);
        self.pos = 0;
        keccak_f(&mut self.state);
        self.keccak_f_calls += 1;
    }

    pub fn absorb_bytes(&mut self, bytes: &[u8]) {
        let mut idx = 0;
        while idx < bytes.len() {
            let take = (RATE - self.pos).min(bytes.len() - idx);
            self.buf[self.pos..self.pos + take].copy_from_slice(&bytes[idx..idx + take]);
            self.pos += take;
            idx += take;
            if self.pos == RATE {
                self.permute();
            }
        }
    }

    #[inline]
    pub fn absorb_bytes32(&mut self, x: &[u8; 32]) {
        self.absorb_bytes(x);
    }

    #[inline]
    pub fn absorb_scalar(&mut self, x: F192) {
        self.absorb_bytes(&x.c0.to_le_bytes());
        self.absorb_bytes(&x.c1.to_le_bytes());
        self.absorb_bytes(&x.c2.to_le_bytes());
    }

    #[inline]
    pub fn absorb_scalars(&mut self, xs: &[F192]) {
        for &x in xs {
            self.absorb_scalar(x);
        }
    }

    #[inline]
    pub fn absorb_u64(&mut self, v: u64) {
        self.absorb_bytes(&v.to_le_bytes());
    }

    pub fn sample(&mut self) -> F192 {
        self.buf[self.pos] ^= DS_ABSORB_SQUEEZE;
        self.buf[RATE - 1] ^= 0x80;
        self.permute();
        F192::new(self.state[0], self.state[1], self.state[2])
    }

    pub fn samples(&mut self, n: usize) -> Vec<F192> {
        // Pack up to 5 F192s (120 bytes <= 136 bytes) per permutation when squeezing a batch!
        let mut out = Vec::with_capacity(n);
        let mut rem = n;
        while rem > 0 {
            self.buf[self.pos] ^= DS_ABSORB_SQUEEZE;
            self.buf[RATE - 1] ^= 0x80;
            self.permute();
            let take = rem.min(5);
            for k in 0..take {
                out.push(F192::new(
                    self.state[3 * k],
                    self.state[3 * k + 1],
                    self.state[3 * k + 2],
                ));
            }
            rem -= take;
        }
        out
    }

    /// Search `nonce` using AVX2/AVX-512 `keccak256::first_nonce` in parallel via `parallel::find_first`.
    pub fn grind_pow(&mut self, bits: u32) -> u64 {
        if bits == 0 {
            return 0;
        }
        assert!(bits < 64);
        if self.pos > 0 {
            self.buf[self.pos] ^= DS_POW;
            self.buf[RATE - 1] ^= 0x80;
            self.permute();
        }
        let mut template = self.state;
        template[0] ^= DS_POW as u64;
        template[RATE_LANES - 1] ^= 0x80u64 << 56;
        let mask = (1u64 << bits) - 1;
        const BATCH: u64 = 1024;
        let nonce = if bits < 12 {
            (0u64..).find_map(|b| first_nonce(&template, 4, b * BATCH..(b + 1) * BATCH, 0, mask))
        } else {
            let window = (1u64 << (bits.min(28) - 2)).div_ceil(BATCH);
            (0u64..).step_by(window as usize).find_map(|w| {
                parallel::find_first(window as usize, |i| {
                    let b = w + i as u64;
                    first_nonce(&template, 4, b * BATCH..(b + 1) * BATCH, 0, mask).is_some()
                })
                .and_then(|i| {
                    let b = w + i as u64;
                    first_nonce(&template, 4, b * BATCH..(b + 1) * BATCH, 0, mask)
                })
            })
        }
        .expect("pow nonce exists");
        template[4] ^= nonce;
        keccak_f(&mut template);
        self.keccak_f_calls += 1;
        debug_assert_eq!(template[0] & mask, 0);
        self.state = template;
        nonce
    }

    pub fn verify_pow(&mut self, bits: u32, nonce: u64) -> Result<(), &'static str> {
        if bits == 0 {
            return Ok(());
        }
        if self.pos > 0 {
            self.buf[self.pos] ^= DS_POW;
            self.buf[RATE - 1] ^= 0x80;
            self.permute();
        }
        let mut template = self.state;
        template[0] ^= DS_POW as u64;
        template[RATE_LANES - 1] ^= 0x80u64 << 56;
        template[4] ^= nonce;
        keccak_f(&mut template);
        self.keccak_f_calls += 1;
        if (template[0] & ((1u64 << bits) - 1)) != 0 {
            return Err("pow grinding failed");
        }
        self.state = template;
        Ok(())
    }

    /// Sample `count` distinct sorted query indices in `0..2^depth`.
    pub fn sample_queries(&mut self, depth: usize, count: usize) -> Vec<usize> {
        let mask = (1usize << depth) - 1;
        let mut seen = std::collections::BTreeSet::new();
        while seen.len() < count {
            self.buf[self.pos] ^= DS_ABSORB_SQUEEZE;
            self.buf[RATE - 1] ^= 0x80;
            self.permute();
            // Up to 4 u64 lanes from the 256-bit digest window (same security as 32-byte squeeze)
            for &lane in &self.state[..4] {
                if seen.len() >= count {
                    break;
                }
                seen.insert((lane as usize) & mask);
            }
        }
        seen.into_iter().collect()
    }
}

pub struct ProverTranscript {
    pub sponge: Sponge,
    pub proof: Vec<u8>,
}

impl ProverTranscript {
    pub fn new(domain: &[u8], expected_s1_vk: &[u8; 32], pub_in: &[F192; 2]) -> Self {
        Self {
            sponge: Sponge::new(domain, expected_s1_vk, pub_in),
            proof: Vec::with_capacity(64 * 1024),
        }
    }

    pub fn add_bytes32(&mut self, d: &[u8; 32]) {
        self.sponge.absorb_bytes32(d);
        self.proof.extend_from_slice(d);
    }

    pub fn add_scalar(&mut self, x: F192) {
        self.sponge.absorb_scalar(x);
        self.proof.extend_from_slice(&x.c0.to_le_bytes());
        self.proof.extend_from_slice(&x.c1.to_le_bytes());
        self.proof.extend_from_slice(&x.c2.to_le_bytes());
    }

    pub fn add_scalars(&mut self, xs: &[F192]) {
        for &x in xs {
            self.add_scalar(x);
        }
    }

    pub fn add_u64(&mut self, v: u64) {
        self.sponge.absorb_u64(v);
        self.proof.extend_from_slice(&v.to_le_bytes());
    }

    pub fn add_raw_bytes(&mut self, b: &[u8]) {
        self.proof.extend_from_slice(b);
    }

    pub fn sample(&mut self) -> F192 {
        self.sponge.sample()
    }

    pub fn samples(&mut self, n: usize) -> Vec<F192> {
        self.sponge.samples(n)
    }

    pub fn grind_pow(&mut self, bits: u32) -> u64 {
        let nonce = self.sponge.grind_pow(bits);
        self.proof.extend_from_slice(&nonce.to_le_bytes());
        nonce
    }

    pub fn sample_queries(&mut self, depth: usize, count: usize) -> Vec<usize> {
        self.sponge.sample_queries(depth, count)
    }
}

pub struct VerifierTranscript<'a> {
    pub sponge: Sponge,
    proof: &'a [u8],
    pub pos: usize,
}

impl<'a> VerifierTranscript<'a> {
    pub fn new(domain: &[u8], expected_s1_vk: &[u8; 32], pub_in: &[F192; 2], proof: &'a [u8]) -> Self {
        Self {
            sponge: Sponge::new(domain, expected_s1_vk, pub_in),
            proof,
            pos: 0,
        }
    }

    pub fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], &'static str> {
        let end = self.pos.checked_add(n).ok_or("proof overflow")?;
        if end > self.proof.len() {
            return Err("proof exhausted");
        }
        let s = &self.proof[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    pub fn next_bytes32(&mut self) -> Result<[u8; 32], &'static str> {
        let s = self.read_bytes(32)?;
        let out: [u8; 32] = s.try_into().unwrap();
        self.sponge.absorb_bytes32(&out);
        Ok(out)
    }

    pub fn next_scalar(&mut self) -> Result<F192, &'static str> {
        let s = self.read_bytes(24)?;
        let c0 = u64::from_le_bytes(s[0..8].try_into().unwrap());
        let c1 = u64::from_le_bytes(s[8..16].try_into().unwrap());
        let c2 = u64::from_le_bytes(s[16..24].try_into().unwrap());
        let x = F192::new(c0, c1, c2);
        self.sponge.absorb_scalar(x);
        Ok(x)
    }

    pub fn next_scalars(&mut self, n: usize) -> Result<Vec<F192>, &'static str> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.next_scalar()?);
        }
        Ok(out)
    }

    pub fn next_u64(&mut self) -> Result<u64, &'static str> {
        let s = self.read_bytes(8)?;
        let v = u64::from_le_bytes(s.try_into().unwrap());
        self.sponge.absorb_u64(v);
        Ok(v)
    }

    pub fn sample(&mut self) -> F192 {
        self.sponge.sample()
    }

    pub fn samples(&mut self, n: usize) -> Vec<F192> {
        self.sponge.samples(n)
    }

    pub fn verify_pow(&mut self, bits: u32) -> Result<(), &'static str> {
        let s = self.read_bytes(8)?;
        let nonce = u64::from_le_bytes(s.try_into().unwrap());
        self.sponge.verify_pow(bits, nonce)
    }

    pub fn sample_queries(&mut self, depth: usize, count: usize) -> Vec<usize> {
        self.sponge.sample_queries(depth, count)
    }

    pub fn finish(&self) -> Result<(), &'static str> {
        if self.pos != self.proof.len() {
            return Err("trailing proof bytes");
        }
        Ok(())
    }
}
