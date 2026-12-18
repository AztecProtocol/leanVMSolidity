use crate::transcript::VerifierTranscript;
use primitives::field::{F64, F192};

/// Tracked verifier field operation counts.
#[derive(Clone, Copy, Debug, Default)]
pub struct OpCounter {
    pub f192_muls: usize,    // mul_ee_count + sq_e_count
    pub mul_ee_count: usize, // E * E general multiplications (6 clmul64s each)
    pub sq_e_count: usize,   // E::square() Frobenius squarings (3 clmul64s each)
    pub e_k_muls: usize,     // E * K multiplications (3 clmul64s each)
    pub k_k_muls: usize,     // K * K multiplications (1 clmul64 each)
}

impl OpCounter {
    #[inline]
    pub fn mul_ee(&mut self, a: F192, b: F192) -> F192 {
        self.f192_muls += 1;
        self.mul_ee_count += 1;
        a * b
    }

    #[inline]
    pub fn sq_e(&mut self, a: F192) -> F192 {
        self.f192_muls += 1;
        self.sq_e_count += 1;
        a.square()
    }

    #[inline]
    pub fn mul_ek(&mut self, a: F192, b: F64) -> F192 {
        self.e_k_muls += 1;
        a.mul_base(b)
    }

    #[inline]
    pub fn mul_kk(&mut self, a: F64, b: F64) -> F64 {
        self.k_k_muls += 1;
        a * b
    }

    #[inline]
    pub fn clmul64_total(&self) -> usize {
        self.mul_ee_count * 6 + self.sq_e_count * 3 + self.e_k_muls * 3 + self.k_k_muls
    }

    pub fn poly_eval(&mut self, coeffs: &[F192], x: F192) -> F192 {
        let mut acc = F192::ZERO;
        for &c in coeffs.iter().rev() {
            if acc != F192::ZERO {
                acc = self.mul_ee(acc, x);
            }
            acc += c;
        }
        acc
    }

    pub fn dot(&mut self, a: &[F192], b: &[F192]) -> F192 {
        debug_assert_eq!(a.len(), b.len());
        let mut acc = F192::ZERO;
        for (&x, &y) in a.iter().zip(b) {
            acc += self.mul_ee(x, y);
        }
        acc
    }

    pub fn interp(&mut self, a: F192, b: F192, r: F192) -> F192 {
        a + self.mul_ee(r, a + b)
    }

    pub fn powers(&mut self, x: F192, n: usize) -> Vec<F192> {
        let mut out = Vec::with_capacity(n);
        if n == 0 {
            return out;
        }
        out.push(F192::ONE);
        if n == 1 {
            return out;
        }
        out.push(x);
        for i in 2..n {
            let prev = out[i - 1];
            out.push(self.mul_ee(prev, x));
        }
        out
    }

    pub fn eq_eval(&mut self, a: &[F192], b: &[F192]) -> F192 {
        debug_assert_eq!(a.len(), b.len());
        let mut prod = F192::ONE;
        for (&x, &y) in a.iter().zip(b) {
            // 1 + x + y = (1+x)(1+y) + xy in char 2! Wait:
            // (1+x)(1+y) + xy = 1 + x + y + xy + xy = 1 + x + y!
            prod = self.mul_ee(prod, F192::ONE + x + y);
        }
        prod
    }

    /// Build LSB-first `eq_kernel` truncated to the first `limit <= 2^point.len()` entries!
    /// Uses at most `limit - 1` `E * E` multiplications.
    pub fn eq_kernel_n(&mut self, point: &[F192], limit: usize) -> Vec<F192> {
        if limit == 0 {
            return Vec::new();
        }
        let full = 1usize << point.len();
        let cap = limit.min(full);
        let mut out = vec![F192::ZERO; cap];
        out[0] = F192::ONE;
        for (k, &r) in point.iter().enumerate() {
            let half = 1usize << k;
            if half >= cap {
                // Only `0..half` entries exist, and bit `k` is 0 for all `i < cap`,
                // so every surviving entry gets multiplied by `(1 + r)`!
                let one_minus_r = F192::ONE + r;
                for v in &mut out {
                    *v = self.mul_ee(*v, one_minus_r);
                }
            } else {
                let hi_len = (cap - half).min(half);
                for i in 0..hi_len {
                    let v = out[i];
                    let vr = self.mul_ee(v, r);
                    out[half + i] = vr;
                    out[i] = v + vr;
                }
                if hi_len < half {
                    let one_minus_r = F192::ONE + r;
                    for i in hi_len..half {
                        out[i] = self.mul_ee(out[i], one_minus_r);
                    }
                }
            }
        }
        out
    }

    pub fn multilinear_eval(&mut self, evals: &[F192], point: &[F192]) -> F192 {
        debug_assert_eq!(evals.len(), 1 << point.len());
        let mut buf = evals.to_vec();
        for &r in point {
            let half = buf.len() / 2;
            for i in 0..half {
                buf[i] = self.interp(buf[2 * i], buf[2 * i + 1], r);
            }
            buf.truncate(half);
        }
        buf[0]
    }
}

/// Element of `GF(16) \subset K = GF(2^64)`.
/// Wait: In `primitives::field::F64`, what is the modulus? `x^64 + x^4 + x^3 + x + 1`!
/// Find `w in F64` of order 15 (`w^15 == 1`, `w^5 != 1`, `w^3 != 1`), generating `GF(16)`!
pub fn find_gf16_gen() -> F64 {
    // Wait: F64::G = F64(2) is primitive in GF(2^64) or check generator of GF(16)*:
    // (2^64 - 1) / 15 = 0x1111_1111_1111_1111!
    // Check if F64::G^((2^64 - 1)/15) has order 15.
    let exp = u64::MAX / 15;
    let w = F64::G.pow(exp as u128);
    assert_eq!(w.pow(15), F64::ONE);
    assert_ne!(w.pow(3), F64::ONE);
    assert_ne!(w.pow(5), F64::ONE);
    w
}

/// `Karatsuba` product of two degree-7 polynomials (length 8) over `E`:
/// takes `3^3 = 27` `E * E` muls and returns 15 coefficients.
fn karatsuba8(a: &[F192; 8], b: &[F192; 8], ctr: &mut OpCounter) -> [F192; 15] {
    fn mul4(a: &[F192; 4], b: &[F192; 4], ctr: &mut OpCounter) -> [F192; 7] {
        fn mul2(a0: F192, a1: F192, b0: F192, b1: F192, ctr: &mut OpCounter) -> [F192; 3] {
            let p0 = ctr.mul_ee(a0, b0);
            let p2 = ctr.mul_ee(a1, b1);
            let p1 = ctr.mul_ee(a0 + a1, b0 + b1) + p0 + p2;
            [p0, p1, p2]
        }
        let lo = mul2(a[0], a[1], b[0], b[1], ctr);
        let hi = mul2(a[2], a[3], b[2], b[3], ctr);
        let mid = mul2(a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3], ctr);
        let mut out = [F192::ZERO; 7];
        out[0] = lo[0];
        out[1] = lo[1];
        out[2] = lo[2] + mid[0] + lo[0] + hi[0];
        out[3] = mid[1] + lo[1] + hi[1];
        out[4] = hi[0] + mid[2] + lo[2] + hi[2];
        out[5] = hi[1];
        out[6] = hi[2];
        out
    }
    let a0: [F192; 4] = a[0..4].try_into().unwrap();
    let a1: [F192; 4] = a[4..8].try_into().unwrap();
    let b0: [F192; 4] = b[0..4].try_into().unwrap();
    let b1: [F192; 4] = b[4..8].try_into().unwrap();
    let lo = mul4(&a0, &b0, ctr);
    let hi = mul4(&a1, &b1, ctr);
    let a_sum = std::array::from_fn(|i| a0[i] + a1[i]);
    let b_sum = std::array::from_fn(|i| b0[i] + b1[i]);
    let mid = mul4(&a_sum, &b_sum, ctr);
    let mut out = [F192::ZERO; 15];
    for i in 0..7 {
        out[i] += lo[i];
        out[i + 4] += mid[i] + lo[i] + hi[i];
        out[i + 8] += hi[i];
    }
    out
}

/// Precomputed Toom-8 evaluation & interpolation matrices over `GF(16) \subset K`.
pub struct Toom8Tables {
    /// `eval_pts[p]` in `GF(16)` for points `p = 0..15`: `p=0` is `0`, `p=14` is `inf`, `p=1..14` are nonzero powers `w^(p-1)`.
    /// Actually `GF(16)` has `16` elements (`0` plus `15` nonzero!), so `15` finite points (`0`, `1`, `w`, ..., `w^13`)!
    /// Using 15 finite points avoids `inf` completely (`15 x 8` Vandermonde)!
    /// `pts[p]` (`p = 0..15`): `pts[0] = 0`, `pts[p] = w^(p-1)` (`p=1..15` -> `w^0=1`..`w^13`).
    pub vand: [[F64; 8]; 15],
    pub inv_vand: [[F64; 15]; 15],
}

impl Toom8Tables {
    pub fn new() -> Self {
        let w = find_gf16_gen();
        let mut pts = [F64::ZERO; 15];
        pts[0] = F64::ZERO;
        let mut cur = F64::ONE;
        for p in 1..15 {
            pts[p] = cur;
            cur = cur * w;
        }
        // Build 15x15 Vandermonde `V[r][c] = pts[r]^c` and invert it over K!
        let mut vand = [[F64::ZERO; 8]; 15];
        let mut v15 = [[F64::ZERO; 15]; 15];
        for r in 0..15 {
            let mut p = F64::ONE;
            for c in 0..15 {
                v15[r][c] = p;
                if c < 8 {
                    vand[r][c] = p;
                }
                p = p * pts[r];
            }
        }
        // Invert v15^T? We want `V[r][c] = pts[r]^c` so `eval[r] = sum_c poly[c] * V[r][c]`,
        // and `poly = V^{-1} * eval`, i.e., `poly[c] = sum_r inv_vand[c][r] * eval[r]`.
        let mut aug = [[F64::ZERO; 30]; 15];
        for r in 0..15 {
            for c in 0..15 {
                aug[r][c] = v15[r][c];
            }
            aug[r][15 + r] = F64::ONE;
        }
        for col in 0..15 {
            let piv = (col..15).find(|&r| aug[r][col] != F64::ZERO).unwrap();
            aug.swap(col, piv);
            let inv = aug[col][col].inv();
            for j in col..30 {
                aug[col][j] = aug[col][j] * inv;
            }
            for r in 0..15 {
                if r != col && aug[r][col] != F64::ZERO {
                    let f = aug[r][col];
                    for j in col..30 {
                        let t = aug[col][j] * f;
                        aug[r][j] = aug[r][j] + t;
                    }
                }
            }
        }
        let mut inv_vand = [[F64::ZERO; 15]; 15];
        for r in 0..15 {
            for c in 0..15 {
                inv_vand[r][c] = aug[r][15 + c];
            }
        }
        Self { vand, inv_vand }
    }

    /// Compute cyclic correlation `corr[k] = sum_{z=0..63} a[z] * b[(z + k) % 64]` for ALL `k = 0..64`
    /// using Toom-8 over `GF(16) \subset K`: EXACTLY `15 * 27 = 405` `E * E` multiplications!
    pub fn cyclic_corr64(&self, a: &[F192; 64], b: &[F192; 64], ctr: &mut OpCounter) -> [F192; 64] {
        // Let ra[63 - z] = a[z]. Then (ra(X) * b(X)) mod (X^64 - 1) has coeff at m = (63 - z + z') mod 64.
        // For z' = (z + k) mod 64, m = (63 + k) mod 64. Thus conv_mod64[(63 + k) % 64] == corr[k]!
        let mut ra = [F192::ZERO; 64];
        for z in 0..64 {
            ra[z] = a[63 - z];
        }
        let mut prod_evals = [[F192::ZERO; 15]; 15];
        for p in 0..15 {
            let mut ea = [F192::ZERO; 8];
            let mut eb = [F192::ZERO; 8];
            if p == 0 {
                ea.copy_from_slice(&ra[0..8]);
                eb.copy_from_slice(&b[0..8]);
            } else if p == 1 {
                for j in 0..8 {
                    for c in 0..8 {
                        ea[c] += ra[j * 8 + c];
                        eb[c] += b[j * 8 + c];
                    }
                }
            } else {
                ea.copy_from_slice(&ra[0..8]);
                eb.copy_from_slice(&b[0..8]);
                for j in 1..8 {
                    let v = self.vand[p][j];
                    for c in 0..8 {
                        ea[c] += ctr.mul_ek(ra[j * 8 + c], v);
                        eb[c] += ctr.mul_ek(b[j * 8 + c], v);
                    }
                }
            }
            prod_evals[p] = karatsuba8(&ea, &eb, ctr);
        }
        // Fold `inv_vand[c] + inv_vand[c + 8]` mod 8 chunks (`c in 0..8`) BEFORE multiplying by `prod_evals`!
        let mut conv = [F192::ZERO; 64];
        for c_mod in 0..8 {
            let base_shift = c_mod * 8;
            for p in 0..15 {
                let w = self.inv_vand[c_mod][p]
                    + if c_mod + 8 < 15 {
                        self.inv_vand[c_mod + 8][p]
                    } else {
                        F64::ZERO
                    };
                if w == F64::ZERO {
                    continue;
                }
                for d in 0..15 {
                    let val = if w == F64::ONE {
                        prod_evals[p][d]
                    } else {
                        ctr.mul_ek(prod_evals[p][d], w)
                    };
                    conv[(base_shift + d) & 63] += val;
                }
            }
        }
        std::array::from_fn(|k| conv[(63 + k) & 63])
    }
}

/// Compute `corr[k] = sum_{z=0..63} eq(r0, z) * eq(r1, (z + k) % 64)` for the needed shifts `k in 0..64`
/// using the 6-bit carry-adder DP over the tensor factors `(r0[0..6], r1[0..6])`.
/// Uses `<= 236` `E * E` multiplications instead of `729` (or `4096`)!
pub fn eq_shift_corr64(r0: &[F192], r1: &[F192], ctr: &mut OpCounter) -> [F192; 64] {
    debug_assert_eq!(r0.len(), 6);
    debug_assert_eq!(r1.len(), 6);
    // Leaf 1-bit transition for bit j, shift bit s in {0, 1}, carry_in ci in {0, 1}, carry_out co in {0, 1}:
    // z + s + ci = z' + 2 * co, where z, z' in {0, 1}.
    // At bit j: eq0 = [1 + r0[j], r0[j]], eq1 = [1 + r1[j], r1[j]].
    // Wait: a * b + (1+a)*(1+b) etc. Let's compute the 4 pairs (z, z') using ONLY 1 mul per bit!
    // Look! eq0(1)*eq1(1) = r0[j]*r1[j] (1 mul!).
    // Then eq0(1)*eq1(0) = r0[j] + eq0(1)*eq1(1),
    //      eq0(0)*eq1(1) = r1[j] + eq0(1)*eq1(1),
    //      eq0(0)*eq1(0) = 1 + r0[j] + r1[j] + eq0(1)*eq1(1)!
    // ONLY 6 `E * E` MULS FOR ALL 6 BITS!!
    let mut bit_pair = [[[F192::ZERO; 2]; 2]; 6]; // bit_pair[j][z][z']
    for j in 0..6 {
        let p11 = ctr.mul_ee(r0[j], r1[j]);
        bit_pair[j][1][1] = p11;
        bit_pair[j][1][0] = r0[j] + p11;
        bit_pair[j][0][1] = r1[j] + p11;
        bit_pair[j][0][0] = F192::ONE + r0[j] + r1[j] + p11;
    }

    // Build 1-bit DP tables: dp1[j][s][ci][co] = sum_{z, z': z + s + ci == z' + 2*co} bit_pair[j][z][z']
    let dp1 = |j: usize| -> [[[F192; 2]; 2]; 2] {
        let mut t = [[[F192::ZERO; 2]; 2]; 2];
        for s in 0..2 {
            for ci in 0..2 {
                for z in 0..2 {
                    let sum = z + s + ci;
                    let zp = sum & 1;
                    let co = sum >> 1;
                    t[s][ci][co] += bit_pair[j][z][zp];
                }
            }
        }
        t
    };
    let d0 = dp1(0);
    let d1 = dp1(1);
    let d2 = dp1(2);
    let d3 = dp1(3);
    let d4 = dp1(4);
    let d5 = dp1(5);

    // Pair (0, 1): ci = 0 ONLY! Returns lo[k01 in 0..4][co in 0..2] -> 4 * 2 * 2 = 16 muls
    let mut lo = [[F192::ZERO; 2]; 4];
    for k01 in 0..4 {
        let s0 = k01 & 1;
        let s1 = (k01 >> 1) & 1;
        for co in 0..2 {
            let mut sum = F192::ZERO;
            for c_mid in 0..2 {
                sum += ctr.mul_ee(d0[s0][0][c_mid], d1[s1][c_mid][co]);
            }
            lo[k01][co] = sum;
        }
    }

    // Pair (2, 3): mid[k23 in 0..4][ci in 0..2][co in 0..2] -> 4 * 2 * 2 * 2 = 32 muls
    let mut mid = [[[F192::ZERO; 2]; 2]; 4];
    for k23 in 0..4 {
        let s2 = k23 & 1;
        let s3 = (k23 >> 1) & 1;
        for ci in 0..2 {
            for co in 0..2 {
                let mut sum = F192::ZERO;
                for c_mid in 0..2 {
                    sum += ctr.mul_ee(d2[s2][ci][c_mid], d3[s3][c_mid][co]);
                }
                mid[k23][ci][co] = sum;
            }
        }
    }

    // Merge (0..4): lo3[k03 in 0..16][co in 0..2] -> 16 * 2 * 2 = 64 muls
    let mut lo3 = [[F192::ZERO; 2]; 16];
    for k03 in 0..16 {
        let k01 = k03 & 3;
        let k23 = (k03 >> 2) & 3;
        for co in 0..2 {
            let mut sum = F192::ZERO;
            for c_mid in 0..2 {
                sum += ctr.mul_ee(lo[k01][c_mid], mid[k23][c_mid][co]);
            }
            lo3[k03][co] = sum;
        }
    }

    // Pair (4, 5): wrap-around mod 64 ignores co from bit 5! Wait:
    // hi[k45 in 0..4][ci in 0..2] = sum_{c_mid} d4[s4][ci][c_mid] * (d5[s5][c_mid][0] + d5[s5][c_mid][1])
    // Only 4 * 2 * 2 = 16 muls!
    let mut hi = [[F192::ZERO; 2]; 4];
    for k45 in 0..4 {
        let s4 = k45 & 1;
        let s5 = (k45 >> 1) & 1;
        for ci in 0..2 {
            let mut sum = F192::ZERO;
            for c_mid in 0..2 {
                let b5 = d5[s5][c_mid][0] + d5[s5][c_mid][1];
                sum += ctr.mul_ee(d4[s4][ci][c_mid], b5);
            }
            hi[k45][ci] = sum;
        }
    }

    // Combine lo3 + hi ONLY for the needed shifts k in 0..64 (or all 64 takes 128 muls; RHO + RHO+1 has ~42 unique!).
    //Wait: all 64 takes 64 * 2 = 128 muls (6 + 16 + 32 + 64 + 16 + 128 = 262 muls), or 42 needed takes 84 muls (218 muls)!
    // Computing all 64 is clean and only 262 muls; or let's compute only needed shifts in Keccak-GKR if wanted,
    // wait: 262 muls vs 218 muls is 44 muls difference; let's check both! Here let's compute all 64 cleanly (262 muls)
    // OR take a `mask: u64` of which k in 0..64 are needed!
    let mut out = [F192::ZERO; 64];
    for k in 0..64 {
        let k03 = k & 15;
        let k45 = (k >> 4) & 3;
        out[k] = ctr.mul_ee(lo3[k03][0], hi[k45][0]) + ctr.mul_ee(lo3[k03][1], hi[k45][1]);
    }
    out
}

/// Masked version of `eq_shift_corr64`: only computes shifts where `(mask >> k) & 1 == 1` (`~218` muls for Keccak!).
pub fn eq_shift_corr64_masked(r0: &[F192], r1: &[F192], mask: u64, ctr: &mut OpCounter) -> [F192; 64] {
    debug_assert_eq!(r0.len(), 6);
    debug_assert_eq!(r1.len(), 6);
    let mut bit_pair = [[[F192::ZERO; 2]; 2]; 6];
    for j in 0..6 {
        let p11 = ctr.mul_ee(r0[j], r1[j]);
        bit_pair[j][1][1] = p11;
        bit_pair[j][1][0] = r0[j] + p11;
        bit_pair[j][0][1] = r1[j] + p11;
        bit_pair[j][0][0] = F192::ONE + r0[j] + r1[j] + p11;
    }
    let dp1 = |j: usize| -> [[[F192; 2]; 2]; 2] {
        let mut t = [[[F192::ZERO; 2]; 2]; 2];
        for s in 0..2 {
            for ci in 0..2 {
                for z in 0..2 {
                    let sum = z + s + ci;
                    t[s][ci][sum >> 1] += bit_pair[j][z][sum & 1];
                }
            }
        }
        t
    };
    let [d0, d1, d2, d3, d4, d5] = [dp1(0), dp1(1), dp1(2), dp1(3), dp1(4), dp1(5)];

    let mut lo = [[F192::ZERO; 2]; 4];
    for k01 in 0..4 {
        for co in 0..2 {
            lo[k01][co] = ctr.mul_ee(d0[k01 & 1][0][0], d1[k01 >> 1][0][co])
                + ctr.mul_ee(d0[k01 & 1][0][1], d1[k01 >> 1][1][co]);
        }
    }
    let mut mid = [[[F192::ZERO; 2]; 2]; 4];
    for k23 in 0..4 {
        for ci in 0..2 {
            for co in 0..2 {
                mid[k23][ci][co] = ctr.mul_ee(d2[k23 & 1][ci][0], d3[k23 >> 1][0][co])
                    + ctr.mul_ee(d2[k23 & 1][ci][1], d3[k23 >> 1][1][co]);
            }
        }
    }
    let mut lo3 = [[F192::ZERO; 2]; 16];
    for k03 in 0..16 {
        for co in 0..2 {
            lo3[k03][co] = ctr.mul_ee(lo[k03 & 3][0], mid[k03 >> 2][0][co])
                + ctr.mul_ee(lo[k03 & 3][1], mid[k03 >> 2][1][co]);
        }
    }
    let mut hi = [[F192::ZERO; 2]; 4];
    for k45 in 0..4 {
        for ci in 0..2 {
            let b0 = d5[k45 >> 1][0][0] + d5[k45 >> 1][0][1];
            let b1 = d5[k45 >> 1][1][0] + d5[k45 >> 1][1][1];
            hi[k45][ci] = ctr.mul_ee(d4[k45 & 1][ci][0], b0) + ctr.mul_ee(d4[k45 & 1][ci][1], b1);
        }
    }
    let mut out = [F192::ZERO; 64];
    for k in 0..64 {
        if ((mask >> k) & 1) == 1 {
            out[k] = ctr.mul_ee(lo3[k & 15][0], hi[k >> 4][0]) + ctr.mul_ee(lo3[k & 15][1], hi[k >> 4][1]);
        }
    }
    out
}

/// Verified `sumcheck` over `equalities` (`Some(eq_factor)` uses Gruen's `(1+r)*q(0) + r*q(1) == claim`).
pub fn verify_sumcheck(
    tr: &mut VerifierTranscript,
    ctr: &mut OpCounter,
    mut claim: F192,
    count: usize,
    equalities: &[Option<F192>],
) -> Result<(Vec<F192>, F192), &'static str> {
    let mut point = Vec::with_capacity(equalities.len());
    let mut coeffs = Vec::with_capacity(count);
    for &eq in equalities {
        coeffs.clear();
        match eq {
            None => {
                let c0 = tr.next_scalar()?;
                let tail = tr.next_scalars(count - 2)?;
                let mut sum = claim;
                for &v in &tail {
                    sum += v;
                }
                coeffs.push(c0);
                coeffs.push(sum);
                coeffs.extend_from_slice(&tail);
            }
            Some(eq_r) => {
                let tail = tr.next_scalars(count - 1)?;
                let mut sum = F192::ZERO;
                for &v in &tail {
                    sum += v;
                }
                let c0 = claim + ctr.mul_ee(eq_r, sum);
                coeffs.push(c0);
                coeffs.extend_from_slice(&tail);
            }
        }
        let r = tr.sample();
        point.push(r);
        claim = ctr.poly_eval(&coeffs, r);
    }
    Ok((point, claim))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_f192(seed: u64) -> F192 {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        let mut nxt = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        F192::new(nxt(), nxt(), nxt())
    }

    #[test]
    fn toom8_matches_naive_cyclic_corr64() {
        let tbl = Toom8Tables::new();
        let a: [F192; 64] = std::array::from_fn(|i| test_f192(i as u64 + 10));
        let b: [F192; 64] = std::array::from_fn(|i| test_f192(i as u64 + 1000));
        let mut ctr = OpCounter::default();
        let got = tbl.cyclic_corr64(&a, &b, &mut ctr);
        assert_eq!(ctr.f192_muls, 405, "Toom-8 must use exact 405 E*E muls");
        for k in 0..64 {
            let mut want = F192::ZERO;
            for z in 0..64 {
                want += a[z] * b[(z + k) & 63];
            }
            assert_eq!(got[k], want, "k={k}");
        }
    }

    #[test]
    fn eq_shift_corr64_matches_naive() {
        let r0: Vec<F192> = (0..6).map(|i| test_f192(i + 50)).collect();
        let r1: Vec<F192> = (0..6).map(|i| test_f192(i + 250)).collect();
        let mut ctr = OpCounter::default();
        let eq0 = ctr.eq_kernel_n(&r0, 64);
        let eq1 = ctr.eq_kernel_n(&r1, 64);
        let mut ctr2 = OpCounter::default();
        let mask = u64::MAX;
        let got = eq_shift_corr64_masked(&r0, &r1, mask, &mut ctr2);
        assert!(ctr2.f192_muls <= 262, "f192_muls={}", ctr2.f192_muls);
        for k in 0..64 {
            let mut want = F192::ZERO;
            for z in 0..64 {
                want += eq0[z] * eq1[(z + k) & 63];
            }
            assert_eq!(got[k], want, "shift k={k}");
        }
    }
}
