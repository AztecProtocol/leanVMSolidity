use core::fmt;
use core::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// Stage 2 Solinas 128-bit prime: `P = 2^128 - 9 * 2^32 + 1`.
pub const P: u128 = 0xfffffffffffffffffffffff700000001;

/// Solinas reduction constant: `C = 2^128 - P = 9 * 2^32 - 1 = 0x8ffffffff`.
pub const C: u64 = 0x8ffffffff;

/// Multiplicative generator of `F_P^*`.
pub const GENERATOR_U128: u128 = 3;

/// Primitive `2^32`-th root of unity: `3^((P - 1) / 2^32) mod P`.
pub const OMEGA_32_U128: u128 = 0x0c368304ae2a8df0f6d4a0e8a19262da;

/// `P128` prime field element stored in canonical `[0, P)` representation.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct P128(pub u128);

impl P128 {
    pub const ZERO: Self = Self(0);
    pub const ONE: Self = Self(1);
    pub const TWO: Self = Self(2);
    pub const NEG_ONE: Self = Self(P - 1);
    pub const GENERATOR: Self = Self(GENERATOR_U128);
    pub const OMEGA_32: Self = Self(OMEGA_32_U128);

    #[inline(always)]
    pub const fn new(val: u128) -> Self {
        Self(if val >= P { val - P } else { val })
    }

    #[inline(always)]
    pub const fn from_u64(val: u64) -> Self {
        Self(val as u128)
    }

    #[inline(always)]
    pub const fn from_u128(val: u128) -> Self {
        Self::new(val)
    }

    #[inline(always)]
    pub const fn as_u128(self) -> u128 {
        self.0
    }

    #[inline(always)]
    pub const fn is_zero(self) -> bool {
        self.0 == 0
    }

    #[inline(always)]
    pub const fn add_p128(self, rhs: Self) -> Self {
        let (s1, c1) = self.0.overflowing_add(rhs.0);
        // If c1, a + b <= 2*(P - 1) = 2^128 + P - C - 2, so s1 <= P - C - 2.
        // Adding C produces s2 <= P - 2 < P without overflow.
        let s2 = s1.wrapping_add(if c1 { C as u128 } else { 0 });
        if s2 >= P {
            Self(s2.wrapping_add(C as u128))
        } else {
            Self(s2)
        }
    }

    #[inline(always)]
    pub const fn sub_p128(self, rhs: Self) -> Self {
        let (d, borrow) = self.0.overflowing_sub(rhs.0);
        // If borrow, d = 2^128 + a - b in [C + 1, 2^128 - 1], so d - C in [1, P - 1].
        Self(d.wrapping_sub(if borrow { C as u128 } else { 0 }))
    }

    #[inline(always)]
    pub const fn neg_p128(self) -> Self {
        if self.0 == 0 {
            Self::ZERO
        } else {
            Self(P - self.0)
        }
    }

    /// Exact reduction of an arbitrary 256-bit unsigned integer `(hi << 128) + lo mod P`.
    #[inline(always)]
    pub const fn reduce_u256(hi: u128, lo: u128) -> Self {
        let c = C as u128;
        let h0 = hi as u64 as u128;
        let h1 = (hi >> 64) as u64 as u128;

        let t0 = h0 * c; // < 2^100
        let t1 = h1 * c; // < 2^100

        let t1_hi = t1 >> 64; // < 2^36
        let t1_lo = t1 << 64;

        let (s1, c1) = lo.overflowing_add(t0);
        let (s2, c2) = s1.overflowing_add(t1_lo);
        let extra = (t1_hi + (c1 as u128) + (c2 as u128)) * c; // < 2^73

        let (s3, c3) = s2.overflowing_add(extra);
        // If c3, s3 < extra < 2^73, so s3 + c cannot overflow 2^128.
        let s4 = s3 + (c3 as u128) * c;
        if s4 >= P {
            Self(s4 - P)
        } else {
            Self(s4)
        }
    }

    #[inline(always)]
    pub const fn mul_p128(self, rhs: Self) -> Self {
        let a0 = self.0 as u64 as u128;
        let a1 = (self.0 >> 64) as u64 as u128;
        let b0 = rhs.0 as u64 as u128;
        let b1 = (rhs.0 >> 64) as u64 as u128;

        let p00 = a0 * b0;
        let p01 = a0 * b1;
        let p10 = a1 * b0;
        let p11 = a1 * b1;

        let (mid, mid_c) = p01.overflowing_add(p10);
        let (lo, c1) = p00.overflowing_add(mid << 64);
        let hi = p11 + (mid >> 64) + ((mid_c as u128) << 64) + (c1 as u128);
        Self::reduce_u256(hi, lo)
    }

    #[inline(always)]
    pub const fn square(self) -> Self {
        let a0 = self.0 as u64 as u128;
        let a1 = (self.0 >> 64) as u64 as u128;
        let p00 = a0 * a0;
        let p01 = a0 * a1;
        let p11 = a1 * a1;

        let mid = p01 << 1;
        let mid_c = p01 >> 127;
        let (lo, c1) = p00.overflowing_add(mid << 64);
        let hi = p11 + (mid >> 64) + (mid_c << 64) + (c1 as u128);
        Self::reduce_u256(hi, lo)
    }

    #[inline(always)]
    pub const fn sq_n(mut self, mut n: usize) -> Self {
        while n > 0 {
            self = self.square();
            n -= 1;
        }
        self
    }

    #[inline]
    pub const fn pow_u128(self, mut exp: u128) -> Self {
        let mut base = self;
        let mut acc = Self::ONE;
        while exp > 0 {
            if (exp & 1) != 0 {
                acc = acc.mul_p128(base);
            }
            exp >>= 1;
            if exp > 0 {
                base = base.square();
            }
        }
        acc
    }

    #[inline]
    pub fn pow_u64(self, exp: u64) -> Self {
        self.pow_u128(exp as u128)
    }

    /// Multiplicative inverse via addition chain for `P - 2 = 0xfffffffffffffffffffffff6ffffffff`
    /// (`92` ones, `0110`, `32` ones). Returns `0` for `0`.
    #[inline]
    pub const fn inv(self) -> Self {
        if self.0 == 0 {
            return Self::ZERO;
        }
        let x1 = self;
        let x2 = x1.square().mul_p128(x1);
        let x4 = x2.sq_n(2).mul_p128(x2);
        let x8 = x4.sq_n(4).mul_p128(x4);
        let x16 = x8.sq_n(8).mul_p128(x8);
        let x32 = x16.sq_n(16).mul_p128(x16);
        let x64 = x32.sq_n(32).mul_p128(x32);

        // 64 + 16 + 8 + 4 = 92 ones
        let x80 = x64.sq_n(16).mul_p128(x16);
        let x88 = x80.sq_n(8).mul_p128(x8);
        let x92 = x88.sq_n(4).mul_p128(x4);

        // Append `0110` (`x^6 = x2^2`), then 32 ones (`x32`)
        let x6 = x2.square();
        let t = x92.sq_n(4).mul_p128(x6);
        t.sq_n(32).mul_p128(x32)
    }

    /// Montgomery batch inversion in place (leaves `0` as `0`).
    pub fn batch_inv(xs: &mut [Self]) {
        let n = xs.len();
        if n == 0 {
            return;
        }
        let mut prefix = Vec::with_capacity(n);
        let mut acc = Self::ONE;
        for &x in xs.iter() {
            prefix.push(acc);
            if !x.is_zero() {
                acc = acc.mul_p128(x);
            }
        }
        let mut inv_acc = acc.inv();
        for i in (0..n).rev() {
            let x = xs[i];
            if !x.is_zero() {
                xs[i] = prefix[i].mul_p128(inv_acc);
                inv_acc = inv_acc.mul_p128(x);
            }
        }
    }

    #[inline(always)]
    pub const fn to_be16(self) -> [u8; 16] {
        self.0.to_be_bytes()
    }

    #[inline(always)]
    pub const fn from_be16_canonical(bytes: &[u8; 16]) -> Option<Self> {
        let v = u128::from_be_bytes(*bytes);
        if v < P {
            Some(Self(v))
        } else {
            None
        }
    }

    #[inline(always)]
    pub const fn to_le16(self) -> [u8; 16] {
        self.0.to_le_bytes()
    }

    #[inline(always)]
    pub const fn from_le16_canonical(bytes: &[u8; 16]) -> Option<Self> {
        let v = u128::from_le_bytes(*bytes);
        if v < P {
            Some(Self(v))
        } else {
            None
        }
    }

    /// Exact `u256_from_be_bytes(bytes) % P` matching EVM `mod(word, P128)`.
    #[inline(always)]
    pub const fn from_be32_mod(bytes: &[u8; 32]) -> Self {
        let hi = u128::from_be_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        let lo = u128::from_be_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
            bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30], bytes[31],
        ]);
        Self::reduce_u256(hi, lo)
    }

    #[inline(always)]
    pub const fn root_of_unity(log_n: usize) -> Self {
        assert!(log_n <= 32, "2-adicity of P128 is 32");
        ROOTS_OF_UNITY[log_n]
    }

    #[inline(always)]
    pub const fn inv_root_of_unity(log_n: usize) -> Self {
        assert!(log_n <= 32, "2-adicity of P128 is 32");
        INV_ROOTS_OF_UNITY[log_n]
    }

    #[inline(always)]
    pub const fn inv_two_pow(log_n: usize) -> Self {
        assert!(log_n <= 32);
        INV_TWO_POWERS[log_n]
    }
}

const fn build_roots() -> [P128; 33] {
    let mut out = [P128::ONE; 33];
    out[32] = P128::OMEGA_32;
    let mut i = 32;
    while i > 0 {
        i -= 1;
        out[i] = out[i + 1].square();
    }
    out[0] = P128::ONE;
    out
}

const fn build_inv_roots() -> [P128; 33] {
    let mut out = [P128::ONE; 33];
    out[32] = P128::OMEGA_32.inv();
    let mut i = 32;
    while i > 0 {
        i -= 1;
        out[i] = out[i + 1].square();
    }
    out[0] = P128::ONE;
    out
}

const fn build_inv_two_powers() -> [P128; 33] {
    let inv2 = P128::TWO.inv();
    let mut out = [P128::ONE; 33];
    let mut i = 1;
    while i <= 32 {
        out[i] = out[i - 1].mul_p128(inv2);
        i += 1;
    }
    out
}

pub const ROOTS_OF_UNITY: [P128; 33] = build_roots();
pub const INV_ROOTS_OF_UNITY: [P128; 33] = build_inv_roots();
pub const INV_TWO_POWERS: [P128; 33] = build_inv_two_powers();

impl fmt::Display for P128 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "0x{:032x}", self.0)
    }
}

impl From<u64> for P128 {
    #[inline(always)]
    fn from(v: u64) -> Self {
        Self::from_u64(v)
    }
}

impl From<u128> for P128 {
    #[inline(always)]
    fn from(v: u128) -> Self {
        Self::from_u128(v)
    }
}

impl Add for P128 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        self.add_p128(rhs)
    }
}

impl AddAssign for P128 {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        *self = self.add_p128(rhs);
    }
}

impl Sub for P128 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        self.sub_p128(rhs)
    }
}

impl SubAssign for P128 {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        *self = self.sub_p128(rhs);
    }
}

impl Mul for P128 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        self.mul_p128(rhs)
    }
}

impl MulAssign for P128 {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        *self = self.mul_p128(rhs);
    }
}

impl Neg for P128 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        self.neg_p128()
    }
}

/// Evaluate multilinear polynomial `evals` (length `2^vars`, LSB variable ordering:
/// bit 0 selects `point_lsb[0]`, matching `r[0] -> fold0` pairing in WHIR) at `point_lsb`.
pub fn eval_multilinear_lsb(evals: &[P128], point_lsb: &[P128]) -> P128 {
    let n = evals.len();
    assert_eq!(n, 1usize << point_lsb.len());
    if n == 1 {
        return evals[0];
    }
    let mut cur: Vec<P128> = evals.to_vec();
    for &r in point_lsb {
        let half = cur.len() >> 1;
        for i in 0..half {
            let a = cur[2 * i];
            let b = cur[2 * i + 1];
            cur[i] = a + r * (b - a);
        }
        cur.truncate(half);
    }
    cur[0]
}

/// Evaluate univariate polynomial in monomial basis `coeffs[0] + coeffs[1]*x + ...` via Horner's method.
#[inline]
pub fn eval_univariate_horner(coeffs: &[P128], x: P128) -> P128 {
    let mut acc = P128::ZERO;
    for &c in coeffs.iter().rev() {
        acc = acc * x + c;
    }
    acc
}

/// Evaluate multilinear polynomial in coefficient basis (`c[mask] * prod_{i in mask} x_i`).
pub fn eval_multilinear_coeffs_lsb(coeffs: &[P128], point_lsb: &[P128]) -> P128 {
    let n = coeffs.len();
    assert_eq!(n, 1usize << point_lsb.len());
    if n == 1 {
        return coeffs[0];
    }
    let mut cur = coeffs.to_vec();
    for &r in point_lsb {
        let half = cur.len() >> 1;
        for i in 0..half {
            cur[i] = cur[2 * i] + r * cur[2 * i + 1];
        }
        cur.truncate(half);
    }
    cur[0]
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    // Exact 256-bit unsigned integer mod P reference using 4x u64 limbs (long division bit-by-bit).
    fn ref_reduce_u256(hi: u128, lo: u128) -> u128 {
        let mut rem: u128 = 0;
        for bit in (0..256).rev() {
            let b = if bit >= 128 {
                (hi >> (bit - 128)) & 1
            } else {
                (lo >> bit) & 1
            };
            // rem = 2 * rem + b (note rem < P < 2^128, so 2*rem + b < 2^129)
            let carry = rem >> 127;
            rem = (rem << 1) | b;
            if carry != 0 || rem >= P {
                rem = rem.wrapping_sub(P);
            }
        }
        rem
    }

    fn ref_mul_u128(a: u128, b: u128) -> u128 {
        let a0 = a as u64 as u128;
        let a1 = (a >> 64) as u64 as u128;
        let b0 = b as u64 as u128;
        let b1 = (b >> 64) as u64 as u128;
        let p00 = a0 * b0;
        let p01 = a0 * b1;
        let p10 = a1 * b0;
        let p11 = a1 * b1;
        let (mid, mid_c) = p01.overflowing_add(p10);
        let (lo, c1) = p00.overflowing_add(mid << 64);
        let hi = p11 + (mid >> 64) + ((mid_c as u128) << 64) + (c1 as u128);
        ref_reduce_u256(hi, lo)
    }

    #[test]
    fn test_p128_constants_and_roots() {
        assert_eq!(P.wrapping_add(C as u128), 0);
        // 3^((P - 1) / 2^32) == OMEGA_32
        let exp = (P - 1) >> 32;
        assert_eq!(P128::GENERATOR.pow_u128(exp), P128::OMEGA_32);

        // Verify order of omega_32 is exactly 2^32
        assert_eq!(P128::root_of_unity(32), P128::OMEGA_32);
        assert_eq!(
            P128::root_of_unity(27).as_u128(),
            0x5b05822eb21eb75493ef7db1c4d914bb
        );
        assert_eq!(P128::root_of_unity(1), P128::NEG_ONE);
        assert_eq!(P128::root_of_unity(0), P128::ONE);
        assert_ne!(P128::root_of_unity(31), P128::ONE);
        assert_eq!(P128::OMEGA_32.pow_u128(1u128 << 31), P128::NEG_ONE);
        assert_eq!(P128::OMEGA_32.pow_u128(1u128 << 32), P128::ONE);
        assert_eq!(P128::root_of_unity(31).square(), P128::root_of_unity(30));

        for i in 0..=32 {
            assert_eq!(P128::root_of_unity(i) * P128::inv_root_of_unity(i), P128::ONE);
            let two_pow = P128(1u128 << i);
            assert_eq!(two_pow * P128::inv_two_pow(i), P128::ONE);
        }
    }

    #[test]
    fn test_p128_100k_and_edge_mul_reduce() {
        let mut rng = StdRng::seed_from_u64(0x5eed_1280);
        let edges = [
            0u128,
            1,
            2,
            3,
            C as u128,
            (C as u128) + 1,
            1u128 << 64,
            1u128 << 96,
            (1u128 << 64) - 1,
            (1u128 << 96) - 1,
            P - 1,
            P - 2,
            P - (C as u128),
        ];

        for &a in &edges {
            for &b in &edges {
                let got = (P128::new(a) * P128::new(b)).as_u128();
                let exp = ref_mul_u128(a % P, b % P);
                assert_eq!(got, exp, "edge mul failed: {a:#x} * {b:#x}");

                let am = a % P;
                let bm = b % P;
                let (s_wrap, s_carry) = am.overflowing_add(bm);
                let sum_got = (P128::new(a) + P128::new(b)).as_u128();
                assert_eq!(sum_got, ref_reduce_u256(s_carry as u128, s_wrap));
                assert_eq!(
                    P128::new(a) + P128::new(b) - P128::new(b),
                    P128::new(a)
                );
            }
        }

        // Test reduce_u256 on full 256-bit edges including all-ones
        for &(hi, lo) in &[
            (u128::MAX, u128::MAX),
            (P, P),
            (P - 1, P - 1),
            (u128::MAX, 0),
            (0, u128::MAX),
            (1u128 << 96, 1u128 << 64),
        ] {
            let mut be = [0u8; 32];
            be[..16].copy_from_slice(&hi.to_be_bytes());
            be[16..].copy_from_slice(&lo.to_be_bytes());
            assert_eq!(P128::from_be32_mod(&be).as_u128(), ref_reduce_u256(hi, lo));
        }

        for _ in 0..100_000 {
            let a = rng.random::<u128>() % P;
            let b = rng.random::<u128>() % P;
            let got = (P128(a) * P128(b)).as_u128();
            let exp = ref_mul_u128(a, b);
            assert_eq!(got, exp);

            let hi = rng.random::<u128>();
            let lo = rng.random::<u128>();
            assert_eq!(P128::reduce_u256(hi, lo).as_u128(), ref_reduce_u256(hi, lo));
        }
    }

    #[test]
    fn test_p128_inv_and_batch_inv() {
        assert_eq!(P128::ZERO.inv(), P128::ZERO);
        assert_eq!(P128::ONE.inv(), P128::ONE);
        assert_eq!(P128::NEG_ONE.inv(), P128::NEG_ONE);

        let mut rng = StdRng::seed_from_u64(0xbeef_1280);
        let mut vals = Vec::with_capacity(1024);
        vals.push(P128::ZERO);
        vals.push(P128::ONE);
        vals.push(P128::NEG_ONE);
        vals.push(P128(1u128 << 64));
        vals.push(P128(1u128 << 96));
        for _ in 0..1019 {
            let v = P128(rng.random::<u128>() % P);
            vals.push(v);
            if !v.is_zero() {
                assert_eq!(v * v.inv(), P128::ONE);
            }
        }
        let orig = vals.clone();
        P128::batch_inv(&mut vals);
        for (a, b) in orig.iter().zip(vals.iter()) {
            if a.is_zero() {
                assert!(b.is_zero());
            } else {
                assert_eq!(*a * *b, P128::ONE);
            }
        }
    }
}
