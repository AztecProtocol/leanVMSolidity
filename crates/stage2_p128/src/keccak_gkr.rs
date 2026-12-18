//! Small-value boolean Keccak-GKR (`N_PERMS = 1,024`, `PERM_VARS = 10`, `TOTAL_GKR_VARS = 20`) over `P128`.
//!
//! Matches `contracts/src/P128KeccakGkrModule.sol` (`816` `P128` scalars = `13,056 B`) bit-for-bit.

use rayon::prelude::*;

use p128_whir::field::P128;
use p128_whir::sponge::SpongeTranscript;

use crate::sumcheck_util::{eq_eval, eval_eq_lsb, verify_sumcheck_step, INV_TWO};

fn sponge_squeeze_many(sp: &mut SpongeTranscript, n: usize) -> Vec<P128> {
    let mut out = Vec::with_capacity(n);
    while out.len() + 3 <= n {
        out.extend_from_slice(&sp.step_squeeze_3());
    }
    let rem = n - out.len();
    if rem == 2 {
        let blk = sp.step(&[]);
        out.push(SpongeTranscript::extract_p128(&blk, 0));
        out.push(SpongeTranscript::extract_p128(&blk, 1));
    } else if rem == 1 {
        out.push(sp.step_squeeze_1());
    }
    out
}

fn powers_of(r: P128, n: usize) -> Vec<P128> {
    let mut out = Vec::with_capacity(n);
    let mut cur = P128::ONE;
    for _ in 0..n {
        out.push(cur);
        cur *= r;
    }
    out
}

pub const KECCAK_SEGMENTS: usize = 12;
pub const KECCAK_STATES: usize = KECCAK_SEGMENTS + 1; // 13
pub const N_PERMS: usize = 1024;
pub const PERM_VARS: usize = 10;
pub const SEG_VARS: usize = 4; // 12 segments padded to 16
pub const INST_VARS: usize = PERM_VARS + SEG_VARS; // 14
pub const N_INST: usize = 1 << INST_VARS; // 16,384
pub const Z_VARS: usize = 6; // 64 bits per lane
pub const N_Z: usize = 1 << Z_VARS; // 64
pub const TOTAL_GKR_VARS: usize = Z_VARS + INST_VARS; // 20
pub const ROUNDS_PER_SEG: usize = 24 / KECCAK_SEGMENTS; // 2

pub const RC: [u64; 24] = [
    0x0000000000000001, 0x0000000000008082, 0x800000000000808a, 0x8000000080008000,
    0x000000000000808b, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009,
    0x000000000000008a, 0x0000000000000088, 0x0000000080008009, 0x000000008000000a,
    0x000000008000808b, 0x800000000000008b, 0x8000000000008089, 0x8000000000008003,
    0x8000000000008002, 0x8000000000000080, 0x000000000000800a, 0x800000008000000a,
    0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008,
];

pub const RHO_OFFSETS: [usize; 25] = [
    0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14,
];

pub const fn pi_dst_of_src(src: usize) -> usize {
    let sx = src % 5;
    let sy = src / 5;
    let dx = sy;
    let dy = (2 * sx + 3 * sy) % 5;
    5 * dy + dx
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GkrRoundProof {
    pub chi_polys: Vec<Vec<P128>>,         // 20 rounds (len 4 for perm, len 5 for z/seg)
    pub v_bpi: [P128; 25],
    pub theta_apply_polys: Vec<Vec<P128>>, // 20 rounds (len 4)
    pub v_a_ap: [P128; 25],
    pub v_c: [P128; 5],
    pub v_crot: [P128; 5],
    pub theta_c_polys: Vec<Vec<P128>>,     // 20 rounds (len 6)
    pub v_a_c: [P128; 25],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeccakGkrProof {
    pub b_out_claim: P128,
    pub rounds: Vec<GkrRoundProof>, // 2 rounds
    pub merge_polys: Vec<Vec<P128>>, // 20 rounds (len 2)
    pub v_a_in: [P128; 25],
}

impl KeccakGkrProof {
    pub fn num_scalars(&self) -> usize {
        let mut n = 1; // b_out_claim
        for r in &self.rounds {
            n += r.chi_polys.iter().map(|v| v.len()).sum::<usize>();
            n += 25;
            n += r.theta_apply_polys.iter().map(|v| v.len()).sum::<usize>();
            n += 25 + 5 + 5;
            n += r.theta_c_polys.iter().map(|v| v.len()).sum::<usize>();
            n += 25;
        }
        n += self.merge_polys.iter().map(|v| v.len()).sum::<usize>();
        n += 25;
        n
    }

    pub fn encoded_len(&self) -> usize {
        self.num_scalars() * 16
    }

    pub fn encode_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.b_out_claim.to_be16());
        for rp in &self.rounds {
            for poly in &rp.chi_polys {
                for &s in poly {
                    out.extend_from_slice(&s.to_be16());
                }
            }
            for &s in &rp.v_bpi {
                out.extend_from_slice(&s.to_be16());
            }
            for poly in &rp.theta_apply_polys {
                for &s in poly {
                    out.extend_from_slice(&s.to_be16());
                }
            }
            for &s in &rp.v_a_ap {
                out.extend_from_slice(&s.to_be16());
            }
            for &s in &rp.v_c {
                out.extend_from_slice(&s.to_be16());
            }
            for &s in &rp.v_crot {
                out.extend_from_slice(&s.to_be16());
            }
            for poly in &rp.theta_c_polys {
                for &s in poly {
                    out.extend_from_slice(&s.to_be16());
                }
            }
            for &s in &rp.v_a_c {
                out.extend_from_slice(&s.to_be16());
            }
        }
        for poly in &self.merge_polys {
            for &s in poly {
                out.extend_from_slice(&s.to_be16());
            }
        }
        for &s in &self.v_a_in {
            out.extend_from_slice(&s.to_be16());
        }
    }

    pub fn decode_from(data: &[u8]) -> Result<(Self, usize), &'static str> {
        let mut off = 0usize;
        let read_s = |off: &mut usize| -> Result<P128, &'static str> {
            if *off + 16 > data.len() {
                return Err("unexpected EOF reading KeccakGkrProof scalar");
            }
            let arr: &[u8; 16] = data[*off..*off + 16].try_into().unwrap();
            *off += 16;
            P128::from_be16_canonical(arr).ok_or("non-canonical P128 in KeccakGkrProof")
        };
        let read_vec = |off: &mut usize, len: usize| -> Result<Vec<P128>, &'static str> {
            let mut v = Vec::with_capacity(len);
            for _ in 0..len {
                v.push(read_s(off)?);
            }
            Ok(v)
        };
        let b_out_claim = read_s(&mut off)?;
        let mut rounds = Vec::with_capacity(ROUNDS_PER_SEG);
        for _ in 0..ROUNDS_PER_SEG {
            let mut chi_polys = Vec::with_capacity(TOTAL_GKR_VARS);
            for v in 0..TOTAL_GKR_VARS {
                let len = if v < Z_VARS || v >= Z_VARS + PERM_VARS { 5 } else { 4 };
                chi_polys.push(read_vec(&mut off, len)?);
            }
            let mut v_bpi = [P128::ZERO; 25];
            for slot in &mut v_bpi {
                *slot = read_s(&mut off)?;
            }
            let mut theta_apply_polys = Vec::with_capacity(TOTAL_GKR_VARS);
            for _ in 0..TOTAL_GKR_VARS {
                theta_apply_polys.push(read_vec(&mut off, 4)?);
            }
            let mut v_a_ap = [P128::ZERO; 25];
            for slot in &mut v_a_ap {
                *slot = read_s(&mut off)?;
            }
            let mut v_c = [P128::ZERO; 5];
            for slot in &mut v_c {
                *slot = read_s(&mut off)?;
            }
            let mut v_crot = [P128::ZERO; 5];
            for slot in &mut v_crot {
                *slot = read_s(&mut off)?;
            }
            let mut theta_c_polys = Vec::with_capacity(TOTAL_GKR_VARS);
            for _ in 0..TOTAL_GKR_VARS {
                theta_c_polys.push(read_vec(&mut off, 6)?);
            }
            let mut v_a_c = [P128::ZERO; 25];
            for slot in &mut v_a_c {
                *slot = read_s(&mut off)?;
            }
            rounds.push(GkrRoundProof {
                chi_polys,
                v_bpi,
                theta_apply_polys,
                v_a_ap,
                v_c,
                v_crot,
                theta_c_polys,
                v_a_c,
            });
        }
        let mut merge_polys = Vec::with_capacity(TOTAL_GKR_VARS);
        for _ in 0..TOTAL_GKR_VARS {
            merge_polys.push(read_vec(&mut off, 2)?);
        }
        let mut v_a_in = [P128::ZERO; 25];
        for slot in &mut v_a_in {
            *slot = read_s(&mut off)?;
        }
        Ok((
            Self {
                b_out_claim,
                rounds,
                merge_polys,
                v_a_in,
            },
            off,
        ))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeccakGkrOutput {
    pub r_z_out: [P128; Z_VARS],
    pub r_inst_out: [P128; INST_VARS],
    pub r_lane_out: [P128; 5],
    pub b_out_claim: P128,
    pub r_z_in: [P128; Z_VARS],
    pub r_inst_in: [P128; INST_VARS],
    pub r_lane_in: [P128; 5],
    pub b_in_claim: P128,
}

pub fn eq_rot_64(r_out: &[P128; 6], r_in: &[P128; 6], shift: usize) -> P128 {
    let mut dp0 = P128::ONE;
    let mut dp1 = P128::ZERO;
    for b in 0..6 {
        let ri = r_in[b];
        let ro = r_out[b];
        let zi0 = P128::ONE - ri;
        let zi1 = ri;
        let zo0 = P128::ONE - ro;
        let zo1 = ro;
        let same = zi0 * zo0 + zi1 * zo1;
        let k = (shift >> b) & 1;
        if k == 0 {
            let nxt0 = dp0 * same + dp1 * (zi0 * zo1);
            let nxt1 = dp1 * (zi1 * zo0);
            dp0 = nxt0;
            dp1 = nxt1;
        } else {
            let nxt0 = dp0 * (zi0 * zo1);
            let nxt1 = dp0 * (zi1 * zo0) + dp1 * same;
            dp0 = nxt0;
            dp1 = nxt1;
        }
    }
    dp0 + dp1
}

pub fn eval_s_rc(r_seg: &[P128], r_z: &[P128], rnd_in_seg: usize) -> P128 {
    let eq_seg = eval_eq_lsb(r_seg, P128::ONE);
    let eq_z = eval_eq_lsb(r_z, P128::ONE);
    let mut acc = P128::ZERO;
    for seg in 0..16 {
        if seg < KECCAK_SEGMENTS {
            let rc = RC[2 * seg + rnd_in_seg];
            let mut inner = P128::ZERO;
            for z in 0..64 {
                if ((rc >> z) & 1) == 1 {
                    inner -= eq_z[z];
                } else {
                    inner += eq_z[z];
                }
            }
            acc += eq_seg[seg] * inner;
        } else {
            acc += eq_seg[seg];
        }
    }
    acc
}

pub fn keccak_one_round_parts(a: &[u64; 25], round_idx: usize) -> ([u64; 5], [u64; 25], [u64; 25]) {
    let mut c = [0u64; 5];
    for x in 0..5 {
        c[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
    }
    let mut d = [0u64; 5];
    for x in 0..5 {
        d[x] = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
    }
    let mut b_pi = [0u64; 25];
    for src in 0..25 {
        let x = src % 5;
        let dst = pi_dst_of_src(src);
        b_pi[dst] = (a[src] ^ d[x]).rotate_left(RHO_OFFSETS[src] as u32);
    }
    let mut out = [0u64; 25];
    for y in 0..5 {
        for x in 0..5 {
            out[5 * y + x] =
                b_pi[5 * y + x] ^ ((!b_pi[5 * y + (x + 1) % 5]) & b_pi[5 * y + (x + 2) % 5]);
        }
    }
    if round_idx < 24 {
        out[0] ^= RC[round_idx];
    }
    (c, b_pi, out)
}

#[inline(always)]
fn walsh_i64(bit: u64) -> i64 {
    1 - 2 * ((bit & 1) as i64)
}

fn build_round_inputs(
    s_states: &[[[u64; 25]; KECCAK_STATES]],
    rnd_in_seg: usize,
) -> Vec<[u64; 25]> {
    (0..N_INST)
        .into_par_iter()
        .map(|inst| {
            let perm = inst & (N_PERMS - 1);
            let seg = inst >> PERM_VARS;
            if seg >= KECCAK_SEGMENTS {
                [0u64; 25]
            } else if rnd_in_seg == 0 {
                s_states[perm][seg]
            } else {
                let (_, _, r1_in) = keccak_one_round_parts(&s_states[perm][seg], 2 * seg);
                r1_in
            }
        })
        .collect()
}

fn fold_lsb_vec(v: &[P128], r: P128) -> Vec<P128> {
    let half = v.len() / 2;
    if half >= 1024 {
        (0..half)
            .into_par_iter()
            .map(|i| v[2 * i] + (v[2 * i + 1] - v[2 * i]) * r)
            .collect()
    } else {
        (0..half)
            .map(|i| v[2 * i] + (v[2 * i + 1] - v[2 * i]) * r)
            .collect()
    }
}

fn fold_slice_25(v: &[[P128; 25]], r: P128) -> Vec<[P128; 25]> {
    let half = v.len() / 2;
    (0..half)
        .into_par_iter()
        .map(|i| {
            let a = &v[2 * i];
            let b = &v[2 * i + 1];
            let mut out = [P128::ZERO; 25];
            for l in 0..25 {
                out[l] = a[l] + (b[l] - a[l]) * r;
            }
            out
        })
        .collect()
}

fn fold_slice_5(v: &[[P128; 5]], r: P128) -> Vec<[P128; 5]> {
    let half = v.len() / 2;
    (0..half)
        .into_par_iter()
        .map(|i| {
            let a = &v[2 * i];
            let b = &v[2 * i + 1];
            let mut out = [P128::ZERO; 5];
            for l in 0..5 {
                out[l] = a[l] + (b[l] - a[l]) * r;
            }
            out
        })
        .collect()
}

const TWO_POW_64: P128 = P128(1u128 << 64);

#[inline(always)]
fn i128_to_p128(s: i128) -> P128 {
    if s >= 0 {
        P128::reduce_u256(0, s as u128)
    } else {
        -P128::reduce_u256(0, (-s) as u128)
    }
}

#[inline(always)]
fn acc_p128_i64(acc: &mut [i128; 2], e: P128, k: i64) {
    let ki = k as i128;
    acc[0] += ((e.0 as u64) as i128) * ki;
    acc[1] += (((e.0 >> 64) as u64) as i128) * ki;
}

#[inline(always)]
fn acc_limbs_to_p128(acc: [i128; 2]) -> P128 {
    i128_to_p128(acc[0]) + i128_to_p128(acc[1]) * TWO_POW_64
}

#[inline(always)]
fn fold_lut4(r: P128) -> [P128; 4] {
    let two_r = r + r;
    [
        P128::ONE,
        two_r - P128::ONE,
        P128::ONE - two_r,
        -P128::ONE,
    ]
}

#[inline(always)]
fn fold_lut16(lut4: &[P128; 4], r1: P128) -> [P128; 16] {
    let mut out = [P128::ZERO; 16];
    for i in 0..16 {
        let a = lut4[i & 3];
        let b = lut4[i >> 2];
        out[i] = a + (b - a) * r1;
    }
    out
}

#[inline(always)]
fn fold_lut256(lut16: &[P128; 16], r2: P128) -> [P128; 256] {
    let mut out = [P128::ZERO; 256];
    for i in 0..256 {
        let a = lut16[i & 15];
        let b = lut16[i >> 4];
        out[i] = a + (b - a) * r2;
    }
    out
}

const I64_POLY2: [(i64, i64); 4] = [(1, 0), (-1, 2), (1, -2), (-1, 0)];

fn fold_slice_25_into(src: &[[P128; 25]], dst: &mut [[P128; 25]], r: P128) {
    let half = src.len() / 2;
    dst[..half]
        .par_iter_mut()
        .enumerate()
        .for_each(|(i, out)| {
            let a = &src[2 * i];
            let b = &src[2 * i + 1];
            for l in 0..25 {
                out[l] = a[l] + (b[l] - a[l]) * r;
            }
        });
}

fn fold_slice_5_into(src: &[[P128; 5]], dst: &mut [[P128; 5]], r: P128) {
    let half = src.len() / 2;
    dst[..half]
        .par_iter_mut()
        .enumerate()
        .for_each(|(i, out)| {
            let a = &src[2 * i];
            let b = &src[2 * i + 1];
            for l in 0..5 {
                out[l] = a[l] + (b[l] - a[l]) * r;
            }
        });
}

pub fn prove_keccak_gkr(
    s_states: &[[[u64; 25]; KECCAK_STATES]],
    transcript: &mut SpongeTranscript,
) -> (KeccakGkrProof, KeccakGkrOutput) {
    assert_eq!(s_states.len(), N_PERMS);

    let init_ch = sponge_squeeze_many(transcript, Z_VARS + INST_VARS + 5);
    let r_z_out: [P128; Z_VARS] = init_ch[0..Z_VARS].try_into().unwrap();
    let r_inst_out: [P128; INST_VARS] = init_ch[Z_VARS..Z_VARS + INST_VARS].try_into().unwrap();
    let r_lane_out: [P128; 5] = init_ch[Z_VARS + INST_VARS..].try_into().unwrap();
    let w_lane_out_all = eval_eq_lsb(&r_lane_out, P128::ONE);
    let w_lane_out: [P128; 25] = w_lane_out_all[0..25].try_into().unwrap();

    let eq_z_out = eval_eq_lsb(&r_z_out, P128::ONE);
    let eq_inst_out = eval_eq_lsb(&r_inst_out, P128::ONE);
    let b_out_claim: P128 = (0..N_INST)
        .into_par_iter()
        .map(|inst| {
            let perm = inst & (N_PERMS - 1);
            let seg = inst >> PERM_VARS;
            if seg >= KECCAK_SEGMENTS {
                return P128::ZERO;
            }
            let st = &s_states[perm][seg + 1];
            let mut lane_acc = P128::ZERO;
            for l in 0..25 {
                let w = st[l];
                let mut z_acc = P128::ZERO;
                for z in 0..64 {
                    if ((w >> z) & 1) == 1 {
                        z_acc += eq_z_out[z];
                    }
                }
                lane_acc += w_lane_out[l] * z_acc;
            }
            eq_inst_out[inst] * lane_acc
        })
        .reduce(|| P128::ZERO, |a, b| a + b);
    transcript.step_absorb_scalar(b_out_claim);

    let w_sum_out: P128 = w_lane_out.iter().copied().fold(P128::ZERO, |a, b| a + b);
    let mut target = w_sum_out - (b_out_claim + b_out_claim);

    let mut pt1_z = r_z_out;
    let mut pt1_inst = r_inst_out;
    let mut pt1_w = w_lane_out;
    let mut pt2: Option<([P128; Z_VARS], [P128; INST_VARS], [P128; 25])> = None;

    let mut round_proofs = Vec::with_capacity(ROUNDS_PER_SEG);

    let make_src_i64 = |rnd_in_seg: usize| -> Vec<i64> {
        let mut t = vec![1i64; 16 * 64];
        for seg in 0..KECCAK_SEGMENTS {
            let rc = RC[2 * seg + rnd_in_seg];
            for z in 0..64 {
                if ((rc >> z) & 1) == 1 {
                    t[seg * 64 + z] = -1;
                }
            }
        }
        t
    };

    let mut buf25_a = vec![[P128::ZERO; 25]; N_INST * 4];
    let mut buf25_b = vec![[P128::ZERO; 25]; N_INST * 2];
    let mut buf5_a0 = vec![[P128::ZERO; 5]; N_INST * 4];
    let mut buf5_b0 = vec![[P128::ZERO; 5]; N_INST * 2];
    let mut buf5_a1 = vec![[P128::ZERO; 5]; N_INST * 4];
    let mut buf5_b1 = vec![[P128::ZERO; 5]; N_INST * 2];

    for rnd_in_seg in (0..ROUNDS_PER_SEG).rev() {
        let a_u64 = build_round_inputs(s_states, rnd_in_seg);
        let parts: Vec<([u64; 5], [u64; 25])> = (0..N_INST)
            .into_par_iter()
            .map(|inst| {
                let seg = inst >> PERM_VARS;
                let (c, b_pi, _) = keccak_one_round_parts(
                    &a_u64[inst],
                    if seg < KECCAK_SEGMENTS {
                        2 * seg + rnd_in_seg
                    } else {
                        99
                    },
                );
                (c, b_pi)
            })
            .collect();

        // ---- LAYER 1: chi + iota ----
        let mut eq1_z = eval_eq_lsb(&pt1_z, P128::ONE);
        let mut eq1_i = eval_eq_lsb(&pt1_inst, P128::ONE);
        let (mut eq2_z, mut eq2_i, w2_arr) = match pt2 {
            Some((z2, i2, w2)) => (eval_eq_lsb(&z2, P128::ONE), eval_eq_lsb(&i2, P128::ONE), w2),
            None => (vec![], vec![], [P128::ZERO; 25]),
        };
        let src_i64 = make_src_i64(rnd_in_seg);
        let mut src_tbl: Vec<P128> = src_i64
            .iter()
            .map(|&s| if s == 1 { P128::ONE } else { -P128::ONE })
            .collect();

        let mut chi_polys = Vec::with_capacity(TOTAL_GKR_VARS);
        let mut r_chi = [P128::ZERO; TOTAL_GKR_VARS];
        let mut cur_len25 = 0usize;
        let mut ping25_is_a = true;

        for v in 0..TOTAL_GKR_VARS {
            let deg = if v < Z_VARS || v >= Z_VARS + PERM_VARS { 5 } else { 4 };
            let pts: [P128; 6] = std::array::from_fn(|k| P128::from_u64(k as u64));
            let has_pt2 = pt2.is_some();
            let sums: [P128; 6] = if v == 0 {
                let mut ez1_t = [[P128::ZERO; 6]; 32];
                let mut ez2_t = [[P128::ZERO; 6]; 32];
                for zp in 0..32 {
                    let z0 = 2 * zp;
                    let z1 = z0 + 1;
                    let a1 = eq1_z[z0];
                    let d1 = eq1_z[z1] - a1;
                    for ti in [0usize, 2, 3, 4, 5] {
                        ez1_t[zp][ti] = a1 + d1 * pts[ti];
                    }
                    if has_pt2 {
                        let a2 = eq2_z[z0];
                        let d2 = eq2_z[z1] - a2;
                        for ti in [0usize, 2, 3, 4, 5] {
                            ez2_t[zp][ti] = a2 + d2 * pts[ti];
                        }
                    }
                }
                (0..N_INST)
                    .into_par_iter()
                    .fold(
                        || [P128::ZERO; 6],
                        |mut acc, inst| {
                            let seg = inst >> PERM_VARS;
                            let bpi = &parts[inst].1;
                            let e1i = eq1_i[inst];
                            let e2i = if has_pt2 { eq2_i[inst] } else { P128::ZERO };
                            let mut acc_l1 = [[[0i128; 2]; 25]; 6];
                            let mut acc_l2 = [[[0i128; 2]; 25]; 6];

                            for zp in 0..32 {
                                let z0 = 2 * zp;
                                let z1 = z0 + 1;
                                let s0 = src_i64[seg * 64 + z0];
                                let s1 = src_i64[seg * 64 + z1];
                                let ds = s1 - s0;
                                let mut b0 = [0i64; 25];
                                let mut db = [0i64; 25];
                                for l in 0..25 {
                                    let v0 = walsh_i64(bpi[l] >> z0);
                                    let v1 = walsh_i64(bpi[l] >> z1);
                                    b0[l] = v0;
                                    db[l] = v1 - v0;
                                }
                                for ti in [0usize, 2, 3, 4, 5] {
                                    let t = ti as i64;
                                    let s_t = s0 + ds * t;
                                    let w1z = ez1_t[zp][ti];
                                    let w2z = ez2_t[zp][ti];
                                    let mut bt = [0i64; 25];
                                    for l in 0..25 {
                                        bt[l] = b0[l] + db[l] * t;
                                    }
                                    for y in 0..5 {
                                        let base = 5 * y;
                                        for x in 0..5 {
                                            let l = base + x;
                                            let a = bt[l];
                                            let b = bt[base + (x + 1) % 5];
                                            let c = bt[base + (x + 2) % 5];
                                            let mut chi2 = a * (1 - b + c + b * c);
                                            if l == 0 {
                                                chi2 *= s_t;
                                            }
                                            acc_p128_i64(&mut acc_l1[ti][l], w1z, chi2);
                                            if has_pt2 {
                                                acc_p128_i64(&mut acc_l2[ti][l], w2z, chi2);
                                            }
                                        }
                                    }
                                }
                            }
                            for ti in [0usize, 2, 3, 4, 5] {
                                let mut s1_inst = P128::ZERO;
                                let mut s2_inst = P128::ZERO;
                                for l in 0..25 {
                                    s1_inst += acc_limbs_to_p128(acc_l1[ti][l]) * pt1_w[l];
                                    if has_pt2 {
                                        s2_inst += acc_limbs_to_p128(acc_l2[ti][l]) * w2_arr[l];
                                    }
                                }
                                acc[ti] += e1i * s1_inst + e2i * s2_inst;
                            }
                            acc
                        },
                    )
                    .reduce(
                        || [P128::ZERO; 6],
                        |mut a, b| {
                            for i in 0..=deg {
                                a[i] += b[i];
                            }
                            a
                        },
                    )
                    .map(|x| x * INV_TWO)
            } else if v == 1 {
                let half_z = 16usize;
                let mut ez1_w = [[[P128::ZERO; 25]; 6]; 16];
                let mut ez2_w = [[[P128::ZERO; 25]; 6]; 16];
                let mut src_t = [[[P128::ZERO; 6]; 16]; 16];
                for zp in 0..half_z {
                    let z0 = 2 * zp;
                    let z1 = z0 + 1;
                    let d1 = eq1_z[z1] - eq1_z[z0];
                    let d2 = if has_pt2 {
                        eq2_z[z1] - eq2_z[z0]
                    } else {
                        P128::ZERO
                    };
                    for ti in [0usize, 2, 3, 4, 5] {
                        let t = pts[ti];
                        let w1z = eq1_z[z0] + d1 * t;
                        let w2z = if has_pt2 {
                            eq2_z[z0] + d2 * t
                        } else {
                            P128::ZERO
                        };
                        for l in 0..25 {
                            ez1_w[zp][ti][l] = w1z * pt1_w[l];
                            if has_pt2 {
                                ez2_w[zp][ti][l] = w2z * w2_arr[l];
                            }
                        }
                    }
                    for seg in 0..16 {
                        let s0 = src_tbl[seg * 32 + z0];
                        let ds = src_tbl[seg * 32 + z1] - s0;
                        for ti in [0usize, 2, 3, 4, 5] {
                            src_t[seg][zp][ti] = s0 + ds * pts[ti];
                        }
                    }
                }
                let r0 = r_chi[0];
                let mut r0_pows = [P128::ONE; 4];
                r0_pows[1] = r0;
                r0_pows[2] = r0 * r0;
                r0_pows[3] = r0_pows[2] * r0;
                (0..N_INST)
                    .into_par_iter()
                    .fold(
                        || [P128::ZERO; 6],
                        |mut acc, inst| {
                            let seg = inst >> PERM_VARS;
                            let e1i = eq1_i[inst];
                            let e2i = if has_pt2 { eq2_i[inst] } else { P128::ZERO };
                            let bpi = &parts[inst].1;
                            let mut acc_d1 = [[[0i128; 2]; 4]; 6];
                            let mut acc_d2 = [[[0i128; 2]; 4]; 6];
                            let mut inst1_l0 = [P128::ZERO; 6];
                            let mut inst2_l0 = [P128::ZERO; 6];
                            for zp in 0..half_z {
                                let sh = 4 * zp;
                                let mut a0 = [(0i64, 0i64); 25];
                                let mut da = [(0i64, 0i64); 25];
                                for l in 0..25 {
                                    let nib = ((bpi[l] >> sh) & 15) as usize;
                                    let p0 = I64_POLY2[nib & 3];
                                    let p1 = I64_POLY2[nib >> 2];
                                    a0[l] = p0;
                                    da[l] = (p1.0 - p0.0, p1.1 - p0.1);
                                }
                                for ti in [0usize, 2, 3, 4, 5] {
                                    let t_i = ti as i64;
                                    let mut bt = [(0i64, 0i64); 25];
                                    for l in 0..25 {
                                        bt[l] = (a0[l].0 + da[l].0 * t_i, a0[l].1 + da[l].1 * t_i);
                                    }
                                    for y in 0..5 {
                                        let base = 5 * y;
                                        for x in 0..5 {
                                            let l = base + x;
                                            let a = bt[l];
                                            let b = bt[base + (x + 1) % 5];
                                            let c = bt[base + (x + 2) % 5];
                                            let d0 = 1 - b.0 + c.0 + b.0 * c.0;
                                            let d1 = -b.1 + c.1 + b.0 * c.1 + b.1 * c.0;
                                            let d2 = b.1 * c.1;
                                            let c0 = a.0 * d0;
                                            let c1 = a.0 * d1 + a.1 * d0;
                                            let c2 = a.0 * d2 + a.1 * d1;
                                            let c3 = a.1 * d2;
                                            if l == 0 {
                                                let chi_v = (i128_to_p128(c0 as i128)
                                                    + i128_to_p128(c1 as i128) * r0_pows[1]
                                                    + i128_to_p128(c2 as i128) * r0_pows[2]
                                                    + i128_to_p128(c3 as i128) * r0_pows[3])
                                                    * src_t[seg][zp][ti];
                                                inst1_l0[ti] += ez1_w[zp][ti][0] * chi_v;
                                                if has_pt2 {
                                                    inst2_l0[ti] += ez2_w[zp][ti][0] * chi_v;
                                                }
                                            } else {
                                                let w1 = ez1_w[zp][ti][l];
                                                acc_p128_i64(&mut acc_d1[ti][0], w1, c0);
                                                acc_p128_i64(&mut acc_d1[ti][1], w1, c1);
                                                acc_p128_i64(&mut acc_d1[ti][2], w1, c2);
                                                acc_p128_i64(&mut acc_d1[ti][3], w1, c3);
                                                if has_pt2 {
                                                    let w2 = ez2_w[zp][ti][l];
                                                    acc_p128_i64(&mut acc_d2[ti][0], w2, c0);
                                                    acc_p128_i64(&mut acc_d2[ti][1], w2, c1);
                                                    acc_p128_i64(&mut acc_d2[ti][2], w2, c2);
                                                    acc_p128_i64(&mut acc_d2[ti][3], w2, c3);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            for ti in [0usize, 2, 3, 4, 5] {
                                let mut s1 = inst1_l0[ti];
                                let mut s2 = inst2_l0[ti];
                                for d in 0..4 {
                                    s1 += acc_limbs_to_p128(acc_d1[ti][d]) * r0_pows[d];
                                    if has_pt2 {
                                        s2 += acc_limbs_to_p128(acc_d2[ti][d]) * r0_pows[d];
                                    }
                                }
                                acc[ti] += e1i * s1 + e2i * s2;
                            }
                            acc
                        },
                    )
                    .reduce(
                        || [P128::ZERO; 6],
                        |mut a, b| {
                            for i in 0..=deg {
                                a[i] += b[i];
                            }
                            a
                        },
                    )
                    .map(|x| x * INV_TWO)
            } else if v < Z_VARS {
                let cur_z = N_Z >> v;
                let half_z = cur_z / 2;
                let mut ez1_w = [[[P128::ZERO; 25]; 6]; 16];
                let mut ez2_w = [[[P128::ZERO; 25]; 6]; 16];
                let mut src_t = [[[P128::ZERO; 6]; 16]; 16];
                for zp in 0..half_z {
                    let z0 = 2 * zp;
                    let z1 = z0 + 1;
                    let d1 = eq1_z[z1] - eq1_z[z0];
                    let d2 = if has_pt2 {
                        eq2_z[z1] - eq2_z[z0]
                    } else {
                        P128::ZERO
                    };
                    for ti in 0..=deg {
                        if ti == 1 {
                            continue;
                        }
                        let t = pts[ti];
                        let w1z = eq1_z[z0] + d1 * t;
                        let w2z = if has_pt2 {
                            eq2_z[z0] + d2 * t
                        } else {
                            P128::ZERO
                        };
                        for l in 0..25 {
                            ez1_w[zp][ti][l] = w1z * pt1_w[l];
                            if has_pt2 {
                                ez2_w[zp][ti][l] = w2z * w2_arr[l];
                            }
                        }
                    }
                    for seg in 0..16 {
                        let s0 = src_tbl[seg * cur_z + z0];
                        let ds = src_tbl[seg * cur_z + z1] - s0;
                        for ti in 0..=deg {
                            if ti == 1 {
                                continue;
                            }
                            src_t[seg][zp][ti] = s0 + ds * pts[ti];
                        }
                    }
                }
                if v == 2 || v == 3 {
                    let lut4 = fold_lut4(r_chi[0]);
                    let lut16 = fold_lut16(&lut4, r_chi[1]);
                    let lut256 = if v == 3 {
                        fold_lut256(&lut16, r_chi[2])
                    } else {
                        [P128::ZERO; 256]
                    };
                    (0..N_INST)
                        .into_par_iter()
                        .fold(
                            || [P128::ZERO; 6],
                            |mut acc, inst| {
                                let seg = inst >> PERM_VARS;
                                let e1i = eq1_i[inst];
                                let e2i = if has_pt2 { eq2_i[inst] } else { P128::ZERO };
                                let bpi = &parts[inst].1;
                                let mut inst1 = [P128::ZERO; 6];
                                let mut inst2 = [P128::ZERO; 6];
                                for zp in 0..half_z {
                                    let mut row0 = [P128::ZERO; 25];
                                    let mut d_row = [P128::ZERO; 25];
                                    if v == 2 {
                                        let sh = 8 * zp;
                                        for l in 0..25 {
                                            let byte = ((bpi[l] >> sh) & 255) as usize;
                                            let a = lut16[byte & 15];
                                            let b = lut16[byte >> 4];
                                            row0[l] = a;
                                            d_row[l] = b - a;
                                        }
                                    } else {
                                        let sh = 16 * zp;
                                        for l in 0..25 {
                                            let w16 = ((bpi[l] >> sh) & 0xffff) as usize;
                                            let a = lut256[w16 & 255];
                                            let b = lut256[w16 >> 8];
                                            row0[l] = a;
                                            d_row[l] = b - a;
                                        }
                                    }
                                    let mut bt = row0;
                                    for ti in [0usize, 2, 3, 4, 5] {
                                        if ti == 2 {
                                            for l in 0..25 {
                                                bt[l] = row0[l] + d_row[l] + d_row[l];
                                            }
                                        } else if ti > 2 {
                                            for l in 0..25 {
                                                bt[l] += d_row[l];
                                            }
                                        }
                                        let s_t = src_t[seg][zp][ti];
                                        let mut acc1 = P128::ZERO;
                                        let mut acc2 = P128::ZERO;
                                        for y in 0..5 {
                                            let base = 5 * y;
                                            for x in 0..5 {
                                                let l = base + x;
                                                let a = bt[l];
                                                let b = bt[base + (x + 1) % 5];
                                                let c = bt[base + (x + 2) % 5];
                                                let mut chi = a * (P128::ONE - b + c + b * c);
                                                if l == 0 {
                                                    chi *= s_t;
                                                }
                                                acc1 += ez1_w[zp][ti][l] * chi;
                                                if has_pt2 {
                                                    acc2 += ez2_w[zp][ti][l] * chi;
                                                }
                                            }
                                        }
                                        inst1[ti] += acc1;
                                        if has_pt2 {
                                            inst2[ti] += acc2;
                                        }
                                    }
                                }
                                for ti in [0usize, 2, 3, 4, 5] {
                                    acc[ti] += e1i * inst1[ti] + e2i * inst2[ti];
                                }
                                acc
                            },
                        )
                        .reduce(
                            || [P128::ZERO; 6],
                            |mut a, b| {
                                for i in 0..=deg {
                                    a[i] += b[i];
                                }
                                a
                            },
                        )
                        .map(|x| x * INV_TWO)
                } else {
                    let src_slice = if ping25_is_a {
                        &buf25_a[..cur_len25]
                    } else {
                        &buf25_b[..cur_len25]
                    };
                    (0..N_INST)
                        .into_par_iter()
                        .fold(
                            || [P128::ZERO; 6],
                            |mut acc, inst| {
                                let seg = inst >> PERM_VARS;
                                let e1i = eq1_i[inst];
                                let e2i = if has_pt2 { eq2_i[inst] } else { P128::ZERO };
                                let mut inst1 = [P128::ZERO; 6];
                                let mut inst2 = [P128::ZERO; 6];
                                for zp in 0..half_z {
                                    let z0 = 2 * zp;
                                    let row0 = &src_slice[inst * cur_z + z0];
                                    let row1 = &src_slice[inst * cur_z + z0 + 1];
                                    let mut d_row = [P128::ZERO; 25];
                                    for l in 0..25 {
                                        d_row[l] = row1[l] - row0[l];
                                    }
                                    let mut bt = *row0;
                                    for ti in [0usize, 2, 3, 4, 5] {
                                        if ti == 2 {
                                            for l in 0..25 {
                                                bt[l] = row0[l] + d_row[l] + d_row[l];
                                            }
                                        } else if ti > 2 {
                                            for l in 0..25 {
                                                bt[l] += d_row[l];
                                            }
                                        }
                                        let s_t = src_t[seg][zp][ti];
                                        let mut acc1 = P128::ZERO;
                                        let mut acc2 = P128::ZERO;
                                        for y in 0..5 {
                                            let base = 5 * y;
                                            for x in 0..5 {
                                                let l = base + x;
                                                let a = bt[l];
                                                let b = bt[base + (x + 1) % 5];
                                                let c = bt[base + (x + 2) % 5];
                                                let mut chi = a * (P128::ONE - b + c + b * c);
                                                if l == 0 {
                                                    chi *= s_t;
                                                }
                                                acc1 += ez1_w[zp][ti][l] * chi;
                                                if has_pt2 {
                                                    acc2 += ez2_w[zp][ti][l] * chi;
                                                }
                                            }
                                        }
                                        inst1[ti] += acc1;
                                        if has_pt2 {
                                            inst2[ti] += acc2;
                                        }
                                    }
                                }
                                for ti in [0usize, 2, 3, 4, 5] {
                                    acc[ti] += e1i * inst1[ti] + e2i * inst2[ti];
                                }
                                acc
                            },
                        )
                        .reduce(
                            || [P128::ZERO; 6],
                            |mut a, b| {
                                for i in 0..=deg {
                                    a[i] += b[i];
                                }
                                a
                            },
                        )
                        .map(|x| x * INV_TWO)
                }
            } else {
                let half_inst = cur_len25 / 2;
                let src_slice = if ping25_is_a {
                    &buf25_a[..cur_len25]
                } else {
                    &buf25_b[..cur_len25]
                };
                let ez1_z0 = eq1_z[0];
                let ez2_z0 = if has_pt2 { eq2_z[0] } else { P128::ZERO };
                (0..half_inst)
                    .into_par_iter()
                    .fold(
                        || [P128::ZERO; 6],
                        |mut acc, ip| {
                            let i0 = 2 * ip;
                            let i1 = i0 + 1;
                            let ez1_0 = ez1_z0 * eq1_i[i0];
                            let ez1_1 = ez1_z0 * eq1_i[i1];
                            let (ez2_0, ez2_1) = if has_pt2 {
                                (ez2_z0 * eq2_i[i0], ez2_z0 * eq2_i[i1])
                            } else {
                                (P128::ZERO, P128::ZERO)
                            };
                            let (s0, s1) = if v < Z_VARS + PERM_VARS {
                                let s = src_tbl[ip >> (PERM_VARS - 1 - (v - Z_VARS))];
                                (s, s)
                            } else {
                                (src_tbl[i0], src_tbl[i1])
                            };
                            let ds = s1 - s0;
                            let dz1 = ez1_1 - ez1_0;
                            let dz2 = ez2_1 - ez2_0;
                            let row0 = &src_slice[i0];
                            let row1 = &src_slice[i1];
                            let mut d_row = [P128::ZERO; 25];
                            for l in 0..25 {
                                d_row[l] = row1[l] - row0[l];
                            }
                            for ti in 0..=deg {
                                if ti == 1 {
                                    continue;
                                }
                                let t = pts[ti];
                                let w1_t = ez1_0 + dz1 * t;
                                let w2_t = ez2_0 + dz2 * t;
                                let s_t = s0 + ds * t;
                                let mut bt = [P128::ZERO; 25];
                                for l in 0..25 {
                                    bt[l] = row0[l] + d_row[l] * t;
                                }
                                let mut inner = P128::ZERO;
                                for y in 0..5 {
                                    let base = 5 * y;
                                    for x in 0..5 {
                                        let l = base + x;
                                        let a = bt[l];
                                        let b = bt[base + (x + 1) % 5];
                                        let c = bt[base + (x + 2) % 5];
                                        let mut chi = a * (P128::ONE - b + c + b * c);
                                        if l == 0 {
                                            chi *= s_t;
                                        }
                                        inner += (w1_t * pt1_w[l] + w2_t * w2_arr[l]) * chi;
                                    }
                                }
                                acc[ti] += inner;
                            }
                            acc
                        },
                    )
                    .reduce(
                        || [P128::ZERO; 6],
                        |mut a, b| {
                            for i in 0..=deg {
                                a[i] += b[i];
                            }
                            a
                        },
                    )
                    .map(|x| x * INV_TWO)
            };

            let mut sent = Vec::with_capacity(deg);
            sent.push(sums[0]);
            sent.extend_from_slice(&sums[2..=deg]);
            let r = transcript.step_absorb_scalars_and_squeeze_1(&sent);
            r_chi[v] = r;
            target = verify_sumcheck_step(&sent, target, r);
            chi_polys.push(sent);

            if v < 3 {
                let cur_z = N_Z >> v;
                let half_z = cur_z / 2;
                eq1_z = fold_lsb_vec(&eq1_z, r);
                if pt2.is_some() {
                    eq2_z = fold_lsb_vec(&eq2_z, r);
                }
                let mut new_src = vec![P128::ZERO; 16 * half_z];
                for seg in 0..16 {
                    for zp in 0..half_z {
                        let a = src_tbl[seg * cur_z + 2 * zp];
                        let b = src_tbl[seg * cur_z + 2 * zp + 1];
                        new_src[seg * half_z + zp] = a + (b - a) * r;
                    }
                }
                src_tbl = new_src;
            } else if v == 3 {
                let half_z = 4usize;
                let lut4 = fold_lut4(r_chi[0]);
                let lut16 = fold_lut16(&lut4, r_chi[1]);
                let lut256 = fold_lut256(&lut16, r_chi[2]);
                cur_len25 = N_INST * half_z;
                buf25_a[..cur_len25]
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(idx, out)| {
                        let inst = idx / half_z;
                        let zp = idx % half_z;
                        let sh = 16 * zp;
                        let bpi = &parts[inst].1;
                        for l in 0..25 {
                            let w16 = ((bpi[l] >> sh) & 0xffff) as usize;
                            let a = lut256[w16 & 255];
                            let b = lut256[w16 >> 8];
                            out[l] = a + (b - a) * r;
                        }
                    });
                ping25_is_a = true;
                eq1_z = fold_lsb_vec(&eq1_z, r);
                if pt2.is_some() {
                    eq2_z = fold_lsb_vec(&eq2_z, r);
                }
                let mut new_src = vec![P128::ZERO; 16 * half_z];
                for seg in 0..16 {
                    for zp in 0..half_z {
                        let a = src_tbl[seg * 8 + 2 * zp];
                        let b = src_tbl[seg * 8 + 2 * zp + 1];
                        new_src[seg * half_z + zp] = a + (b - a) * r;
                    }
                }
                src_tbl = new_src;
            } else if v < Z_VARS {
                let cur_z = N_Z >> v;
                let half_z = cur_z / 2;
                if ping25_is_a {
                    fold_slice_25_into(&buf25_a[..cur_len25], &mut buf25_b, r);
                } else {
                    fold_slice_25_into(&buf25_b[..cur_len25], &mut buf25_a, r);
                }
                cur_len25 /= 2;
                ping25_is_a = !ping25_is_a;
                eq1_z = fold_lsb_vec(&eq1_z, r);
                if pt2.is_some() {
                    eq2_z = fold_lsb_vec(&eq2_z, r);
                }
                let mut new_src = vec![P128::ZERO; 16 * half_z];
                for seg in 0..16 {
                    for zp in 0..half_z {
                        let a = src_tbl[seg * cur_z + 2 * zp];
                        let b = src_tbl[seg * cur_z + 2 * zp + 1];
                        new_src[seg * half_z + zp] = a + (b - a) * r;
                    }
                }
                src_tbl = new_src;
            } else {
                if ping25_is_a {
                    fold_slice_25_into(&buf25_a[..cur_len25], &mut buf25_b, r);
                } else {
                    fold_slice_25_into(&buf25_b[..cur_len25], &mut buf25_a, r);
                }
                cur_len25 /= 2;
                ping25_is_a = !ping25_is_a;
                eq1_i = fold_lsb_vec(&eq1_i, r);
                if pt2.is_some() {
                    eq2_i = fold_lsb_vec(&eq2_i, r);
                }
                if v >= Z_VARS + PERM_VARS {
                    src_tbl = fold_lsb_vec(&src_tbl, r);
                }
            }
        }
        assert_eq!(cur_len25, 1);
        let v_bpi = if ping25_is_a { buf25_a[0] } else { buf25_b[0] };
        let alpha_pi_r = transcript.step_absorb_scalars_and_squeeze_1(&v_bpi);
        let r_chi_z: [P128; Z_VARS] = r_chi[0..Z_VARS].try_into().unwrap();
        let r_chi_inst: [P128; INST_VARS] = r_chi[Z_VARS..TOTAL_GKR_VARS].try_into().unwrap();

        {
            let e1 = eq_eval(&pt1_z, &r_chi_z) * eq_eval(&pt1_inst, &r_chi_inst);
            let e2 = match pt2 {
                Some((z2, i2, _)) => eq_eval(&z2, &r_chi_z) * eq_eval(&i2, &r_chi_inst),
                None => P128::ZERO,
            };
            let s_rc = eval_s_rc(&r_chi_inst[PERM_VARS..], &r_chi_z, rnd_in_seg);
            let mut expected = P128::ZERO;
            for y in 0..5 {
                for x in 0..5 {
                    let l = 5 * y + x;
                    let a = v_bpi[l];
                    let b = v_bpi[5 * y + (x + 1) % 5];
                    let c = v_bpi[5 * y + (x + 2) % 5];
                    let mut chi = a * (P128::ONE - b + c + b * c) * INV_TWO;
                    if l == 0 {
                        chi *= s_rc;
                    }
                    expected += (e1 * pt1_w[l] + e2 * w2_arr[l]) * chi;
                }
            }
            assert_eq!(target, expected, "chi final check failed at rnd_in_seg={rnd_in_seg}");
        }

        // ---- LAYER 2: theta_apply + pi + rho ----
        let alpha_pi = powers_of(alpha_pi_r, 25);
        target = (0..25)
            .map(|l| alpha_pi[l] * v_bpi[l])
            .fold(P128::ZERO, |a, b| a + b);
        let mut alpha_theta = [P128::ZERO; 25];
        for src in 0..25 {
            alpha_theta[src] = alpha_pi[pi_dst_of_src(src)];
        }
        let eq_chi_z = eval_eq_lsb(&r_chi_z, P128::ONE);
        let mut eq_rot_z: Vec<[P128; 25]> = (0..64)
            .map(|z| {
                let mut arr = [P128::ZERO; 25];
                for src in 0..25 {
                    arr[src] = alpha_theta[src] * eq_chi_z[(z + RHO_OFFSETS[src]) & 63];
                }
                arr
            })
            .collect();
        let mut eq_chi_i = eval_eq_lsb(&r_chi_inst, P128::ONE);

        let mut theta_apply_polys = Vec::with_capacity(TOTAL_GKR_VARS);
        let mut r_ap = [P128::ZERO; TOTAL_GKR_VARS];
        let mut cur_len_ap = 0usize;
        let mut ping_ap_is_a = true;

        for v in 0..TOTAL_GKR_VARS {
            let pts: [P128; 5] = std::array::from_fn(|k| P128::from_u64(k as u64));
            let sums: [P128; 5] = if v == 0 {
                let mut wz_t = [[[P128::ZERO; 25]; 5]; 32];
                for zp in 0..32 {
                    let z0 = 2 * zp;
                    let z1 = z0 + 1;
                    for ti in [0usize, 2, 3, 4] {
                        let t = pts[ti];
                        for l in 0..25 {
                            wz_t[zp][ti][l] =
                                eq_rot_z[z0][l] + (eq_rot_z[z1][l] - eq_rot_z[z0][l]) * t;
                        }
                    }
                }
                (0..N_INST)
                    .into_par_iter()
                    .fold(
                        || [P128::ZERO; 5],
                        |mut acc, inst| {
                            let ei = eq_chi_i[inst];
                            let a_w = &a_u64[inst];
                            let c_w = &parts[inst].0;
                            let mut inst_acc = [[[0i128; 2]; 25]; 5];
                            for zp in 0..32 {
                                let z0 = 2 * zp;
                                let z1 = z0 + 1;
                                let mut a0 = [0i64; 25];
                                let mut da = [0i64; 25];
                                for l in 0..25 {
                                    let x0 = walsh_i64(a_w[l] >> z0);
                                    let x1 = walsh_i64(a_w[l] >> z1);
                                    a0[l] = x0;
                                    da[l] = x1 - x0;
                                }
                                let mut c0 = [0i64; 5];
                                let mut dc = [0i64; 5];
                                let mut cr0 = [0i64; 5];
                                let mut dcr = [0i64; 5];
                                for x in 0..5 {
                                    let x0 = walsh_i64(c_w[x] >> z0);
                                    let x1 = walsh_i64(c_w[x] >> z1);
                                    c0[x] = x0;
                                    dc[x] = x1 - x0;
                                    let r0 = walsh_i64(c_w[x] >> ((z0 + 63) & 63));
                                    let r1 = walsh_i64(c_w[x] >> ((z1 + 63) & 63));
                                    cr0[x] = r0;
                                    dcr[x] = r1 - r0;
                                }
                                for ti in [0usize, 2, 3, 4] {
                                    let t = ti as i64;
                                    let mut d_prod = [0i64; 5];
                                    for lx in 0..5 {
                                        let ct = c0[(lx + 4) % 5] + dc[(lx + 4) % 5] * t;
                                        let crt = cr0[(lx + 1) % 5] + dcr[(lx + 1) % 5] * t;
                                        d_prod[lx] = ct * crt;
                                    }
                                    let wz = &wz_t[zp][ti];
                                    for y in 0..5 {
                                        let base = 5 * y;
                                        for lx in 0..5 {
                                            let l = base + lx;
                                            let at = a0[l] + da[l] * t;
                                            acc_p128_i64(&mut inst_acc[ti][l], wz[l], at * d_prod[lx]);
                                        }
                                    }
                                }
                            }
                            for ti in [0usize, 2, 3, 4] {
                                let mut s = P128::ZERO;
                                for l in 0..25 {
                                    s += acc_limbs_to_p128(inst_acc[ti][l]);
                                }
                                acc[ti] += ei * s;
                            }
                            acc
                        },
                    )
                    .reduce(
                        || [P128::ZERO; 5],
                        |mut a, b| {
                            for i in 0..5 {
                                a[i] += b[i];
                            }
                            a
                        },
                    )
            } else if v == 1 {
                let half_z = 16usize;
                let mut wz_t = [[[P128::ZERO; 25]; 5]; 16];
                for zp in 0..half_z {
                    let z0 = 2 * zp;
                    let z1 = z0 + 1;
                    for ti in [0usize, 2, 3, 4] {
                        let t = pts[ti];
                        for l in 0..25 {
                            wz_t[zp][ti][l] =
                                eq_rot_z[z0][l] + (eq_rot_z[z1][l] - eq_rot_z[z0][l]) * t;
                        }
                    }
                }
                let r0 = r_ap[0];
                let mut r0_pows = [P128::ONE; 4];
                r0_pows[1] = r0;
                r0_pows[2] = r0 * r0;
                r0_pows[3] = r0_pows[2] * r0;
                (0..N_INST)
                    .into_par_iter()
                    .fold(
                        || [P128::ZERO; 5],
                        |mut acc, inst| {
                            let ei = eq_chi_i[inst];
                            let a_w = &a_u64[inst];
                            let c_w = &parts[inst].0;
                            let mut inst_acc = [[[0i128; 2]; 4]; 5];
                            for zp in 0..half_z {
                                let sh = 4 * zp;
                                let mut a0 = [(0i64, 0i64); 25];
                                let mut da = [(0i64, 0i64); 25];
                                for l in 0..25 {
                                    let nib = ((a_w[l] >> sh) & 15) as usize;
                                    let p0 = I64_POLY2[nib & 3];
                                    let p1 = I64_POLY2[nib >> 2];
                                    a0[l] = p0;
                                    da[l] = (p1.0 - p0.0, p1.1 - p0.1);
                                }
                                let mut c0 = [(0i64, 0i64); 5];
                                let mut dc = [(0i64, 0i64); 5];
                                let mut cr0 = [(0i64, 0i64); 5];
                                let mut dcr = [(0i64, 0i64); 5];
                                for x in 0..5 {
                                    let nib = ((c_w[x] >> sh) & 15) as usize;
                                    let p0 = I64_POLY2[nib & 3];
                                    let p1 = I64_POLY2[nib >> 2];
                                    c0[x] = p0;
                                    dc[x] = (p1.0 - p0.0, p1.1 - p0.1);
                                    let rnib = ((c_w[x].rotate_left(1) >> sh) & 15) as usize;
                                    let q0 = I64_POLY2[rnib & 3];
                                    let q1 = I64_POLY2[rnib >> 2];
                                    cr0[x] = q0;
                                    dcr[x] = (q1.0 - q0.0, q1.1 - q0.1);
                                }
                                for ti in [0usize, 2, 3, 4] {
                                    let t = ti as i64;
                                    let mut dp = [(0i64, 0i64, 0i64); 5];
                                    for lx in 0..5 {
                                        let i4 = (lx + 4) % 5;
                                        let i1 = (lx + 1) % 5;
                                        let c = (c0[i4].0 + dc[i4].0 * t, c0[i4].1 + dc[i4].1 * t);
                                        let cr = (cr0[i1].0 + dcr[i1].0 * t, cr0[i1].1 + dcr[i1].1 * t);
                                        dp[lx] = (c.0 * cr.0, c.0 * cr.1 + c.1 * cr.0, c.1 * cr.1);
                                    }
                                    let wz = &wz_t[zp][ti];
                                    for y in 0..5 {
                                        let base = 5 * y;
                                        for lx in 0..5 {
                                            let l = base + lx;
                                            let a = (a0[l].0 + da[l].0 * t, a0[l].1 + da[l].1 * t);
                                            let d = dp[lx];
                                            acc_p128_i64(&mut inst_acc[ti][0], wz[l], a.0 * d.0);
                                            acc_p128_i64(
                                                &mut inst_acc[ti][1],
                                                wz[l],
                                                a.0 * d.1 + a.1 * d.0,
                                            );
                                            acc_p128_i64(
                                                &mut inst_acc[ti][2],
                                                wz[l],
                                                a.0 * d.2 + a.1 * d.1,
                                            );
                                            acc_p128_i64(&mut inst_acc[ti][3], wz[l], a.1 * d.2);
                                        }
                                    }
                                }
                            }
                            for ti in [0usize, 2, 3, 4] {
                                let mut s = P128::ZERO;
                                for d in 0..4 {
                                    s += acc_limbs_to_p128(inst_acc[ti][d]) * r0_pows[d];
                                }
                                acc[ti] += ei * s;
                            }
                            acc
                        },
                    )
                    .reduce(
                        || [P128::ZERO; 5],
                        |mut a, b| {
                            for i in 0..5 {
                                a[i] += b[i];
                            }
                            a
                        },
                    )
            } else if v < Z_VARS {
                let cur_z = N_Z >> v;
                let half_z = cur_z / 2;
                let mut wz_t = [[[P128::ZERO; 25]; 5]; 16];
                for zp in 0..half_z {
                    let z0 = 2 * zp;
                    let z1 = z0 + 1;
                    for ti in [0usize, 2, 3, 4] {
                        let t = pts[ti];
                        for l in 0..25 {
                            wz_t[zp][ti][l] =
                                eq_rot_z[z0][l] + (eq_rot_z[z1][l] - eq_rot_z[z0][l]) * t;
                        }
                    }
                }
                if v == 2 || v == 3 {
                    let lut4 = fold_lut4(r_ap[0]);
                    let lut16 = fold_lut16(&lut4, r_ap[1]);
                    let lut256 = if v == 3 {
                        fold_lut256(&lut16, r_ap[2])
                    } else {
                        [P128::ZERO; 256]
                    };
                    (0..N_INST)
                        .into_par_iter()
                        .fold(
                            || [P128::ZERO; 5],
                            |mut acc, inst| {
                                let ei = eq_chi_i[inst];
                                let a_w = &a_u64[inst];
                                let c_w = &parts[inst].0;
                                let mut inst_acc = [P128::ZERO; 5];
                                for zp in 0..half_z {
                                    let mut a0 = [P128::ZERO; 25];
                                    let mut da = [P128::ZERO; 25];
                                    let mut c0 = [P128::ZERO; 5];
                                    let mut dc = [P128::ZERO; 5];
                                    let mut cr0 = [P128::ZERO; 5];
                                    let mut dcr = [P128::ZERO; 5];
                                    if v == 2 {
                                        let sh = 8 * zp;
                                        for l in 0..25 {
                                            let byte = ((a_w[l] >> sh) & 255) as usize;
                                            a0[l] = lut16[byte & 15];
                                            da[l] = lut16[byte >> 4] - a0[l];
                                        }
                                        for x in 0..5 {
                                            let byte = ((c_w[x] >> sh) & 255) as usize;
                                            c0[x] = lut16[byte & 15];
                                            dc[x] = lut16[byte >> 4] - c0[x];
                                            let rbyte = ((c_w[x].rotate_left(1) >> sh) & 255) as usize;
                                            cr0[x] = lut16[rbyte & 15];
                                            dcr[x] = lut16[rbyte >> 4] - cr0[x];
                                        }
                                    } else {
                                        let sh = 16 * zp;
                                        for l in 0..25 {
                                            let w16 = ((a_w[l] >> sh) & 0xffff) as usize;
                                            a0[l] = lut256[w16 & 255];
                                            da[l] = lut256[w16 >> 8] - a0[l];
                                        }
                                        for x in 0..5 {
                                            let w16 = ((c_w[x] >> sh) & 0xffff) as usize;
                                            c0[x] = lut256[w16 & 255];
                                            dc[x] = lut256[w16 >> 8] - c0[x];
                                            let rw16 = ((c_w[x].rotate_left(1) >> sh) & 0xffff) as usize;
                                            cr0[x] = lut256[rw16 & 255];
                                            dcr[x] = lut256[rw16 >> 8] - cr0[x];
                                        }
                                    }
                                    let mut ct = c0;
                                    let mut crt = cr0;
                                    let mut at = a0;
                                    for ti in [0usize, 2, 3, 4] {
                                        if ti == 2 {
                                            for x in 0..5 {
                                                ct[x] = c0[x] + dc[x] + dc[x];
                                                crt[x] = cr0[x] + dcr[x] + dcr[x];
                                            }
                                            for l in 0..25 {
                                                at[l] = a0[l] + da[l] + da[l];
                                            }
                                        } else if ti > 2 {
                                            for x in 0..5 {
                                                ct[x] += dc[x];
                                                crt[x] += dcr[x];
                                            }
                                            for l in 0..25 {
                                                at[l] += da[l];
                                            }
                                        }
                                        let wz = &wz_t[zp][ti];
                                        let mut d_prod = [P128::ZERO; 5];
                                        for lx in 0..5 {
                                            d_prod[lx] = ct[(lx + 4) % 5] * crt[(lx + 1) % 5];
                                        }
                                        let mut col_sum = [P128::ZERO; 5];
                                        for y in 0..5 {
                                            let base = 5 * y;
                                            for lx in 0..5 {
                                                let l = base + lx;
                                                col_sum[lx] += wz[l] * at[l];
                                            }
                                        }
                                        let mut inner = P128::ZERO;
                                        for lx in 0..5 {
                                            inner += col_sum[lx] * d_prod[lx];
                                        }
                                        inst_acc[ti] += inner;
                                    }
                                }
                                for ti in [0usize, 2, 3, 4] {
                                    acc[ti] += ei * inst_acc[ti];
                                }
                                acc
                            },
                        )
                        .reduce(
                            || [P128::ZERO; 5],
                            |mut a, b| {
                                for i in 0..5 {
                                    a[i] += b[i];
                                }
                                a
                            },
                        )
                } else {
                    let a_slice = if ping_ap_is_a {
                        &buf25_a[..cur_len_ap]
                    } else {
                        &buf25_b[..cur_len_ap]
                    };
                    let c_slice = if ping_ap_is_a {
                        &buf5_a0[..cur_len_ap]
                    } else {
                        &buf5_b0[..cur_len_ap]
                    };
                    let cr_slice = if ping_ap_is_a {
                        &buf5_a1[..cur_len_ap]
                    } else {
                        &buf5_b1[..cur_len_ap]
                    };
                    (0..N_INST)
                        .into_par_iter()
                        .fold(
                            || [P128::ZERO; 5],
                            |mut acc, inst| {
                                let ei = eq_chi_i[inst];
                                let mut inst_acc = [P128::ZERO; 5];
                                for zp in 0..half_z {
                                    let idx0 = inst * cur_z + 2 * zp;
                                    let idx1 = idx0 + 1;
                                    let a0 = &a_slice[idx0];
                                    let a1 = &a_slice[idx1];
                                    let c0 = &c_slice[idx0];
                                    let c1 = &c_slice[idx1];
                                    let cr0 = &cr_slice[idx0];
                                    let cr1 = &cr_slice[idx1];
                                    let mut dc = [P128::ZERO; 5];
                                    let mut dcr = [P128::ZERO; 5];
                                    let mut da = [P128::ZERO; 25];
                                    for x in 0..5 {
                                        dc[x] = c1[x] - c0[x];
                                        dcr[x] = cr1[x] - cr0[x];
                                    }
                                    for l in 0..25 {
                                        da[l] = a1[l] - a0[l];
                                    }
                                    let mut ct = *c0;
                                    let mut crt = *cr0;
                                    let mut at = *a0;
                                    for ti in [0usize, 2, 3, 4] {
                                        if ti == 2 {
                                            for x in 0..5 {
                                                ct[x] = c0[x] + dc[x] + dc[x];
                                                crt[x] = cr0[x] + dcr[x] + dcr[x];
                                            }
                                            for l in 0..25 {
                                                at[l] = a0[l] + da[l] + da[l];
                                            }
                                        } else if ti > 2 {
                                            for x in 0..5 {
                                                ct[x] += dc[x];
                                                crt[x] += dcr[x];
                                            }
                                            for l in 0..25 {
                                                at[l] += da[l];
                                            }
                                        }
                                        let wz = &wz_t[zp][ti];
                                        let mut d_prod = [P128::ZERO; 5];
                                        for lx in 0..5 {
                                            d_prod[lx] = ct[(lx + 4) % 5] * crt[(lx + 1) % 5];
                                        }
                                        let mut col_sum = [P128::ZERO; 5];
                                        for y in 0..5 {
                                            let base = 5 * y;
                                            for lx in 0..5 {
                                                let l = base + lx;
                                                col_sum[lx] += wz[l] * at[l];
                                            }
                                        }
                                        let mut inner = P128::ZERO;
                                        for lx in 0..5 {
                                            inner += col_sum[lx] * d_prod[lx];
                                        }
                                        inst_acc[ti] += inner;
                                    }
                                }
                                for ti in [0usize, 2, 3, 4] {
                                    acc[ti] += ei * inst_acc[ti];
                                }
                                acc
                            },
                        )
                        .reduce(
                            || [P128::ZERO; 5],
                            |mut a, b| {
                                for i in 0..5 {
                                    a[i] += b[i];
                                }
                                a
                            },
                        )
                }
            } else {
                let half_inst = cur_len_ap / 2;
                let wz = &eq_rot_z[0];
                let a_slice = if ping_ap_is_a {
                    &buf25_a[..cur_len_ap]
                } else {
                    &buf25_b[..cur_len_ap]
                };
                let c_slice = if ping_ap_is_a {
                    &buf5_a0[..cur_len_ap]
                } else {
                    &buf5_b0[..cur_len_ap]
                };
                let cr_slice = if ping_ap_is_a {
                    &buf5_a1[..cur_len_ap]
                } else {
                    &buf5_b1[..cur_len_ap]
                };
                (0..half_inst)
                    .into_par_iter()
                    .fold(
                        || [P128::ZERO; 5],
                        |mut acc, ip| {
                            let i0 = 2 * ip;
                            let i1 = i0 + 1;
                            let ei0 = eq_chi_i[i0];
                            let dei = eq_chi_i[i1] - ei0;
                            let a0 = &a_slice[i0];
                            let a1 = &a_slice[i1];
                            let c0 = &c_slice[i0];
                            let c1 = &c_slice[i1];
                            let cr0 = &cr_slice[i0];
                            let cr1 = &cr_slice[i1];
                            for ti in [0usize, 2, 3, 4] {
                                let t = pts[ti];
                                let ei_t = ei0 + dei * t;
                                let mut d_prod = [P128::ZERO; 5];
                                for lx in 0..5 {
                                    let i4 = (lx + 4) % 5;
                                    let i1 = (lx + 1) % 5;
                                    let ct = c0[i4] + (c1[i4] - c0[i4]) * t;
                                    let crt = cr0[i1] + (cr1[i1] - cr0[i1]) * t;
                                    d_prod[lx] = ct * crt;
                                }
                                let mut col_sum = [P128::ZERO; 5];
                                for y in 0..5 {
                                    let base = 5 * y;
                                    for lx in 0..5 {
                                        let l = base + lx;
                                        let at = a0[l] + (a1[l] - a0[l]) * t;
                                        col_sum[lx] += wz[l] * at;
                                    }
                                }
                                let mut inner = P128::ZERO;
                                for lx in 0..5 {
                                    inner += col_sum[lx] * d_prod[lx];
                                }
                                acc[ti] += ei_t * inner;
                            }
                            acc
                        },
                    )
                    .reduce(
                        || [P128::ZERO; 5],
                        |mut a, b| {
                            for i in 0..5 {
                                a[i] += b[i];
                            }
                            a
                        },
                    )
            };

            let sent = vec![sums[0], sums[2], sums[3], sums[4]];
            let r = transcript.step_absorb_scalars_and_squeeze_1(&sent);
            r_ap[v] = r;
            target = verify_sumcheck_step(&sent, target, r);
            theta_apply_polys.push(sent);

            if v < 3 {
                eq_rot_z = fold_slice_25(&eq_rot_z, r);
            } else if v == 3 {
                let half_z = 4usize;
                let lut4 = fold_lut4(r_ap[0]);
                let lut16 = fold_lut16(&lut4, r_ap[1]);
                let lut256 = fold_lut256(&lut16, r_ap[2]);
                cur_len_ap = N_INST * half_z;
                buf25_a[..cur_len_ap]
                    .par_iter_mut()
                    .zip(buf5_a0[..cur_len_ap].par_iter_mut())
                    .zip(buf5_a1[..cur_len_ap].par_iter_mut())
                    .enumerate()
                    .for_each(|(idx, ((out_a, out_c), out_cr))| {
                        let inst = idx / half_z;
                        let zp = idx % half_z;
                        let sh = 16 * zp;
                        let aw = &a_u64[inst];
                        for l in 0..25 {
                            let w16 = ((aw[l] >> sh) & 0xffff) as usize;
                            let a = lut256[w16 & 255];
                            let b = lut256[w16 >> 8];
                            out_a[l] = a + (b - a) * r;
                        }
                        let cw = &parts[inst].0;
                        for x in 0..5 {
                            let w16 = ((cw[x] >> sh) & 0xffff) as usize;
                            let a = lut256[w16 & 255];
                            let b = lut256[w16 >> 8];
                            out_c[x] = a + (b - a) * r;
                            let rw16 = ((cw[x].rotate_left(1) >> sh) & 0xffff) as usize;
                            let ra = lut256[rw16 & 255];
                            let rb = lut256[rw16 >> 8];
                            out_cr[x] = ra + (rb - ra) * r;
                        }
                    });
                ping_ap_is_a = true;
                eq_rot_z = fold_slice_25(&eq_rot_z, r);
            } else if v < Z_VARS {
                if ping_ap_is_a {
                    fold_slice_25_into(&buf25_a[..cur_len_ap], &mut buf25_b, r);
                    fold_slice_5_into(&buf5_a0[..cur_len_ap], &mut buf5_b0, r);
                    fold_slice_5_into(&buf5_a1[..cur_len_ap], &mut buf5_b1, r);
                } else {
                    fold_slice_25_into(&buf25_b[..cur_len_ap], &mut buf25_a, r);
                    fold_slice_5_into(&buf5_b0[..cur_len_ap], &mut buf5_a0, r);
                    fold_slice_5_into(&buf5_b1[..cur_len_ap], &mut buf5_a1, r);
                }
                cur_len_ap /= 2;
                ping_ap_is_a = !ping_ap_is_a;
                eq_rot_z = fold_slice_25(&eq_rot_z, r);
            } else {
                if ping_ap_is_a {
                    fold_slice_25_into(&buf25_a[..cur_len_ap], &mut buf25_b, r);
                    fold_slice_5_into(&buf5_a0[..cur_len_ap], &mut buf5_b0, r);
                    fold_slice_5_into(&buf5_a1[..cur_len_ap], &mut buf5_b1, r);
                } else {
                    fold_slice_25_into(&buf25_b[..cur_len_ap], &mut buf25_a, r);
                    fold_slice_5_into(&buf5_b0[..cur_len_ap], &mut buf5_a0, r);
                    fold_slice_5_into(&buf5_b1[..cur_len_ap], &mut buf5_a1, r);
                }
                cur_len_ap /= 2;
                ping_ap_is_a = !ping_ap_is_a;
                eq_chi_i = fold_lsb_vec(&eq_chi_i, r);
            }
        }

        assert_eq!(cur_len_ap, 1);
        let v_a_ap = if ping_ap_is_a { buf25_a[0] } else { buf25_b[0] };
        let v_c = if ping_ap_is_a { buf5_a0[0] } else { buf5_b0[0] };
        let v_crot = if ping_ap_is_a { buf5_a1[0] } else { buf5_b1[0] };
        let mut buf35 = Vec::with_capacity(35);
        buf35.extend_from_slice(&v_a_ap);
        buf35.extend_from_slice(&v_c);
        buf35.extend_from_slice(&v_crot);
        let gamma_c_r = transcript.step_absorb_scalars_and_squeeze_1(&buf35);

        let r_ap_z: [P128; Z_VARS] = r_ap[0..Z_VARS].try_into().unwrap();
        let r_ap_inst: [P128; INST_VARS] = r_ap[Z_VARS..TOTAL_GKR_VARS].try_into().unwrap();
        {
            let e_inst = eq_eval(&r_chi_inst, &r_ap_inst);
            let mut expected = P128::ZERO;
            for src in 0..25 {
                let lx = src % 5;
                let e_z = eq_rot_64(&r_chi_z, &r_ap_z, RHO_OFFSETS[src]);
                expected += alpha_theta[src]
                    * e_z
                    * v_a_ap[src]
                    * v_c[(lx + 4) % 5]
                    * v_crot[(lx + 1) % 5];
            }
            assert_eq!(target, e_inst * expected, "theta_apply check failed");
        }

        // ---- LAYER 3: theta_C ----
        let gamma_c = powers_of(gamma_c_r, 10);
        target = (0..5)
            .map(|x| gamma_c[x] * v_c[x] + gamma_c[5 + x] * v_crot[x])
            .fold(P128::ZERO, |a, b| a + b);
        let eq_ap_z0 = eval_eq_lsb(&r_ap_z, P128::ONE);
        let mut w_cz: Vec<[P128; 5]> = (0..64)
            .map(|z| {
                let e0 = eq_ap_z0[z];
                let e1 = eq_ap_z0[(z + 1) & 63];
                let mut arr = [P128::ZERO; 5];
                for x in 0..5 {
                    arr[x] = gamma_c[x] * e0 + gamma_c[5 + x] * e1;
                }
                arr
            })
            .collect();
        let mut eq_ap_i = eval_eq_lsb(&r_ap_inst, P128::ONE);
        let mut theta_c_polys = Vec::with_capacity(TOTAL_GKR_VARS);
        let mut r_c = [P128::ZERO; TOTAL_GKR_VARS];
        let mut cur_len_c = 0usize;
        let mut ping_c_is_a = true;

        for v in 0..TOTAL_GKR_VARS {
            let pts: [P128; 7] = std::array::from_fn(|k| P128::from_u64(k as u64));
            let sums: [P128; 7] = if v == 0 {
                let mut wcz_t = [[[P128::ZERO; 5]; 7]; 32];
                for zp in 0..32 {
                    let z0 = 2 * zp;
                    let z1 = z0 + 1;
                    for ti in [0usize, 2, 3, 4, 5, 6] {
                        let t = pts[ti];
                        for x in 0..5 {
                            wcz_t[zp][ti][x] = w_cz[z0][x] + (w_cz[z1][x] - w_cz[z0][x]) * t;
                        }
                    }
                }
                (0..N_INST)
                    .into_par_iter()
                    .fold(
                        || [P128::ZERO; 7],
                        |mut acc, inst| {
                            let ei = eq_ap_i[inst];
                            let aw = &a_u64[inst];
                            let mut inst_acc = [[[0i128; 2]; 5]; 7];
                            for zp in 0..32 {
                                let z0 = 2 * zp;
                                let z1 = z0 + 1;
                                let mut a0 = [0i64; 25];
                                let mut da = [0i64; 25];
                                for l in 0..25 {
                                    let x0 = walsh_i64(aw[l] >> z0);
                                    let x1 = walsh_i64(aw[l] >> z1);
                                    a0[l] = x0;
                                    da[l] = x1 - x0;
                                }
                                for ti in [0usize, 2, 3, 4, 5, 6] {
                                    let t = ti as i64;
                                    let wz = &wcz_t[zp][ti];
                                    for x in 0..5 {
                                        let mut prod = 1i64;
                                        for y in 0..5 {
                                            let l = 5 * y + x;
                                            prod *= a0[l] + da[l] * t;
                                        }
                                        acc_p128_i64(&mut inst_acc[ti][x], wz[x], prod);
                                    }
                                }
                            }
                            for ti in [0usize, 2, 3, 4, 5, 6] {
                                let mut s = P128::ZERO;
                                for x in 0..5 {
                                    s += acc_limbs_to_p128(inst_acc[ti][x]);
                                }
                                acc[ti] += ei * s;
                            }
                            acc
                        },
                    )
                    .reduce(
                        || [P128::ZERO; 7],
                        |mut a, b| {
                            for i in 0..7 {
                                a[i] += b[i];
                            }
                            a
                        },
                    )
            } else if v == 1 {
                let half_z = 16usize;
                let mut wcz_t = [[[P128::ZERO; 5]; 7]; 16];
                for zp in 0..half_z {
                    let z0 = 2 * zp;
                    let z1 = z0 + 1;
                    for ti in [0usize, 2, 3, 4, 5, 6] {
                        let t = pts[ti];
                        for x in 0..5 {
                            wcz_t[zp][ti][x] = w_cz[z0][x] + (w_cz[z1][x] - w_cz[z0][x]) * t;
                        }
                    }
                }
                let r0 = r_c[0];
                let mut r0_pows = [P128::ONE; 6];
                for k in 1..6 {
                    r0_pows[k] = r0_pows[k - 1] * r0;
                }
                (0..N_INST)
                    .into_par_iter()
                    .fold(
                        || [P128::ZERO; 7],
                        |mut acc, inst| {
                            let ei = eq_ap_i[inst];
                            let aw = &a_u64[inst];
                            let mut inst_acc = [[[0i128; 2]; 6]; 7];
                            for zp in 0..half_z {
                                let sh = 4 * zp;
                                let mut a0 = [(0i64, 0i64); 25];
                                let mut da = [(0i64, 0i64); 25];
                                for l in 0..25 {
                                    let nib = ((aw[l] >> sh) & 15) as usize;
                                    let p0 = I64_POLY2[nib & 3];
                                    let p1 = I64_POLY2[nib >> 2];
                                    a0[l] = p0;
                                    da[l] = (p1.0 - p0.0, p1.1 - p0.1);
                                }
                                for ti in [0usize, 2, 3, 4, 5, 6] {
                                    let t = ti as i64;
                                    let wz = &wcz_t[zp][ti];
                                    for x in 0..5 {
                                        let mut poly = [0i64; 6];
                                        poly[0] = 1;
                                        for y in 0..5 {
                                            let l = 5 * y + x;
                                            let f0 = a0[l].0 + da[l].0 * t;
                                            let f1 = a0[l].1 + da[l].1 * t;
                                            for k in (1..=(y + 1)).rev() {
                                                poly[k] = poly[k] * f0 + poly[k - 1] * f1;
                                            }
                                            poly[0] *= f0;
                                        }
                                        for k in 0..6 {
                                            acc_p128_i64(&mut inst_acc[ti][k], wz[x], poly[k]);
                                        }
                                    }
                                }
                            }
                            for ti in [0usize, 2, 3, 4, 5, 6] {
                                let mut s = P128::ZERO;
                                for k in 0..6 {
                                    s += acc_limbs_to_p128(inst_acc[ti][k]) * r0_pows[k];
                                }
                                acc[ti] += ei * s;
                            }
                            acc
                        },
                    )
                    .reduce(
                        || [P128::ZERO; 7],
                        |mut a, b| {
                            for i in 0..7 {
                                a[i] += b[i];
                            }
                            a
                        },
                    )
            } else if v < Z_VARS {
                let cur_z = N_Z >> v;
                let half_z = cur_z / 2;
                let mut wcz_t = [[[P128::ZERO; 5]; 7]; 16];
                for zp in 0..half_z {
                    let z0 = 2 * zp;
                    let z1 = z0 + 1;
                    for ti in [0usize, 2, 3, 4, 5, 6] {
                        let t = pts[ti];
                        for x in 0..5 {
                            wcz_t[zp][ti][x] = w_cz[z0][x] + (w_cz[z1][x] - w_cz[z0][x]) * t;
                        }
                    }
                }
                if v == 2 || v == 3 {
                    let lut4 = fold_lut4(r_c[0]);
                    let lut16 = fold_lut16(&lut4, r_c[1]);
                    let lut256 = if v == 3 {
                        fold_lut256(&lut16, r_c[2])
                    } else {
                        [P128::ZERO; 256]
                    };
                    (0..N_INST)
                        .into_par_iter()
                        .fold(
                            || [P128::ZERO; 7],
                            |mut acc, inst| {
                                let ei = eq_ap_i[inst];
                                let aw = &a_u64[inst];
                                let mut inst_acc = [P128::ZERO; 7];
                                for zp in 0..half_z {
                                    let mut a0 = [P128::ZERO; 25];
                                    let mut da = [P128::ZERO; 25];
                                    if v == 2 {
                                        let sh = 8 * zp;
                                        for l in 0..25 {
                                            let byte = ((aw[l] >> sh) & 255) as usize;
                                            a0[l] = lut16[byte & 15];
                                            da[l] = lut16[byte >> 4] - a0[l];
                                        }
                                    } else {
                                        let sh = 16 * zp;
                                        for l in 0..25 {
                                            let w16 = ((aw[l] >> sh) & 0xffff) as usize;
                                            a0[l] = lut256[w16 & 255];
                                            da[l] = lut256[w16 >> 8] - a0[l];
                                        }
                                    }
                                    let mut at = a0;
                                    for ti in [0usize, 2, 3, 4, 5, 6] {
                                        if ti == 2 {
                                            for l in 0..25 {
                                                at[l] = a0[l] + da[l] + da[l];
                                            }
                                        } else if ti > 2 {
                                            for l in 0..25 {
                                                at[l] += da[l];
                                            }
                                        }
                                        let wz = &wcz_t[zp][ti];
                                        let mut inner = P128::ZERO;
                                        for x in 0..5 {
                                            let mut prod = at[x];
                                            for y in 1..5 {
                                                prod *= at[5 * y + x];
                                            }
                                            inner += wz[x] * prod;
                                        }
                                        inst_acc[ti] += inner;
                                    }
                                }
                                for ti in [0usize, 2, 3, 4, 5, 6] {
                                    acc[ti] += ei * inst_acc[ti];
                                }
                                acc
                            },
                        )
                        .reduce(
                            || [P128::ZERO; 7],
                            |mut a, b| {
                                for i in 0..7 {
                                    a[i] += b[i];
                                }
                                a
                            },
                        )
                } else {
                    let a_slice = if ping_c_is_a {
                        &buf25_a[..cur_len_c]
                    } else {
                        &buf25_b[..cur_len_c]
                    };
                    (0..N_INST)
                        .into_par_iter()
                        .fold(
                            || [P128::ZERO; 7],
                            |mut acc, inst| {
                                let ei = eq_ap_i[inst];
                                let mut inst_acc = [P128::ZERO; 7];
                                for zp in 0..half_z {
                                    let idx0 = inst * cur_z + 2 * zp;
                                    let a0 = &a_slice[idx0];
                                    let a1 = &a_slice[idx0 + 1];
                                    let mut da = [P128::ZERO; 25];
                                    for l in 0..25 {
                                        da[l] = a1[l] - a0[l];
                                    }
                                    let mut at = *a0;
                                    for ti in [0usize, 2, 3, 4, 5, 6] {
                                        if ti == 2 {
                                            for l in 0..25 {
                                                at[l] = a0[l] + da[l] + da[l];
                                            }
                                        } else if ti > 2 {
                                            for l in 0..25 {
                                                at[l] += da[l];
                                            }
                                        }
                                        let wz = &wcz_t[zp][ti];
                                        let mut inner = P128::ZERO;
                                        for x in 0..5 {
                                            let mut prod = at[x];
                                            for y in 1..5 {
                                                prod *= at[5 * y + x];
                                            }
                                            inner += wz[x] * prod;
                                        }
                                        inst_acc[ti] += inner;
                                    }
                                }
                                for ti in [0usize, 2, 3, 4, 5, 6] {
                                    acc[ti] += ei * inst_acc[ti];
                                }
                                acc
                            },
                        )
                        .reduce(
                            || [P128::ZERO; 7],
                            |mut a, b| {
                                for i in 0..7 {
                                    a[i] += b[i];
                                }
                                a
                            },
                        )
                }
            } else {
                let half_inst = cur_len_c / 2;
                let wz = &w_cz[0];
                let a_slice = if ping_c_is_a {
                    &buf25_a[..cur_len_c]
                } else {
                    &buf25_b[..cur_len_c]
                };
                (0..half_inst)
                    .into_par_iter()
                    .fold(
                        || [P128::ZERO; 7],
                        |mut acc, ip| {
                            let i0 = 2 * ip;
                            let i1 = i0 + 1;
                            let ei0 = eq_ap_i[i0];
                            let dei = eq_ap_i[i1] - ei0;
                            let a0 = &a_slice[i0];
                            let a1 = &a_slice[i1];
                            let mut da = [P128::ZERO; 25];
                            for l in 0..25 {
                                da[l] = a1[l] - a0[l];
                            }
                            let mut at = *a0;
                            for ti in [0usize, 2, 3, 4, 5, 6] {
                                if ti == 2 {
                                    for l in 0..25 {
                                        at[l] = a0[l] + da[l] + da[l];
                                    }
                                } else if ti > 2 {
                                    for l in 0..25 {
                                        at[l] += da[l];
                                    }
                                }
                                let t = pts[ti];
                                let ei_t = ei0 + dei * t;
                                let mut inner = P128::ZERO;
                                for x in 0..5 {
                                    let mut prod = at[x];
                                    for y in 1..5 {
                                        prod *= at[5 * y + x];
                                    }
                                    inner += wz[x] * prod;
                                }
                                acc[ti] += ei_t * inner;
                            }
                            acc
                        },
                    )
                    .reduce(
                        || [P128::ZERO; 7],
                        |mut a, b| {
                            for i in 0..7 {
                                a[i] += b[i];
                            }
                            a
                        },
                    )
            };

            let sent = vec![sums[0], sums[2], sums[3], sums[4], sums[5], sums[6]];
            let r = transcript.step_absorb_scalars_and_squeeze_1(&sent);
            r_c[v] = r;
            target = verify_sumcheck_step(&sent, target, r);
            theta_c_polys.push(sent);

            if v < 3 {
                w_cz = fold_slice_5(&w_cz, r);
            } else if v == 3 {
                let half_z = 4usize;
                let lut4 = fold_lut4(r_c[0]);
                let lut16 = fold_lut16(&lut4, r_c[1]);
                let lut256 = fold_lut256(&lut16, r_c[2]);
                cur_len_c = N_INST * half_z;
                buf25_a[..cur_len_c]
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(idx, out)| {
                        let inst = idx / half_z;
                        let zp = idx % half_z;
                        let sh = 16 * zp;
                        let aw = &a_u64[inst];
                        for l in 0..25 {
                            let w16 = ((aw[l] >> sh) & 0xffff) as usize;
                            let a = lut256[w16 & 255];
                            let b = lut256[w16 >> 8];
                            out[l] = a + (b - a) * r;
                        }
                    });
                ping_c_is_a = true;
                w_cz = fold_slice_5(&w_cz, r);
            } else if v < Z_VARS {
                if ping_c_is_a {
                    fold_slice_25_into(&buf25_a[..cur_len_c], &mut buf25_b, r);
                } else {
                    fold_slice_25_into(&buf25_b[..cur_len_c], &mut buf25_a, r);
                }
                cur_len_c /= 2;
                ping_c_is_a = !ping_c_is_a;
                w_cz = fold_slice_5(&w_cz, r);
            } else {
                if ping_c_is_a {
                    fold_slice_25_into(&buf25_a[..cur_len_c], &mut buf25_b, r);
                } else {
                    fold_slice_25_into(&buf25_b[..cur_len_c], &mut buf25_a, r);
                }
                cur_len_c /= 2;
                ping_c_is_a = !ping_c_is_a;
                eq_ap_i = fold_lsb_vec(&eq_ap_i, r);
            }
        }
        assert_eq!(cur_len_c, 1);
        let v_a_c = if ping_c_is_a { buf25_a[0] } else { buf25_b[0] };
        let eta_r = transcript.step_absorb_scalars_and_squeeze_1(&v_a_c);

        let r_c_z: [P128; Z_VARS] = r_c[0..Z_VARS].try_into().unwrap();
        let r_c_inst: [P128; INST_VARS] = r_c[Z_VARS..TOTAL_GKR_VARS].try_into().unwrap();
        {
            let e_inst = eq_eval(&r_ap_inst, &r_c_inst);
            let e_z0 = eq_eval(&r_ap_z, &r_c_z);
            let e_z1 = eq_rot_64(&r_ap_z, &r_c_z, 1);
            let mut expected = P128::ZERO;
            for x in 0..5 {
                let mut prod = P128::ONE;
                for y in 0..5 {
                    prod *= v_a_c[5 * y + x];
                }
                expected += (gamma_c[x] * e_z0 + gamma_c[5 + x] * e_z1) * prod;
            }
            assert_eq!(target, e_inst * expected, "theta_C check failed");
        }

        round_proofs.push(GkrRoundProof {
            chi_polys,
            v_bpi,
            theta_apply_polys,
            v_a_ap,
            v_c,
            v_crot,
            theta_c_polys,
            v_a_c,
        });

        let eta = powers_of(eta_r, 50);
        let w1: [P128; 25] = eta[0..25].try_into().unwrap();
        let w2: [P128; 25] = eta[25..50].try_into().unwrap();
        target = (0..25)
            .map(|l| w1[l] * v_a_ap[l] + w2[l] * v_a_c[l])
            .fold(P128::ZERO, |a, b| a + b);
        pt1_z = r_ap_z;
        pt1_inst = r_ap_inst;
        pt1_w = w1;
        pt2 = Some((r_c_z, r_c_inst, w2));
    }

    // Final `A_merge` (deg 2, 20 vars)
    let a_in_u64 = build_round_inputs(s_states, 0);
    let (z2, i2, w2_arr) = pt2.unwrap();
    let mut eq1_z = eval_eq_lsb(&pt1_z, P128::ONE);
    let mut eq1_i = eval_eq_lsb(&pt1_inst, P128::ONE);
    let mut eq2_z = eval_eq_lsb(&z2, P128::ONE);
    let mut eq2_i = eval_eq_lsb(&i2, P128::ONE);
    let mut a_m_2: Vec<[P128; 2]> = Vec::new();
    let mut merge_polys = Vec::with_capacity(TOTAL_GKR_VARS);
    let mut r_in = [P128::ZERO; TOTAL_GKR_VARS];

    for v in 0..TOTAL_GKR_VARS {
        let sums: [P128; 3] = if v == 0 {
            let mut ez1_t = [[P128::ZERO; 3]; 32];
            let mut ez2_t = [[P128::ZERO; 3]; 32];
            for zp in 0..32 {
                let z0 = 2 * zp;
                let z1 = z0 + 1;
                ez1_t[zp][0] = eq1_z[z0];
                ez1_t[zp][2] = eq1_z[z1] + eq1_z[z1] - eq1_z[z0];
                ez2_t[zp][0] = eq2_z[z0];
                ez2_t[zp][2] = eq2_z[z1] + eq2_z[z1] - eq2_z[z0];
            }
            (0..N_INST)
                .into_par_iter()
                .fold(
                    || [P128::ZERO; 3],
                    |mut acc, inst| {
                        let e1i = eq1_i[inst];
                        let e2i = eq2_i[inst];
                        let aw = &a_in_u64[inst];
                        let mut acc1_0 = P128::ZERO;
                        let mut acc1_2 = P128::ZERO;
                        let mut acc2_0 = P128::ZERO;
                        let mut acc2_2 = P128::ZERO;
                        for zp in 0..32 {
                            let z0 = 2 * zp;
                            let z1 = z0 + 1;
                            let mut s0 = P128::ZERO;
                            let mut s1 = P128::ZERO;
                            let mut t0 = P128::ZERO;
                            let mut t1 = P128::ZERO;
                            for l in 0..25 {
                                let b0 = (aw[l] >> z0) & 1;
                                let b1 = (aw[l] >> z1) & 1;
                                if b0 == 0 {
                                    s0 += pt1_w[l];
                                    t0 += w2_arr[l];
                                } else {
                                    s0 -= pt1_w[l];
                                    t0 -= w2_arr[l];
                                }
                                if b1 == 0 {
                                    s1 += pt1_w[l];
                                    t1 += w2_arr[l];
                                } else {
                                    s1 -= pt1_w[l];
                                    t1 -= w2_arr[l];
                                }
                            }
                            let s2 = s1 + s1 - s0;
                            let t2 = t1 + t1 - t0;
                            acc1_0 += ez1_t[zp][0] * s0;
                            acc1_2 += ez1_t[zp][2] * s2;
                            acc2_0 += ez2_t[zp][0] * t0;
                            acc2_2 += ez2_t[zp][2] * t2;
                        }
                        acc[0] += e1i * acc1_0 + e2i * acc2_0;
                        acc[2] += e1i * acc1_2 + e2i * acc2_2;
                        acc
                    },
                )
                .reduce(
                    || [P128::ZERO; 3],
                    |mut a, b| {
                        a[0] += b[0];
                        a[2] += b[2];
                        a
                    },
                )
        } else if v < Z_VARS {
            let cur_z = N_Z >> v;
            let half_z = cur_z / 2;
            (0..N_INST)
                .into_par_iter()
                .fold(
                    || [P128::ZERO; 3],
                    |mut acc, inst| {
                        let e1i = eq1_i[inst];
                        let e2i = eq2_i[inst];
                        let mut acc1_0 = P128::ZERO;
                        let mut acc1_2 = P128::ZERO;
                        let mut acc2_0 = P128::ZERO;
                        let mut acc2_2 = P128::ZERO;
                        for zp in 0..half_z {
                            let z0 = 2 * zp;
                            let z1 = z0 + 1;
                            let a0 = a_m_2[inst * cur_z + z0];
                            let a1 = a_m_2[inst * cur_z + z1];
                            let ez1_2 = eq1_z[z1] + eq1_z[z1] - eq1_z[z0];
                            let ez2_2 = eq2_z[z1] + eq2_z[z1] - eq2_z[z0];
                            let s2 = a1[0] + a1[0] - a0[0];
                            let t2 = a1[1] + a1[1] - a0[1];
                            acc1_0 += eq1_z[z0] * a0[0];
                            acc1_2 += ez1_2 * s2;
                            acc2_0 += eq2_z[z0] * a0[1];
                            acc2_2 += ez2_2 * t2;
                        }
                        acc[0] += e1i * acc1_0 + e2i * acc2_0;
                        acc[2] += e1i * acc1_2 + e2i * acc2_2;
                        acc
                    },
                )
                .reduce(
                    || [P128::ZERO; 3],
                    |mut a, b| {
                        a[0] += b[0];
                        a[2] += b[2];
                        a
                    },
                )
        } else {
            let half_inst = a_m_2.len() / 2;
            (0..half_inst)
                .into_par_iter()
                .fold(
                    || [P128::ZERO; 3],
                    |mut acc, ip| {
                        let i0 = 2 * ip;
                        let i1 = i0 + 1;
                        let ez1_0 = eq1_z[0] * eq1_i[i0];
                        let ez1_1 = eq1_z[0] * eq1_i[i1];
                        let ez2_0 = eq2_z[0] * eq2_i[i0];
                        let ez2_1 = eq2_z[0] * eq2_i[i1];
                        let a0 = a_m_2[i0];
                        let a1 = a_m_2[i1];
                        let ez1_2 = ez1_1 + ez1_1 - ez1_0;
                        let ez2_2 = ez2_1 + ez2_1 - ez2_0;
                        let s2 = a1[0] + a1[0] - a0[0];
                        let t2 = a1[1] + a1[1] - a0[1];
                        acc[0] += ez1_0 * a0[0] + ez2_0 * a0[1];
                        acc[2] += ez1_2 * s2 + ez2_2 * t2;
                        acc
                    },
                )
                .reduce(
                    || [P128::ZERO; 3],
                    |mut a, b| {
                        a[0] += b[0];
                        a[2] += b[2];
                        a
                    },
                )
        };
        let sent = vec![sums[0], sums[2]];
        let r = transcript.step_absorb_scalars_and_squeeze_1(&sent);
        r_in[v] = r;
        target = verify_sumcheck_step(&sent, target, r);
        merge_polys.push(sent);

        if v == 0 {
            let half_z = 32usize;
            let lut = fold_lut4(r);
            a_m_2 = (0..(N_INST * half_z))
                .into_par_iter()
                .map(|idx| {
                    let inst = idx / half_z;
                    let zp = idx % half_z;
                    let z0 = 2 * zp;
                    let aw = &a_in_u64[inst];
                    let mut s = P128::ZERO;
                    let mut t = P128::ZERO;
                    for l in 0..25 {
                        let bits = ((aw[l] >> z0) & 3) as usize;
                        let v_f = lut[bits];
                        s += pt1_w[l] * v_f;
                        t += w2_arr[l] * v_f;
                    }
                    [s, t]
                })
                .collect();
            eq1_z = fold_lsb_vec(&eq1_z, r);
            eq2_z = fold_lsb_vec(&eq2_z, r);
        } else if v < Z_VARS {
            a_m_2 = (0..a_m_2.len() / 2)
                .into_par_iter()
                .map(|i| {
                    let a = a_m_2[2 * i];
                    let b = a_m_2[2 * i + 1];
                    [a[0] + (b[0] - a[0]) * r, a[1] + (b[1] - a[1]) * r]
                })
                .collect();
            eq1_z = fold_lsb_vec(&eq1_z, r);
            eq2_z = fold_lsb_vec(&eq2_z, r);
        } else {
            a_m_2 = (0..a_m_2.len() / 2)
                .into_par_iter()
                .map(|i| {
                    let a = a_m_2[2 * i];
                    let b = a_m_2[2 * i + 1];
                    [a[0] + (b[0] - a[0]) * r, a[1] + (b[1] - a[1]) * r]
                })
                .collect();
            eq1_i = fold_lsb_vec(&eq1_i, r);
            eq2_i = fold_lsb_vec(&eq2_i, r);
        }
    }

    let r_z_in: [P128; Z_VARS] = r_in[0..Z_VARS].try_into().unwrap();
    let r_inst_in: [P128; INST_VARS] = r_in[Z_VARS..TOTAL_GKR_VARS].try_into().unwrap();
    let eq_z_in = eval_eq_lsb(&r_z_in, P128::ONE);
    let eq_i_in = eval_eq_lsb(&r_inst_in, P128::ONE);
    let v_a_in: [P128; 25] = (0..N_INST)
        .into_par_iter()
        .fold(
            || [P128::ZERO; 25],
            |mut acc, inst| {
                let ei = eq_i_in[inst];
                let aw = &a_in_u64[inst];
                let mut lane_z = [P128::ZERO; 25];
                for z in 0..64 {
                    let ez = eq_z_in[z];
                    for l in 0..25 {
                        if ((aw[l] >> z) & 1) == 0 {
                            lane_z[l] += ez;
                        } else {
                            lane_z[l] -= ez;
                        }
                    }
                }
                for l in 0..25 {
                    acc[l] += ei * lane_z[l];
                }
                acc
            },
        )
        .reduce(
            || [P128::ZERO; 25],
            |mut a, b| {
                for l in 0..25 {
                    a[l] += b[l];
                }
                a
            },
        );
    transcript.step_absorb_scalars(&v_a_in);
    {
        let e1 = eq_eval(&pt1_z, &r_z_in) * eq_eval(&pt1_inst, &r_inst_in);
        let e2 = eq_eval(&z2, &r_z_in) * eq_eval(&i2, &r_inst_in);
        let expected: P128 = (0..25)
            .map(|l| (e1 * pt1_w[l] + e2 * w2_arr[l]) * v_a_in[l])
            .fold(P128::ZERO, |a, b| a + b);
        assert_eq!(target, expected, "A_merge final check failed");
    }

    let r_lane_in: [P128; 5] = sponge_squeeze_many(transcript, 5).try_into().unwrap();
    let w_lane_in_all = eval_eq_lsb(&r_lane_in, P128::ONE);
    let u_in_claim: P128 = (0..25)
        .map(|l| w_lane_in_all[l] * v_a_in[l])
        .fold(P128::ZERO, |a, b| a + b);
    let w_sum_in: P128 = w_lane_in_all[0..25]
        .iter()
        .copied()
        .fold(P128::ZERO, |a, b| a + b);
    let b_in_claim = (w_sum_in - u_in_claim) * INV_TWO;

    let proof = KeccakGkrProof {
        b_out_claim,
        rounds: round_proofs,
        merge_polys,
        v_a_in,
    };
    let out = KeccakGkrOutput {
        r_z_out,
        r_inst_out,
        r_lane_out,
        b_out_claim,
        r_z_in,
        r_inst_in,
        r_lane_in,
        b_in_claim,
    };
    (proof, out)
}

pub fn verify_keccak_gkr(
    proof: &KeccakGkrProof,
    transcript: &mut SpongeTranscript,
) -> Result<KeccakGkrOutput, &'static str> {
    if proof.rounds.len() != ROUNDS_PER_SEG || proof.merge_polys.len() != TOTAL_GKR_VARS {
        return Err("invalid keccak gkr proof shape");
    }

    let init_ch = sponge_squeeze_many(transcript, Z_VARS + INST_VARS + 5);
    let r_z_out: [P128; Z_VARS] = init_ch[0..Z_VARS].try_into().unwrap();
    let r_inst_out: [P128; INST_VARS] = init_ch[Z_VARS..Z_VARS + INST_VARS].try_into().unwrap();
    let r_lane_out: [P128; 5] = init_ch[Z_VARS + INST_VARS..].try_into().unwrap();
    let w_lane_out_all = eval_eq_lsb(&r_lane_out, P128::ONE);
    let w_lane_out: [P128; 25] = w_lane_out_all[0..25].try_into().unwrap();

    transcript.step_absorb_scalar(proof.b_out_claim);
    let w_sum_out: P128 = w_lane_out.iter().copied().fold(P128::ZERO, |a, b| a + b);
    let mut target = w_sum_out - (proof.b_out_claim + proof.b_out_claim);

    let mut pt1_z = r_z_out;
    let mut pt1_inst = r_inst_out;
    let mut pt1_w = w_lane_out;
    let mut pt2: Option<([P128; Z_VARS], [P128; INST_VARS], [P128; 25])> = None;

    for (idx, rp) in proof.rounds.iter().enumerate() {
        let rnd_in_seg = ROUNDS_PER_SEG - 1 - idx;
        if rp.chi_polys.len() != TOTAL_GKR_VARS
            || rp.theta_apply_polys.len() != TOTAL_GKR_VARS
            || rp.theta_c_polys.len() != TOTAL_GKR_VARS
        {
            return Err("invalid round poly len");
        }

        // 1. chi + iota
        let mut r_chi = [P128::ZERO; TOTAL_GKR_VARS];
        for (v, sent) in rp.chi_polys.iter().enumerate() {
            let exp_len = if v < Z_VARS || v >= Z_VARS + PERM_VARS { 5 } else { 4 };
            if sent.len() != exp_len {
                return Err("bad chi poly degree");
            }
            let r = transcript.step_absorb_scalars_and_squeeze_1(sent);
            r_chi[v] = r;
            target = verify_sumcheck_step(sent, target, r);
        }
        let alpha_pi_r = transcript.step_absorb_scalars_and_squeeze_1(&rp.v_bpi);
        let r_chi_z: [P128; Z_VARS] = r_chi[0..Z_VARS].try_into().unwrap();
        let r_chi_inst: [P128; INST_VARS] = r_chi[Z_VARS..TOTAL_GKR_VARS].try_into().unwrap();

        let e1 = eq_eval(&pt1_z, &r_chi_z) * eq_eval(&pt1_inst, &r_chi_inst);
        let (e2, w2_arr) = match pt2 {
            Some((z2, i2, w2)) => (eq_eval(&z2, &r_chi_z) * eq_eval(&i2, &r_chi_inst), w2),
            None => (P128::ZERO, [P128::ZERO; 25]),
        };
        let s_rc = eval_s_rc(&r_chi_inst[PERM_VARS..], &r_chi_z, rnd_in_seg);
        let mut expected = P128::ZERO;
        for y in 0..5 {
            for x in 0..5 {
                let l = 5 * y + x;
                let a = rp.v_bpi[l];
                let b = rp.v_bpi[5 * y + (x + 1) % 5];
                let c = rp.v_bpi[5 * y + (x + 2) % 5];
                let mut chi = a * (P128::ONE - b + c + b * c) * INV_TWO;
                if l == 0 {
                    chi *= s_rc;
                }
                expected += (e1 * pt1_w[l] + e2 * w2_arr[l]) * chi;
            }
        }
        if target != expected {
            return Err("chi final check mismatch");
        }

        // 2. theta_apply
        let alpha_pi = powers_of(alpha_pi_r, 25);
        target = (0..25)
            .map(|l| alpha_pi[l] * rp.v_bpi[l])
            .fold(P128::ZERO, |a, b| a + b);
        let mut alpha_theta = [P128::ZERO; 25];
        for src in 0..25 {
            alpha_theta[src] = alpha_pi[pi_dst_of_src(src)];
        }
        let mut r_ap = [P128::ZERO; TOTAL_GKR_VARS];
        for (v, sent) in rp.theta_apply_polys.iter().enumerate() {
            if sent.len() != 4 {
                return Err("bad theta_apply poly degree");
            }
            let r = transcript.step_absorb_scalars_and_squeeze_1(sent);
            r_ap[v] = r;
            target = verify_sumcheck_step(sent, target, r);
        }
        let mut buf35 = Vec::with_capacity(35);
        buf35.extend_from_slice(&rp.v_a_ap);
        buf35.extend_from_slice(&rp.v_c);
        buf35.extend_from_slice(&rp.v_crot);
        let gamma_c_r = transcript.step_absorb_scalars_and_squeeze_1(&buf35);
        let r_ap_z: [P128; Z_VARS] = r_ap[0..Z_VARS].try_into().unwrap();
        let r_ap_inst: [P128; INST_VARS] = r_ap[Z_VARS..TOTAL_GKR_VARS].try_into().unwrap();

        let e_inst = eq_eval(&r_chi_inst, &r_ap_inst);
        let mut expected_ap = P128::ZERO;
        for src in 0..25 {
            let lx = src % 5;
            let e_z = eq_rot_64(&r_chi_z, &r_ap_z, RHO_OFFSETS[src]);
            expected_ap += alpha_theta[src]
                * e_z
                * rp.v_a_ap[src]
                * rp.v_c[(lx + 4) % 5]
                * rp.v_crot[(lx + 1) % 5];
        }
        if target != e_inst * expected_ap {
            return Err("theta_apply final check mismatch");
        }

        // 3. theta_C
        let gamma_c = powers_of(gamma_c_r, 10);
        target = (0..5)
            .map(|x| gamma_c[x] * rp.v_c[x] + gamma_c[5 + x] * rp.v_crot[x])
            .fold(P128::ZERO, |a, b| a + b);
        let mut r_c = [P128::ZERO; TOTAL_GKR_VARS];
        for (v, sent) in rp.theta_c_polys.iter().enumerate() {
            if sent.len() != 6 {
                return Err("bad theta_c poly degree");
            }
            let r = transcript.step_absorb_scalars_and_squeeze_1(sent);
            r_c[v] = r;
            target = verify_sumcheck_step(sent, target, r);
        }
        let eta_r = transcript.step_absorb_scalars_and_squeeze_1(&rp.v_a_c);
        let r_c_z: [P128; Z_VARS] = r_c[0..Z_VARS].try_into().unwrap();
        let r_c_inst: [P128; INST_VARS] = r_c[Z_VARS..TOTAL_GKR_VARS].try_into().unwrap();

        let e_inst_c = eq_eval(&r_ap_inst, &r_c_inst);
        let e_z0 = eq_eval(&r_ap_z, &r_c_z);
        let e_z1 = eq_rot_64(&r_ap_z, &r_c_z, 1);
        let mut expected_c = P128::ZERO;
        for x in 0..5 {
            let mut prod = P128::ONE;
            for y in 0..5 {
                prod *= rp.v_a_c[5 * y + x];
            }
            expected_c += (gamma_c[x] * e_z0 + gamma_c[5 + x] * e_z1) * prod;
        }
        if target != e_inst_c * expected_c {
            return Err("theta_C final check mismatch");
        }

        let eta = powers_of(eta_r, 50);
        let w1: [P128; 25] = eta[0..25].try_into().unwrap();
        let w2: [P128; 25] = eta[25..50].try_into().unwrap();
        target = (0..25)
            .map(|l| w1[l] * rp.v_a_ap[l] + w2[l] * rp.v_a_c[l])
            .fold(P128::ZERO, |a, b| a + b);
        pt1_z = r_ap_z;
        pt1_inst = r_ap_inst;
        pt1_w = w1;
        pt2 = Some((r_c_z, r_c_inst, w2));
    }

    // Final A_merge
    let (z2, i2, w2_arr) = pt2.unwrap();
    let mut r_in = [P128::ZERO; TOTAL_GKR_VARS];
    for (v, sent) in proof.merge_polys.iter().enumerate() {
        if sent.len() != 2 {
            return Err("bad merge poly degree");
        }
        let r = transcript.step_absorb_scalars_and_squeeze_1(sent);
        r_in[v] = r;
        target = verify_sumcheck_step(sent, target, r);
    }
    transcript.step_absorb_scalars(&proof.v_a_in);
    let r_z_in: [P128; Z_VARS] = r_in[0..Z_VARS].try_into().unwrap();
    let r_inst_in: [P128; INST_VARS] = r_in[Z_VARS..TOTAL_GKR_VARS].try_into().unwrap();
    let e1 = eq_eval(&pt1_z, &r_z_in) * eq_eval(&pt1_inst, &r_inst_in);
    let e2 = eq_eval(&z2, &r_z_in) * eq_eval(&i2, &r_inst_in);
    let expected_m: P128 = (0..25)
        .map(|l| (e1 * pt1_w[l] + e2 * w2_arr[l]) * proof.v_a_in[l])
        .fold(P128::ZERO, |a, b| a + b);
    if target != expected_m {
        return Err("A_merge final check mismatch");
    }

    let r_lane_in: [P128; 5] = sponge_squeeze_many(transcript, 5).try_into().unwrap();
    let w_lane_in_all = eval_eq_lsb(&r_lane_in, P128::ONE);
    let u_in_claim: P128 = (0..25)
        .map(|l| w_lane_in_all[l] * proof.v_a_in[l])
        .fold(P128::ZERO, |a, b| a + b);
    let w_sum_in: P128 = w_lane_in_all[0..25]
        .iter()
        .copied()
        .fold(P128::ZERO, |a, b| a + b);
    let b_in_claim = (w_sum_in - u_in_claim) * INV_TWO;

    Ok(KeccakGkrOutput {
        r_z_out,
        r_inst_out,
        r_lane_out,
        b_out_claim: proof.b_out_claim,
        r_z_in,
        r_inst_in,
        r_lane_in,
        b_in_claim,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn test_keccak_gkr_fips_trajectory_verify_tamper_and_export() {
        use sha3::{Digest, Keccak256};
        // Also verify 1 permutation's 24-round trajectory matches FIPS Keccak-256!
        let msg = [0x42u8; 32];
        let mut fips_state = [0u64; 25];
        for i in 0..4 {
            fips_state[i] = u64::from_le_bytes(msg[8 * i..8 * i + 8].try_into().unwrap());
        }
        fips_state[4] = 0x01;
        fips_state[16] = 1u64 << 63;
        let mut cur = fips_state;
        for r in 0..24 {
            let (_, _, nxt) = keccak_one_round_parts(&cur, r);
            cur = nxt;
        }
        let mut got_digest = [0u8; 32];
        for i in 0..4 {
            got_digest[8 * i..8 * i + 8].copy_from_slice(&cur[i].to_le_bytes());
        }
        let expected_fips: [u8; 32] = Keccak256::digest(msg).into();
        assert_eq!(got_digest, expected_fips, "round trajectory must match FIPS Keccak-256");
        assert_eq!(got_digest, keccak256::hash(&msg));

        let mut s_states = vec![[[0u64; 25]; KECCAK_STATES]; N_PERMS];
        for (p, traj) in s_states.iter_mut().enumerate() {
            let mut st = [0u64; 25];
            st[0] = (p as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            st[1] = (p as u64) ^ 0xdead_beef_cafe_babe;
            traj[0] = st;
            for seg in 0..KECCAK_SEGMENTS {
                let (_, _, s1) = keccak_one_round_parts(&st, 2 * seg);
                let (_, _, s2) = keccak_one_round_parts(&s1, 2 * seg + 1);
                traj[seg + 1] = s2;
                st = s2;
            }
        }

        let init_tr = SpongeTranscript::new_stage2_p128();
        let mut tr_p = init_tr.clone();
        let t0 = Instant::now();
        let (proof, out_p) = prove_keccak_gkr(&s_states, &mut tr_p);
        let dt_p = t0.elapsed().as_secs_f64();
        assert_eq!(proof.num_scalars(), 816);
        assert_eq!(proof.encoded_len(), 13_056);

        let mut encoded = Vec::new();
        proof.encode_into(&mut encoded);
        let (decoded, used) = KeccakGkrProof::decode_from(&encoded).expect("decode KeccakGkrProof");
        assert_eq!(used, encoded.len());
        assert_eq!(decoded, proof);

        let mut tr_v = init_tr.clone();
        let t1 = Instant::now();
        let out_v = verify_keccak_gkr(&decoded, &mut tr_v).expect("verify_keccak_gkr must pass");
        let dt_v = t1.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(out_p, out_v);
        assert_eq!(tr_p.state, tr_v.state);
        println!(
            "Keccak-GKR (1,024 perms, 20 vars): prove={dt_p:.4}s | verify={dt_v:.3}ms | scalars={} ({} B)",
            proof.num_scalars(),
            proof.encoded_len()
        );

        let mut bad = decoded.clone();
        bad.v_a_in[0] += P128::ONE;
        let mut tr_bad = init_tr.clone();
        assert!(verify_keccak_gkr(&bad, &mut tr_bad).is_err());
    }
}
