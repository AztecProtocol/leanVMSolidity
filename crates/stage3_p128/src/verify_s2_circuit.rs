//! Hand-rolled straight-line `P128` gate circuit verifying `stage2_p128::verify_stage2`
//! (`SpongeTranscript` + `KeccakMerkle4Tree` + `Keccak-GKR` + `LogUp-GKR` + `Table+Eval Sumchecks`).

use std::collections::HashMap;

use p128_whir::field::P128;
use p128_whir::sponge::{C_SOLINAS, KeccakTraceEvent, STAGE2_DOMAIN};
use p128_whir::whir::WhirConfig;
use sha3::{Digest, Keccak256};
use stage2_p128::keccak_gkr::{
    INST_VARS, KECCAK_SEGMENTS, N_PERMS as S2_N_PERMS, PERM_VARS, RC, RHO_OFFSETS,
    ROUNDS_PER_SEG, TOTAL_GKR_VARS, Z_VARS, pi_dst_of_src,
};
use stage2_p128::layout::{LOGUP_DEPTH, MAIN_VARS, MAX_TABLE_TAU, VmS2Layout};
use stage2_p128::stage2_air::expected_table_col_evals_len;

use crate::circuit::{GateBuilder, NUM_PUB_GATES, Stage3Circuit, Wire};
use crate::sumcheck_util::INV_TWO;
use crate::verify_s2_tables::{
    accumulate_s2_eval_terms_gb, eq_eval_gb, eval_all_tables_at_point_gb, eval_eq_lsb_gb,
    lin_sum, powers_gb, verify_sumcheck_step_gb,
};

const TWO_POW_64: P128 = P128::from_u128(1u128 << 64);

#[inline]
fn reconstruct_p128_from_lanes(gb: &mut GateBuilder, lo: Wire, hi: Wire) -> Wire {
    gb.lin_comb2(P128::ONE, lo, TWO_POW_64, hi, P128::ZERO)
}

#[inline]
fn extract_challenge_p128(gb: &mut GateBuilder, lanes: &[Wire; 4]) -> Wire {
    let d_lo = reconstruct_p128_from_lanes(gb, lanes[0], lanes[1]);
    let d_hi = reconstruct_p128_from_lanes(gb, lanes[2], lanes[3]);
    gb.lin_comb2(P128::ONE, d_lo, P128::from_u128(C_SOLINAS), d_hi, P128::ZERO)
}

fn decompose_u64_bits(gb: &mut GateBuilder, src: Wire) -> Vec<Wire> {
    (0..64u8)
        .map(|bit| gb.alloc_bool_bit_advice(src, bit))
        .collect()
}

fn reconstruct_bits(gb: &mut GateBuilder, bits: &[Wire]) -> Wire {
    let terms: Vec<(P128, Wire)> = bits
        .iter()
        .enumerate()
        .map(|(i, &b)| (P128::from_u128(1u128 << i), b))
        .collect();
    lin_sum(gb, &terms, P128::ZERO)
}

/// Zero-XOR `SpongeTranscript` gadget matching `p128_whir::sponge::SpongeTranscript::new_stage2_p128()`.
struct SpongeGadget {
    state: [Wire; 4],
}

impl SpongeGadget {
    fn new_stage2_p128(gb: &mut GateBuilder) -> Self {
        let init_digest: [u8; 32] = Keccak256::digest(STAGE2_DOMAIN).into();
        let state = std::array::from_fn(|i| {
            let u = u64::from_le_bytes(init_digest[8 * i..8 * (i + 1)].try_into().unwrap());
            gb.constant(P128::from_u64(u))
        });
        Self { state }
    }

    /// Execute one `SpongeTranscript::step` on known `payload_lanes` (`len <= 12`).
    /// If `payload_len_bytes > 0` and `payload_lanes` is shorter than `(payload_len_bytes+7)/8`,
    /// the caller passes unconstrained witness slots via `step_witness_lanes` instead.
    fn step_wired(
        &mut self,
        gb: &mut GateBuilder,
        payload_lanes: &[Wire],
        payload_len_bytes: usize,
        num_out_groups: usize,
    ) -> Vec<[Wire; 3]> {
        assert!(payload_len_bytes <= 96 && payload_len_bytes % 8 == 0);
        assert_eq!(payload_lanes.len(), payload_len_bytes / 8);
        let (_perm, in_w, out_w) = gb.alloc_keccak_sponge(payload_len_bytes, num_out_groups);

        let pad_lane_idx = 4 + payload_len_bytes / 8; // in 4..=16
        let get_in_lane = |lane: usize| -> Option<Wire> {
            in_w[lane / 3].map(|grp| grp[lane % 3])
        };

        // Bind prev_state (lanes 0..4)
        for i in 0..4 {
            gb.assert_eq(get_in_lane(i).unwrap(), self.state[i]);
        }
        // Bind payload lanes (4 .. pad_lane_idx)
        for (i, &pw) in payload_lanes.iter().enumerate() {
            gb.assert_eq(get_in_lane(4 + i).unwrap(), pw);
        }
        // Bind remaining active rate lanes in groups `<= 5` (`lanes[pad_lane_idx..17]`)
        for lane in pad_lane_idx..17 {
            if let Some(w) = get_in_lane(lane) {
                let c = if lane == pad_lane_idx && lane == 16 {
                    P128::from_u64((1u64 << 63) | 0x01)
                } else if lane == pad_lane_idx {
                    P128::ONE
                } else if lane == 16 {
                    P128::from_u64(1u64 << 63)
                } else {
                    P128::ZERO
                };
                if c.is_zero() {
                    gb.assert_zero(w);
                } else {
                    let cw = gb.constant(c);
                    gb.assert_eq(w, cw);
                }
            }
        }

        self.state = [out_w[0][0], out_w[0][1], out_w[0][2], out_w[1][0]];
        out_w
    }

    /// Execute one `SpongeTranscript::step` where `payload_len_bytes` of input (`<= 96`, mult of 8)
    /// comes from unconstrained `< 2^64` Keccak witness lanes (`in_w`), returning `(payload_lanes, out_w)`.
    fn step_witness(
        &mut self,
        gb: &mut GateBuilder,
        payload_len_bytes: usize,
        num_out_groups: usize,
    ) -> (Vec<Wire>, Vec<[Wire; 3]>) {
        assert!(payload_len_bytes <= 96 && payload_len_bytes % 8 == 0);
        let n_lanes = payload_len_bytes / 8;
        let (_perm, in_w, out_w) = gb.alloc_keccak_sponge(payload_len_bytes, num_out_groups);

        let pad_lane_idx = 4 + n_lanes;
        let get_in_lane = |lane: usize| -> Option<Wire> {
            in_w[lane / 3].map(|grp| grp[lane % 3])
        };

        for i in 0..4 {
            gb.assert_eq(get_in_lane(i).unwrap(), self.state[i]);
        }
        let mut witness_lanes = Vec::with_capacity(n_lanes);
        for i in 0..n_lanes {
            witness_lanes.push(get_in_lane(4 + i).unwrap());
        }
        for lane in pad_lane_idx..17 {
            if let Some(w) = get_in_lane(lane) {
                let c = if lane == pad_lane_idx && lane == 16 {
                    P128::from_u64((1u64 << 63) | 0x01)
                } else if lane == pad_lane_idx {
                    P128::ONE
                } else if lane == 16 {
                    P128::from_u64(1u64 << 63)
                } else {
                    P128::ZERO
                };
                if c.is_zero() {
                    gb.assert_zero(w);
                } else {
                    let cw = gb.constant(c);
                    gb.assert_eq(w, cw);
                }
            }
        }

        self.state = [out_w[0][0], out_w[0][1], out_w[0][2], out_w[1][0]];
        (witness_lanes, out_w)
    }

    #[inline]
    fn extract_ch(gb: &mut GateBuilder, out_w: &[[Wire; 3]], j: usize) -> Wire {
        let base = 4 + 4 * j;
        let l0 = out_w[base / 3][base % 3];
        let l1 = out_w[(base + 1) / 3][(base + 1) % 3];
        let l2 = out_w[(base + 2) / 3][(base + 2) % 3];
        let l3 = out_w[(base + 3) / 3][(base + 3) % 3];
        extract_challenge_p128(gb, &[l0, l1, l2, l3])
    }

    fn step_absorb_bytes32_wired(&mut self, gb: &mut GateBuilder, val: &[Wire; 4]) {
        self.step_wired(gb, val, 32, 2);
    }

    fn step_absorb_bytes32_witness(&mut self, gb: &mut GateBuilder) -> [Wire; 4] {
        let (lanes, _) = self.step_witness(gb, 32, 2);
        [lanes[0], lanes[1], lanes[2], lanes[3]]
    }

    fn step_absorb_bytes32_witness_and_squeeze_1(&mut self, gb: &mut GateBuilder) -> ([Wire; 4], Wire) {
        let (lanes, out_w) = self.step_witness(gb, 32, 3);
        let ch0 = Self::extract_ch(gb, &out_w, 0);
        ([lanes[0], lanes[1], lanes[2], lanes[3]], ch0)
    }

    fn step_squeeze_1(&mut self, gb: &mut GateBuilder) -> Wire {
        let out_w = self.step_wired(gb, &[], 0, 3);
        Self::extract_ch(gb, &out_w, 0)
    }

    fn step_squeeze_3(&mut self, gb: &mut GateBuilder) -> [Wire; 3] {
        let out_w = self.step_wired(gb, &[], 0, 6);
        [
            Self::extract_ch(gb, &out_w, 0),
            Self::extract_ch(gb, &out_w, 1),
            Self::extract_ch(gb, &out_w, 2),
        ]
    }

    fn step_squeeze_many(&mut self, gb: &mut GateBuilder, n: usize) -> Vec<Wire> {
        let mut out = Vec::with_capacity(n);
        while out.len() + 3 <= n {
            out.extend_from_slice(&self.step_squeeze_3(gb));
        }
        let rem = n - out.len();
        if rem == 2 {
            let out_w = self.step_wired(gb, &[], 0, 4);
            out.push(Self::extract_ch(gb, &out_w, 0));
            out.push(Self::extract_ch(gb, &out_w, 1));
        } else if rem == 1 {
            out.push(self.step_squeeze_1(gb));
        }
        out
    }

    fn step_squeeze_powers(&mut self, gb: &mut GateBuilder, n: usize) -> Vec<Wire> {
        let r = self.step_squeeze_1(gb);
        powers_gb(gb, r, n)
    }

    fn step_absorb_scalars_witness(&mut self, gb: &mut GateBuilder, count: usize) -> Vec<Wire> {
        let mut out = Vec::with_capacity(count);
        let mut rem = count;
        while rem > 0 {
            let c = rem.min(6);
            let (lanes, _) = self.step_witness(gb, c * 16, 2);
            for i in 0..c {
                out.push(reconstruct_p128_from_lanes(gb, lanes[2 * i], lanes[2 * i + 1]));
            }
            rem -= c;
        }
        out
    }

    fn step_absorb_scalars_witness_and_squeeze_1(
        &mut self,
        gb: &mut GateBuilder,
        count: usize,
    ) -> (Vec<Wire>, Wire) {
        if count == 0 {
            let ch = self.step_squeeze_1(gb);
            return (Vec::new(), ch);
        }
        let mut out = Vec::with_capacity(count);
        let mut rem = count;
        while rem > 0 {
            let c = rem.min(6);
            let is_last = rem == c;
            let (lanes, out_w) = self.step_witness(gb, c * 16, if is_last { 3 } else { 2 });
            for i in 0..c {
                out.push(reconstruct_p128_from_lanes(gb, lanes[2 * i], lanes[2 * i + 1]));
            }
            if is_last {
                let ch0 = Self::extract_ch(gb, &out_w, 0);
                return (out, ch0);
            }
            rem -= c;
        }
        unreachable!()
    }

    fn step_absorb_scalars_witness_and_squeeze_2(
        &mut self,
        gb: &mut GateBuilder,
        count: usize,
    ) -> (Vec<Wire>, [Wire; 2]) {
        assert!((1..=6).contains(&count));
        let (lanes, out_w) = self.step_witness(gb, count * 16, 4);
        let scalars: Vec<Wire> = (0..count)
            .map(|i| reconstruct_p128_from_lanes(gb, lanes[2 * i], lanes[2 * i + 1]))
            .collect();
        let ch0 = Self::extract_ch(gb, &out_w, 0);
        let ch1 = Self::extract_ch(gb, &out_w, 1);
        (scalars, [ch0, ch1])
    }

    fn assert_lane4_pow(gb: &mut GateBuilder, lane4: Wire, pow_bits: usize) {
        if pow_bits == 0 {
            return;
        }
        assert!(pow_bits <= 64);
        let hi_bits: Vec<Wire> = (pow_bits..64)
            .map(|b| gb.alloc_bool_bit_advice(lane4, b as u8))
            .collect();
        let hi = reconstruct_bits(gb, &hi_bits);
        let scaled = gb.affine(P128::from_u128(1u128 << pow_bits), hi, P128::ZERO);
        gb.assert_eq(lane4, scaled);
    }

    fn step_pow(&mut self, gb: &mut GateBuilder, pow_bits: usize) {
        assert!((1..=64).contains(&pow_bits));
        let (_lanes, out_w) = self.step_witness(gb, 8, 2);
        Self::assert_lane4_pow(gb, out_w[1][1], pow_bits);
    }

    fn step_absorb_and_pow_squeeze_2_witness(
        &mut self,
        gb: &mut GateBuilder,
        payload_bytes: usize,
        pow_bits: usize,
    ) -> (Vec<Wire>, Wire, Wire) {
        assert!(payload_bytes <= 88 && payload_bytes % 8 == 0);
        let (lanes, out_w) = self.step_witness(gb, payload_bytes + 8, 6);
        Self::assert_lane4_pow(gb, out_w[1][1], pow_bits);
        let c0 = Self::extract_ch(gb, &out_w, 1);
        let c1 = Self::extract_ch(gb, &out_w, 2);
        (lanes[..payload_bytes / 8].to_vec(), c0, c1)
    }

    fn step_absorb_and_pow_squeeze_1_witness(
        &mut self,
        gb: &mut GateBuilder,
        payload_bytes: usize,
        pow_bits: usize,
    ) -> (Vec<Wire>, Wire) {
        assert!(payload_bytes <= 88 && payload_bytes % 8 == 0);
        let (lanes, out_w) = self.step_witness(gb, payload_bytes + 8, 4);
        Self::assert_lane4_pow(gb, out_w[1][1], pow_bits);
        let c0 = Self::extract_ch(gb, &out_w, 1);
        (lanes[..payload_bytes / 8].to_vec(), c0)
    }

    fn step_absorb_scalars4_and_pow_squeeze_2(
        &mut self,
        gb: &mut GateBuilder,
        pow_bits: usize,
    ) -> ([Wire; 4], Wire, Wire) {
        let (lanes, c0, c1) = self.step_absorb_and_pow_squeeze_2_witness(gb, 64, pow_bits);
        let coeffs = std::array::from_fn(|i| {
            reconstruct_p128_from_lanes(gb, lanes[2 * i], lanes[2 * i + 1])
        });
        (coeffs, c0, c1)
    }

    /// Squeeze `count` pairwise distinct query indices in `0..(1<<d)`, returning `(q_idx, q_bits[0..d])`!
    fn step_squeeze_query_indices(
        &mut self,
        gb: &mut GateBuilder,
        count: usize,
        d: usize,
    ) -> Vec<(Wire, Vec<Wire>)> {
        let mut out: Vec<(Wire, Vec<Wire>)> = Vec::with_capacity(count);
        while out.len() < count {
            let need_rem = (count - out.len()).min(6);
            let max_lane = 4 + 2 * (need_rem - 1);
            let num_out_grps = (max_lane / 3 + 1).max(2);
            let out_w = self.step_wired(gb, &[], 0, num_out_grps);
            for j in 0..need_rem {
                let lane = 4 + 2 * j;
                let u_w = out_w[lane / 3][lane % 3];
                let bits = decompose_u64_bits(gb, u_w);
                let q_lo = reconstruct_bits(gb, &bits[..d]);
                let q_hi = reconstruct_bits(gb, &bits[d..64]);
                let recon = gb.lin_comb2(
                    P128::ONE,
                    q_lo,
                    P128::from_u128(1u128 << d),
                    q_hi,
                    P128::ZERO,
                );
                gb.assert_eq(u_w, recon);
                out.push((q_lo, bits[..d].to_vec()));
            }
        }
        // Pairwise distinctness
        for i in 0..count {
            for j in (i + 1)..count {
                let diff = gb.sub(out[i].0, out[j].0);
                gb.assert_nonzero(diff);
            }
        }
        out
    }
}

// ============================================================================
// Keccak-GKR (`1,024` perms, `ROUNDS_PER_SEG = 2`, `TOTAL_GKR_VARS = 20`)
// ============================================================================

struct KeccakGkrWires {
    r_z_out: [Wire; Z_VARS],
    r_inst_out: [Wire; INST_VARS],
    r_lane_out: [Wire; 5],
    b_out_claim: Wire,
    r_z_in: [Wire; Z_VARS],
    r_inst_in: [Wire; INST_VARS],
    r_lane_in: [Wire; 5],
    b_in_claim: Wire,
}

fn eq_rot_64_batch_gb(
    gb: &mut GateBuilder,
    r_out: &[Wire; 6],
    r_in: &[Wire; 6],
    shifts: &[usize],
) -> Vec<Wire> {
    let one = gb.one;
    let mut same = [Wire(0); 6];
    let mut z01 = [Wire(0); 6];
    let mut z10 = [Wire(0); 6];
    for b in 0..6 {
        let ri = r_in[b];
        let ro = r_out[b];
        let zi0 = gb.sub(one, ri);
        let zo0 = gb.sub(one, ro);
        same[b] = gb.eq_bit(ro, ri);
        z01[b] = gb.mul(zi0, ro);
        z10[b] = gb.mul(ri, zo0);
    }

    let mut cache: HashMap<(usize, usize), (Wire, Wire)> = HashMap::new();
    let mut out = Vec::with_capacity(shifts.len());
    for &sh in shifts {
        let mut dp0 = gb.one;
        let mut dp1 = gb.zero;
        for b in 0..6 {
            let prefix_sh = sh & ((1usize << (b + 1)) - 1);
            if let Some(&(c0, c1)) = cache.get(&(b, prefix_sh)) {
                dp0 = c0;
                dp1 = c1;
                continue;
            }
            let k = (sh >> b) & 1;
            let (nxt0, nxt1) = if k == 0 {
                let p_same = if dp0 == gb.one { same[b] } else { gb.mul(dp0, same[b]) };
                let n0 = if dp1 == gb.zero {
                    p_same
                } else {
                    let m_z01 = gb.mul(dp1, z01[b]);
                    gb.add(p_same, m_z01)
                };
                let n1 = if dp1 == gb.zero { gb.zero } else { gb.mul(dp1, z10[b]) };
                (n0, n1)
            } else {
                let n0 = if dp0 == gb.one { z01[b] } else { gb.mul(dp0, z01[b]) };
                let p_10 = if dp0 == gb.one { z10[b] } else { gb.mul(dp0, z10[b]) };
                let n1 = if dp1 == gb.zero {
                    p_10
                } else {
                    let m_s = gb.mul(dp1, same[b]);
                    gb.add(p_10, m_s)
                };
                (n0, n1)
            };
            cache.insert((b, prefix_sh), (nxt0, nxt1));
            dp0 = nxt0;
            dp1 = nxt1;
        }
        out.push(if dp1 == gb.zero { dp0 } else { gb.add(dp0, dp1) });
    }
    out
}

fn eval_s_rc_gb(gb: &mut GateBuilder, r_seg: &[Wire], r_z: &[Wire], rnd_in_seg: usize) -> Wire {
    let eq_seg = eval_eq_lsb_gb(gb, r_seg, gb.one);
    let eq_z = eval_eq_lsb_gb(gb, r_z, gb.one);
    let neg_two = P128::ZERO - P128::TWO;
    let mut acc_terms = Vec::with_capacity(16);
    for seg in 0..16usize {
        if seg < KECCAK_SEGMENTS {
            let rc = RC[2 * seg + rnd_in_seg];
            let mut ones = Vec::with_capacity(8);
            for z in 0..64 {
                if ((rc >> z) & 1) == 1 {
                    ones.push((neg_two, eq_z[z]));
                }
            }
            let inner = lin_sum(gb, &ones, P128::ONE);
            acc_terms.push((P128::ONE, gb.mul(eq_seg[seg], inner)));
        } else {
            acc_terms.push((P128::ONE, eq_seg[seg]));
        }
    }
    lin_sum(gb, &acc_terms, P128::ZERO)
}

fn compile_keccak_gkr_verify(gb: &mut GateBuilder, sp: &mut SpongeGadget) -> KeccakGkrWires {
    let init_ch = sp.step_squeeze_many(gb, Z_VARS + INST_VARS + 5);
    let r_z_out: [Wire; Z_VARS] = init_ch[0..Z_VARS].try_into().unwrap();
    let r_inst_out: [Wire; INST_VARS] = init_ch[Z_VARS..Z_VARS + INST_VARS].try_into().unwrap();
    let r_lane_out: [Wire; 5] = init_ch[Z_VARS + INST_VARS..].try_into().unwrap();

    let w_lane_out_all = eval_eq_lsb_gb(gb, &r_lane_out, gb.one);
    let w_lane_out: [Wire; 25] = w_lane_out_all[0..25].try_into().unwrap();

    let b_out_claim = sp.step_absorb_scalars_witness(gb, 1)[0];
    let w_sum_out = lin_sum(gb, &w_lane_out.map(|w| (P128::ONE, w)), P128::ZERO);
    let mut target = lin_sum(
        gb,
        &[(P128::ONE, w_sum_out), (P128::ZERO - P128::TWO, b_out_claim)],
        P128::ZERO,
    );

    let mut pt1_z = r_z_out;
    let mut pt1_inst = r_inst_out;
    let mut pt1_w = w_lane_out;
    let mut pt2: Option<([Wire; Z_VARS], [Wire; INST_VARS], [Wire; 25])> = None;

    for idx in 0..ROUNDS_PER_SEG {
        let rnd_in_seg = ROUNDS_PER_SEG - 1 - idx;

        // 1. chi + iota
        let mut r_chi = [Wire(0); TOTAL_GKR_VARS];
        for v in 0..TOTAL_GKR_VARS {
            let deg = if v < Z_VARS || v >= Z_VARS + PERM_VARS { 5 } else { 4 };
            let (sent, r) = sp.step_absorb_scalars_witness_and_squeeze_1(gb, deg);
            r_chi[v] = r;
            target = verify_sumcheck_step_gb(gb, &sent, target, r);
        }
        let (v_bpi, alpha_pi_r) = sp.step_absorb_scalars_witness_and_squeeze_1(gb, 25);
        let r_chi_z: [Wire; Z_VARS] = r_chi[0..Z_VARS].try_into().unwrap();
        let r_chi_inst: [Wire; INST_VARS] = r_chi[Z_VARS..TOTAL_GKR_VARS].try_into().unwrap();

        let ez1 = eq_eval_gb(gb, &pt1_z, &r_chi_z);
        let ei1 = eq_eval_gb(gb, &pt1_inst, &r_chi_inst);
        let e1 = gb.mul(ez1, ei1);
        let (e2, w2_arr) = match pt2 {
            Some((z2, i2, w2)) => {
                let ez2 = eq_eval_gb(gb, &z2, &r_chi_z);
                let ei2 = eq_eval_gb(gb, &i2, &r_chi_inst);
                (Some(gb.mul(ez2, ei2)), Some(w2))
            }
            None => (None, None),
        };
        let s_rc = eval_s_rc_gb(gb, &r_chi_inst[PERM_VARS..], &r_chi_z, rnd_in_seg);
        let mut exp_terms = Vec::with_capacity(25);
        for y in 0..5 {
            for x in 0..5 {
                let l = 5 * y + x;
                let a = v_bpi[l];
                let b = v_bpi[5 * y + (x + 1) % 5];
                let c = v_bpi[5 * y + (x + 2) % 5];
                let bc = gb.mul(b, c);
                let inner = lin_sum(
                    gb,
                    &[(P128::NEG_ONE, b), (P128::ONE, c), (P128::ONE, bc)],
                    P128::ONE,
                );
                let ai = gb.mul(a, inner);
                let chi0 = gb.affine(INV_TWO, ai, P128::ZERO);
                let chi = if l == 0 { gb.mul(chi0, s_rc) } else { chi0 };
                let wt = match (e2, w2_arr) {
                    (Some(ev2), Some(w2)) => {
                        let w_1 = gb.mul(e1, pt1_w[l]);
                        let w_2 = gb.mul(ev2, w2[l]);
                        gb.add(w_1, w_2)
                    }
                    _ => gb.mul(e1, pt1_w[l]),
                };
                exp_terms.push((P128::ONE, gb.mul(wt, chi)));
            }
        }
        let expected_chi = lin_sum(gb, &exp_terms, P128::ZERO);
        gb.assert_eq(target, expected_chi);

        // 2. theta_apply
        let alpha_pi = powers_gb(gb, alpha_pi_r, 25);
        let mut ap_t0 = Vec::with_capacity(25);
        for l in 0..25 {
            ap_t0.push((P128::ONE, gb.mul(alpha_pi[l], v_bpi[l])));
        }
        target = lin_sum(gb, &ap_t0, P128::ZERO);
        let mut alpha_theta = [Wire(0); 25];
        for src in 0..25 {
            alpha_theta[src] = alpha_pi[pi_dst_of_src(src)];
        }
        let mut r_ap = [Wire(0); TOTAL_GKR_VARS];
        for v in 0..TOTAL_GKR_VARS {
            let (sent, r) = sp.step_absorb_scalars_witness_and_squeeze_1(gb, 4);
            r_ap[v] = r;
            target = verify_sumcheck_step_gb(gb, &sent, target, r);
        }
        let (buf35, gamma_c_r) = sp.step_absorb_scalars_witness_and_squeeze_1(gb, 35);
        let v_a_ap = &buf35[0..25];
        let v_c = &buf35[25..30];
        let v_crot = &buf35[30..35];
        let r_ap_z: [Wire; Z_VARS] = r_ap[0..Z_VARS].try_into().unwrap();
        let r_ap_inst: [Wire; INST_VARS] = r_ap[Z_VARS..TOTAL_GKR_VARS].try_into().unwrap();

        let e_inst = eq_eval_gb(gb, &r_chi_inst, &r_ap_inst);
        let e_rot_all = eq_rot_64_batch_gb(gb, &r_chi_z, &r_ap_z, &RHO_OFFSETS);
        let mut c_prod = [Wire(0); 5];
        for lx in 0..5 {
            c_prod[lx] = gb.mul(v_c[(lx + 4) % 5], v_crot[(lx + 1) % 5]);
        }
        let mut ap_terms = Vec::with_capacity(25);
        for src in 0..25 {
            let lx = src % 5;
            let p1 = gb.mul(alpha_theta[src], e_rot_all[src]);
            let p2 = gb.mul(v_a_ap[src], c_prod[lx]);
            ap_terms.push((P128::ONE, gb.mul(p1, p2)));
        }
        let ap_sum = lin_sum(gb, &ap_terms, P128::ZERO);
        let expected_ap = gb.mul(e_inst, ap_sum);
        gb.assert_eq(target, expected_ap);

        // 3. theta_C
        let gamma_c = powers_gb(gb, gamma_c_r, 10);
        let mut tc_t0 = Vec::with_capacity(10);
        for x in 0..5 {
            tc_t0.push((P128::ONE, gb.mul(gamma_c[x], v_c[x])));
            tc_t0.push((P128::ONE, gb.mul(gamma_c[5 + x], v_crot[x])));
        }
        target = lin_sum(gb, &tc_t0, P128::ZERO);
        let mut r_c = [Wire(0); TOTAL_GKR_VARS];
        for v in 0..TOTAL_GKR_VARS {
            let (sent, r) = sp.step_absorb_scalars_witness_and_squeeze_1(gb, 6);
            r_c[v] = r;
            target = verify_sumcheck_step_gb(gb, &sent, target, r);
        }
        let (v_a_c, eta_r) = sp.step_absorb_scalars_witness_and_squeeze_1(gb, 25);
        let r_c_z: [Wire; Z_VARS] = r_c[0..Z_VARS].try_into().unwrap();
        let r_c_inst: [Wire; INST_VARS] = r_c[Z_VARS..TOTAL_GKR_VARS].try_into().unwrap();

        let e_inst_c = eq_eval_gb(gb, &r_ap_inst, &r_c_inst);
        let e_z0 = eq_eval_gb(gb, &r_ap_z, &r_c_z);
        let e_z1 = eq_rot_64_batch_gb(gb, &r_ap_z, &r_c_z, &[1])[0];
        let mut c_terms = Vec::with_capacity(5);
        for x in 0..5 {
            let mut prod = v_a_c[x];
            for y in 1..5 {
                prod = gb.mul(prod, v_a_c[5 * y + x]);
            }
            let t0 = gb.mul(gamma_c[x], e_z0);
            let t1 = gb.mul(gamma_c[5 + x], e_z1);
            let w = gb.add(t0, t1);
            c_terms.push((P128::ONE, gb.mul(w, prod)));
        }
        let c_sum = lin_sum(gb, &c_terms, P128::ZERO);
        let expected_c = gb.mul(e_inst_c, c_sum);
        gb.assert_eq(target, expected_c);

        let eta = powers_gb(gb, eta_r, 50);
        let mut next_target_terms = Vec::with_capacity(50);
        for l in 0..25 {
            next_target_terms.push((P128::ONE, gb.mul(eta[l], v_a_ap[l])));
            next_target_terms.push((P128::ONE, gb.mul(eta[25 + l], v_a_c[l])));
        }
        target = lin_sum(gb, &next_target_terms, P128::ZERO);
        pt1_z = r_ap_z;
        pt1_inst = r_ap_inst;
        pt1_w = eta[0..25].try_into().unwrap();
        pt2 = Some((r_c_z, r_c_inst, eta[25..50].try_into().unwrap()));
    }

    // Final A_merge
    let (z2, i2, w2_arr) = pt2.unwrap();
    let mut r_in = [Wire(0); TOTAL_GKR_VARS];
    for v in 0..TOTAL_GKR_VARS {
        let (sent, r) = sp.step_absorb_scalars_witness_and_squeeze_1(gb, 2);
        r_in[v] = r;
        target = verify_sumcheck_step_gb(gb, &sent, target, r);
    }
    let v_a_in = sp.step_absorb_scalars_witness(gb, 25);
    let r_z_in: [Wire; Z_VARS] = r_in[0..Z_VARS].try_into().unwrap();
    let r_inst_in: [Wire; INST_VARS] = r_in[Z_VARS..TOTAL_GKR_VARS].try_into().unwrap();
    let ez1 = eq_eval_gb(gb, &pt1_z, &r_z_in);
    let ei1 = eq_eval_gb(gb, &pt1_inst, &r_inst_in);
    let e1 = gb.mul(ez1, ei1);
    let ez2 = eq_eval_gb(gb, &z2, &r_z_in);
    let ei2 = eq_eval_gb(gb, &i2, &r_inst_in);
    let e2 = gb.mul(ez2, ei2);
    let mut m_terms = Vec::with_capacity(25);
    for l in 0..25 {
        let w1 = gb.mul(e1, pt1_w[l]);
        let w2 = gb.mul(e2, w2_arr[l]);
        let w = gb.add(w1, w2);
        m_terms.push((P128::ONE, gb.mul(w, v_a_in[l])));
    }
    let expected_m = lin_sum(gb, &m_terms, P128::ZERO);
    gb.assert_eq(target, expected_m);

    let r_lane_in: [Wire; 5] = sp.step_squeeze_many(gb, 5).try_into().unwrap();
    let w_lane_in_all = eval_eq_lsb_gb(gb, &r_lane_in, gb.one);
    let mut u_terms = Vec::with_capacity(25);
    let mut ws_terms = Vec::with_capacity(25);
    for l in 0..25 {
        u_terms.push((P128::ONE, gb.mul(w_lane_in_all[l], v_a_in[l])));
        ws_terms.push((P128::ONE, w_lane_in_all[l]));
    }
    let u_in_claim = lin_sum(gb, &u_terms, P128::ZERO);
    let w_sum_in = lin_sum(gb, &ws_terms, P128::ZERO);
    let diff_in = gb.sub(w_sum_in, u_in_claim);
    let b_in_claim = gb.affine(INV_TWO, diff_in, P128::ZERO);

    KeccakGkrWires {
        r_z_out,
        r_inst_out,
        r_lane_out,
        b_out_claim,
        r_z_in,
        r_inst_in,
        r_lane_in,
        b_in_claim,
    }
}

// ============================================================================
// LogUp-GKR (`depth = 25`)
// ============================================================================

struct LogUpGkrWires {
    r_point: Vec<Wire>,
    num_claim: Wire,
    den_claim: Wire,
}

fn compile_logup_gkr_verify(gb: &mut GateBuilder, sp: &mut SpongeGadget) -> LogUpGkrWires {
    let (root_claims, mut alpha) = sp.step_absorb_scalars_witness_and_squeeze_1(gb, 2);
    let v_out = root_claims[0];
    let d_out = root_claims[1];
    gb.assert_nonzero(d_out);
    gb.assert_zero(v_out);

    let mut v_claim = v_out;
    let mut d_claim = d_out;
    let mut r_cur: Vec<Wire> = Vec::with_capacity(LOGUP_DEPTH);

    for k in 0..LOGUP_DEPTH {
        let ad = gb.mul(alpha, d_claim);
        let mut target = gb.add(v_claim, ad);
        let mut r_next = Vec::with_capacity(k);
        for _ in 0..k {
            let (sent, r) = sp.step_absorb_scalars_witness_and_squeeze_1(gb, 3);
            target = verify_sumcheck_step_gb(gb, &sent, target, r);
            r_next.push(r);
        }
        let (claims, [r_bit, next_alpha]) = sp.step_absorb_scalars_witness_and_squeeze_2(gb, 4);
        let (v0, v1, d0, d1) = (claims[0], claims[1], claims[2], claims[3]);
        let eq_val = if k == 0 {
            gb.one
        } else {
            eq_eval_gb(gb, &r_cur, &r_next)
        };
        let v0d1 = gb.mul(v0, d1);
        let v1d0 = gb.mul(v1, d0);
        let d0d1 = gb.mul(d0, d1);
        let ad0d1 = gb.mul(alpha, d0d1);
        let gate = lin_sum(
            gb,
            &[
                (P128::ONE, v0d1),
                (P128::ONE, v1d0),
                (P128::ONE, ad0d1),
            ],
            P128::ZERO,
        );
        let eq_gate = gb.mul(eq_val, gate);
        gb.assert_eq(target, eq_gate);

        r_cur = r_next;
        r_cur.push(r_bit);
        let dv = gb.sub(v1, v0);
        let dd = gb.sub(d1, d0);
        let rdv = gb.mul(r_bit, dv);
        let rdd = gb.mul(r_bit, dd);
        v_claim = gb.add(v0, rdv);
        d_claim = gb.add(d0, rdd);
        alpha = next_alpha;
    }

    LogUpGkrWires {
        r_point: r_cur,
        num_claim: v_claim,
        den_claim: d_claim,
    }
}

// ============================================================================
// Stage-2 3-Poly `[CWYZ26]` WHIR (`WhirConfig::stage2_jb122(26)`)
// ============================================================================

fn expand_from_univariate_msb_gb(gb: &mut GateBuilder, mut z: Wire, n: usize) -> Vec<Wire> {
    let mut pt = Vec::with_capacity(n);
    for i in 0..n {
        pt.push(z);
        if i + 1 < n {
            z = gb.mul(z, z);
        }
    }
    pt.reverse();
    pt
}

fn eval_monomial_lsb_gb(gb: &mut GateBuilder, r_lsb: &[Wire]) -> Vec<Wire> {
    if r_lsb.is_empty() {
        return vec![gb.one];
    }
    let mut cur = vec![gb.one, r_lsb[0]];
    for &rb in &r_lsb[1..] {
        let mut next = Vec::with_capacity(cur.len() * 2);
        next.extend_from_slice(&cur);
        for &v in &cur {
            next.push(gb.mul(v, rb));
        }
        cur = next;
    }
    cur
}

fn eval_coeffs_padded_msb_gb(gb: &mut GateBuilder, coeffs: &[Wire], pt_msb: &[Wire]) -> Wire {
    let k = coeffs.len().trailing_zeros() as usize;
    let pt_lsb: Vec<Wire> = pt_msb[pt_msb.len() - k..].iter().copied().rev().collect();
    let mono = eval_monomial_lsb_gb(gb, &pt_lsb);
    let mut acc_terms = Vec::with_capacity(coeffs.len());
    for i in 0..coeffs.len() {
        acc_terms.push((P128::ONE, gb.mul(coeffs[i], mono[i])));
    }
    lin_sum(gb, &acc_terms, P128::ZERO)
}

fn eval_leaf_eq_msb_gb(gb: &mut GateBuilder, answers: &[Wire], mono_fold: &[Wire]) -> Wire {
    debug_assert_eq!(answers.len(), mono_fold.len());
    let mut terms = Vec::with_capacity(answers.len());
    for i in 0..answers.len() {
        terms.push((P128::ONE, gb.mul(answers[i], mono_fold[i])));
    }
    lin_sum(gb, &terms, P128::ZERO)
}

fn pow_const_u64_bits_gb(gb: &mut GateBuilder, base: P128, bits: &[Wire]) -> Wire {
    let one = gb.one;
    let mut acc = one;
    let mut sq = base;
    for &b in bits {
        // `if b == 1 { acc *= sq } else { acc }` -> `acc * (1 + (sq - 1) * b)`
        let factor = gb.affine(sq - P128::ONE, b, P128::ONE);
        acc = gb.mul(acc, factor);
        sq = sq * sq;
    }
    acc
}

/// Hash a `128 B` leaf (`8` `P128`s) via 1 Keccak perm, returning `[Wire; 4]` digest + `[Wire; 8]` reconstructed scalars.
fn hash_leaf8_gb(gb: &mut GateBuilder) -> ([Wire; 4], [Wire; 8]) {
    let (_perm, in_w, out_w) = gb.alloc_keccak_merkle(6, 2);
    let mut leaf_scalars = [Wire(0); 8];
    for i in 0..8 {
        let l0 = in_w[(2 * i) / 3][(2 * i) % 3];
        let l1 = in_w[(2 * i + 1) / 3][(2 * i + 1) % 3];
        leaf_scalars[i] = reconstruct_p128_from_lanes(gb, l0, l1);
    }
    let pad80 = gb.constant(P128::from_u64((1u64 << 63) | 0x01));
    gb.assert_eq(in_w[5][1], pad80);
    gb.assert_zero(in_w[5][2]);
    let digest = [out_w[0][0], out_w[0][1], out_w[0][2], out_w[1][0]];
    (digest, leaf_scalars)
}

/// Hash a `256 B` leaf (`16` `P128`s) via zero-XOR 2-to-1 Keccak (`kec(kec(left_8) || kec(right_8))`).
fn hash_leaf16_2to1_gb(gb: &mut GateBuilder) -> ([Wire; 4], Vec<Wire>) {
    let (hl, s_l) = hash_leaf8_gb(gb);
    let (hr, s_r) = hash_leaf8_gb(gb);
    let (_perm, in_w, out_w) = gb.alloc_keccak_pair64();
    for i in 0..4 {
        gb.assert_eq(in_w[i / 3][i % 3], hl[i]);
        gb.assert_eq(in_w[(4 + i) / 3][(4 + i) % 3], hr[i]);
    }
    let digest = [out_w[0][0], out_w[0][1], out_w[0][2], out_w[1][0]];
    let mut scalars = Vec::with_capacity(16);
    scalars.extend_from_slice(&s_l);
    scalars.extend_from_slice(&s_r);
    (digest, scalars)
}

/// Precomputed 4-way selector `[sel0, sel1, sel2, sel3]` from 2 bits `(b0, b1)`.
fn sel4_from_bits(gb: &mut GateBuilder, b0: Wire, b1: Wire) -> (Wire, Wire, Wire, Wire, Wire) {
    let sel3 = gb.mul(b0, b1);
    let sel2 = gb.sub(b1, sel3);
    let sel1 = gb.sub(b0, sel3);
    let sel0 = lin_sum(
        gb,
        &[(P128::NEG_ONE, b0), (P128::NEG_ONE, b1), (P128::ONE, sel3)],
        P128::ONE,
    );
    (sel0, sel1, sel2, sel3, b1)
}

/// Execute ONE 4-ary Merkle internal hash step given `(sel0, sel1, sel2, sel3, b1)` and `cur_hash: [Wire; 4]`.
fn merkle4_step_gb(
    gb: &mut GateBuilder,
    sels: (Wire, Wire, Wire, Wire, Wire),
    cur_hash: [Wire; 4],
) -> [Wire; 4] {
    let (sel0, sel1, sel2, sel3, _b1) = sels;
    let (_perm, in_w, out_w) = gb.alloc_keccak_merkle(6, 2);
    let pad80 = gb.constant(P128::from_u64((1u64 << 63) | 0x01));
    gb.assert_eq(in_w[5][1], pad80);
    gb.assert_zero(in_w[5][2]);

    // `slot 0..4` (`lanes 0..16`, 4 lanes each)
    for k in 0..4usize {
        let cur = cur_hash[k];
        // Read child slots from Keccak `in_w`
        let slot = [
            in_w[k / 3][k % 3],
            in_w[(4 + k) / 3][(4 + k) % 3],
            in_w[(8 + k) / 3][(8 + k) % 3],
            in_w[(12 + k) / 3][(12 + k) % 3],
        ];
        // Unconstrained sibling witness values: `s0, s1, s2`!
        // Notice: `slot[0] == cur` if `pos == 0`, else `s0`. So `s0` IS `slot[0]` when `pos != 0` and `slot[1]` when `pos == 0`!
        // Wait: instead of extra advice wires, notice:
        //   slot0 = sel0*cur + (1-sel0)*s0  =>  sel0 * (slot0 - cur) == 0!
        //   Wait: if we constrain the 4 slots directly via polynomial equations WITHOUT advice wires:
        //   When pos == 0 (sel0=1): slot[0] == cur, and (s0, s1, s2) = (slot[1], slot[2], slot[3]).
        //   When pos == 1 (sel1=1): slot[1] == cur, and (s0, s1, s2) = (slot[0], slot[2], slot[3]).
        //   When pos == 2 (sel2=1): slot[2] == cur, and (s0, s1, s2) = (slot[0], slot[1], slot[3]).
        //   When pos == 3 (sel3=1): slot[3] == cur, and (s0, s1, s2) = (slot[0], slot[1], slot[2]).
        //   THEREFORE:
        //     `sel0*(slot0 - cur) + sel1*(slot1 - cur) + sel2*(slot2 - cur) + sel3*(slot3 - cur) == 0`!!
        //   WAIT A SECOND!! STOP AND CHECK THAT!!
        //   Since `sel_p in {0, 1}` and `\sum sel_p == 1`, that ONE equation guarantees **`slot[pos] == cur`**!!
        //   AND the remaining 3 slots `slot[i != pos]` are ANY unconstrained `< 2^64` sibling lanes in `in_w`!!
        let p0 = gb.mul(sel0, slot[0]);
        let p1 = gb.mul(sel1, slot[1]);
        let p2 = gb.mul(sel2, slot[2]);
        let p3 = gb.mul(sel3, slot[3]);
        let s01 = gb.add(p0, p1);
        let s23 = gb.add(p2, p3);
        let sum = gb.add(s01, s23);
        gb.assert_eq(sum, cur);
    }
    [out_w[0][0], out_w[0][1], out_w[0][2], out_w[1][0]]
}

/// Execute ONE 2-to-1 binary Merkle root step given `bit` (0 -> left, 1 -> right) and `cur_hash: [Wire; 4]`.
fn merkle2_step_gb(gb: &mut GateBuilder, bit: Wire, cur_hash: [Wire; 4]) -> [Wire; 4] {
    let (_perm, in_w, out_w) = gb.alloc_keccak_pair64();
    let not_bit = lin_sum(gb, &[(P128::NEG_ONE, bit)], P128::ONE);
    for k in 0..4usize {
        let left = in_w[k / 3][k % 3];
        let right = in_w[(4 + k) / 3][(4 + k) % 3];
        let p0 = gb.mul(not_bit, left);
        let p1 = gb.mul(bit, right);
        let sum = gb.add(p0, p1);
        gb.assert_eq(sum, cur_hash[k]);
    }
    [out_w[0][0], out_w[0][1], out_w[0][2], out_w[1][0]]
}

fn eval_poly_horner_gb(gb: &mut GateBuilder, coeffs: &[Wire], z: Wire) -> Wire {
    let mut acc = gb.zero;
    for &c in coeffs.iter().rev() {
        let p = gb.mul(acc, z);
        acc = gb.add(p, c);
    }
    acc
}

fn verify_affine_fold_step_gb(
    gb: &mut GateBuilder,
    coeffs: &[Wire; 4],
    target: Wire,
    alpha: Wire,
    beta: Wire,
) -> Wire {
    let [t0, t_a2, t_b, t_ab] = *coeffs;
    let neg_two = P128::ZERO - P128::TWO;
    let t_a = lin_sum(
        gb,
        &[
            (P128::ONE, target),
            (neg_two, t0),
            (P128::NEG_ONE, t_a2),
        ],
        P128::ZERO,
    );
    let a_ta2 = gb.mul(alpha, t_a2);
    let inner_a = gb.add(t_a, a_ta2);
    let term_a = gb.mul(alpha, inner_a);
    let a_tab = gb.mul(alpha, t_ab);
    let inner_b = gb.add(t_b, a_tab);
    let term_b = gb.mul(beta, inner_b);
    lin_sum(
        gb,
        &[(P128::ONE, t0), (P128::ONE, term_a), (P128::ONE, term_b)],
        P128::ZERO,
    )
}

fn fold_leaf_affine_gb(
    gb: &mut GateBuilder,
    leaf: &[Wire],
    z: Wire,
    ab_lsb: &[(Wire, Wire)],
    high: &[Wire],
    mu: usize,
) -> Wire {
    assert_eq!(leaf.len(), 1usize << ab_lsb.len());
    let mut buf = leaf.to_vec();
    for &(alpha, beta) in ab_lsb {
        let bz = gb.mul(beta, z);
        let comb = gb.add(alpha, bz);
        let half = buf.len() / 2;
        let mut next = Vec::with_capacity(half);
        for m in 0..half {
            let p = gb.mul(comb, buf[2 * m + 1]);
            next.push(gb.add(buf[2 * m], p));
        }
        buf = next;
    }
    let mut z_pow = z;
    for _ in 0..mu {
        z_pow = gb.mul(z_pow, z_pow);
    }
    let h_val = eval_poly_horner_gb(gb, high, z);
    let sub = gb.mul(z_pow, h_val);
    gb.sub(buf[0], sub)
}

fn compile_whir3_verify(
    gb: &mut GateBuilder,
    sp: &mut SpongeGadget,
    cfg: &WhirConfig,
    expected_s2_root_fixed: [Wire; 4],
    root_main: [Wire; 4],
    root_aux: [Wire; 4],
    r_eval_lsb: &[Wire],
    eval_sums: [Wire; 3],
) {
    let (_, ood_0) = sp.step_absorb_and_pow_squeeze_1_witness(gb, 0, cfg.ood_grind_bits);
    let ood_0_pt_msb = expand_from_univariate_msb_gb(gb, ood_0, cfg.num_vars);
    let ood_ans = sp.step_absorb_scalars_witness(gb, 3);

    let (_, lam1, comb_0) = sp.step_absorb_and_pow_squeeze_2_witness(gb, 0, cfg.batch_grind_bits);
    let lam2 = gb.mul(lam1, lam1);
    let r_whir_msb: Vec<Wire> = r_eval_lsb.iter().copied().rev().collect();

    let comb_vals = |gb: &mut GateBuilder, v: [Wire; 3]| -> Wire {
        let m1 = gb.mul(lam1, v[1]);
        let m2 = gb.mul(lam2, v[2]);
        lin_sum(
            gb,
            &[
                (P128::ONE, v[0]),
                (P128::ONE, m1),
                (P128::ONE, m2),
            ],
            P128::ZERO,
        )
    };
    let c_ood0 = comb_vals(gb, [ood_ans[0], ood_ans[1], ood_ans[2]]);
    let c_ev0 = comb_vals(gb, eval_sums);
    let comb_ev0 = gb.mul(comb_0, c_ev0);
    let mut cur_target = gb.add(c_ood0, comb_ev0);

    let mut ab_0_lsb = Vec::with_capacity(cfg.fold_0);
    let mut r_fold_0_lsb = Vec::with_capacity(cfg.fold_0);
    for _ in 0..cfg.fold_0 {
        let (coeffs, alpha, beta) =
            sp.step_absorb_scalars4_and_pow_squeeze_2(gb, cfg.fold_grind_bits);
        cur_target = verify_affine_fold_step_gb(gb, &coeffs, cur_target, alpha, beta);
        ab_0_lsb.push((alpha, beta));
        r_fold_0_lsb.push(alpha);
    }
    let fold_0_msb: Vec<Wire> = r_fold_0_lsb.into_iter().rev().collect();

    let mut cur_vars = cfg.num_vars - cfg.fold_0;
    let mut domain_log = cfg.domain0_log - cfg.domain_reductions[0];

    let init_high = sp.step_absorb_scalars_witness(gb, cfg.fold_0);
    let (cur_root_lanes, ood_1) =
        sp.step_absorb_and_pow_squeeze_1_witness(gb, 32, cfg.ood_grind_bits);
    let mut cur_root = [
        cur_root_lanes[0],
        cur_root_lanes[1],
        cur_root_lanes[2],
        cur_root_lanes[3],
    ];
    let mut cur_ood_pt = expand_from_univariate_msb_gb(gb, ood_1, cur_vars);
    let mut cur_ood_ans = sp.step_absorb_scalars_witness(gb, 1)[0];

    sp.step_pow(gb, cfg.pow_bits[0]);
    let d0 = cfg.domain0_log - cfg.fold_0;
    let q0_idx = sp.step_squeeze_query_indices(gb, cfg.queries[0], d0);
    let mut next_comb_r = sp.step_squeeze_1(gb);

    // Round 0 leaves (`f_hashes`, `m_hashes`, `a_hashes` in exact `verify_whir3_sponge_merkle4` order!)
    let mut fixed_answers = Vec::with_capacity(q0_idx.len());
    let mut f_hashes = Vec::with_capacity(q0_idx.len());
    for _ in 0..q0_idx.len() {
        let (h, sc) = hash_leaf8_gb(gb);
        f_hashes.push(h);
        fixed_answers.push(sc);
    }
    let mut main_answers = Vec::with_capacity(q0_idx.len());
    let mut m_hashes = Vec::with_capacity(q0_idx.len());
    for _ in 0..q0_idx.len() {
        let (h, sc) = hash_leaf8_gb(gb);
        m_hashes.push(h);
        main_answers.push(sc);
    }
    let mut aux_answers = Vec::with_capacity(q0_idx.len());
    let mut a_hashes = Vec::with_capacity(q0_idx.len());
    for _ in 0..q0_idx.len() {
        let (h, sc) = hash_leaf8_gb(gb);
        a_hashes.push(h);
        aux_answers.push(sc);
    }

    // Precompute `sel4` once per `(query, level)` and share across FIXED, MAIN, AUX!
    let r0_sels: Vec<Vec<(Wire, Wire, Wire, Wire, Wire)>> = q0_idx
        .iter()
        .map(|(_, bits)| {
            (0..d0 / 2)
                .map(|lvl| sel4_from_bits(gb, bits[2 * lvl], bits[2 * lvl + 1]))
                .collect()
        })
        .collect();

    for (tree_root, hashes) in [
        (expected_s2_root_fixed, &f_hashes),
        (root_main, &m_hashes),
        (root_aux, &a_hashes),
    ] {
        for (qi, &h0) in hashes.iter().enumerate() {
            let mut cur_h = h0;
            for lvl in 0..d0 / 2 {
                cur_h = merkle4_step_gb(gb, r0_sels[qi][lvl], cur_h);
            }
            if d0 % 2 == 1 {
                cur_h = merkle2_step_gb(gb, q0_idx[qi].1[d0 - 1], cur_h);
            }
            for k in 0..4 {
                gb.assert_eq(cur_h[k], tree_root[k]);
            }
        }
    }

    let exp_gen0 = P128::root_of_unity(d0);
    let mut prev_stir_pts: Vec<Vec<Wire>> = Vec::with_capacity(1 + q0_idx.len());
    let mut prev_stir_vals: Vec<Wire> = Vec::with_capacity(1 + q0_idx.len());
    prev_stir_pts.push(cur_ood_pt);
    prev_stir_vals.push(cur_ood_ans);
    for (qi, (_, q_bits)) in q0_idx.iter().enumerate() {
        let mut leaf_comb = [Wire(0); 8];
        for j in 0..8 {
            leaf_comb[j] = comb_vals(gb, [fixed_answers[qi][j], main_answers[qi][j], aux_answers[qi][j]]);
        }
        let z = pow_const_u64_bits_gb(gb, exp_gen0, q_bits);
        prev_stir_vals.push(fold_leaf_affine_gb(
            gb,
            &leaf_comb,
            z,
            &ab_0_lsb,
            &init_high,
            cur_vars,
        ));
        prev_stir_pts.push(expand_from_univariate_msb_gb(gb, z, cur_vars));
    }

    let mut all_claims: Vec<(usize, Vec<Wire>, Wire)> = vec![
        (cfg.num_vars, ood_0_pt_msb, gb.one),
        (cfg.num_vars, r_whir_msb, comb_0),
    ];
    let mut fold_chunks_msb: Vec<Vec<Wire>> = Vec::with_capacity(2 + cfg.rest_rounds);
    fold_chunks_msb.push(fold_0_msb);

    // Rest rounds
    let mut final_coeffs = Vec::new();
    for round_i in 0..cfg.rest_rounds {
        let comb_r = powers_gb(gb, next_comb_r, 1 + prev_stir_pts.len());
        let mut ct_terms = vec![(P128::ONE, cur_target)];
        for (idx_p, (pt, &val)) in prev_stir_pts.iter().zip(prev_stir_vals.iter()).enumerate() {
            let wt = comb_r[1 + idx_p];
            ct_terms.push((P128::ONE, gb.mul(wt, val)));
            all_claims.push((cur_vars, pt.clone(), wt));
        }
        cur_target = lin_sum(gb, &ct_terms, P128::ZERO);

        let mut ab_lsb = Vec::with_capacity(cfg.fold_rest);
        let mut r_fold_lsb = Vec::with_capacity(cfg.fold_rest);
        for _ in 0..cfg.fold_rest {
            let (coeffs, alpha, beta) =
                sp.step_absorb_scalars4_and_pow_squeeze_2(gb, cfg.fold_grind_bits);
            cur_target = verify_affine_fold_step_gb(gb, &coeffs, cur_target, alpha, beta);
            ab_lsb.push((alpha, beta));
            r_fold_lsb.push(alpha);
        }
        let fold_msb: Vec<Wire> = r_fold_lsb.into_iter().rev().collect();
        fold_chunks_msb.push(fold_msb);
        cur_vars -= cfg.fold_rest;

        let high = sp.step_absorb_scalars_witness(gb, cfg.fold_rest);

        let next_ood_info = if round_i + 1 < cfg.rest_rounds {
            let (nr_lanes, next_ood) =
                sp.step_absorb_and_pow_squeeze_1_witness(gb, 32, cfg.ood_grind_bits);
            let next_root = [nr_lanes[0], nr_lanes[1], nr_lanes[2], nr_lanes[3]];
            let next_ood_pt = expand_from_univariate_msb_gb(gb, next_ood, cur_vars);
            let next_ood_ans = sp.step_absorb_scalars_witness(gb, 1)[0];
            Some((next_root, next_ood_pt, next_ood_ans))
        } else {
            final_coeffs = sp.step_absorb_scalars_witness(gb, cfg.final_coeffs_len());
            None
        };

        sp.step_pow(gb, cfg.pow_bits[round_i + 1]);
        let d_cur = domain_log - cfg.fold_rest;
        let q_idx = sp.step_squeeze_query_indices(gb, cfg.queries[round_i + 1], d_cur);
        if round_i + 1 < cfg.rest_rounds {
            next_comb_r = sp.step_squeeze_1(gb);
        }

        let mut leaf_hashes = Vec::with_capacity(q_idx.len());
        let mut answers = Vec::with_capacity(q_idx.len());
        for _ in 0..q_idx.len() {
            let (h, sc) = hash_leaf16_2to1_gb(gb);
            leaf_hashes.push(h);
            answers.push(sc);
        }
        for (qi, &h0) in leaf_hashes.iter().enumerate() {
            let bits = &q_idx[qi].1;
            let mut cur_h = h0;
            for lvl in 0..d_cur / 2 {
                let sels = sel4_from_bits(gb, bits[2 * lvl], bits[2 * lvl + 1]);
                cur_h = merkle4_step_gb(gb, sels, cur_h);
            }
            if d_cur % 2 == 1 {
                cur_h = merkle2_step_gb(gb, bits[d_cur - 1], cur_h);
            }
            for k in 0..4 {
                gb.assert_eq(cur_h[k], cur_root[k]);
            }
        }

        let exp_gen = P128::root_of_unity(d_cur);
        if let Some((next_root, next_ood_pt, next_ood_ans)) = next_ood_info {
            prev_stir_pts = Vec::with_capacity(1 + q_idx.len());
            prev_stir_vals = Vec::with_capacity(1 + q_idx.len());
            prev_stir_pts.push(next_ood_pt);
            prev_stir_vals.push(next_ood_ans);
            for (qi, (_, bits)) in q_idx.iter().enumerate() {
                let z = pow_const_u64_bits_gb(gb, exp_gen, bits);
                prev_stir_vals.push(fold_leaf_affine_gb(
                    gb,
                    &answers[qi],
                    z,
                    &ab_lsb,
                    &high,
                    cur_vars,
                ));
                prev_stir_pts.push(expand_from_univariate_msb_gb(gb, z, cur_vars));
            }
            cur_root = next_root;
            cur_ood_pt = prev_stir_pts[0].clone();
            cur_ood_ans = prev_stir_vals[0];
            let _ = (&cur_ood_pt, cur_ood_ans);
            domain_log -= cfg.domain_reductions[round_i + 1];
        } else {
            for (qi, (_, bits)) in q_idx.iter().enumerate() {
                let z = pow_const_u64_bits_gb(gb, exp_gen, bits);
                let lhs = fold_leaf_affine_gb(gb, &answers[qi], z, &ab_lsb, &high, cur_vars);
                let rhs = eval_poly_horner_gb(gb, &final_coeffs, z);
                gb.assert_eq(lhs, rhs);
            }
        }
    }

    let mut r_final_lsb = Vec::with_capacity(cfg.final_vars);
    for _ in 0..cfg.final_vars {
        let (sent, r) = sp.step_absorb_scalars_witness_and_squeeze_1(gb, 2);
        cur_target = verify_sumcheck_step_gb(gb, &sent, cur_target, r);
        r_final_lsb.push(r);
    }
    let r_final_msb: Vec<Wire> = r_final_lsb.into_iter().rev().collect();
    fold_chunks_msb.push(r_final_msb.clone());

    let mut r_all_msb = Vec::with_capacity(cfg.num_vars);
    for chunk in fold_chunks_msb.iter().rev() {
        r_all_msb.extend_from_slice(chunk);
    }
    assert_eq!(r_all_msb.len(), cfg.num_vars);

    let eq_terms: Vec<(P128, Wire)> = all_claims
        .iter()
        .map(|(vars_k, pt_msb, wt)| {
            let e = eq_eval_gb(gb, pt_msb, &r_all_msb[0..*vars_k]);
            (P128::ONE, gb.mul(*wt, e))
        })
        .collect();
    let eq_w_val = lin_sum(gb, &eq_terms, P128::ZERO);
    let final_eval = eval_coeffs_padded_msb_gb(gb, &final_coeffs, &r_final_msb);
    let expected = gb.mul(eq_w_val, final_eval);
    gb.assert_eq(cur_target, expected);
}

// ============================================================================
// Full Top-Level `compile_verify_s2_circuit`
// ============================================================================

#[derive(Clone, Debug)]
pub struct VerifyS2CircuitStats {
    pub gates_header: usize,
    pub gates_keccak_gkr: usize,
    pub gates_logup_gkr: usize,
    pub gates_table_sc: usize,
    pub gates_eval_sc: usize,
    pub gates_whir: usize,
    pub general_gates: usize,
    pub simple_gates: usize,
    pub total_gates: usize,
    pub total_perms: usize,
    pub total_io_pack: usize,
}

pub fn compile_verify_s2_circuit() -> (Stage3Circuit, VerifyS2CircuitStats) {
    let layout = VmS2Layout::build();
    let cfg = WhirConfig::stage2_jb122(MAIN_VARS);
    let mut gb = GateBuilder::new();
    let mut sp = SpongeGadget::new_stage2_p128(&mut gb);

    let s2_root_fixed: [Wire; 4] = [
        gb.pub_wires[0],
        gb.pub_wires[1],
        gb.pub_wires[2],
        gb.pub_wires[3],
    ];
    let s1_vk: [Wire; 4] = [
        gb.pub_wires[4],
        gb.pub_wires[5],
        gb.pub_wires[6],
        gb.pub_wires[7],
    ];
    let pub0 = [gb.pub_wires[8], gb.pub_wires[9], gb.pub_wires[10], gb.zero];
    let pub1 = [gb.pub_wires[11], gb.pub_wires[12], gb.pub_wires[13], gb.zero];

    sp.step_absorb_bytes32_wired(&mut gb, &s2_root_fixed);
    sp.step_absorb_bytes32_wired(&mut gb, &s1_vk);
    sp.step_absorb_bytes32_wired(&mut gb, &pub0);
    sp.step_absorb_bytes32_wired(&mut gb, &pub1);
    let root_main = sp.step_absorb_bytes32_witness(&mut gb);
    let gates_header = gb.cur_gates();
    let gen_header = gb.cur_general_gates();

    let gkr_out = compile_keccak_gkr_verify(&mut gb, &mut sp);
    let gates_keccak_gkr = gb.cur_gates() - gates_header;
    let gen_keccak_gkr = gb.cur_general_gates();

    let (_, gamma, beta) = sp.step_absorb_and_pow_squeeze_2_witness(
        &mut gb,
        0,
        stage2_p128::stage2_air::STAGE2_LOGUP_GRIND_BITS,
    );
    let (root_aux, alpha_kec) = sp.step_absorb_bytes32_witness_and_squeeze_1(&mut gb);

    let logup_out = compile_logup_gkr_verify(&mut gb, &mut sp);
    let gates_logup_gkr = gb.cur_gates() - gates_header - gates_keccak_gkr;
    let gen_logup_gkr = gb.cur_general_gates();

    // TableSumcheck
    let air_ch = sp.step_squeeze_many(&mut gb, 1 + MAX_TABLE_TAU);
    let alpha_air = air_ch[0];
    let r_air_sc = &air_ch[1..];
    let mut table_target = gb.zero;
    let mut r_table_sc = Vec::with_capacity(MAX_TABLE_TAU);
    for _ in 0..MAX_TABLE_TAU {
        let (poly, r) = sp.step_absorb_scalars_witness_and_squeeze_1(&mut gb, 13);
        table_target = verify_sumcheck_step_gb(&mut gb, &poly, table_target, r);
        r_table_sc.push(r);
    }
    let n_col_evals = expected_table_col_evals_len(&layout);
    let table_col_evals = sp.step_absorb_scalars_witness(&mut gb, n_col_evals);
    let table_rhs = eval_all_tables_at_point_gb(
        &mut gb,
        &layout,
        &table_col_evals,
        r_air_sc,
        &r_table_sc,
        alpha_air,
    );
    gb.assert_eq(table_target, table_rhs);
    let gates_table_sc = gb.cur_gates() - gates_header - gates_keccak_gkr - gates_logup_gkr;
    let gen_table_sc = gb.cur_general_gates();

    // EvalSumcheck
    let gamma_eval = sp.step_squeeze_1(&mut gb);
    let mut g_pow = gb.one;
    let mut eval_target_terms = Vec::with_capacity(n_col_evals + 4);
    let mut gamma_pows_all = Vec::with_capacity(n_col_evals + 22);
    for &ev in &table_col_evals {
        gamma_pows_all.push(g_pow);
        eval_target_terms.push((P128::ONE, gb.mul(g_pow, ev)));
        g_pow = gb.mul(g_pow, gamma_eval);
    }
    for _ in 0..22 {
        gamma_pows_all.push(g_pow);
        g_pow = gb.mul(g_pow, gamma_eval);
    }
    let w_bout = g_pow;
    eval_target_terms.push((P128::ONE, gb.mul(w_bout, gkr_out.b_out_claim)));
    g_pow = gb.mul(g_pow, gamma_eval);
    let w_bin = g_pow;
    eval_target_terms.push((P128::ONE, gb.mul(w_bin, gkr_out.b_in_claim)));
    g_pow = gb.mul(g_pow, gamma_eval);
    let w_num = g_pow;
    eval_target_terms.push((P128::ONE, gb.mul(w_num, logup_out.num_claim)));
    g_pow = gb.mul(g_pow, gamma_eval);
    let w_den = g_pow;
    eval_target_terms.push((P128::ONE, gb.mul(w_den, logup_out.den_claim)));
    let eval_target_init = lin_sum(&mut gb, &eval_target_terms, P128::ZERO);

    let mut sent_and_r = Vec::with_capacity(MAIN_VARS);
    let mut r_eval = Vec::with_capacity(MAIN_VARS);
    for _ in 0..MAIN_VARS {
        let (sent, r) = sp.step_absorb_scalars_witness_and_squeeze_1(&mut gb, 2);
        sent_and_r.push((sent, r));
        r_eval.push(r);
    }
    let eval_claims = sp.step_absorb_scalars_witness(&mut gb, 3);
    let mut pub_io_wires = [gb.zero; 16];
    for i in 0..4 {
        pub_io_wires[i] = s1_vk[i];
    }
    for i in 0..6 {
        pub_io_wires[4 + i] = gb.pub_wires[8 + i];
    }
    let (w_fixed_val, w_main_val, w_aux_val, const_sum) = accumulate_s2_eval_terms_gb(
        &mut gb,
        &layout,
        &gkr_out.r_inst_out,
        &gkr_out.r_lane_out,
        &gkr_out.r_z_out,
        &gkr_out.r_inst_in,
        &gkr_out.r_lane_in,
        &gkr_out.r_z_in,
        &pub_io_wires,
        gamma,
        beta,
        alpha_kec,
        &r_table_sc,
        &logup_out.r_point,
        r_eval.clone(),
        w_num,
        w_den,
        w_bout,
        w_bin,
        &gamma_pows_all,
    );
    let mut eval_target = gb.sub(eval_target_init, const_sum);
    for (sent, r) in &sent_and_r {
        eval_target = verify_sumcheck_step_gb(&mut gb, sent, eval_target, *r);
    }
    let wf_ev = gb.mul(w_fixed_val, eval_claims[0]);
    let wm_ev = gb.mul(w_main_val, eval_claims[1]);
    let wa_ev = gb.mul(w_aux_val, eval_claims[2]);
    let eval_rhs = lin_sum(
        &mut gb,
        &[
            (P128::ONE, wf_ev),
            (P128::ONE, wm_ev),
            (P128::ONE, wa_ev),
        ],
        P128::ZERO,
    );
    gb.assert_eq(eval_target, eval_rhs);
    let gates_eval_sc =
        gb.cur_gates() - gates_header - gates_keccak_gkr - gates_logup_gkr - gates_table_sc;
    let gen_eval_sc = gb.cur_general_gates();

    // WHIR
    compile_whir3_verify(
        &mut gb,
        &mut sp,
        &cfg,
        s2_root_fixed,
        root_main,
        root_aux,
        &r_eval,
        [eval_claims[0], eval_claims[1], eval_claims[2]],
    );
    let gates_whir = gb.cur_gates()
        - gates_header
        - gates_keccak_gkr
        - gates_logup_gkr
        - gates_table_sc
        - gates_eval_sc;
    let gen_whir = gb.cur_general_gates();
    let _ = (gen_header, gen_keccak_gkr, gen_logup_gkr, gen_table_sc, gen_eval_sc, gen_whir);

    let total_gates = gb.cur_gates();
    let general_gates = gb.cur_general_gates();
    let simple_gates = gb.cur_simple_gates();
    let total_perms = gb.cur_perms();
    let total_io_pack = gb.cur_io_pack();
    let stats = VerifyS2CircuitStats {
        gates_header,
        gates_keccak_gkr,
        gates_logup_gkr,
        gates_table_sc,
        gates_eval_sc,
        gates_whir,
        general_gates,
        simple_gates,
        total_gates,
        total_perms,
        total_io_pack,
    };
    let circuit = gb.finalize();
    let _ = (S2_N_PERMS, NUM_PUB_GATES);

    (circuit, stats)
}

pub fn keccak_trace_to_perm_states(trace: &[KeccakTraceEvent]) -> Vec<[u64; 25]> {
    trace.iter().map(|ev| ev.in_lanes).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::{execute_circuit_witness, pack_pub_inputs};
    use crate::stage3_air::{
        Stage3Proof, build_s3_fixed_poly, prove_stage3, s3_config_jb122_256x, verify_stage3,
    };
    use p128_whir::whir::{build_fixed4_vk, build_fixed_vk};
    use stage2_p128::clmul_tables::build_fixed_poly as build_s2_fixed_poly;
    use stage2_p128::microvm::{build_verify_stage1_program, execute_microvm};
    use stage2_p128::stage2_air::{prove_stage2, verify_stage2};
    use std::path::Path;

    #[test]
    fn test_compile_and_execute_verify_s2_dev16k_e2e() {
        let (circuit, stats) = compile_verify_s2_circuit();
        println!("VerifyS2CircuitStats: {stats:#?}");

        let s2_layout = VmS2Layout::build();
        let s2_prog = build_verify_stage1_program();
        let s2_cfg = WhirConfig::stage2_jb122(MAIN_VARS);
        let p_fixed_s2 = build_s2_fixed_poly(&s2_prog);
        let vk_s2 = build_fixed4_vk(&p_fixed_s2, &s2_cfg);

        let dir_pb = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join("fixtures/stock_leanvm_dev16k_rate4");
        let dir = dir_pb.as_path();
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("program_meta.json")).unwrap()).unwrap();
        let pi_hex = meta["public_input_bytes_hex"].as_str().unwrap().trim();
        let pi_bytes: [u8; 32] = (0..pi_hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&pi_hex[i..i + 2], 16).unwrap())
            .collect::<Vec<u8>>()
            .try_into()
            .unwrap();
        let bc_json: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("bytecode.json")).unwrap()).unwrap();
        let bc_u64: Vec<u64> =
            serde_json::from_value(bc_json["stacked_bytecode_u64"].clone()).unwrap();
        let inner_proof = std::fs::read(dir.join("proof.bin")).unwrap();
        let bc_prog = lean_agg::compile_kbc6_full_verifier();
        let sb = bc_prog.stacked_bytecode();
        let v_bc = verifier::Bytecode::new(&sb).unwrap();
        let expected_vk = v_bc.fiat_shamir_iv();
        let (witness, pub_in_f192, _) =
            lean_agg::build_witness_and_pub(&bc_u64, &pi_bytes, &inner_proof).unwrap();
        let s1_exec = stage1_bin::cpu_trace::execute(&bc_prog, &witness, pub_in_f192).unwrap();
        let s1_bytes = stage1_bin::prove_stage1(
            &bc_prog,
            &s1_exec,
            &expected_vk,
            pub_in_f192,
            stage1_bin::whir::Stage1WhirConfig::jb124(stage1_bin::layout::MAIN_LOG_VARS),
        )
        .unwrap();
        let pub_in = [
            [pub_in_f192[0].c0, pub_in_f192[0].c1, pub_in_f192[0].c2],
            [pub_in_f192[1].c0, pub_in_f192[1].c1, pub_in_f192[1].c2],
        ];

        let exec = execute_microvm(&s2_prog, expected_vk, pub_in, &s1_bytes, 327_680, true).unwrap();
        let (s2_proof, _) =
            prove_stage2(&s2_cfg, &s2_layout, &vk_s2, &s2_prog, &exec, expected_vk, pub_in);
        let vr2 = verify_stage2(&s2_cfg, &s2_layout, vk_s2.root, expected_vk, pub_in, &s2_proof)
            .expect("verify_stage2");
        assert_eq!(vr2.keccak_trace.len(), stats.total_perms);

        let perm_states = keccak_trace_to_perm_states(&vr2.keccak_trace);
        let pub_inputs = pack_pub_inputs(&vk_s2.root, &expected_vk, pub_in);
        let wit = execute_circuit_witness(&circuit, &pub_inputs, &perm_states);

        let s3_layout = crate::circuit::S3Layout::build();
        let p_fixed_s3 = build_s3_fixed_poly(&s3_layout, &circuit);
        let s3_cfg = s3_config_jb122_256x();
        let vk_s3 = build_fixed_vk(&p_fixed_s3, &s3_cfg);

        let (s3_proof, s3_timings) = prove_stage3(
            &s3_cfg,
            &s3_layout,
            &vk_s3,
            &p_fixed_s3,
            &wit,
            vk_s2.root,
            expected_vk,
            pub_in,
        );
        println!("[dev16k stage3 jb122_256x] timings={s3_timings:?}");

        let bytes = s3_proof.to_bytes();
        let (dec, used) = Stage3Proof::decode_from(&s3_cfg, &bytes).unwrap();
        assert_eq!(used, bytes.len());
        let vr3 = verify_stage3(
            &s3_cfg,
            &s3_layout,
            vk_s3.root,
            vk_s2.root,
            expected_vk,
            pub_in,
            &dec,
        )
        .expect("verify_stage3");
        println!(
            "[dev16k stage3 jb122_256x] verified in {:.3} ms ({} B)",
            vr3.verify_secs * 1e3,
            vr3.proof_bytes
        );

        // Tamper checks
        let mut bad_s2 = vk_s2.root;
        bad_s2[0] ^= 1;
        assert!(verify_stage3(&s3_cfg, &s3_layout, vk_s3.root, bad_s2, expected_vk, pub_in, &dec).is_err());

        let mut bad_vk = expected_vk;
        bad_vk[0] ^= 1;
        assert!(verify_stage3(&s3_cfg, &s3_layout, vk_s3.root, vk_s2.root, bad_vk, pub_in, &dec).is_err());

        let mut bad_pi = pub_in;
        bad_pi[0][0] ^= 1;
        assert!(verify_stage3(&s3_cfg, &s3_layout, vk_s3.root, vk_s2.root, expected_vk, bad_pi, &dec).is_err());
    }
}
