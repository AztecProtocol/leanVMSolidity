//! Stage 3 (`k = 23`, 4 tables) AIR, LogUp-GKR (`depth = 23`), TableSumcheck (`17` rounds, deg `<= 4`),
//! EvalSumcheck (`23` rounds), 3-poly WHIR batching (`128x`), wire codec, and verifier.

use std::time::Instant;

use rayon::prelude::*;

use p128_whir::field::P128;
use p128_whir::transcript::Transcript;
use p128_whir::whir::{
    AuxCommit, FixedWhirVk, MainCommit, WhirBatch3Proof, WhirConfig, commit_aux, commit_main,
    prove_whir_batch3_with_commits, verify_whir_batch3,
};

use crate::circuit::{
    AUX_LEN, AUX_VARS, FIXED_LEN, FIXED_VARS, KECCAK_IO_CHUNKS, KECCAK_IO_PACK_ROWS,
    KECCAK_IO_PACK_TAU, KECCAK_S3_ROWS, KECCAK_S3_TAU, KeccakChunkSlot, LOGUP_DEPTH, LOGUP_LEAVES,
    MAIN_LEN, MAIN_VARS, MAX_TABLE_TAU, NUM_PUB_GATES, P128_GATES_ROWS, P128_GATES_TAU, S3Layout,
    SEP_KECCAK_IO, SEP_KECCAK_U16, SEP_WIRE, SIMPLE_GATES_ROWS, SIMPLE_GATES_TAU, Stage3Circuit,
    Stage3Witness, TABLE_SUMCHECK_STEP_DEG, WIRE_GATE_BASE, WIRE_KEC_BASE, WIRE_SIMPLE_BASE,
    build_keccak_slot_map, pack_pub_inputs,
};
use crate::keccak_gkr_s3::{
    INST_VARS, KECCAK_SEGMENTS, KeccakGkrOutput, KeccakGkrProof, N_PERMS, PERM_VARS, Z_VARS,
    prove_keccak_gkr, verify_keccak_gkr,
};
use crate::logup_gkr::{LogUpGkrProof, prove_logup_gkr, verify_logup_gkr};
use crate::sumcheck_util::{eq_const_lsb, eq_eval, eval_eq_lsb, verify_sumcheck_step};

pub const STAGE3_PROTOCOL_DOMAIN: &[u8] = b"leanvm-pq-stage3-v1";
pub const S3_KEC_CONSTR_COLS: [usize; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
pub const S3_TABLE_COL_EVALS_LEN: usize = 13 + 8 + 4; // 25 scalars (`T_KECCAK_S3` 12m+1f, `T_P128_GATES` 3m+5f, `T_SIMPLE_GATES` 3m+1f)

pub const STAGE3_LOGUP_GRIND_BITS: usize = 18;

/// Stage 3 WHIR config (`>= 122`-bit proven RBR `[CWYZ26]`, `256x` blowup, `docs/PROTOCOL.md`).
pub fn s3_config_jb122_256x() -> WhirConfig {
    WhirConfig::stage3_jb122_256x(MAIN_VARS)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stage3Proof {
    pub root_main: [u8; 32],
    pub keccak_gkr: KeccakGkrProof,
    pub logup_nonce: u64,
    pub root_aux: [u8; 32],
    pub logup_gkr: LogUpGkrProof,
    pub table_sc_polys: Vec<[P128; TABLE_SUMCHECK_STEP_DEG]>, // 16 * 4 scalars
    pub table_col_evals: Vec<P128>,                            // 21 scalars
    pub eval_sc_polys: Vec<[P128; 2]>,                         // 22 * 2 scalars
    pub eval_claims: [P128; 3],
    pub whir: WhirBatch3Proof,
}

#[derive(Clone, Debug, Default)]
pub struct Stage3Timings {
    pub witness_poly_secs: f64,
    pub commit_main_secs: f64,
    pub keccak_gkr_secs: f64,
    pub aux_build_commit_secs: f64,
    pub logup_build_secs: f64,
    pub logup_gkr_secs: f64,
    pub table_sc_secs: f64,
    pub eval_sc_secs: f64,
    pub whir_secs: f64,
    pub total_secs: f64,
}

#[derive(Clone, Debug)]
pub struct Stage3VerifyResult {
    pub verify_secs: f64,
    pub proof_bytes: usize,
}

impl Stage3Proof {
    pub fn encode_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.root_main);
        self.keccak_gkr.encode_into(out);
        out.extend_from_slice(&self.logup_nonce.to_le_bytes());
        out.extend_from_slice(&self.root_aux);
        self.logup_gkr.encode_into(out);
        for p in &self.table_sc_polys {
            for &s in p {
                out.extend_from_slice(&s.to_be16());
            }
        }
        for &s in &self.table_col_evals {
            out.extend_from_slice(&s.to_be16());
        }
        for p in &self.eval_sc_polys {
            for &s in p {
                out.extend_from_slice(&s.to_be16());
            }
        }
        for &s in &self.eval_claims {
            out.extend_from_slice(&s.to_be16());
        }
        self.whir.encode_body_into(out);
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(96_000);
        self.encode_into(&mut out);
        out
    }

    pub fn decode_from(config: &WhirConfig, data: &[u8]) -> Result<(Self, usize), &'static str> {
        let mut off = 0usize;
        let read_b32 = |off: &mut usize| -> Result<[u8; 32], &'static str> {
            if *off + 32 > data.len() {
                return Err("EOF reading 32B");
            }
            let arr: [u8; 32] = data[*off..*off + 32].try_into().unwrap();
            *off += 32;
            Ok(arr)
        };
        let read_s = |off: &mut usize| -> Result<P128, &'static str> {
            if *off + 16 > data.len() {
                return Err("EOF reading P128");
            }
            let arr: &[u8; 16] = data[*off..*off + 16].try_into().unwrap();
            *off += 16;
            P128::from_be16_canonical(arr).ok_or("non-canonical P128")
        };

        let root_main = read_b32(&mut off)?;
        let (keccak_gkr, k_len) = KeccakGkrProof::decode_from(&data[off..])?;
        off += k_len;
        if off + 8 > data.len() {
            return Err("EOF reading logup_nonce");
        }
        let logup_nonce = u64::from_le_bytes(data[off..off + 8].try_into().unwrap());
        off += 8;
        let root_aux = read_b32(&mut off)?;
        let (logup_gkr, l_len) = LogUpGkrProof::decode_from(LOGUP_DEPTH, &data[off..])?;
        off += l_len;

        let mut table_sc_polys = Vec::with_capacity(MAX_TABLE_TAU);
        for _ in 0..MAX_TABLE_TAU {
            let mut p = [P128::ZERO; TABLE_SUMCHECK_STEP_DEG];
            for slot in &mut p {
                *slot = read_s(&mut off)?;
            }
            table_sc_polys.push(p);
        }

        let mut table_col_evals = Vec::with_capacity(S3_TABLE_COL_EVALS_LEN);
        for _ in 0..S3_TABLE_COL_EVALS_LEN {
            table_col_evals.push(read_s(&mut off)?);
        }

        let mut eval_sc_polys = Vec::with_capacity(MAIN_VARS);
        for _ in 0..MAIN_VARS {
            eval_sc_polys.push([read_s(&mut off)?, read_s(&mut off)?]);
        }

        let eval_claims = [read_s(&mut off)?, read_s(&mut off)?, read_s(&mut off)?];
        let (whir, w_len) = WhirBatch3Proof::decode_body_from(config, root_main, root_aux, &data[off..])?;
        off += w_len;

        Ok((
            Self {
                root_main,
                keccak_gkr,
                logup_nonce,
                root_aux,
                logup_gkr,
                table_sc_polys,
                table_col_evals,
                eval_sc_polys,
                eval_claims,
                whir,
            },
            off,
        ))
    }
}

#[inline]
pub fn f192_to_be32_bytes(w: [u64; 3]) -> [u8; 32] {
    let mut b = [0u8; 32];
    b[8..16].copy_from_slice(&w[2].to_be_bytes());
    b[16..24].copy_from_slice(&w[1].to_be_bytes());
    b[24..32].copy_from_slice(&w[0].to_be_bytes());
    b
}

pub fn build_s3_fixed_poly(layout: &S3Layout, circuit: &Stage3Circuit) -> Vec<P128> {
    let mut p_fixed = vec![P128::ZERO; FIXED_LEN];
    for r in 0..KECCAK_S3_ROWS {
        p_fixed[layout.fixed_kec_io_act + r] = P128::from_u64(circuit.kec_io_act[r] as u64);
        p_fixed[layout.fixed_kec_force_zero + r] = P128::from_u64(circuit.kec_force_zero[r] as u64);
    }
    let gf = &layout.fixed_gates_cols;
    for r in 0..P128_GATES_ROWS {
        let g = &circuit.gates[r];
        p_fixed[gf[0] + r] = g.q_m;
        p_fixed[gf[1] + r] = g.q_l;
        p_fixed[gf[2] + r] = g.q_r;
        p_fixed[gf[3] + r] = g.q_c;
        p_fixed[gf[4] + r] = g.q_out;
        p_fixed[gf[5] + r] = P128::from_u64(g.id_a as u64);
        p_fixed[gf[6] + r] = P128::from_u64(g.id_b as u64);
        p_fixed[gf[7] + r] = P128::from_u64(circuit.gate_mult_c[r] as u64);
    }
    let sf = &layout.fixed_simple_cols;
    for r in 0..SIMPLE_GATES_ROWS {
        let sg = &circuit.simple_gates[r];
        p_fixed[sf[0] + r] = if sg.is_add { P128::ONE } else { P128::ZERO };
        p_fixed[sf[1] + r] = P128::from_u64(sg.id_a as u64);
        p_fixed[sf[2] + r] = P128::from_u64(sg.id_b as u64);
        p_fixed[sf[3] + r] = P128::from_u64(circuit.simple_gate_mult_c[r] as u64);
    }
    let ipf = &layout.fixed_io_pack_cols;
    for r in 0..KECCAK_IO_PACK_ROWS {
        let spec = &circuit.io_pack[r];
        let m = &circuit.io_pack_mult[r];
        p_fixed[ipf[0] + r] = P128::from_u64(spec.active as u64);
        p_fixed[ipf[1] + r] = P128::from_u64(spec.perm_idx as u64);
        p_fixed[ipf[2] + r] = P128::from_u64(spec.is_out as u64);
        p_fixed[ipf[3] + r] = P128::from_u64(spec.grp as u64);
        p_fixed[ipf[4] + r] = P128::from_u64(m[0] as u64);
        p_fixed[ipf[5] + r] = P128::from_u64(m[1] as u64);
        p_fixed[ipf[6] + r] = P128::from_u64(m[2] as u64);
    }
    p_fixed
}

pub fn build_s3_main_poly(layout: &S3Layout, wit: &Stage3Witness) -> Vec<P128> {
    let mut p_main: Vec<P128> = (0..MAIN_LEN)
        .into_par_iter()
        .with_min_len(8192)
        .map(|_| P128::ZERO)
        .collect();
    let slot_map = build_keccak_slot_map();
    let km = &layout.main_kec_cols;
    for perm in 0..N_PERMS {
        for sub in 0..32usize {
            let r = (perm << 5) | sub;
            for c in 0..KECCAK_IO_CHUNKS {
                let sl: KeccakChunkSlot = slot_map[sub][c];
                if sl.valid {
                    let v16 = (wit.s_states[perm][sl.s as usize][sl.lane as usize]
                        >> (16 * sl.z_hi as usize))
                        & 0xffff;
                    p_main[km[c] + r] = P128::from_u64(v16);
                }
            }
        }
    }
    let gm = &layout.main_gates_cols;
    for r in 0..P128_GATES_ROWS {
        let [a, b, c] = wit.gate_vals[r];
        p_main[gm[0] + r] = a;
        p_main[gm[1] + r] = b;
        p_main[gm[2] + r] = c;
    }
    let sm = &layout.main_simple_cols;
    for r in 0..SIMPLE_GATES_ROWS {
        let [a, b, c] = wit.simple_gate_vals[r];
        p_main[sm[0] + r] = a;
        p_main[sm[1] + r] = b;
        p_main[sm[2] + r] = c;
    }
    let ipm = &layout.main_io_pack_cols;
    for r in 0..KECCAK_IO_PACK_ROWS {
        let [w0, w1, w2] = wit.io_pack_vals[r];
        p_main[ipm[0] + r] = P128::from_u64(w0);
        p_main[ipm[1] + r] = P128::from_u64(w1);
        p_main[ipm[2] + r] = P128::from_u64(w2);
    }
    p_main
}

pub fn build_s3_aux_poly(
    s_states: &[[[u64; 25]; crate::keccak_gkr_s3::KECCAK_STATES]],
    gkr_out: &KeccakGkrOutput,
) -> Vec<P128> {
    let w_lane_out_all = eval_eq_lsb(&gkr_out.r_lane_out, P128::ONE);
    let w_lane_out: [P128; 25] = w_lane_out_all[0..25].try_into().unwrap();
    let eq_inst_out = eval_eq_lsb(&gkr_out.r_inst_out, P128::ONE);
    let eq_z_out_hi: [P128; 4] = eval_eq_lsb(&gkr_out.r_z_out[4..Z_VARS], P128::ONE).try_into().unwrap();

    let w_lane_in_all = eval_eq_lsb(&gkr_out.r_lane_in, P128::ONE);
    let w_lane_in: [P128; 25] = w_lane_in_all[0..25].try_into().unwrap();
    let eq_inst_in = eval_eq_lsb(&gkr_out.r_inst_in, P128::ONE);
    let eq_z_in_hi: [P128; 4] = eval_eq_lsb(&gkr_out.r_z_in[4..Z_VARS], P128::ONE).try_into().unwrap();

    s_states
        .par_chunks(64)
        .enumerate()
        .map(|(chunk_idx, st_chunk)| {
            let mut local = vec![P128::ZERO; AUX_LEN];
            let base_perm = chunk_idx * 64;
            for (li, perm_states) in st_chunk.iter().enumerate() {
                let perm = base_perm + li;
                for seg in 0..KECCAK_SEGMENTS {
                    let inst = (seg << PERM_VARS) | perm;
                    let eo = eq_inst_out[inst];
                    let ei = eq_inst_in[inst];
                    let st_out = &perm_states[seg + 1];
                    let st_in = &perm_states[seg];
                    for l in 0..25 {
                        let wo = eo * w_lane_out[l];
                        let wi = ei * w_lane_in[l];
                        let xo = st_out[l];
                        let xi = st_in[l];
                        for zh in 0..4 {
                            let uo = ((xo >> (16 * zh)) & 0xffff) as usize;
                            let ui = ((xi >> (16 * zh)) & 0xffff) as usize;
                            local[uo] += wo * eq_z_out_hi[zh];
                            local[65_536 + ui] += wi * eq_z_in_hi[zh];
                        }
                    }
                }
            }
            local
        })
        .reduce(
            || vec![P128::ZERO; AUX_LEN],
            |mut a, b| {
                for (dst, &src) in a.iter_mut().zip(&b) {
                    *dst += src;
                }
                a
            },
        )
}

// ============================================================================
// LogUp-GKR Leaves (`depth = 22`)
// ============================================================================

pub fn build_s3_logup_leaves(
    layout: &S3Layout,
    p_fixed: &[P128],
    p_main: &[P128],
    p_aux: &[P128],
    gkr_out: &KeccakGkrOutput,
    gamma: P128,
    beta: P128,
    alpha_kec: P128,
) -> (Vec<P128>, Vec<P128>) {
    let mut num: Vec<P128> = (0..LOGUP_LEAVES)
        .into_par_iter()
        .with_min_len(8192)
        .map(|_| P128::ZERO)
        .collect();
    let mut den: Vec<P128> = (0..LOGUP_LEAVES)
        .into_par_iter()
        .with_min_len(8192)
        .map(|_| P128::ONE)
        .collect();

    let mut beta_pows = [P128::ONE; 8];
    for i in 1..8 {
        beta_pows[i] = beta_pows[i - 1] * beta;
    }
    let slot_map = build_keccak_slot_map();
    let eq_inst_out = eval_eq_lsb(&gkr_out.r_inst_out, P128::ONE);
    let eq_inst_in = eval_eq_lsb(&gkr_out.r_inst_in, P128::ONE);
    let w_lane_out_all = eval_eq_lsb(&gkr_out.r_lane_out, P128::ONE);
    let w_lane_in_all = eval_eq_lsb(&gkr_out.r_lane_in, P128::ONE);
    let eq_z_out_hi = eval_eq_lsb(&gkr_out.r_z_out[4..Z_VARS], P128::ONE);
    let eq_z_in_hi = eval_eq_lsb(&gkr_out.r_z_in[4..Z_VARS], P128::ONE);

    let p_2p16 = P128::from_u64(1u64 << 16);
    let p_2p32 = P128::from_u64(1u64 << 32);
    let p_2p48 = P128::from_u64(1u64 << 48);

    // Split `num`/`den` into strictly ordered slices matching `S3Layout`:
    // 1. KecU16 (42 * 131,072)
    // 2. KecIo (131,072)
    // 3. GatesWires (3 * 131,072)
    // 4. SimpleGatesWires (3 * 131,072)
    // 5. IoPack (4 * 32,768)
    // 6. AuxKeccakU16 (65,536)
    let (s_ku16_n, rem_n) = num[layout.leaf_kec_u16[0]..].split_at_mut(KECCAK_IO_CHUNKS * KECCAK_S3_ROWS);
    let (s_ku16_d, rem_d) = den[layout.leaf_kec_u16[0]..].split_at_mut(KECCAK_IO_CHUNKS * KECCAK_S3_ROWS);

    let (s_kio_n, rem_n) = rem_n.split_at_mut(KECCAK_S3_ROWS);
    let (s_kio_d, rem_d) = rem_d.split_at_mut(KECCAK_S3_ROWS);

    let (s_gates_n, rem_n) = rem_n.split_at_mut(3 * P128_GATES_ROWS);
    let (s_gates_d, rem_d) = rem_d.split_at_mut(3 * P128_GATES_ROWS);

    let (s_simple_n, rem_n) = rem_n.split_at_mut(3 * SIMPLE_GATES_ROWS);
    let (s_simple_d, rem_d) = rem_d.split_at_mut(3 * SIMPLE_GATES_ROWS);

    let (s_iop_n, rem_n) = rem_n.split_at_mut(4 * KECCAK_IO_PACK_ROWS);
    let (s_iop_d, rem_d) = rem_d.split_at_mut(4 * KECCAK_IO_PACK_ROWS);

    let (s_aux_n, _) = rem_n.split_at_mut(65_536);
    let (s_aux_d, _) = rem_d.split_at_mut(65_536);

    rayon::scope(|s| {
        // 1. AuxKeccakU16
        s.spawn(|_| {
            s_aux_n
                .par_chunks_mut(4096)
                .zip(s_aux_d.par_chunks_mut(4096))
                .enumerate()
                .for_each(|(ci, (nc, dc))| {
                    let base = ci * 4096;
                    for (i, u) in (base..base + nc.len()).enumerate() {
                        nc[i] = P128::ZERO - (p_aux[u] + alpha_kec * p_aux[65_536 + u]);
                        dc[i] = gamma - P128::from_u64(SEP_KECCAK_U16) - beta * P128::from_u64(u as u64);
                    }
                });
        });

        // 2. KeccakS3 42 u16 chunk leaves
        s.spawn(|_| {
            s_ku16_n
                .par_chunks_mut(KECCAK_S3_ROWS)
                .zip(s_ku16_d.par_chunks_mut(KECCAK_S3_ROWS))
                .enumerate()
                .for_each(|(c, (cn, cd))| {
                    let m_off = layout.main_kec_cols[c];
                    cn.par_chunks_mut(4096)
                        .zip(cd.par_chunks_mut(4096))
                        .enumerate()
                        .for_each(|(ci, (nc, dc))| {
                            let base = ci * 4096;
                            for (i, r) in (base..base + nc.len()).enumerate() {
                                let perm = r >> 5;
                                let sub = r & 31;
                                let sl: KeccakChunkSlot = slot_map[sub][c];
                                if sl.valid {
                                    let st = sl.s as usize;
                                    let lane = sl.lane as usize;
                                    let zh = sl.z_hi as usize;
                                    let wo = if st >= 1 {
                                        eq_inst_out[((st - 1) << PERM_VARS) | perm]
                                            * w_lane_out_all[lane]
                                            * eq_z_out_hi[zh]
                                    } else {
                                        P128::ZERO
                                    };
                                    let wi = if st < KECCAK_SEGMENTS {
                                        eq_inst_in[(st << PERM_VARS) | perm]
                                            * w_lane_in_all[lane]
                                            * eq_z_in_hi[zh]
                                    } else {
                                        P128::ZERO
                                    };
                                    nc[i] = wo + alpha_kec * wi;
                                    dc[i] = gamma
                                        - P128::from_u64(SEP_KECCAK_U16)
                                        - beta * p_main[m_off + r];
                                }
                            }
                        });
                });
        });

        // 3. KeccakS3 SEP_KECCAK_IO
        s.spawn(|_| {
            let km = &layout.main_kec_cols;
            s_kio_n
                .par_chunks_mut(4096)
                .zip(s_kio_d.par_chunks_mut(4096))
                .enumerate()
                .for_each(|(ci, (nc, dc))| {
                    let base = ci * 4096;
                    for (i, r) in (base..base + nc.len()).enumerate() {
                        let perm = r >> 5;
                        let sub = r & 31;
                        let is_out = if (9..18).contains(&sub) { P128::ONE } else { P128::ZERO };
                        let grp = if sub < 9 { sub } else if sub < 18 { sub - 9 } else { 0 };
                        let mut w = [P128::ZERO; 3];
                        for j in 0..3 {
                            let b = 4 * j;
                            w[j] = p_main[km[b] + r]
                                + p_2p16 * p_main[km[b + 1] + r]
                                + p_2p32 * p_main[km[b + 2] + r]
                                + p_2p48 * p_main[km[b + 3] + r];
                        }
                        nc[i] = P128::ZERO - p_fixed[layout.fixed_kec_io_act + r];
                        dc[i] = gamma
                            - P128::from_u64(SEP_KECCAK_IO)
                            - beta * P128::from_u64(perm as u64)
                            - beta_pows[2] * is_out
                            - beta_pows[3] * P128::from_u64(grp as u64)
                            - beta_pows[4] * w[0]
                            - beta_pows[5] * w[1]
                            - beta_pows[6] * w[2];
                    }
                });
        });

        // 4. T_P128_GATES [a, b, c] SEP_WIRE
        s.spawn(|_| {
            let gm = &layout.main_gates_cols;
            let gf = &layout.fixed_gates_cols;
            s_gates_n
                .par_chunks_mut(P128_GATES_ROWS)
                .zip(s_gates_d.par_chunks_mut(P128_GATES_ROWS))
                .enumerate()
                .for_each(|(wi, (wn, wd))| {
                    wn.par_chunks_mut(4096)
                        .zip(wd.par_chunks_mut(4096))
                        .enumerate()
                        .for_each(|(ci, (nc, dc))| {
                            let base = ci * 4096;
                            for (i, r) in (base..base + nc.len()).enumerate() {
                                let (num_v, id_v) = match wi {
                                    0 => (P128::NEG_ONE, p_fixed[gf[5] + r]),
                                    1 => (P128::NEG_ONE, p_fixed[gf[6] + r]),
                                    2 => (p_fixed[gf[7] + r], P128::from_u64(WIRE_GATE_BASE as u64 + r as u64)),
                                    _ => unreachable!(),
                                };
                                nc[i] = num_v;
                                dc[i] = gamma
                                    - P128::from_u64(SEP_WIRE)
                                    - beta * id_v
                                    - beta_pows[2] * p_main[gm[wi] + r];
                            }
                        });
                });
        });

        // 5. T_SIMPLE_GATES [a, b, c] SEP_WIRE
        s.spawn(|_| {
            let sm = &layout.main_simple_cols;
            let sf = &layout.fixed_simple_cols;
            s_simple_n
                .par_chunks_mut(SIMPLE_GATES_ROWS)
                .zip(s_simple_d.par_chunks_mut(SIMPLE_GATES_ROWS))
                .enumerate()
                .for_each(|(wi, (wn, wd))| {
                    wn.par_chunks_mut(4096)
                        .zip(wd.par_chunks_mut(4096))
                        .enumerate()
                        .for_each(|(ci, (nc, dc))| {
                            let base = ci * 4096;
                            for (i, r) in (base..base + nc.len()).enumerate() {
                                let (num_v, id_v) = match wi {
                                    0 => (P128::NEG_ONE, p_fixed[sf[1] + r]),
                                    1 => (P128::NEG_ONE, p_fixed[sf[2] + r]),
                                    2 => (p_fixed[sf[3] + r], P128::from_u64(WIRE_SIMPLE_BASE as u64 + r as u64)),
                                    _ => unreachable!(),
                                };
                                nc[i] = num_v;
                                dc[i] = gamma
                                    - P128::from_u64(SEP_WIRE)
                                    - beta * id_v
                                    - beta_pows[2] * p_main[sm[wi] + r];
                            }
                        });
                });
        });

        // 6. T_KECCAK_IO_PACK [kec_io, w0, w1, w2]
        s.spawn(|_| {
            let ipm = &layout.main_io_pack_cols;
            let ipf = &layout.fixed_io_pack_cols;
            s_iop_n
                .par_chunks_mut(KECCAK_IO_PACK_ROWS)
                .zip(s_iop_d.par_chunks_mut(KECCAK_IO_PACK_ROWS))
                .enumerate()
                .for_each(|(li, (ln, ld))| {
                    ln.par_chunks_mut(4096)
                        .zip(ld.par_chunks_mut(4096))
                        .enumerate()
                        .for_each(|(ci, (nc, dc))| {
                            let base = ci * 4096;
                            for (i, r) in (base..base + nc.len()).enumerate() {
                                if li == 0 {
                                    nc[i] = p_fixed[ipf[0] + r];
                                    dc[i] = gamma
                                        - P128::from_u64(SEP_KECCAK_IO)
                                        - beta * p_fixed[ipf[1] + r]
                                        - beta_pows[2] * p_fixed[ipf[2] + r]
                                        - beta_pows[3] * p_fixed[ipf[3] + r]
                                        - beta_pows[4] * p_main[ipm[0] + r]
                                        - beta_pows[5] * p_main[ipm[1] + r]
                                        - beta_pows[6] * p_main[ipm[2] + r];
                                } else {
                                    let lane = li - 1;
                                    nc[i] = p_fixed[ipf[4 + lane] + r];
                                    dc[i] = gamma
                                        - P128::from_u64(SEP_WIRE)
                                        - beta * P128::from_u64(WIRE_KEC_BASE as u64 + 3 * r as u64 + lane as u64)
                                        - beta_pows[2] * p_main[ipm[lane] + r];
                                }
                            }
                        });
                });
        });
    });

    (num, den)
}

// ============================================================================
// TableSumcheck (`16` rounds, total degree `<= 4`, `21` `table_col_evals`)
// ============================================================================

#[inline]
fn eval_s3_keccak_row(
    m12: &[P128],
    f_force_zero: P128,
    is_last_grp: P128,
    alpha_pows: &[P128], // len = 20
) -> P128 {
    let mut acc = P128::ZERO;
    for c in 0..8 {
        acc += alpha_pows[c] * (is_last_grp * m12[4 + c]);
    }
    for c in 0..12 {
        acc += alpha_pows[8 + c] * (f_force_zero * m12[c]);
    }
    acc
}

#[inline]
fn eval_s3_gate_row(
    m3: &[P128],  // [a, b, c]
    f5: &[P128],  // [q_m, q_l, q_r, q_c, q_out]
    alpha: P128,
) -> P128 {
    let g = f5[0] * m3[0] * m3[1] + f5[1] * m3[0] + f5[2] * m3[1] + f5[3] - f5[4] * m3[2];
    alpha * g
}

#[inline]
fn eval_s3_simple_gate_row(
    m3: &[P128], // [a, b, c]
    f_is_add: P128,
    alpha: P128,
) -> P128 {
    let mul_c = m3[0] * m3[1] - m3[2];
    let add_c = m3[0] + m3[1] - m3[2];
    let g = (P128::ONE - f_is_add) * mul_c + f_is_add * add_c;
    alpha * g
}

pub fn eval_s3_tables_at_point(
    col_evals: &[P128], // 25 scalars: [0..12: kec m0..11, 12: kec f_fz, 13..16: gate a,b,c, 16..21: gate q_m..q_out, 21..24: simple a,b,c, 24: simple f_is_add]
    r_air_sc: &[P128],
    r_table_sc: &[P128],
    alpha_air: P128,
) -> Result<P128, &'static str> {
    if col_evals.len() != S3_TABLE_COL_EVALS_LEN {
        return Err("table_col_evals len mismatch");
    }
    let eq = eq_eval(r_air_sc, r_table_sc);
    let mut alphas = [P128::ONE; 22];
    for i in 1..22 {
        alphas[i] = alphas[i - 1] * alpha_air;
    }
    let r5 = &r_table_sc[0..5];
    let is_last_grp = eq_const_lsb(r5, 8) + eq_const_lsb(r5, 17);
    let kec_v = eval_s3_keccak_row(&col_evals[0..12], col_evals[12], is_last_grp, &alphas[0..20]);
    let gate_v = eval_s3_gate_row(&col_evals[13..16], &col_evals[16..21], alphas[20]);
    let simple_v = eval_s3_simple_gate_row(&col_evals[21..24], col_evals[24], alphas[21]);
    Ok(eq * (kec_v + gate_v + simple_v))
}

pub fn prove_s3_table_sumcheck(
    layout: &S3Layout,
    p_fixed: &[P128],
    p_main: &[P128],
    tr: &mut Transcript,
) -> (
    P128,
    Vec<P128>,
    Vec<[P128; TABLE_SUMCHECK_STEP_DEG]>,
    Vec<P128>,
    Vec<P128>,
) {
    let alpha_air = tr.squeeze_scalar();
    let r_air_sc = tr.squeeze_scalars(MAX_TABLE_TAU);

    let mut alphas = [P128::ONE; 22];
    for i in 1..22 {
        alphas[i] = alphas[i - 1] * alpha_air;
    }

    // 25 constrained columns of length 2^16 (`12` kec main + `1` kec fixed + `3` gate main + `5` gate fixed + `3` simple main + `1` simple fixed)
    let mut cols: Vec<Vec<P128>> = Vec::with_capacity(S3_TABLE_COL_EVALS_LEN);
    for c in 0..12 {
        let off = layout.main_kec_cols[c];
        cols.push(p_main[off..off + KECCAK_S3_ROWS].to_vec());
    }
    cols.push(p_fixed[layout.fixed_kec_force_zero..layout.fixed_kec_force_zero + KECCAK_S3_ROWS].to_vec());
    for c in 0..3 {
        let off = layout.main_gates_cols[c];
        cols.push(p_main[off..off + P128_GATES_ROWS].to_vec());
    }
    for c in 0..5 {
        let off = layout.fixed_gates_cols[c];
        cols.push(p_fixed[off..off + P128_GATES_ROWS].to_vec());
    }
    for c in 0..3 {
        let off = layout.main_simple_cols[c];
        cols.push(p_main[off..off + SIMPLE_GATES_ROWS].to_vec());
    }
    cols.push(p_fixed[layout.fixed_simple_cols[0]..layout.fixed_simple_cols[0] + SIMPLE_GATES_ROWS].to_vec());

    let mut polys = Vec::with_capacity(MAX_TABLE_TAU);
    let mut r_table_sc = Vec::with_capacity(MAX_TABLE_TAU);
    let mut target = P128::ZERO;

    for round in 0..MAX_TABLE_TAU {
        let cur_pairs = cols[0].len() / 2;
        let eq_rem = eval_eq_lsb(&r_air_sc[round + 1..MAX_TABLE_TAU], P128::ONE);
        let eq_prefix = eq_eval(&r_air_sc[..round], &r_table_sc[..round]);
        let eq0 = P128::ONE - r_air_sc[round];
        let eq_diff = r_air_sc[round] - eq0;
        let const_lg = if round >= 5 {
            let r5 = &r_table_sc[0..5];
            eq_const_lsb(r5, 8) + eq_const_lsb(r5, 17)
        } else {
            P128::ZERO
        };

        // Evaluate `t in {0, 1, 2, 3, 4}` (Wait: `step_deg = 4`, so `g(0..=4)` gives `[g(0), g(2), g(3), g(4)]`!)
        let eval_pair = |j: usize| -> [P128; TABLE_SUMCHECK_STEP_DEG] {
            let mut res = [P128::ZERO; TABLE_SUMCHECK_STEP_DEG];
            let eqw = eq_rem[j] * eq_prefix;
            if eqw.is_zero() {
                return res;
            }
            let mut r0 = [P128::ZERO; S3_TABLE_COL_EVALS_LEN];
            let mut rd = [P128::ZERO; S3_TABLE_COL_EVALS_LEN];
            for c in 0..S3_TABLE_COL_EVALS_LEN {
                let v0 = cols[c][2 * j];
                r0[c] = v0;
                rd[c] = cols[c][2 * j + 1] - v0;
            }
            let (lg0, lgd) = if round < 5 {
                let mask = (1 << round) - 1;
                let j_sub = j & ((1 << (4 - round)) - 1);
                let mut w_lg = [P128::ZERO; 2];
                for bit in 0..2 {
                    for sub in [8usize, 17] {
                        if ((sub >> (round + 1)) == j_sub) && (((sub >> round) & 1) == bit) {
                            w_lg[bit] += eq_const_lsb(&r_table_sc, sub & mask);
                        }
                    }
                }
                (w_lg[0], w_lg[1] - w_lg[0])
            } else {
                (const_lg, P128::ZERO)
            };

            let mut row_t = r0;
            let c0 = eval_s3_keccak_row(&row_t[0..12], row_t[12], lg0, &alphas[0..20])
                + eval_s3_gate_row(&row_t[13..16], &row_t[16..21], alphas[20])
                + eval_s3_simple_gate_row(&row_t[21..24], row_t[24], alphas[21]);
            res[0] = eqw * eq0 * c0;

            for c in 0..S3_TABLE_COL_EVALS_LEN {
                row_t[c] += rd[c] + rd[c];
            }
            let mut lg_t = lg0 + lgd + lgd;
            let mut eq_t = eq0 + eq_diff + eq_diff;
            for idx in 1..TABLE_SUMCHECK_STEP_DEG {
                let c_t = eval_s3_keccak_row(&row_t[0..12], row_t[12], lg_t, &alphas[0..20])
                    + eval_s3_gate_row(&row_t[13..16], &row_t[16..21], alphas[20])
                    + eval_s3_simple_gate_row(&row_t[21..24], row_t[24], alphas[21]);
                res[idx] = eqw * eq_t * c_t;
                if idx + 1 < TABLE_SUMCHECK_STEP_DEG {
                    for c in 0..S3_TABLE_COL_EVALS_LEN {
                        row_t[c] += rd[c];
                    }
                    lg_t += lgd;
                    eq_t += eq_diff;
                }
            }
            res
        };

        let poly_r = if cur_pairs >= 256 {
            (0..cur_pairs)
                .into_par_iter()
                .with_min_len(256)
                .fold(
                    || [P128::ZERO; TABLE_SUMCHECK_STEP_DEG],
                    |mut acc, j| {
                        let p = eval_pair(j);
                        for i in 0..TABLE_SUMCHECK_STEP_DEG {
                            acc[i] += p[i];
                        }
                        acc
                    },
                )
                .reduce(
                    || [P128::ZERO; TABLE_SUMCHECK_STEP_DEG],
                    |mut a, b| {
                        for i in 0..TABLE_SUMCHECK_STEP_DEG {
                            a[i] += b[i];
                        }
                        a
                    },
                )
        } else {
            let mut acc = [P128::ZERO; TABLE_SUMCHECK_STEP_DEG];
            for j in 0..cur_pairs {
                let p = eval_pair(j);
                for i in 0..TABLE_SUMCHECK_STEP_DEG {
                    acc[i] += p[i];
                }
            }
            acc
        };

        tr.absorb_scalars(&poly_r);
        let r = tr.squeeze_scalar();
        target = verify_sumcheck_step(&poly_r, target, r);
        polys.push(poly_r);
        r_table_sc.push(r);

        cols.par_iter_mut().for_each(|col| {
            let half = col.len() / 2;
            for j in 0..half {
                let v0 = col[2 * j];
                col[j] = v0 + r * (col[2 * j + 1] - v0);
            }
            col.truncate(half);
        });
    }

    let table_col_evals: Vec<P128> = cols.into_iter().map(|c| c[0]).collect();
    tr.absorb_scalars(&table_col_evals);
    let rhs = eval_s3_tables_at_point(&table_col_evals, &r_air_sc, &r_table_sc, alpha_air)
        .expect("eval_s3_tables_at_point");
    assert_eq!(target, rhs, "Stage 3 TableSumcheck final mismatch");
    (alpha_air, r_air_sc, polys, table_col_evals, r_table_sc)
}

// ============================================================================
// EvalSumcheck (`22` rounds, Shared Prover / Verifier Accumulator)
// ============================================================================

trait S3EvalAccumulator {
    fn add_main_slice(&mut self, col_off: usize, tau: usize, r_pt: &[P128], w: P128);
    fn add_main_cell(&mut self, idx: usize, w: P128);
    fn add_fixed_slice(&mut self, fixed_off: usize, tau: usize, r_pt: &[P128], w: P128);
    fn add_aux_keccak_ip(&mut self, aux_off: usize, w: P128, eq_z_lo: &[P128]);
    fn add_aux_slice(&mut self, aux_off: usize, tau: usize, r_pt: &[P128], w: P128);
    fn add_const(&mut self, c: P128);
}

struct ProverS3EvalAcc {
    w_main: Vec<P128>,
    w_fixed: Vec<P128>,
    w_aux: Vec<P128>,
    const_sum: P128,
}

impl ProverS3EvalAcc {
    fn new() -> Self {
        Self {
            w_main: (0..MAIN_LEN).into_par_iter().with_min_len(8192).map(|_| P128::ZERO).collect(),
            w_fixed: vec![P128::ZERO; FIXED_LEN],
            w_aux: vec![P128::ZERO; AUX_LEN],
            const_sum: P128::ZERO,
        }
    }
}

impl S3EvalAccumulator for ProverS3EvalAcc {
    fn add_main_slice(&mut self, col_off: usize, tau: usize, r_pt: &[P128], w: P128) {
        if w.is_zero() {
            return;
        }
        let eq = eval_eq_lsb(&r_pt[..tau], w);
        let dst = &mut self.w_main[col_off..col_off + (1 << tau)];
        for i in 0..dst.len() {
            dst[i] += eq[i];
        }
    }
    fn add_main_cell(&mut self, idx: usize, w: P128) {
        self.w_main[idx] += w;
    }
    fn add_fixed_slice(&mut self, fixed_off: usize, tau: usize, r_pt: &[P128], w: P128) {
        if w.is_zero() {
            return;
        }
        let eq = eval_eq_lsb(&r_pt[..tau], w);
        let dst = &mut self.w_fixed[fixed_off..fixed_off + (1 << tau)];
        for i in 0..dst.len() {
            dst[i] += eq[i];
        }
    }
    fn add_aux_keccak_ip(&mut self, aux_off: usize, w: P128, eq_z_lo: &[P128]) {
        if w.is_zero() {
            return;
        }
        let mut dp = vec![P128::ZERO; 65_536];
        for b in 0..16 {
            let step = 1usize << b;
            let wb = w * eq_z_lo[b];
            for mask in 0..step {
                dp[mask | step] = dp[mask] + wb;
            }
        }
        let dst = &mut self.w_aux[aux_off..aux_off + 65_536];
        for u in 0..65_536usize {
            dst[u] += dp[u];
        }
    }
    fn add_aux_slice(&mut self, aux_off: usize, tau: usize, r_pt: &[P128], w: P128) {
        if w.is_zero() {
            return;
        }
        let eq = eval_eq_lsb(&r_pt[..tau], w);
        let dst = &mut self.w_aux[aux_off..aux_off + (1 << tau)];
        for i in 0..dst.len() {
            dst[i] += eq[i];
        }
    }
    fn add_const(&mut self, c: P128) {
        self.const_sum += c;
    }
}

struct VerifierS3EvalAcc<'a> {
    r_eval: &'a [P128],
    w_fixed_val: P128,
    w_main_val: P128,
    w_aux_val: P128,
    const_sum: P128,
}

impl<'a> VerifierS3EvalAcc<'a> {
    fn new(r_eval: &'a [P128]) -> Self {
        Self {
            r_eval,
            w_fixed_val: P128::ZERO,
            w_main_val: P128::ZERO,
            w_aux_val: P128::ZERO,
            const_sum: P128::ZERO,
        }
    }
}

impl<'a> S3EvalAccumulator for VerifierS3EvalAcc<'a> {
    fn add_main_slice(&mut self, col_off: usize, tau: usize, r_pt: &[P128], w: P128) {
        if w.is_zero() {
            return;
        }
        let e = eq_eval(&r_pt[..tau], &self.r_eval[..tau]);
        let hi = eq_const_lsb(&self.r_eval[tau..MAIN_VARS], col_off >> tau);
        self.w_main_val += w * e * hi;
    }
    fn add_main_cell(&mut self, idx: usize, w: P128) {
        if !w.is_zero() {
            self.w_main_val += w * eq_const_lsb(self.r_eval, idx);
        }
    }
    fn add_fixed_slice(&mut self, fixed_off: usize, tau: usize, r_pt: &[P128], w: P128) {
        if w.is_zero() {
            return;
        }
        let e = eq_eval(&r_pt[..tau], &self.r_eval[..tau]);
        let hi = eq_const_lsb(&self.r_eval[tau..FIXED_VARS], fixed_off >> tau);
        let pad0: P128 = self.r_eval[FIXED_VARS..MAIN_VARS]
            .iter()
            .fold(P128::ONE, |a, &x| a * (P128::ONE - x));
        self.w_fixed_val += w * e * hi * pad0;
    }
    fn add_aux_keccak_ip(&mut self, aux_off: usize, w: P128, eq_z_lo: &[P128]) {
        if w.is_zero() {
            return;
        }
        let mut v = P128::ZERO;
        for b in 0..16 {
            v += self.r_eval[b] * eq_z_lo[b];
        }
        let hi = eq_const_lsb(&self.r_eval[16..AUX_VARS], aux_off >> 16);
        let pad0: P128 = self.r_eval[AUX_VARS..MAIN_VARS]
            .iter()
            .fold(P128::ONE, |a, &x| a * (P128::ONE - x));
        self.w_aux_val += w * v * hi * pad0;
    }
    fn add_aux_slice(&mut self, aux_off: usize, tau: usize, r_pt: &[P128], w: P128) {
        if w.is_zero() {
            return;
        }
        let e = eq_eval(&r_pt[..tau], &self.r_eval[..tau]);
        let hi = eq_const_lsb(&self.r_eval[tau..AUX_VARS], aux_off >> tau);
        let pad0: P128 = self.r_eval[AUX_VARS..MAIN_VARS]
            .iter()
            .fold(P128::ONE, |a, &x| a * (P128::ONE - x));
        self.w_aux_val += w * e * hi * pad0;
    }
    fn add_const(&mut self, c: P128) {
        self.const_sum += c;
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_s3_eval_terms<A: S3EvalAccumulator>(
    acc: &mut A,
    layout: &S3Layout,
    gkr_out: &KeccakGkrOutput,
    pub_inputs: &[u64; NUM_PUB_GATES],
    gamma: P128,
    beta: P128,
    alpha_kec: P128,
    r_table_sc: &[P128],
    r_logup: &[P128],
    w_num: P128,
    w_den: P128,
    w_bout: P128,
    w_bin: P128,
    gamma_eval: P128,
) {
    let mut bp = P128::ONE;

    // 1. `table_col_evals` (`25` evals at `r_table_sc`)
    for c in 0..12 {
        acc.add_main_slice(layout.main_kec_cols[c], KECCAK_S3_TAU, r_table_sc, bp);
        bp *= gamma_eval;
    }
    acc.add_fixed_slice(layout.fixed_kec_force_zero, KECCAK_S3_TAU, r_table_sc, bp);
    bp *= gamma_eval;
    for c in 0..3 {
        acc.add_main_slice(layout.main_gates_cols[c], P128_GATES_TAU, r_table_sc, bp);
        bp *= gamma_eval;
    }
    for c in 0..5 {
        acc.add_fixed_slice(layout.fixed_gates_cols[c], P128_GATES_TAU, r_table_sc, bp);
        bp *= gamma_eval;
    }
    for c in 0..3 {
        acc.add_main_slice(layout.main_simple_cols[c], SIMPLE_GATES_TAU, r_table_sc, bp);
        bp *= gamma_eval;
    }
    acc.add_fixed_slice(layout.fixed_simple_cols[0], SIMPLE_GATES_TAU, r_table_sc, bp);
    bp *= gamma_eval;

    // 2. Public-input gate wire bindings (`T_P128_GATES` c[0..14] == pub_inputs[0..14])
    for i in 0..NUM_PUB_GATES {
        acc.add_main_cell(layout.main_gates_cols[2] + i, bp);
        acc.add_const(P128::ZERO - bp * P128::from_u64(pub_inputs[i]));
        bp *= gamma_eval;
    }

    // 3. Keccak-GKR <-> P_AUX_S3 16-var inner products
    let eq_z_out_lo = eval_eq_lsb(&gkr_out.r_z_out[0..4], P128::ONE);
    let eq_z_in_lo = eval_eq_lsb(&gkr_out.r_z_in[0..4], P128::ONE);
    acc.add_aux_keccak_ip(0, w_bout, &eq_z_out_lo);
    acc.add_aux_keccak_ip(65_536, w_bin, &eq_z_in_lo);

    // 4. LogUp-GKR (`num_claim` and `den_claim`)
    let mut beta_pows = [P128::ONE; 8];
    for i in 1..8 {
        beta_pows[i] = beta_pows[i - 1] * beta;
    }
    let p_2p16 = P128::from_u64(1u64 << 16);
    let p_2p32 = P128::from_u64(1u64 << 32);
    let p_2p48 = P128::from_u64(1u64 << 48);

    // 4a. AuxKeccakU16 (tau = 16)
    {
        let eq_hi = eq_const_lsb(&r_logup[16..LOGUP_DEPTH], layout.leaf_aux_kec_u16 >> 16);
        let wn = w_num * eq_hi;
        let wd = w_den * eq_hi;
        acc.add_aux_slice(0, 16, r_logup, P128::ZERO - wn);
        acc.add_aux_slice(65_536, 16, r_logup, P128::ZERO - wn * alpha_kec);
        let idx16 = (0..16usize)
            .map(|b| P128::from_u64(1u64 << b) * r_logup[b])
            .fold(P128::ZERO, |a, b| a + b);
        acc.add_const(wd * (gamma - P128::from_u64(SEP_KECCAK_U16) - beta * idx16));
    }

    // 4b. T_KECCAK_S3 42 u16 chunks (tau = KECCAK_S3_TAU)
    let slot_map = build_keccak_slot_map();
    let eq_perm_out = eq_eval(&gkr_out.r_inst_out[0..PERM_VARS], &r_logup[5..5 + PERM_VARS]);
    let eq_perm_in = eq_eval(&gkr_out.r_inst_in[0..PERM_VARS], &r_logup[5..5 + PERM_VARS]);
    let eq_sub = eval_eq_lsb(&r_logup[0..5], P128::ONE);
    let w_lane_out_all = eval_eq_lsb(&gkr_out.r_lane_out, P128::ONE);
    let w_lane_in_all = eval_eq_lsb(&gkr_out.r_lane_in, P128::ONE);
    let eq_z_out_hi = eval_eq_lsb(&gkr_out.r_z_out[4..Z_VARS], P128::ONE);
    let eq_z_in_hi = eval_eq_lsb(&gkr_out.r_z_in[4..Z_VARS], P128::ONE);

    for c in 0..KECCAK_IO_CHUNKS {
        let eq_hi = eq_const_lsb(&r_logup[KECCAK_S3_TAU..LOGUP_DEPTH], layout.leaf_kec_u16[c] >> KECCAK_S3_TAU);
        let wn = w_num * eq_hi;
        let wd = w_den * eq_hi;
        let mut c_num = P128::ZERO;
        let mut any_valid = false;
        for sub in 0..32 {
            let sl = slot_map[sub][c];
            if sl.valid {
                any_valid = true;
                let s = sl.s as usize;
                let lane = sl.lane as usize;
                let zh = sl.z_hi as usize;
                let wo = if s >= 1 {
                    eq_const_lsb(&gkr_out.r_inst_out[PERM_VARS..INST_VARS], s - 1)
                        * eq_perm_out
                        * w_lane_out_all[lane]
                        * eq_z_out_hi[zh]
                } else {
                    P128::ZERO
                };
                let wi = if s < KECCAK_SEGMENTS {
                    eq_const_lsb(&gkr_out.r_inst_in[PERM_VARS..INST_VARS], s)
                        * eq_perm_in
                        * w_lane_in_all[lane]
                        * eq_z_in_hi[zh]
                } else {
                    P128::ZERO
                };
                c_num += eq_sub[sub] * (wo + alpha_kec * wi);
            }
        }
        acc.add_const(wn * c_num);
        if any_valid {
            let mut valid_mask = P128::ZERO;
            for sub in 0..32 {
                if slot_map[sub][c].valid {
                    valid_mask += eq_sub[sub];
                }
            }
            acc.add_const(
                wd * (valid_mask * (gamma - P128::from_u64(SEP_KECCAK_U16))
                    + (P128::ONE - valid_mask)),
            );
            acc.add_main_slice(layout.main_kec_cols[c], KECCAK_S3_TAU, r_logup, P128::ZERO - wd * beta);
        } else {
            acc.add_const(wd);
        }
    }

    // 4c. T_KECCAK_S3 SEP_KECCAK_IO (tau = KECCAK_S3_TAU)
    {
        let eq_hi = eq_const_lsb(&r_logup[KECCAK_S3_TAU..LOGUP_DEPTH], layout.leaf_kec_io >> KECCAK_S3_TAU);
        let wn = w_num * eq_hi;
        let wd = w_den * eq_hi;
        acc.add_fixed_slice(layout.fixed_kec_io_act, KECCAK_S3_TAU, r_logup, P128::ZERO - wn);

        let perm_eval = (0..PERM_VARS)
            .map(|b| P128::from_u64(1u64 << b) * r_logup[5 + b])
            .fold(P128::ZERO, |a, b| a + b);
        let mut is_out_eval = P128::ZERO;
        let mut grp_eval = P128::ZERO;
        for sub in 0..18 {
            if sub >= 9 {
                is_out_eval += eq_sub[sub];
            }
            grp_eval += eq_sub[sub] * P128::from_u64((sub % 9) as u64);
        }
        acc.add_const(
            wd * (gamma
                - P128::from_u64(SEP_KECCAK_IO)
                - beta * perm_eval
                - beta_pows[2] * is_out_eval
                - beta_pows[3] * grp_eval),
        );
        let limb_pows = [P128::ONE, p_2p16, p_2p32, p_2p48];
        for j in 0..3 {
            let b = 4 * j;
            let w_word = P128::ZERO - wd * beta_pows[4 + j];
            for l in 0..4 {
                acc.add_main_slice(layout.main_kec_cols[b + l], KECCAK_S3_TAU, r_logup, w_word * limb_pows[l]);
            }
        }
    }

    // 4d. T_P128_GATES [a, b, c] SEP_WIRE (tau = P128_GATES_TAU)
    {
        let idx_g = (0..P128_GATES_TAU)
            .map(|b| P128::from_u64(1u64 << b) * r_logup[b])
            .fold(P128::ZERO, |a, b| a + b);
        for wi in 0..3 {
            let eq_hi = eq_const_lsb(&r_logup[P128_GATES_TAU..LOGUP_DEPTH], layout.leaf_gates_wires[wi] >> P128_GATES_TAU);
            let wn = w_num * eq_hi;
            let wd = w_den * eq_hi;
            if wi < 2 {
                acc.add_const(P128::ZERO - wn);
                acc.add_fixed_slice(layout.fixed_gates_cols[5 + wi], P128_GATES_TAU, r_logup, P128::ZERO - wd * beta);
            } else {
                acc.add_fixed_slice(layout.fixed_gates_cols[7], P128_GATES_TAU, r_logup, wn);
                acc.add_const(P128::ZERO - wd * beta * (P128::from_u64(WIRE_GATE_BASE as u64) + idx_g));
            }
            acc.add_const(wd * (gamma - P128::from_u64(SEP_WIRE)));
            acc.add_main_slice(layout.main_gates_cols[wi], P128_GATES_TAU, r_logup, P128::ZERO - wd * beta_pows[2]);
        }
    }

    // 4e. T_SIMPLE_GATES [a, b, c] SEP_WIRE (tau = SIMPLE_GATES_TAU)
    {
        let idx_s = (0..SIMPLE_GATES_TAU)
            .map(|b| P128::from_u64(1u64 << b) * r_logup[b])
            .fold(P128::ZERO, |a, b| a + b);
        for wi in 0..3 {
            let eq_hi = eq_const_lsb(&r_logup[SIMPLE_GATES_TAU..LOGUP_DEPTH], layout.leaf_simple_wires[wi] >> SIMPLE_GATES_TAU);
            let wn = w_num * eq_hi;
            let wd = w_den * eq_hi;
            if wi < 2 {
                acc.add_const(P128::ZERO - wn);
                acc.add_fixed_slice(layout.fixed_simple_cols[1 + wi], SIMPLE_GATES_TAU, r_logup, P128::ZERO - wd * beta);
            } else {
                acc.add_fixed_slice(layout.fixed_simple_cols[3], SIMPLE_GATES_TAU, r_logup, wn);
                acc.add_const(P128::ZERO - wd * beta * (P128::from_u64(WIRE_SIMPLE_BASE as u64) + idx_s));
            }
            acc.add_const(wd * (gamma - P128::from_u64(SEP_WIRE)));
            acc.add_main_slice(layout.main_simple_cols[wi], SIMPLE_GATES_TAU, r_logup, P128::ZERO - wd * beta_pows[2]);
        }
    }

    // 4f. T_KECCAK_IO_PACK [kec_io, w0, w1, w2] (tau = KECCAK_IO_PACK_TAU)
    {
        let tau = KECCAK_IO_PACK_TAU;
        let idx_iop = (0..tau)
            .map(|b| P128::from_u64(1u64 << b) * r_logup[b])
            .fold(P128::ZERO, |a, b| a + b);
        let ipf = &layout.fixed_io_pack_cols;
        let ipm = &layout.main_io_pack_cols;
        // Leaf 0: SEP_KECCAK_IO
        {
            let eq_hi = eq_const_lsb(&r_logup[tau..LOGUP_DEPTH], layout.leaf_io_pack[0] >> tau);
            let wn = w_num * eq_hi;
            let wd = w_den * eq_hi;
            acc.add_fixed_slice(ipf[0], tau, r_logup, wn);
            acc.add_const(wd * (gamma - P128::from_u64(SEP_KECCAK_IO)));
            acc.add_fixed_slice(ipf[1], tau, r_logup, P128::ZERO - wd * beta);
            acc.add_fixed_slice(ipf[2], tau, r_logup, P128::ZERO - wd * beta_pows[2]);
            acc.add_fixed_slice(ipf[3], tau, r_logup, P128::ZERO - wd * beta_pows[3]);
            for l in 0..3 {
                acc.add_main_slice(ipm[l], tau, r_logup, P128::ZERO - wd * beta_pows[4 + l]);
            }
        }
        // Leaves 1..4: SEP_WIRE
        let p3 = P128::from_u64(3);
        for l in 0..3 {
            let eq_hi = eq_const_lsb(&r_logup[tau..LOGUP_DEPTH], layout.leaf_io_pack[1 + l] >> tau);
            let wn = w_num * eq_hi;
            let wd = w_den * eq_hi;
            acc.add_fixed_slice(ipf[4 + l], tau, r_logup, wn);
            let wire_id_eval = P128::from_u64(WIRE_KEC_BASE as u64 + l as u64) + p3 * idx_iop;
            acc.add_const(wd * (gamma - P128::from_u64(SEP_WIRE) - beta * wire_id_eval));
            acc.add_main_slice(ipm[l], tau, r_logup, P128::ZERO - wd * beta_pows[2]);
        }
    }

    // 4f. Unused LogUp leaves (`logup_used_leaves .. LOGUP_LEAVES`) have `num = 0, den = 1`
    {
        debug_assert_eq!(layout.logup_used_leaves & 0xffff, 0);
        let used_hi = layout.logup_used_leaves >> 16;
        let total_hi = LOGUP_LEAVES >> 16;
        let mut unused_hi_sum = P128::ZERO;
        for hi in used_hi..total_hi {
            unused_hi_sum += eq_const_lsb(&r_logup[16..LOGUP_DEPTH], hi);
        }
        acc.add_const(w_den * unused_hi_sum);
    }
}

#[allow(clippy::too_many_arguments)]
fn prove_s3_eval_sumcheck(
    layout: &S3Layout,
    p_fixed: &[P128],
    p_main: &[P128],
    p_aux: &[P128],
    gkr_out: &KeccakGkrOutput,
    pub_inputs: &[u64; NUM_PUB_GATES],
    gamma: P128,
    beta: P128,
    alpha_kec: P128,
    r_table_sc: &[P128],
    table_col_evals: &[P128],
    r_logup: &[P128],
    logup_num_claim: P128,
    logup_den_claim: P128,
    tr: &mut Transcript,
) -> (Vec<[P128; 2]>, [P128; 3], Vec<P128>) {
    let gamma_eval = tr.squeeze_scalar();
    let mut g_pow = P128::ONE;
    let mut target_claim = P128::ZERO;
    for &ev in table_col_evals {
        target_claim += g_pow * ev;
        g_pow *= gamma_eval;
    }
    // 14 public-input equality claims (`c[r] - pub_inputs[r] == 0`)
    for _ in 0..NUM_PUB_GATES {
        g_pow *= gamma_eval;
    }
    let w_bout = g_pow;
    target_claim += w_bout * gkr_out.b_out_claim;
    g_pow *= gamma_eval;
    let w_bin = g_pow;
    target_claim += w_bin * gkr_out.b_in_claim;
    g_pow *= gamma_eval;
    let w_num = g_pow;
    target_claim += w_num * logup_num_claim;
    g_pow *= gamma_eval;
    let w_den = g_pow;
    target_claim += w_den * logup_den_claim;

    let mut acc = ProverS3EvalAcc::new();
    accumulate_s3_eval_terms(
        &mut acc,
        layout,
        gkr_out,
        pub_inputs,
        gamma,
        beta,
        alpha_kec,
        r_table_sc,
        r_logup,
        w_num,
        w_den,
        w_bout,
        w_bin,
        gamma_eval,
    );

    let mut target = target_claim - acc.const_sum;
    let mut wm = acc.w_main;
    let mut pm = p_main.to_vec();
    let mut wf = acc.w_fixed;
    let mut pf = p_fixed.to_vec();
    let mut wa = acc.w_aux;
    let mut pa = p_aux.to_vec();

    let mut f_pad_scale = P128::ONE;
    let mut a_pad_scale = P128::ONE;
    let mut polys = Vec::with_capacity(MAIN_VARS);
    let mut r_eval = Vec::with_capacity(MAIN_VARS);

    let sum_pair = |w_s: &[P128], p_s: &[P128]| -> (P128, P128) {
        let half = w_s.len() / 2;
        if half >= 4096 {
            (0..half)
                .into_par_iter()
                .with_min_len(4096)
                .fold(
                    || (P128::ZERO, P128::ZERO),
                    |(a0, a2), j| {
                        let w0 = w_s[2 * j];
                        let w1 = w_s[2 * j + 1];
                        let p0 = p_s[2 * j];
                        let p1 = p_s[2 * j + 1];
                        (a0 + w0 * p0, a2 + (w1 + w1 - w0) * (p1 + p1 - p0))
                    },
                )
                .reduce(|| (P128::ZERO, P128::ZERO), |(x0, x2), (y0, y2)| (x0 + y0, x2 + y2))
        } else {
            let (mut a0, mut a2) = (P128::ZERO, P128::ZERO);
            for j in 0..half {
                let (w0, w1, p0, p1) = (w_s[2 * j], w_s[2 * j + 1], p_s[2 * j], p_s[2 * j + 1]);
                a0 += w0 * p0;
                a2 += (w1 + w1 - w0) * (p1 + p1 - p0);
            }
            (a0, a2)
        }
    };

    let fold_pair = |w_s: &mut Vec<P128>, p_s: &mut Vec<P128>, r: P128| {
        let half = w_s.len() / 2;
        for j in 0..half {
            let w0 = w_s[2 * j];
            let p0 = p_s[2 * j];
            w_s[j] = w0 + r * (w_s[2 * j + 1] - w0);
            p_s[j] = p0 + r * (p_s[2 * j + 1] - p0);
        }
        w_s.truncate(half);
        p_s.truncate(half);
    };

    for rnd in 0..MAIN_VARS {
        let (mut s0, mut s2) = sum_pair(&wm, &pm);

        if rnd < FIXED_VARS {
            let (fs0, fs2) = sum_pair(&wf, &pf);
            s0 += fs0;
            s2 += fs2;
        } else {
            let fp = wf[0] * pf[0] * f_pad_scale;
            s0 += fp;
            s2 -= fp;
        }

        if rnd < AUX_VARS {
            let (as0, as2) = sum_pair(&wa, &pa);
            s0 += as0;
            s2 += as2;
        } else {
            let ap = wa[0] * pa[0] * a_pad_scale;
            s0 += ap;
            s2 -= ap;
        }

        let sent = [s0, s2];
        tr.absorb_scalars(&sent);
        let r = tr.squeeze_scalar();
        target = verify_sumcheck_step(&sent, target, r);
        polys.push(sent);
        r_eval.push(r);

        fold_pair(&mut wm, &mut pm, r);
        if rnd < FIXED_VARS {
            fold_pair(&mut wf, &mut pf, r);
        } else {
            f_pad_scale *= P128::ONE - r;
        }
        if rnd < AUX_VARS {
            fold_pair(&mut wa, &mut pa, r);
        } else {
            a_pad_scale *= P128::ONE - r;
        }
    }

    let eval_claims = [pf[0], pm[0], pa[0]];
    tr.absorb_scalars(&eval_claims);
    assert_eq!(
        target,
        wf[0] * f_pad_scale * eval_claims[0] + wm[0] * eval_claims[1] + wa[0] * a_pad_scale * eval_claims[2],
        "Stage 3 EvalSumcheck prover final self-check failed"
    );
    (polys, eval_claims, r_eval)
}

// ============================================================================
// Top-Level `prove_stage3` & `verify_stage3`
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub fn prove_stage3(
    config: &WhirConfig,
    layout: &S3Layout,
    fixed_vk: &FixedWhirVk,
    p_fixed: &[P128],
    wit: &Stage3Witness,
    expected_s2_root_fixed: [u8; 32],
    expected_s1_vk: [u8; 32],
    pub_in: [[u64; 3]; 2],
) -> (Stage3Proof, Stage3Timings) {
    let t_total = Instant::now();
    let mut timings = Stage3Timings::default();

    let t0 = Instant::now();
    let p_main = build_s3_main_poly(layout, wit);
    timings.witness_poly_secs = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let main_commit: MainCommit = commit_main(&p_main, config);
    let root_main = main_commit.root;
    timings.commit_main_secs = t1.elapsed().as_secs_f64();

    let mut tr = Transcript::new(STAGE3_PROTOCOL_DOMAIN);
    tr.absorb_bytes32(&fixed_vk.root);
    tr.absorb_bytes32(&expected_s2_root_fixed);
    tr.absorb_bytes32(&expected_s1_vk);
    tr.absorb_bytes32(&f192_to_be32_bytes(pub_in[0]));
    tr.absorb_bytes32(&f192_to_be32_bytes(pub_in[1]));
    tr.absorb_bytes32(&root_main);

    let t2 = Instant::now();
    let (keccak_gkr, gkr_out) = prove_keccak_gkr(&wit.s_states, &mut tr);
    timings.keccak_gkr_secs = t2.elapsed().as_secs_f64();

    let logup_nonce = tr.prove_pow(STAGE3_LOGUP_GRIND_BITS);
    let gamma = tr.squeeze_scalar();
    let beta = tr.squeeze_scalar();

    let t3 = Instant::now();
    let p_aux = build_s3_aux_poly(&wit.s_states, &gkr_out);
    let aux_commit: AuxCommit = commit_aux(&p_aux, config);
    let root_aux = aux_commit.root;
    timings.aux_build_commit_secs = t3.elapsed().as_secs_f64();

    tr.absorb_bytes32(&root_aux);
    let alpha_kec = tr.squeeze_scalar();

    let t4 = Instant::now();
    let (num_leaves, den_leaves) = build_s3_logup_leaves(
        layout, &p_fixed, &p_main, &p_aux, &gkr_out, gamma, beta, alpha_kec,
    );
    timings.logup_build_secs = t4.elapsed().as_secs_f64();

    let t5 = Instant::now();
    let (logup_gkr, logup_out) = prove_logup_gkr(&num_leaves, &den_leaves, P128::ZERO, &mut tr);
    timings.logup_gkr_secs = t5.elapsed().as_secs_f64();
    drop(num_leaves);
    drop(den_leaves);

    let t6 = Instant::now();
    let (_alpha_air, _r_air_sc, table_sc_polys, table_col_evals, r_table_sc) =
        prove_s3_table_sumcheck(layout, p_fixed, &p_main, &mut tr);
    timings.table_sc_secs = t6.elapsed().as_secs_f64();

    let pub_inputs = pack_pub_inputs(&expected_s2_root_fixed, &expected_s1_vk, pub_in);
    let t7 = Instant::now();
    let (eval_sc_polys, eval_claims, r_eval) = prove_s3_eval_sumcheck(
        layout,
        p_fixed,
        &p_main,
        &p_aux,
        &gkr_out,
        &pub_inputs,
        gamma,
        beta,
        alpha_kec,
        &r_table_sc,
        &table_col_evals,
        &logup_out.r_point,
        logup_out.num_claim,
        logup_out.den_claim,
        &mut tr,
    );
    timings.eval_sc_secs = t7.elapsed().as_secs_f64();

    let t8 = Instant::now();
    let whir = prove_whir_batch3_with_commits(
        config,
        fixed_vk,
        [p_fixed, &p_main, &p_aux],
        main_commit,
        aux_commit,
        &r_eval,
        eval_claims,
        &mut tr,
    );
    timings.whir_secs = t8.elapsed().as_secs_f64();
    timings.total_secs = t_total.elapsed().as_secs_f64();

    (
        Stage3Proof {
            root_main,
            keccak_gkr,
            logup_nonce,
            root_aux,
            logup_gkr,
            table_sc_polys,
            table_col_evals,
            eval_sc_polys,
            eval_claims,
            whir,
        },
        timings,
    )
}

pub fn verify_stage3(
    config: &WhirConfig,
    layout: &S3Layout,
    expected_s3_root_fixed: [u8; 32],
    expected_s2_root_fixed: [u8; 32],
    expected_s1_vk: [u8; 32],
    pub_in: [[u64; 3]; 2],
    proof: &Stage3Proof,
) -> Result<Stage3VerifyResult, &'static str> {
    let t0 = Instant::now();
    if proof.table_sc_polys.len() != MAX_TABLE_TAU {
        return Err("table_sc_polys len mismatch");
    }
    if proof.table_col_evals.len() != S3_TABLE_COL_EVALS_LEN {
        return Err("table_col_evals len mismatch");
    }
    if proof.eval_sc_polys.len() != MAIN_VARS {
        return Err("eval_sc_polys len mismatch");
    }
    if proof.whir.root_main != proof.root_main || proof.whir.root_aux != proof.root_aux {
        return Err("WHIR root mismatch against Stage3Proof header");
    }

    let mut tr = Transcript::new(STAGE3_PROTOCOL_DOMAIN);
    tr.absorb_bytes32(&expected_s3_root_fixed);
    tr.absorb_bytes32(&expected_s2_root_fixed);
    tr.absorb_bytes32(&expected_s1_vk);
    tr.absorb_bytes32(&f192_to_be32_bytes(pub_in[0]));
    tr.absorb_bytes32(&f192_to_be32_bytes(pub_in[1]));
    tr.absorb_bytes32(&proof.root_main);

    let gkr_out = verify_keccak_gkr(&proof.keccak_gkr, &mut tr)?;
    if !tr.verify_pow(proof.logup_nonce, STAGE3_LOGUP_GRIND_BITS) {
        return Err("Stage 3 LogUp PoW failed");
    }
    let gamma = tr.squeeze_scalar();
    let beta = tr.squeeze_scalar();

    tr.absorb_bytes32(&proof.root_aux);
    let alpha_kec = tr.squeeze_scalar();

    let logup_out = verify_logup_gkr(&proof.logup_gkr, P128::ZERO, LOGUP_DEPTH, &mut tr)?;

    // TableSumcheck
    let alpha_air = tr.squeeze_scalar();
    let r_air_sc = tr.squeeze_scalars(MAX_TABLE_TAU);
    let mut table_target = P128::ZERO;
    let mut r_table_sc = Vec::with_capacity(MAX_TABLE_TAU);
    for poly in &proof.table_sc_polys {
        tr.absorb_scalars(poly);
        let r = tr.squeeze_scalar();
        table_target = verify_sumcheck_step(poly, table_target, r);
        r_table_sc.push(r);
    }
    tr.absorb_scalars(&proof.table_col_evals);
    let table_rhs = eval_s3_tables_at_point(
        &proof.table_col_evals,
        &r_air_sc,
        &r_table_sc,
        alpha_air,
    )?;
    if table_target != table_rhs {
        return Err("Stage 3 TableSumcheck final check failed");
    }

    // EvalSumcheck
    let gamma_eval = tr.squeeze_scalar();
    let mut g_pow = P128::ONE;
    let mut eval_target = P128::ZERO;
    for &ev in &proof.table_col_evals {
        eval_target += g_pow * ev;
        g_pow *= gamma_eval;
    }
    for _ in 0..NUM_PUB_GATES {
        g_pow *= gamma_eval;
    }
    let w_bout = g_pow;
    eval_target += w_bout * gkr_out.b_out_claim;
    g_pow *= gamma_eval;
    let w_bin = g_pow;
    eval_target += w_bin * gkr_out.b_in_claim;
    g_pow *= gamma_eval;
    let w_num = g_pow;
    eval_target += w_num * logup_out.num_claim;
    g_pow *= gamma_eval;
    let w_den = g_pow;
    eval_target += w_den * logup_out.den_claim;

    let mut r_eval = Vec::with_capacity(MAIN_VARS);
    for sent in &proof.eval_sc_polys {
        tr.absorb_scalars(sent);
        r_eval.push(tr.squeeze_scalar());
    }
    tr.absorb_scalars(&proof.eval_claims);

    let pub_inputs = pack_pub_inputs(&expected_s2_root_fixed, &expected_s1_vk, pub_in);
    let mut vacc = VerifierS3EvalAcc::new(&r_eval);
    accumulate_s3_eval_terms(
        &mut vacc,
        layout,
        &gkr_out,
        &pub_inputs,
        gamma,
        beta,
        alpha_kec,
        &r_table_sc,
        &logup_out.r_point,
        w_num,
        w_den,
        w_bout,
        w_bin,
        gamma_eval,
    );
    eval_target -= vacc.const_sum;
    for (sent, &r) in proof.eval_sc_polys.iter().zip(&r_eval) {
        eval_target = verify_sumcheck_step(sent, eval_target, r);
    }
    let expected_eval = vacc.w_fixed_val * proof.eval_claims[0]
        + vacc.w_main_val * proof.eval_claims[1]
        + vacc.w_aux_val * proof.eval_claims[2];
    if eval_target != expected_eval {
        return Err("Stage 3 EvalSumcheck final check failed");
    }

    verify_whir_batch3(
        config,
        expected_s3_root_fixed,
        &proof.whir,
        &r_eval,
        proof.eval_claims,
        &mut tr,
    )?;

    Ok(Stage3VerifyResult {
        verify_secs: t0.elapsed().as_secs_f64(),
        proof_bytes: proof.to_bytes().len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::{GateBuilder, execute_circuit_witness};
    use p128_whir::whir::build_fixed_vk;

    #[test]
    fn e2e_s3_air_prove_verify_and_tamper_synthetic() {
        let layout = S3Layout::build();
        let mut gb = GateBuilder::new();
        let (_perm, in_w, out_w) = gb.alloc_keccak_sponge(32, 2);
        // Check a few nontrivial gate expressions + public input equality
        let x0 = gb.mul_add(P128::TWO, P128::from_u64(3), P128::from_u64(5), P128::from_u64(7), gb.pub_wires[0], gb.pub_wires[8]);
        let x1 = gb.eq_bit(gb.one, gb.one);
        gb.assert_eq(x1, gb.one);
        gb.assert_eq(in_w[0].unwrap()[0], gb.pub_wires[0]);
        let sum_out = gb.add(out_w[0][0], out_w[0][1]);
        let _ = gb.mul(x0, sum_out);

        let circuit = gb.finalize();
        let mut st0 = [0u64; 25];
        st0[0..4].fill(0x1122_3344_5566_7788);
        st0[4] = 0x01;
        st0[16] = 1u64 << 63;

        let expected_s2_root = [0x88u8; 32]; // Note: st0[0] uses LE bytes matching pub_inputs[0]
        let mut s2_root = [0u8; 32];
        for i in 0..4 {
            s2_root[8 * i..8 * (i + 1)].copy_from_slice(&st0[i].to_le_bytes());
        }
        let s1_vk = [0x22u8; 32];
        let pub_in = [[11u64, 22, 33], [44, 55, 66]];
        let pub_inputs = pack_pub_inputs(&s2_root, &s1_vk, pub_in);
        let wit = execute_circuit_witness(&circuit, &pub_inputs, &[st0]);
        let _ = expected_s2_root;

        let p_fixed = build_s3_fixed_poly(&layout, &circuit);
        let config = s3_config_jb122_256x();
        let fixed_vk = build_fixed_vk(&p_fixed, &config);

        let (proof, timings) = prove_stage3(
            &config,
            &layout,
            &fixed_vk,
            &p_fixed,
            &wit,
            s2_root,
            s1_vk,
            pub_in,
        );
        println!("[synthetic s3 jb122_256x] timings={timings:?}");

        let bytes = proof.to_bytes();
        let (dec, used) = Stage3Proof::decode_from(&config, &bytes).unwrap();
        assert_eq!(used, bytes.len());
        let vr = verify_stage3(&config, &layout, fixed_vk.root, s2_root, s1_vk, pub_in, &dec).unwrap();
        println!("[synthetic s3 jb122_256x] verified in {:.3} ms ({} B)", vr.verify_secs * 1e3, vr.proof_bytes);

        // Tamper checks
        let mut bad_s2 = s2_root;
        bad_s2[0] ^= 1;
        assert!(verify_stage3(&config, &layout, fixed_vk.root, bad_s2, s1_vk, pub_in, &dec).is_err());

        let mut bad_pi = pub_in;
        bad_pi[0][0] ^= 1;
        assert!(verify_stage3(&config, &layout, fixed_vk.root, s2_root, s1_vk, bad_pi, &dec).is_err());

        let mut bad_p = dec.clone();
        bad_p.eval_claims[1] += P128::ONE;
        assert!(verify_stage3(&config, &layout, fixed_vk.root, s2_root, s1_vk, pub_in, &bad_p).is_err());

        let mut bad_bytes = bytes.clone();
        bad_bytes[bytes.len() / 2] ^= 1;
        if let Ok((dec_bad, _)) = Stage3Proof::decode_from(&config, &bad_bytes) {
            assert!(verify_stage3(&config, &layout, fixed_vk.root, s2_root, s1_vk, pub_in, &dec_bad).is_err());
        }
    }
}
