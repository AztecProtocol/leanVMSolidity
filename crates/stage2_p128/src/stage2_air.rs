//! Complete Stage-2 (`P128`) AIR constraints, LogUp-GKR leaves,
//! TableSumcheck (17 rounds, deg<=12), 26-var EvalSumcheck, 3-poly WHIR batching,
//! streaming wire format, and instrumented verifier (`docs/PROTOCOL.md`).

use std::time::Instant;

use rayon::prelude::*;

use p128_whir::field::P128;
use p128_whir::sponge::{KeccakTraceEvent, SpongeTranscript};
use p128_whir::whir::{
    Aux4Commit, FixedWhir4Vk, Main4Commit, WhirBatch3Proof, WhirConfig, commit_aux4, commit_main4,
    prove_whir3_sponge_merkle4_with_commits, verify_whir3_sponge_merkle4,
};

use crate::clmul_tables::{
    BuiltStage2Witness, KECCAK_IO_CHUNKS, KeccakChunkSlot, build_aux_poly, build_keccak_slot_map,
    build_stage2_witness,
};
use crate::keccak_gkr::{
    INST_VARS, KECCAK_SEGMENTS, KeccakGkrOutput, KeccakGkrProof, N_PERMS, PERM_VARS, Z_VARS,
    prove_keccak_gkr, verify_keccak_gkr,
};
use crate::layout::{
    AUX_LEN, AUX_VARS, BUS1_TAG_F64_MUL, BUS1_TAG_F64_SQ, BUS1_TAG_F192_MUL, BUS1_TAG_F192_MUL_EK,
    BUS1_TAG_F192_SQ, BUS1_TAG_PUB_IO, BUS1_TAG_SHIFT64, BUS1_TAG_U64_OP, BUS1_TAG_XOR64,
    FIXED_OFF_CLMUL8, FIXED_OFF_RED_STEP, FIXED_OFF_RED_TOP, FIXED_OFF_ROM, FIXED_OFF_SHIFT,
    FIXED_OFF_SQ, FIXED_OFF_XOR8, FIXED_VARS, LOGUP_DEPTH, LOGUP_LEAVES, MAIN_LEN, MAIN_VARS,
    MAX_TABLE_TAU, SEP_BUS1, SEP_CLMUL8, SEP_CLMUL64, SEP_F64_REDUCE, SEP_FIXED_SQ,
    SEP_KECCAK_IO, SEP_KECCAK_U16, SEP_MEM, SEP_MEM_OP, SEP_RED_STEP, SEP_RED_TOP, SEP_ROM,
    SEP_SHIFT_CONST, SEP_XOR8, TABLE_SUMCHECK_MAX_DEG, TableId, U64_OP_ADD, U64_OP_ASSERT_LE,
    U64_OP_CMPLT, U64_OP_RANGE, U64_OP_SUB, VmS2Layout, f192_to_be32_hex,
};
use crate::logup_gkr::{LogUpGkrProof, prove_logup_gkr, verify_logup_gkr};
use crate::microvm::{MicroExecution, MicroProgram};
use crate::sumcheck_util::{eq_const_lsb, eq_eval, eval_eq_lsb, verify_sumcheck_step};

pub const TABLE_SUMCHECK_STEP_DEG: usize = TABLE_SUMCHECK_MAX_DEG + 1; // 13 (`eq * deg_12`)

// State columns in `MicroVm` (`21` columns): `pc, halted, r0..r5, e0..e3 (12), ts`.
const VM_STATE_COLS: [usize; 21] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 40,
];
const VM_N_CUR_COLS: usize = 44;
const VM_N_NEXT_COLS: usize = VM_STATE_COLS.len(); // 21
const VM_N_SC_COLS: usize = VM_N_CUR_COLS + VM_N_NEXT_COLS; // 65

// Constrained columns per constrained table (omits cols only used in LogUp):
const KEC_CONSTR_COLS: [usize; 9] = [4, 5, 6, 7, 8, 9, 10, 11, 42];
const MEMLOG_CONSTR_COLS_13: [usize; 13] = [0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
const U64OP_CONSTR_COLS: [usize; 19] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
];
const SHIFT64_CONSTR_COLS_48: [usize; 48] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 51, 52, 53, 54, 55, 56, 57,
];

pub const STAGE2_LOGUP_GRIND_BITS: usize = 20;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stage2Proof {
    pub root_main: [u8; 32],
    pub keccak_gkr: KeccakGkrProof,
    pub logup_nonce: u64,
    pub root_aux: [u8; 32],
    pub logup_gkr: LogUpGkrProof,
    pub table_sc_polys: Vec<[P128; TABLE_SUMCHECK_STEP_DEG]>, // 17 * 13 scalars
    pub table_col_evals: Vec<P128>,
    pub eval_sc_polys: Vec<[P128; 2]>, // 26 * 2 scalars
    pub eval_claims: [P128; 3],
    pub whir: WhirBatch3Proof,
}

#[derive(Clone, Debug, Default)]
pub struct Stage2Timings {
    pub witness_secs: f64,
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
pub struct Stage2VerifyResult {
    pub verify_secs: f64,
    pub proof_bytes: usize,
    pub keccak_trace: Vec<KeccakTraceEvent>,
}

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

impl Stage2Proof {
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
        let mut out = Vec::with_capacity(140_000);
        self.encode_into(&mut out);
        out
    }

    pub fn decode_from(
        config: &WhirConfig,
        layout: &VmS2Layout,
        data: &[u8],
    ) -> Result<(Self, usize), &'static str> {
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

        let n_col_evals = expected_table_col_evals_len(layout);
        let mut table_col_evals = Vec::with_capacity(n_col_evals);
        for _ in 0..n_col_evals {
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

    pub fn wire_sections(&self) -> (Vec<crate::layout::ProofSectionSpan>, usize) {
        use crate::layout::ProofSectionSpan;
        let mut buf = Vec::with_capacity(140_000);
        let mut spans = Vec::with_capacity(9);
        let mut push_span = |name: &'static str, start: usize, end: usize| {
            spans.push(ProofSectionSpan {
                name,
                offset: start,
                bytes: end - start,
            });
        };

        let s0 = buf.len();
        buf.extend_from_slice(&self.root_main);
        push_span("root_main", s0, buf.len());

        let s1 = buf.len();
        self.keccak_gkr.encode_into(&mut buf);
        push_span("keccak_gkr", s1, buf.len());

        let sn = buf.len();
        buf.extend_from_slice(&self.logup_nonce.to_le_bytes());
        push_span("logup_nonce", sn, buf.len());

        let s2 = buf.len();
        buf.extend_from_slice(&self.root_aux);
        push_span("root_aux", s2, buf.len());

        let s3 = buf.len();
        self.logup_gkr.encode_into(&mut buf);
        push_span("logup_gkr", s3, buf.len());

        let s4 = buf.len();
        for p in &self.table_sc_polys {
            for &s in p {
                buf.extend_from_slice(&s.to_be16());
            }
        }
        push_span("table_sc_polys", s4, buf.len());

        let s5 = buf.len();
        for &s in &self.table_col_evals {
            buf.extend_from_slice(&s.to_be16());
        }
        push_span("table_col_evals", s5, buf.len());

        let s6 = buf.len();
        for p in &self.eval_sc_polys {
            for &s in p {
                buf.extend_from_slice(&s.to_be16());
            }
        }
        push_span("eval_sc_polys", s6, buf.len());

        let s7 = buf.len();
        for &s in &self.eval_claims {
            buf.extend_from_slice(&s.to_be16());
        }
        push_span("eval_claims", s7, buf.len());

        let s8 = buf.len();
        self.whir.encode_body_into(&mut buf);
        push_span("whir_body", s8, buf.len());

        (spans, buf.len())
    }
}

pub fn build_sol_stage2_extra(
    layout: &VmS2Layout,
    proof: Option<&Stage2Proof>,
) -> crate::layout::SolStage2Extra {
    use crate::layout::{AuxKeccakIpMeta, ConstrainedTableCols, SolStage2Extra};
    let constrained_cols = vec![
        ConstrainedTableCols {
            table_name: "T_S1_MICROVM",
            constrained_cur_cols: (0..VM_N_CUR_COLS).collect(),
            constrained_next_cols: VM_STATE_COLS.to_vec(),
        },
        ConstrainedTableCols {
            table_name: "T_KECCAK_S2",
            constrained_cur_cols: KEC_CONSTR_COLS.to_vec(),
            constrained_next_cols: vec![],
        },
        ConstrainedTableCols {
            table_name: "T_MEM_LOG",
            constrained_cur_cols: MEMLOG_CONSTR_COLS_13.to_vec(),
            constrained_next_cols: vec![],
        },
        ConstrainedTableCols {
            table_name: "T_U64_OP",
            constrained_cur_cols: U64OP_CONSTR_COLS.to_vec(),
            constrained_next_cols: vec![],
        },
        ConstrainedTableCols {
            table_name: "T_SHIFT64",
            constrained_cur_cols: SHIFT64_CONSTR_COLS_48.to_vec(),
            constrained_next_cols: vec![],
        },
        ConstrainedTableCols {
            table_name: "T_PUB_IO_MULT",
            constrained_cur_cols: vec![0],
            constrained_next_cols: vec![],
        },
        ConstrainedTableCols {
            table_name: "T_F192_SQ",
            constrained_cur_cols: vec![0],
            constrained_next_cols: vec![],
        },
        ConstrainedTableCols {
            table_name: "T_F64_MUL",
            constrained_cur_cols: vec![0],
            constrained_next_cols: vec![],
        },
    ];
    let (wire_sections, total_proof_bytes) = proof
        .map(|p| p.wire_sections())
        .unwrap_or_else(|| (Vec::new(), 0));
    SolStage2Extra {
        table_sc_rounds: MAX_TABLE_TAU,
        table_sc_step_deg: TABLE_SUMCHECK_STEP_DEG,
        table_col_evals_len: expected_table_col_evals_len(layout),
        eval_sc_rounds: MAIN_VARS,
        eval_sc_init_zero_claims: 22,
        microvm_state_cols: VM_STATE_COLS.to_vec(),
        constrained_cols,
        aux_keccak_ip: AuxKeccakIpMeta {
            aux_vars: AUX_VARS,
            ip_vars: 16,
            m_out_offset: 0,
            m_in_offset: 65_536,
            aux_keccak_u16_leaf_offset: layout.aux_keccak_u16_leaf_offset,
            aux_keccak_u16_tau: layout.aux_keccak_u16_tau,
            keccak_perm_vars: PERM_VARS,
            keccak_inst_vars: INST_VARS,
            keccak_z_vars: Z_VARS,
        },
        wire_sections,
        total_proof_bytes,
    }
}

#[inline]
pub fn pub_io_u64s(expected_s1_vk: &[u8; 32], pub_in: [[u64; 3]; 2]) -> [u64; 16] {
    let mut out = [0u64; 16];
    for i in 0..4 {
        out[i] = u64::from_le_bytes(expected_s1_vk[8 * i..8 * (i + 1)].try_into().unwrap());
    }
    out[4] = pub_in[0][0];
    out[5] = pub_in[0][1];
    out[6] = pub_in[0][2];
    out[7] = pub_in[1][0];
    out[8] = pub_in[1][1];
    out[9] = pub_in[1][2];
    out
}

#[inline]
pub fn f192_to_be32_bytes(w: [u64; 3]) -> [u8; 32] {
    let mut b = [0u8; 32];
    b[8..16].copy_from_slice(&w[2].to_be_bytes());
    b[16..24].copy_from_slice(&w[1].to_be_bytes());
    b[24..32].copy_from_slice(&w[0].to_be_bytes());
    b
}

#[inline]
pub fn eq_const_prefix_lsb(r_hi: &[P128], hi_bits: usize) -> P128 {
    eq_const_lsb(r_hi, hi_bits)
}

/// Evaluate `sum_{r=0..2^tau - 2} eq(r_sc, r) * eq(r_eval, r + 1)` in `O(tau)` operations.
pub fn eval_shifted_eq(r_sc: &[P128], r_eval: &[P128]) -> P128 {
    let tau = r_sc.len();
    assert_eq!(tau, r_eval.len());
    if tau == 0 {
        return P128::ZERO;
    }
    let mut suffix = vec![P128::ONE; tau + 1];
    for j in (0..tau).rev() {
        let eqj = r_sc[j] * r_eval[j] + (P128::ONE - r_sc[j]) * (P128::ONE - r_eval[j]);
        suffix[j] = suffix[j + 1] * eqj;
    }
    let mut prefix = P128::ONE;
    let mut acc = P128::ZERO;
    for k in 0..tau {
        let term = prefix * (P128::ONE - r_sc[k]) * r_eval[k] * suffix[k + 1];
        acc += term;
        prefix *= r_sc[k] * (P128::ONE - r_eval[k]);
    }
    acc
}

// ============================================================================
// Lagrange & Table Constraint Evaluators
// ============================================================================

#[inline]
fn sub_one_hot(sb: &[P128; 3]) -> [P128; 8] {
    let z0 = P128::ONE - sb[0];
    let z1 = P128::ONE - sb[1];
    let z2 = P128::ONE - sb[2];
    let s01_00 = z0 * z1;
    let s01_10 = sb[0] * z1;
    let s01_01 = z0 * sb[1];
    let s01_11 = sb[0] * sb[1];
    [
        s01_00 * z2,
        s01_10 * z2,
        s01_01 * z2,
        s01_11 * z2,
        s01_00 * sb[2],
        s01_10 * sb[2],
        s01_01 * sb[2],
        s01_11 * sb[2],
    ]
}

const fn compute_inv_den_7() -> [P128; 7] {
    let mut out = [P128::ONE; 7];
    let mut j = 0usize;
    while j < 7 {
        let mut prod = P128::ONE;
        let mut k = 0usize;
        while k < 7 {
            if k != j {
                let d = P128::from_u64(j as u64).sub_p128(P128::from_u64(k as u64));
                prod = prod.mul_p128(d);
            }
            k += 1;
        }
        out[j] = prod.inv();
        j += 1;
    }
    out
}

const INV_DEN_7: [P128; 7] = compute_inv_den_7();

#[inline]
fn lagrange_r_reg(idx: P128) -> [P128; 6] {
    // Basis over `{0..=6}`, returning `L_0..L_5` (at `idx = 6 = R_ZERO`, all are `0`).
    let mut d = [P128::ZERO; 7];
    for k in 0..7 {
        d[k] = idx - P128::from_u64(k as u64);
    }
    let mut pref = [P128::ONE; 8];
    for k in 0..7 {
        pref[k + 1] = pref[k] * d[k];
    }
    let mut suff = [P128::ONE; 8];
    for k in (0..7).rev() {
        suff[k] = suff[k + 1] * d[k];
    }
    let mut out = [P128::ZERO; 6];
    for j in 0..6 {
        out[j] = pref[j] * suff[j + 1] * INV_DEN_7[j];
    }
    out
}

const INV_6_P128: P128 = P128::from_u64(6).inv();
const INV_2_P128: P128 = P128::from_u64(2).inv();

#[inline]
fn lagrange_e_reg(idx: P128) -> [P128; 4] {
    // Basis over `{0, 1, 2, 3}` (degree 3)
    let d0 = idx;
    let d1 = idx - P128::ONE;
    let d2 = idx - P128::TWO;
    let d3 = idx - P128::from_u64(3);
    let d23 = d2 * d3;
    let d01 = d0 * d1;
    let neg_inv6 = P128::ZERO - INV_6_P128;
    [
        d1 * d23 * neg_inv6,
        d0 * d23 * INV_2_P128,
        d01 * d3 * (P128::ZERO - INV_2_P128),
        d01 * d2 * INV_6_P128,
    ]
}

#[inline]
fn lagrange_lane3(idx: P128) -> [P128; 3] {
    let d0 = idx;
    let d1 = idx - P128::ONE;
    let d2 = idx - P128::TWO;
    [
        d1 * d2 * INV_2_P128,
        d0 * d2 * (P128::ZERO - P128::ONE),
        d0 * d1 * INV_2_P128,
    ]
}

#[inline]
fn dot6(w: &[P128; 6], v: &[P128; 6]) -> P128 {
    w[0] * v[0] + w[1] * v[1] + w[2] * v[2] + w[3] * v[3] + w[4] * v[4] + w[5] * v[5]
}

#[inline]
fn dot4(w: &[P128; 4], v: &[P128; 4]) -> P128 {
    w[0] * v[0] + w[1] * v[1] + w[2] * v[2] + w[3] * v[3]
}

// Bus1 tags indexed by `(g - 2) * 8 + s` for `g in 2..=4, s in 0..8`.
const BUS1_TAGS_3X8: [u64; 24] = [
    // grp 2 (16..24): AddImm, IntAdd, IntSub, BranchLt, F64Sq, ReadProofU64, KeccakPermStep, SplitBits
    BUS1_TAG_U64_OP,
    BUS1_TAG_U64_OP,
    BUS1_TAG_U64_OP,
    BUS1_TAG_U64_OP,
    BUS1_TAG_F64_SQ,
    BUS1_TAG_U64_OP,
    BUS1_TAG_U64_OP,
    BUS1_TAG_SHIFT64,
    // grp 3 (24..32): PackShift, PubInRead, Xor64, F192AddOne, F192Mul, F192MulEk, F192Sq, F64Mul
    BUS1_TAG_SHIFT64,
    BUS1_TAG_PUB_IO,
    BUS1_TAG_XOR64,
    BUS1_TAG_XOR64,
    BUS1_TAG_F192_MUL,
    BUS1_TAG_F192_MUL_EK,
    BUS1_TAG_F192_SQ,
    BUS1_TAG_F64_MUL,
    // grp 4 (32..40): LoadE, StoreE, LoadR, StoreR, KeccakIoE, F192Add, ReadProofE, unused
    0,
    0,
    0,
    0,
    0,
    BUS1_TAG_XOR64,
    BUS1_TAG_U64_OP,
    0,
];

/// Evaluate ALL constraints of one `MicroVm` row (`65` cols = `44 cur + 21 next`),
/// returning `sum_c alpha_c * C_c` where `alpha_c` powers start from `alpha`.
#[inline]
fn eval_microvm_row(v: &[P128], alpha_pows: &[P128]) -> P128 {
    debug_assert_eq!(v.len(), VM_N_SC_COLS);
    let mut acc = P128::ZERO;
    let mut ai = 0usize;
    macro_rules! push_c {
        ($expr:expr) => {{
            acc += alpha_pows[ai] * ($expr);
            ai += 1;
        }};
    }

    let pc = v[0];
    let halted = v[1];
    let r = [v[2], v[3], v[4], v[5], v[6], v[7]];
    let e = [
        [v[8], v[9], v[10]],
        [v[11], v[12], v[13]],
        [v[14], v[15], v[16]],
        [v[17], v[18], v[19]],
    ];
    let grp_oh = [v[20], v[21], v[22], v[23]];
    let sb = [v[24], v[25], v[26]];
    let a0 = v[27];
    let a1 = v[28];
    let a2 = v[29];
    let imm = v[30];
    let in_a = [v[31], v[32], v[33]];
    let in_b = [v[34], v[35], v[36]];
    let out = [v[37], v[38], v[39]];
    let ts = v[40];
    let bus1_tag = v[41];
    let is_mem = v[42];
    let is_kec_io = v[43];

    let pc_next = v[44];
    let halted_next = v[45];
    let r_next = [v[46], v[47], v[48], v[49], v[50], v[51]];
    let e_next = [
        [v[52], v[53], v[54]],
        [v[55], v[56], v[57]],
        [v[58], v[59], v[60]],
        [v[61], v[62], v[63]],
    ];
    let ts_next = v[64];

    let grp4 = P128::ONE - halted - grp_oh[0] - grp_oh[1] - grp_oh[2] - grp_oh[3];
    let sub = sub_one_hot(&sb);

    // 1. Booleanity + forbidden ops (13=Fail, 14, 15, 39)
    push_c!(halted * (P128::ONE - halted));
    for g in 0..4 {
        push_c!(grp_oh[g] * (P128::ONE - grp_oh[g]));
    }
    push_c!(grp4 * (P128::ONE - grp4));
    for b in 0..3 {
        push_c!(sb[b] * (P128::ONE - sb[b]));
    }
    push_c!(grp_oh[1] * sub[5]); // Fail (13)
    push_c!(grp_oh[1] * sb[1] * sb[2]); // unused 14, 15
    push_c!(grp4 * sub[7]); // unused 39

    // 2. Bus flags & bus1_tag
    let g4_mem_sub = sub[0] + sub[1] + sub[2] + sub[3] + sub[4];
    push_c!(is_mem - grp4 * g4_mem_sub);
    push_c!(is_kec_io - grp4 * sub[4]);
    let mut exp_tag = P128::ZERO;
    for g in 0..3 {
        let gv = if g < 2 { grp_oh[g + 2] } else { grp4 };
        let mut s_acc = P128::ZERO;
        for s in 0..8 {
            let t = BUS1_TAGS_3X8[g * 8 + s];
            if t != 0 {
                s_acc += P128::from_u64(t) * sub[s];
            }
        }
        exp_tag += gv * s_acc;
    }
    push_c!(bus1_tag - exp_tag);

    // 3. Opcode selectors
    let s0 = grp_oh[0];
    let s1 = grp_oh[1];
    let s2 = grp_oh[2];
    let s3 = grp_oh[3];
    let s4 = grp4;
    let op_0 = s0 * sub[0]; // SetImmR
    let op_1 = s0 * sub[1]; // SetImmEK
    let op_2 = s0 * sub[2]; // MovE
    let op_3 = s0 * sub[3]; // MovER
    let op_4 = s0 * sub[4]; // MovRE
    let op_5 = s0 * sub[5]; // InsertLaneE
    let op_6 = s0 * sub[6]; // AssertEqR
    let op_7 = s0 * sub[7]; // AssertEqE

    let op_8 = s1 * sub[0]; // BranchEqR
    let op_9 = s1 * sub[1]; // BranchEqE
    let op_10 = s1 * sub[2]; // Call
    let op_11 = s1 * sub[3]; // Ret
    let op_12 = s1 * sub[4]; // HaltOk

    let op_16 = s2 * sub[0]; // AddImmR
    let op_17 = s2 * sub[1]; // IntAddR
    let op_18 = s2 * sub[2]; // IntSubR
    let op_19 = s2 * sub[3]; // BranchLtR
    let op_20 = s2 * sub[4]; // F64SqR
    let op_21 = s2 * sub[5]; // ReadProofU64
    let op_22 = s2 * sub[6]; // KeccakPermStep
    let op_23 = s2 * sub[7]; // SplitBitsR

    let op_24 = s3 * sub[0]; // PackShiftR
    let op_25 = s3 * sub[1]; // PubInReadR
    let op_26 = s3 * sub[2]; // Xor64R
    let op_27 = s3 * sub[3]; // F192AddOne
    let op_28 = s3 * sub[4]; // F192Mul
    let op_29 = s3 * sub[5]; // F192MulEK
    let op_30 = s3 * sub[6]; // F192Sq
    let op_31 = s3 * sub[7]; // F64MulR

    let op_32 = s4 * sub[0]; // LoadE
    let op_33 = s4 * sub[1]; // StoreE
    let op_34 = s4 * sub[2]; // LoadR
    let op_35 = s4 * sub[3]; // StoreR
    let op_36 = s4 * sub[4]; // KeccakIoE
    let op_37 = s4 * sub[5]; // F192Add
    let op_38 = s4 * sub[6]; // ReadProofE

    // 4. Halt, ts, pc transitions
    let active_not_halt = P128::ONE - halted - op_12;
    push_c!(halted * (halted_next - P128::ONE));
    push_c!((P128::ONE - halted) * (halted_next - op_12));
    push_c!(active_not_halt * (ts_next - ts - P128::ONE));

    let pc_p1 = pc + P128::ONE;
    let br_sel = op_8 + op_9 + op_19;
    let pc_delta_br = br_sel * (out[0] * (imm - pc_p1));
    let pc_delta_call = op_10 * (imm - pc_p1);
    let pc_delta_ret = op_11 * (r[3] - pc_p1);
    push_c!(active_not_halt * (pc_next - pc_p1) - pc_delta_br - pc_delta_call - pc_delta_ret);

    // 5. Register read routing
    let la0 = lagrange_r_reg(a0);
    let la1 = lagrange_r_reg(a1);
    let la2 = lagrange_r_reg(a2);
    let ea0 = lagrange_e_reg(a0);
    let ea1 = lagrange_e_reg(a1);
    let ea2 = lagrange_e_reg(a2);

    let r_a0 = dot6(&la0, &r);
    let r_a1 = dot6(&la1, &r);
    let r_a2 = dot6(&la2, &r);
    let mut e_a0 = [P128::ZERO; 3];
    let mut e_a1 = [P128::ZERO; 3];
    let mut e_a2 = [P128::ZERO; 3];
    for l in 0..3 {
        let el = [e[0][l], e[1][l], e[2][l], e[3][l]];
        e_a0[l] = dot4(&ea0, &el);
        e_a1[l] = dot4(&ea1, &el);
        e_a2[l] = dot4(&ea2, &el);
    }

    let sel_ina0_ra1 =
        op_3 + op_6 + op_8 + op_16 + op_17 + op_18 + op_19 + op_20 + op_23 + op_24 + op_26 + op_31;
    push_c!(sel_ina0_ra1 * (in_a[0] - r_a1));
    push_c!(op_22 * (in_a[0] - r_a0));

    let sel_inb0_ra2 = op_6 + op_8 + op_17 + op_18 + op_19 + op_24 + op_26 + op_31 + op_29;
    push_c!(sel_inb0_ra2 * (in_b[0] - r_a2));

    let sel_ina_ea1 = op_2 + op_4 + op_7 + op_9 + op_28 + op_29 + op_30 + op_37;
    push_c!(op_27 * (in_a[0] - e_a1[0]));
    for l in 0..3 {
        push_c!(sel_ina_ea1 * (in_a[l] - e_a1[l]));
        push_c!(op_5 * (in_a[l] - e_a0[l]));
    }
    push_c!(op_5 * (in_b[0] - r_a1));

    let sel_inb_ea2 = op_7 + op_9 + op_28 + op_37;
    for l in 0..3 {
        push_c!(sel_inb_ea2 * (in_b[l] - e_a2[l]));
    }

    // 6. Per-op internal checks
    push_c!((op_0 + op_1) * (out[0] - imm));
    push_c!(op_2 * (out[0] - in_a[0]));
    push_c!(op_2 * (out[1] - in_a[1]));
    push_c!(op_2 * (out[2] - in_a[2]));
    push_c!(op_3 * (out[0] - in_a[0]));

    let lane_a2 = lagrange_lane3(a2);
    let a2_lt3 = a2 * (a2 - P128::ONE) * (a2 - P128::TWO);
    push_c!((op_4 + op_5) * a2_lt3);
    push_c!(op_4 * (out[0] - (lane_a2[0] * in_a[0] + lane_a2[1] * in_a[1] + lane_a2[2] * in_a[2])));
    for l in 0..3 {
        push_c!(op_5 * (out[l] - (lane_a2[l] * in_b[0] + (P128::ONE - lane_a2[l]) * in_a[l])));
    }

    push_c!(op_6 * (in_a[0] - in_b[0]));
    for l in 0..3 {
        push_c!(op_7 * (in_a[l] - in_b[l]));
    }

    // BranchEqR (8) & BranchEqE (9)
    let br_t = out[0];
    push_c!((op_8 + op_9 + op_19) * br_t * (br_t - P128::ONE));
    push_c!((op_8 + op_9) * br_t * (in_a[0] - in_b[0]));
    push_c!(op_9 * br_t * (in_a[1] - in_b[1]));
    push_c!(op_9 * br_t * (in_a[2] - in_b[2]));
    push_c!(op_8 * (P128::ONE - br_t) * ((in_a[0] - in_b[0]) * out[1] - P128::ONE));
    push_c!(
        op_9 * (P128::ONE - br_t)
            * ((in_a[0] - in_b[0]) * out[1] - P128::ONE)
            * ((in_a[1] - in_b[1]) * out[2] - P128::ONE)
            * ((in_a[2] - in_b[2]) * out[2] - P128::ONE)
    );

    // U64_OP kind in in_a[2]
    push_c!((op_16 + op_17) * (in_a[2] - P128::from_u64(U64_OP_ADD)));
    push_c!(op_18 * (in_a[2] - P128::from_u64(U64_OP_SUB)));
    push_c!(op_19 * (in_a[2] - P128::from_u64(U64_OP_CMPLT)));
    push_c!((op_21 + op_38) * (in_a[2] - P128::from_u64(U64_OP_RANGE)));
    push_c!(op_22 * (in_a[2] - P128::from_u64(U64_OP_ASSERT_LE)));
    push_c!(op_22 * (in_b[0] - P128::from_u64((N_PERMS - 1) as u64)));
    push_c!(op_22 * out[0]);

    // SplitBitsR (23) & PackShiftR (24)
    push_c!(op_23 * in_a[2]);
    push_c!(op_23 * in_b[0] * (in_b[0] - P128::ONE));
    push_c!(op_23 * in_b[0] * (a0 - a2));
    push_c!(op_23 * (P128::ONE - in_b[0]) * ((a0 - a2) * in_b[1] - P128::ONE));
    push_c!(op_24 * (in_a[2] - P128::ONE));

    // F192AddOne (27)
    push_c!(op_27 * (in_b[0] - P128::ONE));

    // Zeroing unused in_a / in_b / out slots for bus ops
    let z_ina0 = op_21 + op_25 + op_38;
    let z_ina1 = op_16 + op_17 + op_18 + op_19 + op_20 + op_21 + op_22 + op_23 + op_24 + op_25 + op_26 + op_27 + op_31 + op_38;
    let z_ina2 = op_20 + op_25 + op_26 + op_27 + op_31;
    let z_inb0 = op_16 + op_20 + op_21 + op_25 + op_30 + op_32 + op_33 + op_34 + op_35 + op_38;
    let z_inb1 = op_16 + op_17 + op_18 + op_19 + op_20 + op_21 + op_22 + op_24 + op_25 + op_26 + op_27 + op_29 + op_30 + op_31 + op_32 + op_33 + op_34 + op_35 + op_38;
    let z_inb2 = z_inb1 + op_23;
    let z_out1 = op_1 + op_3 + op_16 + op_17 + op_18 + op_19 + op_20 + op_21 + op_22 + op_24 + op_25 + op_26 + op_27 + op_31 + op_35;
    let z_out2 = z_out1 + op_23;
    push_c!(z_ina0 * in_a[0]);
    push_c!(z_ina1 * in_a[1]);
    push_c!(z_ina2 * in_a[2]);
    push_c!(z_inb0 * in_b[0]);
    push_c!(z_inb1 * in_b[1]);
    push_c!(z_inb2 * in_b[2]);
    push_c!(z_out1 * out[1]);
    push_c!(z_out2 * out[2]);

    // Memory ops: 32 (LoadE), 33 (StoreE), 34 (LoadR), 35 (StoreR), 36 (KeccakIoE)
    let op_ls = op_32 + op_33 + op_34 + op_35;
    push_c!((op_32 + op_34) * in_a[0]);
    push_c!((op_33 + op_35) * (in_a[0] - P128::ONE));
    push_c!(op_ls * (in_a[2] - r_a1));
    push_c!(op_ls * (in_a[1] - in_a[2] - imm));
    for l in 0..3 {
        push_c!(op_33 * (out[l] - e_a0[l]));
    }
    push_c!(op_35 * (out[0] - r_a0));

    // KeccakIoE (36): is_out=a0 in {0,1}, perm=R[a1], addr=R[a2]+in_b[1]+256*in_b[2]
    push_c!(op_36 * a0 * (P128::ONE - a0));
    push_c!(op_36 * (in_a[0] - a0));
    push_c!(op_36 * (in_b[0] - r_a1));
    push_c!(op_36 * (in_a[1] - r_a2 - in_b[1] - P128::from_u64(256) * in_b[2]));

    // 7. R & E register transitions
    let write_r0_en =
        op_0 + op_4 + op_16 + op_17 + op_18 + op_20 + op_21 + op_24 + op_25 + op_26 + op_31 + op_34;
    let one_m_same = P128::ONE - in_b[0];
    for j in 0..6 {
        let mut lhs = active_not_halt * (r_next[j] - r[j]);
        lhs -= write_r0_en * la0[j] * (out[0] - r[j]);
        lhs -= op_23 * (la2[j] * (out[1] - r[j]) + one_m_same * la0[j] * (out[0] - r[j]));
        lhs -= op_22 * la0[j];
        if j == 3 {
            lhs -= op_10 * (pc_p1 - r[3]);
        }
        push_c!(lhs);
    }

    let write_e_12 = op_1 + op_2 + op_3 + op_5 + op_28 + op_29 + op_30 + op_32 + op_37 + op_38;
    let write_e_0 = write_e_12 + op_27;
    for k in 0..4 {
        push_c!(active_not_halt * (e_next[k][0] - e[k][0]) - write_e_0 * ea0[k] * (out[0] - e[k][0]));
        for l in 1..3 {
            push_c!(
                active_not_halt * (e_next[k][l] - e[k][l])
                    - write_e_12 * ea0[k] * (out[l] - e[k][l])
                    - op_27 * ea0[k] * (e_a1[l] - e[k][l])
            );
        }
    }

    debug_assert_eq!(ai, alpha_pows.len(), "MicroVm ai mismatch");
    acc
}

#[inline]
fn eval_keccak_s2_row(v: &[P128], r_idx: usize, is_io_sub: P128, is_last_grp: P128, alpha_pows: &[P128]) -> P128 {
    let _ = r_idx;
    let io_act = v[8]; // KEC_CONSTR_COLS[8] == col 42
    let mut acc = alpha_pows[0] * (io_act * (io_act - P128::ONE));
    acc += alpha_pows[1] * ((P128::ONE - is_io_sub) * io_act);
    for c in 0..8 {
        acc += alpha_pows[2 + c] * (is_last_grp * v[c]);
    }
    acc
}

#[inline]
fn eval_mem_log_row(v: &[P128], alpha_pows: &[P128]) -> P128 {
    // MEMLOG_CONSTR_COLS_13 = [0:act, 1:is_w, 2:prev_ts, 3:ts, 4..7:prev_v, 7..10:new_v, 10:b0, 11:b1, 12:b2]
    let act = v[0];
    let is_w = v[1];
    let prev_ts = v[2];
    let ts = v[3];
    let b0 = v[10];
    let b1 = v[11];
    let b2 = v[12];
    let mut acc = alpha_pows[0] * (act * (act - P128::ONE));
    acc += alpha_pows[1] * (is_w * (is_w - P128::ONE));
    acc += alpha_pows[2] * ((P128::ONE - act) * is_w);
    let one_m_w = P128::ONE - is_w;
    for l in 0..3 {
        acc += alpha_pows[3 + l] * (one_m_w * (v[7 + l] - v[4 + l]));
    }
    let diff = ts - prev_ts - P128::ONE - b0 - P128::from_u64(256) * b1 - P128::from_u64(65536) * b2;
    acc += alpha_pows[6] * (act * diff);
    acc
}

#[inline]
fn eval_u64_op_row(v: &[P128], alpha_pows: &[P128]) -> P128 {
    // [0:act, 1:range, 2:add, 3:sub, 4:cmplt, 5:lhs, 6:rhs, 7:imm, 8:res, 9:taken, 10:carry, 11..19:cb[0..8]]
    let act = v[0];
    let is_range = v[1];
    let is_add = v[2];
    let is_sub = v[3];
    let is_cmplt = v[4];
    let is_ale = act - is_range - is_add - is_sub - is_cmplt;
    let lhs = v[5];
    let rhs = v[6];
    let imm = v[7];
    let res = v[8];
    let taken = v[9];
    let carry = v[10];

    let mut diff_val = P128::ZERO;
    let mut base = P128::ONE;
    let p256 = P128::from_u64(256);
    for k in 0..8 {
        diff_val += base * v[11 + k];
        base *= p256;
    }

    let mut acc = alpha_pows[0] * (act * (act - P128::ONE));
    acc += alpha_pows[1] * (is_add * (is_add - P128::ONE));
    acc += alpha_pows[2] * (is_sub * (is_sub - P128::ONE));
    acc += alpha_pows[3] * (is_cmplt * (is_cmplt - P128::ONE));
    acc += alpha_pows[4] * (is_ale * (is_ale - P128::ONE));
    acc += alpha_pows[5] * (is_range * (is_range - P128::ONE));
    acc += alpha_pows[6] * (taken * (taken - P128::ONE));
    acc += alpha_pows[7] * (carry * (carry - P128::ONE));
    acc += alpha_pows[8] * ((P128::ONE - is_cmplt) * taken);
    acc += alpha_pows[9] * ((P128::ONE - is_add) * carry);
    let two64 = P128::from_u128(1u128 << 64);
    acc += alpha_pows[10] * (is_add * (lhs + rhs + imm - res - two64 * carry));
    acc += alpha_pows[11] * (is_sub * (lhs - rhs - imm - res));
    acc += alpha_pows[12] * ((is_range + is_add + is_sub) * (res - diff_val));
    acc += alpha_pows[13] * (is_cmplt * (taken * (rhs - P128::ONE - lhs) + (P128::ONE - taken) * (lhs - rhs) - diff_val));
    acc += alpha_pows[14] * (is_ale * (rhs - lhs - diff_val));
    acc += alpha_pows[15] * ((is_cmplt + is_ale) * res);
    acc
}

#[inline]
fn eval_shift64_row(v: &[P128], alpha_pows: &[P128]) -> P128 {
    // SHIFT64_CONSTR_COLS_48:
    // 0:act, 1:s, 2:pow2_s, 3:b_lo, 4:b_hi, 5:lo_mask, 6:hi_mask, 7..15:lob, 15..23:hib,
    // 23..31:qb_oh, 31..39:qh_oh, 39:lo_edge, 40:hi_edge, 41:full, 42:is_pack, 43:vm_ina0, 44:vm_inb0, 45:vm_inb1, 46:vm_out0, 47:vm_out1
    let mut acc = P128::ZERO;
    let mut ai = 0usize;
    macro_rules! push_c {
        ($expr:expr) => {{
            acc += alpha_pows[ai] * ($expr);
            ai += 1;
        }};
    }

    let act = v[0];
    let pow2_s = v[2];
    let lo_mask = v[5];
    let hi_mask = v[6];
    let lo_edge = v[39];
    let hi_edge = v[40];
    let full = v[41];
    let is_pack = v[42];
    let vm_ina0 = v[43];
    let vm_inb0 = v[44];
    let vm_inb1 = v[45];
    let vm_out0 = v[46];
    let vm_out1 = v[47];

    push_c!(act * (act - P128::ONE));
    push_c!(is_pack * (is_pack - P128::ONE));

    let mut sum_qb = P128::ZERO;
    let mut sum_qh = P128::ZERO;
    let mut mask_qb = P128::ZERO;
    let mut mask_qh = P128::ZERO;
    let mut edge_lo_exp = P128::ZERO;
    let mut edge_hi_exp = P128::ZERO;
    let mut p2 = P128::ONE;
    for k in 0..8 {
        let qb = v[23 + k];
        let qh = v[31 + k];
        push_c!(qb * (qb - P128::ONE));
        push_c!(qh * (qh - P128::ONE));
        sum_qb += qb;
        sum_qh += qh;
        mask_qb += p2 * qb;
        mask_qh += p2 * qh;
        edge_lo_exp += qb * v[7 + k];
        edge_hi_exp += qh * v[15 + k];
        p2 *= P128::TWO;
        for m in (k + 1)..8 {
            push_c!(qb * v[7 + m]);
            push_c!(qh * v[15 + m]);
        }
    }
    push_c!(sum_qb - act);
    push_c!(sum_qh - act);
    push_c!(mask_qb - lo_mask);
    push_c!(mask_qh - hi_mask);
    push_c!(lo_edge - edge_lo_exp);
    push_c!(hi_edge - edge_hi_exp);

    let mut lo_val = P128::ZERO;
    let mut hi_val = P128::ZERO;
    let mut b256 = P128::ONE;
    let p256 = P128::from_u64(256);
    for k in 0..8 {
        lo_val += b256 * v[7 + k];
        hi_val += b256 * v[15 + k];
        b256 *= p256;
    }
    push_c!(act * (full - pow2_s * hi_val - lo_val));

    let not_pack = act - is_pack;
    push_c!(not_pack * (not_pack - P128::ONE));
    push_c!(not_pack * (vm_ina0 - full));
    push_c!(not_pack * (vm_out0 - lo_val));
    push_c!(not_pack * (vm_out1 - hi_val));

    push_c!(is_pack * (vm_ina0 - hi_val));
    push_c!(is_pack * (vm_inb0 - lo_val));
    push_c!(is_pack * vm_inb1);
    push_c!(is_pack * (vm_out0 - full));
    push_c!(is_pack * vm_out1);

    debug_assert_eq!(ai, alpha_pows.len(), "Shift64 ai mismatch");
    acc
}

pub fn constrained_table_col_count_pub(tid: TableId) -> usize {
    constrained_table_col_count(tid)
}

pub fn constrained_table_num_constraints_pub(tid: TableId) -> usize {
    constrained_table_num_constraints(tid)
}

fn constrained_table_col_count(tid: TableId) -> usize {
    match tid {
        TableId::PubIoMult | TableId::F192Sq | TableId::F64Mul => 1,
        TableId::KeccakS2 => KEC_CONSTR_COLS.len(),
        TableId::MicroVm => VM_N_SC_COLS,
        TableId::MemLog => MEMLOG_CONSTR_COLS_13.len(),
        TableId::U64Op => U64OP_CONSTR_COLS.len(),
        TableId::Shift64 => SHIFT64_CONSTR_COLS_48.len(),
        _ => 0,
    }
}

fn constrained_table_deg(tid: TableId) -> usize {
    match tid {
        TableId::PubIoMult | TableId::F192Sq | TableId::F64Mul | TableId::KeccakS2 | TableId::MemLog => 2,
        TableId::U64Op | TableId::Shift64 => 3,
        TableId::MicroVm => 12,
        _ => 0,
    }
}

fn constrained_table_num_constraints(tid: TableId) -> usize {
    match tid {
        TableId::PubIoMult | TableId::F192Sq | TableId::F64Mul => 1,
        TableId::KeccakS2 => 10,
        TableId::MemLog => 7,
        TableId::U64Op => 16,
        TableId::Shift64 => 90,
        TableId::MicroVm => 104,
        _ => 0,
    }
}

pub fn expected_table_col_evals_len(layout: &VmS2Layout) -> usize {
    layout
        .segments
        .iter()
        .map(|s| constrained_table_col_count(TableId::ALL[s.table_id]))
        .sum()
}

// ============================================================================
// LogUp-GKR Leaf & Linear Weight Engine (Single Source of Truth!)
// ============================================================================

/// Evaluate ALL LogUp leaves (`num[i]`, `den[i]`) for active slices (`0..layout.logup_used_leaves`),
/// padding unused leaves with `(0, 1)`.
pub fn build_logup_leaves(
    layout: &VmS2Layout,
    p_fixed: &[P128],
    p_main: &[P128],
    p_aux: &[P128],
    gkr_out: &KeccakGkrOutput,
    s_states: &[[[u64; 25]; crate::keccak_gkr::KECCAK_STATES]],
    pub_io: &[u64; 16],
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

    let mut beta_pows = [P128::ONE; 16];
    for i in 1..16 {
        beta_pows[i] = beta_pows[i - 1] * beta;
    }
    let slot_map = build_keccak_slot_map();
    let eq_inst_out = eval_eq_lsb(&gkr_out.r_inst_out, P128::ONE);
    let eq_inst_in = eval_eq_lsb(&gkr_out.r_inst_in, P128::ONE);
    let w_lane_out_all = eval_eq_lsb(&gkr_out.r_lane_out, P128::ONE);
    let w_lane_in_all = eval_eq_lsb(&gkr_out.r_lane_in, P128::ONE);
    let eq_z_out_hi = eval_eq_lsb(&gkr_out.r_z_out[4..Z_VARS], P128::ONE);
    let eq_z_in_hi = eval_eq_lsb(&gkr_out.r_z_in[4..Z_VARS], P128::ONE);

    let p256 = P128::from_u64(256);
    let p65536 = P128::from_u64(65_536);
    let pack8_u64 = |cols: &[usize], base: usize, r: usize| -> P128 {
        let mut acc = P128::ZERO;
        let mut mul = P128::ONE;
        for k in 0..8 {
            acc += mul * p_main[cols[base + k] + r];
            mul *= p256;
        }
        acc
    };
    let xor8_tuple = |a: P128, b: P128, x: P128| -> P128 {
        gamma - P128::from_u64(SEP_XOR8) - beta * (a + p256 * b + p65536 * x)
    };
    let clmul8_tuple = |a: P128, b: P128, lo: P128, hi: P128| -> P128 {
        gamma
            - P128::from_u64(SEP_CLMUL8)
            - beta * (a + p256 * b + p65536 * (lo + p256 * hi))
    };

    let _ = s_states;
    let p_2p6 = P128::from_u64(1u64 << 6);
    let p_2p9 = P128::from_u64(1u64 << 9);
    let p_2p12 = P128::from_u64(1u64 << 12);
    let p_2p15 = P128::from_u64(1u64 << 15);
    let p_2p16 = p65536;
    let p_2p32 = P128::from_u64(1u64 << 32);
    let p_2p48 = P128::from_u64(1u64 << 48);
    let p_inv_65536 = p65536.inv();

    struct LeafJob<'a> {
        seg_idx: Option<usize>, // None = AuxKeccakU16
        r_start: usize,
        r_end: usize,
        ln: Vec<&'a mut [P128]>,
        ld: Vec<&'a mut [P128]>,
    }

    let mut blocks: Vec<(usize, usize, Option<usize>, usize)> = Vec::with_capacity(layout.segments.len() + 1);
    blocks.push((layout.aux_keccak_u16_leaf_offset, 65_536, None, 65_536));
    for (si, seg) in layout.segments.iter().enumerate() {
        let len = seg.leaf_offsets.len() * seg.rows;
        if len > 0 {
            blocks.push((seg.leaf_offsets[0], len, Some(si), seg.rows));
        }
    }
    blocks.sort_by_key(|b| b.0);

    let mut jobs: Vec<LeafJob<'_>> = Vec::with_capacity(256);
    {
        let mut cur_off = 0usize;
        let mut rem_n: &mut [P128] = &mut num[..];
        let mut rem_d: &mut [P128] = &mut den[..];
        for (off, len, seg_opt, rows) in blocks {
            if off > cur_off {
                let gap = off - cur_off;
                let (_, rn) = rem_n.split_at_mut(gap);
                let (_, rd) = rem_d.split_at_mut(gap);
                rem_n = rn;
                rem_d = rd;
                cur_off = off;
            }
            let (blk_n, rn) = rem_n.split_at_mut(len);
            let (blk_d, rd) = rem_d.split_at_mut(len);
            rem_n = rn;
            rem_d = rd;
            cur_off += len;

            let n_leaves = len / rows;
            let chunk_size = if rows >= 8192 { 4096 } else { rows };
            let n_chunks = rows / chunk_size;
            let mut c_n: Vec<Vec<&mut [P128]>> = (0..n_chunks).map(|_| Vec::with_capacity(n_leaves)).collect();
            let mut c_d: Vec<Vec<&mut [P128]>> = (0..n_chunks).map(|_| Vec::with_capacity(n_leaves)).collect();
            for leaf_s in blk_n.chunks_exact_mut(rows) {
                for (ci, sub) in leaf_s.chunks_mut(chunk_size).enumerate() {
                    c_n[ci].push(sub);
                }
            }
            for leaf_s in blk_d.chunks_exact_mut(rows) {
                for (ci, sub) in leaf_s.chunks_mut(chunk_size).enumerate() {
                    c_d[ci].push(sub);
                }
            }
            for (ci, (ln, ld)) in c_n.into_iter().zip(c_d).enumerate() {
                let r_start = ci * chunk_size;
                jobs.push(LeafJob {
                    seg_idx: seg_opt,
                    r_start,
                    r_end: r_start + chunk_size,
                    ln,
                    ld,
                });
            }
        }
    }

    jobs.into_par_iter().for_each(|mut job| {
        let r_start = job.r_start;
        let r_end = job.r_end;
        let ln = &mut job.ln;
        let ld = &mut job.ld;
        let Some(si) = job.seg_idx else {
            for (lr, u) in (r_start..r_end).enumerate() {
                ln[0][lr] = P128::ZERO - (p_aux[u] + alpha_kec * p_aux[65_536 + u]);
                ld[0][lr] = gamma - P128::from_u64(SEP_KECCAK_U16) - beta * P128::from_u64(u as u64);
            }
            return;
        };

        let seg = &layout.segments[si];
        let tid = TableId::ALL[seg.table_id];
        let cols = &seg.col_offsets;
        match tid {
            TableId::Xor8Mult => {
                for (lr, r) in (r_start..r_end).enumerate() {
                    ln[0][lr] = P128::ZERO - p_main[cols[0] + r];
                    ld[0][lr] = gamma - P128::from_u64(SEP_XOR8) - beta * p_fixed[FIXED_OFF_XOR8 + r];
                }
            }
            TableId::Clmul8Mult => {
                for (lr, r) in (r_start..r_end).enumerate() {
                    ln[0][lr] = P128::ZERO - p_main[cols[0] + r];
                    ld[0][lr] = gamma - P128::from_u64(SEP_CLMUL8) - beta * p_fixed[FIXED_OFF_CLMUL8 + r];
                }
            }
            TableId::RomMult => {
                for (lr, r) in (r_start..r_end).enumerate() {
                    ln[0][lr] = P128::ZERO - p_main[cols[0] + r];
                    ld[0][lr] = gamma
                        - P128::from_u64(SEP_ROM)
                        - beta * P128::from_u64(r as u64)
                        - beta_pows[2] * p_fixed[FIXED_OFF_ROM + r];
                }
            }
            TableId::FixedSqMult => {
                for (lr, r) in (r_start..r_end).enumerate() {
                    ln[0][lr] = P128::ZERO - p_main[cols[0] + r];
                    ld[0][lr] = gamma - P128::from_u64(SEP_FIXED_SQ) - beta * p_fixed[FIXED_OFF_SQ + r];
                }
            }
            TableId::RedStepMult => {
                for (lr, r) in (r_start..r_end).enumerate() {
                    ln[0][lr] = P128::ZERO - p_main[cols[0] + r];
                    ld[0][lr] = gamma - P128::from_u64(SEP_RED_STEP) - beta * p_fixed[FIXED_OFF_RED_STEP + r];
                }
            }
            TableId::RedTopMult => {
                for (lr, r) in (r_start..r_end).enumerate() {
                    ln[0][lr] = P128::ZERO - p_main[cols[0] + r];
                    ld[0][lr] = gamma - P128::from_u64(SEP_RED_TOP) - beta * p_fixed[FIXED_OFF_RED_TOP + r];
                }
            }
            TableId::FixedShiftMult => {
                for (lr, r) in (r_start..r_end).enumerate() {
                    ln[0][lr] = P128::ZERO - p_main[cols[0] + r];
                    ld[0][lr] = gamma - P128::from_u64(SEP_SHIFT_CONST) - beta * p_fixed[FIXED_OFF_SHIFT + r];
                }
            }
            TableId::PubIoMult => {
                for (lr, r) in (r_start..r_end).enumerate() {
                    ln[0][lr] = P128::ZERO - p_main[cols[0] + r];
                    ld[0][lr] = gamma
                        - P128::from_u64(SEP_BUS1)
                        - beta * P128::from_u64(BUS1_TAG_PUB_IO)
                        - beta_pows[8] * P128::from_u64(pub_io[r])
                        - beta_pows[11] * P128::from_u64(r as u64);
                }
            }
            TableId::KeccakS2 => {
                for (lr, r) in (r_start..r_end).enumerate() {
                    let perm = r >> 5;
                    let sub = r & 31;
                    for c in 0..KECCAK_IO_CHUNKS {
                        let sl: KeccakChunkSlot = slot_map[sub][c];
                        if sl.valid {
                            let s = sl.s as usize;
                            let lane = sl.lane as usize;
                            let zh = sl.z_hi as usize;
                            let wo = if s >= 1 {
                                eq_inst_out[((s - 1) << PERM_VARS) | perm]
                                    * w_lane_out_all[lane]
                                    * eq_z_out_hi[zh]
                            } else {
                                P128::ZERO
                            };
                            let wi = if s < KECCAK_SEGMENTS {
                                eq_inst_in[(s << PERM_VARS) | perm]
                                    * w_lane_in_all[lane]
                                    * eq_z_in_hi[zh]
                            } else {
                                P128::ZERO
                            };
                            ln[c][lr] = wo + alpha_kec * wi;
                            ld[c][lr] = gamma
                                - P128::from_u64(SEP_KECCAK_U16)
                                - beta * p_main[cols[c] + r];
                        }
                    }
                    let is_out = if (9..18).contains(&sub) { P128::ONE } else { P128::ZERO };
                    let grp = if sub < 9 { sub } else if sub < 18 { sub - 9 } else { 0 };
                    let mut w = [P128::ZERO; 3];
                    for j in 0..3 {
                        let b = 4 * j;
                        w[j] = p_main[cols[b] + r]
                            + p_2p16 * p_main[cols[b + 1] + r]
                            + p_2p32 * p_main[cols[b + 2] + r]
                            + p_2p48 * p_main[cols[b + 3] + r];
                    }
                    ln[42][lr] = P128::ZERO - p_main[cols[42] + r];
                    ld[42][lr] = gamma
                        - P128::from_u64(SEP_KECCAK_IO)
                        - beta * P128::from_u64(perm as u64)
                        - beta_pows[2] * is_out
                        - beta_pows[3] * P128::from_u64(grp as u64)
                        - beta_pows[4] * w[0]
                        - beta_pows[5] * w[1]
                        - beta_pows[6] * w[2];
                }
            }
            TableId::MicroVm => {
                for (lr, r) in (r_start..r_end).enumerate() {
                    let halted = p_main[cols[1] + r];
                    let grp_oh1 = p_main[cols[21] + r];
                    let grp_oh2 = p_main[cols[22] + r];
                    let grp_oh3 = p_main[cols[23] + r];
                    let grp4 = P128::ONE - halted - p_main[cols[20] + r] - grp_oh1 - grp_oh2 - grp_oh3;
                    let opcode = P128::from_u64(8) * (grp_oh1 + P128::TWO * grp_oh2 + P128::from_u64(3) * grp_oh3 + P128::from_u64(4) * grp4)
                        + p_main[cols[24] + r]
                        + P128::TWO * p_main[cols[25] + r]
                        + P128::from_u64(4) * p_main[cols[26] + r];
                    let packed = opcode
                        + p_2p6 * p_main[cols[27] + r]
                        + p_2p9 * p_main[cols[28] + r]
                        + p_2p12 * p_main[cols[29] + r]
                        + p_2p15 * p_main[cols[30] + r];
                    let is_mem = p_main[cols[42] + r];
                    let is_kec_io = p_main[cols[43] + r];
                    let bus23_act = grp4 - is_mem;
                    let bus1_act = grp_oh2 + grp_oh3;

                    ln[0][lr] = P128::ONE - halted;
                    ld[0][lr] = gamma
                        - P128::from_u64(SEP_ROM)
                        - beta * p_main[cols[0] + r]
                        - beta_pows[2] * packed;
                    ln[1][lr] = bus1_act;
                    ld[1][lr] = gamma
                        - P128::from_u64(SEP_BUS1)
                        - beta * p_main[cols[41] + r]
                        - beta_pows[2] * p_main[cols[31] + r]
                        - beta_pows[3] * p_main[cols[32] + r]
                        - beta_pows[4] * p_main[cols[33] + r]
                        - beta_pows[5] * p_main[cols[34] + r]
                        - beta_pows[6] * p_main[cols[35] + r]
                        - beta_pows[7] * p_main[cols[36] + r]
                        - beta_pows[8] * p_main[cols[37] + r]
                        - beta_pows[9] * p_main[cols[38] + r]
                        - beta_pows[10] * p_main[cols[39] + r]
                        - beta_pows[11] * p_main[cols[30] + r];
                    ln[2][lr] = bus23_act;
                    ld[2][lr] = gamma
                        - P128::from_u64(SEP_BUS1)
                        - beta * p_main[cols[41] + r]
                        - beta_pows[2] * p_main[cols[32] + r]
                        - beta_pows[5] * p_main[cols[35] + r]
                        - beta_pows[8] * p_main[cols[38] + r];
                    ln[3][lr] = bus23_act;
                    ld[3][lr] = gamma
                        - P128::from_u64(SEP_BUS1)
                        - beta * p_main[cols[41] + r]
                        - beta_pows[2] * p_main[cols[33] + r]
                        - beta_pows[5] * p_main[cols[36] + r]
                        - beta_pows[8] * p_main[cols[39] + r];
                    ln[7][lr] = bus23_act;
                    ld[7][lr] = gamma
                        - P128::from_u64(SEP_BUS1)
                        - beta * p_main[cols[41] + r]
                        - beta_pows[2] * p_main[cols[31] + r]
                        - beta_pows[5] * p_main[cols[34] + r]
                        - beta_pows[8] * p_main[cols[37] + r];
                    ln[4][lr] = is_mem;
                    ld[4][lr] = gamma
                        - P128::from_u64(SEP_MEM_OP)
                        - beta * p_main[cols[40] + r]
                        - beta_pows[2] * p_main[cols[31] + r]
                        - beta_pows[3] * p_main[cols[32] + r]
                        - beta_pows[4] * p_main[cols[37] + r]
                        - beta_pows[5] * p_main[cols[38] + r]
                        - beta_pows[6] * p_main[cols[39] + r];
                    let kec_grp = (p_main[cols[30] + r] - p_main[cols[35] + r] - p256 * p_main[cols[36] + r]) * p_inv_65536;
                    ln[5][lr] = is_kec_io;
                    ld[5][lr] = gamma
                        - P128::from_u64(SEP_KECCAK_IO)
                        - beta * p_main[cols[34] + r]
                        - beta_pows[2] * p_main[cols[31] + r]
                        - beta_pows[3] * kec_grp
                        - beta_pows[4] * p_main[cols[37] + r]
                        - beta_pows[5] * p_main[cols[38] + r]
                        - beta_pows[6] * p_main[cols[39] + r];
                    ln[6][lr] = is_kec_io;
                    ld[6][lr] = xor8_tuple(p_main[cols[35] + r], p_main[cols[36] + r], p_main[cols[33] + r]);
                }
            }
            TableId::MemInit => {
                for (lr, r) in (r_start..r_end).enumerate() {
                    let addr = P128::from_u64(r as u64);
                    ln[0][lr] = P128::ONE;
                    ld[0][lr] = gamma - P128::from_u64(SEP_MEM) - beta * addr;
                    ln[1][lr] = P128::NEG_ONE;
                    ld[1][lr] = gamma
                        - P128::from_u64(SEP_MEM)
                        - beta * addr
                        - beta_pows[2] * p_main[cols[0] + r]
                        - beta_pows[3] * p_main[cols[1] + r]
                        - beta_pows[4] * p_main[cols[2] + r]
                        - beta_pows[5] * p_main[cols[3] + r];
                }
            }
            TableId::MemLog => {
                for (lr, r) in (r_start..r_end).enumerate() {
                    let act = p_main[cols[0] + r];
                    let neg_act = P128::ZERO - act;
                    let addr = p_main[cols[2] + r];
                    ln[0][lr] = neg_act;
                    ld[0][lr] = gamma
                        - P128::from_u64(SEP_MEM)
                        - beta * addr
                        - beta_pows[2] * p_main[cols[3] + r]
                        - beta_pows[3] * p_main[cols[5] + r]
                        - beta_pows[4] * p_main[cols[6] + r]
                        - beta_pows[5] * p_main[cols[7] + r];
                    ln[1][lr] = act;
                    ld[1][lr] = gamma
                        - P128::from_u64(SEP_MEM)
                        - beta * addr
                        - beta_pows[2] * p_main[cols[4] + r]
                        - beta_pows[3] * p_main[cols[8] + r]
                        - beta_pows[4] * p_main[cols[9] + r]
                        - beta_pows[5] * p_main[cols[10] + r];
                    ln[2][lr] = neg_act;
                    ld[2][lr] = gamma
                        - P128::from_u64(SEP_MEM_OP)
                        - beta * p_main[cols[4] + r]
                        - beta_pows[2] * p_main[cols[1] + r]
                        - beta_pows[3] * addr
                        - beta_pows[4] * p_main[cols[8] + r]
                        - beta_pows[5] * p_main[cols[9] + r]
                        - beta_pows[6] * p_main[cols[10] + r];
                    ln[3][lr] = act;
                    ld[3][lr] = xor8_tuple(p_main[cols[11] + r], p_main[cols[12] + r], p_main[cols[14] + r]);
                    ln[4][lr] = act;
                    ld[4][lr] = xor8_tuple(
                        p_main[cols[13] + r],
                        p_main[cols[13] + r] + P128::from_u64(248),
                        P128::from_u64(248),
                    );
                }
            }
            TableId::Clmul64 => {
                for (lr, r) in (r_start..r_end).enumerate() {
                    let mult = p_main[cols[0] + r];
                    let neg_m = P128::ZERO - mult;
                    let a_u = pack8_u64(cols, 1, r);
                    let b_u = pack8_u64(cols, 9, r);
                    let lo_cols = [37, 110, 147, 152, 177, 182, 187, 192];
                    let hi_cols = [179, 184, 189, 194, 169, 174, 144, 108];
                    let mut lo_u = P128::ZERO;
                    let mut hi_u = P128::ZERO;
                    let mut mul = P128::ONE;
                    for k in 0..8 {
                        lo_u += mul * p_main[cols[lo_cols[k]] + r];
                        hi_u += mul * p_main[cols[hi_cols[k]] + r];
                        mul *= p256;
                    }
                    let mut li = 0usize;
                    ln[li][lr] = neg_m;
                    ld[li][lr] = gamma
                        - P128::from_u64(SEP_CLMUL64)
                        - beta * a_u
                        - beta_pows[2] * b_u
                        - beta_pows[3] * lo_u
                        - beta_pows[4] * hi_u;
                    li += 1;

                    let a_m = [17, 19, 21, 23];
                    let b_m = [18, 20, 22, 24];
                    let a32 = [[1, 2, 3, 4], a_m, [5, 6, 7, 8]];
                    let b32 = [[9, 10, 11, 12], b_m, [13, 14, 15, 16]];
                    let mut a16 = [[[0usize; 2]; 3]; 3];
                    let mut b16 = [[[0usize; 2]; 3]; 3];
                    let mut xcol = 25usize;
                    for blk in 0..3 {
                        let al = [a32[blk][0], a32[blk][1]];
                        let ah = [a32[blk][2], a32[blk][3]];
                        let am = [xcol, xcol + 1];
                        xcol += 2;
                        let bl = [b32[blk][0], b32[blk][1]];
                        let bh = [b32[blk][2], b32[blk][3]];
                        let bm = [xcol, xcol + 1];
                        xcol += 2;
                        a16[blk] = [al, am, ah];
                        b16[blk] = [bl, bm, bh];
                    }
                    let mut clc = 37usize;
                    let mut qc = 109usize;
                    let mut q16 = [[[0usize; 4]; 3]; 3];
                    for blk in 0..3 {
                        for sub_b in 0..3 {
                            let u = a16[blk][sub_b];
                            let v = b16[blk][sub_b];
                            let pairs = [(u[0], v[0]), (u[0], v[1]), (u[1], v[0]), (u[1], v[1])];
                            let mut cl_res = [(0usize, 0usize); 4];
                            for (pi, &(ux, vx)) in pairs.iter().enumerate() {
                                let lo_c = clc;
                                let hi_c = clc + 1;
                                clc += 2;
                                cl_res[pi] = (lo_c, hi_c);
                                ln[li][lr] = mult;
                                ld[li][lr] = clmul8_tuple(
                                    p_main[cols[ux] + r],
                                    p_main[cols[vx] + r],
                                    p_main[cols[lo_c] + r],
                                    p_main[cols[hi_c] + r],
                                );
                                li += 1;
                            }
                            let (l00, h00) = cl_res[0];
                            let (l01, h01) = cl_res[1];
                            let (l10, h10) = cl_res[2];
                            let (l11, h11) = cl_res[3];
                            let (t1, q1, t2, q2) = (qc, qc + 1, qc + 2, qc + 3);
                            qc += 4;
                            q16[blk][sub_b] = [l00, q1, q2, h11];
                            let xors = [(h00, l01, t1), (t1, l10, q1), (h01, h10, t2), (t2, l11, q2)];
                            for (xa, xb, xc) in xors {
                                ln[li][lr] = mult;
                                ld[li][lr] = xor8_tuple(
                                    p_main[cols[xa] + r],
                                    p_main[cols[xb] + r],
                                    p_main[cols[xc] + r],
                                );
                                li += 1;
                            }
                        }
                    }
                    for k in 0..4 {
                        ln[li][lr] = mult;
                        ld[li][lr] = xor8_tuple(p_main[cols[1 + k] + r], p_main[cols[5 + k] + r], p_main[cols[a_m[k]] + r]);
                        li += 1;
                        ln[li][lr] = mult;
                        ld[li][lr] = xor8_tuple(p_main[cols[9 + k] + r], p_main[cols[13 + k] + r], p_main[cols[b_m[k]] + r]);
                        li += 1;
                    }
                    for blk in 0..3 {
                        for k in 0..2 {
                            ln[li][lr] = mult;
                            ld[li][lr] = xor8_tuple(p_main[cols[a16[blk][0][k]] + r], p_main[cols[a16[blk][2][k]] + r], p_main[cols[a16[blk][1][k]] + r]);
                            li += 1;
                            ln[li][lr] = mult;
                            ld[li][lr] = xor8_tuple(p_main[cols[b16[blk][0][k]] + r], p_main[cols[b16[blk][2][k]] + r], p_main[cols[b16[blk][1][k]] + r]);
                            li += 1;
                        }
                    }
                    let mut rc = 145usize;
                    let mut r32 = [[0usize; 8]; 3];
                    for blk in 0..3 {
                        let ql = q16[blk][0];
                        let qm = q16[blk][1];
                        let qh = q16[blk][2];
                        let (v0, u0, r2, w0, r4, v1, u1, r3, w1, r5) =
                            (rc, rc + 1, rc + 2, rc + 3, rc + 4, rc + 5, rc + 6, rc + 7, rc + 8, rc + 9);
                        rc += 10;
                        let xors = [
                            (ql[2], qh[0], v0), (ql[0], qm[0], u0), (v0, u0, r2), (qm[2], qh[2], w0), (v0, w0, r4),
                            (ql[3], qh[1], v1), (ql[1], qm[1], u1), (v1, u1, r3), (qm[3], qh[3], w1), (v1, w1, r5),
                        ];
                        for (xa, xb, xc) in xors {
                            ln[li][lr] = mult;
                            ld[li][lr] = xor8_tuple(p_main[cols[xa] + r], p_main[cols[xb] + r], p_main[cols[xc] + r]);
                            li += 1;
                        }
                        r32[blk] = [ql[0], ql[1], r2, r3, r4, r5, qh[2], qh[3]];
                    }
                    for j in 0..4 {
                        let (w, u, o4, z, o8) = (rc, rc + 1, rc + 2, rc + 3, rc + 4);
                        rc += 5;
                        let xors = [
                            (r32[0][4 + j], r32[2][j], w),
                            (r32[0][j], r32[1][j], u),
                            (w, u, o4),
                            (r32[1][4 + j], r32[2][4 + j], z),
                            (w, z, o8),
                        ];
                        for (xa, xb, xc) in xors {
                            ln[li][lr] = mult;
                            ld[li][lr] = xor8_tuple(p_main[cols[xa] + r], p_main[cols[xb] + r], p_main[cols[xc] + r]);
                            li += 1;
                        }
                    }
                    debug_assert_eq!(li, 143);
                }
            }
            TableId::Xor64 => {
                for (lr, r) in (r_start..r_end).enumerate() {
                    let mult = p_main[cols[0] + r];
                    let a_u = pack8_u64(cols, 1, r);
                    let b_u = pack8_u64(cols, 9, r);
                    let c_u = pack8_u64(cols, 17, r);
                    ln[0][lr] = P128::ZERO - mult;
                    ld[0][lr] = gamma
                        - P128::from_u64(SEP_BUS1)
                        - beta * P128::from_u64(BUS1_TAG_XOR64)
                        - beta_pows[2] * a_u
                        - beta_pows[5] * b_u
                        - beta_pows[8] * c_u;
                    for k in 0..8 {
                        ln[1 + k][lr] = mult;
                        ld[1 + k][lr] = xor8_tuple(
                            p_main[cols[1 + k] + r],
                            p_main[cols[9 + k] + r],
                            p_main[cols[17 + k] + r],
                        );
                    }
                }
            }
            TableId::F192Mul => {
                for (lr, r) in (r_start..r_end).enumerate() {
                    let act = p_main[cols[0] + r];
                    let mut li = 0usize;
                    let a = [pack8_u64(cols, 1, r), pack8_u64(cols, 9, r), pack8_u64(cols, 17, r)];
                    let b = [pack8_u64(cols, 25, r), pack8_u64(cols, 33, r), pack8_u64(cols, 41, r)];
                    let c = [pack8_u64(cols, 289 + 24, r), pack8_u64(cols, 321 + 24, r), pack8_u64(cols, 353 + 24, r)];
                    ln[li][lr] = P128::ZERO - act;
                    ld[li][lr] = gamma
                        - P128::from_u64(SEP_BUS1)
                        - beta * P128::from_u64(BUS1_TAG_F192_MUL)
                        - beta_pows[2] * a[0]
                        - beta_pows[3] * a[1]
                        - beta_pows[4] * a[2]
                        - beta_pows[5] * b[0]
                        - beta_pows[6] * b[1]
                        - beta_pows[7] * b[2]
                        - beta_pows[8] * c[0]
                        - beta_pows[9] * c[1]
                        - beta_pows[10] * c[2];
                    li += 1;

                    let xor64_push = |li: &mut usize, ba: usize, bb: usize, bc: usize, ln: &mut [&mut [P128]], ld: &mut [&mut [P128]]| {
                        for k in 0..8 {
                            ln[*li][lr] = act;
                            ld[*li][lr] = xor8_tuple(p_main[cols[ba + k] + r], p_main[cols[bb + k] + r], p_main[cols[bc + k] + r]);
                            *li += 1;
                        }
                    };
                    xor64_push(&mut li, 1, 9, 49, ln, ld);
                    xor64_push(&mut li, 25, 33, 57, ln, ld);
                    xor64_push(&mut li, 1, 17, 65, ln, ld);
                    xor64_push(&mut li, 25, 41, 73, ln, ld);
                    xor64_push(&mut li, 9, 17, 81, ln, ld);
                    xor64_push(&mut li, 33, 41, 89, ln, ld);
                    let pa = [a[0], a[1], a[2], pack8_u64(cols, 49, r), pack8_u64(cols, 65, r), pack8_u64(cols, 81, r)];
                    let pb = [b[0], b[1], b[2], pack8_u64(cols, 57, r), pack8_u64(cols, 73, r), pack8_u64(cols, 89, r)];
                    for pi in 0..6 {
                        let lo_u = pack8_u64(cols, 97 + 16 * pi, r);
                        let hi_u = pack8_u64(cols, 97 + 16 * pi + 8, r);
                        ln[li][lr] = act;
                        ld[li][lr] = gamma - P128::from_u64(SEP_CLMUL64) - beta * pa[pi] - beta_pows[2] * pb[pi] - beta_pows[3] * lo_u - beta_pows[4] * hi_u;
                        li += 1;
                    }
                    for (ba, bb, bc) in [
                        (97, 113, 193), (129, 177, 201), (97, 177, 209), (193, 201, 217), (209, 145, 225), (193, 161, 233),
                        (105, 121, 241), (137, 185, 249), (105, 185, 257), (241, 249, 265), (257, 153, 273), (241, 169, 281),
                    ] {
                        xor64_push(&mut li, ba, bb, bc, ln, ld);
                    }
                    let lo_h_bases = [(217, 265, 289), (225, 273, 321), (233, 281, 353)];
                    for (lo_b, hi_b, tb) in lo_h_bases {
                        ln[li][lr] = act;
                        ld[li][lr] = gamma - P128::from_u64(SEP_RED_TOP) - beta * (p_main[cols[hi_b + 7] + r] + p256 * p_main[cols[tb + 9] + r] + p65536 * p_main[cols[tb + 1] + r]);
                        li += 1;
                        ln[li][lr] = act;
                        ld[li][lr] = xor8_tuple(p_main[cols[hi_b] + r], p_main[cols[tb + 1] + r], p_main[cols[tb] + r]);
                        li += 1;
                        ln[li][lr] = act;
                        ld[li][lr] = gamma - P128::from_u64(SEP_RED_STEP) - beta * (p_main[cols[tb] + r] + p256 * p_main[cols[tb + 2] + r] + p65536 * p_main[cols[tb + 10] + r]);
                        li += 1;
                        for m in 1..7 {
                            ln[li][lr] = act;
                            ld[li][lr] = gamma - P128::from_u64(SEP_RED_STEP) - beta * (p_main[cols[hi_b + m] + r] + p256 * p_main[cols[tb + 2 + m] + r] + p65536 * p_main[cols[tb + 10 + m] + r]);
                            li += 1;
                        }
                        ln[li][lr] = act;
                        ld[li][lr] = xor8_tuple(p_main[cols[lo_b] + r], p_main[cols[tb + 2] + r], p_main[cols[tb + 24] + r]);
                        li += 1;
                        for m in 1..8 {
                            ln[li][lr] = act;
                            ld[li][lr] = xor8_tuple(p_main[cols[tb + 2 + m] + r], p_main[cols[tb + 10 + m - 1] + r], p_main[cols[tb + 17 + m - 1] + r]);
                            li += 1;
                            ln[li][lr] = act;
                            ld[li][lr] = xor8_tuple(p_main[cols[lo_b + m] + r], p_main[cols[tb + 17 + m - 1] + r], p_main[cols[tb + 24 + m] + r]);
                            li += 1;
                        }
                    }
                    debug_assert_eq!(li, 223);
                }
            }
            TableId::F192MulEk => {
                for (lr, r) in (r_start..r_end).enumerate() {
                    let mult = p_main[cols[0] + r];
                    ln[0][lr] = P128::ZERO - mult;
                    ld[0][lr] = gamma
                        - P128::from_u64(SEP_BUS1)
                        - beta * P128::from_u64(BUS1_TAG_F192_MUL_EK)
                        - beta_pows[2] * p_main[cols[1] + r]
                        - beta_pows[3] * p_main[cols[2] + r]
                        - beta_pows[4] * p_main[cols[3] + r]
                        - beta_pows[5] * p_main[cols[4] + r]
                        - beta_pows[8] * p_main[cols[5] + r]
                        - beta_pows[9] * p_main[cols[6] + r]
                        - beta_pows[10] * p_main[cols[7] + r];
                    for l in 0..3 {
                        ln[1 + l][lr] = mult;
                        ld[1 + l][lr] = gamma
                            - P128::from_u64(SEP_CLMUL64)
                            - beta * p_main[cols[1 + l] + r]
                            - beta_pows[2] * p_main[cols[4] + r]
                            - beta_pows[3] * p_main[cols[8 + 2 * l] + r]
                            - beta_pows[4] * p_main[cols[8 + 2 * l + 1] + r];
                        ln[4 + l][lr] = mult;
                        ld[4 + l][lr] = gamma
                            - P128::from_u64(SEP_F64_REDUCE)
                            - beta * p_main[cols[8 + 2 * l] + r]
                            - beta_pows[2] * p_main[cols[8 + 2 * l + 1] + r]
                            - beta_pows[3] * p_main[cols[5 + l] + r];
                    }
                }
            }
            TableId::F192Sq => {
                for (lr, r) in (r_start..r_end).enumerate() {
                    let act = p_main[cols[0] + r];
                    ln[0][lr] = P128::ZERO - act;
                    ld[0][lr] = gamma
                        - P128::from_u64(SEP_BUS1)
                        - beta * P128::from_u64(BUS1_TAG_F192_SQ)
                        - beta_pows[2] * p_main[cols[1] + r]
                        - beta_pows[3] * p_main[cols[2] + r]
                        - beta_pows[4] * p_main[cols[3] + r]
                        - beta_pows[8] * p_main[cols[4] + r]
                        - beta_pows[9] * p_main[cols[5] + r]
                        - beta_pows[10] * p_main[cols[6] + r];
                    let sq_out = [cols[4], cols[7], cols[5]];
                    for l in 0..3 {
                        ln[1 + l][lr] = act;
                        ld[1 + l][lr] = gamma
                            - P128::from_u64(SEP_BUS1)
                            - beta * P128::from_u64(BUS1_TAG_F64_SQ)
                            - beta_pows[2] * p_main[cols[1 + l] + r]
                            - beta_pows[8] * p_main[sq_out[l] + r];
                    }
                    ln[4][lr] = act;
                    ld[4][lr] = gamma
                        - P128::from_u64(SEP_BUS1)
                        - beta * P128::from_u64(BUS1_TAG_XOR64)
                        - beta_pows[2] * p_main[cols[7] + r]
                        - beta_pows[5] * p_main[cols[5] + r]
                        - beta_pows[8] * p_main[cols[6] + r];
                }
            }
            TableId::F64Mul => {
                for (lr, r) in (r_start..r_end).enumerate() {
                    let act = p_main[cols[0] + r];
                    ln[0][lr] = P128::ZERO - act;
                    ld[0][lr] = gamma
                        - P128::from_u64(SEP_BUS1)
                        - beta * P128::from_u64(BUS1_TAG_F64_MUL)
                        - beta_pows[2] * p_main[cols[1] + r]
                        - beta_pows[5] * p_main[cols[2] + r]
                        - beta_pows[8] * p_main[cols[5] + r];
                    ln[1][lr] = act;
                    ld[1][lr] = gamma
                        - P128::from_u64(SEP_CLMUL64)
                        - beta * p_main[cols[1] + r]
                        - beta_pows[2] * p_main[cols[2] + r]
                        - beta_pows[3] * p_main[cols[3] + r]
                        - beta_pows[4] * p_main[cols[4] + r];
                    ln[2][lr] = act;
                    ld[2][lr] = gamma
                        - P128::from_u64(SEP_F64_REDUCE)
                        - beta * p_main[cols[3] + r]
                        - beta_pows[2] * p_main[cols[4] + r]
                        - beta_pows[3] * p_main[cols[5] + r];
                }
            }
            TableId::F64Sq => {
                let p2048 = P128::from_u64(1u64 << 11);
                let p2p19 = P128::from_u64(1u64 << 19);
                let p2p27 = P128::from_u64(1u64 << 27);
                for (lr, r) in (r_start..r_end).enumerate() {
                    let mult = p_main[cols[0] + r];
                    let a_u = pack8_u64(cols, 1, r);
                    let out_cols = [30, 31, 33, 34, 36, 37, 39, 40];
                    let mut out_u = P128::ZERO;
                    let mut mul = P128::ONE;
                    for k in 0..8 {
                        out_u += mul * p_main[cols[out_cols[k]] + r];
                        mul *= p256;
                    }
                    ln[0][lr] = P128::ZERO - mult;
                    ld[0][lr] = gamma
                        - P128::from_u64(SEP_BUS1)
                        - beta * P128::from_u64(BUS1_TAG_F64_SQ)
                        - beta_pows[2] * a_u
                        - beta_pows[8] * out_u;
                    let mut c0 = [0usize; 8];
                    let mut c1 = [0usize; 8];
                    let mut c2 = [0usize; 4];
                    for k in 0..8 {
                        let (p0, p1, p2) = if k < 4 {
                            (cols[9 + 2 * k], cols[9 + 2 * k + 1], None)
                        } else {
                            let b = 17 + 3 * (k - 4);
                            c2[k - 4] = cols[b + 2];
                            (cols[b], cols[b + 1], Some(cols[b + 2]))
                        };
                        c0[k] = p0;
                        c1[k] = p1;
                        let packed = P128::from_u64(k as u64)
                            + P128::from_u64(8) * p_main[cols[1 + k] + r]
                            + p2048 * p_main[p0 + r]
                            + p2p19 * p_main[p1 + r]
                            + p2.map(|c| p2p27 * p_main[c + r]).unwrap_or(P128::ZERO);
                        ln[1 + k][lr] = mult;
                        ld[1 + k][lr] = gamma - P128::from_u64(SEP_FIXED_SQ) - beta * packed;
                    }
                    let xors = [
                        (c0[0], c0[4], cols[29]), (cols[29], c2[3], cols[30]), (c1[0], c1[4], cols[31]),
                        (c0[1], c2[0], cols[32]), (cols[32], c0[5], cols[33]), (c1[1], c1[5], cols[34]),
                        (c0[2], c2[1], cols[35]), (cols[35], c0[6], cols[36]), (c1[2], c1[6], cols[37]),
                        (c0[3], c2[2], cols[38]), (cols[38], c0[7], cols[39]), (c1[3], c1[7], cols[40]),
                    ];
                    for (xi, &(xa, xb, xc)) in xors.iter().enumerate() {
                        ln[9 + xi][lr] = mult;
                        ld[9 + xi][lr] = xor8_tuple(p_main[xa + r], p_main[xb + r], p_main[xc + r]);
                    }
                }
            }
            TableId::F64Reduce => {
                for (lr, r) in (r_start..r_end).enumerate() {
                    let mult = p_main[cols[0] + r];
                    let lo_u = pack8_u64(cols, 1, r);
                    let hi_u = pack8_u64(cols, 9, r);
                    let out_u = pack8_u64(cols, 17 + 24, r);
                    let mut li = 0usize;
                    ln[li][lr] = P128::ZERO - mult;
                    ld[li][lr] = gamma
                        - P128::from_u64(SEP_F64_REDUCE)
                        - beta * lo_u
                        - beta_pows[2] * hi_u
                        - beta_pows[3] * out_u;
                    li += 1;
                    let tb = 17usize;
                    ln[li][lr] = mult;
                    ld[li][lr] = gamma - P128::from_u64(SEP_RED_TOP) - beta * (p_main[cols[9 + 7] + r] + p256 * p_main[cols[tb + 9] + r] + p65536 * p_main[cols[tb + 1] + r]);
                    li += 1;
                    ln[li][lr] = mult;
                    ld[li][lr] = xor8_tuple(p_main[cols[9] + r], p_main[cols[tb + 1] + r], p_main[cols[tb] + r]);
                    li += 1;
                    ln[li][lr] = mult;
                    ld[li][lr] = gamma - P128::from_u64(SEP_RED_STEP) - beta * (p_main[cols[tb] + r] + p256 * p_main[cols[tb + 2] + r] + p65536 * p_main[cols[tb + 10] + r]);
                    li += 1;
                    for m in 1..7 {
                        ln[li][lr] = mult;
                        ld[li][lr] = gamma - P128::from_u64(SEP_RED_STEP) - beta * (p_main[cols[9 + m] + r] + p256 * p_main[cols[tb + 2 + m] + r] + p65536 * p_main[cols[tb + 10 + m] + r]);
                        li += 1;
                    }
                    ln[li][lr] = mult;
                    ld[li][lr] = xor8_tuple(p_main[cols[1] + r], p_main[cols[tb + 2] + r], p_main[cols[tb + 24] + r]);
                    li += 1;
                    for m in 1..8 {
                        ln[li][lr] = mult;
                        ld[li][lr] = xor8_tuple(p_main[cols[tb + 2 + m] + r], p_main[cols[tb + 10 + m - 1] + r], p_main[cols[tb + 17 + m - 1] + r]);
                        li += 1;
                        ln[li][lr] = mult;
                        ld[li][lr] = xor8_tuple(p_main[cols[1 + m] + r], p_main[cols[tb + 17 + m - 1] + r], p_main[cols[tb + 24 + m] + r]);
                        li += 1;
                    }
                    debug_assert_eq!(li, 25);
                }
            }
            TableId::U64Op => {
                for (lr, r) in (r_start..r_end).enumerate() {
                    let act = p_main[cols[0] + r];
                    let kind = P128::from_u64(4) * act
                        - P128::from_u64(4) * p_main[cols[1] + r]
                        - P128::from_u64(3) * p_main[cols[2] + r]
                        - P128::TWO * p_main[cols[3] + r]
                        - p_main[cols[4] + r];
                    let out0 = p_main[cols[8] + r] + p_main[cols[9] + r];
                    ln[0][lr] = P128::ZERO - act;
                    ld[0][lr] = gamma
                        - P128::from_u64(SEP_BUS1)
                        - beta * P128::from_u64(BUS1_TAG_U64_OP)
                        - beta_pows[2] * p_main[cols[5] + r]
                        - beta_pows[4] * kind
                        - beta_pows[5] * p_main[cols[6] + r]
                        - beta_pows[8] * out0
                        - beta_pows[11] * p_main[cols[7] + r];
                    for p in 0..4 {
                        ln[1 + p][lr] = act;
                        ld[1 + p][lr] = xor8_tuple(
                            p_main[cols[11 + 2 * p] + r],
                            p_main[cols[11 + 2 * p + 1] + r],
                            p_main[cols[19 + p] + r],
                        );
                    }
                }
            }
            TableId::Shift64 => {
                let p2p70 = P128::from_u128(1u128 << 70);
                let p2p79 = P128::from_u128(1u128 << 79);
                let p2p88 = P128::from_u128(1u128 << 88);
                let p2p96 = P128::from_u128(1u128 << 96);
                for (lr, r) in (r_start..r_end).enumerate() {
                    let act = p_main[cols[0] + r];
                    ln[0][lr] = P128::ZERO - act;
                    ld[0][lr] = gamma
                        - P128::from_u64(SEP_BUS1)
                        - beta * P128::from_u64(BUS1_TAG_SHIFT64)
                        - beta_pows[2] * p_main[cols[53] + r]
                        - beta_pows[4] * p_main[cols[52] + r]
                        - beta_pows[5] * p_main[cols[54] + r]
                        - beta_pows[6] * p_main[cols[55] + r]
                        - beta_pows[8] * p_main[cols[56] + r]
                        - beta_pows[9] * p_main[cols[57] + r]
                        - beta_pows[11] * p_main[cols[1] + r];
                    let packed_sh = p_main[cols[1] + r]
                        + p_2p6 * p_main[cols[2] + r]
                        + p2p70 * p_main[cols[3] + r]
                        + p2p79 * p_main[cols[4] + r]
                        + p2p88 * p_main[cols[5] + r]
                        + p2p96 * p_main[cols[6] + r];
                    ln[1][lr] = act;
                    ld[1][lr] = gamma - P128::from_u64(SEP_SHIFT_CONST) - beta * packed_sh;
                    for p in 0..4 {
                        ln[2 + p][lr] = act;
                        ld[2 + p][lr] = xor8_tuple(p_main[cols[7 + 2 * p] + r], p_main[cols[7 + 2 * p + 1] + r], p_main[cols[41 + p] + r]);
                        ln[6 + p][lr] = act;
                        ld[6 + p][lr] = xor8_tuple(p_main[cols[15 + 2 * p] + r], p_main[cols[15 + 2 * p + 1] + r], p_main[cols[45 + p] + r]);
                    }
                    let lo_cmp = p_main[cols[39] + r] + p256 - p_main[cols[3] + r];
                    let hi_cmp = p_main[cols[40] + r] + p256 - p_main[cols[4] + r];
                    ln[10][lr] = act;
                    ld[10][lr] = xor8_tuple(p_main[cols[39] + r], lo_cmp, p_main[cols[49] + r]);
                    ln[11][lr] = act;
                    ld[11][lr] = xor8_tuple(p_main[cols[40] + r], hi_cmp, p_main[cols[50] + r]);
                }
            }
        }
    });

    (num, den)
}

// ============================================================================
// TableSumcheck (17 rounds, degree <= 13)
// ============================================================================

struct ActiveSegSumcheck {
    tid: TableId,
    tau: usize,
    deg: usize,
    alpha_pows: Vec<P128>,
    cols: Vec<Vec<P128>>, // [n_constr_cols][cur_rows]
    collapsed_eval: Option<P128>,
}

fn build_active_segs(layout: &VmS2Layout, p_main: &[P128], alpha_air: P128) -> Vec<ActiveSegSumcheck> {
    let mut vm_segs: Vec<&crate::layout::SegLayout> = layout.segs_of(TableId::MicroVm).collect();
    vm_segs.sort_by_key(|s| s.seg_idx);
    let vm_seg_lookup: std::collections::HashMap<usize, usize> =
        vm_segs.iter().enumerate().map(|(i, s)| (s.seg_idx, i)).collect();

    let mut cur_alpha = P128::ONE;
    let mut plans = Vec::new();
    for seg in &layout.segments {
        let tid = TableId::ALL[seg.table_id];
        let n_c = constrained_table_num_constraints(tid);
        if n_c == 0 {
            continue;
        }
        let mut alpha_pows = Vec::with_capacity(n_c);
        for _ in 0..n_c {
            alpha_pows.push(cur_alpha);
            cur_alpha *= alpha_air;
        }
        plans.push((seg, tid, alpha_pows));
    }

    plans
        .into_par_iter()
        .map(|(seg, tid, alpha_pows)| {
            let cols: Vec<Vec<P128>> = match tid {
                TableId::PubIoMult | TableId::F192Sq | TableId::F64Mul => {
                    vec![p_main[seg.col_offsets[0]..seg.col_offsets[0] + seg.rows].to_vec()]
                }
                TableId::KeccakS2 => KEC_CONSTR_COLS
                    .par_iter()
                    .map(|&c| p_main[seg.col_offsets[c]..seg.col_offsets[c] + seg.rows].to_vec())
                    .collect(),
                TableId::MemLog => MEMLOG_CONSTR_COLS_13
                    .par_iter()
                    .map(|&c| p_main[seg.col_offsets[c]..seg.col_offsets[c] + seg.rows].to_vec())
                    .collect(),
                TableId::U64Op => U64OP_CONSTR_COLS
                    .par_iter()
                    .map(|&c| p_main[seg.col_offsets[c]..seg.col_offsets[c] + seg.rows].to_vec())
                    .collect(),
                TableId::Shift64 => SHIFT64_CONSTR_COLS_48
                    .par_iter()
                    .map(|&c| p_main[seg.col_offsets[c]..seg.col_offsets[c] + seg.rows].to_vec())
                    .collect(),
                TableId::MicroVm => {
                    let cur_cols: Vec<Vec<P128>> = (0..VM_N_CUR_COLS)
                        .into_par_iter()
                        .map(|c| p_main[seg.col_offsets[c]..seg.col_offsets[c] + seg.rows].to_vec())
                        .collect();
                    let vsi = vm_seg_lookup[&seg.seg_idx];
                    let next_seg = if vsi + 1 < vm_segs.len() { Some(vm_segs[vsi + 1]) } else { None };
                    let next_cols: Vec<Vec<P128>> = VM_STATE_COLS
                        .par_iter()
                        .map(|&sc| {
                            let mut nc = Vec::with_capacity(seg.rows);
                            let off = seg.col_offsets[sc];
                            nc.extend_from_slice(&p_main[off + 1..off + seg.rows]);
                            let last = if let Some(ns) = next_seg {
                                p_main[ns.col_offsets[sc]]
                            } else if sc == 1 {
                                P128::ONE
                            } else {
                                P128::ZERO
                            };
                            nc.push(last);
                            nc
                        })
                        .collect();
                    let mut v = cur_cols;
                    v.extend(next_cols);
                    v
                }
                _ => unreachable!(),
            };
            ActiveSegSumcheck {
                tid,
                tau: seg.tau,
                deg: constrained_table_deg(tid),
                alpha_pows,
                cols,
                collapsed_eval: None,
            }
        })
        .collect()
}

#[inline]
fn eval_seg_row_by_tid(
    tid: TableId,
    vals: &[P128],
    r_idx: usize,
    round: usize,
    r_sc_prefix: &[P128],
    alpha_pows: &[P128],
) -> P128 {
    match tid {
        TableId::PubIoMult => {
            // active_pad = 0 for r in 0..10, 1 for r in 10..16 (when round == 0..4).
            let active_pad = if round == 0 {
                if r_idx >= 10 { P128::ONE } else { P128::ZERO }
            } else {
                // Evaluate multilinear eq_const_10..16 at r_sc_prefix[0..round] + r_idx
                let mut w = P128::ZERO;
                for idx in 10..16usize {
                    if (idx >> round) == r_idx {
                        w += eq_const_lsb(r_sc_prefix, idx & ((1 << round) - 1));
                    }
                }
                w
            };
            alpha_pows[0] * active_pad * vals[0]
        }
        TableId::F192Sq | TableId::F64Mul => alpha_pows[0] * (vals[0] * (vals[0] - P128::ONE)),
        TableId::KeccakS2 => {
            let sub_hi = r_idx & ((1 << (5usize.saturating_sub(round))) - 1);
            let mut is_io_sub = P128::ZERO;
            let mut is_last_grp = P128::ZERO;
            if round < 5 {
                let mask = (1 << round) - 1;
                for sub in 0..18usize {
                    if (sub >> round) == sub_hi {
                        is_io_sub += eq_const_lsb(r_sc_prefix, sub & mask);
                    }
                }
                for sub in [8usize, 17] {
                    if (sub >> round) == sub_hi {
                        is_last_grp += eq_const_lsb(r_sc_prefix, sub & mask);
                    }
                }
            } else {
                let r5 = &r_sc_prefix[0..5];
                for sub in 0..18usize {
                    is_io_sub += eq_const_lsb(r5, sub);
                }
                is_last_grp = eq_const_lsb(r5, 8) + eq_const_lsb(r5, 17);
            }
            eval_keccak_s2_row(vals, r_idx, is_io_sub, is_last_grp, alpha_pows)
        }
        TableId::MemLog => eval_mem_log_row(vals, alpha_pows),
        TableId::U64Op => eval_u64_op_row(vals, alpha_pows),
        TableId::Shift64 => eval_shift64_row(vals, alpha_pows),
        TableId::MicroVm => eval_microvm_row(vals, alpha_pows),
        _ => unreachable!(),
    }
}

/// Evaluate `eval_seg_row_by_tid` with `round` variable set to `t` (in `0..=deg`) at pair `j`.
fn eval_seg_round_poly(
    seg: &ActiveSegSumcheck,
    round: usize,
    r_sc_prefix: &[P128],
    eq_rem: &[P128], // len = cur_rows/2
    r_air_b: P128,
    w_hi: P128,
) -> [P128; TABLE_SUMCHECK_STEP_DEG] {
    let mut out = [P128::ZERO; TABLE_SUMCHECK_STEP_DEG];
    if round >= seg.tau {
        let c_val = seg.collapsed_eval.unwrap() * w_hi;
        let eq0 = P128::ONE - r_air_b;
        let eq_diff = r_air_b - eq0;
        // t = 0: eq0 * 1 * c_val; t = 2..=13: (eq0 + t*eq_diff) * (1 - t) * c_val
        out[0] = eq0 * c_val;
        for idx in 1..TABLE_SUMCHECK_STEP_DEG {
            let t = idx + 1;
            let tp = P128::from_u64(t as u64);
            out[idx] = (eq0 + tp * eq_diff) * (P128::ONE - tp) * c_val;
        }
        return out;
    }

    let step_deg = seg.deg + 1;
    let cur_pairs = seg.cols[0].len() / 2;
    let ncols = seg.cols.len();
    let eq0 = P128::ONE - r_air_b;
    let eq_diff = r_air_b - eq0;

    if step_deg < TABLE_SUMCHECK_STEP_DEG {
        // Low-degree tables (`deg <= 3`, `step_deg <= 4`): accumulate `[0..=step_deg]` across all pairs
        // and extrapolate `[4..=13]` ONCE per segment instead of per pair!
        let eval_low_pair = |j: usize| -> [P128; 5] {
            let mut small = [P128::ZERO; 5];
            let eqw = eq_rem[j] * w_hi;
            if eqw.is_zero() {
                return small;
            }
            let mut r0 = [P128::ZERO; VM_N_SC_COLS];
            let mut rd = [P128::ZERO; VM_N_SC_COLS];
            for c in 0..ncols {
                let v0 = seg.cols[c][2 * j];
                let v1 = seg.cols[c][2 * j + 1];
                r0[c] = v0;
                rd[c] = v1 - v0;
            }
            match seg.tid {
                TableId::PubIoMult => {
                    let mut sub_w = [P128::ZERO; 2];
                    for bit in 0..2 {
                        let mut w = P128::ZERO;
                        for idx in 10..16usize {
                            if (idx >> (round + 1)) == j && ((idx >> round) & 1) == bit {
                                w += eq_const_lsb(r_sc_prefix, idx & ((1 << round) - 1));
                            }
                        }
                        sub_w[bit] = w;
                    }
                    let w_diff = sub_w[1] - sub_w[0];
                    for t in 0..=3 {
                        let tp = P128::from_u64(t as u64);
                        let w_t = sub_w[0] + tp * w_diff;
                        let v0_t = r0[0] + tp * rd[0];
                        let c_t = seg.alpha_pows[0] * w_t * v0_t;
                        small[t] = eqw * (eq0 + tp * eq_diff) * c_t;
                    }
                    return small;
                }
                TableId::KeccakS2 if round < 5 => {
                    let mut w_io = [P128::ZERO; 2];
                    let mut w_lg = [P128::ZERO; 2];
                    let mask = (1 << round) - 1;
                    let j_sub = j & ((1 << (4 - round)) - 1);
                    for bit in 0..2 {
                        for sub in 0..18usize {
                            if ((sub >> (round + 1)) == j_sub) && (((sub >> round) & 1) == bit) {
                                w_io[bit] += eq_const_lsb(r_sc_prefix, sub & mask);
                            }
                        }
                        for sub in [8usize, 17] {
                            if ((sub >> (round + 1)) == j_sub) && (((sub >> round) & 1) == bit) {
                                w_lg[bit] += eq_const_lsb(r_sc_prefix, sub & mask);
                            }
                        }
                    }
                    let io_d = w_io[1] - w_io[0];
                    let lg_d = w_lg[1] - w_lg[0];
                    let mut row_t = [P128::ZERO; 9];
                    for t in 0..=3 {
                        let tp = P128::from_u64(t as u64);
                        for c in 0..9 {
                            row_t[c] = r0[c] + tp * rd[c];
                        }
                        let c_t = eval_keccak_s2_row(
                            &row_t,
                            0,
                            w_io[0] + tp * io_d,
                            w_lg[0] + tp * lg_d,
                            &seg.alpha_pows,
                        );
                        small[t] = eqw * (eq0 + tp * eq_diff) * c_t;
                    }
                    return small;
                }
                _ => {}
            }
            let mut row_t = [P128::ZERO; VM_N_SC_COLS];
            for t in 0..=step_deg {
                let tp = P128::from_u64(t as u64);
                for c in 0..ncols {
                    row_t[c] = r0[c] + tp * rd[c];
                }
                let c_t = eval_seg_row_by_tid(seg.tid, &row_t[..ncols], 0, round, r_sc_prefix, &seg.alpha_pows);
                small[t] = eqw * (eq0 + tp * eq_diff) * c_t;
            }
            small
        };

        let small_sum = if cur_pairs >= 256 {
            (0..cur_pairs)
                .into_par_iter()
                .with_min_len(256)
                .fold(
                    || [P128::ZERO; 5],
                    |mut acc, j| {
                        let s = eval_low_pair(j);
                        for i in 0..=step_deg {
                            acc[i] += s[i];
                        }
                        acc
                    },
                )
                .reduce(
                    || [P128::ZERO; 5],
                    |mut a, b| {
                        for i in 0..=step_deg {
                            a[i] += b[i];
                        }
                        a
                    },
                )
        } else {
            let mut acc = [P128::ZERO; 5];
            for j in 0..cur_pairs {
                let s = eval_low_pair(j);
                for i in 0..=step_deg {
                    acc[i] += s[i];
                }
            }
            acc
        };
        out[0] = small_sum[0];
        for idx in 1..TABLE_SUMCHECK_STEP_DEG {
            let t = idx + 1;
            out[idx] = if t <= step_deg {
                small_sum[t]
            } else {
                crate::sumcheck_util::eval_univariate_at(&small_sum[..=step_deg], P128::from_u64(t as u64))
            };
        }
        return out;
    }

    // High-degree MicroVm (`step_deg == 13`): evaluate t = 0 and t = 2..=13 directly!
    let eval_pair = |j: usize| -> [P128; TABLE_SUMCHECK_STEP_DEG] {
        let mut res = [P128::ZERO; TABLE_SUMCHECK_STEP_DEG];
        let eqw = eq_rem[j] * w_hi;
        if eqw.is_zero() {
            return res;
        }
        let mut r0 = [P128::ZERO; VM_N_SC_COLS];
        let mut rd = [P128::ZERO; VM_N_SC_COLS];
        for c in 0..ncols {
            let v0 = seg.cols[c][2 * j];
            let v1 = seg.cols[c][2 * j + 1];
            r0[c] = v0;
            rd[c] = v1 - v0;
        }
        let mut row_t = [P128::ZERO; VM_N_SC_COLS];
        let c0 = eval_microvm_row(&r0[..VM_N_SC_COLS], &seg.alpha_pows);
        res[0] = eqw * eq0 * c0;
        for c in 0..VM_N_SC_COLS {
            row_t[c] = r0[c] + rd[c] + rd[c];
        }
        let mut eq_t = eq0 + eq_diff + eq_diff;
        for idx in 1..TABLE_SUMCHECK_STEP_DEG {
            let c_t = eval_microvm_row(&row_t[..VM_N_SC_COLS], &seg.alpha_pows);
            res[idx] = eqw * eq_t * c_t;
            if idx + 1 < TABLE_SUMCHECK_STEP_DEG {
                for c in 0..VM_N_SC_COLS {
                    row_t[c] += rd[c];
                }
                eq_t += eq_diff;
            }
        }
        res
    };

    if cur_pairs >= 256 {
        out = (0..cur_pairs)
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
            );
    } else {
        for j in 0..cur_pairs {
            let p = eval_pair(j);
            for i in 0..TABLE_SUMCHECK_STEP_DEG {
                out[i] += p[i];
            }
        }
    }
    out
}

pub fn prove_table_sumcheck(
    layout: &VmS2Layout,
    p_main: &[P128],
    sp: &mut SpongeTranscript,
) -> (
    P128,
    Vec<P128>,
    Vec<[P128; TABLE_SUMCHECK_STEP_DEG]>,
    Vec<P128>,
    Vec<P128>,
) {
    let air_ch = sponge_squeeze_many(sp, 1 + MAX_TABLE_TAU);
    let alpha_air = air_ch[0];
    let r_air_sc = air_ch[1..].to_vec();
    let mut segs = build_active_segs(layout, p_main, alpha_air);

    // Precompute `eq_by_tau[rem]` for each distinct remaining depth, and `w_hi_suffix`.
    let mut polys = Vec::with_capacity(MAX_TABLE_TAU);
    let mut r_table_sc = Vec::with_capacity(MAX_TABLE_TAU);
    let mut target = P128::ZERO;
    #[cfg(test)]
    let mut seg_targets = vec![P128::ZERO; segs.len()];

    for round in 0..MAX_TABLE_TAU {
        let rem_hi = MAX_TABLE_TAU - 1 - round;
        let mut w_hi_by_tau = [P128::ONE; MAX_TABLE_TAU + 1];
        for tau in 0..=MAX_TABLE_TAU {
            let mut w = P128::ONE;
            let start = tau.max(round + 1);
            for k in start..MAX_TABLE_TAU {
                w *= P128::ONE - r_air_sc[k];
            }
            w_hi_by_tau[tau] = w;
        }
        // Build `eq_rem` for each active tau > round.
        let mut eq_cache: Vec<Option<Vec<P128>>> = vec![None; MAX_TABLE_TAU + 1];
        for s in &segs {
            if round < s.tau && eq_cache[s.tau].is_none() {
                eq_cache[s.tau] = Some(eval_eq_lsb(&r_air_sc[round + 1..s.tau], P128::ONE));
            }
        }

        let eq_prefix = eq_eval(&r_air_sc[..round], &r_table_sc[..round]);
        let seg_polys: Vec<[P128; TABLE_SUMCHECK_STEP_DEG]> = segs
            .par_iter()
            .map(|s| {
                let (eq_rem, w_scale): (&[P128], P128) = if round < s.tau {
                    (eq_cache[s.tau].as_ref().unwrap().as_slice(), eq_prefix * w_hi_by_tau[s.tau])
                } else {
                    (&[], w_hi_by_tau[s.tau])
                };
                eval_seg_round_poly(s, round, &r_table_sc, eq_rem, r_air_sc[round], w_scale)
            })
            .collect();
        let mut poly_r = [P128::ZERO; TABLE_SUMCHECK_STEP_DEG];
        for sp in &seg_polys {
            for i in 0..TABLE_SUMCHECK_STEP_DEG {
                poly_r[i] += sp[i];
            }
        }
        let _ = rem_hi;
        let r = sp.step_absorb_scalars_and_squeeze_1(&poly_r);
        target = verify_sumcheck_step(&poly_r, target, r);
        #[cfg(test)]
        for (si, sp) in seg_polys.iter().enumerate() {
            seg_targets[si] = verify_sumcheck_step(sp, seg_targets[si], r);
        }
        polys.push(poly_r);
        r_table_sc.push(r);

        // Fold all active segments in-place by `r` (or update collapsed_eval by `1 - r`)
        segs.par_iter_mut().enumerate().for_each(|(si, s)| {
            if round < s.tau {
                s.cols.par_iter_mut().for_each(|col| {
                    let half = col.len() / 2;
                    for j in 0..half {
                        let v0 = col[2 * j];
                        col[j] = v0 + r * (col[2 * j + 1] - v0);
                    }
                    col.truncate(half);
                });
                if round + 1 == s.tau {
                    let row: Vec<P128> = s.cols.iter().map(|c| c[0]).collect();
                    let raw_c = eval_seg_row_by_tid(
                        s.tid,
                        &row,
                        0,
                        s.tau,
                        &r_table_sc,
                        &s.alpha_pows,
                    );
                    let ce = eq_eval(&r_air_sc[..s.tau], &r_table_sc) * raw_c;
                    #[cfg(test)]
                    assert_eq!(
                        seg_targets[si],
                        ce * w_hi_by_tau[s.tau],
                        "TableSumcheck mismatch on {:?} (tau={}) at collapse round {round}",
                        s.tid,
                        s.tau
                    );
                    s.collapsed_eval = Some(ce);
                }
            } else {
                let c = s.collapsed_eval.as_mut().unwrap();
                let eq_b = r_air_sc[round] * r + (P128::ONE - r_air_sc[round]) * (P128::ONE - r);
                *c *= eq_b * (P128::ONE - r);
                #[cfg(test)]
                assert_eq!(
                    seg_targets[si],
                    *c * w_hi_by_tau[round + 1],
                    "TableSumcheck mismatch on {:?} (tau={}) at post-collapse round {round}",
                    s.tid,
                    s.tau
                );
            }
            let _ = si;
        });
    }

    let mut table_col_evals = Vec::with_capacity(expected_table_col_evals_len(layout));
    for s in &segs {
        for c in &s.cols {
            debug_assert_eq!(c.len(), 1);
            table_col_evals.push(c[0]);
        }
    }
    sp.step_absorb_scalars(&table_col_evals);

    // Sanity self-check
    let ver_rhs = eval_all_tables_at_point(layout, &table_col_evals, &r_air_sc, &r_table_sc, alpha_air)
        .expect("prover TableSumcheck self-check failed");
    assert_eq!(target, ver_rhs, "TableSumcheck final claim mismatch");

    (alpha_air, r_air_sc, polys, table_col_evals, r_table_sc)
}

pub fn eval_all_tables_at_point(
    layout: &VmS2Layout,
    table_col_evals: &[P128],
    r_air_sc: &[P128],
    r_table_sc: &[P128],
    alpha_air: P128,
) -> Result<P128, &'static str> {
    if table_col_evals.len() != expected_table_col_evals_len(layout) {
        return Err("table_col_evals len mismatch");
    }
    let eq_full = eq_eval(r_air_sc, r_table_sc);
    let mut cur_alpha = P128::ONE;
    let mut off = 0usize;
    let mut sum = P128::ZERO;

    for seg in &layout.segments {
        let tid = TableId::ALL[seg.table_id];
        let n_c = constrained_table_num_constraints(tid);
        if n_c == 0 {
            continue;
        }
        let ncols = constrained_table_col_count(tid);
        let vals = &table_col_evals[off..off + ncols];
        off += ncols;

        let mut alpha_pows = Vec::with_capacity(n_c);
        for _ in 0..n_c {
            alpha_pows.push(cur_alpha);
            cur_alpha *= alpha_air;
        }
        let raw_c = eval_seg_row_by_tid(tid, vals, 0, seg.tau, &r_table_sc[..seg.tau], &alpha_pows);
        let mut w_hi = P128::ONE;
        for k in seg.tau..MAX_TABLE_TAU {
            w_hi *= P128::ONE - r_table_sc[k];
        }
        sum += raw_c * w_hi;
    }
    Ok(eq_full * sum)
}

// ============================================================================
// Unified EvalSumcheck Linear Accumulator (Shared by Prover & Verifier!)
// ============================================================================

trait EvalAccumulator {
    fn add_main_seg_at_point(&mut self, col_off: usize, tau: usize, r_pt: &[P128], w: P128);
    fn add_main_seg_shifted(&mut self, col_off: usize, tau: usize, r_pt: &[P128], w: P128);
    fn add_main_cell(&mut self, idx: usize, w: P128);
    fn add_fixed_slice(&mut self, fixed_off: usize, tau: usize, r_pt: &[P128], w: P128);
    fn add_aux_slice(&mut self, aux_off: usize, tau: usize, r_pt: &[P128], w: P128);
    fn add_aux_keccak_ip(&mut self, aux_off: usize, w: P128, eq_z_lo: &[P128]);
    fn add_const(&mut self, c: P128);
}

struct ProverEvalAcc {
    r_table_ptr: usize,
    r_logup_ptr: usize,
    main_cols: std::collections::HashMap<usize, (usize, P128, P128, P128)>,
    main_cells: Vec<(usize, P128)>,
    w_fixed: Vec<P128>,
    w_aux: Vec<P128>,
    const_sum: P128,
}

impl ProverEvalAcc {
    fn new(r_table_sc: &[P128], r_logup: &[P128]) -> Self {
        Self {
            r_table_ptr: r_table_sc.as_ptr() as usize,
            r_logup_ptr: r_logup.as_ptr() as usize,
            main_cols: std::collections::HashMap::with_capacity(2048),
            main_cells: Vec::with_capacity(256),
            w_fixed: vec![P128::ZERO; 1 << FIXED_VARS],
            w_aux: vec![P128::ZERO; AUX_LEN],
            const_sum: P128::ZERO,
        }
    }

    fn build_w_main(&self, r_table_sc: &[P128], r_logup: &[P128]) -> Vec<P128> {
        let mut need_t = [false; MAX_TABLE_TAU + 1];
        let mut need_l = [false; MAX_TABLE_TAU + 1];
        let mut blocks: Vec<(usize, usize, usize, P128, P128, P128)> =
            Vec::with_capacity(self.main_cols.len());
        for (&col_off, &(tau, wt, ws, wl)) in &self.main_cols {
            if wt.is_zero() && ws.is_zero() && wl.is_zero() {
                continue;
            }
            assert!(tau >= 4 && tau <= MAX_TABLE_TAU);
            let rows = 1usize << tau;
            assert_eq!(col_off & 15, 0);
            if !wt.is_zero() || !ws.is_zero() {
                need_t[tau] = true;
            }
            if !wl.is_zero() {
                need_l[tau] = true;
            }
            blocks.push((col_off, rows, tau, wt, ws, wl));
        }
        blocks.sort_unstable_by_key(|b| b.0);
        assert!(blocks.len() < u16::MAX as usize);

        let eq_t: Vec<Option<Vec<P128>>> = (0..=MAX_TABLE_TAU)
            .into_par_iter()
            .map(|tau| need_t[tau].then(|| eval_eq_lsb(&r_table_sc[..tau], P128::ONE)))
            .collect();
        let eq_l: Vec<Option<Vec<P128>>> = (0..=MAX_TABLE_TAU)
            .into_par_iter()
            .map(|tau| need_l[tau].then(|| eval_eq_lsb(&r_logup[..tau], P128::ONE)))
            .collect();

        let mut lut = vec![u16::MAX; MAIN_LEN >> 4];
        for (bi, &(col_off, rows, ..)) in blocks.iter().enumerate() {
            lut[(col_off >> 4)..((col_off + rows) >> 4)].fill(bi as u16);
        }

        let mut w_main: Vec<P128> = (0..MAIN_LEN)
            .into_par_iter()
            .with_min_len(8192)
            .map(|idx| {
                let bi = lut[idx >> 4];
                if bi == u16::MAX {
                    return P128::ZERO;
                }
                let (col_off, _, tau, wt, ws, wl) = blocks[bi as usize];
                let r = idx - col_off;
                let mut v = P128::ZERO;
                if !wt.is_zero() {
                    v += wt * eq_t[tau].as_ref().unwrap()[r];
                }
                if !ws.is_zero() && r > 0 {
                    v += ws * eq_t[tau].as_ref().unwrap()[r - 1];
                }
                if !wl.is_zero() {
                    v += wl * eq_l[tau].as_ref().unwrap()[r];
                }
                v
            })
            .collect();

        for &(idx, w) in &self.main_cells {
            w_main[idx] += w;
        }
        w_main
    }
}

impl EvalAccumulator for ProverEvalAcc {
    fn add_main_seg_at_point(&mut self, col_off: usize, tau: usize, r_pt: &[P128], w: P128) {
        if w.is_zero() {
            return;
        }
        let e = self
            .main_cols
            .entry(col_off)
            .or_insert((tau, P128::ZERO, P128::ZERO, P128::ZERO));
        debug_assert_eq!(e.0, tau);
        let ptr = r_pt.as_ptr() as usize;
        if ptr == self.r_table_ptr {
            e.1 += w;
        } else if ptr == self.r_logup_ptr {
            e.3 += w;
        } else {
            panic!("unexpected r_pt slice in ProverEvalAcc::add_main_seg_at_point");
        }
    }
    fn add_main_seg_shifted(&mut self, col_off: usize, tau: usize, r_pt: &[P128], w: P128) {
        if w.is_zero() {
            return;
        }
        assert_eq!(r_pt.as_ptr() as usize, self.r_table_ptr);
        let e = self
            .main_cols
            .entry(col_off)
            .or_insert((tau, P128::ZERO, P128::ZERO, P128::ZERO));
        debug_assert_eq!(e.0, tau);
        e.2 += w;
    }
    fn add_main_cell(&mut self, idx: usize, w: P128) {
        if !w.is_zero() {
            self.main_cells.push((idx, w));
        }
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
    fn add_const(&mut self, c: P128) {
        self.const_sum += c;
    }
}

struct VerifierEvalAcc<'a> {
    r_eval: &'a [P128],
    w_fixed_val: P128,
    w_main_val: P128,
    w_aux_val: P128,
    const_sum: P128,
}

impl<'a> VerifierEvalAcc<'a> {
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

impl<'a> EvalAccumulator for VerifierEvalAcc<'a> {
    fn add_main_seg_at_point(&mut self, col_off: usize, tau: usize, r_pt: &[P128], w: P128) {
        if w.is_zero() {
            return;
        }
        let e = eq_eval(&r_pt[..tau], &self.r_eval[..tau]);
        let hi = eq_const_lsb(&self.r_eval[tau..MAIN_VARS], col_off >> tau);
        self.w_main_val += w * e * hi;
    }
    fn add_main_seg_shifted(&mut self, col_off: usize, tau: usize, r_pt: &[P128], w: P128) {
        if w.is_zero() {
            return;
        }
        let e = eval_shifted_eq(&r_pt[..tau], &self.r_eval[..tau]);
        let hi = eq_const_lsb(&self.r_eval[tau..MAIN_VARS], col_off >> tau);
        self.w_main_val += w * e * hi;
    }
    fn add_main_cell(&mut self, idx: usize, w: P128) {
        if w.is_zero() {
            return;
        }
        self.w_main_val += w * eq_const_lsb(self.r_eval, idx);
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
    fn add_const(&mut self, c: P128) {
        self.const_sum += c;
    }
}

/// Accumulate ALL EvalSumcheck linear terms (shared identically by prover and verifier!).
#[allow(clippy::too_many_arguments)]
fn accumulate_eval_terms<A: EvalAccumulator>(
    acc: &mut A,
    layout: &VmS2Layout,
    gkr_out: &KeccakGkrOutput,
    pub_io: &[u64; 16],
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
    mut batch_pow: P128,
) {
    // 1. TableSumcheck `table_col_evals`
    let mut vm_segs: Vec<&crate::layout::SegLayout> = layout.segs_of(TableId::MicroVm).collect();
    vm_segs.sort_by_key(|s| s.seg_idx);
    let vm_seg_lookup: std::collections::HashMap<usize, usize> =
        vm_segs.iter().enumerate().map(|(i, s)| (s.seg_idx, i)).collect();

    for seg in &layout.segments {
        let tid = TableId::ALL[seg.table_id];
        let cols: &[usize] = match tid {
            TableId::PubIoMult | TableId::F192Sq | TableId::F64Mul => &[0],
            TableId::KeccakS2 => &KEC_CONSTR_COLS,
            TableId::MemLog => &MEMLOG_CONSTR_COLS_13,
            TableId::U64Op => &U64OP_CONSTR_COLS,
            TableId::Shift64 => &SHIFT64_CONSTR_COLS_48,
            TableId::MicroVm => {
                for c in 0..VM_N_CUR_COLS {
                    acc.add_main_seg_at_point(seg.col_offsets[c], seg.tau, r_table_sc, batch_pow);
                    batch_pow *= gamma_eval;
                }
                let vsi = vm_seg_lookup[&seg.seg_idx];
                let next_seg = if vsi + 1 < vm_segs.len() { Some(vm_segs[vsi + 1]) } else { None };
                let eq_last = eq_const_lsb(&r_table_sc[..seg.tau], seg.rows - 1);
                for &sc in &VM_STATE_COLS {
                    acc.add_main_seg_shifted(seg.col_offsets[sc], seg.tau, r_table_sc, batch_pow);
                    if let Some(ns) = next_seg {
                        acc.add_main_cell(ns.col_offsets[sc], batch_pow * eq_last);
                    } else if sc == 1 {
                        acc.add_const(batch_pow * eq_last);
                    }
                    batch_pow *= gamma_eval;
                }
                continue;
            }
            _ => continue,
        };
        for &c in cols {
            acc.add_main_seg_at_point(seg.col_offsets[c], seg.tau, r_table_sc, batch_pow);
            batch_pow *= gamma_eval;
        }
    }

    // 2. MicroVm Initial State (`seg 0, row 0`: ts = 1, others = 0) & Final Halt (`seg 4, last`: halted = 1)
    let seg0 = vm_segs[0];
    for &sc in &VM_STATE_COLS {
        acc.add_main_cell(seg0.col_offsets[sc], batch_pow);
        if sc == 40 {
            acc.add_const(P128::ZERO - batch_pow); // ts[0] == 1
        }
        batch_pow *= gamma_eval;
    }
    let seg_last = vm_segs[vm_segs.len() - 1];
    acc.add_main_cell(seg_last.col_offsets[1] + seg_last.rows - 1, batch_pow);
    acc.add_const(P128::ZERO - batch_pow); // halted[last] == 1

    // 3. Keccak-GKR <-> P_AUX 16-var Inner Products
    let eq_z_out_lo = eval_eq_lsb(&gkr_out.r_z_out[0..4], P128::ONE);
    let eq_z_in_lo = eval_eq_lsb(&gkr_out.r_z_in[0..4], P128::ONE);
    acc.add_aux_keccak_ip(0, w_bout, &eq_z_out_lo);
    acc.add_aux_keccak_ip(65_536, w_bin, &eq_z_in_lo);

    // 4. LogUp-GKR (`num_claim` and `den_claim`)
    let mut beta_pows = [P128::ONE; 16];
    for i in 1..16 {
        beta_pows[i] = beta_pows[i - 1] * beta;
    }
    let slot_map = build_keccak_slot_map();
    let w_lane_out_all = eval_eq_lsb(&gkr_out.r_lane_out, P128::ONE);
    let w_lane_in_all = eval_eq_lsb(&gkr_out.r_lane_in, P128::ONE);
    let eq_z_out_hi = eval_eq_lsb(&gkr_out.r_z_out[4..Z_VARS], P128::ONE);
    let eq_z_in_hi = eval_eq_lsb(&gkr_out.r_z_in[4..Z_VARS], P128::ONE);
    let p256 = P128::from_u64(256);
    let p65536 = P128::from_u64(65_536);
    let p_2p6 = P128::from_u64(1u64 << 6);
    let p_2p9 = P128::from_u64(1u64 << 9);
    let p_2p12 = P128::from_u64(1u64 << 12);
    let p_2p15 = P128::from_u64(1u64 << 15);
    let p_2p32 = P128::from_u64(1u64 << 32);
    let p_2p48 = P128::from_u64(1u64 << 48);
    let p_inv_65536 = p65536.inv();

    let slice_w = |leaf_off: usize, tau: usize| -> P128 {
        eq_const_prefix_lsb(&r_logup[tau..LOGUP_DEPTH], leaf_off >> tau)
    };
    // Track total sum of `slice_w` over all used slices so padding (`den=1`) is `1 - sum_used_slice_w`!
    let mut sum_used_slice_w = P128::ZERO;

    // 4a. AuxKeccakU16 (`tau = 16`, `u in 0..65536`)
    {
        let sw = slice_w(layout.aux_keccak_u16_leaf_offset, 16);
        sum_used_slice_w += sw;
        let wn = w_num * sw;
        let wd = w_den * sw;
        acc.add_aux_slice(0, 16, r_logup, P128::ZERO - wn);
        acc.add_aux_slice(65_536, 16, r_logup, P128::ZERO - wn * alpha_kec);
        acc.add_const(wd * (gamma - P128::from_u64(SEP_KECCAK_U16)));
        // `-beta * u` = `-beta * sum_{b=0..16} 2^b * r_logup[b]`!
        let u_eval = (0..16)
            .map(|b| P128::from_u64(1u64 << b) * r_logup[b])
            .fold(P128::ZERO, |a, b| a + b);
        acc.add_const(P128::ZERO - wd * beta * u_eval);
    }

    // Helper for segments where all columns in `seg` share the SAME `tau`:
    // accumulates `col_w[c]` scalar weights across all leaves of `seg`, then emits ONE call per nonzero col!
    for seg in &layout.segments {
        let tid = TableId::ALL[seg.table_id];
        let cols = &seg.col_offsets;
        let loffs = &seg.leaf_offsets;
        let tau = seg.tau;
        let mut col_w = vec![P128::ZERO; cols.len()];

        let mut sw_vec = Vec::with_capacity(loffs.len());
        for &lo in loffs {
            let sw = slice_w(lo, tau);
            sum_used_slice_w += sw;
            sw_vec.push(sw);
        }

        let mut seg_const = P128::ZERO;
        let add_pack8_col_w = |col_w: &mut [P128], base: usize, coeff: P128| {
            let mut m = P128::ONE;
            for k in 0..8 {
                col_w[base + k] += coeff * m;
                m *= p256;
            }
        };
        let add_xor8_w = |col_w: &mut [P128], seg_const: &mut P128, wd: P128, ca: usize, cb: usize, cx: usize| {
            *seg_const += wd * (gamma - P128::from_u64(SEP_XOR8));
            col_w[ca] -= wd * beta;
            col_w[cb] -= wd * beta * p256;
            col_w[cx] -= wd * beta * p65536;
        };
        let add_clmul8_w = |col_w: &mut [P128], seg_const: &mut P128, wd: P128, ca: usize, cb: usize, clo: usize, chi: usize| {
            *seg_const += wd * (gamma - P128::from_u64(SEP_CLMUL8));
            col_w[ca] -= wd * beta;
            col_w[cb] -= wd * beta * p256;
            col_w[clo] -= wd * beta * p65536;
            col_w[chi] -= wd * beta * p65536 * p256;
        };

        match tid {
            TableId::Xor8Mult | TableId::Clmul8Mult | TableId::FixedSqMult | TableId::RedStepMult | TableId::RedTopMult | TableId::FixedShiftMult => {
                let sw = sw_vec[0];
                let (f_off, sep) = match tid {
                    TableId::Xor8Mult => (FIXED_OFF_XOR8, SEP_XOR8),
                    TableId::Clmul8Mult => (FIXED_OFF_CLMUL8, SEP_CLMUL8),
                    TableId::FixedSqMult => (FIXED_OFF_SQ, SEP_FIXED_SQ),
                    TableId::RedStepMult => (FIXED_OFF_RED_STEP, SEP_RED_STEP),
                    TableId::RedTopMult => (FIXED_OFF_RED_TOP, SEP_RED_TOP),
                    TableId::FixedShiftMult => (FIXED_OFF_SHIFT, SEP_SHIFT_CONST),
                    _ => unreachable!(),
                };
                col_w[0] -= w_num * sw;
                acc.add_const(w_den * sw * (gamma - P128::from_u64(sep)));
                acc.add_fixed_slice(f_off, tau, r_logup, P128::ZERO - w_den * sw * beta);
            }
            TableId::RomMult => {
                let sw = sw_vec[0];
                col_w[0] -= w_num * sw;
                let wd = w_den * sw;
                acc.add_const(wd * (gamma - P128::from_u64(SEP_ROM)));
                let pc_eval = (0..tau)
                    .map(|b| P128::from_u64(1u64 << b) * r_logup[b])
                    .fold(P128::ZERO, |a, b| a + b);
                acc.add_const(P128::ZERO - wd * beta * pc_eval);
                acc.add_fixed_slice(FIXED_OFF_ROM, tau, r_logup, P128::ZERO - wd * beta_pows[2]);
            }
            TableId::PubIoMult => {
                let sw = sw_vec[0];
                col_w[0] -= w_num * sw;
                let wd = w_den * sw;
                acc.add_const(wd * (gamma - P128::from_u64(SEP_BUS1) - beta * P128::from_u64(BUS1_TAG_PUB_IO)));
                let r_eval_idx = (0..4)
                    .map(|b| P128::from_u64(1u64 << b) * r_logup[b])
                    .fold(P128::ZERO, |a, b| a + b);
                acc.add_const(P128::ZERO - wd * beta_pows[11] * r_eval_idx);
                let eq4 = eval_eq_lsb(&r_logup[..4], P128::ONE);
                let mut pio = P128::ZERO;
                for i in 0..16 {
                    pio += eq4[i] * P128::from_u64(pub_io[i]);
                }
                acc.add_const(P128::ZERO - wd * beta_pows[8] * pio);
            }
            TableId::KeccakS2 => {
                // Leaves 0..42: `AuxKeccakU16` chunks
                let eq_perm_out = eq_eval(&gkr_out.r_inst_out[0..PERM_VARS], &r_logup[5..5 + PERM_VARS]);
                let eq_perm_in = eq_eval(&gkr_out.r_inst_in[0..PERM_VARS], &r_logup[5..5 + PERM_VARS]);
                let eq_sub = eval_eq_lsb(&r_logup[0..5], P128::ONE);
                for c in 0..KECCAK_IO_CHUNKS {
                    let sw = sw_vec[c];
                    let wn = w_num * sw;
                    let wd = w_den * sw;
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
                        // Valid slots have constant `gamma - SEP_KECCAK_U16`, invalid slots have constant `1`!
                        let mut w_valid_sub = P128::ZERO;
                        for sub in 0..32 {
                            if slot_map[sub][c].valid {
                                w_valid_sub += eq_sub[sub];
                            }
                        }
                        acc.add_const(wd * (w_valid_sub * (gamma - P128::from_u64(SEP_KECCAK_U16)) + (P128::ONE - w_valid_sub)));
                        col_w[c] -= wd * beta;
                    } else {
                        acc.add_const(wd);
                    }
                }
                // Leaf 42: KeccakIo
                let sw42 = sw_vec[42];
                let wn42 = w_num * sw42;
                let wd42 = w_den * sw42;
                col_w[42] -= wn42;
                acc.add_const(wd42 * (gamma - P128::from_u64(SEP_KECCAK_IO)));
                let perm_eval = (0..PERM_VARS)
                    .map(|b| P128::from_u64(1u64 << b) * r_logup[5 + b])
                    .fold(P128::ZERO, |a, b| a + b);
                acc.add_const(P128::ZERO - wd42 * beta * perm_eval);
                let is_out_eval: P128 = (9..18).map(|sub| eq_sub[sub]).fold(P128::ZERO, |a, b| a + b);
                let grp_eval: P128 = (0..18)
                    .map(|sub| eq_sub[sub] * P128::from_u64((sub % 9) as u64))
                    .fold(P128::ZERO, |a, b| a + b);
                acc.add_const(P128::ZERO - wd42 * beta_pows[2] * is_out_eval);
                acc.add_const(P128::ZERO - wd42 * beta_pows[3] * grp_eval);
                for j in 0..3 {
                    let bp = beta_pows[4 + j];
                    let b = 4 * j;
                    col_w[b] -= wd42 * bp;
                    col_w[b + 1] -= wd42 * bp * p65536;
                    col_w[b + 2] -= wd42 * bp * p_2p32;
                    col_w[b + 3] -= wd42 * bp * p_2p48;
                }
            }
            TableId::MicroVm => {
                // Leaf 0: ROM
                let (wn0, wd0) = (w_num * sw_vec[0], w_den * sw_vec[0]);
                acc.add_const(wn0);
                col_w[1] -= wn0;
                acc.add_const(wd0 * (gamma - P128::from_u64(SEP_ROM)));
                col_w[0] -= wd0 * beta;
                let b2 = wd0 * beta_pows[2];
                // opcode = 8*(4 - 4*halted - 4*g0 - 3*g1 - 2*g2 - 1*g3) + sb0 + 2*sb1 + 4*sb2
                acc.add_const(P128::ZERO - b2 * P128::from_u64(32));
                col_w[1] += b2 * P128::from_u64(32);
                col_w[20] += b2 * P128::from_u64(32);
                col_w[21] += b2 * P128::from_u64(24);
                col_w[22] += b2 * P128::from_u64(16);
                col_w[23] += b2 * P128::from_u64(8);
                col_w[24] -= b2;
                col_w[25] -= b2 * P128::TWO;
                col_w[26] -= b2 * P128::from_u64(4);
                col_w[27] -= b2 * p_2p6;
                col_w[28] -= b2 * p_2p9;
                col_w[29] -= b2 * p_2p12;
                col_w[30] -= b2 * p_2p15;

                // Leaf 1: SEP_BUS1 (`bus1_act = g2 + g3`)
                let (wn1, wd1) = (w_num * sw_vec[1], w_den * sw_vec[1]);
                col_w[22] += wn1;
                col_w[23] += wn1;
                acc.add_const(wd1 * (gamma - P128::from_u64(SEP_BUS1)));
                col_w[41] -= wd1 * beta;
                for i in 0..9 {
                    col_w[31 + i] -= wd1 * beta_pows[2 + i];
                }
                col_w[30] -= wd1 * beta_pows[11];

                // Leaf 2, 3, 7 (`bus23_act = 1 - halted - g0 - g1 - g2 - g3 - is_mem`)
                for (leaf_idx, lane) in [(2usize, 1usize), (3, 2), (7, 0)] {
                    let (wnl, wdl) = (w_num * sw_vec[leaf_idx], w_den * sw_vec[leaf_idx]);
                    acc.add_const(wnl);
                    col_w[1] -= wnl;
                    col_w[20] -= wnl;
                    col_w[21] -= wnl;
                    col_w[22] -= wnl;
                    col_w[23] -= wnl;
                    col_w[42] -= wnl;
                    acc.add_const(wdl * (gamma - P128::from_u64(SEP_BUS1)));
                    col_w[41] -= wdl * beta;
                    col_w[31 + lane] -= wdl * beta_pows[2];
                    col_w[34 + lane] -= wdl * beta_pows[5];
                    col_w[37 + lane] -= wdl * beta_pows[8];
                }

                // Leaf 4: MemOp
                let (wn4, wd4) = (w_num * sw_vec[4], w_den * sw_vec[4]);
                col_w[42] += wn4;
                acc.add_const(wd4 * (gamma - P128::from_u64(SEP_MEM_OP)));
                col_w[40] -= wd4 * beta;
                col_w[31] -= wd4 * beta_pows[2];
                col_w[32] -= wd4 * beta_pows[3];
                col_w[37] -= wd4 * beta_pows[4];
                col_w[38] -= wd4 * beta_pows[5];
                col_w[39] -= wd4 * beta_pows[6];

                // Leaf 5: KeccakIo
                let (wn5, wd5) = (w_num * sw_vec[5], w_den * sw_vec[5]);
                col_w[43] += wn5;
                acc.add_const(wd5 * (gamma - P128::from_u64(SEP_KECCAK_IO)));
                col_w[34] -= wd5 * beta;
                col_w[31] -= wd5 * beta_pows[2];
                let kgw = wd5 * beta_pows[3] * p_inv_65536;
                col_w[30] -= kgw;
                col_w[35] += kgw;
                col_w[36] += kgw * p256;
                col_w[37] -= wd5 * beta_pows[4];
                col_w[38] -= wd5 * beta_pows[5];
                col_w[39] -= wd5 * beta_pows[6];

                // Leaf 6: KeccakIo XOR8
                let (wn6, wd6) = (w_num * sw_vec[6], w_den * sw_vec[6]);
                col_w[43] += wn6;
                add_xor8_w(&mut col_w, &mut seg_const, wd6, 35, 36, 33);
            }
            TableId::MemInit => {
                let addr_eval = (0..tau)
                    .map(|b| P128::from_u64(1u64 << b) * r_logup[b])
                    .fold(P128::ZERO, |a, b| a + b);
                let (wn0, wd0) = (w_num * sw_vec[0], w_den * sw_vec[0]);
                acc.add_const(wn0);
                acc.add_const(wd0 * (gamma - P128::from_u64(SEP_MEM) - beta * addr_eval));

                let (wn1, wd1) = (w_num * sw_vec[1], w_den * sw_vec[1]);
                acc.add_const(P128::ZERO - wn1);
                acc.add_const(wd1 * (gamma - P128::from_u64(SEP_MEM) - beta * addr_eval));
                col_w[0] -= wd1 * beta_pows[2];
                col_w[1] -= wd1 * beta_pows[3];
                col_w[2] -= wd1 * beta_pows[4];
                col_w[3] -= wd1 * beta_pows[5];
            }
            TableId::MemLog => {
                let (wn0, wd0) = (w_num * sw_vec[0], w_den * sw_vec[0]);
                col_w[0] -= wn0;
                acc.add_const(wd0 * (gamma - P128::from_u64(SEP_MEM)));
                col_w[2] -= wd0 * beta;
                col_w[3] -= wd0 * beta_pows[2];
                col_w[5] -= wd0 * beta_pows[3];
                col_w[6] -= wd0 * beta_pows[4];
                col_w[7] -= wd0 * beta_pows[5];

                let (wn1, wd1) = (w_num * sw_vec[1], w_den * sw_vec[1]);
                col_w[0] += wn1;
                acc.add_const(wd1 * (gamma - P128::from_u64(SEP_MEM)));
                col_w[2] -= wd1 * beta;
                col_w[4] -= wd1 * beta_pows[2];
                col_w[8] -= wd1 * beta_pows[3];
                col_w[9] -= wd1 * beta_pows[4];
                col_w[10] -= wd1 * beta_pows[5];

                let (wn2, wd2) = (w_num * sw_vec[2], w_den * sw_vec[2]);
                col_w[0] -= wn2;
                acc.add_const(wd2 * (gamma - P128::from_u64(SEP_MEM_OP)));
                col_w[4] -= wd2 * beta;
                col_w[1] -= wd2 * beta_pows[2];
                col_w[2] -= wd2 * beta_pows[3];
                col_w[8] -= wd2 * beta_pows[4];
                col_w[9] -= wd2 * beta_pows[5];
                col_w[10] -= wd2 * beta_pows[6];

                let (wn3, wd3) = (w_num * sw_vec[3], w_den * sw_vec[3]);
                col_w[0] += wn3;
                add_xor8_w(&mut col_w, &mut seg_const, wd3, 11, 12, 14);

                let (wn4, wd4) = (w_num * sw_vec[4], w_den * sw_vec[4]);
                col_w[0] += wn4;
                acc.add_const(wd4 * (gamma - P128::from_u64(SEP_XOR8) - beta * (P128::from_u64(248) * p256 + P128::from_u64(248) * p65536)));
                col_w[13] -= wd4 * beta * (P128::ONE + p256);
            }
            TableId::Clmul64 => {
                let mut li = 0usize;
                col_w[0] -= w_num * sw_vec[0];
                let wd0 = w_den * sw_vec[0];
                acc.add_const(wd0 * (gamma - P128::from_u64(SEP_CLMUL64)));
                add_pack8_col_w(&mut col_w, 1, P128::ZERO - wd0 * beta);
                add_pack8_col_w(&mut col_w, 9, P128::ZERO - wd0 * beta_pows[2]);
                let lo_cols = [37, 110, 147, 152, 177, 182, 187, 192];
                let hi_cols = [179, 184, 189, 194, 169, 174, 144, 108];
                let mut m = P128::ONE;
                for k in 0..8 {
                    col_w[lo_cols[k]] -= wd0 * beta_pows[3] * m;
                    col_w[hi_cols[k]] -= wd0 * beta_pows[4] * m;
                    m *= p256;
                }
                li += 1;

                let a_m = [17, 19, 21, 23];
                let b_m = [18, 20, 22, 24];
                let a32 = [[1, 2, 3, 4], a_m, [5, 6, 7, 8]];
                let b32 = [[9, 10, 11, 12], b_m, [13, 14, 15, 16]];
                let mut a16 = [[[0usize; 2]; 3]; 3];
                let mut b16 = [[[0usize; 2]; 3]; 3];
                let mut xcol = 25usize;
                for blk in 0..3 {
                    a16[blk] = [[a32[blk][0], a32[blk][1]], [xcol, xcol + 1], [a32[blk][2], a32[blk][3]]];
                    xcol += 2;
                    b16[blk] = [[b32[blk][0], b32[blk][1]], [xcol, xcol + 1], [b32[blk][2], b32[blk][3]]];
                    xcol += 2;
                }
                let mut clc = 37usize;
                let mut qc = 109usize;
                let mut q16 = [[[0usize; 4]; 3]; 3];
                for blk in 0..3 {
                    for sub_b in 0..3 {
                        let u = a16[blk][sub_b];
                        let v = b16[blk][sub_b];
                        let pairs = [(u[0], v[0]), (u[0], v[1]), (u[1], v[0]), (u[1], v[1])];
                        let mut cl_res = [(0usize, 0usize); 4];
                        for (pi, &(ux, vx)) in pairs.iter().enumerate() {
                            let (lo_c, hi_c) = (clc, clc + 1);
                            clc += 2;
                            cl_res[pi] = (lo_c, hi_c);
                            col_w[0] += w_num * sw_vec[li];
                            add_clmul8_w(&mut col_w, &mut seg_const, w_den * sw_vec[li], ux, vx, lo_c, hi_c);
                            li += 1;
                        }
                        let (l00, h00) = cl_res[0];
                        let (l01, h01) = cl_res[1];
                        let (l10, h10) = cl_res[2];
                        let (l11, h11) = cl_res[3];
                        let (t1, q1, t2, q2) = (qc, qc + 1, qc + 2, qc + 3);
                        qc += 4;
                        q16[blk][sub_b] = [l00, q1, q2, h11];
                        for (xa, xb, xc) in [(h00, l01, t1), (t1, l10, q1), (h01, h10, t2), (t2, l11, q2)] {
                            col_w[0] += w_num * sw_vec[li];
                            add_xor8_w(&mut col_w, &mut seg_const, w_den * sw_vec[li], xa, xb, xc);
                            li += 1;
                        }
                    }
                }
                for k in 0..4 {
                    col_w[0] += w_num * sw_vec[li];
                    add_xor8_w(&mut col_w, &mut seg_const, w_den * sw_vec[li], 1 + k, 5 + k, a_m[k]);
                    li += 1;
                    col_w[0] += w_num * sw_vec[li];
                    add_xor8_w(&mut col_w, &mut seg_const, w_den * sw_vec[li], 9 + k, 13 + k, b_m[k]);
                    li += 1;
                }
                for blk in 0..3 {
                    for k in 0..2 {
                        col_w[0] += w_num * sw_vec[li];
                        add_xor8_w(&mut col_w, &mut seg_const, w_den * sw_vec[li], a16[blk][0][k], a16[blk][2][k], a16[blk][1][k]);
                        li += 1;
                        col_w[0] += w_num * sw_vec[li];
                        add_xor8_w(&mut col_w, &mut seg_const, w_den * sw_vec[li], b16[blk][0][k], b16[blk][2][k], b16[blk][1][k]);
                        li += 1;
                    }
                }
                let mut rc = 145usize;
                let mut r32 = [[0usize; 8]; 3];
                for blk in 0..3 {
                    let ql = q16[blk][0];
                    let qm = q16[blk][1];
                    let qh = q16[blk][2];
                    let (v0, u0, r2, w0, r4, v1, u1, r3, w1, r5) =
                        (rc, rc + 1, rc + 2, rc + 3, rc + 4, rc + 5, rc + 6, rc + 7, rc + 8, rc + 9);
                    rc += 10;
                    for (xa, xb, xc) in [
                        (ql[2], qh[0], v0), (ql[0], qm[0], u0), (v0, u0, r2), (qm[2], qh[2], w0), (v0, w0, r4),
                        (ql[3], qh[1], v1), (ql[1], qm[1], u1), (v1, u1, r3), (qm[3], qh[3], w1), (v1, w1, r5),
                    ] {
                        col_w[0] += w_num * sw_vec[li];
                        add_xor8_w(&mut col_w, &mut seg_const, w_den * sw_vec[li], xa, xb, xc);
                        li += 1;
                    }
                    r32[blk] = [ql[0], ql[1], r2, r3, r4, r5, qh[2], qh[3]];
                }
                for j in 0..4 {
                    let (w, u, o4, z, o8) = (rc, rc + 1, rc + 2, rc + 3, rc + 4);
                    rc += 5;
                    for (xa, xb, xc) in [
                        (r32[0][4 + j], r32[2][j], w),
                        (r32[0][j], r32[1][j], u),
                        (w, u, o4),
                        (r32[1][4 + j], r32[2][4 + j], z),
                        (w, z, o8),
                    ] {
                        col_w[0] += w_num * sw_vec[li];
                        add_xor8_w(&mut col_w, &mut seg_const, w_den * sw_vec[li], xa, xb, xc);
                        li += 1;
                    }
                }
            }
            TableId::Xor64 => {
                col_w[0] -= w_num * sw_vec[0];
                let wd0 = w_den * sw_vec[0];
                acc.add_const(wd0 * (gamma - P128::from_u64(SEP_BUS1) - beta * P128::from_u64(BUS1_TAG_XOR64)));
                add_pack8_col_w(&mut col_w, 1, P128::ZERO - wd0 * beta_pows[2]);
                add_pack8_col_w(&mut col_w, 9, P128::ZERO - wd0 * beta_pows[5]);
                add_pack8_col_w(&mut col_w, 17, P128::ZERO - wd0 * beta_pows[8]);
                for k in 0..8 {
                    col_w[0] += w_num * sw_vec[1 + k];
                    add_xor8_w(&mut col_w, &mut seg_const, w_den * sw_vec[1 + k], 1 + k, 9 + k, 17 + k);
                }
            }
            TableId::F192Mul => {
                let mut li = 0usize;
                col_w[0] -= w_num * sw_vec[0];
                let wd0 = w_den * sw_vec[0];
                acc.add_const(wd0 * (gamma - P128::from_u64(SEP_BUS1) - beta * P128::from_u64(BUS1_TAG_F192_MUL)));
                add_pack8_col_w(&mut col_w, 1, P128::ZERO - wd0 * beta_pows[2]);
                add_pack8_col_w(&mut col_w, 9, P128::ZERO - wd0 * beta_pows[3]);
                add_pack8_col_w(&mut col_w, 17, P128::ZERO - wd0 * beta_pows[4]);
                add_pack8_col_w(&mut col_w, 25, P128::ZERO - wd0 * beta_pows[5]);
                add_pack8_col_w(&mut col_w, 33, P128::ZERO - wd0 * beta_pows[6]);
                add_pack8_col_w(&mut col_w, 41, P128::ZERO - wd0 * beta_pows[7]);
                add_pack8_col_w(&mut col_w, 289 + 24, P128::ZERO - wd0 * beta_pows[8]);
                add_pack8_col_w(&mut col_w, 321 + 24, P128::ZERO - wd0 * beta_pows[9]);
                add_pack8_col_w(&mut col_w, 353 + 24, P128::ZERO - wd0 * beta_pows[10]);
                li += 1;

                let x64_w = |col_w: &mut [P128], seg_const: &mut P128, li: &mut usize, ba: usize, bb: usize, bc: usize| {
                    for k in 0..8 {
                        col_w[0] += w_num * sw_vec[*li];
                        add_xor8_w(col_w, seg_const, w_den * sw_vec[*li], ba + k, bb + k, bc + k);
                        *li += 1;
                    }
                };
                x64_w(&mut col_w, &mut seg_const, &mut li, 1, 9, 49);
                x64_w(&mut col_w, &mut seg_const, &mut li, 25, 33, 57);
                x64_w(&mut col_w, &mut seg_const, &mut li, 1, 17, 65);
                x64_w(&mut col_w, &mut seg_const, &mut li, 25, 41, 73);
                x64_w(&mut col_w, &mut seg_const, &mut li, 9, 17, 81);
                x64_w(&mut col_w, &mut seg_const, &mut li, 33, 41, 89);

                let pa_b = [1, 9, 17, 49, 65, 81];
                let pb_b = [25, 33, 41, 57, 73, 89];
                for pi in 0..6 {
                    col_w[0] += w_num * sw_vec[li];
                    let wd = w_den * sw_vec[li];
                    acc.add_const(wd * (gamma - P128::from_u64(SEP_CLMUL64)));
                    add_pack8_col_w(&mut col_w, pa_b[pi], P128::ZERO - wd * beta);
                    add_pack8_col_w(&mut col_w, pb_b[pi], P128::ZERO - wd * beta_pows[2]);
                    add_pack8_col_w(&mut col_w, 97 + 16 * pi, P128::ZERO - wd * beta_pows[3]);
                    add_pack8_col_w(&mut col_w, 97 + 16 * pi + 8, P128::ZERO - wd * beta_pows[4]);
                    li += 1;
                }
                for (ba, bb, bc) in [
                    (97, 113, 193), (129, 177, 201), (97, 177, 209), (193, 201, 217), (209, 145, 225), (193, 161, 233),
                    (105, 121, 241), (137, 185, 249), (105, 185, 257), (241, 249, 265), (257, 153, 273), (241, 169, 281),
                ] {
                    x64_w(&mut col_w, &mut seg_const, &mut li, ba, bb, bc);
                }
                for (lo_b, hi_b, tb) in [(217, 265, 289), (225, 273, 321), (233, 281, 353)] {
                    col_w[0] += w_num * sw_vec[li];
                    let wdt = w_den * sw_vec[li];
                    acc.add_const(wdt * (gamma - P128::from_u64(SEP_RED_TOP)));
                    col_w[hi_b + 7] -= wdt * beta;
                    col_w[tb + 9] -= wdt * beta * p256;
                    col_w[tb + 1] -= wdt * beta * p65536;
                    li += 1;

                    col_w[0] += w_num * sw_vec[li];
                    add_xor8_w(&mut col_w, &mut seg_const, w_den * sw_vec[li], hi_b, tb + 1, tb);
                    li += 1;

                    col_w[0] += w_num * sw_vec[li];
                    let wd0s = w_den * sw_vec[li];
                    acc.add_const(wd0s * (gamma - P128::from_u64(SEP_RED_STEP)));
                    col_w[tb] -= wd0s * beta;
                    col_w[tb + 2] -= wd0s * beta * p256;
                    col_w[tb + 10] -= wd0s * beta * p65536;
                    li += 1;

                    for m in 1..7 {
                        col_w[0] += w_num * sw_vec[li];
                        let wds = w_den * sw_vec[li];
                        acc.add_const(wds * (gamma - P128::from_u64(SEP_RED_STEP)));
                        col_w[hi_b + m] -= wds * beta;
                        col_w[tb + 2 + m] -= wds * beta * p256;
                        col_w[tb + 10 + m] -= wds * beta * p65536;
                        li += 1;
                    }
                    col_w[0] += w_num * sw_vec[li];
                    add_xor8_w(&mut col_w, &mut seg_const, w_den * sw_vec[li], lo_b, tb + 2, tb + 24);
                    li += 1;
                    for m in 1..8 {
                        col_w[0] += w_num * sw_vec[li];
                        add_xor8_w(&mut col_w, &mut seg_const, w_den * sw_vec[li], tb + 2 + m, tb + 10 + m - 1, tb + 17 + m - 1);
                        li += 1;
                        col_w[0] += w_num * sw_vec[li];
                        add_xor8_w(&mut col_w, &mut seg_const, w_den * sw_vec[li], lo_b + m, tb + 17 + m - 1, tb + 24 + m);
                        li += 1;
                    }
                }
            }
            TableId::F192MulEk => {
                col_w[0] -= w_num * sw_vec[0];
                let wd0 = w_den * sw_vec[0];
                acc.add_const(wd0 * (gamma - P128::from_u64(SEP_BUS1) - beta * P128::from_u64(BUS1_TAG_F192_MUL_EK)));
                col_w[1] -= wd0 * beta_pows[2];
                col_w[2] -= wd0 * beta_pows[3];
                col_w[3] -= wd0 * beta_pows[4];
                col_w[4] -= wd0 * beta_pows[5];
                col_w[5] -= wd0 * beta_pows[8];
                col_w[6] -= wd0 * beta_pows[9];
                col_w[7] -= wd0 * beta_pows[10];
                for l in 0..3 {
                    col_w[0] += w_num * sw_vec[1 + l];
                    let wd = w_den * sw_vec[1 + l];
                    acc.add_const(wd * (gamma - P128::from_u64(SEP_CLMUL64)));
                    col_w[1 + l] -= wd * beta;
                    col_w[4] -= wd * beta_pows[2];
                    col_w[8 + 2 * l] -= wd * beta_pows[3];
                    col_w[8 + 2 * l + 1] -= wd * beta_pows[4];

                    col_w[0] += w_num * sw_vec[4 + l];
                    let wdr = w_den * sw_vec[4 + l];
                    acc.add_const(wdr * (gamma - P128::from_u64(SEP_F64_REDUCE)));
                    col_w[8 + 2 * l] -= wdr * beta;
                    col_w[8 + 2 * l + 1] -= wdr * beta_pows[2];
                    col_w[5 + l] -= wdr * beta_pows[3];
                }
            }
            TableId::F192Sq => {
                col_w[0] -= w_num * sw_vec[0];
                let wd0 = w_den * sw_vec[0];
                acc.add_const(wd0 * (gamma - P128::from_u64(SEP_BUS1) - beta * P128::from_u64(BUS1_TAG_F192_SQ)));
                col_w[1] -= wd0 * beta_pows[2];
                col_w[2] -= wd0 * beta_pows[3];
                col_w[3] -= wd0 * beta_pows[4];
                col_w[4] -= wd0 * beta_pows[8];
                col_w[5] -= wd0 * beta_pows[9];
                col_w[6] -= wd0 * beta_pows[10];
                let sq_out = [4, 7, 5];
                for l in 0..3 {
                    col_w[0] += w_num * sw_vec[1 + l];
                    let wd = w_den * sw_vec[1 + l];
                    acc.add_const(wd * (gamma - P128::from_u64(SEP_BUS1) - beta * P128::from_u64(BUS1_TAG_F64_SQ)));
                    col_w[1 + l] -= wd * beta_pows[2];
                    col_w[sq_out[l]] -= wd * beta_pows[8];
                }
                col_w[0] += w_num * sw_vec[4];
                let wdx = w_den * sw_vec[4];
                acc.add_const(wdx * (gamma - P128::from_u64(SEP_BUS1) - beta * P128::from_u64(BUS1_TAG_XOR64)));
                col_w[7] -= wdx * beta_pows[2];
                col_w[5] -= wdx * beta_pows[5];
                col_w[6] -= wdx * beta_pows[8];
            }
            TableId::F64Mul => {
                col_w[0] -= w_num * sw_vec[0];
                let wd0 = w_den * sw_vec[0];
                acc.add_const(wd0 * (gamma - P128::from_u64(SEP_BUS1) - beta * P128::from_u64(BUS1_TAG_F64_MUL)));
                col_w[1] -= wd0 * beta_pows[2];
                col_w[2] -= wd0 * beta_pows[5];
                col_w[5] -= wd0 * beta_pows[8];

                col_w[0] += w_num * sw_vec[1];
                let wd1 = w_den * sw_vec[1];
                acc.add_const(wd1 * (gamma - P128::from_u64(SEP_CLMUL64)));
                col_w[1] -= wd1 * beta;
                col_w[2] -= wd1 * beta_pows[2];
                col_w[3] -= wd1 * beta_pows[3];
                col_w[4] -= wd1 * beta_pows[4];

                col_w[0] += w_num * sw_vec[2];
                let wd2 = w_den * sw_vec[2];
                acc.add_const(wd2 * (gamma - P128::from_u64(SEP_F64_REDUCE)));
                col_w[3] -= wd2 * beta;
                col_w[4] -= wd2 * beta_pows[2];
                col_w[5] -= wd2 * beta_pows[3];
            }
            TableId::F64Sq => {
                let p2048 = P128::from_u64(1u64 << 11);
                let p2p19 = P128::from_u64(1u64 << 19);
                let p2p27 = P128::from_u64(1u64 << 27);
                col_w[0] -= w_num * sw_vec[0];
                let wd0 = w_den * sw_vec[0];
                acc.add_const(wd0 * (gamma - P128::from_u64(SEP_BUS1) - beta * P128::from_u64(BUS1_TAG_F64_SQ)));
                add_pack8_col_w(&mut col_w, 1, P128::ZERO - wd0 * beta_pows[2]);
                let out_cols = [30, 31, 33, 34, 36, 37, 39, 40];
                let mut m = P128::ONE;
                for k in 0..8 {
                    col_w[out_cols[k]] -= wd0 * beta_pows[8] * m;
                    m *= p256;
                }
                let mut c0 = [0usize; 8];
                let mut c1 = [0usize; 8];
                let mut c2 = [0usize; 4];
                for k in 0..8 {
                    col_w[0] += w_num * sw_vec[1 + k];
                    let wd = w_den * sw_vec[1 + k];
                    acc.add_const(wd * (gamma - P128::from_u64(SEP_FIXED_SQ) - beta * P128::from_u64(k as u64)));
                    col_w[1 + k] -= wd * beta * P128::from_u64(8);
                    let (p0, p1, p2) = if k < 4 {
                        (9 + 2 * k, 9 + 2 * k + 1, None)
                    } else {
                        let b = 17 + 3 * (k - 4);
                        c2[k - 4] = b + 2;
                        (b, b + 1, Some(b + 2))
                    };
                    c0[k] = p0;
                    c1[k] = p1;
                    col_w[p0] -= wd * beta * p2048;
                    col_w[p1] -= wd * beta * p2p19;
                    if let Some(p2c) = p2 {
                        col_w[p2c] -= wd * beta * p2p27;
                    }
                }
                let xors = [
                    (c0[0], c0[4], 29), (29, c2[3], 30), (c1[0], c1[4], 31),
                    (c0[1], c2[0], 32), (32, c0[5], 33), (c1[1], c1[5], 34),
                    (c0[2], c2[1], 35), (35, c0[6], 36), (c1[2], c1[6], 37),
                    (c0[3], c2[2], 38), (38, c0[7], 39), (c1[3], c1[7], 40),
                ];
                for (xi, &(xa, xb, xc)) in xors.iter().enumerate() {
                    col_w[0] += w_num * sw_vec[9 + xi];
                    add_xor8_w(&mut col_w, &mut seg_const, w_den * sw_vec[9 + xi], xa, xb, xc);
                }
            }
            TableId::F64Reduce => {
                let mut li = 0usize;
                col_w[0] -= w_num * sw_vec[0];
                let wd0 = w_den * sw_vec[0];
                acc.add_const(wd0 * (gamma - P128::from_u64(SEP_F64_REDUCE)));
                add_pack8_col_w(&mut col_w, 1, P128::ZERO - wd0 * beta);
                add_pack8_col_w(&mut col_w, 9, P128::ZERO - wd0 * beta_pows[2]);
                add_pack8_col_w(&mut col_w, 17 + 24, P128::ZERO - wd0 * beta_pows[3]);
                li += 1;
                let tb = 17usize;
                col_w[0] += w_num * sw_vec[li];
                let wdt = w_den * sw_vec[li];
                acc.add_const(wdt * (gamma - P128::from_u64(SEP_RED_TOP)));
                col_w[9 + 7] -= wdt * beta;
                col_w[tb + 9] -= wdt * beta * p256;
                col_w[tb + 1] -= wdt * beta * p65536;
                li += 1;
                col_w[0] += w_num * sw_vec[li];
                add_xor8_w(&mut col_w, &mut seg_const, w_den * sw_vec[li], 9, tb + 1, tb);
                li += 1;
                col_w[0] += w_num * sw_vec[li];
                let wd0s = w_den * sw_vec[li];
                acc.add_const(wd0s * (gamma - P128::from_u64(SEP_RED_STEP)));
                col_w[tb] -= wd0s * beta;
                col_w[tb + 2] -= wd0s * beta * p256;
                col_w[tb + 10] -= wd0s * beta * p65536;
                li += 1;
                for m in 1..7 {
                    col_w[0] += w_num * sw_vec[li];
                    let wds = w_den * sw_vec[li];
                    acc.add_const(wds * (gamma - P128::from_u64(SEP_RED_STEP)));
                    col_w[9 + m] -= wds * beta;
                    col_w[tb + 2 + m] -= wds * beta * p256;
                    col_w[tb + 10 + m] -= wds * beta * p65536;
                    li += 1;
                }
                col_w[0] += w_num * sw_vec[li];
                add_xor8_w(&mut col_w, &mut seg_const, w_den * sw_vec[li], 1, tb + 2, tb + 24);
                li += 1;
                for m in 1..8 {
                    col_w[0] += w_num * sw_vec[li];
                    add_xor8_w(&mut col_w, &mut seg_const, w_den * sw_vec[li], tb + 2 + m, tb + 10 + m - 1, tb + 17 + m - 1);
                    li += 1;
                    col_w[0] += w_num * sw_vec[li];
                    add_xor8_w(&mut col_w, &mut seg_const, w_den * sw_vec[li], 1 + m, tb + 17 + m - 1, tb + 24 + m);
                    li += 1;
                }
            }
            TableId::U64Op => {
                col_w[0] -= w_num * sw_vec[0];
                let wd0 = w_den * sw_vec[0];
                acc.add_const(wd0 * (gamma - P128::from_u64(SEP_BUS1) - beta * P128::from_u64(BUS1_TAG_U64_OP)));
                col_w[5] -= wd0 * beta_pows[2];
                col_w[0] -= wd0 * beta_pows[4] * P128::from_u64(4);
                col_w[1] += wd0 * beta_pows[4] * P128::from_u64(4);
                col_w[2] += wd0 * beta_pows[4] * P128::from_u64(3);
                col_w[3] += wd0 * beta_pows[4] * P128::TWO;
                col_w[4] += wd0 * beta_pows[4];
                col_w[6] -= wd0 * beta_pows[5];
                col_w[8] -= wd0 * beta_pows[8];
                col_w[9] -= wd0 * beta_pows[8];
                col_w[7] -= wd0 * beta_pows[11];
                for p in 0..4 {
                    col_w[0] += w_num * sw_vec[1 + p];
                    add_xor8_w(&mut col_w, &mut seg_const, w_den * sw_vec[1 + p], 11 + 2 * p, 11 + 2 * p + 1, 19 + p);
                }
            }
            TableId::Shift64 => {
                let p2p70 = P128::from_u128(1u128 << 70);
                let p2p79 = P128::from_u128(1u128 << 79);
                let p2p88 = P128::from_u128(1u128 << 88);
                let p2p96 = P128::from_u128(1u128 << 96);
                col_w[0] -= w_num * sw_vec[0];
                let wd0 = w_den * sw_vec[0];
                acc.add_const(wd0 * (gamma - P128::from_u64(SEP_BUS1) - beta * P128::from_u64(BUS1_TAG_SHIFT64)));
                col_w[53] -= wd0 * beta_pows[2];
                col_w[52] -= wd0 * beta_pows[4];
                col_w[54] -= wd0 * beta_pows[5];
                col_w[55] -= wd0 * beta_pows[6];
                col_w[56] -= wd0 * beta_pows[8];
                col_w[57] -= wd0 * beta_pows[9];
                col_w[1] -= wd0 * beta_pows[11];

                col_w[0] += w_num * sw_vec[1];
                let wd1 = w_den * sw_vec[1];
                acc.add_const(wd1 * (gamma - P128::from_u64(SEP_SHIFT_CONST)));
                col_w[1] -= wd1 * beta;
                col_w[2] -= wd1 * beta * p_2p6;
                col_w[3] -= wd1 * beta * p2p70;
                col_w[4] -= wd1 * beta * p2p79;
                col_w[5] -= wd1 * beta * p2p88;
                col_w[6] -= wd1 * beta * p2p96;

                for p in 0..4 {
                    col_w[0] += w_num * sw_vec[2 + p];
                    add_xor8_w(&mut col_w, &mut seg_const, w_den * sw_vec[2 + p], 7 + 2 * p, 7 + 2 * p + 1, 41 + p);
                    col_w[0] += w_num * sw_vec[6 + p];
                    add_xor8_w(&mut col_w, &mut seg_const, w_den * sw_vec[6 + p], 15 + 2 * p, 15 + 2 * p + 1, 45 + p);
                }
                // lo_cmp = lo_edge + 256 - b_lo, hi_cmp = hi_edge + 256 - b_hi
                col_w[0] += w_num * sw_vec[10];
                let wd10 = w_den * sw_vec[10];
                acc.add_const(wd10 * (gamma - P128::from_u64(SEP_XOR8) - beta * p256 * p256));
                col_w[39] -= wd10 * beta * (P128::ONE + p256);
                col_w[3] += wd10 * beta * p256;
                col_w[49] -= wd10 * beta * p65536;

                col_w[0] += w_num * sw_vec[11];
                let wd11 = w_den * sw_vec[11];
                acc.add_const(wd11 * (gamma - P128::from_u64(SEP_XOR8) - beta * p256 * p256));
                col_w[40] -= wd11 * beta * (P128::ONE + p256);
                col_w[4] += wd11 * beta * p256;
                col_w[50] -= wd11 * beta * p65536;
            }
        }
        acc.add_const(seg_const);

        for (c, &cw) in col_w.iter().enumerate() {
            if !cw.is_zero() {
                acc.add_main_seg_at_point(cols[c], tau, r_logup, cw);
            }
        }
    }

    // Padding leaves (`logup_used_leaves..LOGUP_LEAVES`) have `num = 0, den = 1`
    acc.add_const(w_den * (P128::ONE - sum_used_slice_w));
}

// ============================================================================
// EvalSumcheck (26-var Degree-2 Sumcheck over P_FIXED, P_MAIN, P_AUX)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn prove_eval_sumcheck(
    layout: &VmS2Layout,
    p_fixed: &[P128],
    p_main: &[P128],
    p_aux: &[P128],
    gkr_out: &KeccakGkrOutput,
    pub_io: &[u64; 16],
    gamma: P128,
    beta: P128,
    alpha_kec: P128,
    r_table_sc: &[P128],
    table_col_evals: &[P128],
    r_logup: &[P128],
    logup_num_claim: P128,
    logup_den_claim: P128,
    sp: &mut SpongeTranscript,
) -> (Vec<[P128; 2]>, [P128; 3], Vec<P128>) {
    let gamma_eval = sp.step_squeeze_1();
    let mut g_pow = P128::ONE;
    let mut target_claim = P128::ZERO;
    for &ev in table_col_evals {
        target_claim += g_pow * ev;
        g_pow *= gamma_eval;
    }
    // 22 init/final state claims == 0
    for _ in 0..22 {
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

    let mut acc = ProverEvalAcc::new(r_table_sc, r_logup);
    accumulate_eval_terms(
        &mut acc,
        layout,
        gkr_out,
        pub_io,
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
        P128::ONE,
    );

    let mut target = target_claim - acc.const_sum;
    let wm0 = acc.build_w_main(r_table_sc, r_logup);
    let mut wf = acc.w_fixed;
    let mut pf = p_fixed.to_vec();
    let mut wa = acc.w_aux;
    let mut pa = p_aux.to_vec();
    let mut wm: Vec<P128> = Vec::new();
    let mut pm: Vec<P128> = Vec::new();
    let mut wm_next: Vec<P128> = Vec::new();
    let mut pm_next: Vec<P128> = Vec::new();

    // Multipliers for implicit high-bit padding on fixed (after round 18) and aux (after round 17)
    let mut f_pad_scale = P128::ONE;
    let mut a_pad_scale = P128::ONE;

    let mut polys = Vec::with_capacity(MAIN_VARS);
    let mut r_eval = Vec::with_capacity(MAIN_VARS);

    let sum_pair_slice = |w_s: &[P128], p_s: &[P128]| -> (P128, P128) {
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
                        let w2 = w1 + w1 - w0;
                        let p2 = p1 + p1 - p0;
                        (a0 + w0 * p0, a2 + w2 * p2)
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

    for rnd in 0..MAIN_VARS {
        let (mut s0, mut s2) = if rnd == 0 {
            sum_pair_slice(&wm0, p_main)
        } else {
            sum_pair_slice(&wm, &pm)
        };

        // Fixed contribution (`rnd < 18`: normal pairs; `rnd >= 18`: implicit `0`-padding on bit=1, i.e., `w_1 = 0, p_1 = p_0`)
        if rnd < FIXED_VARS {
            let (fs0, fs2) = sum_pair_slice(&wf, &pf);
            s0 += fs0;
            s2 += fs2;
        } else {
            // `w_b(X) = wf[0]*(1-X)`, `p_b(X) = pf[0]` -> at t=0: `wf[0]*pf[0]`, at t=2: `(-wf[0])*pf[0]`!
            let fp = wf[0] * pf[0] * f_pad_scale;
            s0 += fp;
            s2 -= fp;
        }

        // Aux contribution
        if rnd < AUX_VARS {
            let (as0, as2) = sum_pair_slice(&wa, &pa);
            s0 += as0;
            s2 += as2;
        } else {
            let ap = wa[0] * pa[0] * a_pad_scale;
            s0 += ap;
            s2 -= ap;
        }

        let sent = [s0, s2];
        let r = sp.step_absorb_scalars_and_squeeze_1(&sent);
        target = verify_sumcheck_step(&sent, target, r);
        polys.push(sent);
        r_eval.push(r);

        // Fold main: Round 0 borrows `p_main` & folds into `wm`/`pm` via parallel first-touch;
        // Rounds 1+ reuse ping-pong buffers `wm_next`/`pm_next` with zero allocations after Round 1!
        if rnd == 0 {
            let half_m = wm0.len() / 2;
            wm = (0..half_m)
                .into_par_iter()
                .with_min_len(4096)
                .map(|j| wm0[2 * j] + r * (wm0[2 * j + 1] - wm0[2 * j]))
                .collect();
            pm = (0..half_m)
                .into_par_iter()
                .with_min_len(4096)
                .map(|j| p_main[2 * j] + r * (p_main[2 * j + 1] - p_main[2 * j]))
                .collect();
        } else {
            let half_m = wm.len() / 2;
            if half_m >= 4096 {
                if wm_next.capacity() < half_m {
                    wm_next = (0..half_m)
                        .into_par_iter()
                        .with_min_len(4096)
                        .map(|j| wm[2 * j] + r * (wm[2 * j + 1] - wm[2 * j]))
                        .collect();
                    pm_next = (0..half_m)
                        .into_par_iter()
                        .with_min_len(4096)
                        .map(|j| pm[2 * j] + r * (pm[2 * j + 1] - pm[2 * j]))
                        .collect();
                } else {
                    wm_next.resize(half_m, P128::ZERO);
                    pm_next.resize(half_m, P128::ZERO);
                    wm_next
                        .par_chunks_mut(4096)
                        .zip(pm_next.par_chunks_mut(4096))
                        .enumerate()
                        .for_each(|(ci, (dw, dp))| {
                            let base = ci * 8192;
                            let sw = &wm[base..];
                            let sp = &pm[base..];
                            for j in 0..dw.len() {
                                let w0 = sw[2 * j];
                                let p0 = sp[2 * j];
                                dw[j] = w0 + r * (sw[2 * j + 1] - w0);
                                dp[j] = p0 + r * (sp[2 * j + 1] - p0);
                            }
                        });
                }
                std::mem::swap(&mut wm, &mut wm_next);
                std::mem::swap(&mut pm, &mut pm_next);
            } else {
                for j in 0..half_m {
                    wm[j] = wm[2 * j] + r * (wm[2 * j + 1] - wm[2 * j]);
                    pm[j] = pm[2 * j] + r * (pm[2 * j + 1] - pm[2 * j]);
                }
                wm.truncate(half_m);
                pm.truncate(half_m);
            }
        }

        if rnd < FIXED_VARS {
            let half_f = wf.len() / 2;
            for j in 0..half_f {
                wf[j] = wf[2 * j] + r * (wf[2 * j + 1] - wf[2 * j]);
                pf[j] = pf[2 * j] + r * (pf[2 * j + 1] - pf[2 * j]);
            }
            wf.truncate(half_f);
            pf.truncate(half_f);
        } else {
            f_pad_scale *= P128::ONE - r;
        }

        if rnd < AUX_VARS {
            let half_a = wa.len() / 2;
            for j in 0..half_a {
                wa[j] = wa[2 * j] + r * (wa[2 * j + 1] - wa[2 * j]);
                pa[j] = pa[2 * j] + r * (pa[2 * j + 1] - pa[2 * j]);
            }
            wa.truncate(half_a);
            pa.truncate(half_a);
        } else {
            a_pad_scale *= P128::ONE - r;
        }
    }

    let eval_claims = [pf[0], pm[0], pa[0]];
    sp.step_absorb_scalars(&eval_claims);
    assert_eq!(
        target,
        wf[0] * f_pad_scale * eval_claims[0] + wm[0] * eval_claims[1] + wa[0] * a_pad_scale * eval_claims[2],
        "EvalSumcheck prover final self-check failed"
    );
    (polys, eval_claims, r_eval)
}

// ============================================================================
// Top-Level `prove_stage2` & `verify_stage2`
// ============================================================================

fn f192_to_le32_bytes(w: [u64; 3]) -> [u8; 32] {
    let mut out = [0u8; 32];
    out[0..8].copy_from_slice(&w[0].to_le_bytes());
    out[8..16].copy_from_slice(&w[1].to_le_bytes());
    out[16..24].copy_from_slice(&w[2].to_le_bytes());
    out
}

#[allow(clippy::too_many_arguments)]
pub fn prove_stage2(
    config: &WhirConfig,
    layout: &VmS2Layout,
    fixed_vk: &FixedWhir4Vk,
    prog: &MicroProgram,
    exec: &MicroExecution,
    expected_s1_vk: [u8; 32],
    pub_in: [[u64; 3]; 2],
) -> (Stage2Proof, Stage2Timings) {
    let t_total = Instant::now();
    let mut timings = Stage2Timings::default();

    let t0 = Instant::now();
    let wit: BuiltStage2Witness = build_stage2_witness(layout, prog, exec, expected_s1_vk, pub_in);
    timings.witness_secs = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let main_commit: Main4Commit = commit_main4(&wit.p_main, config);
    let root_main = main_commit.root;
    timings.commit_main_secs = t1.elapsed().as_secs_f64();

    let mut sp = SpongeTranscript::new_stage2_p128();
    sp.step_absorb_bytes32(&fixed_vk.root);
    sp.step_absorb_bytes32(&expected_s1_vk);
    sp.step_absorb_bytes32(&f192_to_le32_bytes(pub_in[0]));
    sp.step_absorb_bytes32(&f192_to_le32_bytes(pub_in[1]));
    sp.step_absorb_bytes32(&root_main);

    let t2 = Instant::now();
    let (keccak_gkr, gkr_out) = prove_keccak_gkr(&wit.s_states, &mut sp);
    timings.keccak_gkr_secs = t2.elapsed().as_secs_f64();

    let (logup_nonce, gamma, beta) =
        sp.prove_step_absorb_and_pow_squeeze_2(&[], STAGE2_LOGUP_GRIND_BITS);

    let t3 = Instant::now();
    let (p_aux, ..) = build_aux_poly(&wit.s_states, &gkr_out);
    let aux_commit: Aux4Commit = commit_aux4(&p_aux, config);
    let root_aux = aux_commit.root;
    timings.aux_build_commit_secs = t3.elapsed().as_secs_f64();

    let alpha_kec = sp.step_absorb_bytes32_and_squeeze_1(&root_aux);

    let pub_io = pub_io_u64s(&expected_s1_vk, pub_in);
    let t4 = Instant::now();
    let (num_leaves, den_leaves) = build_logup_leaves(
        layout,
        &wit.p_fixed,
        &wit.p_main,
        &p_aux,
        &gkr_out,
        &wit.s_states,
        &pub_io,
        gamma,
        beta,
        alpha_kec,
    );
    timings.logup_build_secs = t4.elapsed().as_secs_f64();

    let t5 = Instant::now();
    let (logup_gkr, logup_out) = prove_logup_gkr(&num_leaves, &den_leaves, P128::ZERO, &mut sp);
    timings.logup_gkr_secs = t5.elapsed().as_secs_f64();
    drop(num_leaves);
    drop(den_leaves);

    let t6 = Instant::now();
    let (_alpha_air, _r_air_sc, table_sc_polys, table_col_evals, r_table_sc) =
        prove_table_sumcheck(layout, &wit.p_main, &mut sp);
    timings.table_sc_secs = t6.elapsed().as_secs_f64();

    let t7 = Instant::now();
    let (eval_sc_polys, eval_claims, r_eval) = prove_eval_sumcheck(
        layout,
        &wit.p_fixed,
        &wit.p_main,
        &p_aux,
        &gkr_out,
        &pub_io,
        gamma,
        beta,
        alpha_kec,
        &r_table_sc,
        &table_col_evals,
        &logup_out.r_point,
        logup_out.num_claim,
        logup_out.den_claim,
        &mut sp,
    );
    timings.eval_sc_secs = t7.elapsed().as_secs_f64();

    let t8 = Instant::now();
    let whir = prove_whir3_sponge_merkle4_with_commits(
        config,
        fixed_vk,
        [&wit.p_fixed, &wit.p_main, &p_aux],
        main_commit,
        aux_commit,
        &r_eval,
        eval_claims,
        &mut sp,
    );
    timings.whir_secs = t8.elapsed().as_secs_f64();
    timings.total_secs = t_total.elapsed().as_secs_f64();

    (
        Stage2Proof {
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

pub fn verify_stage2(
    config: &WhirConfig,
    layout: &VmS2Layout,
    expected_root_fixed: [u8; 32],
    expected_s1_vk: [u8; 32],
    pub_in: [[u64; 3]; 2],
    proof: &Stage2Proof,
) -> Result<Stage2VerifyResult, &'static str> {
    let t0 = Instant::now();
    if proof.table_sc_polys.len() != MAX_TABLE_TAU {
        return Err("table_sc_polys len mismatch");
    }
    if proof.table_col_evals.len() != expected_table_col_evals_len(layout) {
        return Err("table_col_evals len mismatch");
    }
    if proof.eval_sc_polys.len() != MAIN_VARS {
        return Err("eval_sc_polys len mismatch");
    }
    if proof.whir.root_main != proof.root_main || proof.whir.root_aux != proof.root_aux {
        return Err("WHIR root mismatch against Stage2Proof header");
    }

    let mut sp = SpongeTranscript::new_stage2_p128().with_tracing();
    sp.step_absorb_bytes32(&expected_root_fixed);
    sp.step_absorb_bytes32(&expected_s1_vk);
    sp.step_absorb_bytes32(&f192_to_le32_bytes(pub_in[0]));
    sp.step_absorb_bytes32(&f192_to_le32_bytes(pub_in[1]));
    sp.step_absorb_bytes32(&proof.root_main);

    let gkr_out = verify_keccak_gkr(&proof.keccak_gkr, &mut sp)?;
    let (gamma, beta) = sp
        .step_absorb_and_pow_squeeze_2(&[], proof.logup_nonce, STAGE2_LOGUP_GRIND_BITS)
        .ok_or("Stage 2 LogUp PoW failed")?;

    let alpha_kec = sp.step_absorb_bytes32_and_squeeze_1(&proof.root_aux);

    let logup_out = verify_logup_gkr(&proof.logup_gkr, P128::ZERO, LOGUP_DEPTH, &mut sp)?;

    // TableSumcheck
    let air_ch = sponge_squeeze_many(&mut sp, 1 + MAX_TABLE_TAU);
    let alpha_air = air_ch[0];
    let r_air_sc = &air_ch[1..];
    let mut table_target = P128::ZERO;
    let mut r_table_sc = Vec::with_capacity(MAX_TABLE_TAU);
    for poly in &proof.table_sc_polys {
        let r = sp.step_absorb_scalars_and_squeeze_1(poly);
        table_target = verify_sumcheck_step(poly, table_target, r);
        r_table_sc.push(r);
    }
    sp.step_absorb_scalars(&proof.table_col_evals);
    let table_rhs = eval_all_tables_at_point(
        layout,
        &proof.table_col_evals,
        r_air_sc,
        &r_table_sc,
        alpha_air,
    )?;
    if table_target != table_rhs {
        return Err("TableSumcheck final check failed");
    }

    // EvalSumcheck
    let gamma_eval = sp.step_squeeze_1();
    let mut g_pow = P128::ONE;
    let mut eval_target = P128::ZERO;
    for &ev in &proof.table_col_evals {
        eval_target += g_pow * ev;
        g_pow *= gamma_eval;
    }
    for _ in 0..22 {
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
        r_eval.push(sp.step_absorb_scalars_and_squeeze_1(sent));
    }
    sp.step_absorb_scalars(&proof.eval_claims);

    let pub_io = pub_io_u64s(&expected_s1_vk, pub_in);
    let mut vacc = VerifierEvalAcc::new(&r_eval);
    accumulate_eval_terms(
        &mut vacc,
        layout,
        &gkr_out,
        &pub_io,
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
        P128::ONE,
    );
    eval_target -= vacc.const_sum;
    for (sent, &r) in proof.eval_sc_polys.iter().zip(&r_eval) {
        eval_target = verify_sumcheck_step(sent, eval_target, r);
    }
    let expected_eval = vacc.w_fixed_val * proof.eval_claims[0]
        + vacc.w_main_val * proof.eval_claims[1]
        + vacc.w_aux_val * proof.eval_claims[2];
    if eval_target != expected_eval {
        return Err("EvalSumcheck final check failed");
    }

    verify_whir3_sponge_merkle4(
        config,
        expected_root_fixed,
        &proof.whir,
        &r_eval,
        proof.eval_claims,
        &mut sp,
    )?;

    let proof_bytes = proof.to_bytes().len();
    let keccak_trace = sp.take_trace();
    let _ = f192_to_be32_hex;
    Ok(Stage2VerifyResult {
        verify_secs: t0.elapsed().as_secs_f64(),
        proof_bytes,
        keccak_trace,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn debug_eval_acc_vals(
    layout: &VmS2Layout,
    gkr_out: &KeccakGkrOutput,
    pub_io: &[u64; 16],
    gamma: P128,
    beta: P128,
    alpha_kec: P128,
    r_table_sc: &[P128],
    r_logup: &[P128],
    r_eval: &[P128],
    w_num: P128,
    w_den: P128,
    w_bout: P128,
    w_bin: P128,
    gamma_eval: P128,
) -> [P128; 4] {
    let mut vacc = VerifierEvalAcc::new(r_eval);
    accumulate_eval_terms(
        &mut vacc,
        layout,
        gkr_out,
        pub_io,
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
        P128::ONE,
    );
    [vacc.w_fixed_val, vacc.w_main_val, vacc.w_aux_val, vacc.const_sum]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clmul_tables::build_fixed_poly;
    use crate::microvm::{build_verify_stage1_program, execute_microvm};
    use p128_whir::whir::build_fixed4_vk;

    #[test]
    fn audit_constraints_and_logup_zero_on_dev16k_and_1m() {
        let layout = VmS2Layout::build();
        let prog = build_verify_stage1_program();

        for label in ["dev16k", "1m"] {
            let (expected_vk, pub_in, s1_bytes) = crate::fixture_stage1(label);
            let exec = execute_microvm(&prog, expected_vk, pub_in, &s1_bytes, 327_680, true).unwrap();
            let wit = build_stage2_witness(&layout, &prog, &exec, expected_vk, pub_in);

            let mut sp = SpongeTranscript::new_stage2_p128();
            let (_gkr_p, gkr_out) = prove_keccak_gkr(&wit.s_states, &mut sp);
            let [gamma, beta, _] = sp.step_squeeze_3();
            let (p_aux, ..) = build_aux_poly(&wit.s_states, &gkr_out);
            let alpha_kec = sp.step_squeeze_1();
            let pub_io = pub_io_u64s(&expected_vk, pub_in);

            // 1. Check EVERY algebraic constraint on EVERY row of EVERY active segment == 0!
            let alpha_air = P128::from_u64(0xdead_beef_cafe_1234);
            let segs = build_active_segs(&layout, &wit.p_main, alpha_air);
            for s in &segs {
                let rows = 1usize << s.tau;
                let ncols = s.cols.len();
                for r in 0..rows {
                    let mut row = Vec::with_capacity(ncols);
                    for c in 0..ncols {
                        row.push(s.cols[c][r]);
                    }
                    let (is_io_sub, is_last_grp) = if s.tid == TableId::KeccakS2 {
                        let sub = r & 31;
                        (
                            if sub < 18 { P128::ONE } else { P128::ZERO },
                            if sub == 8 || sub == 17 { P128::ONE } else { P128::ZERO },
                        )
                    } else {
                        (P128::ZERO, P128::ZERO)
                    };
                    let val = match s.tid {
                        TableId::PubIoMult => if r >= 10 { s.alpha_pows[0] * row[0] } else { P128::ZERO },
                        TableId::F192Sq | TableId::F64Mul => s.alpha_pows[0] * (row[0] * (row[0] - P128::ONE)),
                        TableId::KeccakS2 => eval_keccak_s2_row(&row, r, is_io_sub, is_last_grp, &s.alpha_pows),
                        TableId::MemLog => eval_mem_log_row(&row, &s.alpha_pows),
                        TableId::U64Op => eval_u64_op_row(&row, &s.alpha_pows),
                        TableId::Shift64 => eval_shift64_row(&row, &s.alpha_pows),
                        TableId::MicroVm => eval_microvm_row(&row, &s.alpha_pows),
                        _ => unreachable!(),
                    };
                    assert_eq!(val, P128::ZERO, "[{label}] AIR failure on {:?} row {r}", s.tid);
                }
            }

            // 2. Check TableSumcheck directly
            let mut tr_sc = sp.clone();
            let (_a, _ra, _ps, _ce, _rt) = prove_table_sumcheck(&layout, &wit.p_main, &mut tr_sc);

            // 3. Check global LogUp fraction sum == 0
            let (num, mut den) = build_logup_leaves(
                &layout,
                &wit.p_fixed,
                &wit.p_main,
                &p_aux,
                &gkr_out,
                &wit.s_states,
                &pub_io,
                gamma,
                beta,
                alpha_kec,
            );
            let raw_den = den.clone();
            P128::batch_inv(&mut den);
            let sum: P128 = num.iter().zip(den.iter()).map(|(&n, &d)| n * d).fold(P128::ZERO, |a, b| a + b);
            if sum != P128::ZERO {
                let mut by_den: std::collections::HashMap<P128, (P128, Vec<(&'static str, usize, usize, P128)>)> = std::collections::HashMap::new();
                for u in 0..65_536usize {
                    let i = layout.aux_keccak_u16_leaf_offset + u;
                    if !num[i].is_zero() {
                        let e = by_den.entry(raw_den[i]).or_insert((P128::ZERO, Vec::new()));
                        e.0 += num[i];
                        if e.1.len() < 4 { e.1.push(("AuxKeccakU16", 0, u, num[i])); }
                    }
                }
                for seg in &layout.segments {
                    let tname = TableId::ALL[seg.table_id].name();
                    for (li, &lo) in seg.leaf_offsets.iter().enumerate() {
                        for r in 0..seg.rows {
                            let i = lo + r;
                            if !num[i].is_zero() {
                                let e = by_den.entry(raw_den[i]).or_insert((P128::ZERO, Vec::new()));
                                e.0 += num[i];
                                if e.1.len() < 4 { e.1.push((tname, li, r, num[i])); }
                            }
                        }
                    }
                }
                let mut bad: Vec<_> = by_den.into_iter().filter(|(_, (s, _))| !s.is_zero()).collect();
                bad.sort_by_key(|(_, (_, v))| (v[0].0, v[0].1, v[0].2));
                eprintln!("[{label}] UNBALANCED den count={}", bad.len());
                for (d, (s, v)) in bad.iter().take(12) {
                    eprintln!("  den={:?} sum={:?} first={:?}", d, s, v);
                }
            }
            assert_eq!(sum, P128::ZERO, "[{label}] LogUp global fractional sum nonzero!");
            println!("[{label}] ALL AIR constraints == 0 & TableSumcheck OK & LogUp global sum == 0!");
        }
    }

    #[test]
    fn e2e_prove_verify_and_tamper_dev16k_jb122() {
        let layout = VmS2Layout::build();
        let prog = build_verify_stage1_program();
        let config = WhirConfig::stage2_jb122(MAIN_VARS);
        let p_fixed = build_fixed_poly(&prog);
        let fixed_vk = build_fixed4_vk(&p_fixed, &config);

        let (expected_vk, pub_in, s1_bytes) = crate::fixture_stage1("dev16k");
        let exec = execute_microvm(&prog, expected_vk, pub_in, &s1_bytes, 327_680, true).unwrap();
        let (proof, timings) = prove_stage2(&config, &layout, &fixed_vk, &prog, &exec, expected_vk, pub_in);
        println!("[dev16k_s2_jb122] timings={timings:?}");

        let bytes = proof.to_bytes();
        let (decoded, used) = Stage2Proof::decode_from(&config, &layout, &bytes).unwrap();
        assert_eq!(used, bytes.len());
        let vr = verify_stage2(&config, &layout, fixed_vk.root, expected_vk, pub_in, &decoded).unwrap();
        let mut n_sponge = 0usize;
        let mut n_pow = 0usize;
        let mut n_leaf = 0usize;
        let mut n_m4 = 0usize;
        let mut n_m2 = 0usize;
        for ev in &vr.keccak_trace {
            match ev.kind {
                p128_whir::sponge::KeccakEventKind::SpongeStep => n_sponge += 1,
                p128_whir::sponge::KeccakEventKind::SpongePow => n_pow += 1,
                p128_whir::sponge::KeccakEventKind::MerkleLeaf => n_leaf += 1,
                p128_whir::sponge::KeccakEventKind::MerkleInternal4 => n_m4 += 1,
                p128_whir::sponge::KeccakEventKind::MerkleInternal2 => n_m2 += 1,
                p128_whir::sponge::KeccakEventKind::GenericKeccak => {}
            }
        }
        println!(
            "[dev16k_s2_jb122] verified in {:.3} ms ({} B) | keccak_perms={} (sponge={} pow={} leaf={} m4={} m2={}) | table_col_evals={}",
            vr.verify_secs * 1e3,
            vr.proof_bytes,
            vr.keccak_trace.len(),
            n_sponge, n_pow, n_leaf, n_m4, n_m2,
            decoded.table_col_evals.len()
        );

        // Tamper checks
        let mut bad_vk = expected_vk;
        bad_vk[0] ^= 1;
        assert!(verify_stage2(&config, &layout, fixed_vk.root, bad_vk, pub_in, &decoded).is_err());

        let mut bad_root = fixed_vk.root;
        bad_root[0] ^= 1;
        assert!(verify_stage2(&config, &layout, bad_root, expected_vk, pub_in, &decoded).is_err());

        let mut bad_pi = pub_in;
        bad_pi[0][0] ^= 1;
        assert!(verify_stage2(&config, &layout, fixed_vk.root, expected_vk, bad_pi, &decoded).is_err());

        let mut bad_p = decoded.clone();
        bad_p.eval_claims[1] += P128::ONE;
        assert!(verify_stage2(&config, &layout, fixed_vk.root, expected_vk, pub_in, &bad_p).is_err());

        let mut bad_bytes = bytes.clone();
        bad_bytes[bytes.len() / 2] ^= 1;
        if let Ok((dec_bad, _)) = Stage2Proof::decode_from(&config, &layout, &bad_bytes) {
            assert!(verify_stage2(&config, &layout, fixed_vk.root, expected_vk, pub_in, &dec_bad).is_err());
        }
    }

    #[test]
    fn debug_eval_acc_equiv() {
        let layout = VmS2Layout::build();
        let mut r_eval = Vec::with_capacity(MAIN_VARS);
        for i in 0..MAIN_VARS {
            r_eval.push(P128::from_u64(1000 + i as u64 * 17));
        }
        let fold_at = |v: &[P128], r: &[P128]| -> P128 {
            let eq = eval_eq_lsb(r, P128::ONE);
            v.par_iter()
                .zip(&eq)
                .map(|(&a, &b)| a * b)
                .reduce(|| P128::ZERO, |a, b| a + b)
        };
        let r_table: Vec<P128> = (0..MAX_TABLE_TAU).map(|i| P128::from_u64(200 + i as u64)).collect();
        let r_logup: Vec<P128> = (0..LOGUP_DEPTH).map(|i| P128::from_u64(500 + i as u64)).collect();
        let gkr_out = KeccakGkrOutput {
            r_inst_out: std::array::from_fn(|i| P128::from_u64(11 + i as u64)),
            r_lane_out: std::array::from_fn(|i| P128::from_u64(21 + i as u64)),
            r_z_out: std::array::from_fn(|i| P128::from_u64(31 + i as u64)),
            r_inst_in: std::array::from_fn(|i| P128::from_u64(41 + i as u64)),
            r_lane_in: std::array::from_fn(|i| P128::from_u64(51 + i as u64)),
            r_z_in: std::array::from_fn(|i| P128::from_u64(61 + i as u64)),
            b_out_claim: P128::from_u64(777),
            b_in_claim: P128::from_u64(888),
        };
        let pub_io = [1u64; 16];
        let mut pacc = ProverEvalAcc::new(&r_table, &r_logup);
        let mut vacc = VerifierEvalAcc::new(&r_eval);
        accumulate_eval_terms(
            &mut pacc,
            &layout,
            &gkr_out,
            &pub_io,
            P128::from_u64(99),
            P128::from_u64(101),
            P128::from_u64(103),
            &r_table,
            &r_logup,
            P128::from_u64(105),
            P128::from_u64(107),
            P128::from_u64(109),
            P128::from_u64(111),
            P128::from_u64(113),
            P128::ONE,
        );
        accumulate_eval_terms(
            &mut vacc,
            &layout,
            &gkr_out,
            &pub_io,
            P128::from_u64(99),
            P128::from_u64(101),
            P128::from_u64(103),
            &r_table,
            &r_logup,
            P128::from_u64(105),
            P128::from_u64(107),
            P128::from_u64(109),
            P128::from_u64(111),
            P128::from_u64(113),
            P128::ONE,
        );
        let pad_f: P128 = r_eval[FIXED_VARS..MAIN_VARS].iter().fold(P128::ONE, |a, &x| a * (P128::ONE - x));
        let pad_a: P128 = r_eval[AUX_VARS..MAIN_VARS].iter().fold(P128::ONE, |a, &x| a * (P128::ONE - x));
        let w_main = pacc.build_w_main(&r_table, &r_logup);
        let wf_val = fold_at(&pacc.w_fixed, &r_eval[..FIXED_VARS]) * pad_f;
        let wm_val = fold_at(&w_main, &r_eval);
        let wa_val = fold_at(&pacc.w_aux, &r_eval[..AUX_VARS]) * pad_a;
        assert_eq!(pacc.const_sum, vacc.const_sum, "const_sum");
        assert_eq!(wf_val, vacc.w_fixed_val, "w_fixed_val");
        assert_eq!(wm_val, vacc.w_main_val, "w_main_val");
        assert_eq!(wa_val, vacc.w_aux_val, "w_aux_val");
    }
}
