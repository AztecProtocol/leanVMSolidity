pub mod cpu_trace;
pub mod field_ops;
pub mod gp_gkr;
pub mod keccak_gkr;
pub mod layout;
pub mod table_sumcheck;
pub mod transcript;
pub mod whir;
pub mod witness;

use crate::field_ops::{OpCounter, Toom8Tables};
use crate::layout::{
    GLOBAL_COLUMN_BASES, KECCAK_CNT, KECCAK_INW, KECCAK_MIN_STEPS_LOG, KECCAK_OUT, KeccakColumnKind, MAIN_LOG_VARS,
    MEMORY_0, MEMORY_1, MEMORY_2, N_COLUMNS, N_TABLES, Stage1Layout, T_KECCAK, TABLE_TAUS, TABLE_WIDTHS,
    keccak_column,
};
use crate::transcript::{ProverTranscript, VerifierTranscript};
use crate::whir::{RingSwitchOpen, StackClaim, Stage1WhirConfig, commit_stack, open_stack};
use crate::witness::build_witness;
use isa::Program;
use primitives::field::F192;
use verifier::keccak::{INPUT_WORDS, OUTPUT_WORDS};

pub const STAGE1_DOMAIN: &[u8] = b"stage1_bin_v1";
pub const MAX_STAGE1_KECCAKS: usize = 2048;
pub const TARGET_STAGE1_F192_MULS: usize = 4096;

#[derive(Clone, Debug)]
pub struct VerifyStats {
    pub keccak_f_calls: usize,
    pub f192_muls: usize,
    pub mul_ee_count: usize,
    pub sq_e_count: usize,
    pub e_k_muls: usize,
    pub k_k_muls: usize,
    pub clmul64_total: usize,
    pub bytecode_point: Vec<F192>,
    pub bytecode_value: F192,
    pub proof_bytes: usize,
    pub layout_rows: [usize; N_TABLES],
    pub log_mem: usize,
}

fn config_id(cfg: &Stage1WhirConfig) -> u64 {
    if cfg.folds == [6, 5, 5] && cfg.log_inv_rates == [9, 13, 18] {
        0
    } else {
        panic!("unsupported Stage1WhirConfig: {cfg:?}");
    }
}

fn config_from_id(id: u64) -> Result<Stage1WhirConfig, &'static str> {
    match id {
        0 => Ok(Stage1WhirConfig::jb124(MAIN_LOG_VARS)),
        _ => Err("unknown stage1 whir config id"),
    }
}

fn stack_claim_for_column(layout: &Stage1Layout, col: usize, point: Vec<F192>) -> Option<StackClaim> {
    if let Some(kc) = keccak_column(col) {
        match kc {
            KeccakColumnKind::Slot(slot) => Some(StackClaim {
                offset: slot << KECCAK_MIN_STEPS_LOG,
                low_point: point,
            }),
            KeccakColumnKind::Virtual => None,
        }
    } else {
        let pl = layout.placements[col].expect("non-keccak col placed");
        debug_assert_eq!(point.len(), pl.variables);
        Some(StackClaim {
            offset: pl.offset,
            low_point: point,
        })
    }
}

pub fn prove_stage1(
    program: &Program,
    exec: &cpu_trace::Execution,
    expected_s1_vk: &[u8; 32],
    pub_in: [F192; 2],
    config: Stage1WhirConfig,
) -> Result<Vec<u8>, String> {
    if !exec.unconstrained_reads.is_empty() {
        return Err(format!("unconstrained reads: {:?}", exec.unconstrained_reads));
    }
    let w = build_witness(program, exec);
    let cols = w.all_columns();
    debug_assert_eq!(cols.len(), N_COLUMNS);

    let mut ps = ProverTranscript::new(STAGE1_DOMAIN, expected_s1_vk, &pub_in);
    let cfg_id = config_id(&config);
    ps.add_u64(cfg_id);
    ps.add_u64(w.layout.log_mem as u64);
    ps.add_u64(w.layout.log_bc as u64);
    for &r in &w.layout.rows {
        ps.add_u64(r as u64);
    }

    let committed = commit_stack(&mut ps, &w.main, config);
    let stacked_bc = program.stacked_bytecode();
    let bus = gp_gkr::prove_bus_balance(&w.layout, &cols, &stacked_bc, &mut ps);
    let t_claims = table_sumcheck::prove_table_sumcheck(&w.layout, &bus.forms, &cols, &bus.point, &mut ps);

    let r_pi = ps.sample();
    let out_claim = keccak_gkr::make_output_claim(&mut ps, &t_claims[T_KECCAK].chi, 6, OUTPUT_WORDS);
    let keccak_at = keccak_gkr::prove_keccak(
        &mut ps,
        keccak_gkr::MIN_SHAPE,
        w.layout.rows[T_KECCAK],
        &w.main[..1 << 21],
        &out_claim,
    );

    let mut point_claims: Vec<StackClaim> = bus
        .claims
        .into_iter()
        .filter_map(|c| stack_claim_for_column(&w.layout, c.col, c.point))
        .collect();
    for t in 0..N_TABLES {
        let base = GLOBAL_COLUMN_BASES[t];
        let pt = &t_claims[t].chi;
        for c in 0..TABLE_WIDTHS[t] {
            if let Some(sc) = stack_claim_for_column(&w.layout, base + c, pt.clone()) {
                point_claims.push(sc);
            }
        }
    }
    let mut pi_point = vec![F192::ZERO; w.layout.log_mem];
    pi_point[0] = r_pi;
    for m_col in [MEMORY_0, MEMORY_1, MEMORY_2] {
        point_claims.push(stack_claim_for_column(&w.layout, m_col, pi_point.clone()).unwrap());
    }

    let ring = RingSwitchOpen {
        offset: 0,
        points: vec![keccak_at],
    };
    open_stack(&mut ps, committed, w.main, &point_claims, &ring);
    Ok(ps.proof)
}

pub fn verify_stage1(
    expected_s1_vk: &[u8; 32],
    pub_in: [F192; 2],
    proof: &[u8],
) -> Result<VerifyStats, &'static str> {
    let mut tr = VerifierTranscript::new(STAGE1_DOMAIN, expected_s1_vk, &pub_in, proof);
    let mut ctr = OpCounter::default();

    let cfg_id = tr.next_u64()?;
    let config = config_from_id(cfg_id)?;
    let log_mem = tr.next_u64()? as usize;
    let log_bc = tr.next_u64()? as usize;
    if log_mem > 19 || log_bc != 18 {
        return Err("invalid log_mem/log_bc");
    }
    let mut rows = [0usize; N_TABLES];
    for t in 0..N_TABLES {
        rows[t] = tr.next_u64()? as usize;
        if rows[t] > (1usize << TABLE_TAUS[t]) {
            return Err("table row count overflow");
        }
    }
    let layout = Stage1Layout::new(log_mem, log_bc, rows);

    // Inspect root + OOD point inside WHIR verify_stack in transcript order:
    // Wait: in prove_stage1, commit_stack happened BEFORE bus_balance, so we read root0 + ood here
    // and pass them to `verify_stack_with_precommit` — or even cleaner, keep commit order explicit!
    // Let's match exact transcript order: read root0, ood_pt, ood_val right here!
    let root0 = tr.next_bytes32()?;
    let ood_pt = tr.samples(config.log_n);
    let ood_val = tr.next_scalar()?;

    let bus = gp_gkr::verify_bus_balance(&layout, &mut tr, &mut ctr)?;
    let t_claims = table_sumcheck::verify_table_sumcheck(&layout, &bus, &mut tr, &mut ctr)?;

    let r_pi = tr.sample();
    let word_samples = tr.samples(6);
    let word_eq = ctr.eq_kernel_n(&word_samples, OUTPUT_WORDS + INPUT_WORDS);
    let output_words_w = &word_eq[..OUTPUT_WORDS];
    let input_words_w = &word_eq[OUTPUT_WORDS..OUTPUT_WORDS + INPUT_WORDS];
    let keccak_evals = &t_claims[T_KECCAK].evals;
    let output_value = ctr.dot(output_words_w, &keccak_evals[KECCAK_OUT..KECCAK_INW]);
    let input_value = ctr.dot(input_words_w, &keccak_evals[KECCAK_INW..KECCAK_CNT]);

    let toom8 = Toom8Tables::new();
    let (keccak_at, slices_vec) = keccak_gkr::verify_keccak_stage1(
        &mut tr,
        &mut ctr,
        &toom8,
        KECCAK_MIN_STEPS_LOG,
        &t_claims[T_KECCAK].chi,
        output_words_w,
        output_value,
        input_words_w,
        input_value,
    )?;
    let slices: [F192; 64] = slices_vec.try_into().map_err(|_| "invalid slices len")?;

    let mut point_claims: Vec<(StackClaim, F192)> = bus
        .claims
        .into_iter()
        .filter_map(|c| stack_claim_for_column(&layout, c.col, c.point).map(|sc| (sc, c.value)))
        .collect();
    for t in 0..N_TABLES {
        let base = GLOBAL_COLUMN_BASES[t];
        let pt = &t_claims[t].chi;
        for c in 0..TABLE_WIDTHS[t] {
            if let Some(sc) = stack_claim_for_column(&layout, base + c, pt.clone()) {
                point_claims.push((sc, t_claims[t].evals[c]));
            }
        }
    }
    let mut pi_point = vec![F192::ZERO; log_mem];
    pi_point[0] = r_pi;
    let pi_limbs = [
        ctr.mul_ek(F192::ONE + r_pi, primitives::field::F64(pub_in[0].c0))
            + ctr.mul_ek(r_pi, primitives::field::F64(pub_in[1].c0)),
        ctr.mul_ek(F192::ONE + r_pi, primitives::field::F64(pub_in[0].c1))
            + ctr.mul_ek(r_pi, primitives::field::F64(pub_in[1].c1)),
        ctr.mul_ek(F192::ONE + r_pi, primitives::field::F64(pub_in[0].c2))
            + ctr.mul_ek(r_pi, primitives::field::F64(pub_in[1].c2)),
    ];
    for (m_col, val) in [MEMORY_0, MEMORY_1, MEMORY_2].into_iter().zip(pi_limbs) {
        point_claims.push((stack_claim_for_column(&layout, m_col, pi_point.clone()).unwrap(), val));
    }

    whir::verify_stack_with_precommit(
        &mut tr,
        &mut ctr,
        &config,
        root0,
        ood_pt,
        ood_val,
        &point_claims,
        0,
        &[(keccak_at, slices)],
    )?;
    tr.finish()?;

    if tr.sponge.keccak_f_calls > MAX_STAGE1_KECCAKS {
        return Err("keccak_f_calls exceeded 1024 budget");
    }

    Ok(VerifyStats {
        keccak_f_calls: tr.sponge.keccak_f_calls,
        f192_muls: ctr.f192_muls,
        mul_ee_count: ctr.mul_ee_count,
        sq_e_count: ctr.sq_e_count,
        e_k_muls: ctr.e_k_muls,
        k_k_muls: ctr.k_k_muls,
        clmul64_total: ctr.clmul64_total(),
        bytecode_point: bus.bytecode_point,
        bytecode_value: bus.bytecode_value,
        proof_bytes: proof.len(),
        layout_rows: rows,
        log_mem,
    })
}

pub fn verify_stage1_with_bytecode(
    bc: &verifier::Bytecode,
    expected_s1_vk: &[u8; 32],
    pub_in: [F192; 2],
    proof: &[u8],
) -> Result<VerifyStats, &'static str> {
    if &bc.fiat_shamir_iv() != expected_s1_vk {
        return Err("bytecode fiat_shamir_iv != expected_s1_vk");
    }
    let stats = verify_stage1(expected_s1_vk, pub_in, proof)?;
    let pt_v: Vec<verifier::E> = stats.bytecode_point.iter().map(|x| (*x).into()).collect();
    let got = bc.evaluate(&pt_v).map_err(|_| "bytecode eval failed")?;
    if F192::from(got) != stats.bytecode_value {
        return Err("deferred bytecode evaluation mismatch");
    }
    Ok(stats)
}

#[cfg(test)]
mod e2e_tests {
    use super::*;
    use std::path::Path;
    use std::time::Instant;

    #[derive(serde::Deserialize)]
    struct BcJson {
        stacked_bytecode_u64: Vec<u64>,
    }
    #[derive(serde::Deserialize)]
    struct MetaJson {
        public_input_bytes_hex: String,
    }
    fn hex_to_bytes32(hex_s: &str) -> [u8; 32] {
        (0..hex_s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex_s[i..i + 2], 16).unwrap())
            .collect::<Vec<u8>>()
            .try_into()
            .unwrap()
    }

    #[test]
    fn e2e_stage1_dev16k_and_1m_with_tamper() {
        let prog = lean_agg::compile_kbc6_full_verifier();
        let sb = prog.stacked_bytecode();
        let v_bc = verifier::Bytecode::new(&sb).unwrap();
        let expected_vk = v_bc.fiat_shamir_iv();
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");

        for (name, rel_dir) in [
            ("dev16k_rate4", "fixtures/stock_leanvm_dev16k_rate4"),
            ("1m_rate4", "fixtures/stock_leanvm_1m_rate4"),
        ] {
            let dir_pb = root.join(rel_dir);
            let dir = dir_pb.as_path();
            let bc: BcJson =
                serde_json::from_slice(&std::fs::read(dir.join("bytecode.json")).unwrap()).unwrap();
            let meta: MetaJson =
                serde_json::from_slice(&std::fs::read(dir.join("program_meta.json")).unwrap()).unwrap();
            let pi_bytes = hex_to_bytes32(meta.public_input_bytes_hex.trim());
            let inner_proof = std::fs::read(dir.join("proof.bin")).unwrap();

            // 1. Inner proof.bin tamper rejection (build_witness_and_pub or execute must reject!)
            let mut tampered_inner = inner_proof.clone();
            let mid = tampered_inner.len() / 2;
            tampered_inner[mid] ^= 1;
            let inner_tamper_res =
                lean_agg::build_witness_and_pub(&bc.stacked_bytecode_u64, &pi_bytes, &tampered_inner)
                    .and_then(|(w, pi, _)| cpu_trace::execute(&prog, &w, pi).map_err(|e| format!("{e}")));
            assert!(inner_tamper_res.is_err(), "[{name}] tampered inner proof must fail");

            let (witness, pub_in, _) =
                lean_agg::build_witness_and_pub(&bc.stacked_bytecode_u64, &pi_bytes, &inner_proof).unwrap();
            let t_exec = Instant::now();
            let exec = cpu_trace::execute(&prog, &witness, pub_in).unwrap();
            let exec_ms = t_exec.elapsed().as_secs_f64() * 1e3;

            let cfg = Stage1WhirConfig::jb124(MAIN_LOG_VARS);
            let t_prove = Instant::now();
            let s1_proof = prove_stage1(&prog, &exec, &expected_vk, pub_in, cfg).expect("prove_stage1");
            let prove_ms = t_prove.elapsed().as_secs_f64() * 1e3;

            let t_ver = Instant::now();
            let stats =
                verify_stage1_with_bytecode(&v_bc, &expected_vk, pub_in, &s1_proof).expect("verify_stage1_with_bytecode");
            let ver_ms = t_ver.elapsed().as_secs_f64() * 1e3;

            eprintln!(
                "[{name}] exec={exec_ms:.1}ms prove={prove_ms:.1}ms verify={ver_ms:.2}ms bytes={} keccak={} f192_muls={} (mul_ee={} sq_e={} e_k={} clmul64={})",
                stats.proof_bytes,
                stats.keccak_f_calls,
                stats.f192_muls,
                stats.mul_ee_count,
                stats.sq_e_count,
                stats.e_k_muls,
                stats.clmul64_total,
            );
            assert!(stats.keccak_f_calls <= MAX_STAGE1_KECCAKS);

            // 2. Outer tamper checks (header, pub_in, vk, middle byte, last byte)
            let mut bad_vk = expected_vk;
            bad_vk[0] ^= 1;
            assert!(verify_stage1(&bad_vk, pub_in, &s1_proof).is_err(), "[{name}] wrong vk must fail");

            let mut bad_pi = pub_in;
            bad_pi[0].c0 ^= 1;
            assert!(verify_stage1(&expected_vk, bad_pi, &s1_proof).is_err(), "[{name}] wrong pub_in must fail");

            for pos in [10, s1_proof.len() / 3, s1_proof.len() / 2, s1_proof.len() - 1] {
                let mut bad_proof = s1_proof.clone();
                bad_proof[pos] ^= 0x01;
                assert!(
                    verify_stage1_with_bytecode(&v_bc, &expected_vk, pub_in, &bad_proof).is_err(),
                    "[{name}] outer tamper at byte {pos} must fail"
                );
            }
        }
    }
}
