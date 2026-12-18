//! Full 3-stage E2E prover, 4-layer tamper verifier, proof exporter, and Solidity metadata exporter.

use std::path::Path;
use std::time::Instant;

use p128_whir::field::P128;
use p128_whir::whir::{WhirConfig, build_fixed4_vk, build_fixed_vk};
use primitives::field::F192;
use stage1_bin::cpu_trace;
use stage1_bin::layout::MAIN_LOG_VARS as S1_MAIN_LOG_VARS;
use stage1_bin::whir::Stage1WhirConfig;
use stage1_bin::{prove_stage1, verify_stage1, verify_stage1_with_bytecode};
use stage2_p128::clmul_tables::build_fixed_poly as build_s2_fixed_poly;
use stage2_p128::layout::{MAIN_VARS as S2_MAIN_VARS, VmS2Layout};
use stage2_p128::microvm::{build_verify_stage1_program, execute_microvm};
use stage2_p128::stage2_air::{Stage2Proof, prove_stage2, verify_stage2};
use stage3_p128::circuit::{
    AUX_LEN, AUX_VARS, FIXED_LEN, FIXED_VARS, KECCAK_IO_PACK_FIXED_COLS,
    KECCAK_IO_PACK_MAIN_COLS, KECCAK_IO_PACK_ROWS, KECCAK_IO_PACK_TAU, KECCAK_S3_FIXED_COLS,
    KECCAK_S3_MAIN_COLS, KECCAK_S3_ROWS, KECCAK_S3_TAU, LOGUP_DEPTH, LOGUP_LEAVES, MAIN_LEN,
    MAIN_VARS, MAX_TABLE_TAU, NUM_PUB_GATES, P128_GATES_FIXED_COLS, P128_GATES_MAIN_COLS,
    P128_GATES_ROWS, P128_GATES_TAU, S3Layout, SEP_KECCAK_IO, SEP_KECCAK_U16, SEP_WIRE,
    SIMPLE_GATES_FIXED_COLS, SIMPLE_GATES_MAIN_COLS, SIMPLE_GATES_ROWS, SIMPLE_GATES_TAU,
    TABLE_SUMCHECK_MAX_DEG, TABLE_SUMCHECK_STEP_DEG, WIRE_GATE_BASE, WIRE_KEC_BASE,
    WIRE_SIMPLE_BASE, execute_circuit_witness, pack_pub_inputs,
};
use stage3_p128::keccak_gkr_s3::{
    INST_VARS as S3_KEC_INST_VARS, KECCAK_SEGMENTS as S3_KEC_SEGMENTS,
    KECCAK_STATES as S3_KEC_STATES, N_PERMS as S3_KEC_N_PERMS, PERM_VARS as S3_KEC_PERM_VARS,
    ROUNDS_PER_SEG as S3_KEC_ROUNDS_PER_SEG, TOTAL_GKR_VARS as S3_KEC_TOTAL_GKR_VARS,
    Z_VARS as S3_KEC_Z_VARS,
};
use stage3_p128::stage3_air::{
    S3_KEC_CONSTR_COLS, S3_TABLE_COL_EVALS_LEN, STAGE3_LOGUP_GRIND_BITS, STAGE3_PROTOCOL_DOMAIN,
    Stage3Proof, build_s3_fixed_poly, f192_to_be32_bytes, prove_stage3, s3_config_jb122_256x,
    verify_stage3,
};
use stage3_p128::verify_s2_circuit::{compile_verify_s2_circuit, keccak_trace_to_perm_states};

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(2 + bytes.len() * 2);
    out.push_str("0x");
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 15) as usize] as char);
    }
    out
}

fn whir_config_json(name: &str, cfg: &WhirConfig, root: [u8; 32]) -> serde_json::Value {
    serde_json::json!({
        "name": name,
        "expected_s3_root_fixed_hex": hex_encode(&root),
        "num_vars": cfg.num_vars,
        "fixed_vars": cfg.fixed_vars,
        "aux_vars": cfg.aux_vars,
        "fold_0": cfg.fold_0,
        "fold_rest": cfg.fold_rest,
        "rest_rounds": cfg.rest_rounds,
        "final_vars": cfg.final_vars,
        "final_coeffs_len": cfg.final_coeffs_len(),
        "domain0_log": cfg.domain0_log,
        "domain_reductions": cfg.domain_reductions,
        "pow_bits": cfg.pow_bits,
        "queries": cfg.queries,
        "fold_grind_bits": cfg.fold_grind_bits,
        "ood_grind_bits": cfg.ood_grind_bits,
        "batch_grind_bits": cfg.batch_grind_bits,
        "logup_grind_bits": STAGE3_LOGUP_GRIND_BITS,
    })
}

struct FixtureBundle {
    expected_vk: [u8; 32],
    pub_in: [[u64; 3]; 2],
    s1_secs: f64,
    s1_bytes: usize,
    s1_keccak_calls: usize,
    s2_secs: f64,
    s2_bytes: usize,
    s2_verify_ms: f64,
    s2_keccak_perms: usize,
    perm_states: Vec<[u64; 25]>,
    pub_inputs: [u64; NUM_PUB_GATES],
}

fn run_stage1_and_stage2(
    name: &'static str,
    fixture_dir: &str,
    s2_layout: &VmS2Layout,
    s2_cfg: &WhirConfig,
    vk_s2: &p128_whir::whir::FixedWhir4Vk,
    s2_prog: &stage2_p128::microvm::MicroProgram,
    expected_s3_perms: usize,
) -> FixtureBundle {
    let dir = Path::new(fixture_dir);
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

    let isa_prog = lean_agg::compile_kbc6_full_verifier();
    let sb = isa_prog.stacked_bytecode();
    let v_bc = verifier::Bytecode::new(&sb).unwrap();
    let expected_vk = v_bc.fiat_shamir_iv();

    // Layer 1 tamper check: bit-flip inside inner proof.bin
    {
        let mut bad_inner = inner_proof.clone();
        let mid = bad_inner.len() / 2;
        bad_inner[mid] ^= 1;
        let inner_ok = match lean_agg::build_witness_and_pub(&bc_u64, &pi_bytes, &bad_inner) {
            Ok((w_bad, pi_bad, _)) => match cpu_trace::execute(&isa_prog, &w_bad, pi_bad) {
                Ok(ex_bad) => ex_bad.unconstrained_reads.is_empty(),
                Err(_) => false,
            },
            Err(_) => false,
        };
        assert!(!inner_ok, "[{name}] Layer 1 inner proof.bin tamper must fail!");
    }

    // Live Stage 1 prove & verify
    let t_s1 = Instant::now();
    let (w_s1, pub_in_f192, _) =
        lean_agg::build_witness_and_pub(&bc_u64, &pi_bytes, &inner_proof).unwrap();
    let exec_s1 = cpu_trace::execute(&isa_prog, &w_s1, pub_in_f192).unwrap();
    assert!(exec_s1.unconstrained_reads.is_empty());
    let s1_cfg = Stage1WhirConfig::jb124(S1_MAIN_LOG_VARS);
    let s1_proof = prove_stage1(&isa_prog, &exec_s1, &expected_vk, pub_in_f192, s1_cfg)
        .expect("prove_stage1");
    let s1_secs = t_s1.elapsed().as_secs_f64();
    let s1_stats = verify_stage1_with_bytecode(&v_bc, &expected_vk, pub_in_f192, &s1_proof)
        .expect("verify_stage1_with_bytecode");
    let pub_in = [
        [pub_in_f192[0].c0, pub_in_f192[0].c1, pub_in_f192[0].c2],
        [pub_in_f192[1].c0, pub_in_f192[1].c1, pub_in_f192[1].c2],
    ];
    println!(
        "[{name}] Stage 1: prove={s1_secs:.3}s bytes={} keccak_calls={}",
        s1_proof.len(),
        s1_stats.keccak_f_calls
    );

    // Layer 2 tamper check: Stage 1 proof bit-flip fails both verify_stage1 and Stage 2 microvm
    {
        let mut bad_s1 = s1_proof.clone();
        let mid = bad_s1.len() / 2;
        bad_s1[mid] ^= 1;
        assert!(verify_stage1(&expected_vk, pub_in_f192, &bad_s1).is_err());
        assert!(
            execute_microvm(s2_prog, expected_vk, pub_in, &bad_s1, 327_680, true).is_err(),
            "[{name}] Layer 2 Stage 1 tamper must fail microvm!"
        );
    }

    // Live Stage 2 prove & verify
    let t_s2 = Instant::now();
    let exec_s2 =
        execute_microvm(s2_prog, expected_vk, pub_in, &s1_proof, 327_680, true).unwrap();
    let (s2_proof, s2_timings) =
        prove_stage2(s2_cfg, s2_layout, vk_s2, s2_prog, &exec_s2, expected_vk, pub_in);
    let s2_secs = t_s2.elapsed().as_secs_f64();
    let s2_bytes = s2_proof.to_bytes();
    let (s2_dec, s2_used) = Stage2Proof::decode_from(s2_cfg, s2_layout, &s2_bytes).unwrap();
    assert_eq!(s2_used, s2_bytes.len());
    let vr2 = verify_stage2(s2_cfg, s2_layout, vk_s2.root, expected_vk, pub_in, &s2_dec)
        .expect("verify_stage2");
    assert_eq!(
        vr2.keccak_trace.len(),
        expected_s3_perms,
        "[{name}] Stage 2 Keccak perms != Stage 3 circuit expected_perms"
    );
    println!(
        "[{name}] Stage 2: prove={s2_secs:.3}s (whir={:.3}s logup={:.3}s eval={:.3}s) verify={:.3}ms bytes={} keccak_perms={}",
        s2_timings.whir_secs,
        s2_timings.logup_gkr_secs,
        s2_timings.eval_sc_secs,
        vr2.verify_secs * 1e3,
        s2_bytes.len(),
        vr2.keccak_trace.len(),
    );

    // Layer 3 tamper check: Stage 2 proof bit-flip & claim tamper
    {
        let mut bad_s2_bytes = s2_bytes.clone();
        let mid = bad_s2_bytes.len() / 2;
        bad_s2_bytes[mid] ^= 1;
        if let Ok((dec_bad, _)) = Stage2Proof::decode_from(s2_cfg, s2_layout, &bad_s2_bytes) {
            assert!(
                verify_stage2(s2_cfg, s2_layout, vk_s2.root, expected_vk, pub_in, &dec_bad)
                    .is_err(),
                "[{name}] Layer 3 Stage 2 proof tamper must fail!"
            );
        }
        let mut bad_s2 = s2_dec.clone();
        bad_s2.eval_claims[1] += P128::ONE;
        assert!(verify_stage2(s2_cfg, s2_layout, vk_s2.root, expected_vk, pub_in, &bad_s2).is_err());
    }

    let perm_states = keccak_trace_to_perm_states(&vr2.keccak_trace);
    let pub_inputs = pack_pub_inputs(&vk_s2.root, &expected_vk, pub_in);

    FixtureBundle {
        expected_vk,
        pub_in,
        s1_secs,
        s1_bytes: s1_proof.len(),
        s1_keccak_calls: s1_stats.keccak_f_calls,
        s2_secs,
        s2_bytes: s2_bytes.len(),
        s2_verify_ms: vr2.verify_secs * 1e3,
        s2_keccak_perms: vr2.keccak_trace.len(),
        perm_states,
        pub_inputs,
    }
}

fn prove_export_and_tamper_stage3(
    tag: &str,
    out_path: &str,
    cfg: &WhirConfig,
    s3_layout: &S3Layout,
    vk_s3: &p128_whir::whir::FixedWhirVk,
    p_fixed_s3: &[P128],
    circuit: &stage3_p128::circuit::Stage3Circuit,
    expected_s2_root_fixed: [u8; 32],
    bundle: &FixtureBundle,
) -> (serde_json::Value, Stage3Proof) {
    let t_wit = Instant::now();
    let wit = execute_circuit_witness(circuit, &bundle.pub_inputs, &bundle.perm_states);
    let wit_secs = t_wit.elapsed().as_secs_f64();

    let (s3_proof, s3_timings) = prove_stage3(
        cfg,
        s3_layout,
        vk_s3,
        p_fixed_s3,
        &wit,
        expected_s2_root_fixed,
        bundle.expected_vk,
        bundle.pub_in,
    );
    let bytes = s3_proof.to_bytes();
    let (dec, used) = Stage3Proof::decode_from(cfg, &bytes).unwrap();
    assert_eq!(used, bytes.len());
    let vr3 = verify_stage3(
        cfg,
        s3_layout,
        vk_s3.root,
        expected_s2_root_fixed,
        bundle.expected_vk,
        bundle.pub_in,
        &dec,
    )
    .expect("verify_stage3");

    println!(
        "[{tag}] Stage 3: wit_exec={wit_secs:.3}s prove={:.3}s (commit_main={:.3}s kec_gkr={:.3}s aux={:.3}s logup={:.3}s tbl={:.3}s eval={:.3}s whir={:.3}s) verify={:.3}ms bytes={}",
        s3_timings.total_secs,
        s3_timings.commit_main_secs,
        s3_timings.keccak_gkr_secs,
        s3_timings.aux_build_commit_secs,
        s3_timings.logup_gkr_secs,
        s3_timings.table_sc_secs,
        s3_timings.eval_sc_secs,
        s3_timings.whir_secs,
        vr3.verify_secs * 1e3,
        bytes.len(),
    );

    // Layer 4 tamper checks
    {
        let mut bad_s3_root = vk_s3.root;
        bad_s3_root[0] ^= 1;
        assert!(
            verify_stage3(
                cfg,
                s3_layout,
                bad_s3_root,
                expected_s2_root_fixed,
                bundle.expected_vk,
                bundle.pub_in,
                &dec,
            )
            .is_err()
        );

        let mut bad_s2_root = expected_s2_root_fixed;
        bad_s2_root[0] ^= 1;
        assert!(
            verify_stage3(
                cfg,
                s3_layout,
                vk_s3.root,
                bad_s2_root,
                bundle.expected_vk,
                bundle.pub_in,
                &dec,
            )
            .is_err()
        );

        let mut bad_vk = bundle.expected_vk;
        bad_vk[0] ^= 1;
        assert!(
            verify_stage3(
                cfg,
                s3_layout,
                vk_s3.root,
                expected_s2_root_fixed,
                bad_vk,
                bundle.pub_in,
                &dec,
            )
            .is_err()
        );

        let mut bad_pi = bundle.pub_in;
        bad_pi[0][0] ^= 1;
        assert!(
            verify_stage3(
                cfg,
                s3_layout,
                vk_s3.root,
                expected_s2_root_fixed,
                bundle.expected_vk,
                bad_pi,
                &dec,
            )
            .is_err()
        );

        let mut bad_claims = dec.clone();
        bad_claims.eval_claims[1] += P128::ONE;
        assert!(
            verify_stage3(
                cfg,
                s3_layout,
                vk_s3.root,
                expected_s2_root_fixed,
                bundle.expected_vk,
                bundle.pub_in,
                &bad_claims,
            )
            .is_err()
        );

        for pos in [10, bytes.len() / 3, bytes.len() / 2, bytes.len() - 1] {
            let mut bad_bytes = bytes.clone();
            bad_bytes[pos] ^= 1;
            if let Ok((dec_bad, _)) = Stage3Proof::decode_from(cfg, &bad_bytes) {
                assert!(
                    verify_stage3(
                        cfg,
                        s3_layout,
                        vk_s3.root,
                        expected_s2_root_fixed,
                        bundle.expected_vk,
                        bundle.pub_in,
                        &dec_bad,
                    )
                    .is_err(),
                    "[{tag}] Stage 3 byte tamper at {pos} must fail!"
                );
            }
        }
    }

    if let Some(parent) = Path::new(out_path).parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(out_path, &bytes).unwrap();
    let e2e_secs = bundle.s1_secs + bundle.s2_secs + wit_secs + s3_timings.total_secs;
    let info = serde_json::json!({
        "tag": tag,
        "path": out_path,
        "proof_bytes": bytes.len(),
        "s1_prove_secs": bundle.s1_secs,
        "s1_bytes": bundle.s1_bytes,
        "s1_keccak_calls": bundle.s1_keccak_calls,
        "s2_prove_secs": bundle.s2_secs,
        "s2_verify_ms": bundle.s2_verify_ms,
        "s2_bytes": bundle.s2_bytes,
        "s2_keccak_perms": bundle.s2_keccak_perms,
        "s3_witness_exec_secs": wit_secs,
        "s3_prove_secs": s3_timings.total_secs,
        "s3_verify_ms": vr3.verify_secs * 1e3,
        "e2e_3stage_secs": e2e_secs,
    });
    (info, s3_proof)
}

fn main() {
    let mut out_dir_arg = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("artifacts");
    let mut fixture_mode = String::from("both");
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out-dir" => {
                let v = args.next().expect("--out-dir requires a value");
                out_dir_arg = Path::new(&v).to_path_buf();
            }
            "--fixture" => {
                fixture_mode = args.next().expect("--fixture requires dev16k|1m|both");
            }
            other => panic!("unknown flag `{other}` (expected --fixture dev16k|1m|both --out-dir <dir>)"),
        }
    }
    std::fs::create_dir_all(&out_dir_arg).unwrap();
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dev_dir = repo_root.join("fixtures/stock_leanvm_dev16k_rate4");
    let m1_dir = repo_root.join("fixtures/stock_leanvm_1m_rate4");

    let t_compile = Instant::now();
    let (circuit, c_stats) = compile_verify_s2_circuit();
    let compile_secs = t_compile.elapsed().as_secs_f64();
    println!(
        "Compiled Stage 3 VerifyS2Circuit in {compile_secs:.3}s: {c_stats:#?}"
    );

    let s3_layout = S3Layout::build();
    let p_fixed_s3 = build_s3_fixed_poly(&s3_layout, &circuit);
    let cfg_s3 = s3_config_jb122_256x();

    let s2_layout = VmS2Layout::build();
    let s2_prog = build_verify_stage1_program();
    let s2_cfg = WhirConfig::stage2_jb122(S2_MAIN_VARS);
    let p_fixed_s2 = build_s2_fixed_poly(&s2_prog);
    let vk_s2 = build_fixed4_vk(&p_fixed_s2, &s2_cfg);
    let vk_s2_root = vk_s2.root;
    println!("Stage 2 fixed_vk_root={}", hex_encode(&vk_s2_root));

    let run_dev = fixture_mode == "dev16k" || fixture_mode == "both";
    let run_1m = fixture_mode == "1m" || fixture_mode == "both";
    assert!(run_dev || run_1m, "invalid --fixture `{fixture_mode}`");

    let dev_bundle = if run_dev {
        Some(run_stage1_and_stage2(
            "dev16k",
            dev_dir.to_str().unwrap(),
            &s2_layout,
            &s2_cfg,
            &vk_s2,
            &s2_prog,
            c_stats.total_perms,
        ))
    } else {
        None
    };

    let m1_bundle = if run_1m {
        Some(run_stage1_and_stage2(
            "1m",
            m1_dir.to_str().unwrap(),
            &s2_layout,
            &s2_cfg,
            &vk_s2,
            &s2_prog,
            c_stats.total_perms,
        ))
    } else {
        None
    };

    // Release Stage 2 Merkle tree before allocating Stage 3's domain0_log=31 fixed VK.
    drop(vk_s2);
    drop(p_fixed_s2);

    let t_vk = Instant::now();
    let vk_s3 = build_fixed_vk(&p_fixed_s3, &cfg_s3);
    println!(
        "Built Stage 3 fixed VK in {:.3}s: jb122_256x={}",
        t_vk.elapsed().as_secs_f64(),
        hex_encode(&vk_s3.root),
    );

    let mut proof_sample_opt: Option<Stage3Proof> = None;
    let mut proof_infos: Vec<serde_json::Value> = Vec::new();
    let mut expected_s1_vk: Option<[u8; 32]> = None;
    let mut dev_pub_in: Option<[[u64; 3]; 2]> = None;
    let mut m1_pub_in: Option<[[u64; 3]; 2]> = None;

    if let Some(dev_bundle) = dev_bundle {
        expected_s1_vk = Some(dev_bundle.expected_vk);
        dev_pub_in = Some(dev_bundle.pub_in);
        let out_path = out_dir_arg.join("s3_dev16k.bin");
        let (info, ps) = prove_export_and_tamper_stage3(
            "dev16k_jb122",
            out_path.to_str().unwrap(),
            &cfg_s3,
            &s3_layout,
            &vk_s3,
            &p_fixed_s3,
            &circuit,
            vk_s2_root,
            &dev_bundle,
        );
        proof_infos.push(info);
        proof_sample_opt = Some(ps);
    }

    if let Some(m1_bundle) = m1_bundle {
        if let Some(prev) = expected_s1_vk {
            assert_eq!(prev, m1_bundle.expected_vk);
        }
        expected_s1_vk = Some(m1_bundle.expected_vk);
        m1_pub_in = Some(m1_bundle.pub_in);
        let out_path = out_dir_arg.join("s3_1m.bin");
        let (info, ps) = prove_export_and_tamper_stage3(
            "1m_jb122",
            out_path.to_str().unwrap(),
            &cfg_s3,
            &s3_layout,
            &vk_s3,
            &p_fixed_s3,
            &circuit,
            vk_s2_root,
            &m1_bundle,
        );
        proof_infos.push(info);
        if proof_sample_opt.is_none() {
            proof_sample_opt = Some(ps);
        }
    }

    let proof_sample = proof_sample_opt.unwrap();
    let expected_s1_vk = expected_s1_vk.unwrap();

    // Compute exact proof wire byte section sizes from real `Stage3Proof`
    let mut gkr_buf = Vec::new();
    proof_sample.keccak_gkr.encode_into(&mut gkr_buf);
    let mut lg_buf = Vec::new();
    proof_sample.logup_gkr.encode_into(&mut lg_buf);
    let mut whir_buf = Vec::new();
    proof_sample.whir.encode_body_into(&mut whir_buf);

    let meta = serde_json::json!({
        "protocol_version": String::from_utf8_lossy(STAGE3_PROTOCOL_DOMAIN),
        "fixed_vars": FIXED_VARS,
        "fixed_len": FIXED_LEN,
        "main_vars": MAIN_VARS,
        "main_len": MAIN_LEN,
        "aux_vars": AUX_VARS,
        "aux_len": AUX_LEN,
        "logup_depth": LOGUP_DEPTH,
        "logup_leaves": LOGUP_LEAVES,
        "max_table_tau": MAX_TABLE_TAU,
        "table_sumcheck_max_deg": TABLE_SUMCHECK_MAX_DEG,
        "table_sumcheck_step_deg": TABLE_SUMCHECK_STEP_DEG,
        "keccak_gkr": {
            "perm_vars": S3_KEC_PERM_VARS,
            "seg_vars": S3_KEC_INST_VARS - S3_KEC_PERM_VARS,
            "inst_vars": S3_KEC_INST_VARS,
            "z_vars": S3_KEC_Z_VARS,
            "total_gkr_vars": S3_KEC_TOTAL_GKR_VARS,
            "rounds_per_seg": S3_KEC_ROUNDS_PER_SEG,
            "keccak_segments": S3_KEC_SEGMENTS,
            "keccak_states": S3_KEC_STATES,
            "n_perms": S3_KEC_N_PERMS,
            "wire_bytes": gkr_buf.len(),
            "wire_scalars": gkr_buf.len() / 16,
        },
        "logup_gkr": {
            "depth": LOGUP_DEPTH,
            "wire_bytes": lg_buf.len(),
            "wire_scalars": lg_buf.len() / 16,
        },
        "table_sumcheck": {
            "rounds": MAX_TABLE_TAU,
            "step_deg": TABLE_SUMCHECK_STEP_DEG,
            "wire_bytes": MAX_TABLE_TAU * TABLE_SUMCHECK_STEP_DEG * 16,
            "table_col_evals_len": S3_TABLE_COL_EVALS_LEN,
            "table_col_evals_bytes": S3_TABLE_COL_EVALS_LEN * 16,
            "kec_constr_cols": S3_KEC_CONSTR_COLS,
            "kec_io_last_grp_subs": [8, 17],
            "table_col_evals_order": [
                "kec_m0..11 (12)",
                "kec_f_force_zero (1)",
                "gates_a,b,c (3)",
                "gates_qm,ql,qr,qc,qout (5)",
                "simple_a,b,c (3)",
                "simple_f_is_add (1)"
            ],
            "simple_gate_formula": "((1 - f_is_add) * (a*b - c) + f_is_add * (a + b - c)) * alpha_21",
        },
        "eval_sumcheck": {
            "rounds": MAIN_VARS,
            "polys_bytes": MAIN_VARS * 2 * 16,
            "eval_claims_bytes": 3 * 16,
            "num_pub_gates": NUM_PUB_GATES,
            "pub_inputs_order": [
                "s2_root_fixed_le0..3 (4)",
                "s1_vk_le0..3 (4)",
                "pub_in0_le0..2 (3)",
                "pub_in1_le0..2 (3)"
            ],
        },
        "table_shapes": {
            "keccak_s3": { "tau": KECCAK_S3_TAU, "rows": KECCAK_S3_ROWS, "main_cols": KECCAK_S3_MAIN_COLS, "fixed_cols": KECCAK_S3_FIXED_COLS },
            "p128_gates": { "tau": P128_GATES_TAU, "rows": P128_GATES_ROWS, "main_cols": P128_GATES_MAIN_COLS, "fixed_cols": P128_GATES_FIXED_COLS },
            "simple_gates": { "tau": SIMPLE_GATES_TAU, "rows": SIMPLE_GATES_ROWS, "main_cols": SIMPLE_GATES_MAIN_COLS, "fixed_cols": SIMPLE_GATES_FIXED_COLS },
            "keccak_io_pack": { "tau": KECCAK_IO_PACK_TAU, "rows": KECCAK_IO_PACK_ROWS, "main_cols": KECCAK_IO_PACK_MAIN_COLS, "fixed_cols": KECCAK_IO_PACK_FIXED_COLS },
        },
        "bus_separators": {
            "SEP_KECCAK_U16": SEP_KECCAK_U16,
            "SEP_KECCAK_IO": SEP_KECCAK_IO,
            "SEP_WIRE": SEP_WIRE,
        },
        "wire_bases": {
            "WIRE_GATE_BASE": WIRE_GATE_BASE,
            "WIRE_SIMPLE_BASE": WIRE_SIMPLE_BASE,
            "WIRE_KEC_BASE": WIRE_KEC_BASE,
        },
        "layout": s3_layout,
        "circuit_stats": {
            "gates_header": c_stats.gates_header,
            "gates_keccak_gkr": c_stats.gates_keccak_gkr,
            "gates_logup_gkr": c_stats.gates_logup_gkr,
            "gates_table_sc": c_stats.gates_table_sc,
            "gates_eval_sc": c_stats.gates_eval_sc,
            "gates_whir": c_stats.gates_whir,
            "general_gates": c_stats.general_gates,
            "simple_gates": c_stats.simple_gates,
            "total_gates": c_stats.total_gates,
            "total_perms": c_stats.total_perms,
            "total_io_pack": c_stats.total_io_pack,
        },
        "expected_s3_root_fixed_hex": hex_encode(&vk_s3.root),
        "expected_s2_root_fixed_hex": hex_encode(&vk_s2_root),
        "expected_s1_vk_digest_hex": hex_encode(&expected_s1_vk),
        "pub_in_dev16k_be32_hex": dev_pub_in.map(|p| [hex_encode(&f192_to_be32_bytes(p[0])), hex_encode(&f192_to_be32_bytes(p[1]))]),
        "pub_in_1m_be32_hex": m1_pub_in.map(|p| [hex_encode(&f192_to_be32_bytes(p[0])), hex_encode(&f192_to_be32_bytes(p[1]))]),
        "pub_in_dev16k_u64s": dev_pub_in,
        "pub_in_1m_u64s": m1_pub_in,
        "schedule": whir_config_json("jb122_256x", &cfg_s3, vk_s3.root),
        "wire_sections": {
            "root_main_bytes": 32,
            "keccak_gkr_bytes": gkr_buf.len(),
            "logup_nonce_bytes": 8,
            "root_aux_bytes": 32,
            "logup_gkr_bytes": lg_buf.len(),
            "table_sc_polys_bytes": MAX_TABLE_TAU * TABLE_SUMCHECK_STEP_DEG * 16,
            "table_col_evals_bytes": S3_TABLE_COL_EVALS_LEN * 16,
            "eval_sc_polys_bytes": MAIN_VARS * 2 * 16,
            "eval_claims_bytes": 3 * 16,
            "whir_body_bytes": whir_buf.len(),
        },
        "proofs": proof_infos,
    });
    let meta_path = out_dir_arg.join("sol_stage3_metadata.json");
    std::fs::write(&meta_path, serde_json::to_vec_pretty(&meta).unwrap()).unwrap();
    println!("Exported metadata -> {}", meta_path.display());
    let _ = F192::ZERO;
}
