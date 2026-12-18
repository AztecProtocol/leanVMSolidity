pub mod clmul_tables;
pub mod keccak_gkr;
pub mod layout;
pub mod logup_gkr;
pub mod microvm;
pub mod stage2_air;
pub mod sumcheck_util;

#[cfg(test)]
pub(crate) fn fixture_stage1(name: &str) -> ([u8; 32], [[u64; 3]; 2], Vec<u8>) {
    use std::path::Path;
    use std::sync::OnceLock;

    static DEV16K: OnceLock<([u8; 32], [[u64; 3]; 2], Vec<u8>)> = OnceLock::new();
    static ONE_M: OnceLock<([u8; 32], [[u64; 3]; 2], Vec<u8>)> = OnceLock::new();

    let cell = match name {
        "dev16k" => &DEV16K,
        "1m" => &ONE_M,
        _ => panic!("unknown fixture `{name}`"),
    };
    cell.get_or_init(|| {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join("fixtures")
            .join(format!("stock_leanvm_{name}_rate4"));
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
        let bc_u64: Vec<u64> = serde_json::from_value(bc_json["stacked_bytecode_u64"].clone()).unwrap();
        let inner_proof = std::fs::read(dir.join("proof.bin")).unwrap();

        let prog = lean_agg::compile_kbc6_full_verifier();
        let sb = prog.stacked_bytecode();
        let v_bc = verifier::Bytecode::new(&sb).unwrap();
        let expected_vk = v_bc.fiat_shamir_iv();
        let (witness, pub_in, _) =
            lean_agg::build_witness_and_pub(&bc_u64, &pi_bytes, &inner_proof).unwrap();
        let exec = stage1_bin::cpu_trace::execute(&prog, &witness, pub_in).unwrap();
        let s1_bytes = stage1_bin::prove_stage1(
            &prog,
            &exec,
            &expected_vk,
            pub_in,
            stage1_bin::whir::Stage1WhirConfig::jb100(stage1_bin::layout::MAIN_LOG_VARS),
        )
        .unwrap();
        let pub_u64 = [
            [pub_in[0].c0, pub_in[0].c1, pub_in[0].c2],
            [pub_in[1].c0, pub_in[1].c1, pub_in[1].c2],
        ];
        (expected_vk, pub_u64, s1_bytes)
    })
    .clone()
}
