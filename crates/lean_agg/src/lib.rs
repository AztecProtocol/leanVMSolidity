mod cells;
mod child;
mod claim_pool;
mod deferred;
mod error;
mod guest;
mod hints;
mod placeholders;
mod statement;

pub use child::gen_verify;
pub use error::AggregateError;
pub use guest::GUEST_SOURCE;
pub use placeholders::placeholder_map;
pub use verifier::{MAX_LOG_INV_RATE, MIN_LOG_INV_RATE};

pub const MAX_RECURSIONS: usize = 16;
pub const PROTOCOL_VERSION: u32 = 8;

/// Convert a `verifier::E` scalar into `primitives::field::F192`.
pub fn to_f192(s: verifier::E) -> primitives::field::F192 {
    primitives::field::F192::new(s.c0, s.c1, s.c2)
}

/// Compile a standalone `kbc = 6` (`2^6 = 64` inner instructions, `1024` stacked words) verifier guest
/// using unmodified stock `verify_sub` plus full `stacked_bytecode` Keccak-IV & MLE verification.
pub fn compile_kbc6_full_verifier() -> isa::Program {
    let kbc = 6usize;
    let prefix = GUEST_SOURCE
        .split("\n@inline\ndef verify_lean_xmss")
        .next()
        .expect("prefix before verify_lean_xmss");

    // Verify:
    // 1. (pub_ptr[1], GEN[1]) == keccak_cells([iv_0, iv_1, pi_0, pi_1])
    // 2. Full `verify_sub(pi_0, pi_1, iv_0, iv_1, g_squares, defer_out)` from stock lean_ethereum.py
    // 3. `stacked_bytecode` (1024 K-words) hashes with `TAG = b"leanvm-v1"` to `(iv_0, iv_1)`
    //    AND evaluates `stacked_bytecode(zeta, bc_point) == defer_out[FRESH_BC_VALUE]`!
    let custom_main = r#"
def main():
    g_squares = exponent_tables()

    byte_tab = HeapBuf(256)
    for n in unroll(0, 256):
        byte_tab[GEN ** n] = const(n)

    hdr = StackBuf(4)
    hint_witness(hdr, "hdr_iv_pi")
    iv_0 = hdr[0]
    iv_1 = hdr[1]
    pi_0 = hdr[2]
    pi_1 = hdr[3]
    out_st = StackBuf(2)
    keccak_cells([iv_0, iv_1, pi_0, pi_1], out_st)
    pub_ptr = GEN ** 0
    assert pub_ptr[1] == out_st[0]
    assert GEN[1] == out_st[1]

    defer_out = HeapBuf(DEFER_SIZE)
    verify_sub(pi_0, pi_1, iv_0, iv_1, g_squares, defer_out)

    # Hint 8192 bytes of stacked_bytecode (1024 u64 words LE) as g^byte (0 <= byte < 256)
    bc_bytes = HeapBuf(8192)
    hint_witness(bc_bytes[0:8192], "bc_bytes_g")

    lo7 = HeapBuf(1024)
    hi1 = HeapBuf(1024)
    bc_vals = HeapBuf(1024)
    for g8 in mul_range(1, GEN ** 128):
        idx0 = g8 ** 8
        p_base = bc_bytes * idx0 ** 8
        for w in unroll(0, 8):
            p = p_base * GEN ** (8 * w)
            lacc = 0
            for b in unroll(0, 7):
                wg = p[GEN ** b]
                assert log(wg) < 256
                lacc += byte_tab[wg] * GEN ** (8 * b)
            ig = idx0 * GEN ** w
            lo7[ig] = lacc
            wg7 = p[GEN ** 7]
            assert log(wg7) < 256
            hval = byte_tab[wg7]
            hi1[ig] = hval
            bc_vals[ig] = lacc + hval * GEN ** 56

    # TAG = b"leanvm-v1" (9 bytes): LE u64 = 0x762d6d766e61656c = 8515582825852921196, byte 8 = 0x31 = 49
    msg_cells = HeapBuf(513)
    msg_cells[GEN ** 0] = 8515582825852921196 + Y_TOWER * (49 + lo7[GEN ** 0] * GEN ** 8)
    for k4 in mul_range(1, GEN ** 127):
        k_base = k4 ** 4
        p2_base = k_base * k_base
        for w in unroll(0, 4):
            p2 = p2_base * GEN ** (2 * w)
            c0_w = hi1[p2] + lo7[p2 * GEN] * GEN ** 8
            c1_w = hi1[p2 * GEN] + lo7[p2 * GEN ** 2] * GEN ** 8
            msg_cells[GEN * k_base * GEN ** w] = c0_w + Y_TOWER * c1_w
    for k in unroll(509, 512):
        c0_w = hi1[GEN ** (2 * k - 2)] + lo7[GEN ** (2 * k - 1)] * GEN ** 8
        c1_w = hi1[GEN ** (2 * k - 1)] + lo7[GEN ** (2 * k)] * GEN ** 8
        msg_cells[GEN ** k] = c0_w + Y_TOWER * c1_w
    msg_cells[GEN ** 512] = (hi1[GEN ** 1022] + lo7[GEN ** 1023] * GEN ** 8) + Y_TOWER * hi1[GEN ** 1023]

    out_iv = StackBuf(2)
    keccak_cells(msg_cells[0:513], out_iv, len=8201)
    assert out_iv[0] == iv_0
    assert out_iv[1] == iv_1

    # Evaluate stacked_bytecode MLE at (zeta[0..6], bc_point[0..4])
    zeta_eq_buf = HeapBuf(126)
    eqtree(defer_out, zeta_eq_buf, 6)
    zeta_eq = zeta_eq_buf * GEN ** 62

    bc_eq_buf = HeapBuf(30)
    eqtree(defer_out * GEN ** 6, bc_eq_buf, 4)
    bc_eq = bc_eq_buf * GEN ** 14

    slot_terms = HeapBuf(1024)
    for sg in mul_range(1, GEN ** 16):
        v_base = bc_vals * sg ** 64
        t_base = slot_terms * sg ** 64
        for pg in mul_range(1, GEN ** 8):
            p0 = pg ** 8
            for w in unroll(0, 8):
                pw = p0 * GEN ** w
                t_base[pw] = zeta_eq[pw] * v_base[pw]
    eval_acc = 0
    for s in unroll(0, 16):
        slot_sum = 0
        for p in unroll(0, 64):
            slot_sum += slot_terms[GEN ** (s * 64 + p)]
        eval_acc += bc_eq[GEN ** s] * slot_sum
    assert eval_acc == defer_out[GEN ** FRESH_BC_VALUE]
    return
"#;
    let src = format!("{prefix}\n{custom_main}");
    let ph = placeholder_map(kbc);
    let parsed = zkdsl_compiler::parse_with_replacements(&src, &ph).expect("parse leanISA kbc6 verifier");
    let compiled = zkdsl_compiler::compile(&parsed);
    isa::Program::from(compiled)
}

pub fn build_witness_and_pub(
    stacked_bc: &[u64],
    pi_bytes: &[u8; 32],
    proof_bytes: &[u8],
) -> Result<(Vec<(String, Vec<Vec<primitives::field::F192>>)>, [primitives::field::F192; 2], [u8; 32]), String> {
    assert_eq!(stacked_bc.len(), 1024, "expected kbc=6 stacked bytecode of 1024 u64s");
    let bc = verifier::Bytecode::new(stacked_bc).map_err(|e| format!("bytecode: {e}"))?;
    let iv_bytes = bc.fiat_shamir_iv();
    let summary = verifier::replay_unchecked(&bc, pi_bytes, proof_bytes)
        .map_err(|e| format!("replay_unchecked: {e}"))?;
    let sub_hints = gen_verify(6, &summary).map_err(|e| format!("gen_verify: {e}"))?;

    let iv_sc = fiat_shamir_prover::merkle::hash_to_scalars::<verifier::E>(&iv_bytes);
    let pi_sc = fiat_shamir_prover::merkle::hash_to_scalars::<verifier::E>(pi_bytes);

    let mut bc_bytes_g = Vec::with_capacity(8192);
    for &w in stacked_bc {
        for b in w.to_le_bytes() {
            bc_bytes_g.push(primitives::field::F192::from(primitives::field::F64::G.pow(u128::from(b))));
        }
    }

    let mut map: std::collections::BTreeMap<String, Vec<Vec<primitives::field::F192>>> =
        std::collections::BTreeMap::new();
    map.insert(
        "hdr_iv_pi".to_string(),
        vec![vec![
            to_f192(iv_sc[0]),
            to_f192(iv_sc[1]),
            to_f192(pi_sc[0]),
            to_f192(pi_sc[1]),
        ]],
    );
    map.insert("bc_bytes_g".to_string(), vec![bc_bytes_g]);
    for (name, vec_vals) in sub_hints {
        map.entry(name.to_string()).or_default().push(vec_vals);
    }
    let hints: Vec<(String, Vec<Vec<primitives::field::F192>>)> = map.into_iter().collect();

    // Compute exact keccak_cells([iv_0, iv_1, pi_0, pi_1]) public input
    let mut cell_bytes = Vec::with_capacity(64);
    for s in [iv_sc[0], iv_sc[1], pi_sc[0], pi_sc[1]] {
        cell_bytes.extend_from_slice(&s.c0.to_le_bytes());
        cell_bytes.extend_from_slice(&s.c1.to_le_bytes());
    }
    let stmt_hash = keccak256::hash(&cell_bytes);
    let stmt_sc = fiat_shamir_prover::merkle::hash_to_scalars::<verifier::E>(&stmt_hash);
    let pub_in = [to_f192(stmt_sc[0]), to_f192(stmt_sc[1])];
    Ok((hints, pub_in, iv_bytes))
}
