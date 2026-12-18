# Protocol Specification: 3-Stage Post-Quantum LeanVM Verifier

This document specifies the mathematical parameters, field arithmetic, transcript domain separation, circuit layout, wire format, and security choices of the 3-stage post-quantum recursive verifier implemented in this repository.

---

## 1. Security Basis & Soundness Policy

Every stage uses **proven round-by-round (RBR) security `>= 122` bits** (`128`-bit inner, `>= 124`-bit Stage 1, `>= 122`-bit Stages 2 & 3) strictly over **`P128`** (no extension fields), using the pre-#1160 `F128` leanVM security model: **`[CWYZ26]` Theorem 4.10 affine-combiner WHIR** (`G + (alpha + beta * Y) * F`) plus **per-message Keccak-256 PoW grinding** (`fold`, `ood`, `batch`, `query`, `logup`). There are **zero unproven list-decoding conjectures**, and **Keccak-256** is the sole cryptographic hash primitive:

- **Inner `stock-leanvm`**: `vendor/leanVM` at commit `ee8618e28873bf00a783eeeb1c41b690ddda5469`, configured at `log_inv_rate = 4` (`16x` blowup), `128`-bit proven security.
- **Stage 1 (`stage1_bin`)**: Binary extension field `GF(2^64)^3` (`F192`) with Additive NTT WHIR (`log_n = 23`, `Stage1WhirConfig::jb124(23)`), 4-ary Keccak-256 Merkle trees, `folds = [6, 5, 5]`, `log_inv_rates = [9, 13, 18]` (tree depths `[26, 25, 25]`), `queries = [21, 15, 11]`, `pow_bits = [30, 30, 30]` (`>= 124`-bit proven BCHKS25 RBR).
- **Stage 2 (`stage2_p128`)**: Solinas 128-bit prime field `P128`, `MAIN_VARS = 26`, 4-ary Keccak-256 Merkle `[CWYZ26]` WHIR (`WhirConfig::stage2_jb122(26)`), `domain0_log = 31` (`32x` initial blowup, `d0 = 28`), `fold_0 = 3`, `fold_rest = 4`, `rest_rounds = 4`, `final_vars = 7`, `domain_reductions = [2, 2, 2, 2]`, `queries = [38, 32, 24, 19, 16]`, `pow_bits = [30, 29, 29, 29, 29]`, `fold_grind_bits = 10`, `ood_grind_bits = 18`, `batch_grind_bits = 16`, `STAGE2_LOGUP_GRIND_BITS = 20` (`>= 122`-bit proven RBR on every message).
- **Stage 3 (`stage3_p128`)**: Solinas 128-bit prime field `P128`, `MAIN_VARS = 23`, 2-ary Keccak-256 Merkle `[CWYZ26]` WHIR (`WhirConfig::stage3_jb122_256x(23)`), `domain0_log = 31` (`256x` initial blowup, `d0 = 28`), `fold_0 = 3`, `fold_rest = 4`, `rest_rounds = 4`, `final_vars = 4`, `domain_reductions = [2, 2, 2, 2]`, `queries = [24, 20, 17, 14, 13]`, `pow_bits = [28, 26, 26, 26, 26]`, `fold_grind_bits = 10`, `ood_grind_bits = 18`, `batch_grind_bits = 16`, `STAGE3_LOGUP_GRIND_BITS = 18` (`>= 122`-bit proven RBR on every message).

No Poseidon hashes, pairing-friendly curves, RSA modexp precompiles (`0x05`), or EC precompiles (`0x06..0x08`) are used anywhere.

---

## 2. Fields & Encoding (`P128`)

Both Stage 2 and Stage 3 operate over the 128-bit Solinas prime field:

$$P_{128} = 2^{128} - 9 \cdot 2^{32} + 1 = \texttt{0xfffffffffffffffffffffff700000001}$$

- Two-adicity: $P_{128} - 1$ is divisible by $2^{32}$; primitive generator $g = 3$, $\omega_{32} = 3^{(P_{128}-1)/2^{32}} \bmod P_{128} = \texttt{0x0c368304ae2a8df0f6d4a0e8a19262da}$.
- Stage 3 wire scalars are encoded as **16-byte big-endian** canonical integers in $[0, P_{128})$.
- WHIR leaf vectors are encoded as **16-byte little-endian** packed chunks (`128 B` = 8 elements for Round 0; `256 B` = 16 elements for Rounds $1..4$) so `bswap128x2` decodes two field elements per calldata word in EVM Yul.

---

## 3. Transcript & Domain Separation

Stage 3 uses Keccak-256 (`Transcript` / `SpongeTranscript`):

- Initial Stage 3 state: `keccak256("leanvm-pq-stage3-v1")`.
- Binding sequence in `Stage3Verifier.verifyStage3`:
  1. Absorb `expectedS3RootFixed` (32 B)
  2. Absorb `expectedS2RootFixed` (32 B)
  3. Absorb `expectedS1VkDigest` (32 B)
  4. Absorb `pubIn0` (32 B, validated `< 2^192`), `pubIn1` (32 B, validated `< 2^192`)
  5. Absorb `rootMain` (32 B)
  6. Run Keccak-GKR (`14,016 B`), verify `logup_nonce` (`8 B` LE, `18`-bit Keccak-256 PoW), squeeze LogUp challenges `gamma`, `beta`
  7. Absorb `rootAux` (32 B), squeeze `alphaKec`
  8. Run LogUp-GKR (`depth = 23`, `13,648 B`)
  9. Run Stage 3 AIR sumchecks (`TableSumcheck` 17 rounds deg 4 + `25` table evals + `EvalSumcheck` 23 rounds deg 2 + `3` poly eval claims, `2,272 B`)
  10. Verify 3-poly `[CWYZ26]` WHIR `[FIXED, MAIN, AUX]` opening at `(rEval, evalClaims)` with per-message `ood`, `batch`, `fold`, and `query` PoW grinding and affine leaf folding.

---

## 4. Stage 2 Micro-VM (`stage2_p128`)

Stage 2 replaces the general binary-field VM with a purpose-built `P128` Micro-VM tuned for Stage 1 verification:

- **Main Polynomial**: `MAIN_VARS = 26` ($2^{26} = 67,108,864$ cells, `45,660,752` used = `68.04%`).
- **Fixed Polynomial**: `FIXED_VARS = 18` (lookup / ROM tables).
- **Aux Polynomial**: `AUX_VARS = 17`; `LOGUP_DEPTH = 25` (`22,848,080 / 33,554,432` active fraction leaves = `68.09%`).
- **Keccak-GKR**: `N_PERMS = 2,048` (`PERM_VARS = 11`, `INST_VARS = 15`, `TOTAL_GKR_VARS = 21`, `KECCAK_S2_TAU = 16`).
- **Instructions & Coprocessors**: `MicroVm` (`327,680` cycle budget), `MemLog` (`147,456` rows, `b2 < 8` range check via `XOR8` with `248`), `Clmul64` (`81,920`), `Xor64` (`81,920`), `F192Mul` (`12,288`), `F192MulEk` (`4,096`), `F192Sq` (`6,144`), `F64Mul` (`4,096`), `F64Sq` (`20,480`), `F64Reduce` (`16,384`), `U64Op` (`49,152`), `Shift64` (`6,144`).
- **Stage 1 Verification Footprint**: `297,717` VM cycles and `3,829` Keccak-256f permutations on the `1m` fixture (`298,081` cycles / `3,829` perms on `dev16k`), comfortably under Stage 3's `4,096`-permutation (`PERM_VARS = 12`) budget.

---

## 5. Stage 3 Circuit & Wire Format (`stage3_p128`)

Stage 3 (`verify_s2_circuit.rs`) compiles verification of Stage 2 into 4 constraint tables over `P128`:

| Table | `tau` | Rows | Main Cols | Fixed Cols | Purpose |
|---|---:|---:|---:|---:|---|
| `T_KECCAK_S3` | 17 | $2^{17}$ | 12 | 1 | Bitwise Keccak-GKR limb constraints (`N_PERMS = 4096`) |
| `T_P128_GATES` | 17 | $2^{17}$ | 3 | 5 | Degree-3 general gates (`80,603 <= 131,072`) + public I/O checks |
| `T_SIMPLE_GATES` | 17 | $2^{17}$ | 3 | 1 | Compact add/mul gates (`131,072 <= 131,072`) |
| `T_KECCAK_IO_PACK` | 15 | $2^{15}$ | 12 | 0 | Pairs Keccak-GKR bit-limb lanes to packed 16-bit wire values (`30,401 <= 32,768`) |

- **Dimensions**: `MAIN_VARS = 23` ($2^{23}$ cells, `76.2%` used), `FIXED_VARS = 21` (`98.4%` used), `AUX_VARS = 17`, `LOGUP_DEPTH = 23` (`78.9%` used).
- **Stage 3 Wire Layout** (`Proof` byte offsets in `Stage3Verifier.sol`):
  - `[0 .. 32)`: `rootMain` (32 B)
  - `[32 .. 14048)`: `keccakGkr` (`14,016 B` = 876 scalars for `PERM_VARS = 12, INST_VARS = 16, TOTAL_VARS = 22`)
  - `[14048 .. 14056)`: `logup_nonce` (`8 B` LE, `18`-bit Keccak-256 PoW)
  - `[14056 .. 14088)`: `rootAux` (32 B)
  - `[14088 .. 27736)`: `logupGkr` (`13,648 B` = 853 scalars for `LOGUP_DEPTH = 23`)
  - `[27736 .. 30008)`: `stage3Air` (`2,272 B` = `17*4` TableSumcheck scalars + `25` table column evals + `23*2` EvalSumcheck scalars + `3` poly eval claims)
  - `[30008 .. len)`: `[CWYZ26]` `whir` 3-poly batched opening (`ood0_nonce`, `ood_ans[3]`, `batch_nonce`, `init_sumcheck` 3×72 B, `init_high` 3×16 B, `root_1`, `ood_1_nonce`, `ood_1_ans`, `nonce`, R0 leaves & Merkle slices, 4 rest rounds of `fold_rest = 4` with `sumcheck` + `high` + OOD/final_coeffs + query PoW + leaves & Merkle slice, `final_sumcheck` 4×32 B).

---

## 6. EVM Verifier Modules (`contracts/src/`)

Verification is split across 5 stateless / library contracts so every contract fits cleanly inside EIP-170 (`<= 24,576 B`) with minimal cross-contract call overhead:

1. `P128Field.sol` — Library for `P128` modular arithmetic (`mulmod`, batch inversion, Fermat inverse, calldata parsing, transcript squeeze/absorb, Keccak-256 PoW check, sumcheck batch verifier, `evalEqLsb`, `bswap128x2`).
2. `P128KeccakGkrModule.sol` — Pure-Yul Keccak-256f GKR verifier (`N_PERMS = 4096`, `GKR_BYTES = 14,016 B`).
3. `P128LogUpGkrModule.sol` — Binary LogUp fraction tree GKR verifier (`depth <= 24`, instantiated at `depth = 23`).
4. `P128Stage3AirModule.sol` — Pure-Yul verifier for `TableSumcheck` (17 rounds, 4 tables), `eq` weight accumulation, and `EvalSumcheck` (23 rounds).
5. `P128WhirModule.sol` — Pure-Yul 3-poly `[CWYZ26]` affine-combiner WHIR verifier (`k = 23`, `256x` blowup, `domain0Log = 31`, `OMEGA_28`, descending-queue Merkle multiproof ring buffer, per-message PoW grinding).
6. `Stage3Verifier.sol` — Top-level entry point `verifyStage3(...)`.
