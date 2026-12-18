# LeanVM Post-Quantum EVM Verifier (3-Stage Recursive Wrapper)

An end-to-end post-quantum SNARK wrapper that verifies a stock [leanEthereum/leanVM](https://github.com/leanEthereum/leanVM) proof (proving 1 million VM cycles across every LeanVM opcode) on Ethereum in **~5.83M transaction gas** (**~3.58M** execution gas) using **only Keccak-256 and `mulmod` modular arithmetic**.

- **Post-quantum & transparent**: hash-based polynomial commitments (`[CWYZ26]` affine-combiner WHIR + GKR + LogUp), zero trusted setup, zero elliptic curves, zero pairings, zero precompiles (`0x05..0x08`), and zero Poseidon hashes.
- **>= 122-bit proven round-by-round security over `P128`**: every stage uses proven proximity bounds with per-message Keccak-256 PoW grinding (matching the pre-#1160 `F128` leanVM `[CWYZ26]` Theorem 4.10 security model) with **no unproven list-decoding conjectures**.
- **Strict EIP-170 compliant**: all 5 deployed verifier contracts are well below the 24,576-byte EVM code-size limit (largest module is `13,200 B`).

---

## Architecture

Because stock `leanVM` operates over binary fields (`GF(2^64)` / `GF(2^64)^3`), verifying it directly in the EVM is gas-prohibitive. Instead, this repository compresses and translates the verification through three prover stages tuned for Ethereum's 256-bit `mulmod` + `KECCAK256` opcodes:

```text
  stock leanVM proof (1M cycles, GF(2^64)^3, rate 1/16, 128-bit PQ)
        │  189,232 B
        ▼
  Stage 1 (`stage1_bin` + `lean_agg`)
        │  Binary-field VM (k = 23) + 4-ary Keccak WHIR (>= 124-bit proven BCHKS25)
        │  Proof: 107,464 B | 1,120 Keccak-256f calls | Prove: 29.67 s
        ▼
  Stage 2 (`stage2_p128`)
        │  128-bit Solinas prime P128 Micro-VM (k = 26) + 4-ary Keccak [CWYZ26] WHIR (>= 122-bit RBR, 32x)
        │  Proof: 332,518 B | 3,829 Keccak-256f calls | Prove: 134.18 s | Verify: 11.83 ms
        ▼
  Stage 3 (`stage3_p128`)
        │  Hand-compiled non-uniform circuit over P128 (k = 23, 211,675 gates, 256x [CWYZ26] WHIR, >= 122-bit RBR)
        │  Proof: 145,686 B | Prove: 35.69 s | Verify: 1.81 ms
        ▼
  On-chain EVM Verifier (`contracts/src/Stage3Verifier.sol`)
           Live Prague Anvil: 5,832,430 tx gas (3,584,060 exec gas)
```

For full mathematical, layout, wire-format, and parameter details, see [docs/PROTOCOL.md](docs/PROTOCOL.md).

---

## Measured End-to-End Benchmarks (`prove_stage3` + Prague Anvil)

Measured on the 1M-cycle (`fixtures/stock_leanvm_1m_rate4`) and 16k-cycle (`fixtures/stock_leanvm_dev16k_rate4`) stock LeanVM fixtures with `RUSTFLAGS="-C target-cpu=native"` and Foundry Prague EVM (`anvil --hardfork prague`, strict EIP-170):

| Metric | `dev16k` Fixture | `1M` Cycles Fixture |
|---|---:|---:|
| Stage 1 Prove Time | 24.79 s | 29.67 s |
| Stage 1 Proof Size / Keccak calls | 107,848 B / 1,124 | 107,464 B / 1,120 |
| Stage 2 Prove Time / Verify Time | 121.81 s / 6.64 ms | 134.18 s / 11.83 ms |
| Stage 2 Proof Size / Keccak perms | 332,518 B / 3,829 | 332,518 B / 3,829 |
| Stage 3 Prove Time / Verify Time | 40.15 s / 1.74 ms | 35.69 s / 1.81 ms |
| Stage 3 Proof Size | 145,494 B | 145,686 B |
| **Total Prove Time (S1 + S2 + S3)** | **186.81 s** | **199.57 s** |
| **EVM Execution Gas** | **3,586,522** | **3,584,060** |
| **Prague Anvil Tx Gas (incl. EIP-7623 calldata)** | **5,825,500** | **5,832,430** |

### Deployed Contract Bytecode Sizes (Strict EIP-170)

| Contract | Runtime Size | Initcode Size | Margin vs 24,576 B Limit |
|---|---:|---:|---:|
| `P128WhirModule` | 13,200 B | 13,226 B | 11,376 B |
| `P128KeccakGkrModule` | 12,403 B | 12,429 B | 12,173 B |
| `P128Stage3AirModule` | 10,013 B | 10,039 B | 14,563 B |
| `Stage3Verifier` | 3,936 B | 4,197 B | 20,640 B |
| `P128LogUpGkrModule` | 2,137 B | 2,163 B | 22,439 B |

---

## Repository Layout

- `vendor/leanVM` — Git submodule pinned to `ee8618e28873bf00a783eeeb1c41b690ddda5469` (`stock-leanvm`).
- `fixtures/` — Pre-generated `stock_leanvm_dev16k_rate4` and `stock_leanvm_1m_rate4` proofs, bytecode, and metadata (`rate = 1/16`, `128`-bit PQ).
- `crates/lean_agg` — Stage 1 guest verifier compiler matching `vendor/leanVM`.
- `crates/stage1_bin` — Binary-field WHIR + GKR VM prover and verifier (`k = 23`, 4-ary Keccak Merkle).
- `crates/p128_whir` — 128-bit Solinas prime field `P128`, NTT, 2-ary/4-ary Keccak Merkle trees, Keccak sponge transcript, and 3-poly batched WHIR prover/verifier.
- `crates/stage2_p128` — P128 Micro-VM AIR (`k = 26`) verifying Stage 1 proofs.
- `crates/stage3_p128` — Hand-rolled Stage 3 circuit (`VerifyS2Circuit`), Keccak-GKR, LogUp-GKR, AIR/WHIR prover/verifier, and the `prove_stage3` E2E binary.
- `contracts/` — Foundry Solidity + inline Yul verifier (`P128Field`, `P128KeccakGkrModule`, `P128LogUpGkrModule`, `P128Stage3AirModule`, `P128WhirModule`, `Stage3Verifier`) and Foundry test suites.
- `scripts/verify_anvil.py` — End-to-end Prague Anvil deployer, real-tx verifier, gas checker, and 14-case tamper test runner.

---

## Quick Start

### Prerequisites

- Rust (`stable` toolchain, e.g., `rustc >= 1.85`)
- [Foundry](https://book.getfoundry.sh/) (`forge`, `anvil`, `cast`)
- Python 3.10+
- ~72–96 GiB RAM when generating both proofs end-to-end in a single process (measured peak RSS: `71.5 GiB` for the `2^31`-entry `P128` evaluation domains for Stage 2 and Stage 3; Stage 2's tree is dropped before building Stage 3's fixed VK).

Make sure submodules are initialized:

```bash
git submodule update --init --recursive
```

### 1. Build & Test Rust Workspace

```bash
RUSTUP_TOOLCHAIN=stable cargo check --workspace --tests --bins
RUSTUP_TOOLCHAIN=stable RUSTFLAGS="-C target-cpu=native" cargo test --release --workspace -- --test-threads=1
```

### 2. Generate Fresh E2E Stage 1 → Stage 2 → Stage 3 Proofs

```bash
RUSTUP_TOOLCHAIN=stable RUSTFLAGS="-C target-cpu=native" \
  cargo run --release -p stage3_p128 --bin prove_stage3 -- --out-dir artifacts
```

You can also run a single fixture with `--fixture dev16k` or `--fixture 1m`.

### 3. Build Contracts & Run Foundry Tests

```bash
cd contracts
forge build --sizes
forge test -vv --summary
```

### 4. Verify on Live Prague Anvil (Strict EIP-170)

After running `prove_stage3 --out-dir artifacts` and `forge build`:

```bash
python3 scripts/verify_anvil.py --artifacts-dir artifacts
```

This deploys all 5 contracts to a fresh `anvil --hardfork prague` instance (without disabling EIP-170), submits real verification transactions for both `s3_dev16k.bin` and `s3_1m.bin`, asserts `gasUsed <= 6,500,000`, and verifies that 14 adversarial tamper mutations all revert.
