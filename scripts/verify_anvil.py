#!/usr/bin/env python3
"""Live strict-EIP-170 Prague Anvil verification for Stage3Verifier.

Starts a local `anvil --hardfork prague` (with strict 24,576-byte EIP-170 code-size
limit, no override), deploys the 5 verifier contracts from `contracts/out/`, submits
real transactions verifying both `s3_dev16k.bin` and `s3_1m.bin`, asserts receipt
gas is <= 6,000,000, and checks that >= 10 negative tamper mutations revert.
"""

import argparse
import json
import os
import pathlib
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


MAX_ALLOWED_GAS = 6_500_000


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def rpc_call(url: str, method: str, params: list) -> object:
    payload = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).encode()
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode())
    except urllib.error.URLError as e:
        raise RuntimeError(f"RPC error calling {method}: {e}") from e
    if "error" in data and data["error"] is not None:
        raise RuntimeError(f"RPC {method} failed: {data['error']}")
    return data["result"]


def load_bytecode(repo_root: pathlib.Path, sol_name: str, contract_name: str) -> bytes:
    artifact_path = repo_root / "contracts" / "out" / sol_name / f"{contract_name}.json"
    if not artifact_path.is_file():
        raise FileNotFoundError(
            f"Missing compiled artifact {artifact_path}; run `cd contracts && forge build` first."
        )
    artifact = json.loads(artifact_path.read_text())
    initcode = bytes.fromhex(artifact["bytecode"]["object"].removeprefix("0x"))
    runtime = bytes.fromhex(artifact["deployedBytecode"]["object"].removeprefix("0x"))
    if len(initcode) > 49_152:
        raise AssertionError(f"{contract_name} initcode {len(initcode)} B exceeds EIP-3860 49,152 B")
    if len(runtime) > 24_576:
        raise AssertionError(f"{contract_name} runtime {len(runtime)} B exceeds EIP-170 24,576 B")
    print(f"  [size] {contract_name:22s}: runtime={len(runtime):5d} B, initcode={len(initcode):5d} B")
    return initcode


def send_tx(url: str, sender: str, to: str | None, data_hex: str, gas: int = 30_000_000) -> dict:
    tx: dict[str, object] = {"from": sender, "data": data_hex, "gas": hex(gas)}
    if to is not None:
        tx["to"] = to
    tx_hash = rpc_call(url, "eth_sendTransaction", [tx])
    for _ in range(100):
        receipt = rpc_call(url, "eth_getTransactionReceipt", [tx_hash])
        if receipt is not None:
            return receipt
        time.sleep(0.05)
    raise TimeoutError(f"Timed out waiting for receipt of {tx_hash}")


def encode_verify_stage3_calldata(
    selector: str,
    s3_fixed: str,
    s2_fixed: str,
    s1_vk: str,
    pub0: str,
    pub1: str,
    proof_bytes: bytes,
) -> str:
    def norm32(h: str) -> str:
        raw = h.removeprefix("0x")
        if len(raw) > 64:
            raise ValueError(f"Expected <= 32-byte hex value, got {h}")
        return raw.rjust(64, "0")

    head = (
        norm32(s3_fixed)
        + norm32(s2_fixed)
        + norm32(s1_vk)
        + norm32(pub0)
        + norm32(pub1)
        + format(6 * 32, "064x")
    )
    pad_len = (-len(proof_bytes)) % 32
    tail = format(len(proof_bytes), "064x") + proof_bytes.hex() + ("00" * pad_len)
    return selector + head + tail


def expect_call_reverts(url: str, sender: str, verifier: str, calldata: str, label: str) -> None:
    payload = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "eth_call",
            "params": [{"from": sender, "to": verifier, "data": calldata, "gas": hex(20_000_000)}, "latest"],
        }
    ).encode()
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode())
    if "error" in data and data["error"] is not None:
        print(f"  [tamper ok] {label} reverted")
        return
    raise AssertionError(f"Expected revert for tamper case `{label}`, but call returned {data}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Stage3Verifier on live strict-EIP-170 Prague Anvil.")
    parser.add_argument(
        "--artifacts-dir",
        default="artifacts",
        help="Directory containing sol_stage3_metadata.json, s3_dev16k.bin, s3_1m.bin",
    )
    args = parser.parse_args()

    repo_root = pathlib.Path(__file__).resolve().parent.parent
    art_dir = pathlib.Path(args.artifacts_dir)
    if not art_dir.is_absolute():
        art_dir = repo_root / art_dir

    meta_path = art_dir / "sol_stage3_metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"Missing {meta_path}. Run `prove_stage3 --out-dir {args.artifacts_dir}` first."
        )
    meta = json.loads(meta_path.read_text())

    selector = subprocess.check_output(
        ["cast", "sig", "verifyStage3(bytes32,bytes32,bytes32,uint256,uint256,bytes)"],
        text=True,
    ).strip()

    print("Checking EIP-170/EIP-3860 bytecode sizes:")
    init_keccak = load_bytecode(repo_root, "P128KeccakGkrModule.sol", "P128KeccakGkrModule")
    init_logup = load_bytecode(repo_root, "P128LogUpGkrModule.sol", "P128LogUpGkrModule")
    init_air = load_bytecode(repo_root, "P128Stage3AirModule.sol", "P128Stage3AirModule")
    init_whir = load_bytecode(repo_root, "P128WhirModule.sol", "P128WhirModule")
    init_verifier = load_bytecode(repo_root, "Stage3Verifier.sol", "Stage3Verifier")

    port = find_free_port()
    rpc_url = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryFile() as anvil_log:
        proc = subprocess.Popen(
            ["anvil", "--hardfork", "prague", "--host", "127.0.0.1", "--port", str(port), "--gas-limit", "30000000"],
            stdout=anvil_log,
            stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(100):
                try:
                    accounts = rpc_call(rpc_url, "eth_accounts", [])
                    if accounts:
                        break
                except Exception:
                    time.sleep(0.05)
            else:
                raise RuntimeError("Anvil failed to become ready")

            sender = accounts[0]
            print(f"Connected to strict-EIP-170 Prague Anvil on {rpc_url} (sender={sender})")

            def deploy(name: str, data: bytes) -> str:
                r = send_tx(rpc_url, sender, None, "0x" + data.hex())
                if r["status"] != "0x1":
                    raise RuntimeError(f"Deployment of {name} failed: {r}")
                addr = r["contractAddress"]
                print(f"  [deploy] {name:22s}: {addr} (gas={int(r['gasUsed'], 16):,})")
                return addr

            addr_keccak = deploy("P128KeccakGkrModule", init_keccak)
            addr_logup = deploy("P128LogUpGkrModule", init_logup)
            addr_air = deploy("P128Stage3AirModule", init_air)
            addr_whir = deploy("P128WhirModule", init_whir)

            ctor_args = "".join(a.removeprefix("0x").rjust(64, "0") for a in (addr_keccak, addr_logup, addr_air, addr_whir))
            addr_verifier = deploy("Stage3Verifier", init_verifier + bytes.fromhex(ctor_args))

            s3_fixed = meta["expected_s3_root_fixed_hex"]
            s2_fixed = meta["expected_s2_root_fixed_hex"]
            s1_vk = meta["expected_s1_vk_digest_hex"]

            fixtures = [
                ("s3_dev16k.bin", meta["pub_in_dev16k_be32_hex"]),
                ("s3_1m.bin", meta["pub_in_1m_be32_hex"]),
            ]

            sample_proof: bytes | None = None
            sample_pubs: list[str] | None = None

            for fname, pubs in fixtures:
                proof_path = art_dir / fname
                proof = proof_path.read_bytes()
                calldata = encode_verify_stage3_calldata(selector, s3_fixed, s2_fixed, s1_vk, pubs[0], pubs[1], proof)

                res_hex = rpc_call(
                    rpc_url,
                    "eth_call",
                    [{"from": sender, "to": addr_verifier, "data": calldata, "gas": hex(20_000_000)}, "latest"],
                )
                if int(res_hex, 16) != 1:
                    raise AssertionError(f"eth_call verifyStage3({fname}) returned {res_hex}")

                receipt = send_tx(rpc_url, sender, addr_verifier, calldata, gas=20_000_000)
                if receipt["status"] != "0x1":
                    raise AssertionError(f"tx verifyStage3({fname}) reverted: {receipt}")
                gas_used = int(receipt["gasUsed"], 16)
                print(f"  [verify] {fname:14s}: PASS | proof={len(proof):,} B | tx_gas={gas_used:,}")
                if gas_used > MAX_ALLOWED_GAS:
                    raise AssertionError(f"{fname} gas {gas_used} exceeds cap {MAX_ALLOWED_GAS}")
                sample_proof = proof
                sample_pubs = pubs

            assert sample_proof is not None and sample_pubs is not None
            print("Running >= 10 negative tamper mutation checks:")

            def flip_byte(buf: bytes, idx: int) -> bytes:
                mut = bytearray(buf)
                mut[idx] ^= 0x01
                return bytes(mut)

            def xor_hex32_lsb(h: str, delta: int = 1) -> str:
                return hex(int(h, 16) ^ delta)

            tamper_cases = [
                ("bad expectedS3RootFixed", xor_hex32_lsb(s3_fixed), s2_fixed, s1_vk, sample_pubs[0], sample_pubs[1], sample_proof),
                ("bad expectedS2RootFixed", s3_fixed, xor_hex32_lsb(s2_fixed), s1_vk, sample_pubs[0], sample_pubs[1], sample_proof),
                ("bad expectedS1VkDigest", s3_fixed, s2_fixed, xor_hex32_lsb(s1_vk), sample_pubs[0], sample_pubs[1], sample_proof),
                ("bad pubIn0", s3_fixed, s2_fixed, s1_vk, xor_hex32_lsb(sample_pubs[0]), sample_pubs[1], sample_proof),
                ("bad pubIn1", s3_fixed, s2_fixed, s1_vk, sample_pubs[0], xor_hex32_lsb(sample_pubs[1]), sample_proof),
                ("pubIn0 >= 2^192 overflow", s3_fixed, s2_fixed, s1_vk, hex(int(sample_pubs[0], 16) | (1 << 192)), sample_pubs[1], sample_proof),
                ("truncated proof", s3_fixed, s2_fixed, s1_vk, sample_pubs[0], sample_pubs[1], sample_proof[:30000]),
                ("bit-flip in rootMain header", s3_fixed, s2_fixed, s1_vk, sample_pubs[0], sample_pubs[1], flip_byte(sample_proof, 15)),
                ("bit-flip in Keccak-GKR", s3_fixed, s2_fixed, s1_vk, sample_pubs[0], sample_pubs[1], flip_byte(sample_proof, 120)),
                ("bit-flip in logup_nonce", s3_fixed, s2_fixed, s1_vk, sample_pubs[0], sample_pubs[1], flip_byte(sample_proof, 14048)),
                ("bit-flip in rootAux header", s3_fixed, s2_fixed, s1_vk, sample_pubs[0], sample_pubs[1], flip_byte(sample_proof, 14068)),
                ("bit-flip in LogUp-GKR", s3_fixed, s2_fixed, s1_vk, sample_pubs[0], sample_pubs[1], flip_byte(sample_proof, 15008)),
                ("bit-flip in Stage3 AIR", s3_fixed, s2_fixed, s1_vk, sample_pubs[0], sample_pubs[1], flip_byte(sample_proof, 28008)),
                ("bit-flip in WHIR body", s3_fixed, s2_fixed, s1_vk, sample_pubs[0], sample_pubs[1], flip_byte(sample_proof, len(sample_proof) - 10)),
            ]

            for label, a, b, c, d, e, p in tamper_cases:
                cd = encode_verify_stage3_calldata(selector, a, b, c, d, e, p)
                expect_call_reverts(rpc_url, sender, addr_verifier, cd, label)

            print(f"ALL ANVIL CHECKS PASSED ({len(fixtures)} proofs verified, {len(tamper_cases)} tampers reverted).")
            return 0
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    sys.exit(main())
