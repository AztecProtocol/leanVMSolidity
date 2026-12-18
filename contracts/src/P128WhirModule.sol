// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

import {P128Field} from "./P128Field.sol";

/// @title P128WhirModule — Pure-Yul Batched 3-Poly Keccak-256 `[CWYZ26]` WHIR Verifier over P128
/// @notice Stage 3 3-poly `[FIXED, MAIN, AUX]` verifier (`k = 23`, `>= 122`-bit proven RBR `[CWYZ26]`, `256x`):
///         - `fold_0 = 3` (8 elems = 128 B LE leaf/poly), `fold_rest = 4` (16 elems = 256 B LE leaf)
///         - `domain0Log = 31`, `domainReductions = [2, 2, 2, 2]`, `rest_rounds = 4`, `final_vars = 4`
///         - `powBits = [28, 26, 26, 26, 26]`, `queries = [24, 20, 17, 14, 13]`
///         - `foldGrindBits = 10`, `oodGrindBits = 18`, `batchGrindBits = 16`
///         - Ring buffers hold 64 slots (`queries[0] = 24 <= 64`).
contract P128WhirModule {
    uint256 internal constant P128 = 0xfffffffffffffffffffffff700000001;
    uint256 internal constant MASK64 = 0xffffffffffffffff;
    uint256 internal constant MASK128 = 0xffffffffffffffffffffffffffffffff;

    uint256 internal constant FOLD_0 = 3;
    uint256 internal constant FOLD_REST = 4;

    // Primitive 2^k-th roots of unity in P128: OMEGA_k = OMEGA_32^(2^(32-k)) mod P128
    uint256 internal constant OMEGA_13 = 0xf64b2f9b542b2b958b669dafd6cf00da;
    uint256 internal constant OMEGA_14 = 0xe9f1d3f5d872957d8e9fbf4169989a8f;
    uint256 internal constant OMEGA_15 = 0x635b93604b8cb3d86324dd14429d9893;
    uint256 internal constant OMEGA_16 = 0x959c5c89582b66e341a298e208a4049f;
    uint256 internal constant OMEGA_17 = 0xc55a2abb25abd2c9abf4830e7dd8d6ec;
    uint256 internal constant OMEGA_18 = 0xe86d7689e48288984ff26ee2f9e2c6d3;
    uint256 internal constant OMEGA_19 = 0xea29edc787934a7382e78849487127b3;
    uint256 internal constant OMEGA_20 = 0xa933146b0dd751a2554fc292b18d2f84;
    uint256 internal constant OMEGA_21 = 0xb1471848cbdc10a74dfbe2031f5cf5cb;
    uint256 internal constant OMEGA_22 = 0x13e659fda13147a6d63560bc59cdcce9;
    uint256 internal constant OMEGA_23 = 0x1a2de31a20d3f4c3878470c51126bbde;
    uint256 internal constant OMEGA_24 = 0xdf9fc9ae623262b3f58a721d66a204ae;
    uint256 internal constant OMEGA_25 = 0x9afd61b1d867ed5903c6ba5ef39ec39c;
    uint256 internal constant OMEGA_26 = 0x33b04f57d7c3a28197c5713f91fc052c;
    uint256 internal constant OMEGA_27 = 0x5b05822eb21eb75493ef7db1c4d914bb;
    uint256 internal constant OMEGA_28 = 0x1fc239f94bf147b429feb024e9a26305;

    struct Whir3Config {
        uint8 numVars;
        uint8 domain0Log;
        uint8[4] domainReductions;
        uint8[5] powBits;
        uint16[5] queries;
        uint8 foldGrindBits;
        uint8 oodGrindBits;
        uint8 batchGrindBits;
    }

    /// @notice Stage 3 `>= 122`-bit proven RBR `[CWYZ26]` (`k = 23`, `256x` initial blowup) WHIR config.
    function stage3Config() public pure returns (Whir3Config memory cfg) {
        cfg.numVars = 23;
        cfg.domain0Log = 31;
        cfg.domainReductions = [uint8(2), 2, 2, 2];
        cfg.powBits = [uint8(28), 26, 26, 26, 26];
        cfg.queries = [uint16(24), 20, 17, 14, 13];
        cfg.foldGrindBits = 10;
        cfg.oodGrindBits = 18;
        cfg.batchGrindBits = 16;
    }

    function omegaOfOrder(uint256 orderLog) public pure returns (uint256) {
        if (orderLog == 13) return OMEGA_13;
        if (orderLog == 14) return OMEGA_14;
        if (orderLog == 15) return OMEGA_15;
        if (orderLog == 16) return OMEGA_16;
        if (orderLog == 17) return OMEGA_17;
        if (orderLog == 18) return OMEGA_18;
        if (orderLog == 19) return OMEGA_19;
        if (orderLog == 20) return OMEGA_20;
        if (orderLog == 21) return OMEGA_21;
        if (orderLog == 22) return OMEGA_22;
        if (orderLog == 23) return OMEGA_23;
        if (orderLog == 24) return OMEGA_24;
        if (orderLog == 25) return OMEGA_25;
        if (orderLog == 26) return OMEGA_26;
        if (orderLog == 27) return OMEGA_27;
        if (orderLog == 28) return OMEGA_28;
        revert P128Field.InvalidProof();
    }

    function verifyWhir3Stage3(
        bytes32 state,
        bytes32 expectedRootFixed,
        bytes32 rootMain,
        bytes32 rootAux,
        uint256[] memory rEvalLsb,
        uint256[3] memory polyEvals,
        bytes calldata whirSlice
    ) external pure returns (uint256 consumed) {
        Whir3Config memory cfg = stage3Config();
        consumed = verifyWhir3Config(cfg, state, expectedRootFixed, rootMain, rootAux, rEvalLsb, polyEvals, whirSlice);
    }

    function verifyWhir3Config(
        Whir3Config memory cfg,
        bytes32 state,
        bytes32 expectedRootFixed,
        bytes32 rootMain,
        bytes32 rootAux,
        uint256[] memory rEvalLsb,
        uint256[3] memory polyEvals,
        bytes calldata whirSlice
    ) public pure returns (uint256 consumed) {
        consumed = verify3(cfg, state, expectedRootFixed, rootMain, rootAux, rEvalLsb, polyEvals, whirSlice, 0);
        if (consumed != whirSlice.length) revert P128Field.InvalidProof();
    }

    uint256 internal constant CTX_NUM_VARS = 0x00;
    uint256 internal constant CTX_REST_ROUNDS = 0x20;
    uint256 internal constant CTX_DOMAIN_LOG = 0x40;
    uint256 internal constant CTX_SCHED_PACK = 0x60;
    uint256 internal constant CTX_STATE = 0x80;
    uint256 internal constant CTX_OFF = 0xa0;
    uint256 internal constant CTX_CUR_TARGET = 0xc0;
    uint256 internal constant CTX_COMB0 = 0xe0;
    uint256 internal constant CTX_CUR_ROOT = 0x100;
    uint256 internal constant CTX_NUM_CLAIMS = 0x120;
    uint256 internal constant CTX_N_PREV = 0x140;
    uint256 internal constant CTX_CUR_VARS = 0x160;
    uint256 internal constant CTX_FINAL_VARS = 0x180;
    uint256 internal constant CTX_FINAL_LEN = 0x1a0;
    uint256 internal constant CTX_Q_LEN = 0x1c0;
    uint256 internal constant CTX_NEXT_OOD = 0x1e0;
    uint256 internal constant CTX_NEXT_OOD_ANS = 0x200;
    uint256 internal constant CTX_NEXT_ROOT = 0x220;
    uint256 internal constant CTX_NEXT_COMB = 0x240;
    uint256 internal constant CTX_FOLD_MSB = 0x260; // 4 words (128 B): alpha[0..fold] in LSB order
    uint256 internal constant CTX_FOLD_BETA = 0x2e0; // 4 words (128 B): beta[0..fold] in LSB order
    uint256 internal constant CTX_HIGH = 0x360; // 4 words (128 B): high[0..fold] in LSB order
    uint256 internal constant CTX_R_FINAL_MSB = 0x3e0; // 8 words (256 B)
    uint256 internal constant CTX_R_ALL_MSB = 0x4e0; // 32 words (1024 B)
    uint256 internal constant CTX_R_WHIR_MSB = 0x8e0; // 32 words (1024 B)
    uint256 internal constant CTX_FINAL_COEFFS = 0xce0; // 64 words (2048 B)
    uint256 internal constant CTX_Q_IDX = 0x14e0; // 64 words (2048 B)
    uint256 internal constant CTX_HASH0 = 0x1ce0; // 64 words (2048 B)
    uint256 internal constant CTX_HASH1 = 0x24e0; // 64 words (2048 B)
    uint256 internal constant CTX_HASH2 = 0x2ce0; // 64 words (2048 B)
    uint256 internal constant CTX_STIR_VALS = 0x34e0; // 64 words (2048 B)
    uint256 internal constant CTX_STIR_ZS = 0x3ce0; // 64 words (2048 B)
    uint256 internal constant CTX_CLAIMS = 0x44e0; // 480 words (15360 B)
    uint256 internal constant CTX_SCRATCH = 0x80e0; // 8320 B (qb + st)
    uint256 internal constant CTX_SIZE = 0xa180;

    function _allocWhirCtx(uint256[] memory rEvalLsb, uint256 numVars) private pure returns (uint256 ctx) {
        assembly ("memory-safe") {
            ctx := mload(0x40)
            mstore(0x40, add(ctx, CTX_SIZE))
            let src := add(rEvalLsb, add(0x20, shl(5, numVars)))
            let dst := add(ctx, CTX_R_WHIR_MSB)
            for { let i := 0 } lt(i, numVars) { i := add(i, 1) } {
                src := sub(src, 32)
                mstore(add(dst, shl(5, i)), mload(src))
            }
        }
    }

    function _squeezeQueryIndicesPtr(bytes32 state, uint256 count, uint256 domainLeaves, uint256 qPtr)
        private
        pure
        returns (uint256 qLen, bytes32 nextState)
    {
        if (count == 0 || count > 64 || domainLeaves < count) revert P128Field.InvalidProof();
        assembly ("memory-safe") {
            let mask := sub(domainLeaves, 1)
            let seen := 0
            qLen := 0
            for { } lt(seen, count) { } {
                mstore(0x00, state)
                state := keccak256(0x00, 0x20)
                for { let lane := 0 } lt(lane, 4) { lane := add(lane, 1) } {
                    if iszero(lt(seen, count)) { break }
                    let idx := and(shr(sub(192, shl(6, lane)), state), mask)
                    seen := add(seen, 1)

                    // Find insertion position in sorted [qPtr .. qPtr + qLen*32)
                    let pos := 0
                    let dup := 0
                    for { } lt(pos, qLen) { pos := add(pos, 1) } {
                        let v := mload(add(qPtr, shl(5, pos)))
                        if eq(v, idx) {
                            dup := 1
                            break
                        }
                        if gt(v, idx) { break }
                    }
                    if iszero(dup) {
                        for { let j := qLen } gt(j, pos) { j := sub(j, 1) } {
                            let dst := add(qPtr, shl(5, j))
                            mstore(dst, mload(sub(dst, 32)))
                        }
                        mstore(add(qPtr, shl(5, pos)), idx)
                        qLen := add(qLen, 1)
                    }
                }
            }
            nextState := state
        }
    }

    function _verifyMultiPtr(
        bytes32 root0,
        uint256 depth,
        uint256 k,
        uint256 qPtr,
        uint256 h0Ptr,
        uint256 qb,
        bytes calldata proof,
        uint256 off
    ) private pure returns (uint256 nextOff) {
        uint256 len0;
        (len0, off) = P128Field.readU16(proof, off);
        uint256 off0 = off;
        nextOff = off0 + len0 * 32;
        if (k == 0 || k > 64) revert P128Field.InvalidProof();

        uint256 numLeaves = 1 << depth;
        uint256 status;
        assembly ("memory-safe") {
            let end0Cd := add(proof.offset, nextOff)
            let d0 := add(proof.offset, off0)
            for { let i := 0 } lt(i, k) { i := add(i, 1) } {
                let revB := shl(5, sub(sub(k, 1), i))
                let idx := mload(add(qPtr, revB))
                if iszero(lt(idx, numLeaves)) {
                    status := 1
                    break
                }
                let p := add(qb, shl(6, i))
                mstore(p, add(numLeaves, idx))
                mstore(add(p, 32), mload(add(h0Ptr, revB)))
            }
            if iszero(status) {
                let headB := 0
                let tailB := shl(6, k)
                let hitRoot := 0
                for { } lt(headB, tailB) { } {
                    let p := add(qb, and(headB, 4032))
                    let idx := mload(p)
                    let x0 := mload(add(p, 32))
                    headB := add(headB, 64)
                    if eq(idx, 1) {
                        if or(iszero(eq(headB, tailB)), or(iszero(eq(x0, root0)), iszero(eq(d0, end0Cd)))) {
                            status := 2
                        }
                        hitRoot := 1
                        break
                    }
                    switch and(idx, 1)
                    case 1 {
                        let nxtP := add(qb, and(headB, 4032))
                        switch and(lt(headB, tailB), eq(mload(nxtP), sub(idx, 1)))
                        case 1 {
                            mstore(0x00, mload(add(nxtP, 32)))
                            mstore(0x20, x0)
                            x0 := keccak256(0x00, 0x40)
                            headB := add(headB, 64)
                        }
                        default {
                            mstore(0x00, calldataload(d0))
                            mstore(0x20, x0)
                            x0 := keccak256(0x00, 0x40)
                            d0 := add(d0, 32)
                        }
                    }
                    default {
                        mstore(0x00, x0)
                        mstore(0x20, calldataload(d0))
                        x0 := keccak256(0x00, 0x40)
                        d0 := add(d0, 32)
                    }
                    let tp := add(qb, and(tailB, 4032))
                    mstore(tp, shr(1, idx))
                    mstore(add(tp, 32), x0)
                    tailB := add(tailB, 64)
                }
                if iszero(hitRoot) { status := 2 }
            }
        }
        if (status != 0) revert P128Field.InvalidProof();
    }

    function _verifyMulti3Ptr(
        bytes32 r0,
        bytes32 r1,
        bytes32 r2,
        uint256 depth,
        uint256 k,
        uint256 qPtr,
        uint256 p0,
        uint256 p1,
        uint256 p2,
        uint256 qb,
        bytes calldata proof,
        uint256 off
    ) private pure returns (uint256 nextOff) {
        uint256 len0;
        uint256 len1;
        uint256 len2;
        (len0, off) = P128Field.readU16(proof, off);
        uint256 off0 = off;
        uint256 end0 = off0 + len0 * 32;
        (len1, off) = P128Field.readU16(proof, end0);
        uint256 off1 = off;
        uint256 end1 = off1 + len1 * 32;
        (len2, off) = P128Field.readU16(proof, end1);
        uint256 off2 = off;
        uint256 end2 = off2 + len2 * 32;
        nextOff = end2;
        if (k == 0 || k > 64) revert P128Field.InvalidProof();

        uint256 numLeaves = 1 << depth;
        uint256 status;
        assembly ("memory-safe") {
            let st := add(qb, 8192)
            mstore(st, add(proof.offset, end0))
            mstore(add(st, 32), add(proof.offset, end1))
            mstore(add(st, 64), add(proof.offset, end2))
            mstore(add(st, 96), r0)
            mstore(add(st, 128), r1)
            mstore(add(st, 160), r2)

            for { let i := 0 } lt(i, k) { i := add(i, 1) } {
                let revB := shl(5, sub(sub(k, 1), i))
                let idx := mload(add(qPtr, revB))
                if iszero(lt(idx, numLeaves)) {
                    status := 1
                    break
                }
                let p := add(qb, shl(7, i))
                mstore(p, add(numLeaves, idx))
                mstore(add(p, 32), mload(add(p0, revB)))
                mstore(add(p, 64), mload(add(p1, revB)))
                mstore(add(p, 96), mload(add(p2, revB)))
            }
            if iszero(status) {
                let d0 := add(proof.offset, off0)
                let d1 := add(proof.offset, off1)
                let d2 := add(proof.offset, off2)
                let headB := 0
                let tailB := shl(7, k)
                let hitRoot := 0
                for { } lt(headB, tailB) { } {
                    let p := add(qb, and(headB, 8064))
                    let idx := mload(p)
                    let x0 := mload(add(p, 32))
                    let x1 := mload(add(p, 64))
                    let x2 := mload(add(p, 96))
                    headB := add(headB, 128)
                    if eq(idx, 1) {
                        if or(
                            or(iszero(eq(headB, tailB)), or(iszero(eq(x0, mload(add(st, 96)))), iszero(eq(x1, mload(add(st, 128)))))),
                            or(or(iszero(eq(x2, mload(add(st, 160)))), iszero(eq(d0, mload(st)))), or(iszero(eq(d1, mload(add(st, 32)))), iszero(eq(d2, mload(add(st, 64))))))
                        ) {
                            status := 2
                        }
                        hitRoot := 1
                        break
                    }
                    switch and(idx, 1)
                    case 1 {
                        let nxtP := add(qb, and(headB, 8064))
                        switch and(lt(headB, tailB), eq(mload(nxtP), sub(idx, 1)))
                        case 1 {
                            mstore(0x00, mload(add(nxtP, 32)))
                            mstore(0x20, x0)
                            x0 := keccak256(0x00, 0x40)
                            mstore(0x00, mload(add(nxtP, 64)))
                            mstore(0x20, x1)
                            x1 := keccak256(0x00, 0x40)
                            mstore(0x00, mload(add(nxtP, 96)))
                            mstore(0x20, x2)
                            x2 := keccak256(0x00, 0x40)
                            headB := add(headB, 128)
                        }
                        default {
                            mstore(0x00, calldataload(d0))
                            mstore(0x20, x0)
                            x0 := keccak256(0x00, 0x40)
                            d0 := add(d0, 32)

                            mstore(0x00, calldataload(d1))
                            mstore(0x20, x1)
                            x1 := keccak256(0x00, 0x40)
                            d1 := add(d1, 32)

                            mstore(0x00, calldataload(d2))
                            mstore(0x20, x2)
                            x2 := keccak256(0x00, 0x40)
                            d2 := add(d2, 32)
                        }
                    }
                    default {
                        mstore(0x00, x0)
                        mstore(0x20, calldataload(d0))
                        x0 := keccak256(0x00, 0x40)
                        d0 := add(d0, 32)

                        mstore(0x00, x1)
                        mstore(0x20, calldataload(d1))
                        x1 := keccak256(0x00, 0x40)
                        d1 := add(d1, 32)

                        mstore(0x00, x2)
                        mstore(0x20, calldataload(d2))
                        x2 := keccak256(0x00, 0x40)
                        d2 := add(d2, 32)
                    }
                    let tp := add(qb, and(tailB, 8064))
                    mstore(tp, shr(1, idx))
                    mstore(add(tp, 32), x0)
                    mstore(add(tp, 64), x1)
                    mstore(add(tp, 96), x2)
                    tailB := add(tailB, 128)
                }
                if iszero(hitRoot) { status := 2 }
            }
        }
        if (status != 0) revert P128Field.InvalidProof();
    }

    function _computeZsPtr(uint256 eg, uint256 qPtr, uint256 qLen, uint256 zsOutPtr, uint256 tbl) private pure {
        assembly ("memory-safe") {
            mstore(tbl, 1)
            let cur := 1
            for { let k := 1 } lt(k, 16) { k := add(k, 1) } {
                cur := mulmod(cur, eg, P128)
                mstore(add(tbl, shl(5, k)), cur)
            }
            for { let qi := 0 } lt(qi, qLen) { qi := add(qi, 1) } {
                let qOff := shl(5, qi)
                let e := mload(add(qPtr, qOff))
                let resZ := mload(add(tbl, shl(5, shr(24, e))))
                for { let sh := 20 } gt(sh, 0) { sh := sub(sh, 4) } {
                    if gt(resZ, 1) {
                        resZ := mulmod(resZ, resZ, P128)
                        resZ := mulmod(resZ, resZ, P128)
                        resZ := mulmod(resZ, resZ, P128)
                        resZ := mulmod(resZ, resZ, P128)
                    }
                    let nib := and(shr(sh, e), 15)
                    if nib { resZ := mulmod(resZ, mload(add(tbl, shl(5, nib))), P128) }
                }
                if gt(resZ, 1) {
                    resZ := mulmod(resZ, resZ, P128)
                    resZ := mulmod(resZ, resZ, P128)
                    resZ := mulmod(resZ, resZ, P128)
                    resZ := mulmod(resZ, resZ, P128)
                }
                let nib0 := and(e, 15)
                if nib0 { resZ := mulmod(resZ, mload(add(tbl, shl(5, nib0))), P128) }
                mstore(add(zsOutPtr, qOff), resZ)
            }
        }
    }

    function _verifyAffineFoldBatchPtr(
        uint256 ctx,
        bytes32 state,
        bytes calldata proof,
        uint256 off,
        uint256 rounds,
        uint256 foldGrindBits,
        uint256 curTarget,
        uint256 rAllDst
    ) private pure returns (uint256 nextTarget, bytes32 nextState, uint256 nextOff) {
        nextTarget = curTarget;
        nextState = state;
        nextOff = off;
        for (uint256 j = 0; j < rounds; j++) {
            uint256 t0;
            uint256 tA2;
            uint256 tB;
            uint256 tAB;
            bool bad;
            assembly ("memory-safe") {
                let cd := add(proof.offset, nextOff)
                let w0 := calldataload(cd)
                let w1 := calldataload(add(cd, 32))
                t0 := shr(128, w0)
                tA2 := and(w0, MASK128)
                tB := shr(128, w1)
                tAB := and(w1, MASK128)
                if iszero(and(and(lt(t0, P128), lt(tA2, P128)), and(lt(tB, P128), lt(tAB, P128)))) {
                    bad := 1
                }
                if iszero(bad) {
                    let buf := add(ctx, CTX_SCRATCH)
                    mstore(buf, nextState)
                    mstore(add(buf, 32), w0)
                    mstore(add(buf, 64), w1)
                    nextState := keccak256(buf, 96)
                }
            }
            if (bad) revert P128Field.InvalidFieldElement();
            nextOff += 64;
            (nextState, nextOff) = P128Field.verifyPow(nextState, proof, nextOff, foldGrindBits);
            uint256 alpha;
            uint256 beta;
            (alpha, nextState) = P128Field.squeezeScalar(nextState);
            (beta, nextState) = P128Field.squeezeScalar(nextState);
            assembly ("memory-safe") {
                let tA := addmod(nextTarget, sub(P128, addmod(addmod(t0, t0, P128), tA2, P128)), P128)
                let partA := mulmod(alpha, addmod(tA, mulmod(alpha, tA2, P128), P128), P128)
                let partB := mulmod(beta, addmod(tB, mulmod(alpha, tAB, P128), P128), P128)
                nextTarget := addmod(addmod(t0, partA, P128), partB, P128)
                let jOff := shl(5, j)
                mstore(add(add(ctx, CTX_FOLD_MSB), jOff), alpha)
                mstore(add(add(ctx, CTX_FOLD_BETA), jOff), beta)
                mstore(add(rAllDst, shl(5, sub(sub(rounds, 1), j))), alpha)
            }
        }
    }

    function _readAndAbsorbHighPtr(uint256 ctx, bytes32 state, bytes calldata proof, uint256 off, uint256 count)
        private
        pure
        returns (bytes32 nextState, uint256 nextOff)
    {
        bool bad;
        uint256 byteLen = count << 4;
        assembly ("memory-safe") {
            let cd := add(proof.offset, off)
            let dst := add(ctx, CTX_HIGH)
            let words := shr(1, add(count, 1))
            for { let wi := 0 } lt(wi, words) { wi := add(wi, 1) } {
                let w := calldataload(add(cd, shl(5, wi)))
                let c0 := shr(128, w)
                let c1 := and(w, MASK128)
                if iszero(lt(c0, P128)) { bad := 1 break }
                mstore(add(dst, shl(6, wi)), c0)
                if lt(add(shl(1, wi), 1), count) {
                    if iszero(lt(c1, P128)) { bad := 1 break }
                    mstore(add(dst, add(shl(6, wi), 32)), c1)
                }
            }
            if iszero(bad) {
                let buf := add(ctx, CTX_SCRATCH)
                mstore(buf, state)
                calldatacopy(add(buf, 32), cd, byteLen)
                nextState := keccak256(buf, add(32, byteLen))
            }
        }
        if (bad) revert P128Field.InvalidFieldElement();
        nextOff = off + byteLen;
    }

    function _hashAndFold3R0Ptr(
        uint256 ctx,
        bytes calldata proof,
        uint256 off,
        uint256 qLen,
        uint256 lam1,
        uint256 lam2,
        uint256 ood1,
        uint256 curOodAns
    ) private pure returns (uint256 nextOff) {
        nextOff = off + qLen * 384;
        uint256 bad;
        assembly ("memory-safe") {
            function bsw128x2(w) -> a0, a1 {
                let m1 := 0x00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff
                w := or(shl(8, and(w, m1)), and(shr(8, w), m1))
                let m2 := 0x0000ffff0000ffff0000ffff0000ffff0000ffff0000ffff0000ffff0000ffff
                w := or(shl(16, and(w, m2)), and(shr(16, w), m2))
                let m4 := 0x00000000ffffffff00000000ffffffff00000000ffffffff00000000ffffffff
                w := or(shl(32, and(w, m4)), and(shr(32, w), m4))
                let m8 := 0x0000000000000000ffffffffffffffff0000000000000000ffffffffffffffff
                w := or(shl(64, and(w, m8)), and(shr(64, w), m8))
                a0 := shr(128, w)
                a1 := and(w, MASK128)
            }
            let valsPtr := add(ctx, CTX_STIR_VALS)
            let zsPtr := add(ctx, CTX_STIR_ZS)
            let h0Ptr := add(ctx, CTX_HASH0)
            let h1Ptr := add(ctx, CTX_HASH1)
            let h2Ptr := add(ctx, CTX_HASH2)
            let scratch := add(ctx, CTX_SCRATCH)
            let alphaPtr := add(ctx, CTX_FOLD_MSB)
            let betaPtr := add(ctx, CTX_FOLD_BETA)
            let highPtr := add(ctx, CTX_HIGH)
            let mu := mload(add(ctx, CTX_CUR_VARS))

            mstore(valsPtr, curOodAns)
            mstore(zsPtr, ood1)
            let cd := add(proof.offset, off)
            for { let qi := 0 } lt(qi, qLen) { qi := add(qi, 1) } {
                calldatacopy(scratch, cd, 384)
                let qOff := shl(5, qi)
                mstore(add(h0Ptr, qOff), keccak256(scratch, 128))
                mstore(add(h1Ptr, qOff), keccak256(add(scratch, 128), 128))
                mstore(add(h2Ptr, qOff), keccak256(add(scratch, 256), 128))

                let z := mload(add(zsPtr, add(qOff, 32)))
                let c0 := addmod(mload(alphaPtr), mulmod(mload(betaPtr), z, P128), P128)
                let t0 := 0
                let t1 := 0
                let t2 := 0
                let t3 := 0
                for { let wi := 0 } lt(wi, 4) { wi := add(wi, 1) } {
                    let wOff := shl(5, wi)
                    let af0, af1 := bsw128x2(mload(add(scratch, wOff)))
                    let am0, am1 := bsw128x2(mload(add(scratch, add(128, wOff))))
                    let ax0, ax1 := bsw128x2(mload(add(scratch, add(256, wOff))))
                    if iszero(
                        and(
                            and(lt(af0, P128), lt(af1, P128)),
                            and(and(lt(am0, P128), lt(am1, P128)), and(lt(ax0, P128), lt(ax1, P128)))
                        )
                    ) {
                        bad := 1
                        break
                    }
                    let e0 := add(af0, add(mulmod(lam1, am0, P128), mulmod(lam2, ax0, P128)))
                    let e1 := add(af1, add(mulmod(lam1, am1, P128), mulmod(lam2, ax1, P128)))
                    let tv := add(e0, mulmod(c0, e1, P128))
                    switch wi
                    case 0 { t0 := tv }
                    case 1 { t1 := tv }
                    case 2 { t2 := tv }
                    default { t3 := tv }
                }
                if bad { break }
                let c1 := addmod(mload(add(alphaPtr, 32)), mulmod(mload(add(betaPtr, 32)), z, P128), P128)
                let c2 := addmod(mload(add(alphaPtr, 64)), mulmod(mload(add(betaPtr, 64)), z, P128), P128)
                let u0 := add(t0, mulmod(c1, t1, P128))
                let u1 := add(t2, mulmod(c1, t3, P128))
                let folded := addmod(u0, mulmod(c2, u1, P128), P128)
                let zPow := z
                for { let s := 0 } lt(s, mu) { s := add(s, 1) } {
                    zPow := mulmod(zPow, zPow, P128)
                }
                let hVal := add(mload(add(highPtr, 32)), mulmod(mload(add(highPtr, 64)), z, P128))
                hVal := addmod(mload(highPtr), mulmod(hVal, z, P128), P128)
                mstore(add(valsPtr, add(qOff, 32)), addmod(folded, sub(P128, mulmod(zPow, hVal, P128)), P128))
                cd := add(cd, 384)
            }
        }
        if (bad != 0) revert P128Field.InvalidFieldElement();
    }

    function _hashAndFold16Ptr(uint256 ctx, bytes calldata proof, uint256 off, uint256 qLen)
        private
        pure
        returns (uint256 nextOff)
    {
        nextOff = off + qLen * 256;
        uint256 bad;
        assembly ("memory-safe") {
            function bsw128x2(w) -> a0, a1 {
                let m1 := 0x00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff
                w := or(shl(8, and(w, m1)), and(shr(8, w), m1))
                let m2 := 0x0000ffff0000ffff0000ffff0000ffff0000ffff0000ffff0000ffff0000ffff
                w := or(shl(16, and(w, m2)), and(shr(16, w), m2))
                let m4 := 0x00000000ffffffff00000000ffffffff00000000ffffffff00000000ffffffff
                w := or(shl(32, and(w, m4)), and(shr(32, w), m4))
                let m8 := 0x0000000000000000ffffffffffffffff0000000000000000ffffffffffffffff
                w := or(shl(64, and(w, m8)), and(shr(64, w), m8))
                a0 := shr(128, w)
                a1 := and(w, MASK128)
            }
            let hPtr := add(ctx, CTX_HASH0)
            let valsOutPtr := add(add(ctx, CTX_STIR_VALS), 32)
            let zsPtr := add(add(ctx, CTX_STIR_ZS), 32)
            let scratch := add(ctx, CTX_SCRATCH)
            let foldOut := add(scratch, 256)
            let alphaPtr := add(ctx, CTX_FOLD_MSB)
            let betaPtr := add(ctx, CTX_FOLD_BETA)
            let highPtr := add(ctx, CTX_HIGH)
            let mu := mload(add(ctx, CTX_CUR_VARS))
            let cd := add(proof.offset, off)

            for { let qi := 0 } lt(qi, qLen) { qi := add(qi, 1) } {
                calldatacopy(scratch, cd, 256)
                let qOff := shl(5, qi)
                mstore(add(hPtr, qOff), keccak256(scratch, 256))
                let z := mload(add(zsPtr, qOff))
                let c0 := addmod(mload(alphaPtr), mulmod(mload(betaPtr), z, P128), P128)
                for { let wi := 0 } lt(wi, 8) { wi := add(wi, 1) } {
                    let wOff := shl(5, wi)
                    let a0, a1 := bsw128x2(mload(add(scratch, wOff)))
                    if iszero(and(lt(a0, P128), lt(a1, P128))) { bad := 1 break }
                    mstore(add(foldOut, wOff), add(a0, mulmod(c0, a1, P128)))
                }
                if bad { break }
                let c1 := addmod(mload(add(alphaPtr, 32)), mulmod(mload(add(betaPtr, 32)), z, P128), P128)
                let c2 := addmod(mload(add(alphaPtr, 64)), mulmod(mload(add(betaPtr, 64)), z, P128), P128)
                let c3 := addmod(mload(add(alphaPtr, 96)), mulmod(mload(add(betaPtr, 96)), z, P128), P128)
                let b0 := add(
                    add(mload(foldOut), mulmod(c1, mload(add(foldOut, 32)), P128)),
                    mulmod(c2, add(mload(add(foldOut, 64)), mulmod(c1, mload(add(foldOut, 96)), P128)), P128)
                )
                let b1 := add(
                    add(mload(add(foldOut, 128)), mulmod(c1, mload(add(foldOut, 160)), P128)),
                    mulmod(c2, add(mload(add(foldOut, 192)), mulmod(c1, mload(add(foldOut, 224)), P128)), P128)
                )
                let folded := addmod(b0, mulmod(c3, b1, P128), P128)
                let zPow := z
                for { let s := 0 } lt(s, mu) { s := add(s, 1) } {
                    zPow := mulmod(zPow, zPow, P128)
                }
                let hVal := add(mload(add(highPtr, 64)), mulmod(mload(add(highPtr, 96)), z, P128))
                hVal := add(mload(add(highPtr, 32)), mulmod(hVal, z, P128))
                hVal := addmod(mload(highPtr), mulmod(hVal, z, P128), P128)
                mstore(add(valsOutPtr, qOff), addmod(folded, sub(P128, mulmod(zPow, hVal, P128)), P128))
                cd := add(cd, 256)
            }
        }
        if (bad != 0) revert P128Field.InvalidFieldElement();
    }

    function verify3(
        Whir3Config memory cfg,
        bytes32 state,
        bytes32 expectedRootFixed,
        bytes32 rootMain,
        bytes32 rootAux,
        uint256[] memory rEvalLsb,
        uint256[3] memory polyEvals,
        bytes calldata proof,
        uint256 off
    ) internal pure returns (uint256 nextOff) {
        uint256 numVars = cfg.numVars;
        if (numVars < 20 || numVars > 25 || rEvalLsb.length != numVars) revert P128Field.InvalidProof();
        if (cfg.domain0Log < numVars + 4 || cfg.domain0Log > 31) revert P128Field.InvalidProof();

        uint256 ctx = _allocWhirCtx(rEvalLsb, numVars);

        (state, off) = P128Field.verifyPow(state, proof, off, cfg.oodGrindBits);
        uint256 ood0;
        (ood0, state) = P128Field.squeezeScalar(state);

        uint256 oodAns0;
        uint256 oodAns1;
        uint256 oodAns2;
        {
            uint256 oodOff = off;
            (oodAns0, off) = P128Field.readScalar(proof, off);
            (oodAns1, off) = P128Field.readScalar(proof, off);
            (oodAns2, off) = P128Field.readScalar(proof, off);
            state = P128Field.absorbCalldataRange(state, proof, oodOff, 3);
        }

        (state, off) = P128Field.verifyPow(state, proof, off, cfg.batchGrindBits);
        uint256 lam1;
        uint256 comb0;
        (lam1, state) = P128Field.squeezeScalar(state);
        uint256 lam2 = P128Field.mul(lam1, lam1);
        (comb0, state) = P128Field.squeezeScalar(state);

        uint256 curTarget = P128Field.add(
            P128Field.add(oodAns0, P128Field.add(P128Field.mul(lam1, oodAns1), P128Field.mul(lam2, oodAns2))),
            P128Field.mul(
                comb0,
                P128Field.add(
                    polyEvals[0],
                    P128Field.add(P128Field.mul(lam1, polyEvals[1]), P128Field.mul(lam2, polyEvals[2]))
                )
            )
        );

        assembly ("memory-safe") {
            let pCl := add(ctx, CTX_CLAIMS)
            mstore(pCl, numVars)
            mstore(add(pCl, 32), ood0)
            mstore(add(pCl, 64), 1)
            mstore(add(ctx, CTX_NUM_CLAIMS), 1)
            mstore(add(ctx, CTX_CUR_VARS), sub(numVars, FOLD_0))
        }

        (curTarget, state, off) = _verifyAffineFoldBatchPtr(
            ctx,
            state,
            proof,
            off,
            FOLD_0,
            cfg.foldGrindBits,
            curTarget,
            ctx + CTX_R_ALL_MSB + ((numVars - FOLD_0) << 5)
        );
        (state, off) = _readAndAbsorbHighPtr(ctx, state, proof, off, FOLD_0);

        bytes32 curRoot;
        uint256 ood1;
        uint256 curOodAns;
        (curRoot, off) = P128Field.readBytes32(proof, off);
        state = P128Field.absorbBytes32(state, curRoot);
        (state, off) = P128Field.verifyPow(state, proof, off, cfg.oodGrindBits);
        (ood1, state) = P128Field.squeezeScalar(state);
        (curOodAns, off) = P128Field.readScalar(proof, off);
        state = P128Field.absorbScalar(state, curOodAns);

        (state, off) = P128Field.verifyPow(state, proof, off, cfg.powBits[0]);

        uint256 d0 = uint256(cfg.domain0Log) - FOLD_0;
        uint256 qLen;
        (qLen, state) = _squeezeQueryIndicesPtr(state, cfg.queries[0], 1 << d0, ctx + CTX_Q_IDX);
        uint256 nextCombR;
        (nextCombR, state) = P128Field.squeezeScalar(state);

        _computeZsPtr(omegaOfOrder(d0), ctx + CTX_Q_IDX, qLen, ctx + CTX_STIR_ZS + 32, ctx + CTX_SCRATCH);
        off = _hashAndFold3R0Ptr(ctx, proof, off, qLen, lam1, lam2, ood1, curOodAns);
        off = _verifyMulti3Ptr(
            expectedRootFixed,
            rootMain,
            rootAux,
            d0,
            qLen,
            ctx + CTX_Q_IDX,
            ctx + CTX_HASH0,
            ctx + CTX_HASH1,
            ctx + CTX_HASH2,
            ctx + CTX_SCRATCH,
            proof,
            off
        );

        uint256 schedPack = uint256(cfg.domainReductions[0])
            | (uint256(cfg.domainReductions[1]) << 8)
            | (uint256(cfg.domainReductions[2]) << 16)
            | (uint256(cfg.domainReductions[3]) << 24)
            | (uint256(cfg.powBits[1]) << 32)
            | (uint256(cfg.powBits[2]) << 40)
            | (uint256(cfg.powBits[3]) << 48)
            | (uint256(cfg.powBits[4]) << 56)
            | (uint256(cfg.queries[1]) << 64)
            | (uint256(cfg.queries[2]) << 72)
            | (uint256(cfg.queries[3]) << 80)
            | (uint256(cfg.queries[4]) << 88)
            | (uint256(cfg.foldGrindBits) << 96)
            | (uint256(cfg.oodGrindBits) << 104)
            | (uint256(cfg.batchGrindBits) << 112);

        uint256 dom1 = uint256(cfg.domain0Log) - uint256(cfg.domainReductions[0]);
        assembly ("memory-safe") {
            mstore(add(ctx, CTX_NUM_VARS), numVars)
            mstore(add(ctx, CTX_REST_ROUNDS), 4)
            mstore(add(ctx, CTX_DOMAIN_LOG), dom1)
            mstore(add(ctx, CTX_SCHED_PACK), schedPack)
            mstore(add(ctx, CTX_STATE), state)
            mstore(add(ctx, CTX_OFF), off)
            mstore(add(ctx, CTX_CUR_TARGET), curTarget)
            mstore(add(ctx, CTX_COMB0), comb0)
            mstore(add(ctx, CTX_CUR_ROOT), curRoot)
            mstore(add(ctx, CTX_NEXT_COMB), nextCombR)
            mstore(add(ctx, CTX_N_PREV), add(1, qLen))
        }
        nextOff = _verifyRestAndFinalCtx(ctx, proof);
    }

    function _verifyRestAndFinalCtx(uint256 ctx, bytes calldata proof) private pure returns (uint256 nextOff) {
        uint256 restRounds;
        bytes32 state;
        uint256 off;
        uint256 curTarget;
        uint256 foldGrindBits;
        uint256 oodGrindBits;
        assembly ("memory-safe") {
            let numVars := mload(add(ctx, CTX_NUM_VARS))
            restRounds := mload(add(ctx, CTX_REST_ROUNDS))
            state := mload(add(ctx, CTX_STATE))
            off := mload(add(ctx, CTX_OFF))
            curTarget := mload(add(ctx, CTX_CUR_TARGET))
            let schedPack := mload(add(ctx, CTX_SCHED_PACK))
            foldGrindBits := and(shr(96, schedPack), 0xff)
            oodGrindBits := and(shr(104, schedPack), 0xff)
            let curVars := sub(numVars, FOLD_0)
            let finalVars := sub(curVars, mul(restRounds, FOLD_REST))
            mstore(add(ctx, CTX_CUR_VARS), curVars)
            mstore(add(ctx, CTX_FINAL_VARS), finalVars)
            mstore(add(ctx, CTX_FINAL_LEN), shl(finalVars, 1))
        }

        for (uint256 roundI = 0; roundI < restRounds; roundI++) {
            {
                bool tooMany;
                assembly ("memory-safe") {
                    let rComb := mload(add(ctx, CTX_NEXT_COMB))
                    let numClaims := mload(add(ctx, CTX_NUM_CLAIMS))
                    let nPrev := mload(add(ctx, CTX_N_PREV))
                    if gt(add(numClaims, nPrev), 160) {
                        tooMany := 1
                    }
                    if iszero(tooMany) {
                        let curVars := mload(add(ctx, CTX_CUR_VARS))
                        let pVals := add(ctx, CTX_STIR_VALS)
                        let pZs := add(ctx, CTX_STIR_ZS)
                        let pCl := add(add(ctx, CTX_CLAIMS), mul(numClaims, 96))
                        let tgt := curTarget
                        let wt := rComb
                        for { let idxP := 0 } lt(idxP, nPrev) { idxP := add(idxP, 1) } {
                            let offI := shl(5, idxP)
                            tgt := add(tgt, mulmod(wt, mload(add(pVals, offI)), P128))
                            mstore(pCl, curVars)
                            mstore(add(pCl, 32), mload(add(pZs, offI)))
                            mstore(add(pCl, 64), wt)
                            pCl := add(pCl, 96)
                            wt := mulmod(wt, rComb, P128)
                        }
                        curTarget := mod(tgt, P128)
                        mstore(add(ctx, CTX_NUM_CLAIMS), add(numClaims, nPrev))
                    }
                }
                if (tooMany) revert P128Field.InvalidProof();
            }

            uint256 rAllDst;
            assembly ("memory-safe") {
                let curVars := sub(mload(add(ctx, CTX_CUR_VARS)), FOLD_REST)
                mstore(add(ctx, CTX_CUR_VARS), curVars)
                rAllDst := add(add(ctx, CTX_R_ALL_MSB), shl(5, curVars))
            }
            (curTarget, state, off) = _verifyAffineFoldBatchPtr(
                ctx, state, proof, off, FOLD_REST, foldGrindBits, curTarget, rAllDst
            );
            (state, off) = _readAndAbsorbHighPtr(ctx, state, proof, off, FOLD_REST);

            if (roundI + 1 < restRounds) {
                bytes32 nextRoot;
                uint256 nextOod;
                uint256 nextOodAns;
                (nextRoot, off) = P128Field.readBytes32(proof, off);
                state = P128Field.absorbBytes32(state, nextRoot);
                (state, off) = P128Field.verifyPow(state, proof, off, oodGrindBits);
                (nextOod, state) = P128Field.squeezeScalar(state);
                (nextOodAns, off) = P128Field.readScalar(proof, off);
                state = P128Field.absorbScalar(state, nextOodAns);
                assembly ("memory-safe") {
                    mstore(add(ctx, CTX_NEXT_ROOT), nextRoot)
                    mstore(add(ctx, CTX_NEXT_OOD_ANS), nextOodAns)
                    mstore(add(ctx, CTX_NEXT_OOD), nextOod)
                }
            } else {
                bool badFinal;
                uint256 finalBytes;
                assembly ("memory-safe") {
                    let finalLen := mload(add(ctx, CTX_FINAL_LEN))
                    finalBytes := shl(4, finalLen)
                    let cd := add(proof.offset, off)
                    let dst := add(ctx, CTX_FINAL_COEFFS)
                    let words := shr(1, finalLen)
                    for { let wi := 0 } lt(wi, words) { wi := add(wi, 1) } {
                        let w := calldataload(add(cd, shl(5, wi)))
                        let c0 := shr(128, w)
                        let c1 := and(w, MASK128)
                        if iszero(and(lt(c0, P128), lt(c1, P128))) {
                            badFinal := 1
                            break
                        }
                        let dOff := shl(6, wi)
                        mstore(add(dst, dOff), c0)
                        mstore(add(dst, add(dOff, 32)), c1)
                    }
                    if iszero(badFinal) {
                        let buf := add(ctx, CTX_SCRATCH)
                        mstore(buf, state)
                        calldatacopy(add(buf, 0x20), cd, finalBytes)
                        state := keccak256(buf, add(32, finalBytes))
                    }
                }
                if (badFinal) revert P128Field.InvalidFieldElement();
                off += finalBytes;
            }

            {
                uint256 powB;
                uint256 qCnt;
                uint256 subDomLog;
                assembly ("memory-safe") {
                    let schedPack := mload(add(ctx, CTX_SCHED_PACK))
                    powB := and(shr(add(32, shl(3, roundI)), schedPack), 0xff)
                    qCnt := and(shr(add(64, shl(3, roundI)), schedPack), 0xff)
                    subDomLog := sub(mload(add(ctx, CTX_DOMAIN_LOG)), FOLD_REST)
                }
                (state, off) = P128Field.verifyPow(state, proof, off, powB);

                uint256 qLen;
                (qLen, state) = _squeezeQueryIndicesPtr(state, qCnt, 1 << subDomLog, ctx + CTX_Q_IDX);
                if (roundI + 1 < restRounds) {
                    uint256 nextCombR;
                    (nextCombR, state) = P128Field.squeezeScalar(state);
                    assembly ("memory-safe") {
                        mstore(add(ctx, CTX_NEXT_COMB), nextCombR)
                    }
                }
                _computeZsPtr(omegaOfOrder(subDomLog), ctx + CTX_Q_IDX, qLen, ctx + CTX_STIR_ZS + 32, ctx + CTX_SCRATCH);
                off = _hashAndFold16Ptr(ctx, proof, off, qLen);
                {
                    bytes32 curRoot;
                    assembly ("memory-safe") { curRoot := mload(add(ctx, CTX_CUR_ROOT)) }
                    off = _verifyMultiPtr(
                        curRoot, subDomLog, qLen, ctx + CTX_Q_IDX, ctx + CTX_HASH0, ctx + CTX_SCRATCH, proof, off
                    );
                }

                if (roundI + 1 < restRounds) {
                    assembly ("memory-safe") {
                        mstore(add(ctx, CTX_STIR_VALS), mload(add(ctx, CTX_NEXT_OOD_ANS)))
                        mstore(add(ctx, CTX_STIR_ZS), mload(add(ctx, CTX_NEXT_OOD)))
                        mstore(add(ctx, CTX_N_PREV), add(1, qLen))
                        mstore(add(ctx, CTX_CUR_ROOT), mload(add(ctx, CTX_NEXT_ROOT)))
                        let schedPack := mload(add(ctx, CTX_SCHED_PACK))
                        let red := and(shr(shl(3, add(roundI, 1)), schedPack), 0xff)
                        mstore(add(ctx, CTX_DOMAIN_LOG), sub(mload(add(ctx, CTX_DOMAIN_LOG)), red))
                    }
                } else {
                    bool badQuery;
                    assembly ("memory-safe") {
                        let pVals := add(ctx, add(CTX_STIR_VALS, 32))
                        let pZs := add(ctx, add(CTX_STIR_ZS, 32))
                        let cStart := add(ctx, CTX_FINAL_COEFFS)
                        let cLast := add(cStart, shl(5, sub(mload(add(ctx, CTX_FINAL_LEN)), 1)))
                        for { let qi := 0 } lt(qi, qLen) { qi := add(qi, 1) } {
                            let qib := shl(5, qi)
                            let z0 := mload(add(pZs, qib))
                            let rhs := mload(cLast)
                            for { let pC := sub(cLast, 32) } iszero(lt(pC, cStart)) { pC := sub(pC, 32) } {
                                rhs := add(mload(pC), mulmod(rhs, z0, P128))
                            }
                            rhs := mod(rhs, P128)
                            if iszero(eq(mload(add(pVals, qib)), rhs)) {
                                badQuery := 1
                                break
                            }
                        }
                    }
                    if (badQuery) revert P128Field.InvalidProof();
                }
            }
        }

        uint256 finalVars;
        assembly ("memory-safe") { finalVars := mload(add(ctx, CTX_FINAL_VARS)) }
        (curTarget, state, off) =
            P128Field.verifySumcheckDeg2BatchPtr(state, proof, off, finalVars, curTarget, ctx + CTX_R_FINAL_MSB);

        bool ok;
        assembly ("memory-safe") {
            let numVars := mload(add(ctx, CTX_NUM_VARS))
            let numClaims := mload(add(ctx, CTX_NUM_CLAIMS))
            let finalLen := mload(add(ctx, CTX_FINAL_LEN))

            let pF := add(ctx, CTX_R_FINAL_MSB)
            let pA := add(ctx, CTX_R_ALL_MSB)
            let lo := 0
            let hi := sub(finalVars, 1)
            for { } lt(lo, hi) { } {
                let pLo := add(pF, shl(5, lo))
                let pHi := add(pF, shl(5, hi))
                let t := mload(pLo)
                mstore(pLo, mload(pHi))
                mstore(pHi, t)
                lo := add(lo, 1)
                hi := sub(hi, 1)
            }
            for { let k := 0 } lt(k, finalVars) { k := add(k, 1) } {
                let kOff := shl(5, k)
                mstore(add(pA, kOff), mload(add(pF, kOff)))
            }

            let pWhir := add(ctx, CTX_R_WHIR_MSB)
            let pPairs := add(ctx, CTX_SCRATCH)
            let eq0 := 1
            for { let i := 0 } lt(i, numVars) { i := add(i, 1) } {
                let ib := shl(5, i)
                let ri := mload(add(pA, ib))
                let om := addmod(1, sub(P128, ri), P128)
                let dr := addmod(ri, addmod(ri, sub(P128, 1), P128), P128)
                mstore(add(pPairs, ib), or(shl(128, om), dr))
                eq0 := mulmod(eq0, add(om, mulmod(mload(add(pWhir, ib)), dr, P128)), P128)
            }
            let eqWVal := mulmod(mload(add(ctx, CTX_COMB0)), eq0, P128)

            let pCl := add(ctx, CTX_CLAIMS)
            let clEnd := add(pCl, mul(numClaims, 96))
            for { } lt(pCl, clEnd) { pCl := add(pCl, 96) } {
                let vk := mload(pCl)
                let cur := mload(add(pCl, 32))
                let wt := mload(add(pCl, 64))
                let acc := 1
                let pPair := add(pPairs, shl(5, vk))
                for { } gt(pPair, pPairs) { } {
                    pPair := sub(pPair, 32)
                    let pw := mload(pPair)
                    let term := add(shr(128, pw), mulmod(cur, and(pw, MASK128), P128))
                    acc := mulmod(acc, term, P128)
                    cur := mulmod(cur, cur, P128)
                }
                eqWVal := add(eqWVal, mulmod(wt, acc, P128))
            }
            eqWVal := mod(eqWVal, P128)

            let coeffsPtr := add(ctx, CTX_FINAL_COEFFS)
            let pFEnd := add(pF, shl(5, finalVars))
            for { let cnt := finalLen } gt(cnt, 1) { cnt := shr(1, cnt) } {
                pFEnd := sub(pFEnd, 32)
                let x := mload(pFEnd)
                let half := shr(1, cnt)
                for { let j := 0 } lt(j, half) { j := add(j, 1) } {
                    let src := add(coeffsPtr, shl(6, j))
                    mstore(add(coeffsPtr, shl(5, j)), add(mload(src), mulmod(x, mload(add(src, 32)), P128)))
                }
            }
            let finalEval := mod(mload(coeffsPtr), P128)
            ok := eq(curTarget, mulmod(eqWVal, finalEval, P128))
        }
        if (!ok) revert P128Field.InvalidProof();
        nextOff = off;
    }
}
