// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

import {P128Field} from "./P128Field.sol";

/// @title P128LogUpGkrModule — Pure-Yul Binary-Tree Fractional-Addition LogUp-GKR Verifier over P128
/// @notice Eliminates AUX polynomial commitments completely (ZERO `AUX` Merkle tree!).
///         Verifies `depth` binary tree layers reducing `2^depth` input fractions `(num_i, den_i)`
///         to root `(vOut, dOut)` checking `vOut == expectedSum * dOut` (`dOut != 0`).
///         Each layer k = 0..depth-1 runs `k` rounds of degree-3 sumcheck (`eq * gate`) reducing
///         `(v(x||0)*d(x||1) + v(x||1)*d(x||0)) + alpha*(d(x||0)*d(x||1))` to child claim `(v0, v1, d0, d1)`,
///         then folds via squeezed bit challenge `r_k` -> `(rPoint[0..depth], numClaim, denClaim)`.
contract P128LogUpGkrModule {
    uint256 internal constant P128 = 0xfffffffffffffffffffffff700000001;

    struct LogUpGkrOutput {
        uint256[] rPoint;
        uint256 numClaim;
        uint256 denClaim;
    }

    function verifyLogUpGkr(bytes32 state, uint256 expectedSum, uint256 depth, bytes calldata gkrSlice)
        external
        pure
        returns (LogUpGkrOutput memory out, bytes32 nextState)
    {
        uint256 nextOff;
        (out, nextState, nextOff) = verify(state, expectedSum, depth, gkrSlice, 0);
        if (nextOff != gkrSlice.length) revert P128Field.InvalidProof();
    }

    function verify(bytes32 state, uint256 expectedSum, uint256 depth, bytes calldata proof, uint256 off)
        internal
        pure
        returns (LogUpGkrOutput memory out, bytes32 nextState, uint256 nextOff)
    {
        if (depth == 0 || depth > 24 || expectedSum >= P128) revert P128Field.InvalidProof();

        // Layer 0 (root output fraction): [vOut, dOut]
        uint256 vClaim;
        uint256 dClaim;
        uint256 hdrOff;
        (hdrOff, state, off) = P128Field.readAndAbsorbP128(state, proof, off, 2);
        assembly ("memory-safe") {
            let w := calldataload(add(proof.offset, hdrOff))
            vClaim := shr(128, w)
            dClaim := and(w, 0xffffffffffffffffffffffffffffffff)
        }
        if (dClaim == 0 || vClaim != P128Field.mul(expectedSum, dClaim)) revert P128Field.InvalidProof();

        uint256[] memory rCur = new uint256[](depth);
        uint256[] memory rNext = new uint256[](depth);

        for (uint256 k = 0; k < depth; k++) {
            uint256 alpha;
            (alpha, state) = P128Field.squeezeScalar(state);
            uint256 target = P128Field.add(vClaim, P128Field.mul(alpha, dClaim));

            if (k > 0) {
                uint256 rNextPtr;
                assembly ("memory-safe") { rNextPtr := add(rNext, 0x20) }
                (target, state, off) = P128Field.verifySumcheckDeg3BatchPtr(state, proof, off, k, target, rNextPtr);
            }

            uint256 childOff;
            (childOff, state, off) = P128Field.readAndAbsorbP128(state, proof, off, 4);
            uint256 v0;
            uint256 v1;
            uint256 d0;
            uint256 d1;
            assembly ("memory-safe") {
                let cd := add(proof.offset, childOff)
                let w0 := calldataload(cd)
                let w1 := calldataload(add(cd, 32))
                v0 := shr(128, w0)
                v1 := and(w0, 0xffffffffffffffffffffffffffffffff)
                d0 := shr(128, w1)
                d1 := and(w1, 0xffffffffffffffffffffffffffffffff)
            }

            uint256 eqVal = (k == 0) ? 1 : P128Field.eqEval(rCur, rNext, k);
            uint256 gate;
            assembly ("memory-safe") {
                let numG := add(mulmod(v0, d1, P128), mulmod(v1, d0, P128))
                let denG := mulmod(d0, d1, P128)
                gate := add(numG, mulmod(alpha, denG, P128))
            }
            if (target != P128Field.mul(eqVal, gate)) revert P128Field.InvalidProof();

            uint256 rBit;
            (rBit, state) = P128Field.squeezeScalar(state);
            rNext[k] = rBit;
            (rCur, rNext) = (rNext, rCur);
            assembly ("memory-safe") {
                vClaim := addmod(v0, mulmod(rBit, add(v1, sub(P128, v0)), P128), P128)
                dClaim := addmod(d0, mulmod(rBit, add(d1, sub(P128, d0)), P128), P128)
            }
        }

        out.rPoint = rCur;
        out.numClaim = vClaim;
        out.denClaim = dClaim;
        nextState = state;
        nextOff = off;
    }
}
