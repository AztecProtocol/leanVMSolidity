// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

import {P128Field} from "./P128Field.sol";
import {P128KeccakGkrModule} from "./P128KeccakGkrModule.sol";
import {P128LogUpGkrModule} from "./P128LogUpGkrModule.sol";
import {P128Stage3AirModule} from "./P128Stage3AirModule.sol";
import {P128WhirModule} from "./P128WhirModule.sol";

/// @title Stage3Verifier — Trustless Post-Quantum Verifier for Stock LeanVM Proofs (`k = 23`, `256x` `[CWYZ26]` WHIR)
/// @notice Verifies full recursive Stage 3 proof over `P128 = 2^128 - 9*2^32 + 1` in 4 EIP-170 modules:
///         1. `P128KeccakGkrModule` (`PERM_VARS = 12`, `4,096` perms, `14,016 B`)
///         2. `logup_nonce` (`8 B` LE, `18`-bit Keccak-256 PoW grinding)
///         3. `P128LogUpGkrModule` (`depth = 23`, `13,648 B`)
///         4. `P128Stage3AirModule` (`TableSC` `17` rounds deg `4` + `EvalSC` `23` rounds deg `2`, `2,272 B`)
///         5. `P128WhirModule` (`k = 23`, `>= 122`-bit proven RBR `[CWYZ26]`, `256x`)
///         Zero Poseidon, zero elliptic curves, zero pairings, zero precompiles `0x05..0x08`,
///         and zero unproven conjectures.
contract Stage3Verifier {
    bytes32 public constant DOMAIN_SEP = keccak256("leanvm-pq-stage3-v1");

    uint256 internal constant MAIN_VARS = 23;
    uint256 internal constant LOGUP_DEPTH = 23;
    uint256 internal constant LOGUP_GRIND_BITS = 18;

    uint256 internal constant OFF_ROOT_MAIN = 0;
    uint256 internal constant OFF_KECCAK_GKR = 32;
    uint256 internal constant OFF_LOGUP_NONCE = 32 + 14016; // 14,048
    uint256 internal constant OFF_ROOT_AUX = 14048 + 8; // 14,056
    uint256 internal constant OFF_LOGUP_GKR = 14056 + 32; // 14,088
    uint256 internal constant OFF_AIR = 14088 + 13648; // 27,736
    uint256 internal constant OFF_WHIR = 27736 + 2272; // 30,008

    P128KeccakGkrModule public immutable keccakGkr;
    P128LogUpGkrModule public immutable logUpGkr;
    P128Stage3AirModule public immutable stage3Air;
    P128WhirModule public immutable whir;

    constructor(
        P128KeccakGkrModule _keccakGkr,
        P128LogUpGkrModule _logUpGkr,
        P128Stage3AirModule _stage3Air,
        P128WhirModule _whir
    ) {
        keccakGkr = _keccakGkr;
        logUpGkr = _logUpGkr;
        stage3Air = _stage3Air;
        whir = _whir;
    }

    function verifyStage3(
        bytes32 expectedS3RootFixed,
        bytes32 expectedS2RootFixed,
        bytes32 expectedS1VkDigest,
        uint256 pubIn0,
        uint256 pubIn1,
        bytes calldata proof
    ) external view returns (bool) {
        if (((pubIn0 | pubIn1) >> 192) != 0) revert P128Field.InvalidFieldElement();
        if (proof.length <= OFF_WHIR) revert P128Field.InvalidProof();

        bytes32 rootMain;
        bytes32 rootAux;
        assembly ("memory-safe") {
            rootMain := calldataload(add(proof.offset, OFF_ROOT_MAIN))
            rootAux := calldataload(add(proof.offset, OFF_ROOT_AUX))
        }

        bytes32 state = DOMAIN_SEP;
        state = P128Field.absorbBytes32(state, expectedS3RootFixed);
        state = P128Field.absorbBytes32(state, expectedS2RootFixed);
        state = P128Field.absorbBytes32(state, expectedS1VkDigest);
        state = P128Field.absorbBytes32(state, bytes32(pubIn0));
        state = P128Field.absorbBytes32(state, bytes32(pubIn1));
        state = P128Field.absorbBytes32(state, rootMain);

        P128KeccakGkrModule.GkrOutput memory gkrOut;
        (gkrOut, state) = keccakGkr.verifyGkr(state, proof[OFF_KECCAK_GKR:OFF_LOGUP_NONCE]);

        (state,) = P128Field.verifyPow(state, proof, OFF_LOGUP_NONCE, LOGUP_GRIND_BITS);

        uint256 gamma;
        uint256 beta;
        (gamma, state) = P128Field.squeezeScalar(state);
        (beta, state) = P128Field.squeezeScalar(state);

        state = P128Field.absorbBytes32(state, rootAux);
        uint256 alphaKec;
        (alphaKec, state) = P128Field.squeezeScalar(state);

        P128LogUpGkrModule.LogUpGkrOutput memory luOut;
        (luOut, state) = logUpGkr.verifyLogUpGkr(state, 0, LOGUP_DEPTH, proof[OFF_LOGUP_GKR:OFF_AIR]);
        if (luOut.rPoint.length != LOGUP_DEPTH) revert P128Field.InvalidProof();

        uint256[89] memory inp;
        inp[0] = uint256(state);
        inp[1] = uint256(expectedS2RootFixed);
        inp[2] = uint256(expectedS1VkDigest);
        inp[3] = pubIn0;
        inp[4] = pubIn1;
        inp[5] = gamma;
        inp[6] = beta;
        inp[7] = alphaKec;
        for (uint256 i = 0; i < 6; i++) inp[8 + i] = gkrOut.rZOut[i];
        for (uint256 i = 0; i < 16; i++) inp[14 + i] = gkrOut.rInstOut[i];
        for (uint256 i = 0; i < 5; i++) inp[30 + i] = gkrOut.rLaneOut[i];
        inp[35] = gkrOut.bOutClaim;
        for (uint256 i = 0; i < 6; i++) inp[36 + i] = gkrOut.rZIn[i];
        for (uint256 i = 0; i < 16; i++) inp[42 + i] = gkrOut.rInstIn[i];
        for (uint256 i = 0; i < 5; i++) inp[58 + i] = gkrOut.rLaneIn[i];
        inp[63] = gkrOut.bInClaim;
        for (uint256 i = 0; i < 23; i++) inp[64 + i] = luOut.rPoint[i];
        inp[87] = luOut.numClaim;
        inp[88] = luOut.denClaim;

        uint256[23] memory rEvalFixed;
        uint256[3] memory evalClaims;
        (state, rEvalFixed, evalClaims) = stage3Air.verifyAir(inp, proof[OFF_AIR:OFF_WHIR]);

        uint256[] memory rEval = new uint256[](MAIN_VARS);
        for (uint256 i = 0; i < MAIN_VARS; i++) rEval[i] = rEvalFixed[i];

        whir.verifyWhir3Stage3(state, expectedS3RootFixed, rootMain, rootAux, rEval, evalClaims, proof[OFF_WHIR:]);
        return true;
    }
}
