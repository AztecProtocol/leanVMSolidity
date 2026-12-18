// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

import {P128Field} from "./P128Field.sol";

/// @title P128KeccakGkrModule — Pure-Yul P128 GKR Verifier for 12-segment x 2-round Keccak-f[1600]
/// @notice Matches `docs/PROTOCOL.md` (`PERM_VARS = 12`, `INST_VARS = 16`, `TOTAL_VARS = 22`,
///         `ROUNDS_PER_SEG = 2`, `KECCAK_SEGMENTS = 12`).
///         All scalars are single 128-bit elements < P128 (`16 B` BE in calldata, native 8-gas `mulmod`/`addmod`).
///         Exact scalar count = 1 + 2*(123 + 123 + 157) + 2*(6+16) + 25 = 876 scalars (14,016 B).
contract P128KeccakGkrModule {
    uint256 internal constant P128 = 0xfffffffffffffffffffffff700000001;
    uint256 internal constant INV2 = 0x7ffffffffffffffffffffffb80000001;

    uint256 internal constant Z_VARS = 6;
    uint256 internal constant PERM_VARS = 12;
    uint256 internal constant SEG_VARS = 4;
    uint256 internal constant INST_VARS = 16;
    uint256 internal constant TOTAL_VARS = 22;
    uint256 internal constant ROUNDS_PER_SEG = 2;
    uint256 internal constant KECCAK_SEGMENTS = 12;
    uint256 public constant GKR_SCALARS = 876;
    uint256 public constant GKR_BYTES = GKR_SCALARS * 16; // 14,016 B

    struct GkrOutput {
        uint256[6] rZOut;
        uint256[16] rInstOut;
        uint256[5] rLaneOut;
        uint256 bOutClaim;
        uint256[6] rZIn;
        uint256[16] rInstIn;
        uint256[5] rLaneIn;
        uint256 bInClaim;
    }

    uint256 internal constant RC_PACKED = 0xe886c79cc5a452a7767bf4cd460eabe509fe178d01;
    uint256 internal constant PI_PACKED = 0x49a70e68e48bd98289cd55860f2d140;
    uint256 internal constant RHO_PACKED =
        (uint256(0) << 0) | (uint256(1) << 6) | (uint256(62) << 12) | (uint256(28) << 18)
            | (uint256(27) << 24) | (uint256(36) << 30) | (uint256(44) << 36) | (uint256(6) << 42)
            | (uint256(55) << 48) | (uint256(20) << 54) | (uint256(3) << 60) | (uint256(10) << 66)
            | (uint256(43) << 72) | (uint256(25) << 78) | (uint256(39) << 84) | (uint256(41) << 90)
            | (uint256(45) << 96) | (uint256(15) << 102) | (uint256(21) << 108) | (uint256(8) << 114)
            | (uint256(18) << 120) | (uint256(2) << 126) | (uint256(61) << 132) | (uint256(56) << 138)
            | (uint256(14) << 144);

    function verifyGkr(bytes32 state, bytes calldata gkrSlice)
        external
        pure
        returns (GkrOutput memory out, bytes32 nextState)
    {
        if (gkrSlice.length != GKR_BYTES) revert P128Field.InvalidProof();
        uint256 nextOff;
        (out, nextState, nextOff) = verify(state, gkrSlice, 0);
        if (nextOff != GKR_BYTES) revert P128Field.InvalidProof();
    }

    function _cdP128(bytes calldata proof, uint256 baseOff, uint256 idx) private pure returns (uint256 v) {
        assembly ("memory-safe") {
            v := shr(128, calldataload(add(add(proof.offset, baseOff), shl(4, idx))))
        }
    }

    function eqRot64(uint256[6] memory rOut, uint256[6] memory rIn, uint256 shift)
        internal
        pure
        returns (uint256 res)
    {
        assembly ("memory-safe") {
            let dp0 := 1
            let dp1 := 0
            for { let b := 0 } lt(b, 6) { b := add(b, 1) } {
                let bOff := shl(5, b)
                let ri := mload(add(rIn, bOff))
                let ro := mload(add(rOut, bOff))
                let zi0 := sub(add(P128, 1), ri)
                let zo0 := sub(add(P128, 1), ro)
                let same := add(mulmod(zi0, zo0, P128), mulmod(ri, ro, P128))
                let t01 := mulmod(zi0, ro, P128)
                let t10 := mulmod(ri, zo0, P128)
                switch and(shr(b, shift), 1)
                case 0 {
                    let nxt0 := add(mulmod(dp0, same, P128), mulmod(dp1, t01, P128))
                    dp1 := mulmod(dp1, t10, P128)
                    dp0 := mod(nxt0, P128)
                }
                default {
                    let nxt0 := mulmod(dp0, t01, P128)
                    dp1 := mod(add(mulmod(dp0, t10, P128), mulmod(dp1, same, P128)), P128)
                    dp0 := nxt0
                }
            }
            res := addmod(dp0, dp1, P128)
        }
    }

    function evalSRc(uint256[16] memory rInst, uint256[6] memory rZ, uint256 rndInSeg)
        internal
        pure
        returns (uint256 acc)
    {
        uint256 rcPacked = RC_PACKED;
        assembly ("memory-safe") {
            let scratch := mload(0x40)
            let eqSeg := scratch // 16 words (512 B)
            let eqRc := add(scratch, 512) // 7 words

            mstore(eqSeg, 1)
            for { let b := 0 } lt(b, 4) { b := add(b, 1) } {
                let rb := mload(add(rInst, shl(5, add(PERM_VARS, b))))
                let om := sub(add(P128, 1), rb)
                let step := shl(b, 1)
                for { let j := 0 } lt(j, step) { j := add(j, 1) } {
                    let p0 := add(eqSeg, shl(5, j))
                    let p1 := add(eqSeg, shl(5, add(j, step)))
                    let v := mload(p0)
                    mstore(p0, mulmod(v, om, P128))
                    mstore(p1, mulmod(v, rb, P128))
                }
            }

            let z0 := mload(rZ)
            let z1 := mload(add(rZ, 32))
            let z2 := mload(add(rZ, 64))
            let z3 := mload(add(rZ, 96))
            let z4 := mload(add(rZ, 128))
            let z5 := mload(add(rZ, 160))

            let q0 := sub(add(P128, 1), z0)
            let q1 := sub(add(P128, 1), z1)
            let q2 := sub(add(P128, 1), z2)
            let q3 := sub(add(P128, 1), z3)
            let q4 := sub(add(P128, 1), z4)
            let q5 := sub(add(P128, 1), z5)

            let c2 := mulmod(z1, z0, P128)
            let c3 := mulmod(z2, c2, P128)
            let c4 := mulmod(z3, c3, P128)
            let c5 := mulmod(z4, c4, P128)
            let q54 := mulmod(q5, q4, P128)
            let q543 := mulmod(q54, q3, P128)
            let q5432 := mulmod(q543, q2, P128)

            mstore(eqRc, mulmod(q5432, mulmod(q1, q0, P128), P128))
            mstore(add(eqRc, 32), mulmod(q5432, mulmod(q1, z0, P128), P128))
            mstore(add(eqRc, 64), mulmod(q5432, c2, P128))
            mstore(add(eqRc, 96), mulmod(q543, c3, P128))
            mstore(add(eqRc, 128), mulmod(q54, c4, P128))
            mstore(add(eqRc, 160), mulmod(q5, c5, P128))
            mstore(add(eqRc, 192), mulmod(z5, c5, P128))

            for { let seg := 0 } lt(seg, KECCAK_SEGMENTS) { seg := add(seg, 1) } {
                let m := and(shr(mul(add(shl(1, seg), rndInSeg), 7), rcPacked), 127)
                let ones := 0
                for { let k := 0 } lt(k, 7) { k := add(k, 1) } {
                    if and(shr(k, m), 1) { ones := add(ones, mload(add(eqRc, shl(5, k)))) }
                }
                ones := mod(ones, P128)
                let inner := add(1, sub(shl(1, P128), shl(1, ones)))
                acc := add(acc, mulmod(mload(add(eqSeg, shl(5, seg))), inner, P128))
            }
            for { let seg := KECCAK_SEGMENTS } lt(seg, 16) { seg := add(seg, 1) } {
                acc := add(acc, mload(add(eqSeg, shl(5, seg))))
            }
            acc := mod(acc, P128)
        }
    }

    function verify(bytes32 state, bytes calldata proof, uint256 off)
        internal
        pure
        returns (GkrOutput memory out, bytes32 nextState, uint256 nextOff)
    {
        {
            uint256[] memory rz;
            (rz, state) = P128Field.squeezeScalars(state, Z_VARS);
            for (uint256 i = 0; i < Z_VARS; i++) out.rZOut[i] = rz[i];
            uint256[] memory ri;
            (ri, state) = P128Field.squeezeScalars(state, INST_VARS);
            for (uint256 i = 0; i < INST_VARS; i++) out.rInstOut[i] = ri[i];
            uint256[] memory rl;
            (rl, state) = P128Field.squeezeScalars(state, 5);
            for (uint256 i = 0; i < 5; i++) out.rLaneOut[i] = rl[i];
        }

        uint256[] memory wLaneOutAll = new uint256[](5);
        for (uint256 i = 0; i < 5; i++) wLaneOutAll[i] = out.rLaneOut[i];
        wLaneOutAll = P128Field.evalEqLsb(wLaneOutAll, 1);

        (out.bOutClaim, off) = P128Field.readScalar(proof, off);
        state = P128Field.absorbScalar(state, out.bOutClaim);

        uint256 target;
        {
            uint256 wSum = 0;
            for (uint256 i = 0; i < 25; i++) wSum = P128Field.add(wSum, wLaneOutAll[i]);
            target = P128Field.sub(wSum, P128Field.add(out.bOutClaim, out.bOutClaim));
        }

        uint256[6] memory pt1Z = out.rZOut;
        uint256[16] memory pt1Inst = out.rInstOut;
        uint256[25] memory pt1W;
        for (uint256 i = 0; i < 25; i++) pt1W[i] = wLaneOutAll[i];

        bool hasPt2 = false;
        uint256[6] memory pt2Z;
        uint256[16] memory pt2Inst;
        uint256[25] memory pt2W;

        for (uint256 idx = 0; idx < ROUNDS_PER_SEG; idx++) {
            uint256 rndInSeg = ROUNDS_PER_SEG - 1 - idx;

            // 1. chi + iota
            uint256[6] memory rChiZ;
            uint256[16] memory rChiInst;
            {
                uint256 ptrZ;
                uint256 ptrI;
                assembly ("memory-safe") { ptrZ := rChiZ ptrI := rChiInst }
                (target, state, off) = P128Field.verifySumcheckBatchPtr(state, proof, off, 5, 6, target, ptrZ);
                (target, state, off) = P128Field.verifySumcheckBatchPtr(state, proof, off, 4, PERM_VARS, target, ptrI);
                (target, state, off) =
                    P128Field.verifySumcheckBatchPtr(state, proof, off, 5, SEG_VARS, target, ptrI + PERM_VARS * 32);
            }
            uint256 vBpiOff;
            (vBpiOff, state, off) = P128Field.readAndAbsorbP128(state, proof, off, 25);

            {
                uint256 e1 = _eqZInst(pt1Z, pt1Inst, rChiZ, rChiInst);
                uint256 e2 = hasPt2 ? _eqZInst(pt2Z, pt2Inst, rChiZ, rChiInst) : 0;
                uint256 sRc = evalSRc(rChiInst, rChiZ, rndInSeg);
                uint256 expected;
                assembly ("memory-safe") {
                    let cd := add(proof.offset, vBpiOff)
                    let pBuf := mload(0x40)
                    for { let i := 0 } lt(i, 25) { i := add(i, 1) } {
                        mstore(add(pBuf, shl(5, i)), shr(128, calldataload(add(cd, shl(4, i)))))
                    }
                    for { let y := 0 } lt(y, 5) { y := add(y, 1) } {
                        let row := mul(y, 5)
                        for { let x := 0 } lt(x, 5) { x := add(x, 1) } {
                            let l := add(row, x)
                            let x1 := add(x, 1) if eq(x1, 5) { x1 := 0 }
                            let x2 := add(x1, 1) if eq(x2, 5) { x2 := 0 }
                            let a := mload(add(pBuf, shl(5, l)))
                            let b := mload(add(pBuf, shl(5, add(row, x1))))
                            let c := mload(add(pBuf, shl(5, add(row, x2))))
                            let inner := add(add(1, sub(P128, b)), add(c, mulmod(b, c, P128)))
                            let chi := mulmod(mulmod(a, inner, P128), INV2, P128)
                            if iszero(l) { chi := mulmod(chi, sRc, P128) }
                            let lOff := shl(5, l)
                            let wComb := mulmod(e1, mload(add(pt1W, lOff)), P128)
                            if hasPt2 { wComb := add(wComb, mulmod(e2, mload(add(pt2W, lOff)), P128)) }
                            expected := add(expected, mulmod(wComb, chi, P128))
                        }
                    }
                    expected := mod(expected, P128)
                }
                if (target != expected) revert P128Field.InvalidProof();
            }

            // 2. theta_apply
            uint256 alphaRoot;
            (alphaRoot, state) = P128Field.squeezeScalar(state);
            uint256[25] memory alphaTheta;
            assembly ("memory-safe") {
                let alphaPow := mload(0x40)
                let cur := 1
                let t := 0
                let cd := add(proof.offset, vBpiOff)
                for { let l := 0 } lt(l, 25) { l := add(l, 1) } {
                    mstore(add(alphaPow, shl(5, l)), cur)
                    t := add(t, mulmod(cur, shr(128, calldataload(add(cd, shl(4, l)))), P128))
                    cur := mulmod(cur, alphaRoot, P128)
                }
                target := mod(t, P128)
                let piP := PI_PACKED
                for { let src := 0 } lt(src, 25) { src := add(src, 1) } {
                    let dst := and(shr(mul(src, 5), piP), 31)
                    mstore(add(alphaTheta, shl(5, src)), mload(add(alphaPow, shl(5, dst))))
                }
            }

            uint256[6] memory rApZ;
            uint256[16] memory rApInst;
            {
                uint256 ptrZ;
                uint256 ptrI;
                assembly ("memory-safe") { ptrZ := rApZ ptrI := rApInst }
                (target, state, off) = P128Field.verifySumcheckBatchPtr(state, proof, off, 4, 6, target, ptrZ);
                (target, state, off) = P128Field.verifySumcheckBatchPtr(state, proof, off, 4, INST_VARS, target, ptrI);
            }
            uint256 vAApOff;
            uint256 vCOff;
            uint256 vCrotOff;
            (vAApOff, state, off) = P128Field.readAndAbsorbP128(state, proof, off, 25);
            (vCOff, state, off) = P128Field.readAndAbsorbP128(state, proof, off, 5);
            (vCrotOff, state, off) = P128Field.readAndAbsorbP128(state, proof, off, 5);

            {
                uint256 eInst = _eqInst(rChiInst, rApInst);
                uint256 rhoPacked = RHO_PACKED;
                uint256 expectedAp;
                assembly ("memory-safe") {
                    let sArr := mload(0x40) // 6 same, 6 t01, 6 t10, 6 vC(+wrap), 6 vCrot(+wrap)
                    let t01Arr := add(sArr, 192)
                    let t10Arr := add(sArr, 384)
                    let cArr := add(sArr, 576)
                    let crArr := add(sArr, 864)
                    for { let b := 0 } lt(b, 6) { b := add(b, 1) } {
                        let bOff := shl(5, b)
                        let zi := mload(add(rApZ, bOff))
                        let zo := mload(add(rChiZ, bOff))
                        let zi0 := sub(add(P128, 1), zi)
                        let zo0 := sub(add(P128, 1), zo)
                        mstore(add(sArr, bOff), add(mulmod(zi0, zo0, P128), mulmod(zi, zo, P128)))
                        mstore(add(t01Arr, bOff), mulmod(zi0, zo, P128))
                        mstore(add(t10Arr, bOff), mulmod(zi, zo0, P128))
                    }
                    let cdC := add(proof.offset, vCOff)
                    let cdCr := add(proof.offset, vCrotOff)
                    for { let x := 0 } lt(x, 5) { x := add(x, 1) } {
                        mstore(add(cArr, shl(5, x)), shr(128, calldataload(add(cdC, shl(4, x)))))
                        mstore(add(crArr, shl(5, x)), shr(128, calldataload(add(cdCr, shl(4, x)))))
                    }
                    // duplicate wrap-around: c[lx+4] = (cArr+128)[lx], cr[lx+1] = (crArr+32)[lx]
                    for { let x := 0 } lt(x, 4) { x := add(x, 1) } {
                        mstore(add(cArr, shl(5, add(5, x))), mload(add(cArr, shl(5, x))))
                    }
                    mstore(add(crArr, 160), mload(crArr))
                    let cM1 := add(cArr, 128)
                    let crP1 := add(crArr, 32)
                    let cdAp := add(proof.offset, vAApOff)
                    for { let y := 0 } lt(y, 5) { y := add(y, 1) } {
                        let y5 := mul(y, 5)
                        for { let lx := 0 } lt(lx, 5) { lx := add(lx, 1) } {
                            let src := add(y5, lx)
                            let sh := and(shr(mul(src, 6), rhoPacked), 63)
                            let dp0 := 1
                            let dp1 := 0
                            for { let b := 0 } lt(b, 6) { b := add(b, 1) } {
                                let bOff := shl(5, b)
                                let same := mload(add(sArr, bOff))
                                let t01 := mload(add(t01Arr, bOff))
                                let t10 := mload(add(t10Arr, bOff))
                                switch and(shr(b, sh), 1)
                                case 0 {
                                    let n0 := add(mulmod(dp0, same, P128), mulmod(dp1, t01, P128))
                                    dp1 := mulmod(dp1, t10, P128)
                                    dp0 := mod(n0, P128)
                                }
                                default {
                                    let n0 := mulmod(dp0, t01, P128)
                                    dp1 := mod(add(mulmod(dp0, t10, P128), mulmod(dp1, same, P128)), P128)
                                    dp0 := n0
                                }
                            }
                            let eZ := add(dp0, dp1)
                            let lxOff := shl(5, lx)
                            let t := mulmod(mload(add(alphaTheta, shl(5, src))), eZ, P128)
                            t := mulmod(t, shr(128, calldataload(add(cdAp, shl(4, src)))), P128)
                            t := mulmod(t, mulmod(mload(add(cM1, lxOff)), mload(add(crP1, lxOff)), P128), P128)
                            expectedAp := add(expectedAp, t)
                        }
                    }
                    expectedAp := mulmod(eInst, expectedAp, P128)
                }
                if (target != expectedAp) revert P128Field.InvalidProof();
            }

            // 3. theta_C
            uint256[] memory gammaC;
            (gammaC, state) = P128Field.squeezePowers(state, 10);
            assembly ("memory-safe") {
                let cdC := add(proof.offset, vCOff)
                let cdCr := add(proof.offset, vCrotOff)
                let pG := add(gammaC, 0x20)
                let t := 0
                for { let x := 0 } lt(x, 5) { x := add(x, 1) } {
                    let xOff := shl(5, x)
                    let c0 := shr(128, calldataload(add(cdC, shl(4, x))))
                    let c1 := shr(128, calldataload(add(cdCr, shl(4, x))))
                    t := add(t, add(mulmod(mload(add(pG, xOff)), c0, P128), mulmod(mload(add(pG, add(160, xOff))), c1, P128)))
                }
                target := mod(t, P128)
            }
            uint256[6] memory rCZ;
            uint256[16] memory rCInst;
            {
                uint256 ptrZ;
                uint256 ptrI;
                assembly ("memory-safe") { ptrZ := rCZ ptrI := rCInst }
                (target, state, off) = P128Field.verifySumcheckBatchPtr(state, proof, off, 6, 6, target, ptrZ);
                (target, state, off) = P128Field.verifySumcheckBatchPtr(state, proof, off, 6, INST_VARS, target, ptrI);
            }
            uint256 vACOff;
            (vACOff, state, off) = P128Field.readAndAbsorbP128(state, proof, off, 25);

            {
                uint256 eInst = _eqInst(rApInst, rCInst);
                uint256 eZ0 = _eqZ(rApZ, rCZ);
                uint256 eZ1 = eqRot64(rApZ, rCZ, 1);
                uint256 expectedC;
                assembly ("memory-safe") {
                    let cdAc := add(proof.offset, vACOff)
                    let pG := add(gammaC, 0x20)
                    for { let x := 0 } lt(x, 5) { x := add(x, 1) } {
                        let prod := 1
                        for { let y := 0 } lt(y, 5) { y := add(y, 1) } {
                            let idxAc := add(mul(5, y), x)
                            prod := mulmod(prod, shr(128, calldataload(add(cdAc, shl(4, idxAc)))), P128)
                        }
                        let gx := mload(add(pG, shl(5, x)))
                        let g5x := mload(add(pG, shl(5, add(5, x))))
                        let w := add(mulmod(gx, eZ0, P128), mulmod(g5x, eZ1, P128))
                        expectedC := add(expectedC, mulmod(w, prod, P128))
                    }
                    expectedC := mulmod(eInst, expectedC, P128)
                }
                if (target != expectedC) revert P128Field.InvalidProof();
            }

            uint256 etaRoot;
            (etaRoot, state) = P128Field.squeezeScalar(state);
            assembly ("memory-safe") {
                let cur := 1
                let cdAp := add(proof.offset, vAApOff)
                let cdAc := add(proof.offset, vACOff)
                for { let l := 0 } lt(l, 25) { l := add(l, 1) } {
                    mstore(add(pt1W, shl(5, l)), cur)
                    cur := mulmod(cur, etaRoot, P128)
                }
                let t := 0
                for { let l := 0 } lt(l, 25) { l := add(l, 1) } {
                    mstore(add(pt2W, shl(5, l)), cur)
                    let offL := shl(4, l)
                    t := add(t, add(
                        mulmod(mload(add(pt1W, shl(5, l))), shr(128, calldataload(add(cdAp, offL))), P128),
                        mulmod(cur, shr(128, calldataload(add(cdAc, offL))), P128)
                    ))
                    cur := mulmod(cur, etaRoot, P128)
                }
                target := mod(t, P128)
            }
            pt1Z = rApZ;
            pt1Inst = rApInst;
            pt2Z = rCZ;
            pt2Inst = rCInst;
            hasPt2 = true;
        }

        // Final merge sumcheck (degree 2)
        uint256[6] memory rInZ;
        uint256[16] memory rInInst;
        {
            uint256 ptrZ;
            uint256 ptrI;
            assembly ("memory-safe") { ptrZ := rInZ ptrI := rInInst }
            (target, state, off) = P128Field.verifySumcheckBatchPtr(state, proof, off, 2, 6, target, ptrZ);
            (target, state, off) = P128Field.verifySumcheckBatchPtr(state, proof, off, 2, INST_VARS, target, ptrI);
        }
        out.rZIn = rInZ;
        out.rInstIn = rInInst;
        uint256 vAInOff;
        (vAInOff, state, off) = P128Field.readAndAbsorbP128(state, proof, off, 25);

        {
            uint256 e1 = _eqZInst(pt1Z, pt1Inst, rInZ, rInInst);
            uint256 e2 = _eqZInst(pt2Z, pt2Inst, rInZ, rInInst);
            uint256 expectedM;
            assembly ("memory-safe") {
                let cd := add(proof.offset, vAInOff)
                for { let l := 0 } lt(l, 25) { l := add(l, 1) } {
                    let lOff := shl(5, l)
                    let w := add(mulmod(e1, mload(add(pt1W, lOff)), P128), mulmod(e2, mload(add(pt2W, lOff)), P128))
                    expectedM := add(expectedM, mulmod(w, shr(128, calldataload(add(cd, shl(4, l)))), P128))
                }
                expectedM := mod(expectedM, P128)
            }
            if (target != expectedM) revert P128Field.InvalidProof();
        }

        {
            uint256[] memory rl;
            (rl, state) = P128Field.squeezeScalars(state, 5);
            for (uint256 i = 0; i < 5; i++) out.rLaneIn[i] = rl[i];
            uint256[] memory wLaneIn = P128Field.evalEqLsb(rl, 1);
            uint256 claim;
            assembly ("memory-safe") {
                let pW := add(wLaneIn, 0x20)
                let cd := add(proof.offset, vAInOff)
                let uIn := 0
                let wSumIn := 0
                for { let l := 0 } lt(l, 25) { l := add(l, 1) } {
                    let wl := mload(add(pW, shl(5, l)))
                    uIn := add(uIn, mulmod(wl, shr(128, calldataload(add(cd, shl(4, l)))), P128))
                    wSumIn := add(wSumIn, wl)
                }
                uIn := mod(uIn, P128)
                claim := mulmod(add(wSumIn, sub(P128, uIn)), INV2, P128)
            }
            out.bInClaim = claim;
        }

        nextState = state;
        nextOff = off;
    }

    function _eqZ(uint256[6] memory a, uint256[6] memory b) private pure returns (uint256 acc) {
        acc = 1;
        assembly ("memory-safe") {
            for { let i := 0 } lt(i, 6) { i := add(i, 1) } {
                let iOff := shl(5, i)
                let ai := mload(add(a, iOff))
                let bi := mload(add(b, iOff))
                let omA := sub(add(P128, 1), ai)
                let twoAm1 := add(shl(1, ai), sub(P128, 1))
                acc := mulmod(acc, add(omA, mulmod(bi, twoAm1, P128)), P128)
            }
        }
    }

    function _eqInst(uint256[16] memory a, uint256[16] memory b) private pure returns (uint256 acc) {
        acc = 1;
        assembly ("memory-safe") {
            for { let i := 0 } lt(i, INST_VARS) { i := add(i, 1) } {
                let iOff := shl(5, i)
                let ai := mload(add(a, iOff))
                let bi := mload(add(b, iOff))
                let omA := sub(add(P128, 1), ai)
                let twoAm1 := add(shl(1, ai), sub(P128, 1))
                acc := mulmod(acc, add(omA, mulmod(bi, twoAm1, P128)), P128)
            }
        }
    }

    function _eqZInst(
        uint256[6] memory za,
        uint256[16] memory ia,
        uint256[6] memory zb,
        uint256[16] memory ib
    ) private pure returns (uint256) {
        return P128Field.mul(_eqZ(za, zb), _eqInst(ia, ib));
    }
}
