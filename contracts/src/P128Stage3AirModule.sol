// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

import {P128Field} from "./P128Field.sol";

/// @title P128Stage3AirModule — Pure-Yul TableSumcheck + EvalSumcheck Verifier for Stage 3 (`k = 23`)
/// @notice Verifies in a single staticcall:
///         1) `TableSumcheck` (`17` rounds, degree `4`, `1,088 B` + `25` `table_col_evals` = `400 B`)
///         2) `EvalSumcheck` (`23` rounds, degree `2`, `736 B` + `3` `eval_claims` = `48 B`)
///         with all 4 Stage 3 tables, 14 public-input gates, 2 Keccak-GKR `P_AUX` 16-var inner products,
///         and all LogUp-GKR (`depth = 23`) leaf terms.
///         Zero Poseidon, zero elliptic curves, zero pairings, zero precompiles 0x05..0x08.
contract P128Stage3AirModule {
    uint256 internal constant P128 = 0xfffffffffffffffffffffff700000001;
    uint256 internal constant MASK64 = 0xffffffffffffffff;
    uint256 internal constant MASK128 = 0xffffffffffffffffffffffffffffffff;
    uint256 internal constant INV2 = 0x7ffffffffffffffffffffffb80000001;

    uint256 internal constant AIR_SLICE_BYTES = 2272; // 1088 + 400 + 736 + 48

    uint256 internal constant SEP_KECCAK_U16 = 1;
    uint256 internal constant SEP_KECCAK_IO = 2;
    uint256 internal constant SEP_WIRE = 3;

    uint256 internal constant WIRE_GATE_BASE = 1;
    uint256 internal constant WIRE_SIMPLE_BASE = 131073;
    uint256 internal constant WIRE_KEC_BASE = 400000;

    // Context offsets
    uint256 private constant OFF_WFIXED = 0x000;
    uint256 private constant OFF_WMAIN = 0x020;
    uint256 private constant OFF_WAUX = 0x040;
    uint256 private constant OFF_CONST = 0x060;
    uint256 private constant OFF_REVAL = 0x080;       // 23 words
    uint256 private constant OFF_OM_REVAL = 0x360;    // 23 words
    uint256 private constant OFF_RLOGUP = 0x640;      // 23 words
    uint256 private constant OFF_OM_RLOGUP = 0x920;   // 23 words
    uint256 private constant OFF_RTABLE = 0xc00;      // 17 words
    uint256 private constant OFF_RAIR = 0xe20;        // 17 words
    uint256 private constant OFF_EQ_MTOP6 = 0x1040;   // 64 words
    uint256 private constant OFF_EQ_M15_MID = 0x1840; // 4 words
    uint256 private constant OFF_EQ_FTOP4 = 0x18c0;   // 16 words
    uint256 private constant OFF_EQ_LTOP6 = 0x1ac0;   // 64 words
    uint256 private constant OFF_EQ_L15_MID = 0x22c0; // 4 words
    uint256 private constant OFF_EQ_L5 = 0x2340;      // 32 words
    uint256 private constant OFF_EQ_PUB4 = 0x2740;    // 16 words
    uint256 private constant OFF_PAD0_F = 0x2940;
    uint256 private constant OFF_PAD0_A = 0x2960;
    uint256 private constant OFF_E_TAB17 = 0x2980;
    uint256 private constant OFF_E_LOG17 = 0x29a0;
    uint256 private constant OFF_E_LOG16 = 0x29c0;
    uint256 private constant OFF_E_LOG15 = 0x29e0;
    uint256 private constant OFF_WOUT_LZ = 0x2a00;    // 100 words
    uint256 private constant OFF_WIN_LZ = 0x3680;     // 100 words
    uint256 private constant OFF_WOUT_SEG = 0x4300;   // 12 words
    uint256 private constant OFF_WIN_SEG = 0x4480;    // 12 words
    uint256 private constant OFF_CNUM_ACC = 0x4600;   // 42 words
    uint256 private constant OFF_CLAIMS = 0x4b40;     // 3 words
    uint256 private constant OFF_GAMMA_EVAL = 0x4ba0;
    uint256 private constant OFF_WBOUT = 0x4bc0;
    uint256 private constant OFF_WBIN = 0x4be0;
    uint256 private constant OFF_WNUM = 0x4c00;
    uint256 private constant OFF_WDEN = 0x4c20;
    uint256 private constant OFF_IDX16 = 0x4c40;
    uint256 private constant OFF_IDX17 = 0x4c60;
    uint256 private constant CTX_BYTES = 0x4c80;

    /// @dev `inp` layout (89 words):
    ///      [0:state, 1:s2RootFixed, 2:s1Vk, 3:pubIn0, 4:pubIn1,
    ///       5:gamma, 6:beta, 7:alphaKec,
    ///       8..14:rZOut(6), 14..30:rInstOut(16), 30..35:rLaneOut(5), 35:bOutClaim,
    ///       36..42:rZIn(6), 42..58:rInstIn(16), 58..63:rLaneIn(5), 63:bInClaim,
    ///       64..87:rLogUp(23), 87:numClaim, 88:denClaim]
    function verifyAir(uint256[89] calldata inp, bytes calldata airSlice)
        external
        pure
        returns (bytes32 nextState, uint256[23] memory rEval, uint256[3] memory evalClaims)
    {
        if (airSlice.length != AIR_SLICE_BYTES) revert P128Field.InvalidProof();

        uint256 ctx;
        assembly ("memory-safe") {
            ctx := mload(0x40)
            mstore(0x40, add(ctx, CTX_BYTES))
            calldatacopy(ctx, calldatasize(), 0x80)
        }

        bytes32 state = bytes32(inp[0]);
        uint256 off;

        // 1. TableSumcheck (17 rounds, degree 4, 25 table_col_evals)
        {
            uint256 alphaAir;
            (alphaAir, state) = P128Field.squeezeScalar(state);
            assembly ("memory-safe") {
                let dst := add(ctx, OFF_RAIR)
                for { let i := 0 } lt(i, 17) { i := add(i, 1) } {
                    mstore(0x00, state)
                    state := keccak256(0x00, 0x20)
                    mstore(add(dst, shl(5, i)), mod(state, P128))
                }
            }

            uint256 tableTarget;
            (tableTarget, state, off) = P128Field.verifySumcheckBatchPtr(state, airSlice, 0, 4, 17, 0, ctx + OFF_RTABLE);

            uint256 colOff;
            (colOff, state, off) = P128Field.readAndAbsorbP128(state, airSlice, off, 25);

            bool okTable;
            assembly ("memory-safe") {
                // eq(r_air_sc, r_table_sc)
                let eqAcc := 1
                let pA := add(ctx, OFF_RAIR)
                let pT := add(ctx, OFF_RTABLE)
                for { let i := 0 } lt(i, 17) { i := add(i, 1) } {
                    let iOff := shl(5, i)
                    let ai := mload(add(pA, iOff))
                    let ti := mload(add(pT, iOff))
                    let omA := sub(add(P128, 1), ai)
                    let twoAm1 := add(shl(1, ai), sub(P128, 1))
                    eqAcc := mulmod(eqAcc, add(omA, mulmod(ti, twoAm1, P128)), P128)
                }

                // is_last_grp = eq_const_lsb(r_table[0..5], 8) + eq_const_lsb(r_table[0..5], 17)
                // 8 = 0b01000, 17 = 0b10001
                let eq8 := 1
                let eq17 := 1
                for { let b := 0 } lt(b, 5) { b := add(b, 1) } {
                    let rb := mload(add(pT, shl(5, b)))
                    let om := sub(add(P128, 1), rb)
                    switch and(shr(b, 8), 1)
                    case 0 { eq8 := mulmod(eq8, om, P128) }
                    default { eq8 := mulmod(eq8, rb, P128) }
                    switch and(shr(b, 17), 1)
                    case 0 { eq17 := mulmod(eq17, om, P128) }
                    default { eq17 := mulmod(eq17, rb, P128) }
                }
                let isLastGrp := addmod(eq8, eq17, P128)

                // Unpack 25 table_col_evals into scratch memory
                let cd := add(airSlice.offset, colOff)
                let cBuf := add(ctx, OFF_CNUM_ACC)
                for { let i := 0 } lt(i, 25) { i := add(i, 1) } {
                    mstore(add(cBuf, shl(5, i)), shr(128, calldataload(add(cd, shl(4, i)))))
                }

                let accAir := 0
                let aPow := 1
                for { let j := 0 } lt(j, 8) { j := add(j, 1) } {
                    let mj := mload(add(cBuf, shl(5, add(4, j))))
                    accAir := add(accAir, mulmod(aPow, mulmod(isLastGrp, mj, P128), P128))
                    aPow := mulmod(aPow, alphaAir, P128)
                }
                let fFz := mload(add(cBuf, 384)) // c[12]
                for { let j := 0 } lt(j, 12) { j := add(j, 1) } {
                    let mj := mload(add(cBuf, shl(5, j)))
                    accAir := add(accAir, mulmod(aPow, mulmod(fFz, mj, P128), P128))
                    aPow := mulmod(aPow, alphaAir, P128)
                }

                // T_P128_GATES: c[13..15]=[a,b,c], c[16..20]=[qm,ql,qr,qc,qout]
                {
                    let ga := mload(add(cBuf, 416))
                    let gb := mload(add(cBuf, 448))
                    let gc := mload(add(cBuf, 480))
                    let g := add(
                        mulmod(mload(add(cBuf, 512)), mulmod(ga, gb, P128), P128),
                        add(
                            mulmod(mload(add(cBuf, 544)), ga, P128),
                            add(mulmod(mload(add(cBuf, 576)), gb, P128), mload(add(cBuf, 608)))
                        )
                    )
                    g := add(g, sub(P128, mulmod(mload(add(cBuf, 640)), gc, P128)))
                    accAir := add(accAir, mulmod(aPow, mod(g, P128), P128))
                    aPow := mulmod(aPow, alphaAir, P128)
                }

                // T_SIMPLE_GATES: c[21..23]=[a,b,c], c[24]=f_is_add
                {
                    let sa := mload(add(cBuf, 672))
                    let sb := mload(add(cBuf, 704))
                    let sc := mload(add(cBuf, 736))
                    let fAdd := mload(add(cBuf, 768))
                    let mulC := add(mulmod(sa, sb, P128), sub(P128, sc))
                    let addC := add(add(sa, sb), sub(P128, sc))
                    let g := add(mulmod(sub(add(P128, 1), fAdd), mod(mulC, P128), P128), mulmod(fAdd, mod(addC, P128), P128))
                    accAir := add(accAir, mulmod(aPow, mod(g, P128), P128))
                }

                okTable := eq(tableTarget, mulmod(eqAcc, mod(accAir, P128), P128))
            }
            if (!okTable) revert P128Field.InvalidProof();
        }

        // 2. EvalSumcheck target + challenge squeezing
        uint256 evalTarget;
        {
            uint256 gammaEval;
            (gammaEval, state) = P128Field.squeezeScalar(state);
            assembly ("memory-safe") {
                mstore(add(ctx, OFF_GAMMA_EVAL), gammaEval)
                let gPow := 1
                let accT := 0
                let cBuf := add(ctx, OFF_CNUM_ACC)
                for { let i := 0 } lt(i, 25) { i := add(i, 1) } {
                    accT := add(accT, mulmod(gPow, mload(add(cBuf, shl(5, i))), P128))
                    gPow := mulmod(gPow, gammaEval, P128)
                }
                // Skip 14 pub gates
                for { let i := 0 } lt(i, 14) { i := add(i, 1) } {
                    gPow := mulmod(gPow, gammaEval, P128)
                }
                let wBout := gPow
                accT := add(accT, mulmod(wBout, calldataload(add(inp, 0x460)), P128))
                let wBin := mulmod(wBout, gammaEval, P128)
                accT := add(accT, mulmod(wBin, calldataload(add(inp, 0x7e0)), P128))
                let wNum := mulmod(wBin, gammaEval, P128)
                accT := add(accT, mulmod(wNum, calldataload(add(inp, 0xae0)), P128))
                let wDen := mulmod(wNum, gammaEval, P128)
                accT := add(accT, mulmod(wDen, calldataload(add(inp, 0xb00)), P128))
                evalTarget := mod(accT, P128)
                mstore(add(ctx, OFF_WBOUT), wBout)
                mstore(add(ctx, OFF_WBIN), wBin)
                mstore(add(ctx, OFF_WNUM), wNum)
                mstore(add(ctx, OFF_WDEN), wDen)
            }
        }

        uint256 evalScOff = off;
        (state, off) = _squeezeEvalChallengesPtr(state, airSlice, off, ctx + OFF_REVAL);

        {
            uint256 claimsOff;
            (claimsOff, state, off) = P128Field.readAndAbsorbP128(state, airSlice, off, 3);
            if (off != AIR_SLICE_BYTES) revert P128Field.InvalidProof();
            assembly ("memory-safe") {
                let cd := add(airSlice.offset, claimsOff)
                let w0 := calldataload(cd)
                let w1 := calldataload(add(cd, 32))
                let dst := add(ctx, OFF_CLAIMS)
                mstore(dst, shr(128, w0))
                mstore(add(dst, 32), and(w0, MASK128))
                mstore(add(dst, 64), shr(128, w1))
            }
        }

        // 3. Init eq-tables & accumulate all Stage 3 EvalSumcheck terms
        _initEqTables(ctx, inp);
        _accStage3Terms(ctx, inp);

        // 4. Verify 23-round degree-2 EvalSumcheck steps & final check
        uint256 finalTarget;
        assembly ("memory-safe") {
            let cSum := mod(mload(add(ctx, OFF_CONST)), P128)
            finalTarget := addmod(evalTarget, sub(P128, cSum), P128)
        }
        finalTarget = _verifyEvalStepsPtr(airSlice, evalScOff, ctx + OFF_REVAL, finalTarget);

        bool okEval;
        assembly ("memory-safe") {
            let wF := mod(mload(add(ctx, OFF_WFIXED)), P128)
            let wM := mod(mload(add(ctx, OFF_WMAIN)), P128)
            let wA := mod(mload(add(ctx, OFF_WAUX)), P128)
            let cl := add(ctx, OFF_CLAIMS)
            let expected := add(
                mulmod(wF, mload(cl), P128),
                add(mulmod(wM, mload(add(cl, 32)), P128), mulmod(wA, mload(add(cl, 64)), P128))
            )
            okEval := eq(finalTarget, mod(expected, P128))

            // Copy rEval[23] and evalClaims[3] to return buffers
            let srcR := add(ctx, OFF_REVAL)
            for { let i := 0 } lt(i, 23) { i := add(i, 1) } {
                let iOff := shl(5, i)
                mstore(add(rEval, iOff), mload(add(srcR, iOff)))
            }
            mstore(evalClaims, mload(cl))
            mstore(add(evalClaims, 32), mload(add(cl, 32)))
            mstore(add(evalClaims, 64), mload(add(cl, 64)))
        }
        if (!okEval) revert P128Field.InvalidProof();
        nextState = state;
    }

    function _squeezeEvalChallengesPtr(bytes32 state, bytes calldata slice, uint256 off, uint256 dst)
        private
        pure
        returns (bytes32 nextState, uint256 nextOff)
    {
        nextOff = off + 736;
        bool badScalar;
        assembly ("memory-safe") {
            let buf := mload(0x40)
            let cd := add(slice.offset, off)
            for { let r := 0 } lt(r, 23) { r := add(r, 1) } {
                let w := calldataload(cd)
                let c0 := shr(128, w)
                let c1 := and(w, MASK128)
                if iszero(and(lt(c0, P128), lt(c1, P128))) {
                    badScalar := 1
                    break
                }
                mstore(buf, state)
                mstore(add(buf, 0x20), w)
                mstore(0x00, keccak256(buf, 64))
                state := keccak256(0x00, 0x20)
                mstore(add(dst, shl(5, r)), mod(state, P128))
                cd := add(cd, 32)
            }
            nextState := state
        }
        if (badScalar) revert P128Field.InvalidFieldElement();
    }

    function _verifyEvalStepsPtr(bytes calldata slice, uint256 off, uint256 rp, uint256 target)
        private
        pure
        returns (uint256 nextTarget)
    {
        assembly ("memory-safe") {
            let cd := add(slice.offset, off)
            for { let rnd := 0 } lt(rnd, 23) { rnd := add(rnd, 1) } {
                let w := calldataload(cd)
                cd := add(cd, 32)
                let y0 := shr(128, w)
                let y2 := and(w, MASK128)
                let y1 := add(target, sub(P128, y0))
                let twoY1 := shl(1, y1)
                let a2 := mulmod(add(add(y0, y2), sub(P128, mod(twoY1, P128))), INV2, P128)
                let a1 := add(add(y1, sub(P128, y0)), sub(P128, a2))
                let r := mload(add(rp, shl(5, rnd)))
                target := mod(add(y0, mulmod(r, add(a1, mulmod(r, a2, P128)), P128)), P128)
            }
            nextTarget := target
        }
    }

    function _initEqTables(uint256 ctx, uint256[89] calldata inp) private pure {
        assembly ("memory-safe") {
            function buildEq(rPtr, omPtr, startBit, count, dst) {
                mstore(dst, 1)
                for { let b := 0 } lt(b, count) { b := add(b, 1) } {
                    let bOff := shl(5, add(startBit, b))
                    let rb := mload(add(rPtr, bOff))
                    let om := mload(add(omPtr, bOff))
                    let stepBytes := shl(5, shl(b, 1))
                    let p0 := dst
                    let p1 := add(dst, stepBytes)
                    let end0 := p1
                    for { } lt(p0, end0) { p0 := add(p0, 32) p1 := add(p1, 32) } {
                        let v := mload(p0)
                        mstore(p0, mulmod(v, om, P128))
                        mstore(p1, mulmod(v, rb, P128))
                    }
                }
            }
            function eqRange(aPtr, bPtr, len) -> acc {
                acc := 1
                for { let i := 0 } lt(i, len) { i := add(i, 1) } {
                    let iOff := shl(5, i)
                    let ai := mload(add(aPtr, iOff))
                    let bi := mload(add(bPtr, iOff))
                    let omA := sub(add(P128, 1), ai)
                    let twoAm1 := add(shl(1, ai), sub(P128, 1))
                    acc := mulmod(acc, add(omA, mulmod(bi, twoAm1, P128)), P128)
                }
            }

            let rEp := add(ctx, OFF_REVAL)
            let omREp := add(ctx, OFF_OM_REVAL)
            let rLp := add(ctx, OFF_RLOGUP)
            let omRLp := add(ctx, OFF_OM_RLOGUP)
            let cdRL := add(inp, 0x800)

            for { let i := 0 } lt(i, 23) { i := add(i, 1) } {
                let iOff := shl(5, i)
                let rv := mload(add(rEp, iOff))
                mstore(add(omREp, iOff), sub(add(P128, 1), rv))
                let rl := calldataload(add(cdRL, iOff))
                mstore(add(rLp, iOff), rl)
                mstore(add(omRLp, iOff), sub(add(P128, 1), rl))
            }

            // pad0F = (1 - rEval[21])*(1 - rEval[22]), pad0A = prod_{17..22}(1 - rEval[b])
            let pad0F := mulmod(mload(add(omREp, 672)), mload(add(omREp, 704)), P128)
            mstore(add(ctx, OFF_PAD0_F), pad0F)
            let pad0A := pad0F
            for { let b := 17 } lt(b, 21) { b := add(b, 1) } {
                pad0A := mulmod(pad0A, mload(add(omREp, shl(5, b))), P128)
            }
            mstore(add(ctx, OFF_PAD0_A), pad0A)

            buildEq(rEp, omREp, 17, 6, add(ctx, OFF_EQ_MTOP6))
            buildEq(rEp, omREp, 15, 2, add(ctx, OFF_EQ_M15_MID))
            buildEq(rEp, omREp, 17, 4, add(ctx, OFF_EQ_FTOP4))
            buildEq(rEp, omREp, 0, 4, add(ctx, OFF_EQ_PUB4))

            buildEq(rLp, omRLp, 17, 6, add(ctx, OFF_EQ_LTOP6))
            buildEq(rLp, omRLp, 15, 2, add(ctx, OFF_EQ_L15_MID))
            buildEq(rLp, omRLp, 0, 5, add(ctx, OFF_EQ_L5))

            mstore(add(ctx, OFF_E_TAB17), eqRange(add(ctx, OFF_RTABLE), rEp, 17))
            let eL15 := eqRange(rLp, rEp, 15)
            mstore(add(ctx, OFF_E_LOG15), eL15)
            // Extend 15 -> 16 -> 17
            for { let i := 15 } lt(i, 17) { i := add(i, 1) } {
                let iOff := shl(5, i)
                let ai := mload(add(rLp, iOff))
                let bi := mload(add(rEp, iOff))
                let omA := sub(add(P128, 1), ai)
                let twoAm1 := add(shl(1, ai), sub(P128, 1))
                eL15 := mulmod(eL15, add(omA, mulmod(bi, twoAm1, P128)), P128)
                if eq(i, 15) { mstore(add(ctx, OFF_E_LOG16), eL15) }
                if eq(i, 16) { mstore(add(ctx, OFF_E_LOG17), eL15) }
            }
        }
    }

    function _accStage3Terms(uint256 ctx, uint256[89] calldata inp) private pure {
        assembly ("memory-safe") {
            function bswap64(x) -> r {
                x := and(x, MASK64)
                x := or(shl(8, and(x, 0x00ff00ff00ff00ff)), and(shr(8, x), 0x00ff00ff00ff00ff))
                x := or(shl(16, and(x, 0x0000ffff0000ffff)), and(shr(16, x), 0x0000ffff0000ffff))
                r := or(shl(32, and(x, 0xffffffff)), shr(32, x))
            }
            function buildSmallEq(cdSrc, len, dst) {
                mstore(dst, 1)
                for { let b := 0 } lt(b, len) { b := add(b, 1) } {
                    let rb := calldataload(add(cdSrc, shl(5, b)))
                    let om := sub(add(P128, 1), rb)
                    let stepBytes := shl(5, shl(b, 1))
                    let p0 := dst
                    let p1 := add(dst, stepBytes)
                    let end0 := p1
                    for { } lt(p0, end0) { p0 := add(p0, 32) p1 := add(p1, 32) } {
                        let v := mload(p0)
                        mstore(p0, mulmod(v, om, P128))
                        mstore(p1, mulmod(v, rb, P128))
                    }
                }
            }

            let wMain := 0
            let wFixed := 0
            let wAux := 0
            let constSum := 0

            let gammaEval := mload(add(ctx, OFF_GAMMA_EVAL))
            let bp := 1
            let eTab17 := mload(add(ctx, OFF_E_TAB17))
            let pad0F := mload(add(ctx, OFF_PAD0_F))
            let pad0A := mload(add(ctx, OFF_PAD0_A))
            let eqM6 := add(ctx, OFF_EQ_MTOP6)
            let eqF4 := add(ctx, OFF_EQ_FTOP4)

            // 1. 25 table_col_evals
            {
                let fUnit := mulmod(eTab17, pad0F, P128)
                for { let c := 0 } lt(c, 12) { c := add(c, 1) } {
                    wMain := add(wMain, mulmod(bp, mulmod(eTab17, mload(add(eqM6, shl(5, c))), P128), P128))
                    bp := mulmod(bp, gammaEval, P128)
                }
                wFixed := add(wFixed, mulmod(bp, mulmod(fUnit, mload(add(eqF4, 32)), P128), P128)) // fixed col 1
                bp := mulmod(bp, gammaEval, P128)
                for { let c := 0 } lt(c, 3) { c := add(c, 1) } {
                    wMain := add(wMain, mulmod(bp, mulmod(eTab17, mload(add(eqM6, shl(5, add(42, c)))), P128), P128))
                    bp := mulmod(bp, gammaEval, P128)
                }
                for { let c := 0 } lt(c, 5) { c := add(c, 1) } {
                    wFixed := add(wFixed, mulmod(bp, mulmod(fUnit, mload(add(eqF4, shl(5, add(2, c)))), P128), P128))
                    bp := mulmod(bp, gammaEval, P128)
                }
                for { let c := 0 } lt(c, 3) { c := add(c, 1) } {
                    wMain := add(wMain, mulmod(bp, mulmod(eTab17, mload(add(eqM6, shl(5, add(45, c)))), P128), P128))
                    bp := mulmod(bp, gammaEval, P128)
                }
                wFixed := add(wFixed, mulmod(bp, mulmod(fUnit, mload(add(eqF4, 320)), P128), P128)) // fixed col 10
                bp := mulmod(bp, gammaEval, P128)
            }

            // 2. 14 public-input gates at main_gates_cols[2] + 0..13 (main col 44, tau=17, row 0..13)
            {
                let omREp := add(ctx, OFF_OM_REVAL)
                let pubBaseW := mload(add(eqM6, 1408)) // eqM6[44]
                for { let b := 4 } lt(b, 17) { b := add(b, 1) } {
                    pubBaseW := mulmod(pubBaseW, mload(add(omREp, shl(5, b))), P128)
                }
                let eqP4 := add(ctx, OFF_EQ_PUB4)
                let s2Vk := calldataload(add(inp, 0x020))
                let s1Vk := calldataload(add(inp, 0x040))
                let p0 := calldataload(add(inp, 0x060))
                let p1 := calldataload(add(inp, 0x080))
                let pubSum := 0
                for { let i := 0 } lt(i, 14) { i := add(i, 1) } {
                    pubSum := add(pubSum, mulmod(bp, mload(add(eqP4, shl(5, i))), P128))
                    let limb := 0
                    switch lt(i, 8)
                    case 1 {
                        switch lt(i, 4)
                        case 1 { limb := bswap64(shr(sub(192, shl(6, i)), s2Vk)) }
                        default { limb := bswap64(shr(sub(192, shl(6, sub(i, 4))), s1Vk)) }
                    }
                    default {
                        switch lt(i, 11)
                        case 1 { limb := and(shr(shl(6, sub(i, 8)), p0), MASK64) }
                        default { limb := and(shr(shl(6, sub(i, 11)), p1), MASK64) }
                    }
                    constSum := add(constSum, sub(P128, mulmod(bp, limb, P128)))
                    bp := mulmod(bp, gammaEval, P128)
                }
                wMain := add(wMain, mulmod(pubBaseW, mod(pubSum, P128), P128))
            }

            // 3. Keccak-GKR <-> P_AUX_S3 16-var inner products
            {
                let scr := mload(0x40)
                let rEp := add(ctx, OFF_REVAL)
                let omREp := add(ctx, OFF_OM_REVAL)
                let r16m := mload(add(rEp, 512))
                let o16m := mload(add(omREp, 512))
                for { let side := 0 } lt(side, 2) { side := add(side, 1) } {
                    let cdZ := add(inp, 0x100)
                    let wSide := mload(add(ctx, OFF_WBOUT))
                    let hi := o16m
                    if eq(side, 1) {
                        cdZ := add(inp, 0x480)
                        wSide := mload(add(ctx, OFF_WBIN))
                        hi := r16m
                    }
                    buildSmallEq(cdZ, 4, scr)
                    let v := 0
                    for { let b := 0 } lt(b, 16) { b := add(b, 1) } {
                        let bOff := shl(5, b)
                        v := add(v, mulmod(mload(add(rEp, bOff)), mload(add(scr, bOff)), P128))
                    }
                    wAux := add(wAux, mulmod(mulmod(wSide, mod(v, P128), P128), mulmod(hi, pad0A, P128), P128))
                }
            }

            // 4. LogUp-GKR terms
            let gamma := calldataload(add(inp, 0x0a0))
            let beta := calldataload(add(inp, 0x0c0))
            let alphaKec := calldataload(add(inp, 0x0e0))
            let wNum := mload(add(ctx, OFF_WNUM))
            let wDen := mload(add(ctx, OFF_WDEN))
            let eLog17 := mload(add(ctx, OFF_E_LOG17))
            let eLog16 := mload(add(ctx, OFF_E_LOG16))
            let eqL6 := add(ctx, OFF_EQ_LTOP6)

            let beta2 := mulmod(beta, beta, P128)
            let beta3 := mulmod(beta2, beta, P128)
            let beta4 := mulmod(beta2, beta2, P128)
            let beta5 := mulmod(beta4, beta, P128)
            let beta6 := mulmod(beta4, beta2, P128)

            let idx16 := 0
            {
                let rLp := add(ctx, OFF_RLOGUP)
                for { let b := 0 } lt(b, 16) { b := add(b, 1) } {
                    idx16 := add(idx16, shl(b, mload(add(rLp, shl(5, b)))))
                }
                idx16 := mod(idx16, P128)
                mstore(add(ctx, OFF_IDX16), idx16)
                let idx17 := add(idx16, shl(16, mload(add(rLp, 512))))
                mstore(add(ctx, OFF_IDX17), mod(idx17, P128))
            }

            // 4a. AuxKeccakU16 (tau = 16, block 50 first half: eqL6[50] * omRL[16])
            {
                let eqHi := mulmod(mload(add(eqL6, 1600)), mload(add(ctx, add(OFF_OM_RLOGUP, 512))), P128)
                let wn := mulmod(wNum, eqHi, P128)
                let wd := mulmod(wDen, eqHi, P128)
                let auxUnit := mulmod(eLog16, pad0A, P128)
                let o16 := mload(add(ctx, add(OFF_OM_REVAL, 512)))
                let r16 := mload(add(ctx, add(OFF_REVAL, 512)))
                wAux := add(wAux, mulmod(sub(P128, wn), mulmod(auxUnit, o16, P128), P128))
                wAux := add(wAux, mulmod(sub(P128, mulmod(wn, alphaKec, P128)), mulmod(auxUnit, r16, P128), P128))
                constSum := add(constSum, mulmod(wd, add(add(gamma, sub(P128, SEP_KECCAK_U16)), sub(P128, mulmod(beta, idx16, P128))), P128))
            }

            // 4b. T_KECCAK_S3 42 u16 chunks (blocks 0..41, tau = 17)
            {
                let scr := mload(0x40)
                let eqPermOut := 1
                let eqPermIn := 1
                let rLp5 := add(ctx, add(OFF_RLOGUP, 160))
                let cdIO := add(inp, 0x1c0) // rInstOut (16 words)
                let cdII := add(inp, 0x540) // rInstIn (16 words)
                for { let b := 0 } lt(b, 12) { b := add(b, 1) } {
                    let bOff := shl(5, b)
                    let rl := mload(add(rLp5, bOff))
                    let ro := calldataload(add(cdIO, bOff))
                    let ri := calldataload(add(cdII, bOff))
                    let omO := sub(add(P128, 1), ro)
                    let omI := sub(add(P128, 1), ri)
                    let omL := mload(add(ctx, add(OFF_OM_RLOGUP, add(160, bOff))))
                    eqPermOut := mulmod(eqPermOut, add(mulmod(ro, rl, P128), mulmod(omO, omL, P128)), P128)
                    eqPermIn := mulmod(eqPermIn, add(mulmod(ri, rl, P128), mulmod(omI, omL, P128)), P128)
                }

                // wOutSeg[0..11] and wInSeg[0..11]
                buildSmallEq(add(cdIO, 384), 4, scr)
                for { let s := 0 } lt(s, 12) { s := add(s, 1) } {
                    mstore(add(ctx, add(OFF_WOUT_SEG, shl(5, s))), mulmod(eqPermOut, mload(add(scr, shl(5, s))), P128))
                }
                buildSmallEq(add(cdII, 384), 4, scr)
                let eqPermInAlpha := mulmod(eqPermIn, alphaKec, P128)
                for { let s := 0 } lt(s, 12) { s := add(s, 1) } {
                    mstore(add(ctx, add(OFF_WIN_SEG, shl(5, s))), mulmod(eqPermInAlpha, mload(add(scr, shl(5, s))), P128))
                }

                // wOutLz[0..99], wInLz[0..99]
                let zHo := add(scr, 1024)
                let zHi := add(scr, 1152)
                let wOutLzPtr := add(ctx, OFF_WOUT_LZ)
                let wInLzPtr := add(ctx, OFF_WIN_LZ)
                buildSmallEq(add(inp, 0x180), 2, zHo)
                buildSmallEq(add(inp, 0x500), 2, zHi)
                buildSmallEq(add(inp, 0x3c0), 5, scr)
                for { let lane := 0 } lt(lane, 25) { lane := add(lane, 1) } {
                    let wl := mload(add(scr, shl(5, lane)))
                    let dst := add(wOutLzPtr, shl(5, shl(2, lane)))
                    for { let zh := 0 } lt(zh, 4) { zh := add(zh, 1) } {
                        mstore(add(dst, shl(5, zh)), mulmod(wl, mload(add(zHo, shl(5, zh))), P128))
                    }
                }
                buildSmallEq(add(inp, 0x740), 5, scr)
                for { let lane := 0 } lt(lane, 25) { lane := add(lane, 1) } {
                    let wl := mload(add(scr, shl(5, lane)))
                    let dst := add(wInLzPtr, shl(5, shl(2, lane)))
                    for { let zh := 0 } lt(zh, 4) { zh := add(zh, 1) } {
                        mstore(add(dst, shl(5, zh)), mulmod(wl, mload(add(zHi, shl(5, zh))), P128))
                    }
                }

                let cNumPtr := add(ctx, OFF_CNUM_ACC)
                calldatacopy(cNumPtr, calldatasize(), 1344)
                let eqL5 := add(ctx, OFF_EQ_L5)

                // Pass 1 (s = 0) & Pass 2 (s = 12)
                {
                    let wIn0 := mload(add(ctx, OFF_WIN_SEG))
                    let wOut11 := mload(add(ctx, add(OFF_WOUT_SEG, 352)))
                    for { let grp := 0 } lt(grp, 8) { grp := add(grp, 1) } {
                        let eI := mload(add(eqL5, shl(5, grp)))
                        let eO := mload(add(eqL5, shl(5, add(9, grp))))
                        let lBase := mul(grp, 3)
                        for { let c := 0 } lt(c, 12) { c := add(c, 1) } {
                            let lzOff := shl(5, add(shl(2, lBase), c))
                            let vI := mulmod(eI, mulmod(wIn0, mload(add(wInLzPtr, lzOff)), P128), P128)
                            let vO := mulmod(eO, mulmod(wOut11, mload(add(wOutLzPtr, lzOff)), P128), P128)
                            let pC := add(cNumPtr, shl(5, c))
                            mstore(pC, add(mload(pC), add(vI, vO)))
                        }
                    }
                    let eI8 := mload(add(eqL5, 256))
                    let eO17 := mload(add(eqL5, 544))
                    for { let zh := 0 } lt(zh, 4) { zh := add(zh, 1) } {
                        let lzOff := shl(5, add(96, zh))
                        let vI := mulmod(eI8, mulmod(wIn0, mload(add(wInLzPtr, lzOff)), P128), P128)
                        let vO := mulmod(eO17, mulmod(wOut11, mload(add(wOutLzPtr, lzOff)), P128), P128)
                        let pC := add(cNumPtr, shl(5, zh))
                        mstore(pC, add(mload(pC), add(vI, vO)))
                    }
                }

                // Pass 3 (s = 1..11)
                {
                    let subIdx := 0
                    let c := 12
                    let eqS := mload(eqL5)
                    for { let s := 1 } lt(s, 12) { s := add(s, 1) } {
                        let wO := mload(add(ctx, add(OFF_WOUT_SEG, shl(5, sub(s, 1)))))
                        let wI := mload(add(ctx, add(OFF_WIN_SEG, shl(5, s))))
                        for { let lz := 0 } lt(lz, 100) { lz := add(lz, 1) } {
                            let lzOff := shl(5, lz)
                            let term := add(
                                mulmod(wO, mload(add(wOutLzPtr, lzOff)), P128),
                                mulmod(wI, mload(add(wInLzPtr, lzOff)), P128)
                            )
                            let pC := add(cNumPtr, shl(5, c))
                            mstore(pC, add(mload(pC), mulmod(eqS, term, P128)))
                            c := add(c, 1)
                            if eq(c, 42) {
                                subIdx := add(subIdx, 1)
                                eqS := mload(add(eqL5, shl(5, subIdx)))
                                c := 0
                                if lt(subIdx, 18) { c := 12 }
                            }
                        }
                    }
                }

                // Finalize c = 0..41
                {
                    let gm1 := add(gamma, sub(P128, SEP_KECCAK_U16))
                    let miss4_11 := addmod(mload(add(eqL5, 256)), mload(add(eqL5, 544)), P128)
                    let miss14_41 := mload(add(eqL5, 992))
                    let negBeta := sub(P128, beta)
                    for { let c := 0 } lt(c, 42) { c := add(c, 1) } {
                        let eqHi := mload(add(eqL6, shl(5, c)))
                        let wn := mulmod(wNum, eqHi, P128)
                        let wd := mulmod(wDen, eqHi, P128)
                        constSum := add(constSum, mulmod(wn, mod(mload(add(cNumPtr, shl(5, c))), P128), P128))
                        let vm := 1
                        if and(gt(c, 3), lt(c, 12)) { vm := sub(add(P128, 1), miss4_11) }
                        if gt(c, 13) { vm := sub(add(P128, 1), miss14_41) }
                        let denTerm := add(mulmod(vm, gm1, P128), sub(add(P128, 1), vm))
                        constSum := add(constSum, mulmod(wd, mod(denTerm, P128), P128))
                        wMain := add(wMain, mulmod(mulmod(wd, negBeta, P128), mulmod(eLog17, mload(add(eqM6, shl(5, c))), P128), P128))
                    }
                }
            }

            // 4c. T_KECCAK_S3 SEP_KECCAK_IO (block 42, tau = 17)
            {
                let eqHi := mload(add(eqL6, 1344)) // eqL6[42]
                let wn := mulmod(wNum, eqHi, P128)
                let wd := mulmod(wDen, eqHi, P128)
                wFixed := add(wFixed, mulmod(sub(P128, wn), mulmod(eLog17, mulmod(mload(eqF4), pad0F, P128), P128), P128))

                let permEval := 0
                let rLp5 := add(ctx, add(OFF_RLOGUP, 160))
                for { let b := 0 } lt(b, 12) { b := add(b, 1) } {
                    permEval := add(permEval, shl(b, mload(add(rLp5, shl(5, b)))))
                }
                let eqL5 := add(ctx, OFF_EQ_L5)
                let isOutEval := 0
                for { let subIdx := 9 } lt(subIdx, 18) { subIdx := add(subIdx, 1) } {
                    isOutEval := add(isOutEval, mload(add(eqL5, shl(5, subIdx))))
                }
                let grpEval := 0
                for { let subIdx := 0 } lt(subIdx, 18) { subIdx := add(subIdx, 1) } {
                    grpEval := add(grpEval, mul(mload(add(eqL5, shl(5, subIdx))), mod(subIdx, 9)))
                }
                let cTerm := add(gamma, sub(P128, SEP_KECCAK_IO))
                cTerm := add(cTerm, sub(P128, mulmod(beta, mod(permEval, P128), P128)))
                cTerm := add(cTerm, sub(P128, mulmod(beta2, mod(isOutEval, P128), P128)))
                cTerm := add(cTerm, sub(P128, mulmod(beta3, mod(grpEval, P128), P128)))
                constSum := add(constSum, mulmod(wd, mod(cTerm, P128), P128))

                for { let j := 0 } lt(j, 3) { j := add(j, 1) } {
                    let bPowJ := beta4
                    if eq(j, 1) { bPowJ := beta5 }
                    if eq(j, 2) { bPowJ := beta6 }
                    let wWord := sub(P128, mulmod(wd, bPowJ, P128))
                    let bBase := shl(2, j)
                    for { let l := 0 } lt(l, 4) { l := add(l, 1) } {
                        let limbW := mulmod(wWord, shl(shl(4, l), 1), P128)
                        wMain := add(wMain, mulmod(limbW, mulmod(eLog17, mload(add(eqM6, shl(5, add(bBase, l)))), P128), P128))
                    }
                }
            }

            // 4d & 4e. T_P128_GATES (blocks 43..45, main 42..44, fixed 7..9) & T_SIMPLE_GATES (blocks 46..48, main 45..47, fixed 11..13)
            {
                let idx17 := mload(add(ctx, OFF_IDX17))
                let fUnit := mulmod(eLog17, pad0F, P128)
                let gmSepW := add(gamma, sub(P128, SEP_WIRE))
                let negB2 := sub(P128, beta2)
                for { let tbl := 0 } lt(tbl, 2) { tbl := add(tbl, 1) } {
                    let leafB := 43
                    let mainB := 42
                    let fixB := 7
                    let wireB := WIRE_GATE_BASE
                    if eq(tbl, 1) {
                        leafB := 46
                        mainB := 45
                        fixB := 11
                        wireB := WIRE_SIMPLE_BASE
                    }
                    for { let wi := 0 } lt(wi, 3) { wi := add(wi, 1) } {
                        let eqHi := mload(add(eqL6, shl(5, add(leafB, wi))))
                        let wn := mulmod(wNum, eqHi, P128)
                        let wd := mulmod(wDen, eqHi, P128)
                        switch lt(wi, 2)
                        case 1 {
                            constSum := add(constSum, sub(P128, wn))
                            wFixed := add(wFixed, mulmod(sub(P128, mulmod(wd, beta, P128)), mulmod(fUnit, mload(add(eqF4, shl(5, add(fixB, wi)))), P128), P128))
                        }
                        default {
                            wFixed := add(wFixed, mulmod(wn, mulmod(fUnit, mload(add(eqF4, shl(5, add(fixB, 2)))), P128), P128))
                            constSum := add(constSum, sub(P128, mulmod(mulmod(wd, beta, P128), add(wireB, idx17), P128)))
                        }
                        constSum := add(constSum, mulmod(wd, gmSepW, P128))
                        wMain := add(wMain, mulmod(mulmod(wd, negB2, P128), mulmod(eLog17, mload(add(eqM6, shl(5, add(mainB, wi)))), P128), P128))
                    }
                }
            }

            // 4f. T_KECCAK_IO_PACK (tau = 15, leaf_io_pack in block 49 -> eqL6[49] * eqL15Mid[0..3])
            {
                let idx15 := 0
                let rLp := add(ctx, OFF_RLOGUP)
                for { let b := 0 } lt(b, 15) { b := add(b, 1) } {
                    idx15 := add(idx15, shl(b, mload(add(rLp, shl(5, b)))))
                }
                idx15 := mod(idx15, P128)

                let eLog15 := mload(add(ctx, OFF_E_LOG15))
                let eqM15 := add(ctx, OFF_EQ_M15_MID)
                let eqL15 := add(ctx, OFF_EQ_L15_MID)
                let f15Unit := mulmod(eLog15, pad0F, P128)
                let eqL49 := mload(add(eqL6, 1568)) // eqL6[49]

                // Leaf 0: SEP_KECCAK_IO
                {
                    let eqHi := mulmod(eqL49, mload(eqL15), P128)
                    let wn := mulmod(wNum, eqHi, P128)
                    let wd := mulmod(wDen, eqHi, P128)
                    constSum := add(constSum, mulmod(wd, add(gamma, sub(P128, SEP_KECCAK_IO)), P128))
                    // fixed cols15 56..59 (c17 = 14, mid = 0..3)
                    let f15Base := mulmod(f15Unit, mload(add(eqF4, 448)), P128) // eqF4[14]
                    wFixed := add(wFixed, mulmod(wn, mulmod(f15Base, mload(eqM15), P128), P128))
                    wFixed := add(wFixed, mulmod(sub(P128, mulmod(wd, beta, P128)), mulmod(f15Base, mload(add(eqM15, 32)), P128), P128))
                    wFixed := add(wFixed, mulmod(sub(P128, mulmod(wd, beta2, P128)), mulmod(f15Base, mload(add(eqM15, 64)), P128), P128))
                    wFixed := add(wFixed, mulmod(sub(P128, mulmod(wd, beta3, P128)), mulmod(f15Base, mload(add(eqM15, 96)), P128), P128))
                    // main cols15 192..194 (c17 = 48, mid = 0..2)
                    let m15Base := mulmod(eLog15, mload(add(eqM6, 1536)), P128) // eqM6[48]
                    for { let l := 0 } lt(l, 3) { l := add(l, 1) } {
                        let bPow := beta4
                        if eq(l, 1) { bPow := beta5 }
                        if eq(l, 2) { bPow := beta6 }
                        wMain := add(wMain, mulmod(sub(P128, mulmod(wd, bPow, P128)), mulmod(m15Base, mload(add(eqM15, shl(5, l))), P128), P128))
                    }
                }

                // Leaves 1..3: SEP_WIRE
                {
                    let gmSepW := add(gamma, sub(P128, SEP_WIRE))
                    let negB2 := sub(P128, beta2)
                    let f15Base := mulmod(f15Unit, mload(add(eqF4, 480)), P128) // eqF4[15]
                    let m15Base := mulmod(eLog15, mload(add(eqM6, 1536)), P128) // eqM6[48]
                    let threeIdx15 := mulmod(3, idx15, P128)
                    for { let l := 0 } lt(l, 3) { l := add(l, 1) } {
                        let lOff := shl(5, l)
                        let eqHi := mulmod(eqL49, mload(add(eqL15, add(32, lOff))), P128)
                        let wn := mulmod(wNum, eqHi, P128)
                        let wd := mulmod(wDen, eqHi, P128)
                        wFixed := add(wFixed, mulmod(wn, mulmod(f15Base, mload(add(eqM15, lOff)), P128), P128))
                        let wireIdEval := add(add(WIRE_KEC_BASE, l), threeIdx15)
                        constSum := add(constSum, mulmod(wd, add(gmSepW, sub(P128, mulmod(beta, mod(wireIdEval, P128), P128))), P128))
                        wMain := add(wMain, mulmod(mulmod(wd, negB2, P128), mulmod(m15Base, mload(add(eqM15, lOff)), P128), P128))
                    }
                }
            }

            // 4g. Unused LogUp leaves: second half of block 50 (eqL6[50] * rL[16]) + blocks 51..63
            {
                let unusedSum := mulmod(mload(add(eqL6, 1600)), mload(add(ctx, add(OFF_RLOGUP, 512))), P128)
                for { let hi := 51 } lt(hi, 64) { hi := add(hi, 1) } {
                    unusedSum := add(unusedSum, mload(add(eqL6, shl(5, hi))))
                }
                constSum := add(constSum, mulmod(wDen, mod(unusedSum, P128), P128))
            }

            mstore(add(ctx, OFF_WFIXED), mod(wFixed, P128))
            mstore(add(ctx, OFF_WMAIN), mod(wMain, P128))
            mstore(add(ctx, OFF_WAUX), mod(wAux, P128))
            mstore(add(ctx, OFF_CONST), mod(constSum, P128))
        }
    }
}
