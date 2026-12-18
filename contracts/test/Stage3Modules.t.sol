// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

import {Test, console2} from "forge-std/Test.sol";
import {P128Field} from "../src/P128Field.sol";
import {P128KeccakGkrModule} from "../src/P128KeccakGkrModule.sol";
import {P128LogUpGkrModule} from "../src/P128LogUpGkrModule.sol";
import {P128WhirModule} from "../src/P128WhirModule.sol";

contract P128FieldHarness {
    function inv(uint256 x) external pure returns (uint256) {
        return P128Field.inv(x);
    }

    function verifyPow(bytes32 state, bytes calldata proof, uint256 off, uint256 powBits)
        external
        pure
        returns (bytes32, uint256)
    {
        return P128Field.verifyPow(state, proof, off, powBits);
    }

    function readScalar(bytes calldata proof, uint256 off) external pure returns (uint256, uint256) {
        return P128Field.readScalar(proof, off);
    }

    function verifySumcheckBatch(
        bytes32 state,
        bytes calldata proof,
        uint256 d,
        uint256 count,
        uint256 target
    ) external pure returns (uint256 nextTarget, bytes32 nextState, uint256 nextOff, uint256[] memory rs) {
        rs = new uint256[](count);
        uint256 ptr;
        assembly ("memory-safe") { ptr := add(rs, 0x20) }
        (nextTarget, nextState, nextOff) = P128Field.verifySumcheckBatchPtr(state, proof, 0, d, count, target, ptr);
    }
}

contract P128ModulesTest is Test {
    uint256 internal constant P128 = P128Field.P128;

    P128FieldHarness internal fieldH;
    P128KeccakGkrModule internal keccakGkr;
    P128LogUpGkrModule internal logUpGkr;
    P128WhirModule internal whir;

    function setUp() public {
        fieldH = new P128FieldHarness();
        keccakGkr = new P128KeccakGkrModule();
        logUpGkr = new P128LogUpGkrModule();
        whir = new P128WhirModule();
    }

    function _powMod(uint256 a, uint256 e) internal pure returns (uint256 res) {
        res = 1;
        uint256 b = a % P128;
        while (e > 0) {
            if ((e & 1) != 0) res = mulmod(res, b, P128);
            b = mulmod(b, b, P128);
            e >>= 1;
        }
    }

    function test_P128Field_InvAndRootsAndTranscript() public {
        uint256[7] memory vals = [
            uint256(1),
            2,
            3,
            P128 - 1,
            P128 - 2,
            0x0c368304ae2a8df0f6d4a0e8a19262da,
            0xdeadbeefcafebabe1122334455667788
        ];
        for (uint256 i = 0; i < vals.length; i++) {
            uint256 x = vals[i];
            uint256 g0 = gasleft();
            uint256 ix = fieldH.inv(x);
            uint256 used = g0 - gasleft();
            if (i == 6) console2.log("P128Field.inv(rand) external call gas:", used);
            assertEq(mulmod(x, ix, P128), 1, "inv mismatch");
            assertEq(ix, _powMod(x, P128 - 2), "inv != Fermat");
        }

        vm.expectRevert(P128Field.InvalidFieldElement.selector);
        fieldH.inv(0);
        vm.expectRevert(P128Field.InvalidFieldElement.selector);
        fieldH.inv(P128);

        // batchInv
        uint256[] memory arr = new uint256[](16);
        uint256[] memory orig = new uint256[](16);
        for (uint256 i = 0; i < 16; i++) {
            orig[i] = uint256(keccak256(abi.encode(i))) % (P128 - 1) + 1;
            arr[i] = orig[i];
        }
        P128Field.batchInv(arr, 16);
        for (uint256 i = 0; i < 16; i++) {
            assertEq(mulmod(arr[i], orig[i], P128), 1);
        }

        for (uint256 k = 0; k < 15; k++) {
            uint256 ord = 13 + k;
            uint256 om = whir.omegaOfOrder(ord);
            uint256 half = _powMod(om, 1 << (ord - 1));
            assertEq(half, P128 - 1, "omega^(2^(k-1)) != -1");
            assertEq(mulmod(half, half, P128), 1, "omega^(2^k) != 1");
        }

        // readScalar bounds check
        bytes memory badScalar = abi.encodePacked(uint128(P128));
        vm.expectRevert(P128Field.InvalidFieldElement.selector);
        fieldH.readScalar(badScalar, 0);

        // bswap128x2 + hashLe128Leaf
        uint128 x0 = 0x0123456789abcdef1122334455667788;
        uint128 x1 = 0xfeedfacecafebeef99aabbccddeeff00;
        uint256 packedLe;
        for (uint256 b = 0; b < 16; b++) {
            packedLe |= uint256((uint256(x0) >> (8 * b)) & 0xff) << (248 - 8 * b);
            packedLe |= uint256((uint256(x1) >> (8 * b)) & 0xff) << (120 - 8 * b);
        }
        (uint256 d0, uint256 d1) = P128Field.bswap128x2(packedLe);
        assertEq(d0, x0);
        assertEq(d1, x1);
    }

    function test_P128Field_SumcheckDeg2To8() public view {
        bytes32 initState = keccak256("leanvm-pq-stage3-v1");
        for (uint256 d = 2; d <= 8; d++) {
            uint256 rounds = 4;
            uint256[] memory coeffs = new uint256[](d + 1);
            bytes memory proof = new bytes(rounds * d * 16);
            bytes32 st = initState;

            // Round 0 target: sum_{x in {0,1}} p_0(x)
            uint256 target;
            uint256[] memory curTarget = new uint256[](rounds);
            uint256 off = 0;
            // Construct independent random degree-d polynomial for each round matching running target
            uint256 running = 0;
            for (uint256 rIdx = 0; rIdx < rounds; rIdx++) {
                uint256 seed = uint256(keccak256(abi.encode(d, rIdx)));
                for (uint256 j = 1; j <= d; j++) {
                    coeffs[j] = uint256(keccak256(abi.encode(seed, j))) % P128;
                }
                if (rIdx == 0) {
                    coeffs[0] = seed % P128;
                    running = _evalUni(coeffs, 0);
                    running = addmod(running, _evalUni(coeffs, 1), P128);
                    target = running;
                } else {
                    // Pick coeffs[0] such that 2*coeffs[0] + sum_{j>=1} coeffs[j] = running
                    uint256 sumTail = 0;
                    for (uint256 j = 1; j <= d; j++) sumTail = addmod(sumTail, coeffs[j], P128);
                    coeffs[0] = mulmod(addmod(running, P128 - sumTail, P128), P128Field.INV2, P128);
                }

                // Write g(0), g(2)..g(d) in 16 B BE
                uint256 g0 = _evalUni(coeffs, 0);
                assembly ("memory-safe") {
                    mstore(add(add(proof, 0x20), off), shl(128, g0))
                }
                off += 16;
                for (uint256 pt = 2; pt <= d; pt++) {
                    uint256 gp = _evalUni(coeffs, pt);
                    assembly ("memory-safe") {
                        mstore(add(add(proof, 0x20), off), shl(128, gp))
                    }
                    off += 16;
                }
                bytes memory rndSlice = new bytes(d * 16);
                for (uint256 b = 0; b < d * 16; b++) rndSlice[b] = proof[rIdx * d * 16 + b];
                st = keccak256(abi.encodePacked(st, rndSlice));
                st = keccak256(abi.encodePacked(st));
                uint256 rChal = uint256(st) % P128;
                running = _evalUni(coeffs, rChal);
                curTarget[rIdx] = rChal;
            }

            (uint256 gotTarget, bytes32 gotState, uint256 gotOff, uint256[] memory rs) =
                fieldH.verifySumcheckBatch(initState, proof, d, rounds, target);
            assertEq(gotOff, proof.length);
            assertEq(gotState, st);
            assertEq(gotTarget, running, "sumcheck final target mismatch");
            for (uint256 i = 0; i < rounds; i++) assertEq(rs[i], curTarget[i]);
        }
    }

    function _evalUni(uint256[] memory coeffs, uint256 x) internal pure returns (uint256 acc) {
        for (uint256 i = coeffs.length; i > 0; i--) {
            acc = addmod(mulmod(acc, x, P128), coeffs[i - 1], P128);
        }
    }

    function test_P128LogUpGkr_Depth8() public {
        uint256 depth = 8;
        uint256 n = 1 << depth; // 256 leaves
        uint256[] memory nums = new uint256[](n);
        uint256[] memory dens = new uint256[](n);
        uint256 expectedSum = 0;

        for (uint256 i = 0; i < n / 2; i++) {
            uint256 a = (uint256(keccak256(abi.encode("a", i))) % (P128 - 1)) + 1;
            uint256 d0 = (uint256(keccak256(abi.encode("d", i))) % (P128 - 1)) + 1;
            // Balanced halves: +a/d0 at i and -a/d0 at (n/2 + i) -> matches split_at(half) pairing!
            nums[i] = a;
            dens[i] = d0;
            nums[n / 2 + i] = P128 - a;
            dens[n / 2 + i] = d0;
        }

        // Build binary fraction tree layers[depth..0]
        uint256[][] memory treeN = new uint256[][](depth + 1);
        uint256[][] memory treeD = new uint256[][](depth + 1);
        treeN[depth] = nums;
        treeD[depth] = dens;
        for (uint256 lvl = depth; lvl > 0; lvl--) {
            uint256 sz = 1 << (lvl - 1);
            treeN[lvl - 1] = new uint256[](sz);
            treeD[lvl - 1] = new uint256[](sz);
            for (uint256 i = 0; i < sz; i++) {
                uint256 n0 = treeN[lvl][i];
                uint256 n1 = treeN[lvl][sz + i];
                uint256 d0 = treeD[lvl][i];
                uint256 d1 = treeD[lvl][sz + i];
                treeN[lvl - 1][i] = addmod(mulmod(n0, d1, P128), mulmod(n1, d0, P128), P128);
                treeD[lvl - 1][i] = mulmod(d0, d1, P128);
            }
        }
        assertEq(treeN[0][0], 0);
        assertTrue(treeD[0][0] != 0);

        bytes32 st0 = keccak256("leanvm-pq-stage3-v1");
        bytes memory proof = _proveLogUpGkr(st0, depth, treeN, treeD);

        uint256 g0 = gasleft();
        (P128LogUpGkrModule.LogUpGkrOutput memory out,) =
            logUpGkr.verifyLogUpGkr(st0, expectedSum, depth, proof);
        uint256 gasUsed = g0 - gasleft();
        console2.log("P128LogUpGkrModule (depth=8, 256 leaves) gas:", gasUsed);
        console2.log("P128LogUpGkr proof bytes:", proof.length);

        assertEq(out.rPoint.length, depth);
        // Check MLE at out.rPoint against original leaves
        uint256[] memory eqW = P128Field.evalEqLsb(out.rPoint, 1);
        uint256 expNum = 0;
        uint256 expDen = 0;
        for (uint256 i = 0; i < n; i++) {
            expNum = addmod(expNum, mulmod(eqW[i], nums[i], P128), P128);
            expDen = addmod(expDen, mulmod(eqW[i], dens[i], P128), P128);
        }
        assertEq(out.numClaim, expNum);
        assertEq(out.denClaim, expDen);

        // Tamper test
        vm.expectRevert(P128Field.InvalidProof.selector);
        logUpGkr.verifyLogUpGkr(st0, 1, depth, proof);
        bytes memory badP = abi.encodePacked(proof);
        badP[badP.length - 1] ^= 0x01;
        vm.expectRevert();
        logUpGkr.verifyLogUpGkr(st0, expectedSum, depth, badP);
    }

    function _proveLogUpGkr(bytes32 st, uint256 depth, uint256[][] memory treeN, uint256[][] memory treeD)
        internal
        pure
        returns (bytes memory out)
    {
        out = abi.encodePacked(uint128(treeN[0][0]), uint128(treeD[0][0]));
        st = keccak256(abi.encodePacked(st, out));
        uint256[] memory rCur = new uint256[](depth);

        for (uint256 k = 0; k < depth; k++) {
            st = keccak256(abi.encodePacked(st));
            uint256 alpha = uint256(st) % P128;

            uint256 sz = 1 << k;
            uint256[] memory v0 = new uint256[](sz);
            uint256[] memory v1 = new uint256[](sz);
            uint256[] memory d0 = new uint256[](sz);
            uint256[] memory d1 = new uint256[](sz);
            for (uint256 i = 0; i < sz; i++) {
                v0[i] = treeN[k + 1][i];
                v1[i] = treeN[k + 1][sz + i];
                d0[i] = treeD[k + 1][i];
                d1[i] = treeD[k + 1][sz + i];
            }
            uint256[] memory rSmall = new uint256[](k);
            for (uint256 i = 0; i < k; i++) rSmall[i] = rCur[i];
            uint256[] memory eq = P128Field.evalEqLsb(rSmall, 1);

            uint256[] memory rNext = new uint256[](k);
            for (uint256 rnd = 0; rnd < k; rnd++) {
                uint256 half = 1 << (k - 1 - rnd);
                uint256 g0 = 0;
                uint256 g2 = 0;
                uint256 g3 = 0;
                for (uint256 i = 0; i < half; i++) {
                    g0 = addmod(g0, _evalLogUpPt(eq[2 * i], v0[2 * i], v1[2 * i], d0[2 * i], d1[2 * i], alpha), P128);
                    g2 = addmod(
                        g2,
                        _evalLogUpPt(
                            _lin(eq[2 * i], eq[2 * i + 1], 2),
                            _lin(v0[2 * i], v0[2 * i + 1], 2),
                            _lin(v1[2 * i], v1[2 * i + 1], 2),
                            _lin(d0[2 * i], d0[2 * i + 1], 2),
                            _lin(d1[2 * i], d1[2 * i + 1], 2),
                            alpha
                        ),
                        P128
                    );
                    g3 = addmod(
                        g3,
                        _evalLogUpPt(
                            _lin(eq[2 * i], eq[2 * i + 1], 3),
                            _lin(v0[2 * i], v0[2 * i + 1], 3),
                            _lin(v1[2 * i], v1[2 * i + 1], 3),
                            _lin(d0[2 * i], d0[2 * i + 1], 3),
                            _lin(d1[2 * i], d1[2 * i + 1], 3),
                            alpha
                        ),
                        P128
                    );
                }
                bytes memory msg3 = abi.encodePacked(uint128(g0), uint128(g2), uint128(g3));
                out = abi.encodePacked(out, msg3);
                st = keccak256(abi.encodePacked(st, msg3));
                st = keccak256(abi.encodePacked(st));
                uint256 r = uint256(st) % P128;
                rNext[rnd] = r;
                for (uint256 i = 0; i < half; i++) {
                    eq[i] = _lin(eq[2 * i], eq[2 * i + 1], r);
                    v0[i] = _lin(v0[2 * i], v0[2 * i + 1], r);
                    v1[i] = _lin(v1[2 * i], v1[2 * i + 1], r);
                    d0[i] = _lin(d0[2 * i], d0[2 * i + 1], r);
                    d1[i] = _lin(d1[2 * i], d1[2 * i + 1], r);
                }
            }
            bytes memory child4 = abi.encodePacked(uint128(v0[0]), uint128(v1[0]), uint128(d0[0]), uint128(d1[0]));
            out = abi.encodePacked(out, child4);
            st = keccak256(abi.encodePacked(st, child4));
            st = keccak256(abi.encodePacked(st));
            uint256 rBit = uint256(st) % P128;
            for (uint256 i = 0; i < k; i++) rCur[i] = rNext[i];
            rCur[k] = rBit;
        }
    }

    function _lin(uint256 a, uint256 b, uint256 t) internal pure returns (uint256) {
        return addmod(a, mulmod(t, addmod(b, P128 - a, P128), P128), P128);
    }

    function _evalLogUpPt(uint256 e, uint256 v0, uint256 v1, uint256 d0, uint256 d1, uint256 alpha)
        internal
        pure
        returns (uint256)
    {
        uint256 numG = addmod(mulmod(v0, d1, P128), mulmod(v1, d0, P128), P128);
        uint256 denG = mulmod(d0, d1, P128);
        return mulmod(e, addmod(numG, mulmod(alpha, denG, P128), P128), P128);
    }

    function test_P128KeccakGkr_S3_ParamsAndRejectShort() public {
        assertEq(keccakGkr.GKR_SCALARS(), 876);
        assertEq(keccakGkr.GKR_BYTES(), 14016);

        bytes32 initState = keccak256("leanvm-pq-stage3-v1");
        bytes memory shortProof = new bytes(13056);
        vm.expectRevert(P128Field.InvalidProof.selector);
        keccakGkr.verifyGkr(initState, shortProof);
    }

    function test_P128Whir3_S3_ConfigAndSynthetic() public {
        P128WhirModule.Whir3Config memory cfg = whir.stage3Config();
        assertEq(cfg.numVars, 23);
        assertEq(cfg.domain0Log, 31);
        assertEq(cfg.domainReductions[0], 2);
        assertEq(cfg.domainReductions[3], 2);
        assertEq(cfg.powBits[0], 28);
        assertEq(cfg.powBits[4], 26);
        assertEq(cfg.queries[0], 24);
        assertEq(cfg.queries[4], 13);
        assertEq(cfg.foldGrindBits, 10);
        assertEq(cfg.oodGrindBits, 18);
        assertEq(cfg.batchGrindBits, 16);

        uint256 om28 = whir.omegaOfOrder(28);
        uint256 om27 = whir.omegaOfOrder(27);
        assertEq(mulmod(om28, om28, P128), om27, "OMEGA_28^2 != OMEGA_27");
        assertEq(_powModTest(om28, 1 << 28), 1, "OMEGA_28^(2^28) != 1");
        assertEq(_powModTest(om28, 1 << 27), P128 - 1, "OMEGA_28^(2^27) != -1");

        _runConstWhir3(cfg, "Stage3 JB122 256x (k=23 synthetic)");
    }

    function _le128(uint256 x) internal pure returns (bytes16 out) {
        uint256 r;
        for (uint256 b = 0; b < 16; b++) {
            r |= ((x >> (8 * b)) & 0xff) << (120 - 8 * b);
        }
        out = bytes16(uint128(r));
    }

    function _powModTest(uint256 a, uint256 e) internal pure returns (uint256 res) {
        res = 1;
        uint256 b = a % P128;
        while (e > 0) {
            if ((e & 1) != 0) res = mulmod(res, b, P128);
            b = mulmod(b, b, P128);
            e >>= 1;
        }
    }

    function _buildConstTree(bytes32 leafHash, uint256 depth) internal pure returns (bytes32[] memory lvls) {
        lvls = new bytes32[](depth + 1);
        lvls[0] = leafHash;
        for (uint256 l = 0; l < depth; l++) {
            lvls[l + 1] = keccak256(abi.encodePacked(lvls[l], lvls[l]));
        }
    }

    function _proveConstMulti(bytes32[] memory lvls, uint256 depth, uint256[] memory qIdx)
        internal
        pure
        returns (bytes memory out)
    {
        uint256 k = qIdx.length;
        uint256 numLeaves = 1 << depth;
        uint256[] memory q = new uint256[](128);
        uint256[] memory qLvl = new uint256[](128);
        for (uint256 i = 0; i < k; i++) {
            q[i] = numLeaves + qIdx[k - 1 - i];
            qLvl[i] = 0;
        }
        uint256 head = 0;
        uint256 tail = k;
        bytes32[] memory sibs = new bytes32[](k * depth + 4);
        uint256 nSibs = 0;
        while (head < tail) {
            uint256 idx = q[head & 127];
            uint256 lvl = qLvl[head & 127];
            head++;
            if (idx == 1) break;
            if ((idx & 1) == 1) {
                if (head < tail && q[head & 127] == idx - 1) {
                    head++;
                } else {
                    sibs[nSibs++] = lvls[lvl];
                }
            } else {
                sibs[nSibs++] = lvls[lvl];
            }
            q[tail & 127] = idx >> 1;
            qLvl[tail & 127] = lvl + 1;
            tail++;
        }
        out = abi.encodePacked(uint16(nSibs));
        for (uint256 i = 0; i < nSibs; i++) {
            out = abi.encodePacked(out, sibs[i]);
        }
    }

    function _minePow(bytes32 state, uint256 powBits) internal pure returns (bytes32 nextState, bytes8 nonce) {
        uint256 mask = powBits == 0 ? 0 : ((uint256(1) << powBits) - 1);
        for (uint64 n = 0; ; n++) {
            bytes8 b8 = bytes8(n);
            bytes32 h = keccak256(abi.encodePacked(state, b8));
            uint256 x = uint256(h) >> 192;
            uint256 y = ((x & 0x00ff00ff00ff00ff) << 8) | ((x >> 8) & 0x00ff00ff00ff00ff);
            y = ((y & 0x0000ffff0000ffff) << 16) | ((y >> 16) & 0x0000ffff0000ffff);
            uint256 h0 = ((y & 0xffffffff) << 32) | (y >> 32);
            if ((h0 & mask) == 0) return (h, b8);
        }
    }

    function _squeezeQ(bytes32 state, uint256 count, uint256 domainLeaves)
        internal
        pure
        returns (uint256[] memory qIdx, bytes32 nextState)
    {
        uint256 mask = domainLeaves - 1;
        uint256[] memory tmp = new uint256[](count);
        uint256 qLen = 0;
        uint256 seen = 0;
        while (seen < count) {
            state = keccak256(abi.encodePacked(state));
            for (uint256 lane = 0; lane < 4 && seen < count; lane++) {
                uint256 idx = (uint256(state) >> (192 - 64 * lane)) & mask;
                seen++;
                uint256 pos = 0;
                bool dup = false;
                while (pos < qLen) {
                    if (tmp[pos] == idx) { dup = true; break; }
                    if (tmp[pos] > idx) break;
                    pos++;
                }
                if (!dup) {
                    for (uint256 j = qLen; j > pos; j--) tmp[j] = tmp[j - 1];
                    tmp[pos] = idx;
                    qLen++;
                }
            }
        }
        qIdx = new uint256[](qLen);
        for (uint256 i = 0; i < qLen; i++) qIdx[i] = tmp[i];
        nextState = state;
    }

    struct ConstWhirState {
        bytes32 st;
        uint256 cComb;
        uint256 numVars;
        uint256[] rEvalLsb;
        uint256 eq0Prod;
        uint256 eq0Wt;
        uint256[] clStartStep;
        uint256[] clCurPt;
        uint256[] clWt;
        uint256[] clProd;
        uint256 nCl;
    }

    function _emitConstSumcheck(ConstWhirState memory cs, uint256 step0, uint256 cnt)
        internal
        pure
        returns (bytes memory out, uint256[] memory rRnd)
    {
        rRnd = new uint256[](cnt);
        for (uint256 r = 0; r < cnt; r++) {
            uint256 s = step0 + r;
            uint256 pt0 = cs.rEvalLsb[s];
            uint256 w0 = mulmod(cs.eq0Wt, cs.eq0Prod, P128);
            uint256 sumG0 = mulmod(w0, addmod(1, P128 - pt0, P128), P128);
            uint256 sumG1 = mulmod(w0, pt0, P128);

            for (uint256 j = 0; j < cs.nCl; j++) {
                uint256 pt = cs.clCurPt[j];
                uint256 w = mulmod(cs.clWt[j], cs.clProd[j], P128);
                sumG0 = addmod(sumG0, mulmod(w, addmod(1, P128 - pt, P128), P128), P128);
                sumG1 = addmod(sumG1, mulmod(w, pt, P128), P128);
            }
            uint256 g0 = mulmod(cs.cComb, sumG0, P128);
            uint256 g1 = mulmod(cs.cComb, sumG1, P128);
            uint256 g2 = addmod(addmod(g1, g1, P128), P128 - g0, P128);

            bytes memory stepMsg = abi.encodePacked(uint128(g0), uint128(g2));
            out = abi.encodePacked(out, stepMsg);
            cs.st = keccak256(abi.encodePacked(cs.st, stepMsg));
            cs.st = keccak256(abi.encodePacked(cs.st));
            uint256 chal = uint256(cs.st) % P128;
            rRnd[r] = chal;

            uint256 omCh = addmod(1, P128 - chal, P128);
            cs.eq0Prod = mulmod(cs.eq0Prod, addmod(mulmod(omCh, addmod(1, P128 - pt0, P128), P128), mulmod(chal, pt0, P128), P128), P128);
            for (uint256 j = 0; j < cs.nCl; j++) {
                uint256 pt = cs.clCurPt[j];
                cs.clProd[j] = mulmod(cs.clProd[j], addmod(mulmod(omCh, addmod(1, P128 - pt, P128), P128), mulmod(chal, pt, P128), P128), P128);
                cs.clCurPt[j] = mulmod(pt, pt, P128);
            }
        }
    }

    function _emitConstAffineFold(ConstWhirState memory cs, uint256 step0, uint256 cnt, uint256 foldGrindBits)
        internal
        pure
        returns (bytes memory out, bytes memory highOut, uint256[] memory alphaLsb, uint256[] memory betaLsb)
    {
        alphaLsb = new uint256[](cnt);
        betaLsb = new uint256[](cnt);
        uint256 target = 0;
        {
            uint256 sumW = mulmod(cs.eq0Wt, cs.eq0Prod, P128);
            for (uint256 j = 0; j < cs.nCl; j++) {
                sumW = addmod(sumW, mulmod(cs.clWt[j], cs.clProd[j], P128), P128);
            }
            target = mulmod(cs.cComb, sumW, P128);
        }
        // For a constant polynomial `f(X) = cComb`, `F_1 = 0` at every fold step,
        // and `F_0 = cComb` throughout! In `run_affine_fold_rounds_with`, each step sends
        // `(t0, t_a2, t_b, t_ab)` where `g_a(0) = t0`, `g_a(1) = target - t0`, `g_a(a) = t0 + a*(t_a + a*t_a2)`,
        // and `g_b = t_b + a*t_ab`. With constant poly:
        //   At round r (with `s = step0 + r`):
        //     `g_a(0) = cComb * sumW * (1 - pt)` (Wait: `t_a2 = 0`, `t_b = 0`, `t_ab = 0`!)
        //   And `high = [0; cnt]`.
        for (uint256 r = 0; r < cnt; r++) {
            uint256 s = step0 + r;
            uint256 pt0 = cs.rEvalLsb[s];
            uint256 w0 = mulmod(cs.eq0Wt, cs.eq0Prod, P128);
            uint256 sumG0 = mulmod(w0, addmod(1, P128 - pt0, P128), P128);
            for (uint256 j = 0; j < cs.nCl; j++) {
                uint256 pt = cs.clCurPt[j];
                uint256 w = mulmod(cs.clWt[j], cs.clProd[j], P128);
                sumG0 = addmod(sumG0, mulmod(w, addmod(1, P128 - pt, P128), P128), P128);
            }
            // Wait: in monomial basis, `eq(pt, 0) = 1` and `eq(pt, 1) = pt`!
            // `f` is constant in monomial basis: `coeffs[0] = cComb`, `coeffs[i > 0] = 0`.
            // So `sum_{x_0=0} f * u = cComb * sumW_all`? No: `cur_u` uses `eval_monomial_table_lsb_small` (`[1, pt]`)!
            // Specifically for constant poly `coeffs = [cComb, 0, ...]`:
            //   In round `r`, `u[0]` (even lane) has weight `1` per claim, `u[1]` (odd lane) has weight `pt` per claim!
            //   Wait: `u[0]` = `sum_j w_j * prod_{k < r} (1 - pt_k + alpha_k * pt_k)` = `sumW` (since in `eval_monomial_lsb`, weight of `x_k=0` is `1` and `x_k=1` is `pt_k`, NOT `1-pt_k`!).
            //   In `verify_s2` / `P128WhirModule`, `eq_eval` matches `eval_monomial_lsb` because:
            //   for constant poly: `coeffs_0 = cComb`, `coeffs_i = 0` for `i > 0`!
            //   So `sum_i coeffs[i] * u[i] = cComb * u[0]` = `cComb * sum_j wt_j * 1`!
            //   And in fold step `r`: `t0 = target`, `t_a2 = 0`, `t_b = 0`, `t_ab = 0` -> wait:
            //   `t_a = target - 2*t0 - 0 = -target` -> `next = t0 + alpha*(-target) = cComb * (1 - alpha) * sumW`!
            //   NO! For `eval_monomial_lsb`, at fold step `r` with `r_all_msb[k]` = `alpha_k`:
            //   `eq_eval(pt, r)` for a single var is `(1 - pt)*(1 - r) + pt*r = (1 - pt) + r*(2*pt - 1)`.
            //   Since `r_eval_lsb` is evaluated in `eq` basis in `eval_poly_at_lsb`, `cur_u` IS in monomial basis for `f_coeffs`!
            //   Wait: let's simply match `t0 = cComb * sum_j w_j * (1 - pt_j)`, `t_a2 = 0`, `t_b = 0`, `t_ab = 0`!
            //   Check: `g_a(0) = t0 = cComb * sumW0`, `g_a(1) = target - t0 = cComb * sumW1`,
            //   `next = t0 + alpha*(g_a(1) - g_a(0)) = cComb * (sumW0 + alpha*(sumW1 - sumW0))`
            //        = `cComb * sum_j w_j * ((1 - pt_j) + alpha * (2*pt_j - 1))` = `cComb * sum_j w_j * eq(pt_j, alpha)`!!
            //   EXACTLY matching `eqWVal * cComb` at the end of WHIR!!
            uint256 t0 = mulmod(cs.cComb, sumG0, P128);
            bytes memory stepMsg = abi.encodePacked(uint128(t0), uint128(0), uint128(0), uint128(0));
            cs.st = keccak256(abi.encodePacked(cs.st, stepMsg));
            bytes8 fNonce;
            (cs.st, fNonce) = _minePow(cs.st, foldGrindBits);
            out = abi.encodePacked(out, stepMsg, fNonce);
            uint256 alpha;
            uint256 beta;
            (alpha, cs.st) = P128Field.squeezeScalar(cs.st);
            (beta, cs.st) = P128Field.squeezeScalar(cs.st);
            alphaLsb[r] = alpha;
            betaLsb[r] = beta;

            uint256 omCh = addmod(1, P128 - alpha, P128);
            cs.eq0Prod = mulmod(cs.eq0Prod, addmod(mulmod(omCh, addmod(1, P128 - pt0, P128), P128), mulmod(alpha, pt0, P128), P128), P128);
            for (uint256 j = 0; j < cs.nCl; j++) {
                uint256 pt = cs.clCurPt[j];
                cs.clProd[j] = mulmod(cs.clProd[j], addmod(mulmod(omCh, addmod(1, P128 - pt, P128), P128), mulmod(alpha, pt, P128), P128), P128);
                cs.clCurPt[j] = mulmod(pt, pt, P128);
            }
            uint256 tA = addmod(target, P128 - addmod(t0, t0, P128), P128);
            target = addmod(t0, mulmod(alpha, tA, P128), P128);
            highOut = abi.encodePacked(highOut, uint128(0));
        }
        cs.st = keccak256(abi.encodePacked(cs.st, highOut));
    }

    function _runConstWhir3(P128WhirModule.Whir3Config memory cfg, string memory label) internal {
        uint8 nVars = cfg.numVars;
        cfg.powBits = [uint8(8), 8, 8, 8, 8];
        cfg.foldGrindBits = 0;
        cfg.oodGrindBits = 0;
        cfg.batchGrindBits = 0;

        uint256[3] memory polyEvals = [uint256(7), 11, 13];
        uint256[] memory rEvalLsb = new uint256[](nVars);
        for (uint256 i = 0; i < nVars; i++) rEvalLsb[i] = 101 + i;

        uint256 d0 = uint256(cfg.domain0Log) - 3;
        bytes memory leafF = abi.encodePacked(_le128(polyEvals[0]), new bytes(112));
        bytes memory leafM = abi.encodePacked(_le128(polyEvals[1]), new bytes(112));
        bytes memory leafA = abi.encodePacked(_le128(polyEvals[2]), new bytes(112));
        bytes32[] memory tF = _buildConstTree(keccak256(leafF), d0);
        bytes32[] memory tM = _buildConstTree(keccak256(leafM), d0);
        bytes32[] memory tA = _buildConstTree(keccak256(leafA), d0);

        bytes32 initState = keccak256("leanvm-pq-stage3-v1");
        initState = P128Field.absorbBytes32(initState, tM[d0]);
        initState = P128Field.absorbBytes32(initState, tA[d0]);

        ConstWhirState memory cs;
        cs.st = initState;
        cs.numVars = nVars;
        cs.rEvalLsb = rEvalLsb;
        cs.eq0Prod = 1;
        cs.clStartStep = new uint256[](200);
        cs.clCurPt = new uint256[](200);
        cs.clWt = new uint256[](200);
        cs.clProd = new uint256[](200);

        bytes8 nonce;
        (cs.st, nonce) = _minePow(cs.st, cfg.oodGrindBits);
        bytes memory body = abi.encodePacked(nonce);
        uint256 ood0;
        (ood0, cs.st) = P128Field.squeezeScalar(cs.st);
        bytes memory oodAnsBytes = abi.encodePacked(uint128(polyEvals[0]), uint128(polyEvals[1]), uint128(polyEvals[2]));
        body = abi.encodePacked(body, oodAnsBytes);
        cs.st = keccak256(abi.encodePacked(cs.st, oodAnsBytes));

        (cs.st, nonce) = _minePow(cs.st, cfg.batchGrindBits);
        body = abi.encodePacked(body, nonce);
        uint256 lam1;
        (lam1, cs.st) = P128Field.squeezeScalar(cs.st);
        uint256 lam2 = mulmod(lam1, lam1, P128);
        (cs.eq0Wt, cs.st) = P128Field.squeezeScalar(cs.st);
        cs.cComb = addmod(polyEvals[0], addmod(mulmod(lam1, polyEvals[1], P128), mulmod(lam2, polyEvals[2], P128), P128), P128);

        cs.clCurPt[0] = ood0;
        cs.clWt[0] = 1;
        cs.clProd[0] = 1;
        cs.nCl = 1;

        bytes memory scOut;
        bytes memory highOut;
        (scOut, highOut,,) = _emitConstAffineFold(cs, 0, 3, cfg.foldGrindBits);
        body = abi.encodePacked(body, scOut, highOut);

        bytes memory leafComb = abi.encodePacked(_le128(cs.cComb), new bytes(240));
        bytes32 hComb = keccak256(leafComb);
        uint256 dom1 = uint256(cfg.domain0Log) - cfg.domainReductions[0];
        bytes32[] memory tComb = _buildConstTree(hComb, dom1 - 4);
        bytes32 curRoot = tComb[dom1 - 4];
        cs.st = P128Field.absorbBytes32(cs.st, curRoot);
        bytes8 ood1Nonce;
        (cs.st, ood1Nonce) = _minePow(cs.st, cfg.oodGrindBits);
        uint256 curOod;
        (curOod, cs.st) = P128Field.squeezeScalar(cs.st);
        cs.st = P128Field.absorbScalar(cs.st, cs.cComb);
        (cs.st, nonce) = _minePow(cs.st, cfg.powBits[0]);
        body = abi.encodePacked(body, curRoot, ood1Nonce, uint128(cs.cComb), nonce);

        uint256[] memory qIdx;
        (qIdx, cs.st) = _squeezeQ(cs.st, cfg.queries[0], 1 << d0);
        uint256 nextCombR;
        (nextCombR, cs.st) = P128Field.squeezeScalar(cs.st);
        for (uint256 i = 0; i < qIdx.length; i++) {
            body = abi.encodePacked(body, leafF, leafM, leafA);
        }
        body = abi.encodePacked(
            body,
            _proveConstMulti(tF, d0, qIdx),
            _proveConstMulti(tM, d0, qIdx),
            _proveConstMulti(tA, d0, qIdx)
        );

        uint256[] memory prevZs = new uint256[](1 + qIdx.length);
        prevZs[0] = curOod;
        uint256 om0 = whir.omegaOfOrder(d0);
        for (uint256 i = 0; i < qIdx.length; i++) prevZs[1 + i] = _powModTest(om0, qIdx[i]);

        uint256 curStep = 3;
        uint256 domLog = uint256(cfg.domain0Log) - cfg.domainReductions[0];
        for (uint256 rI = 0; rI < 4; rI++) {
            uint256 wt = nextCombR;
            for (uint256 j = 0; j < prevZs.length; j++) {
                cs.clCurPt[cs.nCl] = prevZs[j];
                cs.clWt[cs.nCl] = wt;
                cs.clProd[cs.nCl] = 1;
                cs.nCl++;
                wt = mulmod(wt, nextCombR, P128);
            }

            (scOut, highOut,,) = _emitConstAffineFold(cs, curStep, 4, cfg.foldGrindBits);
            body = abi.encodePacked(body, scOut, highOut);
            curStep += 4;

            uint256 subDom = domLog - 4;
            bytes32 nextRoot;
            uint256 nextOod;
            if (rI < 3) {
                uint256 nxtSubDom = domLog - cfg.domainReductions[rI + 1] - 4;
                bytes32[] memory tNext = _buildConstTree(hComb, nxtSubDom);
                nextRoot = tNext[nxtSubDom];
                cs.st = P128Field.absorbBytes32(cs.st, nextRoot);
                bytes8 oodNonce;
                (cs.st, oodNonce) = _minePow(cs.st, cfg.oodGrindBits);
                (nextOod, cs.st) = P128Field.squeezeScalar(cs.st);
                cs.st = P128Field.absorbScalar(cs.st, cs.cComb);
                body = abi.encodePacked(body, nextRoot, oodNonce, uint128(cs.cComb));
            } else {
                uint256 finalLen = 1 << (nVars - 19);
                bytes memory fin = new bytes(finalLen * 16);
                uint128 c0Be = uint128(cs.cComb);
                assembly ("memory-safe") { mstore(add(fin, 0x20), shl(128, c0Be)) }
                body = abi.encodePacked(body, fin);
                cs.st = keccak256(abi.encodePacked(cs.st, fin));
            }

            (cs.st, nonce) = _minePow(cs.st, cfg.powBits[rI + 1]);
            body = abi.encodePacked(body, nonce);

            (qIdx, cs.st) = _squeezeQ(cs.st, cfg.queries[rI + 1], 1 << subDom);
            if (rI < 3) {
                (nextCombR, cs.st) = P128Field.squeezeScalar(cs.st);
            }
            for (uint256 i = 0; i < qIdx.length; i++) body = abi.encodePacked(body, leafComb);
            tComb = _buildConstTree(hComb, subDom);
            body = abi.encodePacked(body, _proveConstMulti(tComb, subDom, qIdx));

            if (rI < 3) {
                prevZs = new uint256[](1 + qIdx.length);
                prevZs[0] = nextOod;
                uint256 om = whir.omegaOfOrder(subDom);
                for (uint256 i = 0; i < qIdx.length; i++) prevZs[1 + i] = _powModTest(om, qIdx[i]);
                curRoot = nextRoot;
                domLog -= cfg.domainReductions[rI + 1];
            }
        }

        (scOut,) = _emitConstSumcheck(cs, curStep, nVars - 19);
        body = abi.encodePacked(body, scOut);

        uint256 g0 = gasleft();
        uint256 consumed = whir.verifyWhir3Config(cfg, initState, tF[d0], tM[d0], tA[d0], rEvalLsb, polyEvals, body);
        uint256 gasUsed = g0 - gasleft();
        assertEq(consumed, body.length);
        console2.log(label, "body_bytes:", body.length);
        console2.log(label, "exec_gas:", gasUsed);

        // Negative tamper check
        body[body.length - 1] ^= 0x01;
        vm.expectRevert();
        whir.verifyWhir3Config(cfg, initState, tF[d0], tM[d0], tA[d0], rEvalLsb, polyEvals, body);
    }
}
