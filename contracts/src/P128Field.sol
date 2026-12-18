// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

/// @title P128Field — Pure-Yul 128-bit Solinas Prime Field (p = 2^128 - 9*2^32 + 1), Keccak-256 Transcript & Sumcheck
/// @notice Zero extension field, zero elliptic curves, zero pairings, zero Poseidon, zero precompiles 0x05..0x08.
///         Uses native 8-gas EVM `mulmod`/`addmod` and pure-Yul addition-chain inversion for P128 - 2.
///         Calldata scalar encoding: 16 B big-endian (`shr(128, calldataload(off))`).
///         Merkle leaf encoding: raw 16 B little-endian words hashed directly with Keccak-256.
library P128Field {
    uint256 internal constant P128 = 0xfffffffffffffffffffffff700000001;
    uint256 internal constant C_SOLINAS = 0x8ffffffff; // 2^128 - P128
    uint256 internal constant MASK64 = 0xffffffffffffffff;
    uint256 internal constant MASK128 = 0xffffffffffffffffffffffffffffffff;

    uint256 internal constant INV2 = 0x7ffffffffffffffffffffffb80000001;
    uint256 internal constant INV_FACT_2 = 0x7ffffffffffffffffffffffb80000001;
    uint256 internal constant INV_FACT_3 = 0x2aaaaaaaaaaaaaaaaaaaaaa92aaaaaab;
    uint256 internal constant INV_FACT_4 = 0x4aaaaaaaaaaaaaaaaaaaaaa80aaaaaab;
    uint256 internal constant INV_FACT_5 = 0xdbbbbbbbbbbbbbbbbbbbbbb402222223;
    uint256 internal constant INV_FACT_6 = 0x4f49f49f49f49f49f49f49f1d5b05b06;
    uint256 internal constant INV_FACT_7 = 0x2fe5fe5fe5fe5fe5fe5fe5fcb0d00d01;
    uint256 internal constant INV_FACT_8 = 0xe5fcbfcbfcbfcbfcbfcbfcb7b61a01a1;
    uint256 internal constant INV_FACT_13 = 0x81cf57bdcd3b1fe454cf8ecec82589c9;

    // 12 bits per signed Barycentric weight (bit 11 = sign, bits 0..10 = C(d, j)) for d = 3..8, 13
    uint256 private constant WPACK_3 = 0x1803003801;
    uint256 private constant WPACK_4 = 0x1804006804001;
    uint256 private constant WPACK_5 = 0x180500a80a005801;
    uint256 private constant WPACK_6 = 0x180600f81400f806001;
    uint256 private constant WPACK_7 = 0x1807015823023815007801;
    uint256 private constant WPACK_8 = 0x180801c83804683801c808001;
    uint256 private constant WPACK_13 = 0x00180d04e91e2cbd076b4eb4507acb11e84e00d801;

    error InvalidFieldElement();
    error InvalidProof();

    function add(uint256 a, uint256 b) internal pure returns (uint256 r) {
        assembly ("memory-safe") {
            r := addmod(a, b, P128)
        }
    }

    function sub(uint256 a, uint256 b) internal pure returns (uint256 r) {
        assembly ("memory-safe") {
            r := addmod(a, sub(P128, mod(b, P128)), P128)
        }
    }

    function neg(uint256 a) internal pure returns (uint256 r) {
        assembly ("memory-safe") {
            r := mod(sub(P128, mod(a, P128)), P128)
        }
    }

    function oneMinus(uint256 a) internal pure returns (uint256 r) {
        assembly ("memory-safe") {
            r := addmod(1, sub(P128, mod(a, P128)), P128)
        }
    }

    function mul(uint256 a, uint256 b) internal pure returns (uint256 r) {
        assembly ("memory-safe") {
            r := mulmod(a, b, P128)
        }
    }

    function sqr(uint256 a) internal pure returns (uint256 r) {
        assembly ("memory-safe") {
            r := mulmod(a, a, P128)
        }
    }

    /// @notice Pure-Yul addition chain for P128 - 2 = 0xfffffffffffffffffffffff6ffffffff = ((2^92-1) << 36) | 0x6ffffffff
    ///         Reverts InvalidFieldElement() on x == 0 or x >= P128. Zero MODEXP precompile.
    function inv(uint256 x) internal pure returns (uint256 res) {
        if (x == 0 || x >= P128) revert InvalidFieldElement();
        assembly ("memory-safe") {
            let x2 := mulmod(mulmod(x, x, P128), x, P128) // 2^2 - 1
            let x4 := mulmod(x2, x2, P128)
            x4 := mulmod(x4, x4, P128)
            x4 := mulmod(x4, x2, P128) // 2^4 - 1

            let x8 := x4
            for { let i := 0 } lt(i, 4) { i := add(i, 1) } { x8 := mulmod(x8, x8, P128) }
            x8 := mulmod(x8, x4, P128) // 2^8 - 1

            let x16 := x8
            for { let i := 0 } lt(i, 8) { i := add(i, 1) } { x16 := mulmod(x16, x16, P128) }
            x16 := mulmod(x16, x8, P128) // 2^16 - 1

            let x32 := x16
            for { let i := 0 } lt(i, 16) { i := add(i, 1) } { x32 := mulmod(x32, x32, P128) }
            x32 := mulmod(x32, x16, P128) // 2^32 - 1

            let x64 := x32
            for { let i := 0 } lt(i, 32) { i := add(i, 1) } { x64 := mulmod(x64, x64, P128) }
            x64 := mulmod(x64, x32, P128) // 2^64 - 1

            let x80 := x64
            for { let i := 0 } lt(i, 16) { i := add(i, 1) } { x80 := mulmod(x80, x80, P128) }
            x80 := mulmod(x80, x16, P128) // 2^80 - 1

            let x88 := x80
            for { let i := 0 } lt(i, 8) { i := add(i, 1) } { x88 := mulmod(x88, x88, P128) }
            x88 := mulmod(x88, x8, P128) // 2^88 - 1

            let x92 := x88
            for { let i := 0 } lt(i, 4) { i := add(i, 1) } { x92 := mulmod(x92, x92, P128) }
            x92 := mulmod(x92, x4, P128) // 2^92 - 1

            // ((2^92 - 1) << 3 + 3) << 1 = ((2^92 - 1) << 4) | 6
            let t := x92
            for { let i := 0 } lt(i, 3) { i := add(i, 1) } { t := mulmod(t, t, P128) }
            t := mulmod(t, x2, P128)
            t := mulmod(t, t, P128)
            for { let i := 0 } lt(i, 32) { i := add(i, 1) } { t := mulmod(t, t, P128) }
            res := mulmod(t, x32, P128)
        }
    }

    /// @notice Montgomery batch inversion in-place for `arr[0..len]`
    function batchInv(uint256[] memory arr, uint256 len) internal pure {
        if (len == 0) return;
        uint256[] memory pref = new uint256[](len);
        uint256 acc = 1;
        assembly ("memory-safe") {
            let pArr := add(arr, 0x20)
            let pPref := add(pref, 0x20)
            for { let i := 0 } lt(i, len) { i := add(i, 1) } {
                let off := shl(5, i)
                let cur := mload(add(pArr, off))
                mstore(add(pPref, off), acc)
                acc := mulmod(acc, cur, P128)
            }
        }
        uint256 invAcc = inv(acc);
        assembly ("memory-safe") {
            let pArr := add(arr, 0x20)
            let pPref := add(pref, 0x20)
            for { let i := len } gt(i, 0) { } {
                i := sub(i, 1)
                let off := shl(5, i)
                let cur := mload(add(pArr, off))
                mstore(add(pArr, off), mulmod(invAcc, mload(add(pPref, off)), P128))
                invAcc := mulmod(invAcc, cur, P128)
            }
        }
    }

    function bswap64(uint256 x) internal pure returns (uint256 y) {
        assembly ("memory-safe") {
            y := or(shl(8, and(x, 0x00ff00ff00ff00ff)), and(shr(8, x), 0x00ff00ff00ff00ff))
            y := or(shl(16, and(y, 0x0000ffff0000ffff)), and(shr(16, y), 0x0000ffff0000ffff))
            y := or(shl(32, and(y, 0xffffffff)), shr(32, y))
        }
    }

    /// @notice Byte-swap two packed 16-byte LE elements in a 256-bit word into two 128-bit BE values
    function bswap128x2(uint256 w) internal pure returns (uint256 a0, uint256 a1) {
        assembly ("memory-safe") {
            let y := or(
                shl(8, and(w, 0x00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff)),
                and(shr(8, w), 0x00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff)
            )
            y := or(
                shl(16, and(y, 0x0000ffff0000ffff0000ffff0000ffff0000ffff0000ffff0000ffff0000ffff)),
                and(shr(16, y), 0x0000ffff0000ffff0000ffff0000ffff0000ffff0000ffff0000ffff0000ffff)
            )
            y := or(
                shl(32, and(y, 0x00000000ffffffff00000000ffffffff00000000ffffffff00000000ffffffff)),
                and(shr(32, y), 0x00000000ffffffff00000000ffffffff00000000ffffffff00000000ffffffff)
            )
            y := or(
                shl(64, and(y, 0x0000000000000000ffffffffffffffff0000000000000000ffffffffffffffff)),
                and(shr(64, y), 0x0000000000000000ffffffffffffffff0000000000000000ffffffffffffffff)
            )
            // After 128-bit bswap within each 128-bit lane: high lane is LE[0..16] swapped -> a0!
            a0 := shr(128, y)
            a1 := and(y, MASK128)
        }
    }

    function readScalar(bytes calldata proof, uint256 off) internal pure returns (uint256 v, uint256 nextOff) {
        bool bad;
        assembly ("memory-safe") {
            v := shr(128, calldataload(add(proof.offset, off)))
            bad := iszero(lt(v, P128))
            nextOff := add(off, 16)
        }
        if (bad) revert InvalidFieldElement();
    }

    function readBytes32(bytes calldata proof, uint256 off) internal pure returns (bytes32 v, uint256 nextOff) {
        assembly ("memory-safe") {
            v := calldataload(add(proof.offset, off))
            nextOff := add(off, 32)
        }
    }

    function readU16(bytes calldata proof, uint256 off) internal pure returns (uint256 v, uint256 nextOff) {
        assembly ("memory-safe") {
            v := shr(240, calldataload(add(proof.offset, off)))
            nextOff := add(off, 2)
        }
    }

    function readU64(bytes calldata proof, uint256 off) internal pure returns (uint64 v, uint256 nextOff) {
        assembly ("memory-safe") {
            v := shr(192, calldataload(add(proof.offset, off)))
            nextOff := add(off, 8)
        }
    }

    function absorbBytes32(bytes32 state, bytes32 val) internal pure returns (bytes32 next) {
        assembly ("memory-safe") {
            mstore(0x00, state)
            mstore(0x20, val)
            next := keccak256(0x00, 0x40)
        }
    }

    function absorbScalar(bytes32 state, uint256 s) internal pure returns (bytes32 next) {
        assembly ("memory-safe") {
            mstore(0x00, state)
            mstore(0x20, shl(128, s))
            next := keccak256(0x00, 48)
        }
    }

    function absorbCalldataRange(bytes32 state, bytes calldata proof, uint256 off, uint256 count)
        internal
        pure
        returns (bytes32 next)
    {
        if (count == 0) return state;
        assembly ("memory-safe") {
            let ptr := mload(0x40)
            mstore(ptr, state)
            let byteLen := shl(4, count)
            calldatacopy(add(ptr, 0x20), add(proof.offset, off), byteLen)
            next := keccak256(ptr, add(32, byteLen))
        }
    }

    function readAndAbsorbP128(bytes32 state, bytes calldata proof, uint256 off, uint256 count)
        internal
        pure
        returns (uint256 arrOff, bytes32 nextState, uint256 nextOff)
    {
        if (count == 0) return (off, state, off);
        arrOff = off;
        nextOff = off + count * 16;
        bool bad;
        assembly ("memory-safe") {
            let ptr := mload(0x40)
            mstore(ptr, state)
            let dst := add(ptr, 0x20)
            let byteLen := shl(4, count)
            calldatacopy(dst, add(proof.offset, off), byteLen)
            let words := shr(1, add(count, 1))
            for { let i := 0 } lt(i, words) { i := add(i, 1) } {
                let w := mload(add(dst, shl(5, i)))
                if iszero(lt(shr(128, w), P128)) {
                    bad := 1
                    break
                }
                if lt(add(shl(1, i), 1), count) {
                    if iszero(lt(and(w, MASK128), P128)) {
                        bad := 1
                        break
                    }
                }
            }
            nextState := keccak256(ptr, add(32, byteLen))
        }
        if (bad) revert InvalidFieldElement();
    }

    function squeezeBytes32(bytes32 state) internal pure returns (bytes32 nextState) {
        assembly ("memory-safe") {
            mstore(0x00, state)
            nextState := keccak256(0x00, 0x20)
        }
    }

    function squeezeScalar(bytes32 state) internal pure returns (uint256 s, bytes32 nextState) {
        assembly ("memory-safe") {
            mstore(0x00, state)
            nextState := keccak256(0x00, 0x20)
            s := mod(nextState, P128)
        }
    }

    function squeezeScalars(bytes32 state, uint256 n)
        internal
        pure
        returns (uint256[] memory out, bytes32 nextState)
    {
        out = new uint256[](n);
        bytes32 st = state;
        assembly ("memory-safe") {
            let dst := add(out, 0x20)
            for { let i := 0 } lt(i, n) { i := add(i, 1) } {
                mstore(0x00, st)
                st := keccak256(0x00, 0x20)
                mstore(add(dst, shl(5, i)), mod(st, P128))
            }
        }
        nextState = st;
    }

    function squeezePowers(bytes32 state, uint256 n)
        internal
        pure
        returns (uint256[] memory out, bytes32 nextState)
    {
        uint256 r;
        (r, nextState) = squeezeScalar(state);
        out = new uint256[](n);
        if (n == 0) return (out, nextState);
        assembly ("memory-safe") {
            let dst := add(out, 0x20)
            let cur := 1
            for { let i := 0 } lt(i, n) { i := add(i, 1) } {
                mstore(add(dst, shl(5, i)), cur)
                cur := mulmod(cur, r, P128)
            }
        }
    }

    function verifyPow(bytes32 state, bytes calldata proof, uint256 off, uint256 powBits)
        internal
        pure
        returns (bytes32 nextState, uint256 nextOff)
    {
        nextOff = off + 8;
        uint256 h0;
        assembly ("memory-safe") {
            mstore(0x00, state)
            mstore(0x20, calldataload(add(proof.offset, off)))
            nextState := keccak256(0x00, 40)
            let x := shr(192, nextState)
            let y := or(shl(8, and(x, 0x00ff00ff00ff00ff)), and(shr(8, x), 0x00ff00ff00ff00ff))
            y := or(shl(16, and(y, 0x0000ffff0000ffff)), and(shr(16, y), 0x0000ffff0000ffff))
            h0 := or(shl(32, and(y, 0xffffffff)), shr(32, y))
        }
        if (powBits != 0) {
            uint256 mask = (uint256(1) << powBits) - 1;
            if ((h0 & mask) != 0) revert InvalidProof();
        }
    }

    /// @notice Zero-bswap raw 16B LE leaf hash: hashes `16 * nElems` bytes directly from calldata
    function hashLe128Leaf(bytes calldata proof, uint256 off, uint256 nElems) internal pure returns (bytes32 h) {
        assembly ("memory-safe") {
            let ptr := mload(0x40)
            let byteLen := shl(4, nElems)
            calldatacopy(ptr, add(proof.offset, off), byteLen)
            h := keccak256(ptr, byteLen)
        }
    }

    function eqEval(uint256[] memory a, uint256[] memory b, uint256 len) internal pure returns (uint256 acc) {
        acc = 1;
        assembly ("memory-safe") {
            let pa := add(a, 0x20)
            let pb := add(b, 0x20)
            for { let i := 0 } lt(i, len) { i := add(i, 1) } {
                let ai := mload(add(pa, shl(5, i)))
                let bi := mload(add(pb, shl(5, i)))
                let omA := sub(add(P128, 1), ai)
                let twoAm1 := add(add(ai, ai), sub(P128, 1))
                acc := mulmod(acc, add(omA, mulmod(bi, twoAm1, P128)), P128)
            }
        }
    }

    function evalEqLsb(uint256[] memory r, uint256 scale) internal pure returns (uint256[] memory eqArr) {
        uint256 n = r.length;
        uint256 sz = 1 << n;
        eqArr = new uint256[](sz);
        eqArr[0] = scale;
        assembly ("memory-safe") {
            let peq := add(eqArr, 0x20)
            let pr := add(r, 0x20)
            for { let b := 0 } lt(b, n) { b := add(b, 1) } {
                let rb := mload(add(pr, shl(5, b)))
                let omr := sub(add(P128, 1), rb)
                let step := shl(b, 1)
                for { let j := 0 } lt(j, step) { j := add(j, 1) } {
                    let pj := add(peq, shl(5, j))
                    let v := mload(pj)
                    mstore(pj, mulmod(v, omr, P128))
                    mstore(add(pj, shl(5, step)), mulmod(v, rb, P128))
                }
            }
        }
    }

    function verifySumcheckDeg2(bytes32 state, bytes calldata proof, uint256 off, uint256 target)
        internal
        pure
        returns (uint256 nextTarget, uint256 r, bytes32 nextState, uint256 nextOff)
    {
        nextOff = off + 32;
        bool bad;
        assembly ("memory-safe") {
            let w := calldataload(add(proof.offset, off))
            let g0 := shr(128, w)
            let g2 := and(w, MASK128)
            if or(iszero(lt(g0, P128)), iszero(lt(g2, P128))) { bad := 1 }

            mstore(0x00, state)
            mstore(0x20, w)
            mstore(0x00, keccak256(0x00, 0x40))
            nextState := keccak256(0x00, 0x20)
            r := mod(nextState, P128)

            let s1 := sub(add(target, P128), g0)
            let c2 := mulmod(add(add(g2, g0), sub(shl(2, P128), shl(1, s1))), INV2, P128)
            let d1 := add(s1, sub(P128, g0))
            let acc := add(d1, mulmod(add(r, sub(P128, 1)), c2, P128))
            nextTarget := addmod(mulmod(acc, r, P128), g0, P128)
        }
        if (bad) revert InvalidFieldElement();
    }

    function verifySumcheckDeg2BatchPtr(
        bytes32 state,
        bytes calldata proof,
        uint256 off,
        uint256 count,
        uint256 target,
        uint256 dstPtr
    ) internal pure returns (uint256 nextTarget, bytes32 nextState, uint256 nextOff) {
        nextOff = off + count * 32;
        bool bad;
        assembly ("memory-safe") {
            let cd := add(proof.offset, off)
            for { let rnd := 0 } lt(rnd, count) { rnd := add(rnd, 1) } {
                let w := calldataload(cd)
                cd := add(cd, 32)
                let g0 := shr(128, w)
                let g2 := and(w, MASK128)
                if or(iszero(lt(g0, P128)), iszero(lt(g2, P128))) {
                    bad := 1
                    break
                }
                mstore(0x00, state)
                mstore(0x20, w)
                mstore(0x00, keccak256(0x00, 0x40))
                state := keccak256(0x00, 0x20)
                let r := mod(state, P128)
                mstore(add(dstPtr, shl(5, rnd)), r)

                let s1 := sub(add(target, P128), g0)
                let c2 := mulmod(add(add(g2, g0), sub(shl(2, P128), shl(1, s1))), INV2, P128)
                let d1 := add(s1, sub(P128, g0))
                let acc := add(d1, mulmod(add(r, sub(P128, 1)), c2, P128))
                target := addmod(mulmod(acc, r, P128), g0, P128)
            }
            nextTarget := target
            nextState := state
        }
        if (bad) revert InvalidFieldElement();
    }

    function verifySumcheckDeg3BatchPtr(
        bytes32 state,
        bytes calldata proof,
        uint256 off,
        uint256 count,
        uint256 target,
        uint256 dstPtr
    ) internal pure returns (uint256 nextTarget, bytes32 nextState, uint256 nextOff) {
        nextOff = off + count * 48;
        bool bad;
        assembly ("memory-safe") {
            let cd := add(proof.offset, off)
            let buf := mload(0x40)
            let inv2 := INV2
            let inv6 := INV_FACT_3
            let fourP := shl(2, P128)
            for { let rnd := 0 } lt(rnd, count) { rnd := add(rnd, 1) } {
                let w0 := calldataload(cd)
                let w1 := calldataload(add(cd, 32))
                cd := add(cd, 48)
                let s0 := shr(128, w0)
                let s2 := and(w0, MASK128)
                let s3 := shr(128, w1)
                if or(or(iszero(lt(s0, P128)), iszero(lt(s2, P128))), iszero(lt(s3, P128))) {
                    bad := 1
                    break
                }
                mstore(buf, state)
                mstore(add(buf, 32), w0)
                mstore(add(buf, 64), w1)
                mstore(0x00, keccak256(buf, 80))
                state := keccak256(0x00, 0x20)
                let r := mod(state, P128)
                mstore(add(dstPtr, shl(5, rnd)), r)

                let s1 := sub(add(target, P128), s0)
                let c3 := mulmod(add(add(s3, mul(3, s1)), sub(fourP, add(mul(3, s2), s0))), inv6, P128)
                let c2 := mulmod(add(add(s2, s0), sub(fourP, shl(1, s1))), inv2, P128)
                let d1 := add(s1, sub(P128, s0))
                let acc := add(c2, mulmod(add(r, sub(P128, 2)), c3, P128))
                acc := add(d1, mulmod(add(r, sub(P128, 1)), acc, P128))
                target := addmod(s0, mulmod(r, acc, P128), P128)
            }
            nextTarget := target
            nextState := state
        }
        if (bad) revert InvalidFieldElement();
    }

    function verifySumcheckDeg4BatchPtr(
        bytes32 state,
        bytes calldata proof,
        uint256 off,
        uint256 count,
        uint256 target,
        uint256 dstPtr
    ) internal pure returns (uint256 nextTarget, bytes32 nextState, uint256 nextOff) {
        nextOff = off + count * 64;
        bool bad;
        assembly ("memory-safe") {
            let cd := add(proof.offset, off)
            let buf := mload(0x40)
            for { let rnd := 0 } lt(rnd, count) { rnd := add(rnd, 1) } {
                let w0 := calldataload(cd)
                let w1 := calldataload(add(cd, 32))
                cd := add(cd, 64)
                let y0 := shr(128, w0)
                let y2 := and(w0, MASK128)
                let y3 := shr(128, w1)
                let y4 := and(w1, MASK128)
                if or(or(iszero(lt(y0, P128)), iszero(lt(y2, P128))), or(iszero(lt(y3, P128)), iszero(lt(y4, P128)))) {
                    bad := 1
                    break
                }
                mstore(buf, state)
                mstore(add(buf, 32), w0)
                mstore(add(buf, 64), w1)
                mstore(0x00, keccak256(buf, 96))
                state := keccak256(0x00, 0x20)
                let r := mod(state, P128)
                mstore(add(dstPtr, shl(5, rnd)), r)

                let y1 := addmod(target, sub(P128, y0), P128)
                y4 := add(y4, sub(P128, y3))
                y3 := add(y3, sub(P128, y2))
                y2 := add(y2, sub(P128, y1))
                y1 := add(y1, sub(P128, y0))

                let twoP := shl(1, P128)
                y4 := add(y4, sub(twoP, y3))
                y3 := add(y3, sub(twoP, y2))
                y2 := add(y2, sub(twoP, y1))

                let fourP := shl(2, P128)
                y4 := add(y4, sub(fourP, y3))
                y3 := add(y3, sub(fourP, y2))

                y4 := add(y4, sub(shl(3, P128), y3))

                let acc := add(mul(4, y3), mulmod(y4, add(r, sub(P128, 3)), P128))
                acc := add(mul(12, y2), mulmod(acc, add(r, sub(P128, 2)), P128))
                acc := add(mul(24, y1), mulmod(acc, add(r, sub(P128, 1)), P128))
                acc := add(mul(24, y0), mulmod(acc, r, P128))
                target := mulmod(acc, INV_FACT_4, P128)
            }
            nextTarget := target
            nextState := state
        }
        if (bad) revert InvalidFieldElement();
    }

    function verifySumcheckDeg5BatchPtr(
        bytes32 state,
        bytes calldata proof,
        uint256 off,
        uint256 count,
        uint256 target,
        uint256 dstPtr
    ) internal pure returns (uint256 nextTarget, bytes32 nextState, uint256 nextOff) {
        nextOff = off + count * 80;
        bool bad;
        assembly ("memory-safe") {
            let cd := add(proof.offset, off)
            let buf := mload(0x40)
            for { let rnd := 0 } lt(rnd, count) { rnd := add(rnd, 1) } {
                let y0 := 0
                let y2 := 0
                let y3 := 0
                let y4 := 0
                let y5 := 0
                {
                    let w0 := calldataload(cd)
                    let w1 := calldataload(add(cd, 32))
                    let w2 := calldataload(add(cd, 64))
                    cd := add(cd, 80)
                    y0 := shr(128, w0)
                    y2 := and(w0, MASK128)
                    y3 := shr(128, w1)
                    y4 := and(w1, MASK128)
                    y5 := shr(128, w2)
                    if or(
                        or(or(iszero(lt(y0, P128)), iszero(lt(y2, P128))), or(iszero(lt(y3, P128)), iszero(lt(y4, P128)))),
                        iszero(lt(y5, P128))
                    ) {
                        bad := 1
                        break
                    }
                    mstore(buf, state)
                    mstore(add(buf, 32), w0)
                    mstore(add(buf, 64), w1)
                    mstore(add(buf, 96), w2)
                    mstore(0x00, keccak256(buf, 112))
                    state := keccak256(0x00, 0x20)
                }
                let r := mod(state, P128)
                mstore(add(dstPtr, shl(5, rnd)), r)

                let y1 := addmod(target, sub(P128, y0), P128)
                y5 := add(y5, sub(P128, y4))
                y4 := add(y4, sub(P128, y3))
                y3 := add(y3, sub(P128, y2))
                y2 := add(y2, sub(P128, y1))
                y1 := add(y1, sub(P128, y0))

                let pad := shl(1, P128)
                y5 := add(y5, sub(pad, y4))
                y4 := add(y4, sub(pad, y3))
                y3 := add(y3, sub(pad, y2))
                y2 := add(y2, sub(pad, y1))

                pad := shl(2, P128)
                y5 := add(y5, sub(pad, y4))
                y4 := add(y4, sub(pad, y3))
                y3 := add(y3, sub(pad, y2))

                pad := shl(3, P128)
                y5 := add(y5, sub(pad, y4))
                y4 := add(y4, sub(pad, y3))

                y5 := add(y5, sub(shl(4, P128), y4))

                let acc := add(mul(5, y4), mulmod(y5, add(r, sub(P128, 4)), P128))
                acc := add(mul(20, y3), mulmod(acc, add(r, sub(P128, 3)), P128))
                acc := add(mul(60, y2), mulmod(acc, add(r, sub(P128, 2)), P128))
                acc := add(mul(120, y1), mulmod(acc, add(r, sub(P128, 1)), P128))
                acc := add(mul(120, y0), mulmod(acc, r, P128))
                target := mulmod(acc, INV_FACT_5, P128)
            }
            nextTarget := target
            nextState := state
        }
        if (bad) revert InvalidFieldElement();
    }

    function verifySumcheckDeg6BatchPtr(
        bytes32 state,
        bytes calldata proof,
        uint256 off,
        uint256 count,
        uint256 target,
        uint256 dstPtr
    ) internal pure returns (uint256 nextTarget, bytes32 nextState, uint256 nextOff) {
        nextOff = off + count * 96;
        bool bad;
        assembly ("memory-safe") {
            let cd := add(proof.offset, off)
            let buf := mload(0x40)
            for { let rnd := 0 } lt(rnd, count) { rnd := add(rnd, 1) } {
                let y0 := 0
                let y2 := 0
                let y3 := 0
                let y4 := 0
                let y5 := 0
                let y6 := 0
                {
                    let w0 := calldataload(cd)
                    let w1 := calldataload(add(cd, 32))
                    let w2 := calldataload(add(cd, 64))
                    cd := add(cd, 96)
                    y0 := shr(128, w0)
                    y2 := and(w0, MASK128)
                    y3 := shr(128, w1)
                    y4 := and(w1, MASK128)
                    y5 := shr(128, w2)
                    y6 := and(w2, MASK128)
                    if or(
                        or(or(iszero(lt(y0, P128)), iszero(lt(y2, P128))), or(iszero(lt(y3, P128)), iszero(lt(y4, P128)))),
                        or(iszero(lt(y5, P128)), iszero(lt(y6, P128)))
                    ) {
                        bad := 1
                        break
                    }
                    mstore(buf, state)
                    mstore(add(buf, 32), w0)
                    mstore(add(buf, 64), w1)
                    mstore(add(buf, 96), w2)
                    mstore(0x00, keccak256(buf, 128))
                    state := keccak256(0x00, 0x20)
                }
                let r := mod(state, P128)
                mstore(add(dstPtr, shl(5, rnd)), r)

                let y1 := addmod(target, sub(P128, y0), P128)
                y6 := add(y6, sub(P128, y5))
                y5 := add(y5, sub(P128, y4))
                y4 := add(y4, sub(P128, y3))
                y3 := add(y3, sub(P128, y2))
                y2 := add(y2, sub(P128, y1))
                y1 := add(y1, sub(P128, y0))

                let pad := shl(1, P128)
                y6 := add(y6, sub(pad, y5))
                y5 := add(y5, sub(pad, y4))
                y4 := add(y4, sub(pad, y3))
                y3 := add(y3, sub(pad, y2))
                y2 := add(y2, sub(pad, y1))

                pad := shl(2, P128)
                y6 := add(y6, sub(pad, y5))
                y5 := add(y5, sub(pad, y4))
                y4 := add(y4, sub(pad, y3))
                y3 := add(y3, sub(pad, y2))

                pad := shl(3, P128)
                y6 := add(y6, sub(pad, y5))
                y5 := add(y5, sub(pad, y4))
                y4 := add(y4, sub(pad, y3))

                pad := shl(4, P128)
                y6 := add(y6, sub(pad, y5))
                y5 := add(y5, sub(pad, y4))

                y6 := add(y6, sub(shl(5, P128), y5))

                let acc := add(mul(6, y5), mulmod(y6, add(r, sub(P128, 5)), P128))
                acc := add(mul(30, y4), mulmod(acc, add(r, sub(P128, 4)), P128))
                acc := add(mul(120, y3), mulmod(acc, add(r, sub(P128, 3)), P128))
                acc := add(mul(360, y2), mulmod(acc, add(r, sub(P128, 2)), P128))
                acc := add(mul(720, y1), mulmod(acc, add(r, sub(P128, 1)), P128))
                acc := add(mul(720, y0), mulmod(acc, r, P128))
                target := mulmod(acc, INV_FACT_6, P128)
            }
            nextTarget := target
            nextState := state
        }
        if (bad) revert InvalidFieldElement();
    }

    function verifySumcheckBatchPtr(
        bytes32 state,
        bytes calldata proof,
        uint256 off,
        uint256 d,
        uint256 count,
        uint256 target,
        uint256 dstPtr
    ) internal pure returns (uint256 nextTarget, bytes32 nextState, uint256 nextOff) {
        if (d == 2) {
            return verifySumcheckDeg2BatchPtr(state, proof, off, count, target, dstPtr);
        }
        if (d == 3) {
            return verifySumcheckDeg3BatchPtr(state, proof, off, count, target, dstPtr);
        }
        if (d == 4) {
            return verifySumcheckDeg4BatchPtr(state, proof, off, count, target, dstPtr);
        }
        if (d == 5) {
            return verifySumcheckDeg5BatchPtr(state, proof, off, count, target, dstPtr);
        }
        if (d == 6) {
            return verifySumcheckDeg6BatchPtr(state, proof, off, count, target, dstPtr);
        }
        if (d < 3 || (d > 8 && d != 13)) revert InvalidProof();
        nextOff = off + count * d * 16;
        bool badScalar;
        assembly ("memory-safe") {
            let wPack := 0
            let invFactD := 0
            switch d
            case 3 { wPack := WPACK_3 invFactD := INV_FACT_3 }
            case 4 { wPack := WPACK_4 invFactD := INV_FACT_4 }
            case 5 { wPack := WPACK_5 invFactD := INV_FACT_5 }
            case 6 { wPack := WPACK_6 invFactD := INV_FACT_6 }
            case 7 { wPack := WPACK_7 invFactD := INV_FACT_7 }
            case 8 { wPack := WPACK_8 invFactD := INV_FACT_8 }
            default { wPack := WPACK_13 invFactD := INV_FACT_13 }

            let hdr := mload(0x40) // [0:count, 32:dstPtr, 64:invFactD, 96:dBytes, 128:hLen]
            let dBytes := shl(4, d)
            let hLen := add(dBytes, 32)
            mstore(hdr, count)
            mstore(add(hdr, 32), dstPtr)
            mstore(add(hdr, 64), invFactD)
            mstore(add(hdr, 96), dBytes)
            mstore(add(hdr, 128), hLen)

            let tBuf := add(hdr, 160) // transcript scratch (32 + d*16)
            let yPtr := add(tBuf, add(hLen, 32)) // unpacked y[0..=d] (32*(d+1))
            let sPtr := add(yPtr, shl(5, add(d, 1))) // suffix products (32*(d+1))
            let cdBase := add(proof.offset, off)

            for { let rnd := 0 } lt(rnd, mload(hdr)) { rnd := add(rnd, 1) } {
                let db := mload(add(hdr, 96))
                mstore(tBuf, state)
                calldatacopy(add(tBuf, 0x20), cdBase, db)
                cdBase := add(cdBase, db)

                mstore(0x00, keccak256(tBuf, mload(add(hdr, 128))))
                state := keccak256(0x00, 0x20)
                let r := mod(state, P128)
                mstore(add(mload(add(hdr, 32)), shl(5, rnd)), r)

                let src := add(tBuf, 0x20)
                let words := shr(1, add(d, 1))
                for { let wi := 0 } lt(wi, words) { wi := add(wi, 1) } {
                    let w := mload(add(src, shl(5, wi)))
                    let yHi := shr(128, w)
                    if iszero(lt(yHi, P128)) { badScalar := 1 }
                    let idx0 := shl(1, wi)
                    switch idx0
                    case 0 {
                        mstore(yPtr, yHi)
                        mstore(add(yPtr, 32), addmod(target, sub(P128, yHi), P128))
                    }
                    default { mstore(add(yPtr, shl(5, add(idx0, 1))), yHi) }

                    let idx1 := add(idx0, 1)
                    if lt(idx1, d) {
                        let yLo := and(w, MASK128)
                        if iszero(lt(yLo, P128)) { badScalar := 1 }
                        mstore(add(yPtr, shl(5, add(idx1, 1))), yLo)
                    }
                }
                if badScalar { break }

                let sf := 1
                mstore(add(sPtr, shl(5, d)), 1)
                for { let j := d } gt(j, 0) { } {
                    let jm1 := sub(j, 1)
                    sf := mulmod(sf, add(r, sub(P128, j)), P128)
                    mstore(add(sPtr, shl(5, jm1)), sf)
                    j := jm1
                }

                let pref := 1
                let accPos := 0
                let accNeg := 0
                for { let j := 0 } iszero(gt(j, d)) { j := add(j, 1) } {
                    let jOff := shl(5, j)
                    let term := mulmod(mulmod(mload(add(yPtr, jOff)), pref, P128), mload(add(sPtr, jOff)), P128)
                    let w := and(shr(mul(j, 12), wPack), 0xfff)
                    let prod := mul(term, and(w, 0x7ff))
                    switch and(w, 0x800)
                    case 0 { accPos := add(accPos, prod) }
                    default { accNeg := add(accNeg, prod) }
                    if lt(j, d) { pref := mulmod(pref, add(r, sub(P128, j)), P128) }
                }
                target := mulmod(add(accPos, sub(P128, mod(accNeg, P128))), mload(add(hdr, 64)), P128)
            }
            nextTarget := target
            nextState := state
        }
        if (badScalar) revert InvalidFieldElement();
    }

    function verifySumcheckStep(bytes32 state, bytes calldata proof, uint256 off, uint256 d, uint256 target)
        internal
        pure
        returns (uint256 nextTarget, uint256 r, bytes32 nextState, uint256 nextOff)
    {
        if (d == 2) {
            return verifySumcheckDeg2(state, proof, off, target);
        }
        uint256[1] memory tmp;
        uint256 ptr;
        assembly ("memory-safe") { ptr := tmp }
        (nextTarget, nextState, nextOff) = verifySumcheckBatchPtr(state, proof, off, d, 1, target, ptr);
        r = tmp[0];
    }
}
