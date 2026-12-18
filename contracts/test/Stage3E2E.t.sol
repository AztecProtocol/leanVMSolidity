// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

import {Test, console2} from "forge-std/Test.sol";
import {P128KeccakGkrModule} from "../src/P128KeccakGkrModule.sol";
import {P128LogUpGkrModule} from "../src/P128LogUpGkrModule.sol";
import {P128Stage3AirModule} from "../src/P128Stage3AirModule.sol";
import {P128WhirModule} from "../src/P128WhirModule.sol";
import {Stage3Verifier} from "../src/Stage3Verifier.sol";

contract P128Stage3E2ETest is Test {
    string internal constant META_PATH = "../artifacts/sol_stage3_metadata.json";
    string internal constant DEV_PROOF_PATH = "../artifacts/s3_dev16k.bin";
    string internal constant ONE_M_PROOF_PATH = "../artifacts/s3_1m.bin";

    P128KeccakGkrModule internal keccakGkr;
    P128LogUpGkrModule internal logUpGkr;
    P128Stage3AirModule internal stage3Air;
    P128WhirModule internal whir;
    Stage3Verifier internal verifier;

    function setUp() public {
        keccakGkr = new P128KeccakGkrModule();
        logUpGkr = new P128LogUpGkrModule();
        stage3Air = new P128Stage3AirModule();
        whir = new P128WhirModule();
        verifier = new Stage3Verifier(keccakGkr, logUpGkr, stage3Air, whir);
    }

    function _loadMeta()
        internal
        returns (string memory json, bytes32 s3Fixed, bytes32 s2Fixed, bytes32 s1Vk)
    {
        if (!vm.isFile(META_PATH)) vm.skip(true);
        json = vm.readFile(META_PATH);
        s3Fixed = vm.parseJsonBytes32(json, ".expected_s3_root_fixed_hex");
        s2Fixed = vm.parseJsonBytes32(json, ".expected_s2_root_fixed_hex");
        s1Vk = vm.parseJsonBytes32(json, ".expected_s1_vk_digest_hex");
    }

    function _runFixtureAndTampers(string memory label, string memory proofPath, string memory pubKey) internal {
        if (!vm.isFile(proofPath)) vm.skip(true);
        (string memory json, bytes32 s3Fixed, bytes32 s2Fixed, bytes32 s1Vk) = _loadMeta();
        uint256 pub0 = uint256(vm.parseJsonBytes32(json, string.concat(".", pubKey, "[0]")));
        uint256 pub1 = uint256(vm.parseJsonBytes32(json, string.concat(".", pubKey, "[1]")));
        bytes memory proof = vm.readFileBinary(proofPath);

        uint256 g0 = gasleft();
        bool ok = verifier.verifyStage3(s3Fixed, s2Fixed, s1Vk, pub0, pub1, proof);
        uint256 gasUsed = g0 - gasleft();
        assertTrue(ok);
        console2.log(label, "proof_bytes:", proof.length);
        console2.log(label, "exec_gas:", gasUsed);

        // Tamper checks: roots, public inputs, and proof slices (Keccak-GKR, LogUp-GKR, AIR, WHIR)
        vm.expectRevert();
        verifier.verifyStage3(bytes32(uint256(s3Fixed) ^ 1), s2Fixed, s1Vk, pub0, pub1, proof);
        vm.expectRevert();
        verifier.verifyStage3(s3Fixed, bytes32(uint256(s2Fixed) ^ 1), s1Vk, pub0, pub1, proof);
        vm.expectRevert();
        verifier.verifyStage3(s3Fixed, s2Fixed, bytes32(uint256(s1Vk) ^ 1), pub0, pub1, proof);
        vm.expectRevert();
        verifier.verifyStage3(s3Fixed, s2Fixed, s1Vk, pub0 ^ 1, pub1, proof);
        vm.expectRevert();
        verifier.verifyStage3(s3Fixed, s2Fixed, s1Vk, pub0, pub1 ^ 1, proof);

        uint256[6] memory offs = [uint256(100), 14048, 14508, 27808, 30108, proof.length - 10];
        for (uint256 i = 0; i < offs.length; i++) {
            bytes memory bad = abi.encodePacked(proof);
            bad[offs[i]] ^= 0x01;
            vm.expectRevert();
            verifier.verifyStage3(s3Fixed, s2Fixed, s1Vk, pub0, pub1, bad);
        }
    }

    function test_Stage3_Dev16k_And_Tampers() public {
        _runFixtureAndTampers("s3_dev16k (JB122 256x)", DEV_PROOF_PATH, "pub_in_dev16k_be32_hex");
    }

    function test_Stage3_1M_And_Tampers() public {
        _runFixtureAndTampers("s3_1m (JB122 256x)", ONE_M_PROOF_PATH, "pub_in_1m_be32_hex");
    }
}
