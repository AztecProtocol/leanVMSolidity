//! Stage-2 (`P128`) memory layout, table schemas, fixed offsets,
//! power-of-2 aligned `P_MAIN_S2` + `LogUp-GKR` placement, and Solidity metadata exporter.

use std::fs::File;
use std::io::Write;
use std::path::Path;

use p128_whir::field::P128;
use serde::Serialize;

pub const FIXED_VARS: usize = 18;
pub const FIXED_LEN: usize = 1 << FIXED_VARS; // 262,144

pub const MAIN_VARS: usize = 26;
pub const MAIN_LEN: usize = 1 << MAIN_VARS; // 67,108,864

pub const AUX_VARS: usize = 17;
pub const AUX_LEN: usize = 1 << AUX_VARS; // 131,072

pub const LOGUP_DEPTH: usize = 25;
pub const LOGUP_LEAVES: usize = 1 << LOGUP_DEPTH; // 33,554,432

pub const MAX_TABLE_TAU: usize = 17;
pub const TABLE_SUMCHECK_MAX_DEG: usize = 12;

pub const VM_TOTAL_ROWS: usize = 278_528; // 2^17 + 2^17 + 2^14
pub const MEM_INIT_TAU: usize = 13;
pub const MEM_INIT_ROWS: usize = 1 << MEM_INIT_TAU; // 8,192
pub const KECCAK_S2_TAU: usize = 15;
pub const KECCAK_S2_ROWS: usize = 1 << KECCAK_S2_TAU; // 32,768

// Fixed polynomial `P_FIXED_S2` (`2^18 = 262,144` cells), descending `tau` order (0 alignment waste):
pub const FIXED_OFF_XOR8: usize = 0;         // 2^16 = 65,536
pub const FIXED_OFF_CLMUL8: usize = 65_536;  // 2^16 = 65,536
pub const FIXED_OFF_ROM: usize = 131_072;    // 2^15 = 32,768
pub const FIXED_OFF_SQ: usize = 163_840;     // 2^11 = 2,048
pub const FIXED_OFF_RED_STEP: usize = 165_888; // 2^8 = 256
pub const FIXED_OFF_RED_TOP: usize = 166_144;  // 2^8 = 256
pub const FIXED_OFF_SHIFT: usize = 166_400;    // 2^6 = 64
pub const FIXED_USED_CELLS: usize = 166_464;

// Domain separation constants for unified LogUp-GKR buses:
pub const SEP_XOR8: u64 = 1;
pub const SEP_CLMUL8: u64 = 2;
pub const SEP_ROM: u64 = 3;
pub const SEP_FIXED_SQ: u64 = 4;
pub const SEP_RED_STEP: u64 = 5;
pub const SEP_SHIFT_CONST: u64 = 6;
pub const SEP_KECCAK_U16: u64 = 7;
pub const SEP_KECCAK_IO: u64 = 8;
pub const SEP_MEM: u64 = 9;
// Unified worker bus tag constants inside `SEP_BUS1` (`bus1_tag` column on MicroVm):
pub const SEP_BUS1: u64 = 10;
pub const BUS1_TAG_MEM: u64 = 1;
pub const BUS1_TAG_F192_MUL: u64 = 2;
pub const BUS1_TAG_F192_MUL_EK: u64 = 3;
pub const BUS1_TAG_F192_SQ: u64 = 4;
pub const BUS1_TAG_F64_MUL: u64 = 5;
pub const BUS1_TAG_F64_SQ: u64 = 6;
pub const BUS1_TAG_U64_OP: u64 = 7;
pub const BUS1_TAG_SHIFT64: u64 = 8;
pub const BUS1_TAG_PUB_IO: u64 = 9;
pub const BUS1_TAG_XOR64: u64 = 10;
pub const SEP_CLMUL64: u64 = 11;
pub const SEP_F64_REDUCE: u64 = 12;
pub const SEP_MEM_OP: u64 = 13;
pub const SEP_RED_TOP: u64 = 14;

pub const U64_OP_RANGE: u64 = 0;
pub const U64_OP_ADD: u64 = 1;
pub const U64_OP_SUB: u64 = 2;
pub const U64_OP_CMPLT: u64 = 3;
pub const U64_OP_ASSERT_LE: u64 = 4;

/// All Stage-2 tables residing in `P_MAIN_S2` (`2^25`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
#[repr(usize)]
pub enum TableId {
    Xor8Mult = 0,
    Clmul8Mult = 1,
    RomMult = 2,
    FixedSqMult = 3,
    RedStepMult = 4,
    FixedShiftMult = 5,
    PubIoMult = 6,
    KeccakS2 = 7,
    MicroVm = 8,
    MemInit = 9,
    MemLog = 10,
    Clmul64 = 11,
    Xor64 = 12,
    F192Mul = 13,
    F192MulEk = 14,
    F192Sq = 15,
    F64Mul = 16,
    F64Sq = 17,
    F64Reduce = 18,
    U64Op = 19,
    Shift64 = 20,
    RedTopMult = 21,
}

pub const NUM_TABLES: usize = 22;

impl TableId {
    pub const ALL: [TableId; NUM_TABLES] = [
        TableId::Xor8Mult,
        TableId::Clmul8Mult,
        TableId::RomMult,
        TableId::FixedSqMult,
        TableId::RedStepMult,
        TableId::FixedShiftMult,
        TableId::PubIoMult,
        TableId::KeccakS2,
        TableId::MicroVm,
        TableId::MemInit,
        TableId::MemLog,
        TableId::Clmul64,
        TableId::Xor64,
        TableId::F192Mul,
        TableId::F192MulEk,
        TableId::F192Sq,
        TableId::F64Mul,
        TableId::F64Sq,
        TableId::F64Reduce,
        TableId::U64Op,
        TableId::Shift64,
        TableId::RedTopMult,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            TableId::Xor8Mult => "T_XOR8_MULT",
            TableId::Clmul8Mult => "T_CLMUL8_MULT",
            TableId::RomMult => "T_ROM_MULT",
            TableId::FixedSqMult => "T_FIXED_SQ_MULT",
            TableId::RedStepMult => "T_RED_STEP_MULT",
            TableId::RedTopMult => "T_RED_TOP_MULT",
            TableId::FixedShiftMult => "T_FIXED_SHIFT_MULT",
            TableId::PubIoMult => "T_PUB_IO_MULT",
            TableId::KeccakS2 => "T_KECCAK_S2",
            TableId::MicroVm => "T_S1_MICROVM",
            TableId::MemInit => "T_MEM_INIT",
            TableId::MemLog => "T_MEM_LOG",
            TableId::Clmul64 => "T_CLMUL64",
            TableId::Xor64 => "T_XOR64",
            TableId::F192Mul => "T_F192_MUL",
            TableId::F192MulEk => "T_F192_MUL_EK",
            TableId::F192Sq => "T_F192_SQ",
            TableId::F64Mul => "T_F64_MUL",
            TableId::F64Sq => "T_F64_SQ",
            TableId::F64Reduce => "T_F64_REDUCE",
            TableId::U64Op => "T_U64_OP",
            TableId::Shift64 => "T_SHIFT64",
        }
    }

    pub const fn n_cols(self) -> usize {
        match self {
            TableId::Xor8Mult
            | TableId::Clmul8Mult
            | TableId::RomMult
            | TableId::FixedSqMult
            | TableId::RedStepMult
            | TableId::RedTopMult
            | TableId::FixedShiftMult
            | TableId::PubIoMult => 1,
            TableId::KeccakS2 => 43,
            TableId::MicroVm => 44,
            TableId::MemInit => 4,
            TableId::MemLog => 15,
            TableId::Clmul64 => 195,
            TableId::Xor64 => 25,
            TableId::F192Mul => 385,
            TableId::F192MulEk => 14,
            TableId::F192Sq => 8,
            TableId::F64Mul => 6,
            TableId::F64Sq => 41,
            TableId::F64Reduce => 49,
            TableId::U64Op => 23,
            TableId::Shift64 => 58,
        }
    }

    pub const fn n_leaves_per_row(self) -> usize {
        match self {
            TableId::Xor8Mult
            | TableId::Clmul8Mult
            | TableId::RomMult
            | TableId::FixedSqMult
            | TableId::RedStepMult
            | TableId::RedTopMult
            | TableId::FixedShiftMult
            | TableId::PubIoMult => 1,
            TableId::KeccakS2 => 43,
            TableId::MicroVm => 8,
            TableId::MemInit => 2,
            TableId::MemLog => 5,
            TableId::Clmul64 => 143,
            TableId::Xor64 => 9,
            TableId::F192Mul => 223,
            TableId::F192MulEk => 7,
            TableId::F192Sq => 5,
            TableId::F64Mul => 3,
            TableId::F64Sq => 21,
            TableId::F64Reduce => 25,
            TableId::U64Op => 5,
            TableId::Shift64 => 12,
        }
    }

    /// Fixed power-of-2 segment `tau` schedule sized to accommodate both
    /// `stock_leanvm_dev16k_rate4` and `stock_leanvm_1m_rate4`.
    pub const fn seg_taus(self) -> &'static [usize] {
        match self {
            TableId::Xor8Mult => &[16],
            TableId::Clmul8Mult => &[16],
            TableId::RomMult => &[15],
            TableId::FixedSqMult => &[11],
            TableId::RedStepMult => &[8],
            TableId::RedTopMult => &[8],
            TableId::FixedShiftMult => &[6],
            TableId::PubIoMult => &[4],
            TableId::KeccakS2 => &[15],
            TableId::MicroVm => &[17, 17, 14],               // 278,528 (cycles <= 264,322)
            TableId::MemInit => &[13],                     // 8,192
            TableId::MemLog => &[17],                      // 131,072 (ops <= 116,916)
            TableId::Clmul64 => &[16, 11],                 // 67,584  (dedup <= 65,250)
            TableId::Xor64 => &[16, 12],                   // 69,632  (dedup <= 67,142)
            TableId::F192Mul => &[13, 11],                 // 10,240  (calls <= 9,554)
            TableId::F192MulEk => &[11, 10],               // 3,072   (dedup <= 2,842)
            TableId::F192Sq => &[12, 11],                  // 6,144   (calls <= 5,894)
            TableId::F64Mul => &[11],                      // 2,048   (calls <= 1,936)
            TableId::F64Sq => &[14, 12],                   // 20,480  (dedup <= 18,142)
            TableId::F64Reduce => &[13, 12],               // 12,288  (dedup <= 10,408)
            TableId::U64Op => &[15, 13],                   // 40,960  (calls <= 37,255)
            TableId::Shift64 => &[12, 11],                 // 6,144   (calls <= 4,996)
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct SegLayout {
    pub table_id: usize,
    pub table_name: String,
    pub seg_idx: usize,
    pub tau: usize,
    pub rows: usize,
    pub row_start: usize,
    pub col_offsets: Vec<usize>,
    pub leaf_offsets: Vec<usize>,
}

#[derive(Clone, Debug, Serialize)]
pub struct VmS2Layout {
    pub fixed_vars: usize,
    pub main_vars: usize,
    pub aux_vars: usize,
    pub logup_depth: usize,
    pub max_table_tau: usize,
    pub max_table_deg: usize,
    pub main_used_cells: usize,
    pub logup_used_leaves: usize,
    pub aux_keccak_u16_leaf_offset: usize,
    pub aux_keccak_u16_tau: usize,
    pub segments: Vec<SegLayout>,
    pub table_total_rows: [usize; NUM_TABLES],
}

impl VmS2Layout {
    pub fn build() -> Self {
        let mut segments = Vec::new();
        let mut table_total_rows = [0usize; NUM_TABLES];

        for tid in TableId::ALL {
            let mut r0 = 0usize;
            for (s_idx, &tau) in tid.seg_taus().iter().enumerate() {
                let rows = 1usize << tau;
                segments.push(SegLayout {
                    table_id: tid as usize,
                    table_name: tid.name().to_string(),
                    seg_idx: s_idx,
                    tau,
                    rows,
                    row_start: r0,
                    col_offsets: vec![0usize; tid.n_cols()],
                    leaf_offsets: vec![0usize; tid.n_leaves_per_row()],
                });
                r0 += rows;
            }
            table_total_rows[tid as usize] = r0;
        }

        // 1. Place all P_MAIN_S2 column blocks in descending `tau` order (0 alignment waste).
        let mut col_items: Vec<(usize, usize, usize, usize)> = Vec::new(); // (neg_tau, seg_vec_idx, col_idx, rows)
        for (si, seg) in segments.iter().enumerate() {
            for c in 0..seg.col_offsets.len() {
                col_items.push((usize::MAX - seg.tau, si, c, seg.rows));
            }
        }
        col_items.sort();
        let mut main_off = 0usize;
        for &(_, si, c, rows) in &col_items {
            assert_eq!(main_off & (rows - 1), 0, "unaligned main column offset");
            segments[si].col_offsets[c] = main_off;
            main_off += rows;
        }
        if main_off > MAIN_LEN {
            for tid in TableId::ALL {
                let rows = table_total_rows[tid as usize];
                eprintln!(
                    "  {:<18} rows={:<8} cols={:<3} cells={}",
                    tid.name(),
                    rows,
                    tid.n_cols(),
                    rows * tid.n_cols()
                );
            }
        }
        assert!(
            main_off <= MAIN_LEN,
            "P_MAIN_S2 overflow: {main_off} > {MAIN_LEN}"
        );

        // 2. Place all LogUp-GKR leaf slices (including AuxKeccakU16 tau=16) in descending `tau` order.
        // Sentinel seg_vec_idx = usize::MAX represents AuxKeccakU16 (`2^16` leaves for `u in 0..65536`).
        let mut leaf_items: Vec<(usize, usize, usize, usize)> = Vec::new();
        leaf_items.push((usize::MAX - 16, usize::MAX, 0, 1usize << 16));
        for (si, seg) in segments.iter().enumerate() {
            for l in 0..seg.leaf_offsets.len() {
                leaf_items.push((usize::MAX - seg.tau, si, l, seg.rows));
            }
        }
        leaf_items.sort();
        let mut leaf_off = 0usize;
        let mut aux_keccak_u16_leaf_offset = 0usize;
        for &(_, si, l, rows) in &leaf_items {
            assert_eq!(leaf_off & (rows - 1), 0, "unaligned leaf slice offset");
            if si == usize::MAX {
                aux_keccak_u16_leaf_offset = leaf_off;
            } else {
                segments[si].leaf_offsets[l] = leaf_off;
            }
            leaf_off += rows;
        }
        assert!(
            leaf_off <= LOGUP_LEAVES,
            "LogUp-GKR overflow: {leaf_off} > {LOGUP_LEAVES}"
        );

        Self {
            fixed_vars: FIXED_VARS,
            main_vars: MAIN_VARS,
            aux_vars: AUX_VARS,
            logup_depth: LOGUP_DEPTH,
            max_table_tau: MAX_TABLE_TAU,
            max_table_deg: TABLE_SUMCHECK_MAX_DEG,
            main_used_cells: main_off,
            logup_used_leaves: leaf_off,
            aux_keccak_u16_leaf_offset,
            aux_keccak_u16_tau: 16,
            segments,
            table_total_rows,
        }
    }

    pub fn segs_of(&self, tid: TableId) -> impl Iterator<Item = &SegLayout> {
        let id = tid as usize;
        self.segments.iter().filter(move |s| s.table_id == id)
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct ProofSectionSpan {
    pub name: &'static str,
    pub offset: usize,
    pub bytes: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct ConstrainedTableCols {
    pub table_name: &'static str,
    pub constrained_cur_cols: Vec<usize>,
    pub constrained_next_cols: Vec<usize>,
}

#[derive(Clone, Debug, Serialize)]
pub struct AuxKeccakIpMeta {
    pub aux_vars: usize,
    pub ip_vars: usize,
    pub m_out_offset: usize,
    pub m_in_offset: usize,
    pub aux_keccak_u16_leaf_offset: usize,
    pub aux_keccak_u16_tau: usize,
    pub keccak_perm_vars: usize,
    pub keccak_inst_vars: usize,
    pub keccak_z_vars: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct SolStage2Extra {
    pub table_sc_rounds: usize,
    pub table_sc_step_deg: usize,
    pub table_col_evals_len: usize,
    pub eval_sc_rounds: usize,
    pub eval_sc_init_zero_claims: usize,
    pub microvm_state_cols: Vec<usize>,
    pub constrained_cols: Vec<ConstrainedTableCols>,
    pub aux_keccak_ip: AuxKeccakIpMeta,
    pub wire_sections: Vec<ProofSectionSpan>,
    pub total_proof_bytes: usize,
}

#[derive(Serialize)]
struct SolStage2Metadata {
    protocol_version: &'static str,
    fixed_vars: usize,
    main_vars: usize,
    aux_vars: usize,
    logup_depth: usize,
    keccak_perm_vars: usize,
    keccak_total_gkr_vars: usize,
    max_table_tau: usize,
    max_table_deg: usize,
    main_used_cells: usize,
    main_capacity_cells: usize,
    logup_used_leaves: usize,
    logup_capacity_leaves: usize,
    fixed_offsets: FixedOffsetsMeta,
    bus_separators: Vec<(&'static str, u64)>,
    expected_root_fixed_s2_hex: String,
    expected_s1_vk_digest_hex: String,
    pub_in_be32_hex: [String; 2],
    extra: Option<SolStage2Extra>,
    layout: VmS2Layout,
    notes: &'static str,
}

#[derive(Serialize)]
struct FixedOffsetsMeta {
    xor8: usize,
    clmul8: usize,
    rom: usize,
    fixed_sq: usize,
    red_step: usize,
    red_top: usize,
    fixed_shift: usize,
    used_cells: usize,
}

pub fn f192_to_be32_hex(w: [u64; 3]) -> String {
    let mut b = [0u8; 32];
    b[8..16].copy_from_slice(&w[2].to_be_bytes());
    b[16..24].copy_from_slice(&w[1].to_be_bytes());
    b[24..32].copy_from_slice(&w[0].to_be_bytes());
    hex_encode(&b)
}

pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(2 + bytes.len() * 2);
    out.push_str("0x");
    for &x in bytes {
        out.push(HEX[(x >> 4) as usize] as char);
        out.push(HEX[(x & 15) as usize] as char);
    }
    out
}

pub fn p128_to_hex(v: P128) -> String {
    hex_encode(&v.to_be16())
}

pub fn export_sol_metadata<P: AsRef<Path>>(
    path: P,
    layout: &VmS2Layout,
    expected_root_fixed_s2: [u8; 32],
    expected_s1_vk_digest: [u8; 32],
    pub_in: [[u64; 3]; 2],
    extra: Option<SolStage2Extra>,
) -> std::io::Result<()> {
    let meta = SolStage2Metadata {
        protocol_version: "stage2_p128_v1",
        fixed_vars: FIXED_VARS,
        main_vars: MAIN_VARS,
        aux_vars: AUX_VARS,
        logup_depth: LOGUP_DEPTH,
        keccak_perm_vars: crate::keccak_gkr::PERM_VARS,
        keccak_total_gkr_vars: crate::keccak_gkr::TOTAL_GKR_VARS,
        max_table_tau: MAX_TABLE_TAU,
        max_table_deg: TABLE_SUMCHECK_MAX_DEG,
        main_used_cells: layout.main_used_cells,
        main_capacity_cells: MAIN_LEN,
        logup_used_leaves: layout.logup_used_leaves,
        logup_capacity_leaves: LOGUP_LEAVES,
        fixed_offsets: FixedOffsetsMeta {
            xor8: FIXED_OFF_XOR8,
            clmul8: FIXED_OFF_CLMUL8,
            rom: FIXED_OFF_ROM,
            fixed_sq: FIXED_OFF_SQ,
            red_step: FIXED_OFF_RED_STEP,
            red_top: FIXED_OFF_RED_TOP,
            fixed_shift: FIXED_OFF_SHIFT,
            used_cells: FIXED_USED_CELLS,
        },
        bus_separators: vec![
            ("SEP_XOR8", SEP_XOR8),
            ("SEP_CLMUL8", SEP_CLMUL8),
            ("SEP_ROM", SEP_ROM),
            ("SEP_FIXED_SQ", SEP_FIXED_SQ),
            ("SEP_RED_STEP", SEP_RED_STEP),
            ("SEP_SHIFT_CONST", SEP_SHIFT_CONST),
            ("SEP_KECCAK_U16", SEP_KECCAK_U16),
            ("SEP_KECCAK_IO", SEP_KECCAK_IO),
            ("SEP_MEM", SEP_MEM),
            ("SEP_BUS1", SEP_BUS1),
            ("BUS1_TAG_MEM", BUS1_TAG_MEM),
            ("BUS1_TAG_F192_MUL", BUS1_TAG_F192_MUL),
            ("BUS1_TAG_F192_MUL_EK", BUS1_TAG_F192_MUL_EK),
            ("BUS1_TAG_F192_SQ", BUS1_TAG_F192_SQ),
            ("BUS1_TAG_F64_MUL", BUS1_TAG_F64_MUL),
            ("BUS1_TAG_F64_SQ", BUS1_TAG_F64_SQ),
            ("BUS1_TAG_U64_OP", BUS1_TAG_U64_OP),
            ("BUS1_TAG_SHIFT64", BUS1_TAG_SHIFT64),
            ("BUS1_TAG_PUB_IO", BUS1_TAG_PUB_IO),
            ("BUS1_TAG_XOR64", BUS1_TAG_XOR64),
            ("SEP_CLMUL64", SEP_CLMUL64),
            ("SEP_F64_REDUCE", SEP_F64_REDUCE),
            ("SEP_MEM_OP", SEP_MEM_OP),
            ("SEP_RED_TOP", SEP_RED_TOP),
        ],
        expected_root_fixed_s2_hex: hex_encode(&expected_root_fixed_s2),
        expected_s1_vk_digest_hex: hex_encode(&expected_s1_vk_digest),
        pub_in_be32_hex: [f192_to_be32_hex(pub_in[0]), f192_to_be32_hex(pub_in[1])],
        extra,
        layout: layout.clone(),
        notes: "Descending-tau aligned P_MAIN_S2 (2^26) and LogUp-GKR (depth=25, 2^25 leaves) with fixed_vars=18.",
    };
    if let Some(parent) = path.as_ref().parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut f = File::create(path)?;
    let json = serde_json::to_string_pretty(&meta).expect("serialize metadata");
    f.write_all(json.as_bytes())?;
    Ok(())
}
