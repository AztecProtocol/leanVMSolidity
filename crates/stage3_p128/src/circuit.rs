//! Hand-rolled zero-VM straight-line Plonkish circuit over `P128` for Stage 3 (`k = 23`).
//!
//! Only 4 tables (`TableSumcheck` `17` rounds, total degree `<= 4`):
//! 1. `T_KECCAK_S3` (`2^17 x 42` main + `2^17 x 2` fixed `[io_act, force_zero]`)
//! 2. `T_P128_GATES` (`2^17 x 3` main `[a, b, c]` + `2^17 x 8` fixed `[q_m, q_l, q_r, q_c, q_out, id_a, id_b, mult_c]`)
//! 3. `T_SIMPLE_GATES` (`2^17 x 3` main `[a, b, c]` + `2^17 x 4` fixed `[f_is_add, id_a, id_b, mult_c]`)
//! 4. `T_KECCAK_IO_PACK` (`2^15 x 3` main `[w0, w1, w2]` + `2^15 x 7` fixed)

use p128_whir::field::P128;
use serde::Serialize;

use crate::keccak_gkr_s3::{KECCAK_SEGMENTS, KECCAK_STATES, N_PERMS, keccak_one_round_parts};

pub const FIXED_VARS: usize = 21;
pub const FIXED_LEN: usize = 1 << FIXED_VARS; // 2,097,152

pub const MAIN_VARS: usize = 23;
pub const MAIN_LEN: usize = 1 << MAIN_VARS; // 8,388,608

pub const AUX_VARS: usize = 17;
pub const AUX_LEN: usize = 1 << AUX_VARS; // 131,072

pub const LOGUP_DEPTH: usize = 23;
pub const LOGUP_LEAVES: usize = 1 << LOGUP_DEPTH; // 8,388,608

pub const MAX_TABLE_TAU: usize = 17;
pub const TABLE_SUMCHECK_MAX_DEG: usize = 4; // `eq * deg_3`
pub const TABLE_SUMCHECK_STEP_DEG: usize = TABLE_SUMCHECK_MAX_DEG; // sent scalars `[g(0), g(2), g(3), g(4)]`

pub const KECCAK_S3_TAU: usize = 17;
pub const KECCAK_S3_ROWS: usize = 1 << KECCAK_S3_TAU; // 131,072
pub const KECCAK_S3_MAIN_COLS: usize = 42;
pub const KECCAK_S3_FIXED_COLS: usize = 2; // [f_io_act, f_force_zero] in {0, 1}

pub const KECCAK_IO_PACK_TAU: usize = 15;
pub const KECCAK_IO_PACK_ROWS: usize = 1 << KECCAK_IO_PACK_TAU; // 32,768
pub const KECCAK_IO_PACK_MAIN_COLS: usize = 3; // w0, w1, w2
pub const KECCAK_IO_PACK_FIXED_COLS: usize = 7; // active, perm_idx, is_out, grp, mult0, mult1, mult2

pub const P128_GATES_TAU: usize = 17;
pub const P128_GATES_ROWS: usize = 1 << P128_GATES_TAU; // 131,072
pub const P128_GATES_MAIN_COLS: usize = 3; // a, b, c
pub const P128_GATES_FIXED_COLS: usize = 8; // q_m, q_l, q_r, q_c, q_out, id_a, id_b, mult_c

pub const SIMPLE_GATES_TAU: usize = 17;
pub const SIMPLE_GATES_ROWS: usize = 1 << SIMPLE_GATES_TAU; // 131,072
pub const SIMPLE_GATES_MAIN_COLS: usize = 3; // a, b, c
pub const SIMPLE_GATES_FIXED_COLS: usize = 4; // f_is_add, id_a, id_b, mult_c

// LogUp-GKR domain separators
pub const SEP_KECCAK_U16: u64 = 1;
pub const SEP_KECCAK_IO: u64 = 2;
pub const SEP_WIRE: u64 = 3;

// Wire ID bases (`1..=131072` = general gates; `131073..=262144` = simple gates; `400_000+` = Keccak IO outputs)
pub const WIRE_GATE_BASE: u32 = 1;
pub const WIRE_SIMPLE_BASE: u32 = WIRE_GATE_BASE + P128_GATES_ROWS as u32;
pub const WIRE_KEC_BASE: u32 = 400_000;

// Reserved public-input gate rows (`0..14` in `T_P128_GATES`):
// [0..4] = expected_s2_root_fixed (4 LE u64s)
// [4..8] = expected_s1_vk_digest  (4 LE u64s)
// [8..11] = pub_in[0]             (3 LE u64s)
// [11..14] = pub_in[1]            (3 LE u64s)
pub const NUM_PUB_GATES: usize = 14;
// Row 14 = constant ZERO wire, Row 15 = constant ONE wire
pub const WIRE_ZERO: u32 = WIRE_GATE_BASE + NUM_PUB_GATES as u32;
pub const WIRE_ONE: u32 = WIRE_GATE_BASE + NUM_PUB_GATES as u32 + 1;

pub const KECCAK_IO_CHUNKS: usize = 42;

#[derive(Clone, Copy, Debug)]
pub struct KeccakChunkSlot {
    pub valid: bool,
    pub s: u8,
    pub lane: u8,
    pub z_hi: u8,
}

/// Canonical `(sub, chunk)` mapping for `T_KECCAK_S3`, identical to Stage 2's `build_keccak_slot_map`.
pub fn build_keccak_slot_map() -> [[KeccakChunkSlot; KECCAK_IO_CHUNKS]; 32] {
    let empty = KeccakChunkSlot {
        valid: false,
        s: 0,
        lane: 0,
        z_hi: 0,
    };
    let mut map = [[empty; KECCAK_IO_CHUNKS]; 32];
    for sub in 0..32usize {
        if sub >= 18 {
            continue;
        }
        let is_out = sub >= 9;
        let grp = if is_out { sub - 9 } else { sub };
        let base_lane = grp * 3;
        let s = if is_out { KECCAK_STATES - 1 } else { 0 };
        for l_off in 0..3usize {
            let lane = base_lane + l_off;
            if lane < 25 {
                for zh in 0..4usize {
                    map[sub][l_off * 4 + zh] = KeccakChunkSlot {
                        valid: true,
                        s: s as u8,
                        lane: lane as u8,
                        z_hi: zh as u8,
                    };
                }
            }
        }
    }
    let mut used = vec![vec![vec![false; 4]; 25]; KECCAK_STATES];
    for sub in 0..18usize {
        for c in 0..12usize {
            let sl = map[sub][c];
            if sl.valid {
                used[sl.s as usize][sl.lane as usize][sl.z_hi as usize] = true;
            }
        }
    }
    let mut rem = Vec::new();
    for s in 0..KECCAK_STATES {
        for l in 0..25 {
            for zh in 0..4 {
                if !used[s][l][zh] {
                    rem.push((s as u8, l as u8, zh as u8));
                }
            }
        }
    }
    assert_eq!(rem.len(), 1300 - 200);
    let mut idx = 0usize;
    for sub in 0..32usize {
        let start_c = if sub < 18 { 12 } else { 0 };
        for c in start_c..KECCAK_IO_CHUNKS {
            if idx < rem.len() {
                let (s, lane, z_hi) = rem[idx];
                map[sub][c] = KeccakChunkSlot {
                    valid: true,
                    s,
                    lane,
                    z_hi,
                };
                idx += 1;
            }
        }
    }
    assert_eq!(idx, rem.len());
    map
}

#[inline]
pub fn pack_pub_inputs(
    expected_s2_root_fixed: &[u8; 32],
    expected_s1_vk: &[u8; 32],
    pub_in: [[u64; 3]; 2],
) -> [u64; NUM_PUB_GATES] {
    let mut out = [0u64; NUM_PUB_GATES];
    for i in 0..4 {
        out[i] = u64::from_le_bytes(expected_s2_root_fixed[8 * i..8 * (i + 1)].try_into().unwrap());
        out[4 + i] = u64::from_le_bytes(expected_s1_vk[8 * i..8 * (i + 1)].try_into().unwrap());
    }
    out[8] = pub_in[0][0];
    out[9] = pub_in[0][1];
    out[10] = pub_in[0][2];
    out[11] = pub_in[1][0];
    out[12] = pub_in[1][1];
    out[13] = pub_in[1][2];
    out
}

/// Exact descending-`tau` alignment layout for `P_FIXED_S3`, `P_MAIN_S3`, and `LogUp-GKR`.
#[derive(Clone, Debug, Serialize)]
pub struct S3Layout {
    pub main_kec_cols: Vec<usize>,         // 42 cols, tau=16
    pub main_gates_cols: Vec<usize>,       // 3 cols [a, b, c], tau=16
    pub main_simple_cols: Vec<usize>,      // 3 cols [a, b, c], tau=16
    pub main_io_pack_cols: Vec<usize>,     // 3 cols [w0, w1, w2], tau=14
    pub main_used_cells: usize,

    pub fixed_kec_io_act: usize,           // tau=16 (0/1)
    pub fixed_kec_force_zero: usize,       // tau=16 (0/1)
    pub fixed_gates_cols: Vec<usize>,      // 8 cols [q_m, q_l, q_r, q_c, q_out, id_a, id_b, mult_c], tau=16
    pub fixed_simple_cols: Vec<usize>,     // 4 cols [f_is_add, id_a, id_b, mult_c], tau=16
    pub fixed_io_pack_cols: Vec<usize>,    // 7 cols [active, perm_idx, is_out, grp, mult0, mult1, mult2], tau=14
    pub fixed_used_cells: usize,

    pub leaf_aux_kec_u16: usize,           // tau=16 (65,536)
    pub leaf_kec_u16: Vec<usize>,          // 42 slices, tau=16
    pub leaf_kec_io: usize,                // tau=16
    pub leaf_gates_wires: Vec<usize>,      // 3 slices [a, b, c], tau=16
    pub leaf_simple_wires: Vec<usize>,     // 3 slices [a, b, c], tau=16
    pub leaf_io_pack: Vec<usize>,          // 4 slices [kec_io, w0, w1, w2], tau=14
    pub logup_used_leaves: usize,
}

impl S3Layout {
    pub fn build() -> Self {
        // P_MAIN_S3 (descending tau: 16 then 14)
        let mut m_off = 0usize;
        let mut alloc_m = |n: usize, tau: usize| -> Vec<usize> {
            let rows = 1usize << tau;
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                assert_eq!(m_off & (rows - 1), 0);
                v.push(m_off);
                m_off += rows;
            }
            v
        };
        let main_kec_cols = alloc_m(KECCAK_S3_MAIN_COLS, KECCAK_S3_TAU);
        let main_gates_cols = alloc_m(P128_GATES_MAIN_COLS, P128_GATES_TAU);
        let main_simple_cols = alloc_m(SIMPLE_GATES_MAIN_COLS, SIMPLE_GATES_TAU);
        let main_io_pack_cols = alloc_m(KECCAK_IO_PACK_MAIN_COLS, KECCAK_IO_PACK_TAU);
        assert!(m_off <= MAIN_LEN, "P_MAIN_S3 overflow: {m_off} > {MAIN_LEN}");

        // P_FIXED_S3 (descending tau: 16 then 14)
        let mut f_off = 0usize;
        let mut alloc_f = |n: usize, tau: usize| -> Vec<usize> {
            let rows = 1usize << tau;
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                assert_eq!(f_off & (rows - 1), 0);
                v.push(f_off);
                f_off += rows;
            }
            v
        };
        let kec_fixed = alloc_f(KECCAK_S3_FIXED_COLS, KECCAK_S3_TAU);
        let fixed_kec_io_act = kec_fixed[0];
        let fixed_kec_force_zero = kec_fixed[1];
        let fixed_gates_cols = alloc_f(P128_GATES_FIXED_COLS, P128_GATES_TAU);
        let fixed_simple_cols = alloc_f(SIMPLE_GATES_FIXED_COLS, SIMPLE_GATES_TAU);
        let fixed_io_pack_cols = alloc_f(KECCAK_IO_PACK_FIXED_COLS, KECCAK_IO_PACK_TAU);
        assert!(f_off <= FIXED_LEN, "P_FIXED_S3 overflow: {f_off} > {FIXED_LEN}");

        // LogUp-GKR leaves (strictly descending tau: 17, then 16 for AuxKeccakU16, then 15 for IoPack!)
        // Wait: putting IoPack (4 * 2^15 = 1 * 2^17) BEFORE AuxKeccakU16 (1 * 2^16) keeps AuxKeccakU16 at block 50 * 2^17
        // and unused leaves strictly at [101 * 65_536 .. 128 * 65_536), OR putting AuxKeccakU16 (tau=16) before IoPack (tau=15):
        // Notice 49 * 2^17 + 1 * 2^16 = 99 * 2^16, which is NOT a multiple of 2^15? Wait: 2^16 IS a multiple of 2^15,
        // and 99 * 2^16 + 4 * 2^15 = 101 * 2^16! Either way all alignments are exact, and strictly descending tau is:
        // tau=17 (blocks 0..49) -> tau=16 (block 98 of 2^16 = 49 * 2^17) -> tau=15 (four 2^15 blocks at 198..202).
        // Checking alignment for IoPack before vs after AuxKeccakU16:
        // Notice in block 49 (starting at 49 * 2^17):
        //   - IoPack first (tau=17..17..15..16 vs tau=17..16..15):
        //   Wait: both `49 * 2^17` (IoPack first) and `50 * 2^17` (AuxKeccakU16 after IoPack) are 2^17-aligned,
        //   AND putting AuxKeccakU16 (tau=16) AFTER all tau=17 and BEFORE IoPack (tau=15) is strictly descending tau!
        //   Let's check `99 * 2^16`: that's `99 * 65536 = 6_488_064`, which is a multiple of `32_768 = 2^15` (198 * 32768)!
        let mut l_off = 0usize;
        let mut alloc_l = |n: usize, tau: usize| -> Vec<usize> {
            let rows = 1usize << tau;
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                assert_eq!(l_off & (rows - 1), 0);
                v.push(l_off);
                l_off += rows;
            }
            v
        };
        let leaf_kec_u16 = alloc_l(KECCAK_S3_MAIN_COLS, KECCAK_S3_TAU);
        let leaf_kec_io = alloc_l(1, KECCAK_S3_TAU)[0];
        let leaf_gates_wires = alloc_l(3, P128_GATES_TAU);
        let leaf_simple_wires = alloc_l(3, SIMPLE_GATES_TAU);
        let leaf_io_pack = alloc_l(4, KECCAK_IO_PACK_TAU);
        let leaf_aux_kec_u16 = alloc_l(1, 16)[0];
        assert!(l_off <= LOGUP_LEAVES, "LogUp-GKR S3 overflow: {l_off} > {LOGUP_LEAVES}");

        Self {
            main_kec_cols,
            main_gates_cols,
            main_simple_cols,
            main_io_pack_cols,
            main_used_cells: m_off,
            fixed_kec_io_act,
            fixed_kec_force_zero,
            fixed_gates_cols,
            fixed_simple_cols,
            fixed_io_pack_cols,
            fixed_used_cells: f_off,
            leaf_aux_kec_u16,
            leaf_kec_u16,
            leaf_kec_io,
            leaf_gates_wires,
            leaf_simple_wires,
            leaf_io_pack,
            logup_used_leaves: l_off,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct GateSpec {
    pub q_m: P128,
    pub q_l: P128,
    pub q_r: P128,
    pub q_c: P128,
    pub q_out: P128, // 1 = c output constrained; 0 = assertion gate `q_m*a*b + q_l*a + q_r*b + q_c == 0`
    pub id_a: u32,
    pub id_b: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct KeccakIoPackSpec {
    pub active: bool,
    pub perm_idx: u16,
    pub is_out: bool,
    pub grp: u8,
}

#[derive(Clone, Copy, Debug)]
pub enum AdviceKind {
    BoolBit { src: Wire, bit: u8 },
    InvNonZero { denom: Wire },
}

#[derive(Clone, Copy, Debug)]
pub struct SimpleGateSpec {
    pub is_add: bool,
    pub id_a: u32,
    pub id_b: u32,
}

/// Static straight-line Plonkish circuit definition (`P_FIXED_S3` geometry).
pub struct Stage3Circuit {
    pub gates: Vec<GateSpec>,
    pub advices: Vec<Option<AdviceKind>>,
    pub gate_mult_c: Vec<u32>,
    pub simple_gates: Vec<SimpleGateSpec>,
    pub simple_gate_mult_c: Vec<u32>,
    pub exec_order: Vec<u32>,
    pub io_pack: Vec<KeccakIoPackSpec>,
    pub io_pack_mult: Vec<[u32; 3]>,
    pub kec_io_act: Vec<u8>,   // 65,536 entries in {0, 1}
    pub kec_force_zero: Vec<u8>, // 65,536 entries in {0, 1}
    pub used_perms: usize,
    pub used_gates: usize,
    pub used_simple_gates: usize,
    pub used_io_pack: usize,
}

/// Witness execution trace for `Stage3Circuit`.
pub struct Stage3Witness {
    pub gate_vals: Vec<[P128; 3]>,        // [a, b, c] for each general gate row (padded to 65,536)
    pub simple_gate_vals: Vec<[P128; 3]>, // [a, b, c] for each simple gate row (padded to 65,536)
    pub io_pack_vals: Vec<[u64; 3]>,      // [w0, w1, w2] for each io_pack row (padded to 16,384)
    pub s_states: Vec<[[u64; 25]; KECCAK_STATES]>, // 2,048 perms
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Wire(pub u32);

/// Builder that compiles both the static gate topology (`Stage3Circuit`) AND can execute witnesses (`Stage3Executor`).
pub struct GateBuilder {
    pub gates: Vec<GateSpec>,
    pub advices: Vec<Option<AdviceKind>>,
    pub simple_gates: Vec<SimpleGateSpec>,
    pub exec_order: Vec<u32>,
    pub io_pack: Vec<KeccakIoPackSpec>,
    pub kec_io_act: Vec<u8>,
    pub kec_force_zero: Vec<u8>,
    next_perm: usize,
    pub pub_wires: [Wire; NUM_PUB_GATES],
    pub zero: Wire,
    pub one: Wire,
    const_cache: std::collections::HashMap<P128, Wire>,
}

impl GateBuilder {
    pub fn new() -> Self {
        let mut b = Self {
            gates: Vec::with_capacity(P128_GATES_ROWS),
            advices: Vec::with_capacity(P128_GATES_ROWS),
            simple_gates: Vec::with_capacity(SIMPLE_GATES_ROWS),
            exec_order: Vec::with_capacity(P128_GATES_ROWS + SIMPLE_GATES_ROWS),
            io_pack: Vec::with_capacity(KECCAK_IO_PACK_ROWS),
            kec_io_act: vec![0u8; KECCAK_S3_ROWS],
            kec_force_zero: vec![0u8; KECCAK_S3_ROWS],
            next_perm: 0,
            pub_wires: [Wire(0); NUM_PUB_GATES],
            zero: Wire(0),
            one: Wire(0),
            const_cache: std::collections::HashMap::new(),
        };
        for i in 0..NUM_PUB_GATES {
            let w = b.push_gate(P128::ZERO, P128::ZERO, P128::ZERO, P128::ZERO, P128::ZERO, WIRE_ZERO, WIRE_ZERO);
            b.pub_wires[i] = w;
        }
        b.zero = b.push_gate(P128::ZERO, P128::ZERO, P128::ZERO, P128::ZERO, P128::ONE, WIRE_ZERO, WIRE_ZERO);
        b.one = b.push_gate(P128::ZERO, P128::ZERO, P128::ZERO, P128::ONE, P128::ONE, WIRE_ZERO, WIRE_ZERO);
        debug_assert_eq!(b.zero.0, WIRE_ZERO);
        debug_assert_eq!(b.one.0, WIRE_ONE);
        b.const_cache.insert(P128::ZERO, b.zero);
        b.const_cache.insert(P128::ONE, b.one);
        b
    }

    #[inline]
    pub fn push_gate(
        &mut self,
        q_m: P128,
        q_l: P128,
        q_r: P128,
        q_c: P128,
        q_out: P128,
        id_a: u32,
        id_b: u32,
    ) -> Wire {
        let is_mul = q_m == P128::ONE
            && q_l.is_zero()
            && q_r.is_zero()
            && q_c.is_zero()
            && q_out == P128::ONE;
        let is_add = q_m.is_zero()
            && q_l == P128::ONE
            && q_r == P128::ONE
            && q_c.is_zero()
            && q_out == P128::ONE;
        if (is_mul || is_add) && self.simple_gates.len() < SIMPLE_GATES_ROWS {
            let idx = self.simple_gates.len();
            self.simple_gates.push(SimpleGateSpec {
                is_add,
                id_a,
                id_b,
            });
            let id = WIRE_SIMPLE_BASE + idx as u32;
            self.exec_order.push(id);
            return Wire(id);
        }
        let idx = self.gates.len();
        assert!(
            idx < P128_GATES_ROWS,
            "T_P128_GATES overflow (> {P128_GATES_ROWS}): general={idx}, simple={}",
            self.simple_gates.len()
        );
        self.gates.push(GateSpec {
            q_m,
            q_l,
            q_r,
            q_c,
            q_out,
            id_a,
            id_b,
        });
        self.advices.push(None);
        let id = WIRE_GATE_BASE + idx as u32;
        self.exec_order.push(id);
        Wire(id)
    }

    pub fn cur_gates(&self) -> usize {
        self.gates.len() + self.simple_gates.len()
    }

    pub fn cur_general_gates(&self) -> usize {
        self.gates.len()
    }

    pub fn cur_simple_gates(&self) -> usize {
        self.simple_gates.len()
    }

    pub fn cur_perms(&self) -> usize {
        self.next_perm
    }

    pub fn cur_io_pack(&self) -> usize {
        self.io_pack.len()
    }

    /// Allocate and constrain boolean bit `bit` of `< 2^64` wire `src` in 1 gate (`c * (c - 1) == 0`).
    #[inline]
    pub fn alloc_bool_bit_advice(&mut self, src: Wire, bit: u8) -> Wire {
        let idx = self.gates.len();
        assert!(
            idx < P128_GATES_ROWS,
            "T_P128_GATES overflow (> {P128_GATES_ROWS}): general={idx}, simple={}",
            self.simple_gates.len()
        );
        let id = WIRE_GATE_BASE + idx as u32;
        self.gates.push(GateSpec {
            q_m: P128::ONE,
            q_l: P128::NEG_ONE,
            q_r: P128::ZERO,
            q_c: P128::ZERO,
            q_out: P128::ZERO,
            id_a: id,
            id_b: id,
        });
        self.advices.push(Some(AdviceKind::BoolBit { src, bit }));
        self.exec_order.push(id);
        Wire(id)
    }

    /// Assert `denom != 0` in 1 gate (`denom * inv - 1 == 0`).
    #[inline]
    pub fn assert_nonzero(&mut self, denom: Wire) {
        let idx = self.gates.len();
        assert!(
            idx < P128_GATES_ROWS,
            "T_P128_GATES overflow (> {P128_GATES_ROWS}): general={idx}, simple={}",
            self.simple_gates.len()
        );
        let id = WIRE_GATE_BASE + idx as u32;
        self.gates.push(GateSpec {
            q_m: P128::ONE,
            q_l: P128::ZERO,
            q_r: P128::ZERO,
            q_c: P128::NEG_ONE,
            q_out: P128::ZERO,
            id_a: denom.0,
            id_b: id,
        });
        self.advices.push(Some(AdviceKind::InvNonZero { denom }));
        self.exec_order.push(id);
    }

    pub fn constant(&mut self, val: P128) -> Wire {
        if let Some(&w) = self.const_cache.get(&val) {
            return w;
        }
        let w = self.push_gate(P128::ZERO, P128::ZERO, P128::ZERO, val, P128::ONE, WIRE_ZERO, WIRE_ZERO);
        self.const_cache.insert(val, w);
        w
    }

    #[inline]
    pub fn mul_add(&mut self, q_m: P128, q_l: P128, q_r: P128, q_c: P128, a: Wire, b: Wire) -> Wire {
        self.push_gate(q_m, q_l, q_r, q_c, P128::ONE, a.0, b.0)
    }

    #[inline]
    pub fn add(&mut self, a: Wire, b: Wire) -> Wire {
        self.mul_add(P128::ZERO, P128::ONE, P128::ONE, P128::ZERO, a, b)
    }

    #[inline]
    pub fn sub(&mut self, a: Wire, b: Wire) -> Wire {
        self.mul_add(P128::ZERO, P128::ONE, P128::NEG_ONE, P128::ZERO, a, b)
    }

    #[inline]
    pub fn mul(&mut self, a: Wire, b: Wire) -> Wire {
        self.mul_add(P128::ONE, P128::ZERO, P128::ZERO, P128::ZERO, a, b)
    }

    #[inline]
    pub fn affine(&mut self, q_l: P128, a: Wire, q_c: P128) -> Wire {
        self.push_gate(P128::ZERO, q_l, P128::ZERO, q_c, P128::ONE, a.0, WIRE_ZERO)
    }

    #[inline]
    pub fn lin_comb2(&mut self, q_l: P128, a: Wire, q_r: P128, b: Wire, q_c: P128) -> Wire {
        self.mul_add(P128::ZERO, q_l, q_r, q_c, a, b)
    }

    #[inline]
    pub fn assert_zero(&mut self, a: Wire) {
        self.push_gate(P128::ZERO, P128::ONE, P128::ZERO, P128::ZERO, P128::ZERO, a.0, WIRE_ZERO);
    }

    #[inline]
    pub fn assert_eq(&mut self, a: Wire, b: Wire) {
        self.push_gate(P128::ZERO, P128::ONE, P128::NEG_ONE, P128::ZERO, P128::ZERO, a.0, b.0);
    }

    #[inline]
    pub fn assert_bool(&mut self, a: Wire) {
        self.push_gate(P128::ONE, P128::NEG_ONE, P128::ZERO, P128::ZERO, P128::ZERO, a.0, a.0);
    }

    /// Evaluate `a * b + (1 - a) * (1 - b) = 2*a*b - a - b + 1` in 1 gate!
    #[inline]
    pub fn eq_bit(&mut self, a: Wire, b: Wire) -> Wire {
        self.mul_add(P128::TWO, P128::NEG_ONE, P128::NEG_ONE, P128::ONE, a, b)
    }

    /// Allocate one `keccak_f[1600]` permutation for `SpongeTranscript`.
    /// `payload_len_bytes <= 103` determines which rate groups `2..=4` are identically zero and can use `kec_force_zero`.
    pub fn alloc_keccak_sponge(
        &mut self,
        payload_len_bytes: usize,
        num_out_groups: usize,
    ) -> (usize, Vec<Option<[Wire; 3]>>, Vec<[Wire; 3]>) {
        assert!(payload_len_bytes <= 103);
        assert!((1..=6).contains(&num_out_groups));
        let perm = self.next_perm;
        assert!(perm < N_PERMS, "Stage 3 Keccak perms exceeded {N_PERMS}");
        self.next_perm += 1;

        // Byte index of `0x01` pad byte in rate block `[0..136)`: `32 + payload_len_bytes`.
        // Last nonzero byte (excluding `0x80` at byte `135` -> lane `16` in `grp 5`) is at `32 + payload_len_bytes`.
        let last_nonzero_lane = (32 + payload_len_bytes) / 8; // in 4..=16
        let base_row = perm << 5;
        let mut in_wires = vec![None; 6];
        for g in 0..6 {
            let grp_first_lane = 3 * g;
            // grp 5 always contains lane 16 (`0x80` at bit 63).
            if g < 5 && grp_first_lane > last_nonzero_lane {
                self.kec_force_zero[base_row + g] = 1;
                continue;
            }
            self.kec_io_act[base_row + g] = 1;
            let row = self.io_pack.len();
            assert!(row < KECCAK_IO_PACK_ROWS, "T_KECCAK_IO_PACK overflow");
            self.io_pack.push(KeccakIoPackSpec {
                active: true,
                perm_idx: perm as u16,
                is_out: false,
                grp: g as u8,
            });
            in_wires[g] = Some([
                Wire(WIRE_KEC_BASE + (row as u32) * 3),
                Wire(WIRE_KEC_BASE + (row as u32) * 3 + 1),
                Wire(WIRE_KEC_BASE + (row as u32) * 3 + 2),
            ]);
        }
        self.kec_force_zero[base_row + 6] = 1;
        self.kec_force_zero[base_row + 7] = 1;
        self.kec_force_zero[base_row + 8] = 1; // lane 24 == 0 (lanes 25,26 unused)
        if let Some(g5) = in_wires[5] {
            self.assert_zero(g5[2]); // lane 17 == 0 (capacity)
        }

        let mut out_wires = Vec::with_capacity(num_out_groups);
        for g in 0..num_out_groups {
            self.kec_io_act[base_row + 9 + g] = 1;
            let row = self.io_pack.len();
            assert!(row < KECCAK_IO_PACK_ROWS, "T_KECCAK_IO_PACK overflow");
            self.io_pack.push(KeccakIoPackSpec {
                active: true,
                perm_idx: perm as u16,
                is_out: true,
                grp: g as u8,
            });
            out_wires.push([
                Wire(WIRE_KEC_BASE + (row as u32) * 3),
                Wire(WIRE_KEC_BASE + (row as u32) * 3 + 1),
                Wire(WIRE_KEC_BASE + (row as u32) * 3 + 2),
            ]);
        }

        (perm, in_wires, out_wires)
    }

    /// Allocate one `keccak_f[1600]` permutation for `KeccakMerkle4Tree`.
    pub fn alloc_keccak_merkle(
        &mut self,
        num_in_groups: usize,
        num_out_groups: usize,
    ) -> (usize, Vec<[Wire; 3]>, Vec<[Wire; 3]>) {
        assert!((1..=6).contains(&num_in_groups));
        assert!((1..=2).contains(&num_out_groups));
        let perm = self.next_perm;
        assert!(perm < N_PERMS, "Stage 3 Keccak perms exceeded {N_PERMS}");
        self.next_perm += 1;

        let base_row = perm << 5;
        let mut in_wires = Vec::with_capacity(num_in_groups);
        for g in 0..num_in_groups {
            self.kec_io_act[base_row + g] = 1;
            let row = self.io_pack.len();
            assert!(row < KECCAK_IO_PACK_ROWS, "T_KECCAK_IO_PACK overflow");
            self.io_pack.push(KeccakIoPackSpec {
                active: true,
                perm_idx: perm as u16,
                is_out: false,
                grp: g as u8,
            });
            in_wires.push([
                Wire(WIRE_KEC_BASE + (row as u32) * 3),
                Wire(WIRE_KEC_BASE + (row as u32) * 3 + 1),
                Wire(WIRE_KEC_BASE + (row as u32) * 3 + 2),
            ]);
        }
        for g in num_in_groups..8 {
            self.kec_force_zero[base_row + g] = 1;
        }
        self.kec_force_zero[base_row + 8] = 1;

        let mut out_wires = Vec::with_capacity(num_out_groups);
        for g in 0..num_out_groups {
            self.kec_io_act[base_row + 9 + g] = 1;
            let row = self.io_pack.len();
            assert!(row < KECCAK_IO_PACK_ROWS, "T_KECCAK_IO_PACK overflow");
            self.io_pack.push(KeccakIoPackSpec {
                active: true,
                perm_idx: perm as u16,
                is_out: true,
                grp: g as u8,
            });
            out_wires.push([
                Wire(WIRE_KEC_BASE + (row as u32) * 3),
                Wire(WIRE_KEC_BASE + (row as u32) * 3 + 1),
                Wire(WIRE_KEC_BASE + (row as u32) * 3 + 2),
            ]);
        }

        (perm, in_wires, out_wires)
    }

    /// Allocate one `keccak_f[1600]` permutation for a 64-byte (2-to-1) Keccak-256 hash (`lanes[0..8]` input,
    /// `lane[8] = 0x01`, `lanes[9..16] = 0`, `lane[16] = 1<<63`, `lanes[17..25] = 0`).
    pub fn alloc_keccak_pair64(&mut self) -> (usize, [[Wire; 3]; 3], Vec<[Wire; 3]>) {
        let perm = self.next_perm;
        assert!(perm < N_PERMS, "Stage 3 Keccak perms exceeded {N_PERMS}");
        self.next_perm += 1;

        let base_row = perm << 5;
        let mut in_wires = [[Wire(0); 3]; 3];
        for g in 0..3 {
            self.kec_io_act[base_row + g] = 1;
            let row = self.io_pack.len();
            assert!(row < KECCAK_IO_PACK_ROWS, "T_KECCAK_IO_PACK overflow");
            self.io_pack.push(KeccakIoPackSpec {
                active: true,
                perm_idx: perm as u16,
                is_out: false,
                grp: g as u8,
            });
            for l in 0..3 {
                in_wires[g][l] = Wire(WIRE_KEC_BASE + (row as u32) * 3 + l as u32);
            }
        }
        let pad1 = self.constant(P128::ONE);
        self.assert_eq(in_wires[2][2], pad1); // lane 8 == 0x01
        self.kec_force_zero[base_row + 3] = 1;
        self.kec_force_zero[base_row + 4] = 1;
        {
            self.kec_io_act[base_row + 5] = 1;
            let row = self.io_pack.len();
            assert!(row < KECCAK_IO_PACK_ROWS, "T_KECCAK_IO_PACK overflow");
            self.io_pack.push(KeccakIoPackSpec {
                active: true,
                perm_idx: perm as u16,
                is_out: false,
                grp: 5,
            });
            let w0 = Wire(WIRE_KEC_BASE + (row as u32) * 3);
            let w1 = Wire(WIRE_KEC_BASE + (row as u32) * 3 + 1);
            let w2 = Wire(WIRE_KEC_BASE + (row as u32) * 3 + 2);
            self.assert_zero(w0); // lane 15 == 0
            let pad80 = self.constant(P128::from_u64(1u64 << 63));
            self.assert_eq(w1, pad80); // lane 16 == 1<<63
            self.assert_zero(w2); // lane 17 == 0
        }
        self.kec_force_zero[base_row + 6] = 1;
        self.kec_force_zero[base_row + 7] = 1;
        self.kec_force_zero[base_row + 8] = 1;

        let mut out_wires = Vec::with_capacity(2);
        for g in 0..2 {
            self.kec_io_act[base_row + 9 + g] = 1;
            let row = self.io_pack.len();
            assert!(row < KECCAK_IO_PACK_ROWS, "T_KECCAK_IO_PACK overflow");
            self.io_pack.push(KeccakIoPackSpec {
                active: true,
                perm_idx: perm as u16,
                is_out: true,
                grp: g as u8,
            });
            out_wires.push([
                Wire(WIRE_KEC_BASE + (row as u32) * 3),
                Wire(WIRE_KEC_BASE + (row as u32) * 3 + 1),
                Wire(WIRE_KEC_BASE + (row as u32) * 3 + 2),
            ]);
        }
        (perm, in_wires, out_wires)
    }

    pub fn finalize(mut self) -> Stage3Circuit {
        assert!(self.gates.len() <= P128_GATES_ROWS);
        assert!(self.simple_gates.len() <= SIMPLE_GATES_ROWS);
        assert!(self.io_pack.len() <= KECCAK_IO_PACK_ROWS);
        let used_gates = self.gates.len();
        let used_simple_gates = self.simple_gates.len();
        let used_io_pack = self.io_pack.len();
        self.gates.resize(
            P128_GATES_ROWS,
            GateSpec {
                q_m: P128::ZERO,
                q_l: P128::ZERO,
                q_r: P128::ZERO,
                q_c: P128::ZERO,
                q_out: P128::ZERO,
                id_a: WIRE_ZERO,
                id_b: WIRE_ZERO,
            },
        );
        self.advices.resize(P128_GATES_ROWS, None);
        self.simple_gates.resize(
            SIMPLE_GATES_ROWS,
            SimpleGateSpec {
                is_add: true,
                id_a: WIRE_ZERO,
                id_b: WIRE_ZERO,
            },
        );
        self.io_pack.resize(
            KECCAK_IO_PACK_ROWS,
            KeccakIoPackSpec {
                active: false,
                perm_idx: 0,
                is_out: false,
                grp: 0,
            },
        );
        let mut gate_mult_c = vec![0u32; P128_GATES_ROWS];
        let mut simple_gate_mult_c = vec![0u32; SIMPLE_GATES_ROWS];
        let mut io_pack_mult = vec![[0u32; 3]; KECCAK_IO_PACK_ROWS];
        let mut bump_id = |id: u32| {
            if id < WIRE_SIMPLE_BASE {
                let idx = (id - WIRE_GATE_BASE) as usize;
                assert!(idx < used_gates, "invalid gate wire ref {id}");
                gate_mult_c[idx] += 1;
            } else if id < WIRE_KEC_BASE {
                let idx = (id - WIRE_SIMPLE_BASE) as usize;
                assert!(idx < used_simple_gates, "invalid simple gate wire ref {id}");
                simple_gate_mult_c[idx] += 1;
            } else {
                let off = (id - WIRE_KEC_BASE) as usize;
                let r = off / 3;
                let l = off % 3;
                assert!(r < used_io_pack, "invalid kec wire ref {id}");
                io_pack_mult[r][l] += 1;
            }
        };
        for g in &self.gates {
            bump_id(g.id_a);
            bump_id(g.id_b);
        }
        for sg in &self.simple_gates {
            bump_id(sg.id_a);
            bump_id(sg.id_b);
        }
        Stage3Circuit {
            gates: self.gates,
            advices: self.advices,
            gate_mult_c,
            simple_gates: self.simple_gates,
            simple_gate_mult_c,
            exec_order: self.exec_order,
            io_pack: self.io_pack,
            io_pack_mult,
            kec_io_act: self.kec_io_act,
            kec_force_zero: self.kec_force_zero,
            used_perms: self.next_perm,
            used_gates,
            used_simple_gates,
            used_io_pack,
        }
    }
}

/// Helper to execute a `Stage3Circuit` witness once all `keccak` permutation inputs and public inputs are populated.
pub fn execute_circuit_witness(
    circuit: &Stage3Circuit,
    pub_inputs: &[u64; NUM_PUB_GATES],
    perm_states_in: &[[u64; 25]], // len <= N_PERMS
) -> Stage3Witness {
    let n_perms = perm_states_in.len();
    assert!(n_perms <= N_PERMS);
    let mut s_states = vec![[[0u64; 25]; KECCAK_STATES]; N_PERMS];
    for (p, st0) in perm_states_in.iter().enumerate() {
        let mut cur = *st0;
        s_states[p][0] = cur;
        for seg in 0..KECCAK_SEGMENTS {
            let (_, _, s1) = keccak_one_round_parts(&cur, 2 * seg);
            let (_, _, s2) = keccak_one_round_parts(&s1, 2 * seg + 1);
            s_states[p][seg + 1] = s2;
            cur = s2;
        }
    }
    if n_perms < N_PERMS {
        let mut pad_traj = [[0u64; 25]; KECCAK_STATES];
        let mut cur = [0u64; 25];
        for seg in 0..KECCAK_SEGMENTS {
            let (_, _, s1) = keccak_one_round_parts(&cur, 2 * seg);
            let (_, _, s2) = keccak_one_round_parts(&s1, 2 * seg + 1);
            pad_traj[seg + 1] = s2;
            cur = s2;
        }
        s_states[n_perms..].fill(pad_traj);
    }

    let mut io_pack_vals = vec![[0u64; 3]; KECCAK_IO_PACK_ROWS];
    let mut wire_vals = vec![P128::ZERO; WIRE_KEC_BASE as usize + KECCAK_IO_PACK_ROWS * 3];
    for (r, spec) in circuit.io_pack.iter().enumerate() {
        if !spec.active {
            continue;
        }
        let st = if spec.is_out {
            &s_states[spec.perm_idx as usize][KECCAK_STATES - 1]
        } else {
            &s_states[spec.perm_idx as usize][0]
        };
        let base_lane = spec.grp as usize * 3;
        for l in 0..3 {
            let v = if base_lane + l < 25 { st[base_lane + l] } else { 0u64 };
            io_pack_vals[r][l] = v;
            wire_vals[WIRE_KEC_BASE as usize + r * 3 + l] = P128::from_u64(v);
        }
    }

    let mut gate_vals = vec![[P128::ZERO; 3]; P128_GATES_ROWS];
    let mut simple_gate_vals = vec![[P128::ZERO; 3]; SIMPLE_GATES_ROWS];

    for &id in &circuit.exec_order {
        if id < WIRE_SIMPLE_BASE {
            let r = (id - WIRE_GATE_BASE) as usize;
            let g = &circuit.gates[r];
            let vc = if r < NUM_PUB_GATES {
                P128::from_u64(pub_inputs[r])
            } else if let Some(adv) = circuit.advices[r] {
                match adv {
                    AdviceKind::BoolBit { src, bit } => {
                        let u = wire_vals[src.0 as usize].0;
                        assert!(u < (1u128 << 64), "BoolBit src wire out of u64 range at gate {r}");
                        P128::from_u64(((u as u64) >> bit) & 1)
                    }
                    AdviceKind::InvNonZero { denom } => {
                        let dv = wire_vals[denom.0 as usize];
                        assert!(!dv.is_zero(), "InvNonZero failed (zero denominator) at gate {r}");
                        dv.inv()
                    }
                }
            } else if !g.q_out.is_zero() {
                let va = wire_vals[g.id_a as usize];
                let vb = wire_vals[g.id_b as usize];
                let lhs = g.q_m * va * vb + g.q_l * va + g.q_r * vb + g.q_c;
                if g.q_out == P128::ONE {
                    lhs
                } else {
                    lhs * g.q_out.inv()
                }
            } else {
                P128::ZERO
            };
            wire_vals[id as usize] = vc;
            let va = wire_vals[g.id_a as usize];
            let vb = wire_vals[g.id_b as usize];
            let chk = g.q_m * va * vb + g.q_l * va + g.q_r * vb + g.q_c - g.q_out * vc;
            assert_eq!(
                chk, P128::ZERO,
                "Stage3 general gate constraint failed at row {r}: g={g:?} va={va:?} vb={vb:?} vc={vc:?} chk={chk:?}"
            );
            gate_vals[r] = [va, vb, vc];
        } else {
            let r = (id - WIRE_SIMPLE_BASE) as usize;
            let sg = &circuit.simple_gates[r];
            let va = wire_vals[sg.id_a as usize];
            let vb = wire_vals[sg.id_b as usize];
            let vc = if sg.is_add { va + vb } else { va * vb };
            wire_vals[id as usize] = vc;
            simple_gate_vals[r] = [va, vb, vc];
        }
    }
    // Check padded rows too
    for r in circuit.used_gates..P128_GATES_ROWS {
        let g = &circuit.gates[r];
        let va = wire_vals[g.id_a as usize];
        let vb = wire_vals[g.id_b as usize];
        gate_vals[r] = [va, vb, P128::ZERO];
    }
    for r in circuit.used_simple_gates..SIMPLE_GATES_ROWS {
        let sg = &circuit.simple_gates[r];
        let va = wire_vals[sg.id_a as usize];
        let vb = wire_vals[sg.id_b as usize];
        let vc = if sg.is_add { va + vb } else { va * vb };
        simple_gate_vals[r] = [va, vb, vc];
    }

    Stage3Witness {
        gate_vals,
        simple_gate_vals,
        io_pack_vals,
        s_states,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_s3_layout_and_gate_builder_keccak_digest() {
        let layout = S3Layout::build();
        println!(
            "S3Layout: P_MAIN_USED={} / {} ({:.1}%), P_FIXED_USED={} / {} ({:.1}%), LOGUP_USED={} / {} ({:.1}%)",
            layout.main_used_cells,
            MAIN_LEN,
            100.0 * layout.main_used_cells as f64 / MAIN_LEN as f64,
            layout.fixed_used_cells,
            FIXED_LEN,
            100.0 * layout.fixed_used_cells as f64 / FIXED_LEN as f64,
            layout.logup_used_leaves,
            LOGUP_LEAVES,
            100.0 * layout.logup_used_leaves as f64 / LOGUP_LEAVES as f64,
        );

        let mut gb = GateBuilder::new();
        let (_perm, in_w, out_w) = gb.alloc_keccak_sponge(32, 2);
        // Bind out[0][0..3] & out[1][0] via arithmetic sum check
        let s01 = gb.add(out_w[0][0], out_w[0][1]);
        let s23 = gb.add(out_w[0][2], out_w[1][0]);
        let sum_w = gb.add(s01, s23);
        // Also assert in[0][0] == pub_wires[0]
        gb.assert_eq(in_w[0].unwrap()[0], gb.pub_wires[0]);

        let circuit = gb.finalize();
        // Run FIPS Keccak256([0x42; 32])
        let mut st = [0u64; 25];
        st[0..4].fill(u64::from_le_bytes([0x42u8; 8]));
        st[4] = 0x01;
        st[16] = 1u64 << 63;
        let mut pub_in = [0u64; NUM_PUB_GATES];
        pub_in[0] = st[0];
        let wit = execute_circuit_witness(&circuit, &pub_in, &[st]);

        let d0 = wit.s_states[0][KECCAK_STATES - 1][0];
        let d1 = wit.s_states[0][KECCAK_STATES - 1][1];
        let d2 = wit.s_states[0][KECCAK_STATES - 1][2];
        let d3 = wit.s_states[0][KECCAK_STATES - 1][3];
        let got_sum = P128::from_u64(d0) + P128::from_u64(d1) + P128::from_u64(d2) + P128::from_u64(d3);
        let val = if sum_w.0 < WIRE_SIMPLE_BASE {
            wit.gate_vals[(sum_w.0 - WIRE_GATE_BASE) as usize][2]
        } else {
            wit.simple_gate_vals[(sum_w.0 - WIRE_SIMPLE_BASE) as usize][2]
        };
        assert_eq!(val, got_sum);
    }
}
