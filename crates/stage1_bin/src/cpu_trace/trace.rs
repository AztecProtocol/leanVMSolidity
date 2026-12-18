//! Per-opcode trace rows, emitted during execution and assembled into a [`Trace`].
//!
//! A row carries only what the witness fill cannot recover: the step's `(pc, fp)` and the access counts read at access
//! time. Everything else is a function of those: operands and immediates come from `prog[pc]`, addresses from `fp`
//! plus those operands, and values from the final memory image, which is write-once and so still holds what each
//! accessed cell held at the time it was accessed. The rows are the interpreter's largest write stream, so what they do
//! not carry they do not pay for, twice: once writing them and once reading them back.
//!
//! An access count is held as its exponent: the column holds `g^k`, the row `k`,
//! and the fill looks the power up.

/// `XOR` or `MUL` row: the three cells are `fp·g^{a,b,c}`.
pub struct Xrow {
    pub pc: u32,
    pub fp: u32,
    pub ra: u32,
    pub rb: u32,
    pub rc: u32,
    pub bytecode_read: u32,
}
pub struct Srow {
    pub pc: u32,
    pub fp: u32,
    pub r: u32,
    pub bytecode_read: u32,
}
pub struct Drow {
    pub pc: u32,
    pub fp: u32,
    pub r1: u32,
    pub r2: u32,
    pub r3: u32,
    pub bytecode_read: u32,
}
pub struct Jrow {
    pub pc: u32,
    pub fp: u32,
    pub rc: u32,
    pub rd: u32,
    pub rf: u32,
    pub bytecode_read: u32,
}

#[derive(Clone, Copy)]
pub struct Krow {
    pub pc: u32,
    pub fp: u32,
    pub r: [u32; super::keccak::ROW_CELLS],
    pub bytecode_read: u32,
    pub fill: [u64; 3],
}

pub struct Trace {
    pub xor: Vec<Xrow>,
    pub mul: Vec<Xrow>,
    pub set: Vec<Srow>,
    pub deref: Vec<Drow>,
    pub jump: Vec<Jrow>,
    pub keccak: Vec<Krow>,
    pub keccak_inputs: Vec<[u64; primitives::hash::STATE_LANES]>,
    pub bytecode_count: Vec<u32>,
    pub counts: usize,
}

impl Trace {
    pub fn row_counts(&self) -> [usize; super::tables::N_TABLES] {
        [
            self.xor.len(),
            self.mul.len(),
            self.set.len(),
            self.deref.len(),
            self.jump.len(),
            self.keccak.len(),
        ]
    }
}
