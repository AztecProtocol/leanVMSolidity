use isa::{DerefMode, Op, Program};
use primitives::field::F192;

pub mod keccak {
    pub const ROW_CELLS: usize = verifier::layout::KECCAK_COUNTS;
}

pub mod tables {
    pub use verifier::layout::N_TABLES;
    pub const MIN_COMMITTED_COLUMNS: usize = 8;
}

pub fn from_scalar(value: verifier::E) -> F192 {
    F192::new(value.c0, value.c1, value.c2)
}

pub fn log2_ceil_usize(n: usize) -> usize {
    n.next_power_of_two().trailing_zeros() as usize
}

mod execute;
mod hints;
pub mod trace;

pub use execute::{ExecError, Execution, Fault, Memory, execute};
pub use trace::{Drow, Jrow, Krow, Srow, Trace, Xrow};
