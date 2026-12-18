//! Hint stream types and signature geometry constants used by `placeholders.rs`.

use lean_sphincs::internals as sp;
use lean_xmss::internals::{self as lx, PREFIX_LEN};
use primitives::field::F192;

pub(super) const DIGIT_GROUP: usize = 4;
pub(super) const LX_WINDOW: usize = 8;
const _: () = assert!(lx::W * DIGIT_GROUP == 8 && lx::V.is_multiple_of(DIGIT_GROUP));
const _: () = assert!(lean_xmss::LOG_LIFETIME == 32 && LX_WINDOW == 8);
const _: () = assert!(
    sp::LAYERS == 3
        && sp::LAYER_HEIGHTS[0] == 5
        && sp::LAYER_HEIGHTS[1] == 5
        && sp::LAYER_HEIGHTS[2] == 18
        && sp::FORS_HEIGHT == 10
        && sp::FORS_TREES == 16
        && sp::MD_BYTES == 20
        && sp::W == 4
        && sp::V == 36
        && sp::CHAIN_LEN == 16
        && sp::N == 18
        && sp::ENCODING_INPUT_LEN == 62
        && sp::COUNTER_LEN == 4
        && PREFIX_LEN == 40
        && keccak256::permutations(PREFIX_LEN + sp::FORS_TREES * sp::N) == 3
        && SP_WOTS_BLOCKS == 6
);

/// Named hint entries for a single sub-proof, ordered within each stream.
pub(super) type SubHints = Vec<(&'static str, Vec<F192>)>;

const _: () = assert!(PREFIX_LEN == sp::PREFIX_LEN && PREFIX_LEN == 2 * 16 + 8);

const fn grid_cells(values: usize) -> usize {
    (8 + values).div_ceil(16)
}

pub(super) const WOTS_BLOCKS: usize = keccak256::permutations(PREFIX_LEN + LX_ENDS);
pub(super) const WOTS_STREAM: usize = grid_cells(LX_ENDS) + 1;
const LX_ENDS: usize = lx::V * lx::N;
const _: () = assert!((8 + LX_ENDS) % 16 == 8 && WOTS_STREAM + 2 == WOTS_BLOCKS * keccak256::RATE / 16);

pub(super) const SP_WOTS_BLOCKS: usize = keccak256::permutations(PREFIX_LEN + SP_ENDS);
pub(super) const SP_WOTS_STREAM: usize = grid_cells(SP_ENDS);
const SP_ENDS: usize = sp::V * sp::N;
const _: () = assert!((8 + SP_ENDS).is_multiple_of(16));

pub(super) const SP_ROOTS: usize = grid_cells(SP_FORS_ROOTS);
const SP_FORS_ROOTS: usize = sp::FORS_TREES * sp::N;
const _: () = assert!((8 + SP_FORS_ROOTS) % 16 == 8);
