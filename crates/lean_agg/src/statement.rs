//! Statement geometry constants shared with `placeholders.rs`.

use super::cells::{pack_16_bytes, padded_lanes};
use primitives::field::F192;

pub(super) const CLAIM_GROUP: usize = 17;
const _: () = assert!((CLAIM_GROUP * CLAIM_CELLS * 16).is_multiple_of(2 * keccak256::RATE));
pub(super) const BIG_GROUPS: usize = 8;

fn packed_claim_cells(p: &[u8; 18], input: &[u8], first: [usize; 6]) -> [F192; CLAIM_INPUT] {
    let lanes = padded_lanes(input);
    let lane = |bytes: &[u8]| {
        let mut out = [0; 8];
        out[..bytes.len()].copy_from_slice(bytes);
        u64::from_le_bytes(out)
    };
    let cell = |a: usize| F192::new(lanes[a], lanes[a + 1], 0);
    let [d1, d2, d3, m0, m1, m2] = first.map(cell);
    [
        F192::new(lane(&p[..8]), lane(&p[8..16]), 0),
        F192::new(lane(&p[16..]), 0, 0),
        d1,
        d2,
        d3,
        m0,
        m1,
        m2,
    ]
}

pub(super) const CLAIM_CELLS: usize = 5;
pub(super) const CLAIM_INPUT: usize = 8;
pub(super) const LX_CLAIM_HINT: usize = 21;
pub(super) const SP_CLAIM_HINT: usize = 18;
pub(super) const STATEMENT_HEADER: usize = 8;

const LX_CLAIM_LANES: [usize; 6] = [2, 4, 6, 10, 12, 14];
const SP_CLAIM_LANES: [usize; 6] = [2, 4, 6, 12, 14, 16];

pub(super) fn lean_xmss_claim_constants() -> [F192; CLAIM_INPUT] {
    use lean_xmss::internals::{N, PUBLIC_PARAM_LEN, RANDOMIZER_LEN, digest_input};
    let input = digest_input(
        &[0; RANDOMIZER_LEN],
        &[0; PUBLIC_PARAM_LEN],
        &[0; N],
        0,
        &[0; lean_xmss::MESSAGE_LEN],
    );
    packed_claim_cells(&[0; PUBLIC_PARAM_LEN], &input, LX_CLAIM_LANES)
}

pub(super) fn lean_sphincs_claim_constants() -> [F192; CLAIM_INPUT] {
    use lean_sphincs::internals::{N, digest_input};
    let input = digest_input(&[0; N], &[0; N], &[0; N], &[0; lean_sphincs::MESSAGE_LEN]);
    packed_claim_cells(&[0; N], &input, SP_CLAIM_LANES)
}

pub(super) fn frame_cells(frame: &[u8; 42]) -> [F192; 2] {
    [pack_16_bytes(&frame[10..]), pack_16_bytes(&frame[26..])]
}

pub(super) fn lean_xmss_frame_cell() -> F192 {
    pack_16_bytes(&lean_xmss::internals::FRAME[10..])
}
