//! Field-element encodings shared by the host and the guest.

use primitives::field::{F192, g_pow};

/// A count as the guest carries it: in the exponent, `g^n`.
pub(super) fn count(n: usize) -> F192 {
    F192::from(g_pow(n))
}

/// A 16-byte native value as one cell, little-endian: a word whose top limb is zero.
pub(super) fn pack_16_bytes(bytes: &[u8]) -> F192 {
    let lane = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
    F192::new(lane(0), lane(8), 0)
}

/// The lanes of `bytes` padded as Keccak-256 pads them, little endian, then a zero lane.
pub(super) fn padded_lanes(bytes: &[u8]) -> Vec<u64> {
    let padded: Vec<u8> = keccak256::pad(bytes).chain([0; 8]).collect();
    let lanes = padded.as_chunks::<8>().0.iter();
    lanes.map(|lane| u64::from_le_bytes(*lane)).collect()
}
