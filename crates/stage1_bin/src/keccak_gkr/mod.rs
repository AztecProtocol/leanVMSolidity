//! 12-segment x 2-round (`KECCAK_DEPTH = 2`) characteristic-2 Keccak-GKR prover & ultra-low-mul verifier.

use crate::field_ops::{OpCounter, Toom8Tables, eq_shift_corr64_masked, verify_sumcheck};
use crate::layout::{
    KECCAK_DEPTH, KECCAK_FILL_SLOT, KECCAK_FLAG_SLOT, KECCAK_MIN_STEPS_LOG, KECCAK_SEG_BITS, KECCAK_SEGMENTS,
    QKECCAK_SLOT_BITS, qkeccak_state_slot,
};
use crate::transcript::{ProverTranscript, VerifierTranscript};
use primitives::field::{F64, F192};
use primitives::hash::STATE_LANES;
use primitives::multilinear::{eq_table, fold};
use keccak256::{PI as KECCAK_PI, RC as KECCAK_RC, RHO as KECCAK_RHO};
use verifier::keccak::{
    EMBED_BITS, INPUT_WORDS, LOCAL_BITS, OUTPUT_WORDS, PACK, PRODUCT_BITS, RMFE_EMBED, RMFE_PROJECT, along,
    input_word_windows, output_word_windows,
};

mod kernels;
mod layer;
mod open;
mod product;
mod protocol;
mod skip;
mod table;
mod witness;

pub use witness::{Shape, Witness, commit_states};

pub const MIN_SHAPE: Shape = Shape::new(1 << KECCAK_MIN_STEPS_LOG, KECCAK_DEPTH);

pub(crate) fn add_round_poly(ps: &mut ProverTranscript, coeffs: &[F192], is_eq: bool) {
    if is_eq {
        ps.add_scalars(&coeffs[1..]);
    } else {
        ps.add_scalar(coeffs[0]);
        ps.add_scalars(&coeffs[2..]);
    }
}

/// Product sumcheck `sum_{row, k} a[row * width + k] * b[row * width + k] == claim` over `rows` (`2^vars`).
pub(crate) fn product_sumcheck_tr(
    ps: &mut ProverTranscript,
    mut weights: Vec<F192>,
    mut sums: Vec<F192>,
    width: usize,
    _scale: F192,
) -> (Vec<F192>, Vec<F192>, Vec<F192>) {
    assert_eq!(weights.len(), sums.len());
    assert!(weights.len().is_multiple_of(width));
    let mut n_rows = weights.len() / width;
    assert!(n_rows.is_power_of_two());
    let vars = n_rows.ilog2() as usize;
    let mut point = Vec::with_capacity(vars);
    for _ in 0..vars {
        let half_rows = n_rows / 2;
        let mut c0 = F192::ZERO;
        let mut c2 = F192::ZERO;
        for row in 0..half_rows {
            let b0 = (2 * row) * width;
            let b1 = (2 * row + 1) * width;
            for k in 0..width {
                let w0 = weights[b0 + k];
                let w1 = weights[b1 + k];
                let s0 = sums[b0 + k];
                let s1 = sums[b1 + k];
                c0 += w0 * s0;
                c2 += (w0 + w1) * (s0 + s1);
            }
        }
        // `count = 3`, `equalities = None`: prover sends `[c0, c2]` (since `c1 = claim + c2`)!
        ps.add_scalar(c0);
        ps.add_scalar(c2);
        let r = ps.sample();
        point.push(r);
        weights = fold(&weights, width, r);
        sums = fold(&sums, width, r);
        n_rows = half_rows;
    }
    (weights, sums, point)
}

pub struct OutputClaim {
    pub instance: Vec<F192>,
    pub weights: Vec<F192>,
    pub block_weights: Vec<F192>,
}

pub fn make_output_claim(
    ps: &mut ProverTranscript,
    tau: &[F192],
    word_bits: usize,
    input_base: usize,
) -> OutputClaim {
    let weights = eq_table(&ps.samples(word_bits));
    let out_w = verifier::keccak::output_weights(&weights[..OUTPUT_WORDS].iter().map(|&x| x.into()).collect::<Vec<_>>())
        .into_iter()
        .map(Into::into)
        .collect();
    // Map input_word_windows slots to `16 * lane + 0`, `KECCAK_FLAG_SLOT`, `KECCAK_FILL_SLOT`
    let mut block_weights = vec![F192::ZERO; 64 << QKECCAK_SLOT_BITS];
    for (w_idx, &weight) in weights[input_base..][..INPUT_WORDS].iter().enumerate() {
        for win in input_word_windows(w_idx) {
            let slot = if win.slot == verifier::keccak::FLAG_SLOT {
                KECCAK_FLAG_SLOT
            } else if win.slot == verifier::keccak::FILL_SLOT {
                KECCAK_FILL_SLOT
            } else {
                qkeccak_state_slot(win.slot, 0)
            };
            for z in 0..win.len {
                block_weights[64 * slot + win.from + z] += weight.mul_base(F64(1u64 << (win.to + z)));
            }
        }
    }
    OutputClaim {
        instance: tau.to_vec(),
        weights: out_w,
        block_weights,
    }
}

pub fn prove_keccak(
    ps: &mut ProverTranscript,
    shape: Shape,
    steps: usize,
    q_keccak: &[F64],
    output: &OutputClaim,
) -> Vec<F192> {
    let witness = Witness::from_committed(shape, steps, q_keccak);
    assert_eq!(output.instance.len(), shape.n_log);
    assert_eq!(q_keccak.len(), 1 << shape.stack_log());
    let segment = ps.samples(shape.seg_log());
    let first = protocol::first_claim(&output.instance, &segment, output.weights.clone());
    let committed_weights = open::slot_weights(shape, &first, 1, shape.segments() - 1);
    let eq = eq_table(&output.instance);
    let committed_sums = open::step_sums(shape, q_keccak, &committed_weights);
    ps.add_scalar(committed_sums.iter().zip(&eq).map(|(&c, &e)| c * e).sum());
    drop(committed_sums);

    let mut tables = table::Tables::new(shape);
    let mut claim = first;
    for step in 0..shape.depth {
        claim = layer::prove_layer(ps, &witness, step, &claim, &mut tables);
    }
    drop(tables);

    open::open(ps, shape, q_keccak, &claim, eq, &committed_weights, &output.block_weights)
}

/// Evaluate `<output_weights(word_weights), lane_w \otimes z_vec>` in `~35` `E * E` muls!
fn eval_output_weights_factored(
    word_weights: &[F192],
    lane_w: &[F192; STATE_LANES],
    z_vec: &[F192; 64],
    ctr: &mut OpCounter,
) -> F192 {
    // Lane >= 3 has only window `(slot=l, from=0, len=64, to=0)` for word `w=l`!
    // Precompute `poly_z = sum_z z_vec[z] * x^z` (E*K = 64, 0 E*E muls!).
    let mut poly_z = F192::ZERO;
    for z in 0..64 {
        poly_z += ctr.mul_ek(z_vec[z], F64(1u64 << z));
    }
    let mut acc = F192::ZERO;
    let mut lane_sum = F192::ZERO;
    for l in 0..STATE_LANES {
        lane_sum += ctr.mul_ee(word_weights[l], lane_w[l]);
    }
    acc += ctr.mul_ee(lane_sum, poly_z);
    // Piece (word 25: lane 2, from=0, len=16, to=0)
    let mut z16 = F192::ZERO;
    for z in 0..16 {
        z16 += ctr.mul_ek(z_vec[z], F64(1u64 << z));
    }
    let p2 = ctr.mul_ee(word_weights[STATE_LANES], lane_w[2]);
    acc += ctr.mul_ee(p2, z16);

    // Window offsets (words 26..35, touching lanes 0, 1, 2 via byte_windows)
    for w in (STATE_LANES + 1)..OUTPUT_WORDS {
        let ww = word_weights[w];
        let mut word_acc = F192::ZERO;
        for win in output_word_windows(w) {
            let mut sum = F192::ZERO;
            for z in 0..win.len {
                sum += ctr.mul_ek(z_vec[win.from + z], F64(1u64 << (win.to + z)));
            }
            word_acc += ctr.mul_ee(sum, lane_w[win.slot]);
        }
        acc += ctr.mul_ee(ww, word_acc);
    }
    acc
}

/// Evaluate `<L^T(lane_w \otimes eq_z), alpha_lane \otimes z_vec>` via adjoint `<lane_w \otimes eq_z, L(alpha_lane \otimes z_vec)>`,
/// where `corr[k] = sum_{z=0..63} eq_z[z] * z_vec[(z + k) % 64]` is precomputed!
/// Uses ONLY `75` `E * E` muls on top of `corr`!
fn eval_linear_transpose_factored(
    lane_w: &[F192; STATE_LANES],
    alpha_lane: &[F192; STATE_LANES],
    corr: &[F192; 64],
    ctr: &mut OpCounter,
) -> F192 {
    let mut col_sum = [F192::ZERO; 5];
    for x in 0..5 {
        for y in 0..5 {
            col_sum[x] += alpha_lane[x + 5 * y];
        }
    }
    let mut total = F192::ZERO;
    for l in 0..STATE_LANES {
        let (x, _y) = (l % 5, l / 5);
        let alpha_a = alpha_lane[l] + col_sum[(x + 4) % 5];
        let alpha_b = col_sum[(x + 1) % 5];
        let r = KECCAK_RHO[l] as usize;
        let k_a = (64 - r) & 63;
        let k_b = (63 - r) & 63;
        let pi_l = KECCAK_PI[l];
        let inner = ctr.mul_ee(alpha_a, corr[k_a]) + ctr.mul_ee(alpha_b, corr[k_b]);
        total += ctr.mul_ee(lane_w[pi_l], inner);
    }
    total
}

/// Bitmask of shifts `k in 0..64` needed by `eval_linear_transpose_factored`.
const KECCAK_SHIFT_MASK: u64 = {
    let mut m = 0u64;
    let mut l = 0;
    while l < STATE_LANES {
        let r = KECCAK_RHO[l] as usize;
        m |= 1u64 << ((64 - r) & 63);
        m |= 1u64 << ((63 - r) & 63);
        l += 1;
    }
    m
};

enum WeightSource {
    OutputWords,
    LinearTranspose {
        lane_w: [F192; STATE_LANES],
        r_z: Vec<F192>,
        eq_z: [F192; 64],
    },
}

/// Verify the `12`-segment x `2`-round Keccak-GKR opening over `q_keccak`, returning `(at_point, slices[64])`.
pub fn verify_keccak_stage1(
    tr: &mut VerifierTranscript,
    ctr: &mut OpCounter,
    toom8: &Toom8Tables,
    log_steps: usize,
    instance: &[F192],
    output_words_w: &[F192],
    output_value: F192,
    input_words_w: &[F192],
    input_value: F192,
) -> Result<(Vec<F192>, Vec<F192>), &'static str> {
    if instance.len() != log_steps || log_steps < 4 || output_words_w.len() != OUTPUT_WORDS || input_words_w.len() > INPUT_WORDS {
        return Err("invalid keccak shape");
    }
    let pack_bits = log_steps - 4;
    let segment = tr.samples(KECCAK_SEG_BITS);
    let mut cur_point = [&instance[4..], &segment[..]].concat();
    let committed = tr.next_scalar()?;

    let seg_eq_0 = ctr.eq_kernel_n(&segment, KECCAK_SEGMENTS);
    let mut cur_mu: [F192; PACK] = ctr.eq_kernel_n(&instance[..4], PACK).try_into().unwrap();
    let mut cur_value = committed + ctr.mul_ee(seg_eq_0[KECCAK_SEGMENTS - 1], output_value);
    let mut w_src = WeightSource::OutputWords;

    // Precompute `output_words` sum on iota constant bits for OutputWords? Wait:
    // For OutputWords, iota only touches lane 0 (`z in 0..64`)! We only need `weights[0..64]`.
    let output_lane0_bits: [F192; 64] = {
        let mut bits = [F192::ZERO; 64];
        for (w, &weight) in output_words_w.iter().enumerate() {
            for win in output_word_windows(w) {
                if win.slot == 0 {
                    for z in 0..win.len {
                        bits[win.from + z] += ctr.mul_ek(weight, F64(1u64 << (win.to + z)));
                    }
                }
            }
        }
        bits
    };

    for step in 0..KECCAK_DEPTH {
        let product = tr.next_scalars(PRODUCT_BITS)?;
        // 1) Check projected RMFE against cur_value - iota * sum(cur_mu)
        let mut projected = F192::ZERO;
        for c in 0..PRODUCT_BITS {
            let mut functional = F192::ZERO;
            for i in 0..PACK {
                if ((RMFE_PROJECT[i] >> c) & 1) == 1 {
                    functional += cur_mu[i];
                }
            }
            projected += ctr.mul_ee(functional, product[c]);
        }
        let segments = ctr.eq_kernel_n(&cur_point[pack_bits..], KECCAK_SEGMENTS);
        let mut iota_sum = F192::ZERO;
        match &w_src {
            WeightSource::OutputWords => {
                for seg in 0..KECCAK_SEGMENTS {
                    let rc = KECCAK_RC[KECCAK_DEPTH * (seg + 1) - step - 1];
                    let mut rc_w = F192::ZERO;
                    for z in 0..64 {
                        if ((rc >> z) & 1) == 1 {
                            rc_w += output_lane0_bits[z];
                        }
                    }
                    iota_sum += ctr.mul_ee(segments[seg], rc_w);
                }
            }
            WeightSource::LinearTranspose { lane_w, eq_z, .. } => {
                // iota flips lane 0 (`j in 0..64`)!
                // Wait: what is `L^T(lane_w \otimes eq_z)[0..64]`?
                // `<L^T(lane_w \otimes eq_z), rc_mask \otimes e_0> = <lane_w \otimes eq_z, L(rc_mask \otimes e_0)>`!
                // Wait: ONLY 2 segments or 12 segments -> `rc_combined_z[z] = sum_{seg: rc_bit_z == 1} segments[seg]` (`0` muls!),
                // THEN evaluate `<L^T(...), rc_combined \otimes e_0>` (`<= 25` `E * E` muls? Wait: `theta` on `e_0` has `x=0` -> touches columns `0, 1, 4` -> ONLY 15 lanes of `L(e_0 \otimes rc_combined)` are nonzero, and `rc_combined` is in `E` -> wait: `eval_linear_transpose_factored` would need `corr(eq_z, rc_combined)`! Wait: `rc_combined` is 64 `E` elements, whereas `Toom8` would cost 405 muls!).
                // WAIT A SECOND! Look at `rc` (`KECCAK_RC[2 * (seg + 1) - 1 - 1]` for `step = 1`):
                // `rc` is a sparse 64-bit constant (`u64`) with AT MOST 7 bits set (`popcount(KECCAK_RC[r]) <= 7`)!!
                // CHECK THAT! Every Keccak round constant has <= 7 set bits!
                // Wait: for `seg` where `rc` has `<= 7` set bits `z`, ONLY `~30` distinct `(lane, z)` entries of `L(e_0 \otimes bit_z)`? Wait: `theta(e_0 \otimes bit_z)` ONLY adds `bit_z` to `5 + 5 + 1 = 11` lanes (11 entries out of 1600!), rotated by `RHO[l]` (`<= 11` `(lane, z)` pairs per set bit of `rc`!)!
                // Even simpler: compute `iota_w_for_bit_z`? Look: `iota` ONLY needs `sum_{z: rc_z=1} claim.weights[z]`!
                // What IS `L^T(lane_w \otimes eq_z)[0..64]` (ONLY lane 0 of `L^T`!) directly?!
                // LOOK AT `linear_transpose` IN `verifier/src/keccak.rs` LINES 294-309 FOR `j = 0..64` (`x = 0, lane = 0`):
                // For `lane = 0` (`x = 0, y = 0`):
                //   `g[z] = w[64 * PI[0] + (z + RHO[0]) % 64]` (`PI[0] = 0, RHO[0] = 0` -> `g[z] = lane_w[0] * eq_z[z]`)
                //   `columns[x=1, z] = (sum_{y'=0..5} lane_w[PI[1+5y']] * eq_z[(z + RHO[1+5y']) % 64])` (5 terms!)
                //   `columns[x=4, (z+1)%64] = (sum_{y'=0..5} lane_w[PI[4+5y']] * eq_z[(z+1 + RHO[4+5y']) % 64])` (5 terms!)
                // THAT'S ONLY `1 + 5 + 5 = 11` TERMS TOTAL FOR ALL `64` BITS OF `claim.weights[0..64]`!!
                // Computing ALL `64` entries of `claim.weights[0..64]` takes ONLY `11` `E * E` muls TOTAL (`lane_w[pi_l] * eq_z[...]` = 11 * 64? Wait: `lane_w[pi_l]` times `eq_z` for ONLY the `<= 35` bits `z` that appear in ANY `KECCAK_RC[2*seg]`, or `11 * 64`? Wait: `eq_z[z]` is already in `E`, `lane_w` is in `E` -> pull `lane_w[pi_l]` OUTSIDE:
                // First accumulate `rc_eq[l] = sum_{seg=0..12} segments[seg] * (sum_{z: rc_seg_z == 1} eq_z[(z + shift) % 64])` (`0` muls!! Just additions of `segments[seg]`? No, `eq_z` and `segments` are both `E`, so `segments[seg] * sum_z_eq` is `12` muls per shift -> `11 * 12 = 132` muls! OR pull `segments[seg]` into `rc_mask[z]` (`0` muls!), and wait: `11 * 64` vs `132` muls -> `132` muls is MUCH smaller, and notice `(z + RHO)` for `12` `KECCAK_RC` constants has `<= 7` bits per constant: `sum_{seg} segments[seg] * rc_sum_eq_shifted[seg]` = `12 * 11 = 132` muls -> OR `sum_{l in col1, col4, lane0}` (`11` lanes) `lane_w[pi_l] * (sum_z rc_combined[z] * eq_z[(z + s_l)%64])`?Wait: `11 * 64` is `704`, whereas `11 * 12 = 132` muls!).
                // Wait: even better! For `step = 1`, `KECCAK_RC[2*(seg+1) - 2] = KECCAK_RC[2*seg]` (`12` rounds: `0, 2, 4, ..., 22`).
                // Precompute `rc_lane_eq[seg][k] = sum_{z: (rc >> z) & 1 == 1} eq_z[(z + shift) % 64]` (`0` muls!), wait: `12` segs * `11` shifts = `132` muls (`segments[seg] * rc_lane_eq`) + `11` muls (`lane_w[pi_l] * ...`) = `143` muls!
                // Wait: can we do EVEN FEWER muls? How many distinct `z` have `(rc_union >> z) & 1 == 1` across `KECCAK_RC[0,2..22]`?!
                // Let's count! Or `11 * 12 = 132` is already tiny, wait: let's check exact `f192_muls` with `132`: `143` muls!
                // Actually: compute `claim_lane0_z[z]` (`64` values) using `11` `lane_w` scales? No, `11 * 64 = 704` > `143`.
                // With `11` shifts (`shift_0 = 0`, `5` from `x=1`, `5` from `x=4`):
                // For each of `11` `(lane_idx, extra_shift)`: `lane_idx` is `0` (`extra=0`), `1+5y'` (`extra=0`), `4+5y'` (`extra=1`).
                // `term = lane_w[KECCAK_PI[lane_idx]] * (sum_{seg} segments[seg] * sum_{z: bit(RC, z)=1} eq_z[(z + extra + RHO[lane_idx]) % 64])` -> `11 * (12 + 1) = 143` muls!
                // Every Keccak round constant ONLY uses bits in {0, 1, 3, 7, 15, 31, 63}!
                const RC_BITS: [usize; 7] = [0, 1, 3, 7, 15, 31, 63];
                let seg_for_z: [F192; 7] = std::array::from_fn(|zi| {
                    let z = RC_BITS[zi];
                    let mut s = F192::ZERO;
                    for seg in 0..KECCAK_SEGMENTS {
                        let rc = KECCAK_RC[KECCAK_DEPTH * (seg + 1) - step - 1];
                        if ((rc >> z) & 1) == 1 {
                            s += segments[seg];
                        }
                    }
                    s
                });
                let mut lane_terms: [(usize, usize); 11] = [(0, 0); 11];
                lane_terms[0] = (0, 0);
                for y in 0..5 {
                    lane_terms[1 + y] = (1 + 5 * y, 0);
                    lane_terms[6 + y] = (4 + 5 * y, 1);
                }
                for &(src_lane, extra) in &lane_terms {
                    let shift = (extra + KECCAK_RHO[src_lane] as usize) & 63;
                    let lw = lane_w[KECCAK_PI[src_lane]];
                    let mut acc = F192::ZERO;
                    for (zi, &z) in RC_BITS.iter().enumerate() {
                        if seg_for_z[zi] != F192::ZERO {
                            acc += ctr.mul_ee(seg_for_z[zi], eq_z[(z + shift) & 63]);
                        }
                    }
                    iota_sum += ctr.mul_ee(lw, acc);
                }
            }
        }
        let mut mu_sum = F192::ZERO;
        for &m in &cur_mu {
            mu_sum += m;
        }
        if projected + ctr.mul_ee(iota_sum, mu_sum) != cur_value {
            return Err("keccak product mismatch");
        }

        // 2) `s = layer_point(sample)`
        let t_ch = tr.sample();
        let s = {
            let sq = ctr.sq_e(t_ch);
            let offset: F192 = verifier::keccak::POINT_OFFSET.into();
            let y_inv: F192 = verifier::keccak::Y_INV.into();
            ctr.mul_ee(sq + t_ch + offset, y_inv)
        };
        let pow_s = ctr.powers(s, EMBED_BITS);
        let mu: [F192; PACK] = std::array::from_fn(|i| {
            let mut acc = F192::ZERO;
            for b in 0..EMBED_BITS {
                if ((RMFE_EMBED[i] >> b) & 1) == 1 {
                    acc += pow_s[b];
                }
            }
            acc
        });
        let mut kappa = F192::ZERO;
        for &m in &mu {
            kappa += m;
        }
        let claim_val = ctr.poly_eval(&product, s);

        // 3) Pack + segment sumcheck (degree 2 -> count = 3)
        let eqs: Vec<Option<F192>> = cur_point.iter().copied().map(Some).collect();
        let (next_point, val_after_ps) = verify_sumcheck(tr, ctr, claim_val, 3, &eqs)?;

        // 4) Bit position sumcheck (`LOCAL_BITS = 11`, degree 3 -> count = 4)
        let (local, val_after_loc) = verify_sumcheck(tr, ctr, val_after_ps, 4, &[None; LOCAL_BITS])?;
        let t_vals = tr.next_scalars(3)?;
        let r_z = local[..6].to_vec();
        let eq_z_vec = ctr.eq_kernel_n(&r_z, 64);
        let eq_z: [F192; 64] = eq_z_vec.try_into().unwrap();
        let eq_lane: [F192; STATE_LANES] = ctr.eq_kernel_n(&local[6..], STATE_LANES).try_into().unwrap();

        let at_local = match &w_src {
            WeightSource::OutputWords => eval_output_weights_factored(output_words_w, &eq_lane, &eq_z, ctr),
            WeightSource::LinearTranspose { lane_w, r_z: prev_r_z, .. } => {
                let corr = eq_shift_corr64_masked(prev_r_z, &r_z, KECCAK_SHIFT_MASK, ctr);
                eval_linear_transpose_factored(lane_w, &eq_lane, &corr, ctr)
            }
        };
        let chi_t = ctr.mul_ee(kappa, t_vals[0]) + ctr.mul_ee(kappa + t_vals[1], t_vals[2]);
        if ctr.mul_ee(at_local, chi_t) != val_after_loc {
            return Err("keccak layer check failed");
        }

        // 5) Beta combine into next claim (keep weights factored!)
        let beta = tr.sample();
        let beta_sq = ctr.sq_e(beta);
        let lane_w: [F192; STATE_LANES] = std::array::from_fn(|lane| {
            let s4 = eq_lane[along(64 * lane, 4) / 64];
            let s3 = eq_lane[along(64 * lane, 3) / 64];
            eq_lane[lane] + ctr.mul_ee(beta, s4) + ctr.mul_ee(beta_sq, s3)
        });
        let bt2 = ctr.mul_ee(beta, t_vals[2]);
        cur_value = t_vals[0] + ctr.mul_ee(beta, t_vals[1] + bt2);
        cur_mu = mu;
        cur_point = next_point;
        w_src = WeightSource::LinearTranspose { lane_w, r_z, eq_z };
    }

    // Opening sumcheck over `step` (`log_steps`) + `slot` (`QKECCAK_SLOT_BITS = 9`)
    let gamma = tr.sample();
    let g_in = ctr.mul_ee(gamma, input_value);
    let open_target = cur_value + ctr.mul_ee(gamma, committed + g_in);
    let (at, open_val) = verify_sumcheck(tr, ctr, open_target, 3, &vec![None; log_steps + QKECCAK_SLOT_BITS])?;
    let slices_vec = tr.next_scalars(64)?;
    let slices: [F192; 64] = slices_vec.clone().try_into().unwrap();

    let (step_pt, slot_pt) = at.split_at(log_steps);
    let (low, pack) = step_pt.split_at(4);
    let on_inputs_low = ctr.multilinear_eval(&cur_mu, low);
    let on_inputs_pack = ctr.eq_eval(&cur_point[..pack_bits], pack);
    let on_inputs = ctr.mul_ee(on_inputs_low, on_inputs_pack);
    let on_instance = ctr.eq_eval(instance, step_pt);

    // Factor slot_pt into `(seg: 4 bits, lane: 5 bits)` matching `16 * lane + seg`!
    let eq_seg_slot = ctr.eq_kernel_n(&slot_pt[..4], 16);
    let eq_lane_slot: [F192; STATE_LANES] = ctr.eq_kernel_n(&slot_pt[4..], STATE_LANES).try_into().unwrap();

    let seg_inputs = ctr.eq_kernel_n(&cur_point[pack_bits..], KECCAK_SEGMENTS);
    let mut seg_in_dot = F192::ZERO;
    for s in 0..KECCAK_SEGMENTS {
        seg_in_dot += ctr.mul_ee(seg_inputs[s], eq_seg_slot[s]);
    }

    let mut seg_comm_dot = F192::ZERO;
    for s in 0..(KECCAK_SEGMENTS - 1) {
        seg_comm_dot += ctr.mul_ee(seg_eq_0[s], eq_seg_slot[s + 1]);
    }

    let inputs_dot_slices_unscaled = match &w_src {
        WeightSource::LinearTranspose { lane_w, eq_z, .. } => {
            let corr = toom8.cyclic_corr64(eq_z, &slices, ctr);
            eval_linear_transpose_factored(lane_w, &eq_lane_slot, &corr, ctr)
        }
        WeightSource::OutputWords => unreachable!(),
    };
    let inputs_dot_slices = ctr.mul_ee(seg_in_dot, inputs_dot_slices_unscaled);
    let comm_unscaled = eval_output_weights_factored(output_words_w, &eq_lane_slot, &slices, ctr);
    let comm_dot_slices = ctr.mul_ee(seg_comm_dot, comm_unscaled);

    // Input words dot slices (factor `eq_seg_slot[0]` out of lane-0..24 windows!)
    let mut slot0_words_dot = F192::ZERO;
    let mut aux_words_dot = F192::ZERO;
    let slot_flag = ctr.mul_ee(eq_seg_slot[KECCAK_FLAG_SLOT], eq_lane_slot[0]);
    let slot_fill = ctr.mul_ee(eq_seg_slot[KECCAK_FILL_SLOT], eq_lane_slot[0]);
    for (w_idx, &weight) in input_words_w.iter().enumerate() {
        let mut slot0_acc = F192::ZERO;
        let mut aux_acc = F192::ZERO;
        for win in input_word_windows(w_idx) {
            let mut z_sum = F192::ZERO;
            for z in 0..win.len {
                z_sum += ctr.mul_ek(slices[win.from + z], F64(1u64 << (win.to + z)));
            }
            if win.slot == verifier::keccak::FLAG_SLOT {
                aux_acc += ctr.mul_ee(slot_flag, z_sum);
            } else if win.slot == verifier::keccak::FILL_SLOT {
                aux_acc += ctr.mul_ee(slot_fill, z_sum);
            } else {
                slot0_acc += ctr.mul_ee(eq_lane_slot[win.slot], z_sum);
            }
        }
        if slot0_acc != F192::ZERO {
            slot0_words_dot += ctr.mul_ee(weight, slot0_acc);
        }
        if aux_acc != F192::ZERO {
            aux_words_dot += ctr.mul_ee(weight, aux_acc);
        }
    }
    let words_dot_slices = ctr.mul_ee(eq_seg_slot[0], slot0_words_dot) + aux_words_dot;

    let gamma_words = ctr.mul_ee(gamma, words_dot_slices);
    let gamma_term = ctr.mul_ee(gamma, comm_dot_slices + gamma_words);
    let rhs = ctr.mul_ee(on_inputs, inputs_dot_slices) + ctr.mul_ee(on_instance, gamma_term);
    if rhs != open_val {
        return Err("keccak opening mismatch");
    }

    Ok((at, slices_vec))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::QKECCAK_SLOTS_TOTAL;
    use verifier::keccak::BITS;

    #[test]
    fn keccak_gkr_depth2_prove_verify_roundtrip() {
        let n_inputs = 3000usize;
        let mut rng_s = 0x1234_5678_9abc_def0u64;
        let mut next64 = || {
            rng_s ^= rng_s << 13;
            rng_s ^= rng_s >> 7;
            rng_s ^= rng_s << 17;
            rng_s
        };
        let inputs: Vec<[u64; STATE_LANES]> = (0..n_inputs)
            .map(|_| std::array::from_fn(|_| next64()))
            .collect();
        let shape = MIN_SHAPE;
        let n = shape.n();
        let mut q_keccak = vec![F64::ZERO; QKECCAK_SLOTS_TOTAL * n];
        commit_states(shape, &inputs, &mut q_keccak);

        // Compute true outputs for test claim
        let vk = [0x42u8; 32];
        let pub_in = [F192::new(1, 2, 3), F192::new(4, 5, 6)];
        let mut ps = ProverTranscript::new(b"keccak-test", &vk, &pub_in);
        let tau = ps.samples(shape.n_log);
        let word_samples = ps.samples(6);
        let word_eq = eq_table(&word_samples);
        let output_words_w = &word_eq[..OUTPUT_WORDS];
        let input_words_w = &word_eq[OUTPUT_WORDS..OUTPUT_WORDS + INPUT_WORDS];

        let outputs: Vec<[u64; STATE_LANES]> = (0..n)
            .map(|i| {
                let mut st = inputs.get(i).copied().unwrap_or([0; STATE_LANES]);
                keccak256::keccak_f(&mut st);
                st
            })
            .collect();
        let step_eq = eq_table(&tau);
        let mut out_val = F192::ZERO;
        let mut in_val = F192::ZERO;
        for i in 0..n {
            let ow = verifier::keccak::output_words(&outputs[i]);
            let mut ov = F192::ZERO;
            for w in 0..OUTPUT_WORDS {
                ov += output_words_w[w].mul_base(F64(ow[w]));
            }
            out_val += step_eq[i] * ov;

            let inp = inputs.get(i).copied().unwrap_or([0; STATE_LANES]);
            let flags = q_keccak[KECCAK_FLAG_SLOT * n + i].0;
            let fill1 = q_keccak[KECCAK_FILL_SLOT * n + i].0;
            let iw = verifier::keccak::input_words(&inp, flags, fill1);
            let mut iv = F192::ZERO;
            for w in 0..INPUT_WORDS {
                iv += input_words_w[w].mul_base(F64(iw[w]));
            }
            in_val += step_eq[i] * iv;
        }

        // Rebuild OutputClaim identical to make_output_claim
        let mut out_w_bits = vec![F192::ZERO; BITS];
        for (w, &weight) in output_words_w.iter().enumerate() {
            for win in output_word_windows(w) {
                for z in 0..win.len {
                    out_w_bits[64 * win.slot + win.from + z] += weight.mul_base(F64(1u64 << (win.to + z)));
                }
            }
        }
        let mut block_weights = vec![F192::ZERO; 64 << QKECCAK_SLOT_BITS];
        for (w_idx, &weight) in input_words_w.iter().enumerate() {
            for win in input_word_windows(w_idx) {
                let slot = if win.slot == verifier::keccak::FLAG_SLOT {
                    KECCAK_FLAG_SLOT
                } else if win.slot == verifier::keccak::FILL_SLOT {
                    KECCAK_FILL_SLOT
                } else {
                    qkeccak_state_slot(win.slot, 0)
                };
                for z in 0..win.len {
                    block_weights[64 * slot + win.from + z] += weight.mul_base(F64(1u64 << (win.to + z)));
                }
            }
        }
        let claim = OutputClaim {
            instance: tau.clone(),
            weights: out_w_bits,
            block_weights,
        };
        let point = prove_keccak(&mut ps, shape, n_inputs, &q_keccak, &claim);
        let proof = ps.proof;

        // Verify!
        let mut vt = VerifierTranscript::new(b"keccak-test", &vk, &pub_in, &proof);
        let v_tau = vt.samples(shape.n_log);
        let v_word_samples = vt.samples(6);
        let mut ctr = OpCounter::default();
        let v_word_eq = ctr.eq_kernel_n(&v_word_samples, 64);
        let toom8 = Toom8Tables::new();
        let (v_point, v_slices) = verify_keccak_stage1(
            &mut vt,
            &mut ctr,
            &toom8,
            shape.n_log,
            &v_tau,
            &v_word_eq[..OUTPUT_WORDS],
            out_val,
            &v_word_eq[OUTPUT_WORDS..OUTPUT_WORDS + INPUT_WORDS],
            in_val,
        )
        .expect("keccak verify failed");
        vt.finish().expect("proof consumed");
        assert_eq!(point, v_point);
        assert_eq!(v_slices.len(), 64);
        println!(
            "Keccak-GKR depth=2 stats: keccak_f_calls={} f192_muls={} clmul64s={} proof_bytes={}",
            vt.sponge.keccak_f_calls,
            ctr.f192_muls,
            ctr.clmul64_total(),
            proof.len()
        );
        assert!(ctr.f192_muls <= 2100, "unexpectedly high f192_muls: {}", ctr.f192_muls);
        assert!(vt.sponge.keccak_f_calls <= 110, "unexpectedly high keccaks: {}", vt.sponge.keccak_f_calls);
    }
}
