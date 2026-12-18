//! Binary-tree fractional-addition LogUp-GKR prover & verifier over `P128` (`0` `AUX` poly).
//!
//! Matches `contracts/src/P128LogUpGkrModule.sol` bit-for-bit.
//! Leaf indexing uses LSB-first variable ordering matching `r_point[0..depth]`, where tree folding
//! pairs `layer[k+1][i]` (`bit_k = 0`) with `layer[k+1][i + 2^k]` (`bit_k = 1`).

use rayon::prelude::*;

use p128_whir::field::P128;
use p128_whir::sponge::SpongeTranscript;

use crate::sumcheck_util::{eq_eval, eval_eq_lsb, verify_sumcheck_step};

fn sponge_absorb_scalars_and_squeeze_2(sp: &mut SpongeTranscript, xs: &[P128]) -> [P128; 2] {
    debug_assert!(xs.len() <= 6);
    let mut buf = [0u8; 96];
    for (i, &x) in xs.iter().enumerate() {
        buf[16 * i..16 * (i + 1)].copy_from_slice(&x.to_le16());
    }
    let out = sp.step(&buf[..xs.len() * 16]);
    [
        SpongeTranscript::extract_p128(&out, 0),
        SpongeTranscript::extract_p128(&out, 1),
    ]
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogUpLayerProof {
    pub polys: Vec<[P128; 3]>, // len = k for layer k in 0..depth
    pub v0: P128,
    pub v1: P128,
    pub d0: P128,
    pub d1: P128,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogUpGkrProof {
    pub v_out: P128,
    pub d_out: P128,
    pub layers: Vec<LogUpLayerProof>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogUpGkrOutput {
    pub r_point: Vec<P128>,
    pub num_claim: P128,
    pub den_claim: P128,
}

impl LogUpGkrProof {
    pub fn num_scalars(&self) -> usize {
        2 + self
            .layers
            .iter()
            .map(|l| l.polys.len() * 3 + 4)
            .sum::<usize>()
    }

    pub fn encoded_len(&self) -> usize {
        self.num_scalars() * 16
    }

    pub fn encode_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.v_out.to_be16());
        out.extend_from_slice(&self.d_out.to_be16());
        for layer in &self.layers {
            for poly in &layer.polys {
                for &s in poly {
                    out.extend_from_slice(&s.to_be16());
                }
            }
            out.extend_from_slice(&layer.v0.to_be16());
            out.extend_from_slice(&layer.v1.to_be16());
            out.extend_from_slice(&layer.d0.to_be16());
            out.extend_from_slice(&layer.d1.to_be16());
        }
    }

    pub fn decode_from(depth: usize, data: &[u8]) -> Result<(Self, usize), &'static str> {
        if depth == 0 || depth > 26 {
            return Err("invalid LogUp-GKR depth");
        }
        let mut off = 0usize;
        let read_s = |off: &mut usize| -> Result<P128, &'static str> {
            if *off + 16 > data.len() {
                return Err("unexpected EOF reading LogUpGkrProof scalar");
            }
            let arr: &[u8; 16] = data[*off..*off + 16].try_into().unwrap();
            *off += 16;
            P128::from_be16_canonical(arr).ok_or("non-canonical P128 in LogUpGkrProof")
        };

        let v_out = read_s(&mut off)?;
        let d_out = read_s(&mut off)?;
        let mut layers = Vec::with_capacity(depth);
        for k in 0..depth {
            let mut polys = Vec::with_capacity(k);
            for _ in 0..k {
                polys.push([read_s(&mut off)?, read_s(&mut off)?, read_s(&mut off)?]);
            }
            let v0 = read_s(&mut off)?;
            let v1 = read_s(&mut off)?;
            let d0 = read_s(&mut off)?;
            let d1 = read_s(&mut off)?;
            layers.push(LogUpLayerProof {
                polys,
                v0,
                v1,
                d0,
                d1,
            });
        }
        Ok((
            Self {
                v_out,
                d_out,
                layers,
            },
            off,
        ))
    }
}

/// Pad `(num, den)` leaves to `1 << depth` using neutral elements `(0, 1)`.
pub fn pad_logup_leaves(num: &[P128], den: &[P128], depth: usize) -> (Vec<P128>, Vec<P128>) {
    assert_eq!(num.len(), den.len());
    let n = 1usize << depth;
    assert!(num.len() <= n, "leaves exceed 2^depth");
    let mut n_out = vec![P128::ZERO; n];
    let mut d_out = vec![P128::ONE; n];
    n_out[..num.len()].copy_from_slice(num);
    d_out[..den.len()].copy_from_slice(den);
    (n_out, d_out)
}

#[inline(always)]
fn sumcheck_deg3_pair(
    e0: P128,
    e1: P128,
    a0: P128,
    a1: P128,
    b0: P128,
    b1: P128,
    c0: P128,
    c1: P128,
    f0: P128,
    f1: P128,
    alpha: P128,
) -> (P128, P128, P128) {
    let de = e1 - e0;
    let da = a1 - a0;
    let db = b1 - b0;
    let dc = c1 - c0;
    let df = f1 - f0;

    // t = 0
    let y0 = e0 * (a0 * f0 + b0 * c0 + alpha * (c0 * f0));

    // t = 2
    let e2 = e1 + de;
    let a2 = a1 + da;
    let b2 = b1 + db;
    let c2 = c1 + dc;
    let f2 = f1 + df;
    let y2 = e2 * (a2 * f2 + b2 * c2 + alpha * (c2 * f2));

    // t = 3
    let e3 = e2 + de;
    let a3 = a2 + da;
    let b3 = b2 + db;
    let c3 = c2 + dc;
    let f3 = f2 + df;
    let y3 = e3 * (a3 * f3 + b3 * c3 + alpha * (c3 * f3));

    (y0, y2, y3)
}

fn sumcheck_deg3_round(
    eq_s: &[P128],
    v0_s: &[P128],
    v1_s: &[P128],
    d0_s: &[P128],
    d1_s: &[P128],
    alpha: P128,
) -> (P128, P128, P128) {
    let pairs = eq_s.len() / 2;
    if pairs >= 512 {
        (0..pairs)
            .into_par_iter()
            .with_min_len(1024)
            .fold(
                || (P128::ZERO, P128::ZERO, P128::ZERO),
                |(acc0, acc2, acc3), j| {
                    let j0 = 2 * j;
                    let j1 = j0 + 1;
                    let (y0, y2, y3) = sumcheck_deg3_pair(
                        eq_s[j0], eq_s[j1], v0_s[j0], v0_s[j1], v1_s[j0], v1_s[j1], d0_s[j0],
                        d0_s[j1], d1_s[j0], d1_s[j1], alpha,
                    );
                    (acc0 + y0, acc2 + y2, acc3 + y3)
                },
            )
            .reduce(
                || (P128::ZERO, P128::ZERO, P128::ZERO),
                |(a0, a2, a3), (b0, b2, b3)| (a0 + b0, a2 + b2, a3 + b3),
            )
    } else {
        let (mut a0, mut a2, mut a3) = (P128::ZERO, P128::ZERO, P128::ZERO);
        for j in 0..pairs {
            let j0 = 2 * j;
            let j1 = j0 + 1;
            let (y0, y2, y3) = sumcheck_deg3_pair(
                eq_s[j0], eq_s[j1], v0_s[j0], v0_s[j1], v1_s[j0], v1_s[j1], d0_s[j0], d0_s[j1],
                d1_s[j0], d1_s[j1], alpha,
            );
            a0 += y0;
            a2 += y2;
            a3 += y3;
        }
        (a0, a2, a3)
    }
}

#[allow(clippy::too_many_arguments)]
fn fold_five_into(
    eq_src: &[P128],
    v0_src: &[P128],
    v1_src: &[P128],
    d0_src: &[P128],
    d1_src: &[P128],
    eq_dst: &mut Vec<P128>,
    v0_dst: &mut Vec<P128>,
    v1_dst: &mut Vec<P128>,
    d0_dst: &mut Vec<P128>,
    d1_dst: &mut Vec<P128>,
    r: P128,
) {
    let half = eq_src.len() / 2;
    eq_dst.resize(half, P128::ZERO);
    v0_dst.resize(half, P128::ZERO);
    v1_dst.resize(half, P128::ZERO);
    d0_dst.resize(half, P128::ZERO);
    d1_dst.resize(half, P128::ZERO);
    if half >= 2048 {
        const CHUNK: usize = 4096;
        eq_dst
            .par_chunks_mut(CHUNK)
            .zip(v0_dst.par_chunks_mut(CHUNK))
            .zip(v1_dst.par_chunks_mut(CHUNK))
            .zip(d0_dst.par_chunks_mut(CHUNK))
            .zip(d1_dst.par_chunks_mut(CHUNK))
            .enumerate()
            .for_each(|(ci, ((((de, dv0), dv1), dd0), dd1))| {
                let base = ci * CHUNK * 2;
                let se = &eq_src[base..];
                let sv0 = &v0_src[base..];
                let sv1 = &v1_src[base..];
                let sd0 = &d0_src[base..];
                let sd1 = &d1_src[base..];
                for i in 0..de.len() {
                    let i0 = 2 * i;
                    let i1 = i0 + 1;
                    de[i] = se[i0] + (se[i1] - se[i0]) * r;
                    dv0[i] = sv0[i0] + (sv0[i1] - sv0[i0]) * r;
                    dv1[i] = sv1[i0] + (sv1[i1] - sv1[i0]) * r;
                    dd0[i] = sd0[i0] + (sd0[i1] - sd0[i0]) * r;
                    dd1[i] = sd1[i0] + (sd1[i1] - sd1[i0]) * r;
                }
            });
    } else {
        for i in 0..half {
            let i0 = 2 * i;
            let i1 = i0 + 1;
            eq_dst[i] = eq_src[i0] + (eq_src[i1] - eq_src[i0]) * r;
            v0_dst[i] = v0_src[i0] + (v0_src[i1] - v0_src[i0]) * r;
            v1_dst[i] = v1_src[i0] + (v1_src[i1] - v1_src[i0]) * r;
            d0_dst[i] = d0_src[i0] + (d0_src[i1] - d0_src[i0]) * r;
            d1_dst[i] = d1_src[i0] + (d1_src[i1] - d1_src[i0]) * r;
        }
    }
}

/// Prove binary-tree LogUp-GKR over `2^depth` fractional leaves `(num_leaves[i] / den_leaves[i])`,
/// verifying that global sum equals `expected_sum`.
pub fn prove_logup_gkr(
    num_leaves: &[P128],
    den_leaves: &[P128],
    expected_sum: P128,
    transcript: &mut SpongeTranscript,
) -> (LogUpGkrProof, LogUpGkrOutput) {
    let n = num_leaves.len();
    assert_eq!(n, den_leaves.len());
    let depth = n.trailing_zeros() as usize;
    assert_eq!(1usize << depth, n);
    assert!((1..=26).contains(&depth));

    // Build layers `depth - 1` down to `0` (`layers[k]` has len `2^k`), borrowing `num_leaves`/`den_leaves` at layer `depth`.
    let mut layers: Vec<(Vec<P128>, Vec<P128>)> = Vec::with_capacity(depth);
    layers.resize_with(depth, || (Vec::new(), Vec::new()));

    for k in (0..depth).rev() {
        let half = 1usize << k;
        let (child_v, child_d): (&[P128], &[P128]) = if k + 1 == depth {
            (num_leaves, den_leaves)
        } else {
            (&layers[k + 1].0, &layers[k + 1].1)
        };
        let (v0_s, v1_s) = child_v.split_at(half);
        let (d0_s, d1_s) = child_d.split_at(half);
        let (pv, pd) = if half >= 4096 {
            let pv: Vec<P128> = (0..half)
                .into_par_iter()
                .with_min_len(4096)
                .map(|i| v0_s[i] * d1_s[i] + v1_s[i] * d0_s[i])
                .collect();
            let pd: Vec<P128> = (0..half)
                .into_par_iter()
                .with_min_len(4096)
                .map(|i| d0_s[i] * d1_s[i])
                .collect();
            (pv, pd)
        } else {
            let mut pv = Vec::with_capacity(half);
            let mut pd = Vec::with_capacity(half);
            for i in 0..half {
                pv.push(v0_s[i] * d1_s[i] + v1_s[i] * d0_s[i]);
                pd.push(d0_s[i] * d1_s[i]);
            }
            (pv, pd)
        };
        layers[k] = (pv, pd);
    }

    let v_out = layers[0].0[0];
    let d_out = layers[0].1[0];
    assert!(!d_out.is_zero(), "LogUp-GKR zero root denominator");
    assert_eq!(
        v_out,
        expected_sum * d_out,
        "LogUp-GKR global fractional sum mismatch"
    );
    let mut alpha = transcript.step_absorb_scalars_and_squeeze_1(&[v_out, d_out]);

    let mut v_claim = v_out;
    let mut d_claim = d_out;
    let mut r_cur: Vec<P128> = Vec::with_capacity(depth);
    let mut layer_proofs = Vec::with_capacity(depth);

    // Reusable fold ping-pong buffers across rounds/layers
    let mut v0_buf = Vec::new();
    let mut v1_buf = Vec::new();
    let mut d0_buf = Vec::new();
    let mut d1_buf = Vec::new();
    let mut eq_buf = Vec::new();
    let mut v0_next = Vec::new();
    let mut v1_next = Vec::new();
    let mut d0_next = Vec::new();
    let mut d1_next = Vec::new();
    let mut eq_next = Vec::new();

    for k in 0..depth {
        let mut target = v_claim + alpha * d_claim;

        let half = 1usize << k;
        let (child_v, child_d): (&[P128], &[P128]) = if k + 1 == depth {
            (num_leaves, den_leaves)
        } else {
            (&layers[k + 1].0, &layers[k + 1].1)
        };

        let mut polys = Vec::with_capacity(k);
        let mut r_next = Vec::with_capacity(k);

        let (v0, v1, d0, d1) = if k == 0 {
            (child_v[0], child_v[1], child_d[0], child_d[1])
        } else {
            let eq0 = eval_eq_lsb(&r_cur, P128::ONE);
            let (cv0, cv1) = child_v.split_at(half);
            let (cd0, cd1) = child_d.split_at(half);

            for rnd in 0..k {
                let (s0, s2, s3) = if rnd == 0 {
                    sumcheck_deg3_round(&eq0, cv0, cv1, cd0, cd1, alpha)
                } else {
                    sumcheck_deg3_round(&eq_buf, &v0_buf, &v1_buf, &d0_buf, &d1_buf, alpha)
                };

                let sent = [s0, s2, s3];
                let r = transcript.step_absorb_scalars_and_squeeze_1(&sent);
                r_next.push(r);
                target = verify_sumcheck_step(&sent, target, r);
                polys.push(sent);

                if rnd == 0 {
                    if k > 1 {
                        fold_five_into(
                            &eq0,
                            cv0,
                            cv1,
                            cd0,
                            cd1,
                            &mut eq_buf,
                            &mut v0_buf,
                            &mut v1_buf,
                            &mut d0_buf,
                            &mut d1_buf,
                            r,
                        );
                    } else {
                        let res_v0 = cv0[0] + (cv0[1] - cv0[0]) * r;
                        let res_v1 = cv1[0] + (cv1[1] - cv1[0]) * r;
                        let res_d0 = cd0[0] + (cd0[1] - cd0[0]) * r;
                        let res_d1 = cd1[0] + (cd1[1] - cd1[0]) * r;
                        v0_buf.resize(1, P128::ZERO);
                        v1_buf.resize(1, P128::ZERO);
                        d0_buf.resize(1, P128::ZERO);
                        d1_buf.resize(1, P128::ZERO);
                        v0_buf[0] = res_v0;
                        v1_buf[0] = res_v1;
                        d0_buf[0] = res_d0;
                        d1_buf[0] = res_d1;
                    }
                } else {
                    fold_five_into(
                        &eq_buf,
                        &v0_buf,
                        &v1_buf,
                        &d0_buf,
                        &d1_buf,
                        &mut eq_next,
                        &mut v0_next,
                        &mut v1_next,
                        &mut d0_next,
                        &mut d1_next,
                        r,
                    );
                    std::mem::swap(&mut eq_buf, &mut eq_next);
                    std::mem::swap(&mut v0_buf, &mut v0_next);
                    std::mem::swap(&mut v1_buf, &mut v1_next);
                    std::mem::swap(&mut d0_buf, &mut d0_next);
                    std::mem::swap(&mut d1_buf, &mut d1_next);
                }
            }
            (v0_buf[0], v1_buf[0], d0_buf[0], d1_buf[0])
        };
        if k + 1 < depth {
            layers[k + 1] = (Vec::new(), Vec::new());
        }

        let [r_bit, next_alpha] = sponge_absorb_scalars_and_squeeze_2(transcript, &[v0, v1, d0, d1]);
        let eq_val = if k == 0 {
            P128::ONE
        } else {
            eq_eval(&r_cur, &r_next)
        };
        let gate = v0 * d1 + v1 * d0 + alpha * (d0 * d1);
        assert_eq!(target, eq_val * gate, "LogUp-GKR layer {k} gate mismatch");

        r_cur = r_next;
        r_cur.push(r_bit);
        v_claim = v0 + r_bit * (v1 - v0);
        d_claim = d0 + r_bit * (d1 - d0);
        alpha = next_alpha;

        layer_proofs.push(LogUpLayerProof {
            polys,
            v0,
            v1,
            d0,
            d1,
        });
    }

    (
        LogUpGkrProof {
            v_out,
            d_out,
            layers: layer_proofs,
        },
        LogUpGkrOutput {
            r_point: r_cur,
            num_claim: v_claim,
            den_claim: d_claim,
        },
    )
}

/// Standalone Rust verifier mirroring `contracts/src/P128LogUpGkrModule.sol`.
pub fn verify_logup_gkr(
    proof: &LogUpGkrProof,
    expected_sum: P128,
    depth: usize,
    transcript: &mut SpongeTranscript,
) -> Result<LogUpGkrOutput, &'static str> {
    if depth == 0 || depth > 26 || proof.layers.len() != depth {
        return Err("invalid LogUp-GKR depth or layer count");
    }
    if proof.d_out.is_zero() || proof.v_out != expected_sum * proof.d_out {
        return Err("LogUp-GKR root fraction check failed");
    }
    let mut alpha = transcript.step_absorb_scalars_and_squeeze_1(&[proof.v_out, proof.d_out]);

    let mut v_claim = proof.v_out;
    let mut d_claim = proof.d_out;
    let mut r_cur: Vec<P128> = Vec::with_capacity(depth);

    for (k, lp) in proof.layers.iter().enumerate() {
        if lp.polys.len() != k {
            return Err("LogUp-GKR layer poly count mismatch");
        }
        let mut target = v_claim + alpha * d_claim;

        let mut r_next = Vec::with_capacity(k);
        for sent in &lp.polys {
            let r = transcript.step_absorb_scalars_and_squeeze_1(sent);
            target = verify_sumcheck_step(sent, target, r);
            r_next.push(r);
        }

        let [r_bit, next_alpha] =
            sponge_absorb_scalars_and_squeeze_2(transcript, &[lp.v0, lp.v1, lp.d0, lp.d1]);
        let eq_val = if k == 0 {
            P128::ONE
        } else {
            eq_eval(&r_cur, &r_next)
        };
        let gate = lp.v0 * lp.d1 + lp.v1 * lp.d0 + alpha * (lp.d0 * lp.d1);
        if target != eq_val * gate {
            return Err("LogUp-GKR layer gate check failed");
        }

        r_cur = r_next;
        r_cur.push(r_bit);
        v_claim = lp.v0 + r_bit * (lp.v1 - lp.v0);
        d_claim = lp.d0 + r_bit * (lp.d1 - lp.d0);
        alpha = next_alpha;
    }

    Ok(LogUpGkrOutput {
        r_point: r_cur,
        num_claim: v_claim,
        den_claim: d_claim,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use p128_whir::field::{eval_multilinear_lsb, P};
    use rand::{Rng, SeedableRng};
    use std::time::Instant;

    #[test]
    fn test_logup_gkr_balanced_d18_verify_tamper_and_export() {
        let depth = 18usize;
        let n = 1usize << depth; // 262,144 leaves
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x1090_128a);

        // Build balanced randomized multiset: pushes on first half, matching shuffled pulls on second half.
        let half = n / 2;
        let gamma = P128(rng.random::<u128>() % P);
        let mut vals = Vec::with_capacity(half);
        for _ in 0..half {
            // Ensure nonzero denominator
            let v = P128(rng.random::<u128>() % P);
            let d = gamma + v;
            if d.is_zero() {
                vals.push(gamma + P128::ONE);
            } else {
                vals.push(d);
            }
        }
        // Shuffle into second half via Fisher-Yates
        let mut pulls = vals.clone();
        for i in (1..half).rev() {
            let j = rng.random_range(0..=i);
            pulls.swap(i, j);
        }

        let mut num = vec![P128::ZERO; n];
        let mut den = vec![P128::ONE; n];
        for i in 0..half {
            num[i] = P128::ONE;
            den[i] = vals[i];
            num[half + i] = P128::NEG_ONE;
            den[half + i] = pulls[i];
        }

        let init_tr = SpongeTranscript::new_stage2_p128();
        let mut tr_p = init_tr.clone();
        let t0 = Instant::now();
        let (proof, out_p) = prove_logup_gkr(&num, &den, P128::ZERO, &mut tr_p);
        let dt_p = t0.elapsed().as_secs_f64();

        let mut encoded = Vec::new();
        proof.encode_into(&mut encoded);
        assert_eq!(encoded.len(), proof.encoded_len());
        let (decoded, used) =
            LogUpGkrProof::decode_from(depth, &encoded).expect("decode LogUpGkrProof");
        assert_eq!(used, encoded.len());
        assert_eq!(decoded, proof);

        let mut tr_v = init_tr.clone();
        let t1 = Instant::now();
        let out_v =
            verify_logup_gkr(&decoded, P128::ZERO, depth, &mut tr_v).expect("verify_logup_gkr");
        let dt_v = t1.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(out_p, out_v);
        assert_eq!(tr_p.state, tr_v.state);

        // Verify leaf evaluations match LSB multilinear evaluations at `out_v.r_point`
        assert_eq!(out_v.num_claim, eval_multilinear_lsb(&num, &out_v.r_point));
        assert_eq!(out_v.den_claim, eval_multilinear_lsb(&den, &out_v.r_point));

        println!(
            "LogUp-GKR (D={depth}, 2^18={n} leaves): prove={dt_p:.4}s | verify={dt_v:.3}ms | scalars={} ({} B)",
            proof.num_scalars(),
            proof.encoded_len()
        );

        // Tamper checks
        let mut bad_sum = P128::ONE;
        assert!(verify_logup_gkr(&decoded, bad_sum, depth, &mut init_tr.clone()).is_err());
        bad_sum = P128::ZERO;
        let mut bad_proof = decoded.clone();
        bad_proof.layers[depth - 1].v0 += P128::ONE;
        assert!(verify_logup_gkr(&bad_proof, bad_sum, depth, &mut init_tr.clone()).is_err());
    }
}
