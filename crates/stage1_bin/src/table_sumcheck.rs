//! Back-loaded degree-4 table sumcheck over the 5 Stage 1 tables (supporting degree `<= 3` bus forms).

use crate::field_ops::{OpCounter, verify_sumcheck};
use crate::gp_gkr::{BusVerifyResult, N_BUS_TREES, eq_sums};
use crate::layout::{
    Form, GLOBAL_COLUMN_BASES, N_TABLES, Stage1Layout, TABLE_WIDTHS, n_table_constraints, table_constraint_form,
    table_constraints_eval,
};
use crate::transcript::{ProverTranscript, VerifierTranscript};
use primitives::field::{Acc8, F64, F64x8, F192, F192x8};
use primitives::multilinear::{eq_table, shrink_eq_high};
use std::collections::BTreeMap;

#[inline(always)]
fn load_k8(slice: &[F64], at: usize, n: usize) -> F64x8 {
    if at >= slice.len() || n == 0 {
        return F64x8::ZERO;
    }
    let avail = n.min(slice.len() - at);
    if avail >= 8 {
        F64x8::load(&slice[at..at + 8])
    } else {
        let mut arr = [F64::ZERO; 8];
        arr[..avail].copy_from_slice(&slice[at..at + avail]);
        F64x8::from_array(&arr)
    }
}

#[inline(always)]
fn load_e8(slice: &[F192], at: usize, n: usize) -> F192x8 {
    if at >= slice.len() || n == 0 {
        return F192x8::ZERO;
    }
    let avail = n.min(slice.len() - at);
    if avail >= 8 {
        F192x8::load(&slice[at..at + 8])
    } else {
        let mut arr = [F192::ZERO; 8];
        arr[..avail].copy_from_slice(&slice[at..at + avail]);
        F192x8::from_array(&arr)
    }
}

pub type Lin = Vec<(usize, F192)>;

/// Degree `<= 3` `Form` grouped by linear terms, quadratic `(left, lin_right)`, and cubic `(a, b, lin_third)`.
pub struct Grouped {
    pub constant: F192,
    pub lin: Lin,
    pub groups2: Vec<(usize, Lin)>,
    pub groups3: Vec<(usize, usize, Lin)>,
}

impl Grouped {
    pub fn from_form(form: &Form) -> Self {
        let mut constant = F192::ZERO;
        let mut lin = Vec::new();
        let mut g2_map: BTreeMap<usize, BTreeMap<usize, F192>> = BTreeMap::new();
        let mut g3_map: BTreeMap<(usize, usize), BTreeMap<usize, F192>> = BTreeMap::new();

        for (m, &c) in &form.terms {
            if c == F192::ZERO {
                continue;
            }
            match m.as_slice() {
                [] => constant += c,
                &[a] => lin.push((a, c)),
                &[a, b] => {
                    let (lo, hi) = (a.min(b), a.max(b));
                    *g2_map.entry(lo).or_default().entry(hi).or_default() += c;
                }
                &[a, b, d] => {
                    let mut arr = [a, b, d];
                    arr.sort_unstable();
                    *g3_map.entry((arr[0], arr[1])).or_default().entry(arr[2]).or_default() += c;
                }
                other => panic!("monomial degree {} > 3 unsupported", other.len()),
            }
        }

        let groups2: Vec<(usize, Lin)> = g2_map
            .into_iter()
            .filter_map(|(a, m)| {
                let r: Lin = m.into_iter().filter(|(_, v)| *v != F192::ZERO).collect();
                (!r.is_empty()).then_some((a, r))
            })
            .collect();
        let groups3: Vec<(usize, usize, Lin)> = g3_map
            .into_iter()
            .filter_map(|((a, b), m)| {
                let r: Lin = m.into_iter().filter(|(_, v)| *v != F192::ZERO).collect();
                (!r.is_empty()).then_some((a, b, r))
            })
            .collect();

        Self {
            constant,
            lin,
            groups2,
            groups3,
        }
    }

    fn width(&self) -> usize {
        1 + 2 * self.groups2.len() + 3 * self.groups3.len()
    }
}

type State = Vec<F192x8>;

#[inline(always)]
fn dot_k8(terms: &[(usize, F192x8)], v: impl Fn(usize) -> F64x8) -> Acc8 {
    terms
        .iter()
        .fold(Acc8::ZERO, |acc, &(c, w)| acc + w.mul_base_unreduced(v(c)))
}

fn splat_lin(terms: &Lin) -> Vec<(usize, F192x8)> {
    terms.iter().map(|&(c, w)| (c, F192x8::splat(w))).collect()
}

fn sum_vectors<const N: usize>(vectors: usize, f: impl Fn(usize, &mut [Acc8; N]) + Sync) -> [F192; N] {
    let chunk = (vectors / 256).max(64);
    parallel::map_reduce(
        vectors.div_ceil(chunk),
        || [F192::ZERO; N],
        |task| {
            let mut acc = [Acc8::ZERO; N];
            for b in task * chunk..vectors.min((task + 1) * chunk) {
                f(b, &mut acc);
            }
            acc.map(Acc8::sum)
        },
        |a, b| std::array::from_fn(|k| a[k] + b[k]),
    )
}

/// Evaluate waiting table's `[P(0), P(1), c2, c3]` (less constant) directly from its `K` columns.
fn message_waiting(form: &Grouped, cols: &[&[F64]], eqr: &[F192], half: usize) -> [F192; 4] {
    let lin = splat_lin(&form.lin);
    let rights2: Vec<_> = form.groups2.iter().map(|(_, r)| splat_lin(r)).collect();
    let thirds3: Vec<_> = form.groups3.iter().map(|(_, _, t)| splat_lin(t)).collect();

    sum_vectors(half.div_ceil(8), |b, acc| {
        let i = 8 * b;
        let n = (half - i).min(8);
        let lo = |c: usize| load_k8(cols[c], i, n);
        let hi = |c: usize| load_k8(cols[c], i + half, n);
        let sum = |c: usize| lo(c) + hi(c);

        let mut at_zero = dot_k8(&lin, lo);
        let mut at_one = dot_k8(&lin, hi);
        let mut c2 = Acc8::ZERO;
        let mut c3 = Acc8::ZERO;

        for ((left, _), right) in form.groups2.iter().zip(&rights2) {
            at_zero += dot_k8(right, lo).reduce().mul_base_unreduced(lo(*left));
            at_one += dot_k8(right, hi).reduce().mul_base_unreduced(hi(*left));
            c2 += dot_k8(right, sum).reduce().mul_base_unreduced(sum(*left));
        }

        for ((a, b_col, _), third) in form.groups3.iter().zip(&thirds3) {
            let (a0, a1) = (lo(*a), hi(*a));
            let (b0, b1) = (lo(*b_col), hi(*b_col));
            let (da, db) = (a0 + a1, b0 + b1);
            let ab0 = a0 * b0;
            let ab1 = a1 * b1;
            let dab = da * db;
            // Coefficient of Y^1 of (a0 + da Y)(b0 + db Y) in char 2 = ab1 + ab0 + dab!
            let ab_mid = ab1 + ab0 + dab;

            let z0 = dot_k8(third, lo).reduce();
            let z1 = dot_k8(third, hi).reduce();
            let dz = z0 + z1;

            at_zero += z0.mul_base_unreduced(ab0);
            at_one += z1.mul_base_unreduced(ab1);
            // Y^2 of (ab0 + ab_mid*Y + dab*Y^2) * (z0 + dz*Y) = dab*z0 + ab_mid*dz
            c2 += z0.mul_base_unreduced(dab) + dz.mul_base_unreduced(ab_mid);
            // Y^3 = dab * dz
            c3 += dz.mul_base_unreduced(dab);
        }

        let eq = load_e8(eqr, i, n);
        acc[0] += at_zero.reduce().mul_unreduced(eq);
        acc[1] += at_one.reduce().mul_unreduced(eq);
        acc[2] += c2.reduce().mul_unreduced(eq);
        acc[3] += c3.reduce().mul_unreduced(eq);
    })
}

fn shifted(v: F192x8, shift: usize, n: usize) -> F192x8 {
    let arr = v.to_array();
    F192x8::from_array(&std::array::from_fn(|p| if p < n { arr[p + shift] } else { F192::ZERO }))
}

#[inline(always)]
fn add_state_message(
    lo: &[F192x8],
    hi: &[F192x8],
    n2: usize,
    n3: usize,
    eq: F192x8,
    at_one: bool,
    acc: &mut [Acc8; 3],
) {
    let end = if at_one { hi } else { lo };
    let mut end_val = Acc8::ZERO;
    let mut c2 = Acc8::ZERO;
    let mut c3 = Acc8::ZERO;

    let mut idx = 1;
    for _ in 0..n2 {
        end_val += end[idx].mul_unreduced(end[idx + 1]);
        c2 += (lo[idx] + hi[idx]).mul_unreduced(lo[idx + 1] + hi[idx + 1]);
        idx += 2;
    }

    for _ in 0..n3 {
        let (x0, dx) = (lo[idx], lo[idx] + hi[idx]);
        let (y0, dy) = (lo[idx + 1], lo[idx + 1] + hi[idx + 1]);
        let (z0, dz) = (lo[idx + 2], lo[idx + 2] + hi[idx + 2]);
        let xy0 = x0 * y0;
        let xy1 = hi[idx] * hi[idx + 1];
        let dxy = dx * dy;
        let xy_mid = xy1 + xy0 + dxy;

        end_val += end[idx].mul_unreduced(end[idx + 1] * end[idx + 2]);
        c2 += xy_mid.mul_unreduced(dz) + dxy.mul_unreduced(z0);
        c3 += dxy.mul_unreduced(dz);
        idx += 3;
    }

    acc[0] += (end_val.reduce() + end[0]).mul_unreduced(eq);
    acc[1] += c2.reduce().mul_unreduced(eq);
    acc[2] += c3.reduce().mul_unreduced(eq);
}

fn message_joined(form: &Grouped, state: &State, eqr: &[F192], half: usize, at_one: bool) -> [F192; 3] {
    let width = form.width();
    let n2 = form.groups2.len();
    let n3 = form.groups3.len();
    if half < 8 {
        let lo: Vec<F192x8> = state.iter().map(|&v| shifted(v, 0, half)).collect();
        let hi: Vec<F192x8> = state.iter().map(|&v| shifted(v, half, half)).collect();
        let mut acc = [Acc8::ZERO; 3];
        add_state_message(&lo, &hi, n2, n3, load_e8(eqr, 0, half), at_one, &mut acc);
        return acc.map(Acc8::sum);
    }
    let (lows, highs) = state.split_at((half / 8) * width);
    sum_vectors(half / 8, |b, acc| {
        let range = b * width..(b + 1) * width;
        add_state_message(&lows[range.clone()], &highs[range], n2, n3, load_e8(eqr, 8 * b, 8), at_one, acc);
    })
}

fn join(form: &Grouped, cols: &[&[F64]], r: F192, half: usize) -> State {
    let width = form.width();
    let pair_fn = |terms: &Lin| -> Vec<(usize, F192x8, F192x8)> {
        terms
            .iter()
            .map(|&(c, w)| (c, F192x8::splat(w), F192x8::splat(w * r)))
            .collect()
    };
    let lin = pair_fn(&form.lin);
    let rights2: Vec<_> = form.groups2.iter().map(|(_, right)| pair_fn(right)).collect();
    let thirds3: Vec<_> = form.groups3.iter().map(|(_, _, third)| pair_fn(third)).collect();
    let r8 = F192x8::splat(r);
    let vectors = half.div_ceil(8);
    let mut state = vec![F192x8::ZERO; vectors * width];
    let chunk = (vectors / 256).max(64);
    parallel::chunks_mut(&mut state, chunk * width, |task, out| {
        for (b, out_row) in (task * chunk..).zip(out.chunks_exact_mut(width)) {
            let i = 8 * b;
            let n = (half - i).min(8);
            let lo = |c: usize| load_k8(cols[c], i, n);
            let sum = |c: usize| lo(c) + load_k8(cols[c], i + half, n);
            let dot_pair = |terms: &[(usize, F192x8, F192x8)]| {
                terms
                    .iter()
                    .fold(Acc8::ZERO, |acc, &(c, w, wr)| {
                        acc + w.mul_base_unreduced(lo(c)) + wr.mul_base_unreduced(sum(c))
                    })
                    .reduce()
            };
            let fold_k_col = |col_idx: usize| -> F192x8 {
                let lifted = F192x8::from_array(&lo(col_idx).to_array().map(F192::from));
                lifted + r8.mul_base(sum(col_idx))
            };
            out_row[0] = dot_pair(&lin);
            let mut idx = 1;
            for ((left, _), right) in form.groups2.iter().zip(&rights2) {
                out_row[idx] = fold_k_col(*left);
                out_row[idx + 1] = dot_pair(right);
                idx += 2;
            }
            for ((a, b_col, _), third) in form.groups3.iter().zip(&thirds3) {
                out_row[idx] = fold_k_col(*a);
                out_row[idx + 1] = fold_k_col(*b_col);
                out_row[idx + 2] = dot_pair(third);
                idx += 3;
            }
        }
    });
    state
}

fn fold_state(state: &mut State, r: F192, half: usize) {
    if half < 8 {
        let r8 = F192x8::splat(r);
        for v in state.iter_mut() {
            let (lo, hi) = (shifted(*v, 0, half), shifted(*v, half, half));
            *v = lo + r8 * (lo + hi);
        }
        return;
    }
    let r8 = F192x8::splat(r);
    let n = state.len() / 2;
    let (lows, highs) = state.split_at_mut(n);
    let chunk = (n / 256).max(256);
    parallel::chunks_mut(lows, chunk, |task, lows| {
        for (lo, &hi) in lows.iter_mut().zip(&highs[task * chunk..]) {
            *lo += r8 * (*lo + hi);
        }
    });
    state.truncate(n);
}

struct ProverTable<'a> {
    tau: usize,
    weight: F192,
    form: Grouped,
    cols: &'a [&'a [F64]],
    state: Option<State>,
}

impl ProverTable<'_> {
    fn message(&self, eqr: &[F192], m: usize, zeta: F192, u: &mut F192) -> [F192; 3] {
        let c = self.form.constant;
        let Some(state) = &self.state else {
            let [p0, p1, c2, c3] = message_waiting(&self.form, self.cols, eqr, 1 << m);
            let (p0, p1) = (p0 + c, p1 + c);
            *u += self.weight * ((F192::ONE + zeta) * p0 + zeta * p1);
            return [if zeta.is_zero() { p1 } else { p0 }, c2, c3];
        };
        let [end, c2, c3] = message_joined(&self.form, state, eqr, 1 << m, zeta.is_zero());
        [end + c, c2, c3]
    }

    fn bind(&mut self, r: F192, m: usize) {
        match &mut self.state {
            Some(st) => fold_state(st, r, 1 << m),
            None => self.state = Some(join(&self.form, self.cols, r, 1 << m)),
        }
    }
}

/// Degree-4 round polynomial `[h0, h1, h2, h3, h4]` matching `verify_sumcheck(..., 5, &[None; n])`.
fn round_polynomial([end, p2, p3]: [F192; 3], zeta: F192, claim: F192, u: F192) -> [F192; 5] {
    let eq0 = F192::ONE + zeta;
    let (p0, p1) = if zeta.is_zero() {
        (claim + u, end)
    } else {
        (end, (claim + u + eq0 * end) * zeta.inv())
    };
    let p1_lin = p0 + p1 + p2 + p3;
    let h0 = eq0 * p0;
    let h2 = eq0 * p2 + p1_lin;
    let h3 = eq0 * p3 + p2;
    let h4 = p3;
    let h1 = claim + h2 + h3 + h4;
    [h0, h1, h2, h3, h4]
}

pub struct TableClaims {
    pub chi: Vec<F192>,
    pub evals: Vec<F192>,
}

pub fn prove_table_sumcheck(
    layout: &Stage1Layout,
    bus_forms: &[Vec<Form>; N_BUS_TREES],
    cols: &[&[F64]],
    zeta: &[F192],
    ps: &mut ProverTranscript,
) -> Vec<TableClaims> {
    let total_constraints: usize = (0..N_TABLES).map(n_table_constraints).sum();
    let xi = ps.sample();
    let xi_pows = primitives::field::powers(xi, total_constraints + N_BUS_TREES);

    let mut cursor = 0usize;
    let mut tables: Vec<ProverTable> = (0..N_TABLES)
        .map(|t| {
            let tau = layout.taus[t];
            let nc = n_table_constraints(t);
            let mut form = table_constraint_form(t, &xi_pows[cursor..cursor + nc]);
            cursor += nc;
            for s in 0..N_BUS_TREES {
                form.add_scaled(&bus_forms[s][t], xi_pows[total_constraints + s]);
            }
            let base = GLOBAL_COLUMN_BASES[t];
            ProverTable {
                tau,
                weight: F192::ONE,
                form: Grouped::from_form(&form),
                cols: &cols[base..base + TABLE_WIDTHS[t]],
                state: None,
            }
        })
        .collect();

    let n = layout.taus.iter().copied().max().unwrap_or(0);
    let mut eqr = eq_table(&zeta[..n.saturating_sub(1)]);
    let mut chi = vec![F192::ZERO; n];
    let (mut claim, mut u) = (F192::ZERO, F192::ZERO);

    for m in (0..n).rev() {
        let mut p = [F192::ZERO; 3];
        for t in tables.iter().filter(|t| t.tau > m) {
            let [end, c2, c3] = t.message(&eqr, m, zeta[m], &mut u);
            p = [p[0] + t.weight * end, p[1] + t.weight * c2, p[2] + t.weight * c3];
        }
        shrink_eq_high(&mut eqr);
        let h = round_polynomial(p, zeta[m], claim, u);
        // Send [h0, h2, h3, h4] matching `verify_sumcheck(..., count=5, None)`!
        ps.add_scalar(h[0]);
        ps.add_scalars(&h[2..]);
        let r = ps.sample();
        claim = primitives::multilinear::poly_eval(&h, r);
        u *= r;
        chi[m] = r;
        for t in &mut tables {
            if t.tau > m {
                t.weight *= F192::ONE + zeta[m] + r;
                t.bind(r, m);
            } else {
                t.weight *= r;
            }
        }
    }

    tables
        .iter()
        .map(|t| {
            let pt = chi[..t.tau].to_vec();
            let evals = eq_sums(&pt, t.cols);
            ps.add_scalars(&evals);
            TableClaims { chi: pt, evals }
        })
        .collect()
}

pub fn verify_table_sumcheck(
    layout: &Stage1Layout,
    bus: &BusVerifyResult,
    tr: &mut VerifierTranscript,
    ctr: &mut OpCounter,
) -> Result<Vec<TableClaims>, &'static str> {
    let total_constraints: usize = (0..N_TABLES).map(n_table_constraints).sum();
    let xi = tr.sample();
    let xi_pows = ctr.powers(xi, total_constraints + N_BUS_TREES);
    let target = ctr.dot(&xi_pows[total_constraints..total_constraints + N_BUS_TREES], &bus.totals);

    let n = layout.taus.iter().copied().max().unwrap_or(0);
    let (challenges, sc_claim) = verify_sumcheck(tr, ctr, target, 5, &vec![None; n])?;
    let point: Vec<F192> = challenges.into_iter().rev().collect();

    let mut prefix_eq = vec![F192::ONE; n + 1];
    let mut suffix_r = vec![F192::ONE; n + 1];
    for var in 0..n {
        let eq = F192::ONE + bus.point[var] + point[var];
        prefix_eq[var + 1] = ctr.mul_ee(prefix_eq[var], eq);
    }
    let min_tau = layout.taus.iter().copied().min().unwrap_or(n);
    for var in (min_tau..n).rev() {
        suffix_r[var] = ctr.mul_ee(suffix_r[var + 1], point[var]);
    }
    let mut tau_weight_cache = vec![None; n + 1];
    let mut weights = [F192::ONE; N_TABLES];
    for (t, &tau) in layout.taus.iter().enumerate() {
        let w = if let Some(cached) = tau_weight_cache[tau] {
            cached
        } else {
            let v = ctr.mul_ee(prefix_eq[tau], suffix_r[tau]);
            tau_weight_cache[tau] = Some(v);
            v
        };
        weights[t] = w;
    }

    let xi_bus: [F192; N_BUS_TREES] = xi_pows[total_constraints..total_constraints + N_BUS_TREES]
        .try_into()
        .unwrap();
    let mut claims = Vec::with_capacity(N_TABLES);
    let mut terminal = F192::ZERO;
    let mut cursor = 0usize;
    for t in 0..N_TABLES {
        let tau = layout.taus[t];
        let pt = point[..tau].to_vec();
        let evals = tr.next_scalars(TABLE_WIDTHS[t])?;
        let nc = n_table_constraints(t);
        let c_vals = table_constraints_eval(t, &evals, ctr);
        let c_part = if nc > 0 {
            ctr.dot(&xi_pows[cursor..cursor + nc], &c_vals)
        } else {
            F192::ZERO
        };
        cursor += nc;

        let f_part = bus.eval_table_forms_weighted(t, &evals, xi_bus, ctr);
        terminal += ctr.mul_ee(weights[t], c_part + f_part);
        claims.push(TableClaims { chi: pt, evals });
    }

    if terminal != sc_claim {
        return Err("table_sumcheck terminal mismatch");
    }
    Ok(claims)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gp_gkr::{prove_bus_balance, verify_bus_balance};
    use crate::witness::build_witness;
    use std::path::Path;
    use std::time::Instant;

    #[derive(serde::Deserialize)]
    struct BcJson {
        stacked_bytecode_u64: Vec<u64>,
    }
    #[derive(serde::Deserialize)]
    struct MetaJson {
        public_input_bytes_hex: String,
    }
    fn hex_to_bytes32(hex_s: &str) -> [u8; 32] {
        (0..hex_s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex_s[i..i + 2], 16).unwrap())
            .collect::<Vec<u8>>()
            .try_into()
            .unwrap()
    }

    #[test]
    fn table_sumcheck_roundtrip_1m_rate4() {
        let prog = lean_agg::compile_kbc6_full_verifier();
        let sb = prog.stacked_bytecode();
        let dir_pb = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/stock_leanvm_1m_rate4");
        let dir = dir_pb.as_path();
        let bc: BcJson = serde_json::from_slice(&std::fs::read(Path::new(dir).join("bytecode.json")).unwrap()).unwrap();
        let meta: MetaJson = serde_json::from_slice(&std::fs::read(Path::new(dir).join("program_meta.json")).unwrap()).unwrap();
        let pi_bytes = hex_to_bytes32(meta.public_input_bytes_hex.trim());
        let proof_bytes = std::fs::read(Path::new(dir).join("proof.bin")).unwrap();
        let (witness_data, pub_in, _) = lean_agg::build_witness_and_pub(&bc.stacked_bytecode_u64, &pi_bytes, &proof_bytes).unwrap();
        let exec = crate::cpu_trace::execute(&prog, &witness_data, pub_in).unwrap();
        let w = build_witness(&prog, &exec);
        let cols = w.all_columns();

        let vk = [9u8; 32];
        let mut ps = ProverTranscript::new(b"stage1_ts_test", &vk, &pub_in);
        let t0 = Instant::now();
        let bus_p = prove_bus_balance(&w.layout, &cols, &sb, &mut ps);
        let gp_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t1 = Instant::now();
        let t_claims = prove_table_sumcheck(&w.layout, &bus_p.forms, &cols, &bus_p.point, &mut ps);
        let ts_ms = t1.elapsed().as_secs_f64() * 1e3;
        let proof = ps.proof;

        let mut tr = VerifierTranscript::new(b"stage1_ts_test", &vk, &pub_in, &proof);
        let mut ctr = OpCounter::default();
        let t2 = Instant::now();
        let bus_v = verify_bus_balance(&w.layout, &mut tr, &mut ctr).expect("bus");
        let v_claims = verify_table_sumcheck(&w.layout, &bus_v, &mut tr, &mut ctr).expect("table_sumcheck");
        let ver_ms = t2.elapsed().as_secs_f64() * 1e3;
        assert!(tr.finish().is_ok());

        for t in 0..N_TABLES {
            assert_eq!(t_claims[t].chi, v_claims[t].chi);
            assert_eq!(t_claims[t].evals, v_claims[t].evals);
        }
        eprintln!(
            "table_sumcheck_1m: gp_prove={gp_ms:.2}ms ts_prove={ts_ms:.2}ms ver={ver_ms:.2}ms keccak_f_calls={} f192_muls={} e_k_muls={} clmul64={}",
            tr.sponge.keccak_f_calls,
            ctr.f192_muls,
            ctr.e_k_muls,
            ctr.clmul64_total(),
        );
    }
}
