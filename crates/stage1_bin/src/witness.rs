//! Parallel Stage 1 witness builder + comprehensive self-check.

use crate::cpu_trace::{Execution, Krow};
use crate::keccak_gkr;
use crate::layout::{
    ARITH_CNTA, ARITH_CNTB, ARITH_CNTC, ARITH_CNTBC, ARITH_FP, ARITH_IS_MUL, ARITH_OA, ARITH_OB, ARITH_OC,
    ARITH_PC, ARITH_VA0, ARITH_VB0, ARITH_WIDTH, BYTECODE_FINAL_COUNTERS, Coord, DEREF_CNT_BC, DEREF_CNT_LOCAL,
    DEREF_CNT_PTR, DEREF_CNT_TARGET, DEREF_FFP, DEREF_FP, DEREF_FPC, DEREF_O1, DEREF_O2, DEREF_O3, DEREF_PC,
    DEREF_PTR, DEREF_V3_0, DEREF_WIDTH, GLOBAL_COLUMN_BASES, JUMP_B, JUMP_CNTBC, JUMP_CNTC, JUMP_CNTD, JUMP_CNTF,
    JUMP_COND, JUMP_DEST, JUMP_FP, JUMP_FRAME, JUMP_OC, JUMP_OD, JUMP_OF, JUMP_PC, JUMP_W, JUMP_WIDTH,
    KECCAK_CNT, KECCAK_FILL0_COL, KECCAK_FILL1_COL, KECCAK_FILL_COL, KECCAK_FLAG_COL, KECCAK_FP,
    KECCAK_MIN_STEPS_LOG, KECCAK_OM0, KECCAK_PC, KeccakColumnKind, MAIN_LEN,
    MEMORY_0, MEMORY_1, MEMORY_2, MEMORY_FINAL_COUNTERS, N_COLUMNS, N_TABLES, SET_CNT, SET_CNTBC, SET_FP,
    SET_K0, SET_O, SET_PC, SET_WIDTH, Stage1Layout, T_ARITH, T_DEREF, T_JUMP, T_KECCAK, T_SET, TABLE_TAUS,
    keccak_column, table_constraints_eval, table_padding,
};
use isa::{Op, Program};
use primitives::field::{F64, F192};
use primitives::hash::{STATE_LANES, keccak_f_many};
use verifier::keccak::{INPUT_WORDS, OUTPUT_WORDS};

pub struct Stage1Witness {
    pub layout: Stage1Layout,
    /// `2^23` words (`64 MiB`), containing all committed columns at `layout.placements`
    /// plus `QKECCAK` (`[0 .. 2^21)`) and aliased `T_KECCAK` committed slots.
    pub main: Vec<F64>,
    /// Virtual `T_KECCAK` columns (`OUTPUT_WORDS + INPUT_WORDS = 55` columns, each `1 << 12 = 4096` words).
    pub virt_keccak: Vec<Vec<F64>>,
    /// Sliced `Keccak-GKR` witness rebuilt from `QKECCAK` `seg=0` inputs.
    pub keccak_gkr: keccak_gkr::Witness,
}

impl Stage1Witness {
    /// Column slice for any global column `0..N_COLUMNS` (committed, `QKECCAK`-aliased, or virtual).
    pub fn col_slice(&self, global_col: usize) -> &[F64] {
        if let Some(kc) = keccak_column(global_col) {
            let local = global_col - GLOBAL_COLUMN_BASES[T_KECCAK];
            match kc {
                KeccakColumnKind::Slot(slot) => {
                    let len = 1usize << KECCAK_MIN_STEPS_LOG;
                    let off = slot * len;
                    &self.main[off..off + len]
                }
                KeccakColumnKind::Virtual => {
                    &self.virt_keccak[local - crate::layout::KECCAK_OUT]
                }
            }
        } else {
            let pl = self.layout.placements[global_col].expect("non-keccak global col must have placement");
            &self.main[pl.offset..pl.offset + (1usize << pl.variables)]
        }
    }

    pub fn all_columns(&self) -> Vec<&[F64]> {
        (0..N_COLUMNS).map(|c| self.col_slice(c)).collect()
    }
}

#[inline]
fn g_at(gpow: &[F64], k: u32) -> F64 {
    gpow.get(k as usize).copied().unwrap_or_else(|| F64(isa::g_pow(k)))
}

#[inline]
fn fill_col(main: &mut [F64], placements: &[Option<crate::layout::Placement>], global_col: usize, vals: &[F64]) {
    let pl = placements[global_col].expect("placed col");
    debug_assert!(vals.len() <= (1 << pl.variables));
    main[pl.offset..pl.offset + vals.len()].copy_from_slice(vals);
}

pub fn build_witness(program: &Program, exec: &Execution) -> Stage1Witness {
    assert!(exec.unconstrained_reads.is_empty(), "execution has unconstrained reads");
    let log_mem = exec.mem.len().trailing_zeros() as usize;
    let log_bc = program.prog.len().trailing_zeros() as usize;
    assert_eq!(1 << log_mem, exec.mem.len());
    assert_eq!(1 << log_bc, program.prog.len());

    let trace = &exec.trace;
    let rows = [
        trace.xor.len() + trace.mul.len(),
        trace.set.len(),
        trace.deref.len(),
        trace.jump.len(),
        trace.keccak.len(),
    ];
    let layout = Stage1Layout::new(log_mem, log_bc, rows);
    let placements = &layout.placements;

    // Precompute `g^0 .. g^(1 << 20)` sequentially (tiny: 8 MiB, <2ms).
    let max_g = (1usize << 20).max(exec.mem.len()).max(program.prog.len()).max(trace.counts + 16);
    let mut gpow = Vec::with_capacity(max_g);
    let mut acc = F64::ONE;
    for _ in 0..max_g {
        gpow.push(acc);
        acc = primitives::field::mul_by_g(acc);
    }

    let mut main = vec![F64::ZERO; MAIN_LEN];

    // 1. QKECCAK committed states (`lane < 25, seg < 12`), leaving spare slots untouched.
    keccak_gkr::commit_states(
        keccak_gkr::MIN_SHAPE,
        &trace.keccak_inputs,
        &mut main[..1 << 21],
    );
    let keccak_gkr = keccak_gkr::Witness::from_committed(
        keccak_gkr::MIN_SHAPE,
        trace.keccak_inputs.len(),
        &main[..1 << 21],
    );

    // 2. Memory (MEMORY_0..2, MEMORY_FINAL_COUNTERS) and Bytecode final counters.
    let mem_len = 1usize << log_mem;
    const MEM_CHUNK: usize = 4096;
    let mem_chunks = mem_len.div_ceil(MEM_CHUNK);
    let mem_parts: Vec<[Vec<F64>; 4]> = parallel::map_collect(mem_chunks, |ch| {
        let s = ch * MEM_CHUNK;
        let e = ((ch + 1) * MEM_CHUNK).min(mem_len);
        let len = e - s;
        let mut p: [Vec<F64>; 4] = std::array::from_fn(|_| vec![F64::ZERO; len]);
        for (k, i) in (s..e).enumerate() {
            let cell = exec.mem.cell(i);
            p[0][k] = F64(cell.word.c0);
            p[1][k] = F64(cell.word.c1);
            p[2][k] = F64(cell.word.c2);
            p[3][k] = g_at(&gpow, cell.count);
        }
        p
    });
    for (m, col_id) in [MEMORY_0, MEMORY_1, MEMORY_2, MEMORY_FINAL_COUNTERS].into_iter().enumerate() {
        let pl = placements[col_id].expect("mem col");
        let dst = &mut main[pl.offset..pl.offset + mem_len];
        for (ch, p) in mem_parts.iter().enumerate() {
            let s = ch * MEM_CHUNK;
            dst[s..s + p[m].len()].copy_from_slice(&p[m]);
        }
    }

    let bc_len = 1usize << log_bc;
    let bccnt: Vec<F64> = parallel::map_collect(bc_len, |i| g_at(&gpow, trace.bytecode_count[i]));
    fill_col(&mut main, placements, BYTECODE_FINAL_COUNTERS, &bccnt);

    // 3. T_ARITH (`trace.xor` followed by `trace.mul`)
    {
        let n_xor = trace.xor.len();
        let n_arith = n_xor + trace.mul.len();
        const CHUNK: usize = 4096;
        let n_chunks = n_arith.div_ceil(CHUNK);
        let chunk_vecs: Vec<[Vec<F64>; ARITH_WIDTH]> = parallel::map_collect(n_chunks, |ch| {
            let s = ch * CHUNK;
            let e = ((ch + 1) * CHUNK).min(n_arith);
            let len = e - s;
            let mut local: [Vec<F64>; ARITH_WIDTH] = std::array::from_fn(|_| vec![F64::ZERO; len]);
            for (k, i) in (s..e).enumerate() {
                let (r, flag) = if i < n_xor {
                    (&trace.xor[i], F64::ZERO)
                } else {
                    (&trace.mul[i - n_xor], F64::ONE)
                };
                let (a, b, c) = match program.prog[r.pc as usize] {
                    Op::Xor { a, b, c } | Op::Mul { a, b, c } => (a, b, c),
                    op => unreachable!("arith pc {} has {op:?}", r.pc),
                };
                let va = exec.mem.word((r.fp + a) as usize);
                let vb = exec.mem.word((r.fp + b) as usize);
                local[ARITH_IS_MUL][k] = flag;
                local[ARITH_PC][k] = g_at(&gpow, r.pc);
                local[ARITH_FP][k] = g_at(&gpow, r.fp);
                local[ARITH_OA][k] = g_at(&gpow, a);
                local[ARITH_OB][k] = g_at(&gpow, b);
                local[ARITH_OC][k] = g_at(&gpow, c);
                local[ARITH_VA0][k] = F64(va.c0);
                local[ARITH_VA0 + 1][k] = F64(va.c1);
                local[ARITH_VA0 + 2][k] = F64(va.c2);
                local[ARITH_VB0][k] = F64(vb.c0);
                local[ARITH_VB0 + 1][k] = F64(vb.c1);
                local[ARITH_VB0 + 2][k] = F64(vb.c2);
                local[ARITH_CNTA][k] = g_at(&gpow, r.ra);
                local[ARITH_CNTB][k] = g_at(&gpow, r.rb);
                local[ARITH_CNTC][k] = g_at(&gpow, r.rc);
                local[ARITH_CNTBC][k] = g_at(&gpow, r.bytecode_read);
            }
            local
        });
        let base = GLOBAL_COLUMN_BASES[T_ARITH];
        for c in 0..ARITH_WIDTH {
            let pl = placements[base + c].expect("arith placement");
            let dst = &mut main[pl.offset..pl.offset + n_arith];
            for (ch, vecs) in chunk_vecs.iter().enumerate() {
                let s = ch * CHUNK;
                let e = (s + vecs[c].len()).min(n_arith);
                dst[s..e].copy_from_slice(&vecs[c]);
            }
        }
    }

    // 4. T_SET
    {
        let n_set = trace.set.len();
        const CHUNK: usize = 4096;
        let n_chunks = n_set.div_ceil(CHUNK);
        let chunk_vecs: Vec<[Vec<F64>; SET_WIDTH]> = parallel::map_collect(n_chunks, |ch| {
            let s = ch * CHUNK;
            let e = ((ch + 1) * CHUNK).min(n_set);
            let len = e - s;
            let mut local: [Vec<F64>; SET_WIDTH] = std::array::from_fn(|_| vec![F64::ZERO; len]);
            for (k, r) in trace.set[s..e].iter().enumerate() {
                let (o, imm) = match program.prog[r.pc as usize] {
                    Op::Set { o, k: kv } => (o, crate::cpu_trace::from_scalar(kv)),
                    op => unreachable!("set pc {} has {op:?}", r.pc),
                };
                local[SET_PC][k] = g_at(&gpow, r.pc);
                local[SET_FP][k] = g_at(&gpow, r.fp);
                local[SET_O][k] = g_at(&gpow, o);
                local[SET_K0][k] = F64(imm.c0);
                local[SET_K0 + 1][k] = F64(imm.c1);
                local[SET_K0 + 2][k] = F64(imm.c2);
                local[SET_CNT][k] = g_at(&gpow, r.r);
                local[SET_CNTBC][k] = g_at(&gpow, r.bytecode_read);
            }
            local
        });
        let base = GLOBAL_COLUMN_BASES[T_SET];
        for c in 0..SET_WIDTH {
            let pl = placements[base + c].expect("set placement");
            let dst = &mut main[pl.offset..pl.offset + n_set];
            for (ch, vecs) in chunk_vecs.iter().enumerate() {
                let s = ch * CHUNK;
                dst[s..s + vecs[c].len()].copy_from_slice(&vecs[c]);
            }
        }
    }

    // 5. T_DEREF
    {
        let n_deref = trace.deref.len();
        const CHUNK: usize = 4096;
        let n_chunks = n_deref.div_ceil(CHUNK);
        let chunk_vecs: Vec<[Vec<F64>; DEREF_WIDTH]> = parallel::map_collect(n_chunks, |ch| {
            let s = ch * CHUNK;
            let e = ((ch + 1) * CHUNK).min(n_deref);
            let len = e - s;
            let mut local: [Vec<F64>; DEREF_WIDTH] = std::array::from_fn(|_| vec![F64::ZERO; len]);
            for (k, r) in trace.deref[s..e].iter().enumerate() {
                let (o1, o2, o3, mode) = match program.prog[r.pc as usize] {
                    Op::Deref { o1, o2, o3, mode } => (o1, o2, o3, mode),
                    op => unreachable!("deref pc {} has {op:?}", r.pc),
                };
                let ptr_word = exec.mem.word((r.fp + o1) as usize);
                debug_assert!(ptr_word.as_base().is_some(), "deref pointer must be K");
                let v3 = exec.mem.word((r.fp + o3) as usize);
                local[DEREF_PC][k] = g_at(&gpow, r.pc);
                local[DEREF_FP][k] = g_at(&gpow, r.fp);
                local[DEREF_O1][k] = g_at(&gpow, o1);
                local[DEREF_O2][k] = g_at(&gpow, o2);
                local[DEREF_O3][k] = g_at(&gpow, o3);
                local[DEREF_FPC][k] = F64(u64::from(mode.f_pc()));
                local[DEREF_FFP][k] = F64(u64::from(mode.f_fp()));
                local[DEREF_PTR][k] = F64(ptr_word.c0);
                local[DEREF_V3_0][k] = F64(v3.c0);
                local[DEREF_V3_0 + 1][k] = F64(v3.c1);
                local[DEREF_V3_0 + 2][k] = F64(v3.c2);
                local[DEREF_CNT_PTR][k] = g_at(&gpow, r.r1);
                local[DEREF_CNT_TARGET][k] = g_at(&gpow, r.r2);
                local[DEREF_CNT_LOCAL][k] = g_at(&gpow, r.r3);
                local[DEREF_CNT_BC][k] = g_at(&gpow, r.bytecode_read);
            }
            local
        });
        let base = GLOBAL_COLUMN_BASES[T_DEREF];
        for c in 0..DEREF_WIDTH {
            let pl = placements[base + c].expect("deref placement");
            let dst = &mut main[pl.offset..pl.offset + n_deref];
            for (ch, vecs) in chunk_vecs.iter().enumerate() {
                let s = ch * CHUNK;
                dst[s..s + vecs[c].len()].copy_from_slice(&vecs[c]);
            }
        }
    }

    // 6. T_JUMP
    {
        let n_jump = trace.jump.len();
        const CHUNK: usize = 2048;
        let n_chunks = n_jump.div_ceil(CHUNK);
        let chunk_vecs: Vec<[Vec<F64>; JUMP_WIDTH]> = parallel::map_collect(n_chunks, |ch| {
            let s = ch * CHUNK;
            let e = ((ch + 1) * CHUNK).min(n_jump);
            let len = e - s;
            let mut local: [Vec<F64>; JUMP_WIDTH] = std::array::from_fn(|_| vec![F64::ZERO; len]);
            for (k, r) in trace.jump[s..e].iter().enumerate() {
                let (oc, od, of) = match program.prog[r.pc as usize] {
                    Op::Jump { oc, od, of } => (oc, od, of),
                    op => unreachable!("jump pc {} has {op:?}", r.pc),
                };
                let cond_w = exec.mem.word((r.fp + oc) as usize);
                let dest_w = exec.mem.word((r.fp + od) as usize);
                let frame_w = exec.mem.word((r.fp + of) as usize);
                debug_assert!(cond_w.as_base().is_some());
                debug_assert!(dest_w.as_base().is_some());
                debug_assert!(frame_w.as_base().is_some());
                let cond = F64(cond_w.c0);
                let (w, b) = if cond.is_zero() {
                    (F64::ZERO, F64::ZERO)
                } else {
                    (cond.inv(), F64::ONE)
                };
                local[JUMP_PC][k] = g_at(&gpow, r.pc);
                local[JUMP_FP][k] = g_at(&gpow, r.fp);
                local[JUMP_OC][k] = g_at(&gpow, oc);
                local[JUMP_OD][k] = g_at(&gpow, od);
                local[JUMP_OF][k] = g_at(&gpow, of);
                local[JUMP_COND][k] = cond;
                local[JUMP_DEST][k] = F64(dest_w.c0);
                local[JUMP_FRAME][k] = F64(frame_w.c0);
                local[JUMP_CNTC][k] = g_at(&gpow, r.rc);
                local[JUMP_CNTD][k] = g_at(&gpow, r.rd);
                local[JUMP_CNTF][k] = g_at(&gpow, r.rf);
                local[JUMP_CNTBC][k] = g_at(&gpow, r.bytecode_read);
                local[JUMP_W][k] = w;
                local[JUMP_B][k] = b;
            }
            local
        });
        let base = GLOBAL_COLUMN_BASES[T_JUMP];
        for c in 0..JUMP_WIDTH {
            let pl = placements[base + c].expect("jump placement");
            let dst = &mut main[pl.offset..pl.offset + n_jump];
            for (ch, vecs) in chunk_vecs.iter().enumerate() {
                let s = ch * CHUNK;
                dst[s..s + vecs[c].len()].copy_from_slice(&vecs[c]);
            }
        }
    }

    // 7. T_KECCAK committed slots (head 0..16, counts 96..127) + virtual columns (OUT..CNT = 41..96).
    let n_k = trace.keccak.len();
    let k_height = 1usize << KECCAK_MIN_STEPS_LOG;
    let pad_k = table_padding(T_KECCAK);
    let mut virt_keccak: Vec<Vec<F64>> = (crate::layout::KECCAK_OUT..crate::layout::KECCAK_CNT)
        .map(|local| vec![pad_k[local]; k_height])
        .collect();
    if n_k > 0 {
        let mut head_cols: Vec<Vec<F64>> = vec![vec![F64::ZERO; n_k]; 16];
        let mut cnt_cols: Vec<Vec<F64>> = vec![vec![F64::ZERO; n_k]; crate::layout::KECCAK_COUNTS + 1];
        let mut inw_rows: Vec<[u64; INPUT_WORDS]> = Vec::with_capacity(n_k);
        for (i, r) in trace.keccak.iter().enumerate() {
            let kop = isa::KeccakOp::of(&program.prog[r.pc as usize]);
            head_cols[KECCAK_PC][i] = g_at(&gpow, r.pc);
            head_cols[KECCAK_FP][i] = g_at(&gpow, r.fp);
            let flag_word = kop.flags.word().expect("valid keccak flags");
            head_cols[KECCAK_FLAG_COL][i] = F64(flag_word);
            head_cols[KECCAK_FILL1_COL][i] = F64(r.fill[2]);
            for j in 0..10 {
                head_cols[KECCAK_OM0 + j][i] = g_at(&gpow, kop.offsets[j]);
            }
            head_cols[KECCAK_FILL_COL][i] = F64(r.fill[0]);
            head_cols[KECCAK_FILL0_COL][i] = F64(r.fill[1]);

            for j in 0..crate::layout::KECCAK_COUNTS {
                cnt_cols[j][i] = g_at(&gpow, r.r[j]);
            }
            cnt_cols[crate::layout::KECCAK_COUNTS][i] = g_at(&gpow, r.bytecode_read);
            inw_rows.push(verifier::keccak::input_words(
                &trace.keccak_inputs[i],
                flag_word,
                r.fill[2],
            ));
        }

        // Batched 8-at-a-time keccak outputs for virtual V_OUT
        let outputs: Vec<[u64; STATE_LANES]> = parallel::map_collect(n_k.div_ceil(8), |g| {
            let mut states = [[0u64; STATE_LANES]; 8];
            let s = g * 8;
            let e = (s + 8).min(n_k);
            for (st, inp) in states.iter_mut().zip(&trace.keccak_inputs[s..e]) {
                *st = *inp;
            }
            keccak_f_many(&mut states);
            states[..(e - s)].to_vec()
        })
        .into_iter()
        .flatten()
        .collect();

        for i in 0..n_k {
            let ow = verifier::keccak::output_words(&outputs[i]);
            for w in 0..OUTPUT_WORDS {
                virt_keccak[w][i] = F64(ow[w]);
            }
            for w in 0..INPUT_WORDS {
                virt_keccak[OUTPUT_WORDS + w][i] = F64(inw_rows[i][w]);
            }
        }

        let kbase = GLOBAL_COLUMN_BASES[T_KECCAK];
        for (local, vals) in head_cols.into_iter().enumerate() {
            let KeccakColumnKind::Slot(slot) = keccak_column(kbase + local).unwrap() else {
                unreachable!()
            };
            main[slot * k_height..slot * k_height + n_k].copy_from_slice(&vals);
        }
        for (idx, vals) in cnt_cols.into_iter().enumerate() {
            let local = KECCAK_CNT + idx;
            let KeccakColumnKind::Slot(slot) = keccak_column(kbase + local).unwrap() else {
                unreachable!()
            };
            main[slot * k_height..slot * k_height + n_k].copy_from_slice(&vals);
        }
    }

    let _ = Krow {
        pc: 0,
        fp: 0,
        r: [0; verifier::layout::KECCAK_COUNTS],
        bytecode_read: 0,
        fill: [0; 3],
    };

    Stage1Witness {
        layout,
        main,
        virt_keccak,
        keccak_gkr,
    }
}

/// Evaluate a framework Coord (where `Col` indexes global columns, `Index` is `g^row`, `Public` is `stacked_bc`)
fn eval_framework_coord(
    c: &Coord,
    row: usize,
    cols: &[&[F64]],
    stacked_bc: &[u64],
    log_bc: usize,
    g_row: F64,
) -> F64 {
    match c {
        Coord::Const(v) => *v,
        Coord::Col(col) => cols[*col][row],
        Coord::Index => g_row,
        Coord::Public(slot) => F64(stacked_bc[row + (slot << log_bc)]),
        _ => unreachable!("unexpected framework coord {c:?}"),
    }
}

/// Comprehensive mathematical verification of `Stage1Witness`:
/// public input, all table constraints (active + padding), all count non-zero/zero checks,
/// exact `prod(push) == prod(pull)` over `Stage1Layout` leaf semantics, and padding match.
pub fn self_check_witness(
    w: &Stage1Witness,
    program: &Program,
    pub_in: [F192; 2],
) -> Result<(), String> {
    let cols = w.all_columns();
    // 1. Public input at mem[0..2]
    for i in 0..2 {
        let got = F192::new(cols[MEMORY_0][i].0, cols[MEMORY_1][i].0, cols[MEMORY_2][i].0);
        if got != pub_in[i] {
            return Err(format!("pub_in[{i}] mismatch: got {got:?}, expected {:?}", pub_in[i]));
        }
    }

    // 2. Table constraints & padding match
    let mut ctr = crate::field_ops::OpCounter::default();
    for t in 0..N_TABLES {
        let h = 1usize << TABLE_TAUS[t];
        let base = GLOBAL_COLUMN_BASES[t];
        let width = cols[base..base + crate::layout::TABLE_WIDTHS[t]].len();
        let pad = table_padding(t);
        for row in 0..h {
            let rvals: Vec<F192> = (0..width).map(|c| F192::from(cols[base + c][row])).collect();
            let errs = table_constraints_eval(t, &rvals, &mut ctr);
            if errs.iter().any(|&e| e != F192::ZERO) {
                return Err(format!("table {t} constraint failed at row {row}"));
            }
            if row >= w.layout.rows[t] {
                for c in 0..width {
                    if cols[base + c][row] != pad[c] {
                        return Err(format!("table {t} padding mismatch at row {row} col {c}"));
                    }
                }
            }
        }
    }

    // 3. Count channel: active rows nonzero, padding rows zero
    for block in &w.layout.count {
        let t = block.owner.expect("count block owner");
        let form = block.build_form(&[F192::ONE], F192::ZERO);
        let h = 1usize << block.log_rows;
        for row in 0..h {
            let mut row_vals = vec![F64::ZERO; N_COLUMNS];
            // Wait: build_form on count has global column indices! Evaluate directly on single Col.
            let Coord::Col(col) = block.tuples[0][0] else { unreachable!() };
            let v = cols[col][row];
            let _ = (&form, &mut row_vals);
            if row < block.rows && v == F64::ZERO {
                return Err(format!("count block table {t} col {col} is ZERO at active row {row}"));
            }
            if row >= block.rows && v != F64::ZERO {
                return Err(format!("count block table {t} col {col} is NONZERO at pad row {row}"));
            }
        }
    }

    // 4. Exact grand product check: `prod(push) == prod(pull)` at random `(weights, beta)`
    let mut tr_rng = crate::transcript::ProverTranscript::new(&[1u8; 32], &[2u8; 32], &pub_in);
    let weights = tr_rng.samples(1 << crate::layout::BUS_BITS);
    let beta = tr_rng.sample();
    let stacked_bc = program.stacked_bytecode();

    let eval_side = |blocks: &[crate::layout::BusBlock]| -> F192 {
        parallel::map_collect(blocks.len(), |bi| {
            let b = &blocks[bi];
            let mut acc = F192::ONE;
            if b.owner.is_none() {
                let mut g_pow = F64::ONE;
                for row in 0..b.rows {
                    let mut prod = F192::ONE;
                    for tup in &b.tuples {
                        let mut fp = beta;
                        for (slot, c) in tup.iter().enumerate() {
                            let v = eval_framework_coord(c, row, &cols, &stacked_bc, w.layout.log_bc, g_pow);
                            fp += weights[slot].mul_base(v);
                        }
                        prod *= fp;
                    }
                    acc *= prod;
                    g_pow = primitives::field::mul_by_g(g_pow);
                }
                acc
            } else {
                let form = b.build_form(&weights, beta);
                let mut used_cols: Vec<usize> = form.terms.keys().flat_map(|m| m.iter().copied()).collect();
                used_cols.sort_unstable();
                used_cols.dedup();
                let terms: Vec<(Vec<usize>, F192)> = form
                    .terms
                    .iter()
                    .map(|(m, &c)| (m.iter().map(|col| used_cols.binary_search(col).unwrap()).collect(), c))
                    .collect();
                let mut local_row = vec![F64::ZERO; used_cols.len()];
                for row in 0..b.rows {
                    for (j, &col) in used_cols.iter().enumerate() {
                        local_row[j] = cols[col][row];
                    }
                    let mut fp = F192::ZERO;
                    for (m, c) in &terms {
                        let mut p = F64::ONE;
                        for &j in m {
                            p *= local_row[j];
                        }
                        fp += c.mul_base(p);
                    }
                    acc *= fp;
                }
                acc
            }
        })
        .into_iter()
        .fold(F192::ONE, |a, b| a * b)
    };

    let push_prod = eval_side(&w.layout.push);
    let pull_prod = eval_side(&w.layout.pull);
    if push_prod != pull_prod {
        return Err(format!("bus grand product mismatch: push={push_prod:?}, pull={pull_prod:?}"));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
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
    fn witness_builds_and_passes_self_check_on_dev16k_and_1m() {
        let prog = lean_agg::compile_kbc6_full_verifier();
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        for (name, rel_dir) in [
            ("dev16k_r4", "fixtures/stock_leanvm_dev16k_rate4"),
            ("1m_r4", "fixtures/stock_leanvm_1m_rate4"),
        ] {
            let dir_pb = root.join(rel_dir);
            let dir = dir_pb.as_path();
            let bc: BcJson =
                serde_json::from_slice(&std::fs::read(Path::new(dir).join("bytecode.json")).unwrap()).unwrap();
            let meta: MetaJson =
                serde_json::from_slice(&std::fs::read(Path::new(dir).join("program_meta.json")).unwrap()).unwrap();
            let pi_bytes = hex_to_bytes32(meta.public_input_bytes_hex.trim());
            let proof_bytes = std::fs::read(Path::new(dir).join("proof.bin")).unwrap();
            let (witness_data, pub_in, _iv) =
                lean_agg::build_witness_and_pub(&bc.stacked_bytecode_u64, &pi_bytes, &proof_bytes).unwrap();
            let exec = crate::cpu_trace::execute(&prog, &witness_data, pub_in).expect("execute");

            let t0 = Instant::now();
            let w = build_witness(&prog, &exec);
            let build_ms = t0.elapsed().as_secs_f64() * 1e3;

            let t1 = Instant::now();
            self_check_witness(&w, &prog, pub_in).expect("self_check_witness");
            let chk_ms = t1.elapsed().as_secs_f64() * 1e3;
            eprintln!("[{name}] build_witness={build_ms:.2}ms self_check={chk_ms:.2}ms rows={:?}", w.layout.rows);
        }
    }
}
