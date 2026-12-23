// GRU models (split_3 since 2026-12-04; lab history: src/bin/lab-gru.rs, the port of Pila's
// lab-gru2nsvd1r from the n2 tree). `fit gru` runs the full model (rating GRU + day-level NSVD1
// GRU; NHID_D=0 drops the day part); lab-gru keeps the lab job presets.
//
//   r̂(u, i, t) = μ + b_u + b_i + w_b · h_{t-1} + v_b · g_d + q_i · (p_u + O h_{t-1} + P g_d)
//   h_t = GRU_r(h_{t-1}, x_t),   x_t = [e_{i_t} + e_rtg[r_t] ; gap_t]            (one step per rating)
//   g_d = GRU_d(g_{d-1}, x_d),   x_d = [|N(u,d)|^-1/2 Σ_{j∈N(u,d)} y_j ; gap_d]   (one step per active day)
//
// h_{t-1} is the rating-GRU state before rating t; for a prediction row it is the state after every
// training rating dated <= the row's day. g_d is the day-GRU state after day d: N(u,d) = the user's
// training movies of day d plus the implicit-only prediction-set rows (phase 1 probe_3 + qual,
// phase 2 qual); gap = ln(1 + days since the previous rating / active day) / 5. The day GRU has its
// own weights and size NHID_D (default NHID), its input vectors y_j dim NEMB_D (default NEMB);
// P [F, NHID_D] is initialised like O, v_b = 0.
//
// CE=1 (default 0): the cross-entropy rating head of Pila's lab-grustce / lab-gru2ce instead of the
// squared error on r̂: a softmax over the K = 5 ratings,
//   logit_k = c_k + b_{u,k} + b_{i,k} + w_{b,k} · h_{t-1} + v_{b,k} · g_d + q_{i,k} · (p_u + O h_{t-1} + P g_d)
// per class q_{i,k}, b_{i,k}, b_{u,k}, w_{b,k}, v_{b,k} (inits as q_i, b_i, b_u, w_b, v_b); c_k = ln(class
// frequency in the training set), fixed, in place of μ; p_u, O, P, both GRUs, e_i, e_r, y are shared.
// Loss -ln softmax(logit)_r; g_k = p_k - [k == r] takes the place of the error e everywhere (same lrs,
// regs, ERR_CLIP on each g_k): e q_i -> Σ_k g_k q_{i,k}. The column is the expectation Σ_k k p_k. One
// head for both: the per-class arrays are [·, K, ·] with K = 1 the squared model (bit-identical to the
// model without the knob). Needs --target rtg. CLASS_COLS=1 (CE only) also writes the column's
// P(r=1)..P(r=4) as <name>-p1..p4.<ds>.npy, each 1 + 4 p_k (in [1, 5], so the blenders' input clip
// keeps them), on both phases. SUBSCORES=1 is rejected with CE=1 (the logits do not add up to the column).
//
// Training (Pila's batched path): B = BATCH lanes of user streams, truncated BPTT over CHUNK ratings,
// GEMMs over the lanes; shared weights (GRUs, O, P, w_b, v_b) updated once per chunk with elementwise
// clip CLIP*B, item parameters after every step, p_u / b_u once per (user, chunk) segment. Day part:
// forward over all the user's days when the user enters a lane, dL/dg accumulated per day, BPTT over
// the days (segments of DAY_BPTT = 64 days) and the y_j updates once the user's last rating is done.
//
// Differences from Pila's binary (the maths are the same):
// * Parallelism. NWORK=W (default 4) is the SYNC path: W logical workers, each with its own copy of
//   the parameters and a fixed W-th of the epoch's shuffled users, run one chunk round each in
//   parallel (NSUB = 4 user blocks per worker, one after the other, as hogwild's 4 blocks per
//   thread); after every round the workers' parameter changes are summed into the shared copy in
//   worker order (the touched item rows, e_r and the dense weights; user rows are disjoint) and
//   copied back. The result is a function of (seed, NWORK, NSUB) only: the same column for any
//   RAYON_NUM_THREADS, on any run. HOGWILD=1 is Pila's lock-free path (4 x threads user blocks,
//   not reproducible with more than one thread).
//   MERGE=mean: per parameter element, the changes are averaged over the workers that changed it
//   in that round instead of summed (an item row seen by one worker keeps its full step; W, which
//   every worker writes, gets the mean step). The sum diverged at H=100 in epoch 1, hogwild did not.
//   General: MERGE_POW=a divides the summed change by k^a (k = workers that changed the element):
//   a=0 sum (MERGE=sum, the original summation order), a=0.5 MERGE=sqrt (independent noise keeps
//   one worker's size, the common direction grows as sqrt k), a=1 MERGE=mean.
// * Epochs, chosen without the quiz. EPOCHS=n: both phases train n epochs. Otherwise phase 1 trains
//   at least MIN_EPOCHS (20), at most MAX_EPOCHS (100), stops once the best probe_3 RMSE is PATIENCE
//   (4) epochs old, writes the probe_3 column of the best epoch, and phase 2 trains exactly that
//   many epochs. Phase 2 reports nothing about the quiz, except with QUIZ_CURVE=1: then it logs the
//   quiz RMSE after every epoch as a diagnostic (for stability plots). It never selects anything:
//   the column is still the one after epoch n, and training is unchanged (states are prediction-only).
//   RAW_CURVE=1 (with AVG_START): also log the RMSE of the live, non-averaged params after every
//   averaged epoch (phase 1 probe; phase 2 quiz when QUIZ_CURVE=1). Diagnostic only, as above.
//   SAVE_EPOCHS=1 (default 0): also write each evaluated epoch's predictions to
//   DIR/NAME_epochs/eNN.<probe_3|qual>.npy (phase 2 then predicts after every epoch, about +300 s
//   per epoch at H=100), so curves and per-epoch blends need no rerun (ridge -m DIR/NAME_epochs/eNN).
//   Output only: the columns and the training are unchanged.
//   SUBSCORES=1 (default 0): also write the written column's three parts, <name>-bias (μ + b_u + b_i),
//   <name>-mf (q_i · p_u) and <name>-gru (w_b·h + v_b·g + q_i·(O h + P g), the GRUs' correction), on
//   both phases; they sum to the column. Output only, as SAVE_EPOCHS.
// * PAR_PHASES=1 (needs EPOCHS) runs both phases at once, RAYON_NUM_THREADS threads each.
// * QUAL_ONLY=1 (needs --final and EPOCHS) runs only the fulltrain -> qual phase (the probe column of an
//   earlier run with the same settings is left as it is).
// * Fixed-size blocks in the state pass, so the states do not depend on the thread count either.
// * Knobs: the caller's environment, then (lab-gru only) the job preset, then the default.
//
//   RAYON_NUM_THREADS=4 PAR_PHASES=1 EPOCHS=40 ... ./target/release/fit gru s3-gru100 -p pipeline-3.toml --final
//   GRADCHECK=1 ./target/release/fit gru s3-gc --smoke -p pipeline-3.toml
//   (finite-difference check of all shared weights and of y on one batched round; of the CE loss with CE=1)
//
// Other knobs as in Pila's lab-gru2: NFEAT NHID NEMB CHUNK BATCH BSORT SEED LR_* REG_* SIGMA_*
// LR_DECAY W_DECAY CLIP CLIP_NORM BCLIP_SCALE OPT_ADAM ERR_CLIP MAXNORM AVG_START AVG_EMA DAY_SORT
// RESET_PU EVAL_EVERY (fixed EPOCHS: compute probe_3 RMSE every n-th epoch only; default 1).

use crate::{
    Dataset, MaskedDataset, Regressor, Split, calc_gbias, calc_user_offsets, gen_preds_parallel, get_users,
    lab::LabArgs, rmse_from_preds,
};
use std::sync::Arc;

/// The job preset of this run (KEY=VALUE pairs from JOBS), consulted after the environment.
static PRESET: std::sync::OnceLock<Vec<(String, String)>> = std::sync::OnceLock::new();

/// Knob lookup: the environment, then the job preset, then `default`.
pub(crate) fn ev<T: std::str::FromStr>(key: &str, default: T) -> T {
    if let Some(v) = std::env::var(key).ok().and_then(|v| v.parse().ok()) { return v; }
    if let Some(p) = PRESET.get() {
        if let Some(v) = p.iter().find(|(k, _)| k == key).and_then(|(_, v)| v.parse().ok()) { return v; }
    }
    default
}

/// Set the job preset (lab-gru's JOBS entry of this run); at most once, before `config`.
pub fn set_preset(kv: Vec<(String, String)>) { let _ = PRESET.set(kv); }

/// Whether the knob is set (environment or preset).
pub(crate) fn has_knob(key: &str) -> bool {
    std::env::var(key).is_ok() || PRESET.get().is_some_and(|p| p.iter().any(|(k, _)| k == key))
}
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use rand_distr::{Distribution, Normal};
use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering};

static GN_SUM: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static GN_CNT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static GN_CLIPPED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static GN_BAD: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
thread_local! {
    /// Phase (1|2) the current thread works for when PAR_PHASES=1 runs both phases at once, else 0:
    /// keeps the diagnostic counters above (indexed by it) and the epoch log lines apart.
    pub(crate) static PHASE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
pub(crate) fn ph() -> usize { PHASE.with(|c| c.get()) }
pub(crate) fn ptag() -> &'static str { ["", "[phase 1] ", "[phase 2] "][ph()] }
pub(crate) static DAY_SORT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static ROWS_VALID: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static ROWS_TOTAL: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Per-epoch maxima (f32 bits, non-negative so the integer order is the float order; NaN > inf):
/// 0 |e|, 1 ‖dh‖ in the day BPTT, 2 ‖dL/dx_d‖·norm (the y gradient), 3 ‖dL/dg_d‖ of one day.
static DMAX: [[AtomicU64; 4]; 3] = [const { [const { AtomicU64::new(0) }; 4] }; 3];
static FIRST_BAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[inline] fn dmax(k: usize, v: f32) { DMAX[ph()][k].fetch_max(v.abs().to_bits() as u64, Ordering::Relaxed); }
fn nrm2(v: &[f32]) -> f32 { v.iter().map(|x| x * x).sum::<f32>().sqrt() }
/// (name, preds dir) of the qual set, loaded as implicit feedback by phase 1.
static QUAL: std::sync::OnceLock<(String, String)> = std::sync::OnceLock::new();
/// CE: running training cross-entropy (micro-nats) and row count, per phase (lab-gru2ce).
static CE_SUM: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static CE_CNT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
pub(crate) const NC: usize = 5; // CE classes (ratings 1..5); the head has K = n_class <= NC outputs

const NONE: usize = usize::MAX;
/// Users per block of the state pass.
const STATE_BLOCK: usize = 1024;
const MAX_H: usize = 1024;

#[derive(Clone, Copy, Debug)]
pub struct GruConfig {
    n_feat: usize,   // F: MF factors
    n_hidden: usize, // H: rating-GRU state
    n_emb: usize,    // D: rating-GRU input embedding (e_i, e_r)
    n_hid_d: usize,  // day-GRU state (0 = no day part)
    n_emb_d: usize,  // dim of the implicit item vectors y
    day_bptt: usize, // >0: day BPTT truncated to segments of this many days (from the first day), 0 = full
    n_epochs: usize,
    chunk: usize,
    batch: usize,    // lanes
    bsort: bool,     // longest users first within a block
    seed: u64,
    lr_u: f32, lr_i: f32, lr_ub: f32, lr_ib: f32,
    reg_u: f32, reg_i: f32,
    lr_e: f32, reg_e: f32,
    lr_y: f32, reg_y: f32,
    lr_w: f32, reg_w: f32,
    lr_decay: f32,
    w_decay: f32,
    clip: f32,
    clip_norm: f32,
    adam: bool,
    err_clip: f32,
    maxnorm: f32,
    sigma_i: f32, sigma_e: f32, sigma_w: f32, sigma_o: f32, sigma_y: f32,
    avg_start: usize, // >0: predict with the average of the params after epochs >= avg_start
    avg_ema: f32,     // >0: exponential instead of uniform average over epochs
    bclip_scale: f32, // elementwise W clip = clip * this (0: the number of lanes)
    n_work: usize,    // >0: SYNC path with this many workers, 0: hogwild
    n_sub: usize,     // SYNC: user blocks per worker, trained one after the other
    merge_pow: f32,   // SYNC: the summed change of an element is divided by k^merge_pow, k = workers that changed it (0 = sum, 1 = mean)
    n_class: usize,   // K outputs: 1 = squared error on r̂, NC = CE=1 softmax over the ratings
}

/// One (user, day): training ratings tr[ts..te] (contiguous, tr is (user, date)-sorted) and the
/// implicit-only movies xitems[xs..xe].
#[derive(Clone, Copy, Debug)]
struct DayRec { day: i16, ts: u32, te: u32, xs: u32, xe: u32 }

/// Averaged copy of every trained parameter (see `GruModel::update_avg`).
struct Snap { bu: Vec<f32>, bi: Vec<f32>, pu: Vec<f32>, qi: Vec<f32>, ei: Vec<f32>, er: Vec<f32>, y: Vec<f32>, w: Vec<f32> }

struct GruModel {
    cfg: GruConfig,
    dx: usize,
    ddx: usize,
    ck: [f32; NC],   // c_k: μ (K = 1) or ln class frequency (CE), fixed
    bu: Vec<f32>, bi: Vec<f32>, // [U, K], [I, K]: b_{u,k}, b_{i,k}
    pu: Vec<f32>, qi: Vec<f32>, // [U, F], [I, K, F]: p_u, q_{i,k}
    ei: Vec<f32>, er: Vec<f32>,
    y: Vec<f32>,
    w: Vec<f32>, // [rating part (lay) | day part (dl)]
    am: Vec<f32>, av: Vec<f32>,
    lay: WLayout,
    dl: DLayout,
    wlen: usize,
    epoch_lr: f32,
    epoch_lr_w: f32,
    uoff: Arc<Vec<usize>>, // days of user u: days[uoff[u]..uoff[u + 1]]
    days: Arc<Vec<DayRec>>,
    xitems: Arc<Vec<i32>>,
    pdays: Vec<Vec<i16>>,
    pstates: Vec<Vec<f32>>,
    dpstates: Vec<Vec<f32>>,
    avg: Option<Snap>,
    avg_n: usize,
    swapped: bool, // model currently holds the averaged params
}

/// Offsets of the rating-GRU weight blocks inside `GruModel::w`. wz|wr|wh form one
/// [3H, Dx] matrix, uz|ur|uh one [3H, H] matrix and bz|br|bh one [3H] vector; w_{b,k} [K, H].
#[derive(Clone, Copy, Debug)]
struct WLayout {
    wz: usize, wr: usize, wh: usize,
    uz: usize, ur: usize, uh: usize,
    bz: usize, br: usize, bh: usize,
    o: usize,
    ob: usize,
    len: usize,
}

impl WLayout {
    fn new(h: usize, dx: usize, f: usize, kc: usize) -> Self {
        let mut p = 0;
        let mut take = |n: usize| { let s = p; p += n; s };
        let wz = take(h * dx); let wr = take(h * dx); let wh = take(h * dx);
        let uz = take(h * h); let ur = take(h * h); let uh = take(h * h);
        let bz = take(h); let br = take(h); let bh = take(h);
        let o = take(f * h); let ob = take(kc * h);
        Self { wz, wr, wh, uz, ur, uh, bz, br, bh, o, ob, len: p }
    }
}

/// Offsets of the day-GRU blocks inside `GruModel::w` (after the rating part): GRU weights as in
/// WLayout ([Hd, Dxd] / [Hd, Hd] / [Hd]), P [F, Hd], v_{b,k} [K, Hd].
#[derive(Clone, Copy, Debug)]
struct DLayout {
    wz: usize, wr: usize, wh: usize,
    uz: usize, ur: usize, uh: usize,
    bz: usize, br: usize, bh: usize,
    p: usize,
    vb: usize,
    end: usize,
}

impl DLayout {
    fn new(base: usize, h: usize, dx: usize, f: usize, kc: usize) -> Self {
        let mut p = base;
        let mut take = |n: usize| { let s = p; p += n; s };
        let wz = take(h * dx); let wr = take(h * dx); let wh = take(h * dx);
        let uz = take(h * h); let ur = take(h * h); let uh = take(h * h);
        let bz = take(h); let br = take(h); let bh = take(h);
        let pp = take(f * h); let vb = take(kc * h);
        Self { wz, wr, wh, uz, ur, uh, bz, br, bh, p: pp, vb, end: p }
    }
}

#[inline] fn sigm(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }

/// lab-gru2ce's softmax over the 5 classes.
pub(crate) fn softmax5(z: [f32; NC]) -> [f32; NC] {
    let m = z.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let mut p = [0.0f32; NC];
    let mut s = 0.0f32;
    for c in 0..NC { p[c] = (z[c] - m).exp(); s += p[c]; }
    for c in 0..NC { p[c] /= s; }
    p
}

/// lab-gru2ce's CE loss: -ln softmax(z)_c (log-sum-exp form).
#[inline]
pub(crate) fn ce_loss(z: &[f32; NC], c: usize) -> f64 {
    let m = z.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b as f64));
    let lse = m + z.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln();
    lse - z[c] as f64
}

/// The class of a rating (0..5).
#[inline] pub(crate) fn rclass(r: i8) -> usize { (r as usize).clamp(1, 5) - 1 }

#[inline]
fn gap_feat(day: i16, prev: Option<i16>) -> f32 {
    match prev {
        None => 0.0,
        Some(p) => ((day - p) as f32).max(0.0).ln_1p() / 5.0,
    }
}

/// Ratings tr[start..end] of one user in date order; within a day shuffled, or with DAY_SORT=1 sorted
/// by movie id. Shared with src/tfm.rs.
pub(crate) fn user_order(order: &mut Vec<usize>, dates: &[i16], items: &[i32], start: usize, end: usize, rng: &mut StdRng) {
    order.clear();
    order.extend(start..end);
    let mut a = 0;
    while a < order.len() {
        let mut b = a + 1;
        while b < order.len() && dates[order[b]] == dates[order[a]] { b += 1; }
        if DAY_SORT.load(Ordering::Relaxed) {
            order[a..b].sort_unstable_by_key(|&t| items[t]);
        } else {
            order[a..b].shuffle(rng);
        }
        a = b;
    }
}

#[inline]
pub(crate) fn user_rng(seed: u64, epoch: usize, u: usize) -> StdRng {
    StdRng::seed_from_u64(seed ^ (epoch as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (u as u64).wrapping_mul(0xD1B5_4A32_D192_ED03))
}

/// Dot product with 8 independent accumulators (vectorisable).
#[inline(always)]
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    let mut acc = [0.0f32; 8];
    for (x, y) in ca.zip(cb) {
        for l in 0..8 { acc[l] += x[l] * y[l]; }
    }
    let mut s = 0.0f32;
    for (x, y) in ra.iter().zip(rb) { s += x * y; }
    s + ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]))
}

/// y += alpha * x
#[inline(always)]
pub(crate) fn axpy(y: &mut [f32], alpha: f32, x: &[f32]) {
    for (y, x) in y.iter_mut().zip(x) { *y += alpha * *x; }
}

/// C[m,n] = alpha · A[m,k] B[k,n] + beta · C, with arbitrary row/column strides
/// for A and B (so transposes are free) and row-major C with row stride rsc.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn gemm(m: usize, k: usize, n: usize, alpha: f32,
        a: &[f32], rsa: usize, csa: usize,
        b: &[f32], rsb: usize, csb: usize,
        beta: f32, c: &mut [f32], rsc: usize) {
    if m == 0 || n == 0 { return; }
    let need = |rs: usize, cs: usize, r: usize, cc: usize| (r - 1) * rs + (cc - 1) * cs + 1;
    assert!(k == 0 || a.len() >= need(rsa, csa, m, k), "gemm: A too short");
    assert!(k == 0 || b.len() >= need(rsb, csb, k, n), "gemm: B too short");
    assert!(c.len() >= need(rsc, 1, m, n), "gemm: C too short");
    unsafe {
        matrixmultiply::sgemm(m, k, n, alpha,
            a.as_ptr(), rsa as isize, csa as isize,
            b.as_ptr(), rsb as isize, csb as isize,
            beta, c.as_mut_ptr(), rsc as isize, 1);
    }
}

/// Day-GRU forward of one user (all days, run when the user enters a lane) and the per-day
/// gradient dL/dg_d accumulated while the user's ratings are processed.
#[derive(Default)]
struct USlot {
    d0: usize, nd: usize, ofs: usize,
    hs: Vec<f32>,             // [nd + 1, Hd]: hs[k] = state before day k, hs[k + 1] = g of day k
    z: Vec<f32>, r: Vec<f32>, n: Vec<f32>, // [nd, Hd]
    x: Vec<f32>,              // [nd, Dxd]
    norm: Vec<f32>,           // [nd]
    dg: Vec<f32>,             // [nd, Hd]
    tday: Vec<u32>,           // local day index of the user's training rating ofs + j
}

/// Scratch of the day-GRU backward.
struct DScr { dh: Vec<f32>, dhn: Vec<f32>, tmp: Vec<f32>, rh: Vec<f32>, dxv: Vec<f32>, ty: Vec<usize> }

/// Per-thread scratch of the batched path. Row index = step * nb + lane.
struct Bws {
    nb: usize, k: usize,
    lane_u: Vec<usize>, lane_order: Vec<Vec<usize>>, lane_pos: Vec<usize>, lane_prev: Vec<Option<i16>>,
    hcur: Vec<f32>,                // [nb, H] state carried between chunks
    rt: Vec<usize>, ru: Vec<usize>, reset: Vec<bool>,
    x: Vec<f32>,                   // [R, Dx]
    gx: Vec<f32>,                  // [R, 3H] pre-activations
    hin: Vec<f32>, z: Vec<f32>, r: Vec<f32>, n: Vec<f32>, rh: Vec<f32>, // [R, H]
    p: Vec<f32>, eq: Vec<f32>,     // [R, F]: p_u + O h + P g, Σ_k e_k q_{i,k}
    e: Vec<f32>,                   // [R, K]: e (K = 1), CE g_k = dL/dlogit_k
    da: Vec<f32>,                  // [R, 3H] gate pre-activation grads (z | r | n)
    dh: Vec<f32>, dhn: Vec<f32>, drh: Vec<f32>, // [nb, H]
    dxv: Vec<f32>,                 // [nb, Dx]
    dw: Vec<f32>, dpu: Vec<f32>,
    // day part
    slots: Vec<USlot>, free: Vec<usize>, lane_slot: Vec<usize>, finishing: Vec<usize>,
    rslot: Vec<usize>, rday: Vec<usize>, rgrp: Vec<usize>, // [R]: slot, local day, (slot, day) group of the row
    gkey: Vec<(usize, usize)>, gse: Vec<f32>, // [ng]: (slot, day) of a group; [ng, K]: Σ e_k over its rows
    g: Vec<f32>, dgr: Vec<f32>,          // [ng, Hd]: g of the group's day, dL/dg from the group
    pg: Vec<f32>, geq: Vec<f32>,         // [ng, F]: P g, Σ e q_i
    dsc: DScr,                           // dsc.ty: the y rows updated this round (SYNC merge)
    ti: Vec<usize>,                      // the items of this round's rows (SYNC merge)
}

impl Bws {
    fn new(cfg: &GruConfig, dx: usize, wlen: usize, nb: usize) -> Self {
        let (k, h, f) = (cfg.chunk, cfg.n_hidden, cfg.n_feat);
        let (hd, ddx, kc) = (cfg.n_hid_d, cfg.n_emb_d + 1, cfg.n_class);
        let rr = k * nb;
        Self {
            nb, k,
            lane_u: vec![NONE; nb], lane_order: vec![Vec::new(); nb], lane_pos: vec![0; nb], lane_prev: vec![None; nb],
            hcur: vec![0.0; nb * h],
            rt: vec![NONE; rr], ru: vec![NONE; rr], reset: vec![false; rr],
            x: vec![0.0; rr * dx], gx: vec![0.0; rr * 3 * h],
            hin: vec![0.0; rr * h], z: vec![0.0; rr * h], r: vec![0.0; rr * h], n: vec![0.0; rr * h], rh: vec![0.0; rr * h],
            p: vec![0.0; rr * f], eq: vec![0.0; rr * f], e: vec![0.0; rr * kc],
            da: vec![0.0; rr * 3 * h],
            dh: vec![0.0; nb * h], dhn: vec![0.0; nb * h], drh: vec![0.0; nb * h],
            dxv: vec![0.0; nb * dx],
            dw: vec![0.0; wlen], dpu: vec![0.0; f],
            slots: Vec::new(), free: Vec::new(), lane_slot: vec![NONE; nb], finishing: Vec::new(),
            rslot: vec![NONE; rr], rday: vec![0; rr], rgrp: vec![NONE; rr],
            gkey: vec![(NONE, NONE); rr], gse: vec![0.0; rr * kc],
            g: vec![0.0; rr * hd], dgr: vec![0.0; rr * hd],
            pg: vec![0.0; rr * f], geq: vec![0.0; rr * f],
            dsc: DScr { dh: vec![0.0; hd], dhn: vec![0.0; hd], tmp: vec![0.0; hd], rh: vec![0.0; hd], dxv: vec![0.0; ddx], ty: Vec::new() },
            ti: Vec::new(),
        }
    }
    fn clear_lanes(&mut self) {
        self.lane_u.fill(NONE);
        self.hcur.fill(0.0);
        self.lane_slot.fill(NONE);
        self.finishing.clear();
        self.free = (0..self.slots.len()).collect();
    }
    fn alloc_slot(&mut self) -> usize {
        if let Some(s) = self.free.pop() { return s; }
        self.slots.push(USlot::default());
        self.slots.len() - 1
    }
}

#[derive(Clone, Copy)]
struct Hog(*mut GruModel);
unsafe impl Send for Hog {}
unsafe impl Sync for Hog {}
impl Hog {
    #[allow(clippy::mut_from_ref)]
    fn get(&self) -> &mut GruModel { unsafe { &mut *self.0 } }
}

impl GruModel {
    #[inline] fn has_day(&self) -> bool { self.cfg.n_hid_d > 0 }

    /// One rating-GRU step (single sequence): h_out = GRU(h_in, x); stores gates.
    #[inline]
    fn gru_step(&self, x: &[f32], h_in: &[f32], h_out: &mut [f32], z: &mut [f32], r: &mut [f32], n: &mut [f32]) {
        let (hd, dx, l, w) = (self.cfg.n_hidden, self.dx, self.lay, &self.w);
        for a in 0..hd {
            let sz = w[l.bz + a] + dot(&w[l.wz + a * dx..l.wz + (a + 1) * dx], x) + dot(&w[l.uz + a * hd..l.uz + (a + 1) * hd], h_in);
            let sr = w[l.br + a] + dot(&w[l.wr + a * dx..l.wr + (a + 1) * dx], x) + dot(&w[l.ur + a * hd..l.ur + (a + 1) * hd], h_in);
            z[a] = sigm(sz);
            r[a] = sigm(sr);
        }
        let mut rh = [0.0f32; MAX_H];
        for c in 0..hd { rh[c] = r[c] * h_in[c]; }
        for a in 0..hd {
            let sn = w[l.bh + a] + dot(&w[l.wh + a * dx..l.wh + (a + 1) * dx], x) + dot(&w[l.uh + a * hd..l.uh + (a + 1) * hd], &rh[..hd]);
            n[a] = sn.tanh();
            h_out[a] = (1.0 - z[a]) * h_in[a] + z[a] * n[a];
        }
    }

    /// One day-GRU step (single sequence): g_out = GRU_d(g_in, x); stores gates.
    #[inline]
    fn dgru_step(&self, x: &[f32], h_in: &[f32], h_out: &mut [f32], z: &mut [f32], r: &mut [f32], n: &mut [f32]) {
        let (hd, dx, l, w) = (self.cfg.n_hid_d, self.ddx, self.dl, &self.w);
        for a in 0..hd {
            let sz = w[l.bz + a] + dot(&w[l.wz + a * dx..l.wz + (a + 1) * dx], x) + dot(&w[l.uz + a * hd..l.uz + (a + 1) * hd], h_in);
            let sr = w[l.br + a] + dot(&w[l.wr + a * dx..l.wr + (a + 1) * dx], x) + dot(&w[l.ur + a * hd..l.ur + (a + 1) * hd], h_in);
            z[a] = sigm(sz);
            r[a] = sigm(sr);
        }
        let mut rh = [0.0f32; MAX_H];
        for c in 0..hd { rh[c] = r[c] * h_in[c]; }
        for a in 0..hd {
            let sn = w[l.bh + a] + dot(&w[l.wh + a * dx..l.wh + (a + 1) * dx], x) + dot(&w[l.uh + a * hd..l.uh + (a + 1) * hd], &rh[..hd]);
            n[a] = sn.tanh();
            h_out[a] = (1.0 - z[a]) * h_in[a] + z[a] * n[a];
        }
    }

    /// One GRU step for `nb` lanes. `gx` [nb, 3H] holds X·Wᵀ + b on entry and the
    /// pre-activations on exit; writes z, r, n, rh = r⊙h_in and hout, all [nb, H].
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn fwd_step(&self, nb: usize, gx: &mut [f32], hin: &[f32], z: &mut [f32], r: &mut [f32], n: &mut [f32],
                rh: &mut [f32], hout: &mut [f32]) {
        let (hd, l, w) = (self.cfg.n_hidden, self.lay, &self.w);
        let h3 = 3 * hd;
        // [z|r] pre-activations += h_in · [Uz;Ur]ᵀ
        gemm(nb, hd, 2 * hd, 1.0, hin, hd, 1, &w[l.uz..], 1, hd, 1.0, gx, h3);
        for b in 0..nb {
            for a in 0..hd {
                let zz = sigm(gx[b * h3 + a]);
                let rr = sigm(gx[b * h3 + hd + a]);
                z[b * hd + a] = zz;
                r[b * hd + a] = rr;
                rh[b * hd + a] = rr * hin[b * hd + a];
            }
        }
        // n pre-activation += (r⊙h_in) · Uhᵀ
        gemm(nb, hd, hd, 1.0, rh, hd, 1, &w[l.uh..], 1, hd, 1.0, &mut gx[2 * hd..], h3);
        for b in 0..nb {
            for a in 0..hd {
                let nn = gx[b * h3 + 2 * hd + a].tanh();
                n[b * hd + a] = nn;
                let zz = z[b * hd + a];
                hout[b * hd + a] = (1.0 - zz) * hin[b * hd + a] + zz * nn;
            }
        }
    }

    /// gx[rows, 3H] = x[rows, Dx] · [Wz;Wr;Wh]ᵀ + [bz;br;bh]
    fn input_proj(&self, rows: usize, x: &[f32], gx: &mut [f32]) {
        let (hd, dx, l) = (self.cfg.n_hidden, self.dx, self.lay);
        let h3 = 3 * hd;
        gemm(rows, dx, h3, 1.0, x, dx, 1, &self.w[l.wz..], 1, dx, 0.0, gx, h3);
        let bias = &self.w[l.bz..l.bz + h3];
        for row in gx[..rows * h3].chunks_exact_mut(h3) {
            for (g, b) in row.iter_mut().zip(bias) { *g += *b; }
        }
    }

    #[inline]
    fn make_x(&self, x: &mut [f32], i: usize, rtg: i8, gap: f32) {
        let d = self.cfg.n_emb;
        let ri = (rtg as usize).clamp(1, 5) - 1;
        for c in 0..d { x[c] = self.ei[i * d + c] + self.er[ri * d + c]; }
        x[d] = gap;
    }

    /// The movies of day `dr`: training ones, then implicit-only ones.
    #[inline]
    fn day_items<'a>(&'a self, items: &'a [i32], dr: &DayRec) -> impl Iterator<Item = usize> + 'a {
        items[dr.ts as usize..dr.te as usize].iter().chain(&self.xitems[dr.xs as usize..dr.xe as usize]).map(|&i| i as usize)
    }

    /// Day input x = [|N|^-1/2 Σ y_j ; gap]; returns |N|^-1/2.
    #[inline]
    fn make_xd(&self, x: &mut [f32], items: &[i32], dr: &DayRec, prev: Option<i16>) -> f32 {
        let d = self.cfg.n_emb_d;
        x[..d].fill(0.0);
        let mut cnt = 0usize;
        for j in self.day_items(items, dr) {
            axpy(&mut x[..d], 1.0, &self.y[j * d..(j + 1) * d]);
            cnt += 1;
        }
        let norm = 1.0 / (cnt.max(1) as f32).sqrt();
        x[..d].iter_mut().for_each(|v| *v *= norm);
        x[d] = gap_feat(dr.day, prev);
        norm
    }

    /// The K head outputs (r̂, or the CE logits) for rating state h and day state g (None: no day
    /// part); entries K.. are 0. Prediction path (the training rows use `head_p`).
    #[inline]
    fn head(&self, u: usize, i: usize, h: &[f32], g: Option<&[f32]>) -> [f32; NC] {
        let (kc, f, hd, hdd, l, dl) = (self.cfg.n_class, self.cfg.n_feat, self.cfg.n_hidden, self.cfg.n_hid_d, self.lay, self.dl);
        let mut s = [0.0f32; NC];
        for c in 0..kc {
            let wb = l.ob + c * hd;
            s[c] = self.ck[c] + self.bu[u * kc + c] + self.bi[i * kc + c] + dot(&self.w[wb..wb + hd], h);
            if let Some(g) = g { let vb = dl.vb + c * hdd; s[c] += dot(&self.w[vb..vb + hdd], g); }
        }
        for k in 0..f {
            let mut pk = self.pu[u * f + k] + dot(&self.w[l.o + k * hd..l.o + (k + 1) * hd], h);
            if let Some(g) = g { pk += dot(&self.w[dl.p + k * hdd..dl.p + (k + 1) * hdd], g); }
            for c in 0..kc { s[c] += self.qi[(i * kc + c) * f + k] * pk; }
        }
        s
    }

    /// The K head outputs of a training row, given pk = p_u + O h + P g.
    #[inline]
    fn head_p(&self, u: usize, i: usize, h: &[f32], g: Option<&[f32]>, pk: &[f32]) -> [f32; NC] {
        let (kc, f, hd, hdd, l, dl) = (self.cfg.n_class, self.cfg.n_feat, self.cfg.n_hidden, self.cfg.n_hid_d, self.lay, self.dl);
        let mut s = [0.0f32; NC];
        for c in 0..kc {
            let (wb, qr) = (l.ob + c * hd, (i * kc + c) * f);
            s[c] = self.ck[c] + self.bu[u * kc + c] + self.bi[i * kc + c] + dot(&self.w[wb..wb + hd], h) + dot(&self.qi[qr..qr + f], pk);
            if let Some(g) = g { let vb = dl.vb + c * hdd; s[c] += dot(&self.w[vb..vb + hdd], g); }
        }
        s
    }

    /// The head outputs for (u, i, day) from the prediction states (zero state if none).
    fn head_at(&self, u: usize, i: usize, day: i32) -> [f32; NC] {
        let zero = [0.0f32; MAX_H];
        let h = self.state_for(u, day).unwrap_or(&zero[..self.cfg.n_hidden]);
        let g = self.has_day().then(|| self.dstate_for(u, day).unwrap_or(&zero[..self.cfg.n_hid_d]));
        self.head(u, i, h, g)
    }

    /// CE: per-row P(r=1)..P(r=4) of `ds`, each stored as 1 + 4 p_k (in [1, 5], so the blend tools'
    /// [1, 5] input clip keeps them intact); lab-gru2ce's class_cols.
    fn class_cols(&self, ds: &Dataset) -> Vec<ndarray::Array1<f32>> {
        let probs: Vec<[f32; NC]> = (0..ds.n_ratings).into_par_iter().map(|j| {
            softmax5(self.head_at(ds.user_idxs[j] as usize, ds.item_idxs[j] as usize, ds.dates[j] as i32))
        }).collect();
        (0..NC - 1).map(|k| ndarray::Array1::from_iter(probs.iter().map(|p| 1.0 + 4.0 * p[k]))).collect()
    }

    /// The prediction split into its three parts (SUBSCORES=1): bias = μ + b_u + b_i, mf = q_i · p_u,
    /// gru = w_b · h + v_b · g + q_i · (O h + P g), the GRUs' whole correction; they sum to `head`
    /// up to float rounding. K = 1 only.
    fn parts(&self, u: usize, i: usize, h: &[f32], g: Option<&[f32]>) -> [f32; 3] {
        let (f, hd, hdd, l, dl) = (self.cfg.n_feat, self.cfg.n_hidden, self.cfg.n_hid_d, self.lay, self.dl);
        let bias = self.ck[0] + self.bu[u] + self.bi[i];
        let mut gru = dot(&self.w[l.ob..l.ob + hd], h);
        if let Some(g) = g { gru += dot(&self.w[dl.vb..dl.vb + hdd], g); }
        let mut mf = 0.0f32;
        for k in 0..f {
            let q = self.qi[i * f + k];
            mf += q * self.pu[u * f + k];
            let mut c = dot(&self.w[l.o + k * hd..l.o + (k + 1) * hd], h);
            if let Some(g) = g { c += dot(&self.w[dl.p + k * hdd..dl.p + (k + 1) * hdd], g); }
            gru += q * c;
        }
        [bias, mf, gru]
    }

    /// Ratings of one user in date order (see the free `user_order`).
    fn user_order(order: &mut Vec<usize>, dates: &[i16], items: &[i32], start: usize, end: usize, rng: &mut StdRng) {
        user_order(order, dates, items, start, end, rng);
    }

    /// SGD/Adam step on all shared weights (rating and day part) with the gradient in `dw`.
    /// `clip` is the elementwise clip, `nrows` the number of rated steps (Adam mean).
    fn update_w(&mut self, dw: &[f32], clip: f32, nrows: usize) {
        let cfg = self.cfg;
        let len = self.wlen;
        let (lw, rw) = (self.epoch_lr_w * cfg.lr_w, cfg.reg_w);
        let gn = dw.iter().map(|g| g * g).sum::<f32>().sqrt();
        if !gn.is_finite() {
            GN_BAD[ph()].fetch_add(1, Ordering::Relaxed);
            return;
        }
        GN_SUM[ph()].fetch_add((gn as f64 * 1000.0) as u64, Ordering::Relaxed);
        GN_CNT[ph()].fetch_add(1, Ordering::Relaxed);
        let sc = if cfg.clip_norm > 0.0 && gn > cfg.clip_norm {
            GN_CLIPPED[ph()].fetch_add(1, Ordering::Relaxed);
            cfg.clip_norm / gn
        } else { 1.0 };
        if cfg.adam {
            let inv_k = 1.0 / nrows.max(1) as f32;
            for p in 0..len {
                let g = dw[p] * sc * inv_k + rw * self.w[p];
                self.am[p] = 0.9 * self.am[p] + 0.1 * g;
                self.av[p] = 0.999 * self.av[p] + 0.001 * g * g;
                self.w[p] -= lw * self.am[p] / (self.av[p].sqrt() + 1e-6);
            }
        } else if cfg.clip_norm > 0.0 {
            for p in 0..len { self.w[p] -= lw * (dw[p] * sc + rw * self.w[p]); }
        } else {
            for p in 0..len { self.w[p] -= lw * (dw[p].clamp(-clip, clip) + rw * self.w[p]); }
        }
    }

    /// q_{i,k} max-norm, b_{i,k} with the row's e_k (lab-gru2ce's item_updates_ce), and the input
    /// embeddings from dL/dx (`dxv`).
    #[inline]
    fn item_updates(&mut self, i: usize, ri: usize, e: &[f32], dxv: &[f32]) {
        let cfg = self.cfg;
        let (f, d, lrs, kc) = (cfg.n_feat, cfg.n_emb, self.epoch_lr, cfg.n_class);
        if cfg.maxnorm > 0.0 {
            for k in 0..kc {
                let row = &mut self.qi[(i * kc + k) * f..(i * kc + k + 1) * f];
                let n2: f32 = row.iter().map(|x| x * x).sum::<f32>().sqrt();
                if n2 > cfg.maxnorm { let sc = cfg.maxnorm / n2; row.iter_mut().for_each(|x| *x *= sc); }
            }
        }
        for k in 0..kc { self.bi[i * kc + k] -= lrs * cfg.lr_ib * e[k]; }
        for c in 0..d {
            let g = dxv[c];
            let ev_ = self.ei[i * d + c];
            self.ei[i * d + c] -= lrs * cfg.lr_e * (g + cfg.reg_e * ev_);
            self.er[ri * d + c] -= lrs * cfg.lr_e * g;
        }
        if cfg.maxnorm > 0.0 {
            let row = &mut self.ei[i * d..(i + 1) * d];
            let n2: f32 = row.iter().map(|x| x * x).sum::<f32>().sqrt();
            if n2 > cfg.maxnorm { let sc = cfg.maxnorm / n2; row.iter_mut().for_each(|x| *x *= sc); }
        }
    }

    // ------------------------------------------------------------------
    // day part
    // ------------------------------------------------------------------

    /// Day-GRU forward over all days of user u (training ratings tr[ofs..ofs + nr]) into slot `s`.
    fn day_forward(&self, items: &[i32], u: usize, ofs: usize, nr: usize, s: &mut USlot) {
        let (hd, dx) = (self.cfg.n_hid_d, self.ddx);
        let (d0, d1) = (self.uoff[u], self.uoff[u + 1]);
        let nd = d1 - d0;
        s.d0 = d0; s.nd = nd; s.ofs = ofs;
        s.hs.resize((nd + 1) * hd, 0.0);
        s.z.resize(nd * hd, 0.0); s.r.resize(nd * hd, 0.0); s.n.resize(nd * hd, 0.0);
        s.x.resize(nd * dx, 0.0);
        s.norm.resize(nd, 0.0);
        s.dg.clear(); s.dg.resize(nd * hd, 0.0);
        s.tday.clear(); s.tday.resize(nr, u32::MAX);
        s.hs[..hd].fill(0.0);
        let mut prev = None;
        for k in 0..nd {
            let dr = self.days[d0 + k];
            for t in dr.ts as usize..dr.te as usize { s.tday[t - ofs] = k as u32; }
            s.norm[k] = self.make_xd(&mut s.x[k * dx..(k + 1) * dx], items, &dr, prev);
            prev = Some(dr.day);
            let (lo, hi) = s.hs.split_at_mut((k + 1) * hd);
            self.dgru_step(&s.x[k * dx..(k + 1) * dx], &lo[k * hd..], &mut hi[..hd],
                           &mut s.z[k * hd..(k + 1) * hd], &mut s.r[k * hd..(k + 1) * hd], &mut s.n[k * hd..(k + 1) * hd]);
        }
        debug_assert!(s.tday.iter().all(|&k| k != u32::MAX));
    }

    /// Full BPTT over one user's days with the accumulated dL/dg in `s.dg`: day-GRU weight
    /// gradient into `dw`, y_j updated per day (as in lab-gru2nsvd1).
    fn day_backward(&mut self, items: &[i32], s: &USlot, dw: &mut [f32], sc: &mut DScr) {
        let cfg = self.cfg;
        let (hd, dx, d, l) = (cfg.n_hid_d, self.ddx, cfg.n_emb_d, self.dl);
        let lry = self.epoch_lr * cfg.lr_y;
        sc.dh.fill(0.0);
        for k in (0..s.nd).rev() {
            axpy(&mut sc.dh, 1.0, &s.dg[k * hd..(k + 1) * hd]);
            let h_in = &s.hs[k * hd..(k + 1) * hd];
            let x = &s.x[k * dx..(k + 1) * dx];
            let (z, r, n) = (&s.z[k * hd..(k + 1) * hd], &s.r[k * hd..(k + 1) * hd], &s.n[k * hd..(k + 1) * hd]);
            for c in 0..hd { sc.rh[c] = r[c] * h_in[c]; }
            sc.dhn.fill(0.0);
            sc.dxv.fill(0.0);
            sc.tmp.fill(0.0);
            let w = &self.w;
            for a in 0..hd {
                let dha = sc.dh[a];
                let dan = dha * z[a] * (1.0 - n[a] * n[a]);
                let daz = dha * (n[a] - h_in[a]) * z[a] * (1.0 - z[a]);
                sc.dhn[a] += dha * (1.0 - z[a]);
                dw[l.bh + a] += dan;
                dw[l.bz + a] += daz;
                let (rwh, rwz) = (l.wh + a * dx, l.wz + a * dx);
                axpy(&mut dw[rwh..rwh + dx], dan, x);
                axpy(&mut dw[rwz..rwz + dx], daz, x);
                axpy(&mut sc.dxv, dan, &w[rwh..rwh + dx]);
                axpy(&mut sc.dxv, daz, &w[rwz..rwz + dx]);
                let (ruh, ruz) = (l.uh + a * hd, l.uz + a * hd);
                axpy(&mut dw[ruh..ruh + hd], dan, &sc.rh);
                axpy(&mut sc.tmp, dan, &w[ruh..ruh + hd]);
                axpy(&mut dw[ruz..ruz + hd], daz, h_in);
                axpy(&mut sc.dhn, daz, &w[ruz..ruz + hd]);
            }
            for a in 0..hd {
                let drh = sc.tmp[a];
                sc.dhn[a] += drh * r[a];
                let dar = drh * h_in[a] * r[a] * (1.0 - r[a]);
                dw[l.br + a] += dar;
                let rwr = l.wr + a * dx;
                axpy(&mut dw[rwr..rwr + dx], dar, x);
                axpy(&mut sc.dxv, dar, &w[rwr..rwr + dx]);
                let rur = l.ur + a * hd;
                axpy(&mut dw[rur..rur + hd], dar, h_in);
                axpy(&mut sc.dhn, dar, &w[rur..rur + hd]);
            }
            // y_j for every movie of the day: d x / d y_j = norm
            let dr = self.days[s.d0 + k];
            let nrm = s.norm[k];
            dmax(1, nrm2(&sc.dh));
            dmax(2, nrm2(&sc.dxv[..d]) * nrm);
            dmax(3, nrm2(&s.dg[k * hd..(k + 1) * hd]));
            let gy = &sc.dxv[..d];
            for t in dr.ts as usize..dr.te as usize {
                let j = items[t] as usize;
                sc.ty.push(j);
                let yj = &mut self.y[j * d..(j + 1) * d];
                for c in 0..d { yj[c] -= lry * (gy[c] * nrm + cfg.reg_y * yj[c]); }
            }
            for xi in dr.xs as usize..dr.xe as usize {
                let j = self.xitems[xi] as usize;
                sc.ty.push(j);
                let yj = &mut self.y[j * d..(j + 1) * d];
                for c in 0..d { yj[c] -= lry * (gy[c] * nrm + cfg.reg_y * yj[c]); }
            }
            std::mem::swap(&mut sc.dh, &mut sc.dhn);
            if cfg.day_bptt > 0 && k % cfg.day_bptt == 0 { sc.dh.fill(0.0); }
        }
    }

    // ------------------------------------------------------------------
    // batched path
    // ------------------------------------------------------------------

    /// One chunk of CHUNK steps on every lane: fill, forward, backward, updates.
    /// Lanes pull users from `queue`. Returns false when nothing was left to do.
    fn train_round(hog: Hog, tr: &Dataset, queue: &mut std::vec::IntoIter<usize>, offs: &[usize],
                   ws: &mut Bws, epoch: usize) -> bool {
        let m = hog.get();
        let cfg = m.cfg;
        let (f, hd, dx, l) = (cfg.n_feat, cfg.n_hidden, m.dx, m.lay);
        let (hdd, dl, day) = (cfg.n_hid_d, m.dl, m.has_day());
        let (kc, ce) = (cfg.n_class, cfg.n_class > 1);
        let h3 = 3 * hd;
        let (nb, kk) = (ws.nb, ws.k);
        let rr = nb * kk;
        let lrs = m.epoch_lr;
        let dates = tr.dates.as_slice().unwrap();
        let items = tr.item_idxs.as_slice().unwrap();
        let rtgs = tr.raw_ratings.as_slice().unwrap();
        let resid = tr.residuals.as_slice().unwrap();

        // ---- fill ----
        ws.ti.clear();
        ws.dsc.ty.clear();
        let mut nvalid = 0usize;
        for j in 0..kk {
            for b in 0..nb {
                let row = j * nb + b;
                ws.reset[row] = false;
                if ws.lane_u[b] != NONE && ws.lane_pos[b] == ws.lane_order[b].len() { ws.lane_u[b] = NONE; }
                if ws.lane_u[b] == NONE {
                    for u in queue.by_ref() {
                        if offs[u + 1] > offs[u] {
                            let mut rng = user_rng(cfg.seed, epoch, u);
                            Self::user_order(&mut ws.lane_order[b], dates, tr.item_idxs.as_slice().unwrap(), offs[u], offs[u + 1], &mut rng);
                            ws.lane_u[b] = u;
                            ws.lane_pos[b] = 0;
                            ws.lane_prev[b] = None;
                            ws.reset[row] = true;
                            if day {
                                let s = ws.alloc_slot();
                                m.day_forward(items, u, offs[u], offs[u + 1] - offs[u], &mut ws.slots[s]);
                                ws.lane_slot[b] = s;
                            }
                            break;
                        }
                    }
                }
                let xr = &mut ws.x[row * dx..(row + 1) * dx];
                if ws.lane_u[b] == NONE {
                    ws.rt[row] = NONE;
                    ws.ru[row] = NONE;
                    ws.rslot[row] = NONE;
                    xr.fill(0.0);
                    continue;
                }
                let t = ws.lane_order[b][ws.lane_pos[b]];
                ws.lane_pos[b] += 1;
                ws.rt[row] = t;
                ws.ru[row] = ws.lane_u[b];
                ws.ti.push(items[t] as usize);
                m.make_x(xr, items[t] as usize, rtgs[t], gap_feat(dates[t], ws.lane_prev[b]));
                ws.lane_prev[b] = Some(dates[t]);
                if day {
                    let s = ws.lane_slot[b];
                    ws.rslot[row] = s;
                    ws.rday[row] = ws.slots[s].tday[t - ws.slots[s].ofs] as usize;
                    if ws.lane_pos[b] == ws.lane_order[b].len() { ws.finishing.push(s); }
                }
                nvalid += 1;
            }
        }
        if nvalid == 0 { return false; }
        ROWS_VALID[ph()].fetch_add(nvalid as u64, Ordering::Relaxed);
        ROWS_TOTAL[ph()].fetch_add(rr as u64, Ordering::Relaxed);
        if day { ws.dw[l.len..].fill(0.0); }

        // ---- forward ----
        m.input_proj(rr, &ws.x, &mut ws.gx);
        for j in 0..kk {
            for b in 0..nb {
                let row = j * nb + b;
                let dst = &mut ws.hin[row * hd..(row + 1) * hd];
                if ws.reset[row] || ws.rt[row] == NONE { dst.fill(0.0); } else { dst.copy_from_slice(&ws.hcur[b * hd..(b + 1) * hd]); }
            }
            let (r0, r1) = (j * nb * hd, (j + 1) * nb * hd);
            m.fwd_step(nb, &mut ws.gx[j * nb * h3..(j + 1) * nb * h3], &ws.hin[r0..r1],
                       &mut ws.z[r0..r1], &mut ws.r[r0..r1], &mut ws.n[r0..r1], &mut ws.rh[r0..r1], &mut ws.hcur);
        }
        // outputs: p = O h_in (+ P g) (+ p_u), e_k (CE: g_k), Σ_k e_k q_{i,k}
        gemm(rr, hd, f, 1.0, &ws.hin, hd, 1, &m.w[l.o..], 1, hd, 0.0, &mut ws.p, f);
        // day part per (user, day) group of rows (a day's ratings are consecutive in a lane):
        // G [ng, Hd] = g of the group's day, PG [ng, F] = G Pᵀ
        let mut ng = 0usize;
        if day {
            for b in 0..nb {
                let mut last = (NONE, NONE);
                for j in 0..kk {
                    let row = j * nb + b;
                    if ws.rt[row] == NONE { ws.rgrp[row] = NONE; last = (NONE, NONE); continue; }
                    let key = (ws.rslot[row], ws.rday[row]);
                    if key != last {
                        let k = key.1;
                        ws.g[ng * hdd..(ng + 1) * hdd].copy_from_slice(&ws.slots[key.0].hs[(k + 1) * hdd..(k + 2) * hdd]);
                        ws.gkey[ng] = key;
                        ng += 1;
                        last = key;
                    }
                    ws.rgrp[row] = ng - 1;
                }
            }
            gemm(ng, hdd, f, 1.0, &ws.g, hdd, 1, &m.w[dl.p..], 1, hdd, 0.0, &mut ws.pg, f);
            ws.geq[..ng * f].fill(0.0);
            ws.gse[..ng * kc].fill(0.0);
        }
        let mut ce_acc = 0.0f64;
        for row in 0..rr {
            let t = ws.rt[row];
            if t == NONE {
                ws.e[row * kc..(row + 1) * kc].fill(0.0);
                ws.eq[row * f..(row + 1) * f].fill(0.0);
                continue;
            }
            let (u, i) = (ws.ru[row], items[t] as usize);
            let pk = &mut ws.p[row * f..(row + 1) * f];
            if day { axpy(pk, 1.0, &ws.pg[ws.rgrp[row] * f..(ws.rgrp[row] + 1) * f]); }
            for kf in 0..f { pk[kf] += m.pu[u * f + kf]; }
            let gi = if day { ws.rgrp[row] } else { 0 };
            let gst = day.then(|| &ws.g[gi * hdd..(gi + 1) * hdd]);
            let hrow = &ws.hin[row * hd..(row + 1) * hd];
            let s = m.head_p(u, i, hrow, gst, pk);
            let mut e = [0.0f32; NC];
            if ce {
                // CE (lab-gru2ce): g_k = softmax_k - [k == r]
                let c = rclass(rtgs[t]);
                let lo = ce_loss(&s, c);
                ce_acc += lo;
                if !lo.is_finite() && !FIRST_BAD.swap(true, Ordering::Relaxed) {
                    teeln!("  {}FIRST non-finite CE: user {u} item {i} row {row} logits {s:?} |p| {} |h| {} |g| {} |p_u| {}", ptag(),
                           nrm2(pk), nrm2(hrow), gst.map(nrm2).unwrap_or(0.0), nrm2(&m.pu[u * f..(u + 1) * f]));
                }
                let pr = softmax5(s);
                for k in 0..NC {
                    e[k] = pr[k] - if k == c { 1.0 } else { 0.0 };
                    if cfg.err_clip > 0.0 { e[k] = e[k].clamp(-cfg.err_clip, cfg.err_clip); }
                }
                if day { dmax(0, (pr[c] - 1.0).abs()); }
            } else {
                e[0] = s[0] - resid[t];
                if cfg.err_clip > 0.0 { e[0] = e[0].clamp(-cfg.err_clip, cfg.err_clip); }
                if day {
                    dmax(0, e[0]);
                    if !e[0].is_finite() && !FIRST_BAD.swap(true, Ordering::Relaxed) {
                        let (g, q) = (gst.unwrap(), &m.qi[i * f..(i + 1) * f]);
                        teeln!("  {}FIRST non-finite e: user {u} item {i} row {row} b_u {} b_i {} w_b·h {} v_b·g {} q·p {} |q| {} |p| {} |pg| {} |g| {} |h| {} |p_u| {}", ptag(),
                               m.bu[u], m.bi[i], dot(&m.w[l.ob..l.ob + hd], hrow), dot(&m.w[dl.vb..dl.vb + hdd], g), dot(q, pk),
                               nrm2(q), nrm2(pk), nrm2(&ws.pg[gi * f..(gi + 1) * f]), nrm2(g), nrm2(hrow), nrm2(&m.pu[u * f..(u + 1) * f]));
                    }
                }
            }
            ws.e[row * kc..(row + 1) * kc].copy_from_slice(&e[..kc]);
            let q = &m.qi[i * kc * f..(i + 1) * kc * f];
            for kf in 0..f {
                let mut v = e[0] * q[kf];
                for k in 1..kc { v += e[k] * q[k * f + kf]; }
                ws.eq[row * f + kf] = v;
            }
            if day {
                for k in 0..kc { ws.gse[gi * kc + k] += e[k]; }
                axpy(&mut ws.geq[gi * f..(gi + 1) * f], 1.0, &ws.eq[row * f..(row + 1) * f]);
            }
        }
        if ce {
            CE_SUM[ph()].fetch_add((ce_acc * 1e6) as u64, Ordering::Relaxed);
            CE_CNT[ph()].fetch_add(nvalid as u64, Ordering::Relaxed);
        }
        if day {
            // per group: dL/dg = (Σ e q) · P + Σ_k (Σ e_k) v_{b,k}, added to the day's dg; dP = (Σ e q)ᵀ G;
            // dv_{b,k} = Σ (Σ e_k) g
            gemm(ng, f, hdd, 1.0, &ws.geq, f, 1, &m.w[dl.p..], hdd, 1, 0.0, &mut ws.dgr, hdd);
            gemm(f, ng, hdd, 1.0, &ws.geq, 1, f, &ws.g, hdd, 1, 0.0, &mut ws.dw[dl.p..], hdd);
            for gi in 0..ng {
                let dgr = &mut ws.dgr[gi * hdd..(gi + 1) * hdd];
                for k in 0..kc {
                    let (se, vb) = (ws.gse[gi * kc + k], dl.vb + k * hdd);
                    axpy(&mut ws.dw[vb..vb + hdd], se, &ws.g[gi * hdd..(gi + 1) * hdd]);
                    axpy(dgr, se, &m.w[vb..vb + hdd]);
                }
                let (s, k) = ws.gkey[gi];
                axpy(&mut ws.slots[s].dg[k * hdd..(k + 1) * hdd], 1.0, dgr);
            }
        }

        // ---- backward through time ----
        ws.dh.fill(0.0);
        for j in (0..kk).rev() {
            let base = j * nb;
            for b in 0..nb {
                let row = base + b;
                for a in 0..hd {
                    let dha = ws.dh[b * hd + a];
                    let (zz, nn, hh) = (ws.z[row * hd + a], ws.n[row * hd + a], ws.hin[row * hd + a]);
                    ws.da[row * h3 + a] = dha * (nn - hh) * zz * (1.0 - zz);
                    ws.da[row * h3 + 2 * hd + a] = dha * zz * (1.0 - nn * nn);
                    ws.dhn[b * hd + a] = dha * (1.0 - zz);
                }
            }
            let da_blk = base * h3;
            // d(r⊙h) = dAn · Uh
            gemm(nb, hd, hd, 1.0, &ws.da[da_blk + 2 * hd..], h3, 1, &m.w[l.uh..], hd, 1, 0.0, &mut ws.drh, hd);
            for b in 0..nb {
                let row = base + b;
                for a in 0..hd {
                    let drh = ws.drh[b * hd + a];
                    let rr_ = ws.r[row * hd + a];
                    ws.dhn[b * hd + a] += drh * rr_;
                    ws.da[row * h3 + hd + a] = drh * ws.hin[row * hd + a] * rr_ * (1.0 - rr_);
                }
            }
            // dh_in += [dAz|dAr] · [Uz;Ur];  dx = dA · W;  dh_in += (e q) · O
            gemm(nb, 2 * hd, hd, 1.0, &ws.da[da_blk..], h3, 1, &m.w[l.uz..], hd, 1, 1.0, &mut ws.dhn, hd);
            gemm(nb, h3, dx, 1.0, &ws.da[da_blk..], h3, 1, &m.w[l.wz..], dx, 1, 0.0, &mut ws.dxv, dx);
            gemm(nb, f, hd, 1.0, &ws.eq[base * f..], f, 1, &m.w[l.o..], hd, 1, 1.0, &mut ws.dhn, hd);
            for b in 0..nb {
                let row = base + b;
                let t = ws.rt[row];
                if t == NONE || ws.reset[row] {
                    ws.dhn[b * hd..(b + 1) * hd].fill(0.0); // h_in was the constant 0
                }
                if t == NONE { continue; }
                let e = &ws.e[row * kc..(row + 1) * kc];
                if !ws.reset[row] {
                    for k in 0..kc {
                        let wb = l.ob + k * hd;
                        axpy(&mut ws.dhn[b * hd..(b + 1) * hd], e[k], &m.w[wb..wb + hd]);
                    }
                }
                let i = items[t] as usize;
                let ri = rclass(rtgs[t]);
                for k in 0..kc {
                    let qr = (i * kc + k) * f;
                    for kf in 0..f {
                        let q = m.qi[qr + kf];
                        m.qi[qr + kf] -= lrs * cfg.lr_i * (e[k] * ws.p[row * f + kf] + cfg.reg_i * q);
                    }
                }
                m.item_updates(i, ri, e, &ws.dxv[b * dx..(b + 1) * dx]);
            }
            std::mem::swap(&mut ws.dh, &mut ws.dhn);
        }

        // ---- shared weight gradient: a few big GEMMs over all rows ----
        gemm(h3, rr, dx, 1.0, &ws.da, 1, h3, &ws.x, dx, 1, 0.0, &mut ws.dw[l.wz..], dx);
        gemm(2 * hd, rr, hd, 1.0, &ws.da, 1, h3, &ws.hin, hd, 1, 0.0, &mut ws.dw[l.uz..], hd);
        gemm(hd, rr, hd, 1.0, &ws.da[2 * hd..], 1, h3, &ws.rh, hd, 1, 0.0, &mut ws.dw[l.uh..], hd);
        gemm(f, rr, hd, 1.0, &ws.eq, 1, f, &ws.hin, hd, 1, 0.0, &mut ws.dw[l.o..], hd);
        ws.dw[l.bz..l.bz + h3].fill(0.0);
        ws.dw[l.ob..l.ob + kc * hd].fill(0.0);
        for row in 0..rr {
            if ws.rt[row] == NONE { continue; }
            axpy(&mut ws.dw[l.bz..l.bz + h3], 1.0, &ws.da[row * h3..(row + 1) * h3]);
            for k in 0..kc {
                let wb = l.ob + k * hd;
                axpy(&mut ws.dw[wb..wb + hd], ws.e[row * kc + k], &ws.hin[row * hd..(row + 1) * hd]);
            }
        }

        // ---- per (user, chunk) segment: b_u, p_u ----
        for b in 0..nb {
            let mut j = 0;
            while j < kk {
                let row = j * nb + b;
                if ws.rt[row] == NONE { break; }
                let u = ws.ru[row];
                let mut dbu = [0.0f32; NC];
                ws.dpu.fill(0.0);
                let mut cnt = 0usize;
                while j < kk {
                    let row = j * nb + b;
                    if ws.rt[row] == NONE || ws.ru[row] != u { break; }
                    for k in 0..kc { dbu[k] += ws.e[row * kc + k]; }
                    axpy(&mut ws.dpu, 1.0, &ws.eq[row * f..(row + 1) * f]);
                    cnt += 1;
                    j += 1;
                }
                for k in 0..kc { m.bu[u * kc + k] -= lrs * cfg.lr_ub * dbu[k]; }
                for kf in 0..f {
                    let p = m.pu[u * f + kf];
                    m.pu[u * f + kf] -= lrs * cfg.lr_u * (ws.dpu[kf] + cfg.reg_u * cnt as f32 * p);
                }
            }
        }

        // ---- users whose last rating was in this chunk: day-GRU BPTT, y ----
        if day {
            for idx in 0..ws.finishing.len() {
                let s = ws.finishing[idx];
                m.day_backward(items, &ws.slots[s], &mut ws.dw, &mut ws.dsc);
                ws.free.push(s);
            }
            ws.finishing.clear();
        }

        m.update_w(&ws.dw, cfg.clip * if cfg.bclip_scale > 0.0 { cfg.bclip_scale } else { nb as f32 }, nvalid);
        true
    }

    fn fit_epoch_batched(&mut self, tr: &Dataset, epoch: usize) {
        let cfg = self.cfg;
        let offs = calc_user_offsets(tr);
        let users = get_users(tr.n_users, true, cfg.seed, epoch);
        let users = users.as_slice().unwrap();
        let nblocks = rayon::current_num_threads() * 4;
        let bs = users.len().div_ceil(nblocks);
        let (dx, wlen) = (self.dx, self.wlen);
        let hog = Hog(self as *mut GruModel);
        let offs_s = offs.as_slice().unwrap();
        users.par_chunks(bs).for_each_init(
            || Bws::new(&cfg, dx, wlen, cfg.batch),
            |ws, blk| {
                let mut q = blk.to_vec();
                if cfg.bsort { q.sort_by_key(|&u| std::cmp::Reverse(offs_s[u + 1] - offs_s[u])); }
                ws.clear_lanes();
                let mut it = q.into_iter();
                while Self::train_round(hog, tr, &mut it, offs_s, ws, epoch) {}
            });
    }

    /// A copy of every trained parameter for one worker of the SYNC path (no states, no average;
    /// the day structures are shared).
    fn worker_clone(&self) -> GruModel {
        GruModel {
            cfg: self.cfg, dx: self.dx, ddx: self.ddx, ck: self.ck,
            bu: self.bu.clone(), bi: self.bi.clone(), pu: self.pu.clone(), qi: self.qi.clone(),
            ei: self.ei.clone(), er: self.er.clone(), y: self.y.clone(), w: self.w.clone(),
            am: self.am.clone(), av: self.av.clone(),
            lay: self.lay, dl: self.dl, wlen: self.wlen,
            epoch_lr: self.epoch_lr, epoch_lr_w: self.epoch_lr_w,
            uoff: self.uoff.clone(), days: self.days.clone(), xitems: self.xitems.clone(),
            pdays: Vec::new(), pstates: Vec::new(), dpstates: Vec::new(),
            avg: None, avg_n: 0, swapped: false,
        }
    }

    /// SYNC path (NWORK = W > 0): worker k trains the k-th W-th of the epoch's shuffled users (longest
    /// first with BSORT=1) on its own parameter copy, one chunk round per worker in parallel; after each
    /// round base += Σ_k (copy_k - base) over everything a worker can have changed (the round's item
    /// rows of q, b_i, e_i, y; e_r; W and the Adam moments), summed in worker order, and every copy is
    /// set to the new base. User rows are each worker's own and are copied back at the epoch's end.
    /// Deterministic for any thread count.
    fn fit_epoch_sync(&mut self, tr: &Dataset, epoch: usize) {
        struct Wk { m: GruModel, ws: Bws, blocks: Vec<Vec<usize>>, nb: usize, q: std::vec::IntoIter<usize>, us: Vec<usize>, live: bool }
        let cfg = self.cfg;
        let nw = cfg.n_work;
        let offs = calc_user_offsets(tr);
        let offs_s = offs.as_slice().unwrap();
        let users = get_users(tr.n_users, true, cfg.seed, epoch);
        let users = users.as_slice().unwrap();
        // nw * NSUB blocks of users (as hogwild's 4 blocks per thread); worker k takes blocks
        // k*NSUB..(k+1)*NSUB one after the other, each sorted longest first with BSORT=1
        let nsub = cfg.n_sub.max(1);
        let bs = users.len().div_ceil(nw * nsub).max(1);
        let blocks: Vec<Vec<usize>> = users.chunks(bs).map(|blk| {
            let mut q = blk.to_vec();
            if cfg.bsort { q.sort_by_key(|&u| std::cmp::Reverse(offs_s[u + 1] - offs_s[u])); }
            q
        }).collect();
        let mut wk: Vec<Wk> = blocks.chunks(nsub).map(|bl| {
            let mut ws = Bws::new(&cfg, self.dx, self.wlen, cfg.batch);
            ws.clear_lanes();
            let us: Vec<usize> = bl.concat();
            Wk { m: self.worker_clone(), ws, q: bl[0].clone().into_iter(), blocks: bl.to_vec(), nb: 1, us, live: true }
        }).collect();
        let (f, d, dd, ni, kc) = (cfg.n_feat, cfg.n_emb, cfg.n_emb_d, tr.n_items, cfg.n_class);
        let (mut mark_i, mut mark_y) = (vec![false; ni], vec![false; ni]);
        let (mut rows_i, mut rows_y): (Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new());
        let mut rounds = 0usize;
        let div: Vec<f32> = if cfg.merge_pow == 0.0 { Vec::new() }
                            else { (0..=wk.len()).map(|k| (k.max(1) as f32).powf(cfg.merge_pow)).collect() };
        while wk.iter().any(|w| w.live) {
            wk.par_iter_mut().filter(|w| w.live).for_each(|w| {
                let hog = Hog(&mut w.m as *mut GruModel);
                loop {
                    w.live = Self::train_round(hog, tr, &mut w.q, offs_s, &mut w.ws, epoch);
                    // block done: the next one starts in the same round, with empty lanes
                    if w.live || w.nb == w.blocks.len() { break; }
                    w.ws.clear_lanes();
                    w.q = std::mem::take(&mut w.blocks[w.nb]).into_iter();
                    w.nb += 1;
                }
            });
            rounds += 1;
            rows_i.clear();
            rows_y.clear();
            for w in wk.iter_mut() {
                for &i in &w.ws.ti { if !mark_i[i] { mark_i[i] = true; rows_i.push(i); } }
                for &j in &w.ws.dsc.ty { if !mark_y[j] { mark_y[j] = true; rows_y.push(j); } }
                w.ws.ti.clear();
                w.ws.dsc.ty.clear();
            }
            for &i in &rows_i { mark_i[i] = false; }
            for &j in &rows_y { mark_y[j] = false; }
            macro_rules! merge {
                ($fld:ident, $spans:expr) => {{
                    let mut v: Vec<&mut Vec<f32>> = wk.iter_mut().map(|w| &mut w.m.$fld).collect();
                    for (lo, hi) in $spans { merge_span(&mut self.$fld, &mut v, lo, hi, &div); }
                }};
            }
            merge!(w, [(0, self.wlen)]);
            if cfg.adam { merge!(am, [(0, self.wlen)]); merge!(av, [(0, self.wlen)]); }
            merge!(er, [(0, 5 * d)]);
            merge!(qi, rows_i.iter().map(|&i| (i * kc * f, (i + 1) * kc * f)));
            merge!(bi, rows_i.iter().map(|&i| (i * kc, (i + 1) * kc)));
            merge!(ei, rows_i.iter().map(|&i| (i * d, (i + 1) * d)));
            if self.has_day() { merge!(y, rows_y.iter().map(|&j| (j * dd, (j + 1) * dd))); }
        }
        for w in &wk {
            for &u in &w.us {
                self.bu[u * kc..(u + 1) * kc].copy_from_slice(&w.m.bu[u * kc..(u + 1) * kc]);
                self.pu[u * f..(u + 1) * f].copy_from_slice(&w.m.pu[u * f..(u + 1) * f]);
            }
        }
        teeln!("  {}sync: {} workers, {rounds} rounds", ptag(), wk.len());
    }

    /// Batched forward pass over every user that has probe days; states after
    /// all training ratings dated <= each probe day.
    fn compute_states_batched(&self, tr: &Dataset, pdays: &[Vec<i16>], seed: u64) -> Vec<Vec<f32>> {
        let nu = tr.n_users;
        let offs = calc_user_offsets(tr);
        let (hd, dx) = (self.cfg.n_hidden, self.dx);
        let h3 = 3 * hd;
        let nb = self.cfg.batch;
        let dates = tr.dates.as_slice().unwrap();
        let items = tr.item_idxs.as_slice().unwrap();
        let rtgs = tr.raw_ratings.as_slice().unwrap();
        let users: Vec<usize> = (0..nu).filter(|&u| !pdays[u].is_empty()).collect();
        let bs = STATE_BLOCK; // fixed, so the lanes' users do not depend on the thread count
        let parts: Vec<Vec<(usize, Vec<f32>)>> = users.par_chunks(bs).map(|blk| {
            let mut res = Vec::with_capacity(blk.len());
            let mut lu = vec![NONE; nb];
            let mut order: Vec<Vec<usize>> = vec![Vec::new(); nb];
            let mut pos = vec![0usize; nb];
            let mut prev: Vec<Option<i16>> = vec![None; nb];
            let mut di = vec![0usize; nb];
            let mut outs: Vec<Vec<f32>> = vec![Vec::new(); nb];
            let mut valid = vec![false; nb];
            let mut hcur = vec![0.0f32; nb * hd];
            let mut hout = vec![0.0f32; nb * hd];
            let mut x = vec![0.0f32; nb * dx];
            let mut gx = vec![0.0f32; nb * h3];
            let (mut z, mut r, mut n, mut rh) = (vec![0.0f32; nb * hd], vec![0.0f32; nb * hd], vec![0.0f32; nb * hd], vec![0.0f32; nb * hd]);
            let mut qi = 0usize;
            loop {
                let mut any = false;
                for b in 0..nb {
                    valid[b] = false;
                    loop {
                        if lu[b] != NONE {
                            let u = lu[b];
                            let days = &pdays[u];
                            if pos[b] < order[b].len() {
                                let t = order[b][pos[b]];
                                let day = dates[t];
                                while di[b] < days.len() && days[di[b]] < day {
                                    outs[b][di[b] * hd..(di[b] + 1) * hd].copy_from_slice(&hcur[b * hd..(b + 1) * hd]);
                                    di[b] += 1;
                                }
                                self.make_x(&mut x[b * dx..(b + 1) * dx], items[t] as usize, rtgs[t], gap_feat(day, prev[b]));
                                prev[b] = Some(day);
                                pos[b] += 1;
                                valid[b] = true;
                                any = true;
                                break;
                            }
                            while di[b] < days.len() {
                                outs[b][di[b] * hd..(di[b] + 1) * hd].copy_from_slice(&hcur[b * hd..(b + 1) * hd]);
                                di[b] += 1;
                            }
                            res.push((u, std::mem::take(&mut outs[b])));
                            lu[b] = NONE;
                        }
                        if qi < blk.len() {
                            let u = blk[qi];
                            qi += 1;
                            let mut rng = StdRng::seed_from_u64(seed ^ (u as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                            Self::user_order(&mut order[b], dates, tr.item_idxs.as_slice().unwrap(), offs[u], offs[u + 1], &mut rng);
                            lu[b] = u;
                            pos[b] = 0;
                            prev[b] = None;
                            di[b] = 0;
                            outs[b] = vec![0.0; pdays[u].len() * hd];
                            hcur[b * hd..(b + 1) * hd].fill(0.0);
                            continue;
                        }
                        x[b * dx..(b + 1) * dx].fill(0.0);
                        break;
                    }
                }
                if !any { break; }
                self.input_proj(nb, &x, &mut gx);
                self.fwd_step(nb, &mut gx, &hcur, &mut z, &mut r, &mut n, &mut rh, &mut hout);
                for b in 0..nb {
                    if valid[b] { hcur[b * hd..(b + 1) * hd].copy_from_slice(&hout[b * hd..(b + 1) * hd]); }
                }
            }
            res
        }).collect();
        let mut pstates: Vec<Vec<f32>> = vec![Vec::new(); nu];
        for part in parts {
            for (u, v) in part { pstates[u] = v; }
        }
        pstates
    }

    /// Day-GRU states after each probe/qual day (forward only, one sequence per user; lab-gru2nsvd1).
    fn compute_day_states(&self, tr: &Dataset, pdays: &[Vec<i16>]) -> Vec<Vec<f32>> {
        let (hd, dx) = (self.cfg.n_hid_d, self.ddx);
        let items = tr.item_idxs.as_slice().unwrap();
        let missing = AtomicU64::new(0);
        let out: Vec<Vec<f32>> = (0..tr.n_users).into_par_iter().map(|u| {
            let pd = &pdays[u];
            if pd.is_empty() { return Vec::new(); }
            let mut out = vec![0.0f32; pd.len() * hd];
            let (mut h, mut h2) = (vec![0.0f32; hd], vec![0.0f32; hd]);
            let (mut z, mut r, mut n) = (vec![0.0f32; hd], vec![0.0f32; hd], vec![0.0f32; hd]);
            let mut x = vec![0.0f32; dx];
            let mut prev = None;
            let mut di = 0;
            for dr in &self.days[self.uoff[u]..self.uoff[u + 1]] {
                self.make_xd(&mut x, items, dr, prev);
                prev = Some(dr.day);
                self.dgru_step(&x, &h, &mut h2, &mut z, &mut r, &mut n);
                std::mem::swap(&mut h, &mut h2);
                while di < pd.len() && pd[di] <= dr.day {
                    if pd[di] < dr.day { missing.fetch_add(1, Ordering::Relaxed); }
                    out[di * hd..(di + 1) * hd].copy_from_slice(&h);
                    di += 1;
                }
            }
            while di < pd.len() {
                missing.fetch_add(1, Ordering::Relaxed);
                out[di * hd..(di + 1) * hd].copy_from_slice(&h);
                di += 1;
            }
            out
        }).collect();
        let miss = missing.load(Ordering::Relaxed);
        if miss > 0 { teeln!("  {}WARNING: {miss} prediction days not among the user's days", ptag()); }
        out
    }

    // ------------------------------------------------------------------
    // checks, states
    // ------------------------------------------------------------------

    /// Loss 0.5 Σ e² (CE: Σ -ln p_r) of one user's training ratings in the given order (sequential forward).
    fn seq_loss(&self, tr: &Dataset, u: usize, order: &[usize]) -> f64 {
        let hd = self.cfg.n_hidden;
        let (mut h, mut h2) = (vec![0.0f32; hd], vec![0.0f32; hd]);
        let (mut z, mut r, mut n) = (vec![0.0; hd], vec![0.0; hd], vec![0.0; hd]);
        let mut x = vec![0.0f32; self.dx];
        // day states g_d and the day of every training rating
        let items = tr.item_idxs.as_slice().unwrap();
        let hdd = self.cfg.n_hid_d;
        let offs0 = order.iter().copied().min().unwrap_or(0);
        let mut gs: Vec<f32> = Vec::new();
        let mut tday = vec![0usize; order.len()];
        if self.has_day() {
            let ds = &self.days[self.uoff[u]..self.uoff[u + 1]];
            gs = vec![0.0; ds.len() * hdd];
            let (mut g, mut g2) = (vec![0.0f32; hdd], vec![0.0f32; hdd]);
            let (mut z, mut r, mut n) = (vec![0.0; hdd], vec![0.0; hdd], vec![0.0; hdd]);
            let mut xd = vec![0.0f32; self.ddx];
            let mut prev = None;
            for (k, dr) in ds.iter().enumerate() {
                self.make_xd(&mut xd, items, dr, prev);
                prev = Some(dr.day);
                self.dgru_step(&xd, &g, &mut g2, &mut z, &mut r, &mut n);
                std::mem::swap(&mut g, &mut g2);
                gs[k * hdd..(k + 1) * hdd].copy_from_slice(&g);
                for t in dr.ts as usize..dr.te as usize { tday[t - offs0] = k; }
            }
        }
        let mut prev = None;
        let mut loss = 0.0f64;
        for &t in order {
            let i = tr.item_idxs[t] as usize;
            let o = if self.has_day() {
                let k = tday[t - offs0];
                self.head(u, i, &h, Some(&gs[k * hdd..(k + 1) * hdd]))
            } else { self.head(u, i, &h, None) };
            if self.cfg.n_class > 1 {
                loss += ce_loss(&o, rclass(tr.raw_ratings[t]));
            } else {
                let e = (o[0] - tr.residuals[t]) as f64;
                loss += 0.5 * e * e;
            }
            self.make_x(&mut x, i, tr.raw_ratings[t], gap_feat(tr.dates[t], prev));
            prev = Some(tr.dates[t]);
            self.gru_step(&x, &h, &mut h2, &mut z, &mut r, &mut n);
            std::mem::swap(&mut h, &mut h2);
        }
        loss
    }

    /// GRADCHECK=1: one batched round (2 lanes x 3 users, one chunk) against finite differences:
    /// every shared weight (rating GRU, O, w_b, day GRU, P, v_b; w_{b,k}, v_{b,k} with CE=1), then y
    /// (from the y step alone). The loss is the training one (0.5 e² or CE).
    fn grad_check(&mut self, tr: &Dataset) {
        let offs = calc_user_offsets(tr);
        let day = self.has_day();
        let us: Vec<usize> = (0..tr.n_users).filter(|&u| {
            let n = offs[u + 1] - offs[u];
            let nx: u32 = if day { self.days[self.uoff[u]..self.uoff[u + 1]].iter().map(|d| d.xe - d.xs).sum() } else { 1 };
            (30..=120).contains(&n) && nx > 0
        }).take(6).collect();
        assert!(us.len() == 6, "gradcheck: not enough users");
        let (f, hd, hdd, kc) = (self.cfg.n_feat, self.cfg.n_hidden, self.cfg.n_hid_d, self.cfg.n_class);
        for p in self.lay.o..self.lay.o + f * hd { self.w[p] *= 30.0; }
        for p in self.dl.p..self.dl.p + f * hdd { self.w[p] *= 30.0; }
        for p in self.dl.vb..self.dl.vb + kc * hdd { self.w[p] = 0.1 * ((p % 7) as f32 - 3.0); }
        if kc > 1 { for p in self.lay.ob..self.lay.ob + kc * hd { self.w[p] = 0.1 * ((p % 5) as f32 - 2.0); } }
        for v in self.qi.iter_mut() { *v *= 30.0; }
        for v in self.y.iter_mut() { *v *= 3.0; }
        let saved = self.cfg;
        let mut cfg = self.cfg;
        cfg.chunk = 1024;
        cfg.lr_i = 0.0; cfg.lr_ib = 0.0; cfg.lr_u = 0.0; cfg.lr_ub = 0.0; cfg.lr_e = 0.0; cfg.reg_e = 0.0;
        cfg.lr_y = 0.0; cfg.reg_y = 0.0; cfg.maxnorm = 0.0; cfg.err_clip = 0.0; cfg.day_bptt = 0;
        self.cfg = cfg;
        self.epoch_lr = 0.0;
        self.epoch_lr_w = 0.0;
        let epoch = 1;
        let run = |m: &mut GruModel| -> Vec<f32> {
            let mut ws = Bws::new(&m.cfg, m.dx, m.wlen, 2);
            let mut it = us.clone().into_iter();
            let mut rounds = 0;
            while Self::train_round(Hog(m as *mut GruModel), tr, &mut it, offs.as_slice().unwrap(), &mut ws, epoch) { rounds += 1; }
            assert_eq!(rounds, 1, "gradcheck needs everything in one chunk");
            ws.dw
        };
        let dw = run(self);
        let mut orders = Vec::new();
        for &u in &us {
            let mut o = Vec::new();
            Self::user_order(&mut o, tr.dates.as_slice().unwrap(), tr.item_idxs.as_slice().unwrap(), offs[u], offs[u + 1], &mut user_rng(cfg.seed, epoch, u));
            orders.push((u, o));
        }
        let loss = |m: &GruModel| orders.iter().map(|(u, o)| m.seq_loss(tr, *u, o)).sum::<f64>();
        let eps: f32 = ev("EPS", 1e-2);
        let step: usize = ev("GC_STEP", 1);
        let (l, dl) = (self.lay, self.dl);
        let blocks = [("rating GRU W,U,b", 0, l.o), ("O", l.o, l.ob), ("w_b", l.ob, l.len),
                      ("day GRU W,U,b", dl.wz, dl.p), ("P", dl.p, dl.vb), ("v_b", dl.vb, dl.end)];
        for (name, a, b) in blocks {
            if b <= a { continue; }
            let mut rels: Vec<f64> = Vec::new();
            let (mut num2, mut diff2) = (0.0f64, 0.0f64);
            let mut shown = 0;
            for p in (a..b).step_by(step) {
                let w0 = self.w[p];
                self.w[p] = w0 + eps; let lp = loss(self);
                self.w[p] = w0 - eps; let lm = loss(self);
                self.w[p] = w0;
                let num = (lp - lm) / (2.0 * eps as f64);
                let ana = dw[p] as f64;
                let rel = (num - ana).abs() / (num.abs() + ana.abs() + 1e-2);
                rels.push(rel);
                num2 += num * num;
                diff2 += (num - ana) * (num - ana);
                if num.abs() > 2e-3 && shown < 3 && (p - a) % 37 == 0 { shown += 1; teeln!("  {name} w[{p}] num {num:+.5} ana {ana:+.5} rel {rel:.2e}"); }
            }
            rels.sort_by(|x, y| x.partial_cmp(y).unwrap());
            let q = |fr: f64| rels[((rels.len() - 1) as f64 * fr) as usize];
            teeln!("gradcheck {name:>18} ({:5} elems): rel L2 diff {:.2e}, rel err median {:.2e} p90 {:.2e} max {:.2e}",
                   rels.len(), (diff2 / num2.max(1e-30)).sqrt(), q(0.5), q(0.9), q(1.0));
        }
        if day {
            // y: one round with only the y step on (lr 1e-3, no reg): analytic grad = -(Δy)/lr
            let lr = 1e-3f32;
            self.cfg.lr_y = lr;
            self.epoch_lr = 1.0;
            let y0 = self.y.clone();
            run(self);
            let ana: Vec<f64> = self.y.iter().zip(&y0).map(|(a, b)| (*b as f64 - *a as f64) / lr as f64).collect();
            self.y = y0;
            self.cfg.lr_y = 0.0;
            self.epoch_lr = 0.0;
            let d = self.cfg.n_emb_d;
            let mut touched: Vec<usize> = Vec::new();
            let items = tr.item_idxs.as_slice().unwrap();
            for &u in &us {
                for dr in &self.days[self.uoff[u]..self.uoff[u + 1]] { touched.extend(self.day_items(items, dr)); }
            }
            touched.sort_unstable(); touched.dedup();
            let mut rels: Vec<f64> = Vec::new();
            let (mut num2, mut diff2) = (0.0f64, 0.0f64);
            let mut shown = 0;
            for (nn, &i) in touched.iter().enumerate() {
                if nn % 3 != 0 { continue; }
                for c in [0, d / 2] {
                    let p = i * d + c;
                    let v0 = self.y[p];
                    self.y[p] = v0 + eps; let lp = loss(self);
                    self.y[p] = v0 - eps; let lm = loss(self);
                    self.y[p] = v0;
                    let num = (lp - lm) / (2.0 * eps as f64);
                    let rel = (num - ana[p]).abs() / (num.abs() + ana[p].abs() + 1e-2);
                    rels.push(rel);
                    num2 += num * num;
                    diff2 += (num - ana[p]) * (num - ana[p]);
                    if num.abs() > 2e-3 && shown < 4 { shown += 1; teeln!("  y[{i},{c}] num {num:+.5} ana {:+.5} rel {rel:.2e}", ana[p]); }
                }
            }
            rels.sort_by(|x, y| x.partial_cmp(y).unwrap());
            let q = |fr: f64| rels[((rels.len() - 1) as f64 * fr) as usize];
            teeln!("gradcheck {:>18} ({:5} elems): rel L2 diff {:.2e}, rel err median {:.2e} p90 {:.2e} max {:.2e}",
                   "y", rels.len(), (diff2 / num2.max(1e-30)).sqrt(), q(0.5), q(0.9), q(1.0));
        }
        teeln!("gradcheck users {:?}", us);
        self.cfg = saved;
    }

    fn compute_states(&mut self, tr: &Dataset, pr: &MaskedDataset, seed: u64) {
        let nu = tr.n_users;
        let mut pdays: Vec<Vec<i16>> = vec![Vec::new(); nu];
        for k in 0..pr.n_ratings {
            pdays[pr.user_idxs[k] as usize].push(pr.dates[k]);
        }
        pdays.par_iter_mut().for_each(|v| { v.sort_unstable(); v.dedup(); });
        self.pstates = self.compute_states_batched(tr, &pdays, seed);
        if self.has_day() { self.dpstates = self.compute_day_states(tr, &pdays); }
        self.pdays = pdays;
    }

    fn swap_avg(&mut self) {
        let a = self.avg.as_mut().unwrap();
        std::mem::swap(&mut self.bu, &mut a.bu); std::mem::swap(&mut self.bi, &mut a.bi);
        std::mem::swap(&mut self.pu, &mut a.pu); std::mem::swap(&mut self.qi, &mut a.qi);
        std::mem::swap(&mut self.ei, &mut a.ei); std::mem::swap(&mut self.er, &mut a.er);
        std::mem::swap(&mut self.y, &mut a.y);
        std::mem::swap(&mut self.w, &mut a.w);
        self.swapped = !self.swapped;
    }

    /// RAW_CURVE diagnostic: RMSE of the live (non-averaged) params on `pr`. Swaps the live params in,
    /// computes states + preds, swaps the average back. Training is unaffected (states are
    /// prediction-only, and the caller recomputes them for the averaged params afterwards).
    /// None while no average exists yet (then live == predicted params).
    fn raw_rmse(&mut self, tr: &Dataset, prm: &MaskedDataset, pr: &Dataset, seed: u64) -> Option<f64> {
        if !self.swapped { return None; }
        self.swap_avg();
        self.compute_states(tr, prm, seed);
        let r = rmse_from_preds(&gen_preds_parallel(&*self, pr), pr);
        self.swap_avg();
        Some(r)
    }

    /// Fold the current params into the running average and swap the average
    /// in, so states/predictions use it; `fit_epoch` swaps back before training.
    fn update_avg(&mut self) {
        self.avg_n += 1;
        match &mut self.avg {
            None => self.avg = Some(Snap { bu: self.bu.clone(), bi: self.bi.clone(), pu: self.pu.clone(),
                qi: self.qi.clone(), ei: self.ei.clone(), er: self.er.clone(), y: self.y.clone(), w: self.w.clone() }),
            Some(a) => {
                let k = if self.cfg.avg_ema > 0.0 { 1.0 - self.cfg.avg_ema } else { 1.0 / self.avg_n as f32 };
                let mix = |a: &mut Vec<f32>, x: &Vec<f32>| a.par_iter_mut().zip(x.par_iter()).for_each(|(a, x)| *a += k * (x - *a));
                mix(&mut a.bu, &self.bu); mix(&mut a.bi, &self.bi); mix(&mut a.pu, &self.pu);
                mix(&mut a.qi, &self.qi); mix(&mut a.ei, &self.ei); mix(&mut a.er, &self.er);
                mix(&mut a.y, &self.y);
                mix(&mut a.w, &self.w);
            }
        }
        self.swap_avg();
    }

    fn state_for(&self, u: usize, day: i32) -> Option<&[f32]> {
        let hd = self.cfg.n_hidden;
        let days = &self.pdays[u];
        let k = days.binary_search(&(day as i16)).ok()?;
        Some(&self.pstates[u][k * hd..(k + 1) * hd])
    }

    fn dstate_for(&self, u: usize, day: i32) -> Option<&[f32]> {
        let hd = self.cfg.n_hid_d;
        let days = &self.pdays[u];
        let k = days.binary_search(&(day as i16)).ok()?;
        Some(&self.dpstates[u][k * hd..(k + 1) * hd])
    }
}

/// Day sequences of every user: training ratings merged with the implicit-only rows of the
/// prediction set (and of qual when that is not the prediction set), as in lab-gru2nsvd1.
fn build_days(tr: &Dataset, pr: &MaskedDataset) -> (Vec<usize>, Vec<DayRec>, Vec<i32>) {
    for t in 1..tr.n_ratings {
        assert!(tr.user_idxs[t] >= tr.user_idxs[t - 1], "'{}' is not user-sorted at {t}", tr.name);
    }
    let mut extra: Vec<(u32, i16, i32)> = (0..pr.n_ratings)
        .map(|k| (pr.user_idxs[k] as u32, pr.dates[k], pr.item_idxs[k])).collect();
    let (qn, qdir) = QUAL.get().expect("QUAL not set").clone();
    let mut implicit = vec![format!("{} ({} rows)", pr.name, pr.n_ratings)];
    if pr.name != qn {
        let q = Dataset::load(&qn, "rtg", &qdir);
        implicit.push(format!("{} ({} rows)", qn, q.n_ratings));
        extra.extend((0..q.n_ratings).map(|k| (q.user_idxs[k] as u32, q.dates[k], q.item_idxs[k])));
    }
    extra.par_sort_unstable();
    let xitems: Vec<i32> = extra.iter().map(|e| e.2).collect();
    let offs = calc_user_offsets(tr);
    let mut uoff = vec![0usize; tr.n_users + 1];
    let mut days: Vec<DayRec> = Vec::new();
    let mut xp = 0usize;
    for u in 0..tr.n_users {
        let (mut t, te) = (offs[u], offs[u + 1]);
        let xe_u = { let mut e = xp; while e < extra.len() && extra[e].0 as usize == u { e += 1; } e };
        while t < te || xp < xe_u {
            let dt = if t < te { tr.dates[t] } else { i16::MAX };
            let dxd = if xp < xe_u { extra[xp].1 } else { i16::MAX };
            let day = dt.min(dxd);
            let ts = t;
            while t < te && tr.dates[t] == day { t += 1; }
            let xs = xp;
            while xp < xe_u && extra[xp].1 == day { xp += 1; }
            days.push(DayRec { day, ts: ts as u32, te: t as u32, xs: xs as u32, xe: xp as u32 });
        }
        assert!(xp == xe_u);
        uoff[u + 1] = days.len();
    }
    assert!(xp == extra.len(), "implicit rows of users beyond n_users");
    let ntr_days = days.iter().filter(|d| d.te > d.ts).count();
    let nusers = (0..tr.n_users).filter(|&u| uoff[u + 1] > uoff[u]).count();
    let maxd = (0..tr.n_users).map(|u| uoff[u + 1] - uoff[u]).max().unwrap_or(0);
    teeln!("  {}days: {} (user, day) steps for {} users ({:.1} per user, max {}), {} with training ratings; implicit-only rows from {}; {:.2} movies per day",
           ptag(), days.len(), nusers, days.len() as f64 / nusers.max(1) as f64, maxd, ntr_days, implicit.join(" + "),
           (tr.n_ratings + xitems.len()) as f64 / days.len().max(1) as f64);
    (uoff, days, xitems)
}

impl Regressor for GruModel {
    type Config = GruConfig;

    fn new(tr: &Dataset, pr: &MaskedDataset, cfg: Self::Config) -> Self {
        for t in 1..tr.n_ratings {
            if tr.user_idxs[t] == tr.user_idxs[t - 1] {
                assert!(tr.dates[t] >= tr.dates[t - 1],
                        "'{}' is not (user, date)-sorted at {t}; use TRAIN_SET=trainx_ut", tr.name);
            }
        }
        assert!(cfg.n_hidden <= MAX_H && cfg.n_hid_d <= MAX_H);
        assert!(cfg.batch > 0, "lab-gru has only the batched path (BATCH > 0)");
        let mut rng = StdRng::seed_from_u64(cfg.seed);
        let (f, hd, d, kc) = (cfg.n_feat, cfg.n_hidden, cfg.n_emb, cfg.n_class);
        let dx = d + 1;
        let lay = WLayout::new(hd, dx, f, kc);
        assert!(lay.wr == lay.wz + hd * dx && lay.wh == lay.wr + hd * dx);
        assert!(lay.ur == lay.uz + hd * hd && lay.uh == lay.ur + hd * hd);
        assert!(lay.br == lay.bz + hd && lay.bh == lay.br + hd);
        let mut randv = |n: usize, s: f32| -> Vec<f32> {
            if s == 0.0 { return vec![0.0; n]; }
            let dist = Normal::<f32>::new(0.0, s).unwrap();
            (0..n).map(|_| dist.sample(&mut rng)).collect()
        };
        let qi = randv(tr.n_items * kc * f, cfg.sigma_i); // q_{i,k}
        let ei = randv(tr.n_items * d, cfg.sigma_e);
        let er = randv(5 * d, cfg.sigma_e);
        let mut w = randv(lay.len, cfg.sigma_w);
        for p in lay.o..lay.o + f * hd { w[p] *= cfg.sigma_o / cfg.sigma_w.max(1e-12); }
        for p in lay.ob..lay.ob + kc * hd { w[p] = 0.0; } // w_{b,k}
        for p in lay.bz..lay.bz + 3 * hd { w[p] = 0.0; }
        let _ = rng.random::<u32>();

        // day part (own RNG, so the rating part is initialised exactly as in lab-gru2)
        let (hdd, ddim) = (cfg.n_hid_d, cfg.n_emb_d);
        let ddx = ddim + 1;
        let dl = DLayout::new(lay.len, hdd, ddx, f, kc);
        let (mut uoff, mut days, mut xitems, mut y) = (vec![0usize; tr.n_users + 1], Vec::new(), Vec::<i32>::new(), Vec::new());
        if hdd > 0 {
            (uoff, days, xitems) = build_days(tr, pr);
            let mut rng = StdRng::seed_from_u64(cfg.seed ^ 0x5EED_DA75_0000_0001);
            let mut randv = |n: usize, s: f32| -> Vec<f32> {
                if s == 0.0 { return vec![0.0; n]; }
                let dist = Normal::<f32>::new(0.0, s).unwrap();
                (0..n).map(|_| dist.sample(&mut rng)).collect()
            };
            y = randv(tr.n_items * ddim, cfg.sigma_y);
            let mut wd = randv(dl.end - dl.wz, cfg.sigma_w);
            let b = dl.wz;
            for p in dl.p..dl.p + f * hdd { wd[p - b] *= cfg.sigma_o / cfg.sigma_w.max(1e-12); }
            for p in dl.vb..dl.vb + kc * hdd { wd[p - b] = 0.0; } // v_{b,k}
            for p in dl.bz..dl.bz + 3 * hdd { wd[p - b] = 0.0; }
            w.extend_from_slice(&wd);
        }
        let wlen = w.len();
        assert_eq!(wlen, if hdd > 0 { dl.end } else { lay.len });
        let mut ck = [0.0f32; NC];
        if kc > 1 {
            // CE (lab-gru2ce): c_k = ln class frequency of the training set, fixed
            assert!(tr.raw_ratings.iter().zip(tr.residuals.iter()).all(|(&r, &y)| r as f32 == y),
                    "CE=1 needs --target rtg (residuals = ratings)");
            let mut cnt = [0u64; NC];
            for &r in tr.raw_ratings.iter() { cnt[rclass(r)] += 1; }
            let tot: u64 = cnt.iter().sum();
            for c in 0..NC { ck[c] = (cnt[c].max(1) as f64 / tot as f64).ln() as f32; }
            teeln!("{}CE: softmax over ratings 1..5, c_k = ln freq = {:?} (fixed); per class q_i, b_i, b_u, w_b, v_b; shared p_u, O, P, both GRUs", ptag(), ck);
        } else {
            ck[0] = calc_gbias(tr);
        }
        Self {
            cfg, dx, ddx, ck,
            bu: vec![0.0; tr.n_users * kc], bi: vec![0.0; tr.n_items * kc],
            pu: vec![0.0; tr.n_users * f], qi, ei, er, y, am: vec![0.0; wlen], av: vec![0.0; wlen], w, lay, dl, wlen,
            epoch_lr: 1.0,
            epoch_lr_w: 1.0,
            uoff: Arc::new(uoff), days: Arc::new(days), xitems: Arc::new(xitems),
            pdays: Vec::new(), pstates: Vec::new(), dpstates: Vec::new(),
            avg: None, avg_n: 0, swapped: false,
        }
    }

    fn n_epochs(&self) -> usize { self.cfg.n_epochs }

    fn predict(&self, u: usize, i: usize, day: i32) -> f32 {
        let s = self.head_at(u, i, day);
        if self.cfg.n_class == 1 { return s[0]; }
        // CE: the expectation Σ_k k p_k
        let p = softmax5(s);
        (0..NC).map(|c| (c + 1) as f32 * p[c]).sum()
    }

    fn n_subscores(&self) -> usize { 3 }

    fn subscore_names(&self) -> Vec<String> {
        ["bias", "mf", "gru"].iter().map(|s| s.to_string()).collect()
    }

    fn predict_subscores(&self, u: usize, i: usize, day: i32) -> ndarray::Array1<f32> {
        let zero = [0.0f32; MAX_H];
        let h = self.state_for(u, day).unwrap_or(&zero[..self.cfg.n_hidden]);
        let g = self.has_day().then(|| self.dstate_for(u, day).unwrap_or(&zero[..self.cfg.n_hid_d]));
        ndarray::Array1::from_vec(self.parts(u, i, h, g).to_vec())
    }

    fn fit_epoch(&mut self, tr: &Dataset, _pr: &MaskedDataset, epoch: usize) {
        let gc: usize = ev("GRADCHECK", 0);
        if gc > 0 { self.grad_check(tr); std::process::exit(0); }
        let cfg = self.cfg;
        if self.swapped { self.swap_avg(); }
        self.epoch_lr = cfg.lr_decay.powi(epoch as i32 - 1);
        self.epoch_lr_w = cfg.w_decay.powi(epoch as i32 - 1);
        // RESET_PU=E: before training epoch E, set the user factors p_u back to their initial 0
        if ev("RESET_PU", 0usize) == epoch {
            self.pu.fill(0.0);
            teeln!("{}epoch {epoch}: p_u reset to 0 (RESET_PU={epoch})", ptag());
        }
        let t0 = std::time::Instant::now();
        if cfg.n_work > 0 { self.fit_epoch_sync(tr, epoch); } else { self.fit_epoch_batched(tr, epoch); }
        let t_train = t0.elapsed().as_secs_f32();
        {
            // Abort on divergence: once any parameter is NaN/inf the run never recovers.
            let nf = |v: &[f32]| v.par_iter().filter(|x| !x.is_finite()).count();
            let (l, dl) = (self.lay, self.dl);
            let parts = [("b_u", nf(&self.bu)), ("b_i", nf(&self.bi)), ("p_u", nf(&self.pu)), ("q_i", nf(&self.qi)),
                         ("e_i", nf(&self.ei)), ("e_r", nf(&self.er)), ("W", nf(&self.w[..l.len])),
                         ("y", nf(&self.y)), ("W_day", nf(&self.w[l.len.min(self.wlen)..dl.end.min(self.wlen)]))];
            if parts.iter().any(|&(_, c)| c > 0) {
                let dm: Vec<f32> = (0..4).map(|k| f32::from_bits(DMAX[ph()][k].load(Ordering::Relaxed) as u32)).collect();
                teeln!("  {}epoch maxima: |e| {} |dh_day| {} |dx_y| {} |dg| {}", ptag(), dm[0], dm[1], dm[2], dm[3]);
                let s: Vec<String> = parts.iter().filter(|&&(_, c)| c > 0).map(|(n, c)| format!("{n} {c}")).collect();
                teeln!("ABORT: non-finite parameters after epoch {epoch} (train {t_train:.1}s): {}", s.join(", "));
                // PAR_PHASES=1: only this phase stops, the other one goes on (see run_per_epoch)
                if ph() > 0 { panic!("{}non-finite parameters", ptag()); }
                if let Some(mut f) = crate::LOG_FILE.lock().unwrap().take() {
                    use std::io::Write;
                    let _ = f.flush();
                }
                std::process::exit(3);
            }
        }
        if cfg.avg_start > 0 && epoch >= cfg.avg_start {
            self.update_avg();
            teeln!("  avg: {} epochs folded in{}", self.avg_n,
                   if cfg.avg_ema > 0.0 { format!(" (ema {})", cfg.avg_ema) } else { String::new() });
        }
        let wn: f32 = self.w.iter().map(|x| x * x).sum::<f32>().sqrt();
        {
            let rowmax = |v: &[f32], w: usize| v.chunks(w.max(1)).map(|r| r.iter().map(|x| x * x).sum::<f32>().sqrt()).fold(0.0f32, f32::max);
            let (f, hd, d) = (cfg.n_feat, cfg.n_hidden, cfg.n_emb);
            let nrm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
            let on = nrm(&self.w[self.lay.o..self.lay.o + f * hd]);
            let dayd = if self.has_day() {
                let dl = self.dl;
                let dm: Vec<f32> = (0..4).map(|k| f32::from_bits(DMAX[ph()][k].swap(0, Ordering::Relaxed) as u32)).collect();
                format!(" max|y| {:.3} |P| {:.3} |v_b| {:.3} |W_day gru| {:.3}; max |e| {:.3} |dh_day| {:.3} |dx_y| {:.3} |dg| {:.3}", rowmax(&self.y, cfg.n_emb_d),
                        nrm(&self.w[dl.p..dl.vb]), nrm(&self.w[dl.vb..dl.end]), nrm(&self.w[dl.wz..dl.p]), dm[0], dm[1], dm[2], dm[3])
            } else { String::new() };
            teeln!("  {}diag: max|q_i| {:.3} max|e_i| {:.3} max|p_u| {:.3} max|e_r| {:.3} |O| {:.3} max|b_i| {:.3} max|b_u| {:.3}{dayd}", ptag(),
                rowmax(&self.qi, f), rowmax(&self.ei, d), rowmax(&self.pu, f), rowmax(&self.er, d), on,
                self.bi.iter().fold(0.0f32, |a, x| a.max(x.abs())), self.bu.iter().fold(0.0f32, |a, x| a.max(x.abs())));
        }
        if cfg.n_class > 1 {
            // lab-gru2ce's train-CE line
            let (cs, cn) = (CE_SUM[ph()].swap(0, Ordering::Relaxed), CE_CNT[ph()].swap(0, Ordering::Relaxed));
            let l = self.lay;
            let wbn: f32 = self.w[l.ob..l.len].iter().map(|x| x * x).sum::<f32>().sqrt();
            teeln!("  {}epoch {epoch}: train CE {:.5} (running mean over {} training rows, during the epoch), |w_bk| {:.3}", ptag(),
                   cs as f64 / 1e6 / cn.max(1) as f64, cn, wbn);
        }
        let cnt = GN_CNT[ph()].swap(0, Ordering::Relaxed).max(1);
        let gmean = GN_SUM[ph()].swap(0, Ordering::Relaxed) as f64 / 1000.0 / cnt as f64;
        let clipped = GN_CLIPPED[ph()].swap(0, Ordering::Relaxed) as f64 / cnt as f64;
        let bad = GN_BAD[ph()].swap(0, Ordering::Relaxed);
        let (rv, rt) = (ROWS_VALID[ph()].swap(0, Ordering::Relaxed), ROWS_TOTAL[ph()].swap(0, Ordering::Relaxed));
        let util = if rt > 0 { format!(", lane util {:.1}%", 100.0 * rv as f64 / rt as f64) } else { String::new() };

        // the states are computed by the runner, when it needs predictions
        teeln!("  {}epoch {epoch}: train {t_train:.1}s, lr x{:.3}, |W| {:.3}, mean |dW| {:.3}, clipped {:.1}%, nonfinite {}{util}", ptag(),
               self.epoch_lr, wn, gmean, 100.0 * clipped, bad);
    }
}

/// y[lo..hi] of the base and of every worker copy := base + Σ_k (copy_k - base), summed in worker order.
/// `div[k]` = k^MERGE_POW for k = 0..=workers; empty = plain sum in the original order.
fn merge_span(base: &mut [f32], ws: &mut [&mut Vec<f32>], lo: usize, hi: usize, div: &[f32]) {
    for p in lo..hi {
        let b = base[p];
        let s = if !div.is_empty() {
            let (mut d, mut k) = (0.0f32, 0u32);
            for w in ws.iter() {
                let dw = w[p] - b;
                if dw != 0.0 { d += dw; k += 1; }
            }
            if k > 0 { b + d / div[k as usize] } else { b }
        } else {
            // the original summation order (bit-identical to the earlier sum runs)
            let mut s = b;
            for w in ws.iter() { s += w[p] - b; }
            s
        };
        base[p] = s;
        for w in ws.iter_mut() { w[p] = s; }
    }
}


/// The config from the knobs; `day` = false drops the day GRU (NHID_D is then ignored).
pub fn config(args: &LabArgs, day: bool) -> GruConfig {
    DAY_SORT.store(ev("DAY_SORT", 0) == 1, Ordering::Relaxed);
    let n_hidden: usize = ev("NHID", 10);
    let n_emb: usize = ev("NEMB", 10);
    let n_hid_d = if day { ev("NHID_D", n_hidden) } else { 0 };
    assert!(!day || n_hid_d > 0, "grud needs NHID_D > 0 (use the gru subcommand for no day part)");
    let ce = ev("CE", 0usize) == 1;
    assert!(!ce || !subscores(), "SUBSCORES=1 is for the squared model only: with CE=1 the logits do not add up to the column (use CLASS_COLS=1)");
    assert!(ce || !class_cols(), "CLASS_COLS=1 needs CE=1");
    GruConfig {
        n_feat: ev("NFEAT", 10),
        n_hidden,
        n_emb,
        n_hid_d,
        n_emb_d: ev("NEMB_D", n_emb),
        day_bptt: ev("DAY_BPTT", 64),
        n_epochs: ev("EPOCHS", if args.sampled() { 2 } else { 20 }),
        chunk: ev("CHUNK", 64),
        batch: ev("BATCH", 32),
        bsort: ev("BSORT", 1) == 1,
        seed: ev("SEED", 64),
        lr_u: ev("LR_U", 0.003), lr_i: ev("LR_I", 0.0072),
        lr_ub: ev("LR_UB", 0.006), lr_ib: ev("LR_IB", 0.0072),
        reg_u: ev("REG_U", 0.04), reg_i: ev("REG_I", 0.007),
        lr_e: ev("LR_E", 0.002), reg_e: ev("REG_E", 0.01),
        lr_y: ev("LR_Y", 0.002), reg_y: ev("REG_Y", 0.01),
        lr_w: ev("LR_W", 0.0005), reg_w: ev("REG_W", 1e-4),
        lr_decay: ev("LR_DECAY", 0.95),
        w_decay: ev("W_DECAY", ev("LR_DECAY", 0.95)),
        clip: ev("CLIP", 5.0),
        clip_norm: ev("CLIP_NORM", 0.0),
        adam: ev("OPT_ADAM", 0) == 1,
        err_clip: ev("ERR_CLIP", 0.0),
        maxnorm: ev("MAXNORM", 0.0),
        sigma_i: ev("SIGMA_I", 0.005), sigma_e: ev("SIGMA_E", 0.1),
        sigma_w: ev("SIGMA_W", 0.1), sigma_o: ev("SIGMA_O", 0.01), sigma_y: ev("SIGMA_Y", 0.1),
        avg_start: ev("AVG_START", 0), avg_ema: ev("AVG_EMA", 0.0),
        bclip_scale: ev("BCLIP_SCALE", 0.0),
        n_work: if ev("HOGWILD", 0) == 1 { 0 } else { ev("NWORK", 4usize).max(1) },
        n_sub: ev("NSUB", 4),
        merge_pow: if has_knob("MERGE_POW") { ev("MERGE_POW", 0.0f32) } else {
            match ev("MERGE", String::from("sum")).as_str() {
                "sum" => 0.0, "mean" => 1.0, "sqrt" => 0.5, m => panic!("MERGE={m}: sum, sqrt or mean (or MERGE_POW=a)"),
            }
        },
        n_class: if ce { NC } else { 1 },
    }
}

/// Run `f` in a pool of `nth` threads tagged with `phase` (log prefixes and diagnostic counters).
fn in_pool<R: Send>(phase: usize, nth: usize, f: impl FnOnce() -> R + Send) -> R {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(nth)
        .start_handler(move |_| PHASE.with(|c| c.set(phase))).build().unwrap();
    pool.install(f)
}

fn flush_log() {
    if let Some(mut f) = crate::LOG_FILE.lock().unwrap().take() {
        use std::io::Write;
        let _ = f.flush();
    }
}

/// What the shared phase drivers (`run_model`, phase1, phase2) need from a sequence model: the GRU
/// here and the transformer of src/tfm.rs.
pub(crate) trait SeqModel: Regressor + Sync + Sized where Self::Config: Send + Sync {
    /// Log lines after the config dump (training scheme, ...).
    fn log_scheme(cfg: &Self::Config);
    /// K head outputs (1 = squared, NC = CE).
    fn n_class(cfg: &Self::Config) -> usize;
    fn with_epochs(cfg: Self::Config, n: usize) -> Self::Config;
    fn epochs_of(cfg: &Self::Config) -> usize;
    fn seed(cfg: &Self::Config) -> u64;
    /// The prediction states of `pr`'s rows (after training, before predicting).
    fn compute_states(&mut self, tr: &Dataset, pr: &MaskedDataset, seed: u64);
    /// RAW_CURVE: RMSE of the live (non-averaged) params; None while no average exists.
    fn raw_rmse(&mut self, tr: &Dataset, prm: &MaskedDataset, pr: &Dataset, seed: u64) -> Option<f64>;
    /// CLASS_COLS=1 (CE): P(r=1)..P(r=4) per row as 1 + 4 p_k.
    fn class_cols(&self, ds: &Dataset) -> Vec<ndarray::Array1<f32>>;
}

impl SeqModel for GruModel {
    fn log_scheme(cfg: &GruConfig) {
        teeln!("training: {}", if cfg.n_work > 0 {
            format!("sync, {} workers, merge {} (deterministic)", cfg.n_work, match cfg.merge_pow { p if p == 0.0 => "sum".to_string(), p if p == 1.0 => "mean".to_string(), p => format!("sum / k^{p}") })
        } else { "hogwild (HOGWILD=1; not reproducible with more than one thread)".to_string() });
        teeln!("same-day order: {}", if DAY_SORT.load(Ordering::Relaxed) { "movie id (DAY_SORT=1)" } else { "shuffled" });
    }
    fn n_class(cfg: &GruConfig) -> usize { cfg.n_class }
    fn with_epochs(mut cfg: GruConfig, n: usize) -> GruConfig { cfg.n_epochs = n; cfg }
    fn epochs_of(cfg: &GruConfig) -> usize { cfg.n_epochs }
    fn seed(cfg: &GruConfig) -> u64 { cfg.seed }
    fn compute_states(&mut self, tr: &Dataset, pr: &MaskedDataset, seed: u64) { GruModel::compute_states(self, tr, pr, seed) }
    fn raw_rmse(&mut self, tr: &Dataset, prm: &MaskedDataset, pr: &Dataset, seed: u64) -> Option<f64> { GruModel::raw_rmse(self, tr, prm, pr, seed) }
    fn class_cols(&self, ds: &Dataset) -> Vec<ndarray::Array1<f32>> { GruModel::class_cols(self, ds) }
}

/// Both phases (phase 2 with --final); `prog` names the caller in the log (e.g. "fit gru").
pub fn run(cfg: GruConfig, args: &LabArgs, split: Split, prog: &str) {
    run_model::<GruModel>(cfg, args, split, prog);
}

/// Both phases of model M (phase 2 with --final).
pub(crate) fn run_model<M: SeqModel>(cfg: M::Config, args: &LabArgs, split: Split, prog: &str) where M::Config: Send + Sync {
    let _ = QUAL.set((split.fulltrain_pr.to_string(), split.preds_dir.to_string()));
    let dir = split.preds_dir;
    *crate::LOG_FILE.lock().unwrap() = Some(std::io::BufWriter::new(
        std::fs::File::create(format!("{dir}/{}.out", args.name)).unwrap()));
    teeln!("[{}] {prog}", args.name);
    teeln!("target = {:?}", args.target);
    if let Some(p) = PRESET.get() {
        let s: Vec<String> = p.iter().map(|(k, v)| format!("{k}={v}")).collect();
        teeln!("preset: {}", s.join(" "));
    }
    teeln!("{cfg:?}");
    M::log_scheme(&cfg);
    if M::n_class(&cfg) > 1 {
        assert!(args.target == "rtg", "CE=1 needs --target rtg");
        teeln!("output: CE head over ratings 1..5 (CE=1), column = Σ_k k p_k{}", if class_cols() { ", CLASS_COLS=1: also <name>-p1..p4" } else { "" });
    }
    // a smoke run trains EPOCHS (default 2), unless MIN_EPOCHS asks for the probe-based stop
    let fixed = has_knob("EPOCHS") || (args.sampled() && !has_knob("MIN_EPOCHS"));
    let (min_ep, max_ep): (usize, usize) =
        if fixed { let n = M::epochs_of(&cfg); (n, n) } else { (ev("MIN_EPOCHS", 20), ev("MAX_EPOCHS", 100)) };
    let patience: usize = ev("PATIENCE", 4);
    if fixed {
        teeln!("epochs: {max_ep} (fixed)");
    } else {
        teeln!("epochs: from {} (min {min_ep}, max {max_ep}, patience {patience}); {} trains as many", split.pr, split.fulltrain_tr);
    }
    let par = args.final_run && ev("PAR_PHASES", 0) == 1;
    assert!(!par || fixed, "PAR_PHASES=1 needs EPOCHS: with the probe-based stop phase 2 needs phase 1's epoch count");
    // QUAL_ONLY=1 (with --final and EPOCHS): only the fulltrain -> qual phase; the probe column of an earlier
    // phase-1 run with the same settings stays as it is (the phases are independent at a fixed epoch count).
    let qual_only = ev("QUAL_ONLY", 0usize) == 1;
    assert!(!qual_only || (args.final_run && fixed), "QUAL_ONLY=1 needs --final and EPOCHS");
    let (target, name) = (args.target.as_str(), args.name.as_str());
    if qual_only {
        teeln!("{} => {}: skipped (QUAL_ONLY=1)", split.tr, split.pr);
        phase2::<M>(cfg, target, name, split, max_ep);
    } else if par {
        let nth = rayon::current_num_threads();
        teeln!("both phases in parallel (PAR_PHASES=1), {nth} threads each");
        let ok = std::thread::scope(|s| {
            let h1 = s.spawn(|| in_pool(1, nth, || phase1::<M>(cfg, target, name, split, fixed, min_ep, max_ep, patience)));
            let h2 = s.spawn(|| in_pool(2, nth, || phase2::<M>(cfg, target, name, split, max_ep)));
            let (a, b) = (h1.join(), h2.join());
            a.is_ok() && b.is_ok()
        });
        if !ok { teeln!("FAILED (see above)"); flush_log(); std::process::exit(3); }
    } else {
        let n = phase1::<M>(cfg, target, name, split, fixed, min_ep, max_ep, patience);
        if args.final_run {
            phase2::<M>(cfg, target, name, split, n);
        } else {
            teeln!("{} => {}: skipped (no --final)", split.fulltrain_tr, split.fulltrain_pr);
        }
    }
    teeln!();
    flush_log();
}

/// split.tr -> split.pr; returns the number of epochs of the column written.
#[allow(clippy::too_many_arguments)]
fn phase1<M: SeqModel>(cfg: M::Config, target: &str, name: &str, split: Split, fixed: bool,
          min_ep: usize, max_ep: usize, patience: usize) -> usize where M::Config: Send + Sync {
    let dir = split.preds_dir;
    teeln!("{}{} => {}", ptag(), split.tr, split.pr);
    let tr = Dataset::load(split.tr, target, dir);
    let pr = Dataset::load(split.pr, target, dir);
    let prm = MaskedDataset::from(&pr);
    let mut model = M::new(&tr, &prm, M::with_epochs(cfg, max_ep));
    let seed = M::seed(&cfg);
    let eval_every: usize = if fixed { ev("EVAL_EVERY", 1usize).max(1) } else { 1 };
    let (mut best, mut best_ep) = (f64::INFINITY, 0usize);
    let (mut keep, mut keep_r, mut keep_ep) = (None, f64::NAN, 0usize);
    let (mut keep_sub, mut keep_cls) = (None, None);
    let raw = ev("RAW_CURVE", 0usize) == 1;
    for epoch in 1..=max_ep {
        model.fit_epoch(&tr, &prm, epoch);
        if raw {
            if let Some(r) = model.raw_rmse(&tr, &prm, &pr, seed ^ 0xABCD) {
                teeln!("{}Epoch {epoch:02} | {} RMSE {r:.5} raw (no averaging; diagnostic only)", ptag(), split.pr);
            }
        }
        if epoch % eval_every != 0 && epoch != max_ep { continue; }
        let t = std::time::Instant::now();
        model.compute_states(&tr, &prm, seed ^ 0xABCD);
        let p = gen_preds_parallel(&model, &pr);
        let r = rmse_from_preds(&p, &pr);
        teeln!("{}Epoch {epoch:02} | {} RMSE {r:.5} (states + preds {:.1}s)", ptag(), split.pr, t.elapsed().as_secs_f32());
        if save_epochs() { save_epoch(dir, name, split.pr, epoch, &p); }
        if r < best { best = r; best_ep = epoch; }
        // fixed: the last epoch's column; otherwise the best one so far
        if fixed || best_ep == epoch {
            if subscores() { keep_sub = Some(crate::calc_subscores(&model, &pr)); }
            if class_cols() { keep_cls = Some(model.class_cols(&pr)); }
            keep = Some(p); keep_r = r; keep_ep = epoch;
        }
        if !fixed && epoch >= min_ep && epoch - best_ep >= patience {
            teeln!("  {}stop: best {} RMSE {best:.5} at epoch {best_ep}, none better in the last {patience} epochs", ptag(), split.pr);
            break;
        }
    }
    ndarray_npy::write_npy(format!("{dir}/{name}.{}.npy", split.pr), &keep.unwrap()).unwrap();
    if let Some(sub) = keep_sub { write_subscores(&model, &sub, dir, name, split.pr); }
    if let Some(c) = keep_cls { write_class_cols(&c, dir, name, split.pr); }
    teeln!("{}{} RMSE {keep_r:.5} (epoch {keep_ep})", ptag(), split.pr);
    keep_ep
}

/// SUBSCORES=1: also write the column's three parts, `<name>-{bias,mf,gru}.<ds>.npy` (output only).
pub(crate) fn subscores() -> bool { ev("SUBSCORES", 0usize) == 1 }

fn write_subscores<M: Regressor>(model: &M, sub: &ndarray::Array2<f32>, dir: &str, name: &str, ds: &str) {
    for (j, part) in model.subscore_names().iter().enumerate() {
        ndarray_npy::write_npy(format!("{dir}/{name}-{part}.{ds}.npy"), &sub.column(j).to_owned()).unwrap();
    }
}

/// CLASS_COLS=1 (CE only): also write the column's P(r=1)..P(r=4) as `<name>-p1..p4.<ds>.npy`, 1 + 4 p_k.
pub(crate) fn class_cols() -> bool { ev("CLASS_COLS", 0usize) == 1 }

fn write_class_cols(cols: &[ndarray::Array1<f32>], dir: &str, name: &str, ds: &str) {
    for (k, col) in cols.iter().enumerate() {
        ndarray_npy::write_npy(format!("{dir}/{name}-p{}.{ds}.npy", k + 1), col).unwrap();
    }
}

/// SAVE_EPOCHS=1: keep every evaluated epoch's predictions (output only, see the header).
fn save_epochs() -> bool { ev("SAVE_EPOCHS", 0usize) == 1 }

fn save_epoch<T: ndarray_npy::WritableElement>(dir: &str, name: &str, ds: &str, epoch: usize, p: &ndarray::Array1<T>) {
    let d = format!("{dir}/{name}_epochs");
    std::fs::create_dir_all(&d).unwrap();
    ndarray_npy::write_npy(format!("{d}/e{epoch:02}.{ds}.npy"), p).unwrap();
}

/// split.fulltrain_tr -> split.fulltrain_pr for exactly `n` epochs.
fn phase2<M: SeqModel>(cfg: M::Config, target: &str, name: &str, split: Split, n: usize) where M::Config: Send + Sync {
    let dir = split.preds_dir;
    teeln!("{}{} => {} ({n} epochs)", ptag(), split.fulltrain_tr, split.fulltrain_pr);
    let tr = Dataset::load(split.fulltrain_tr, target, dir);
    let pr = Dataset::load(split.fulltrain_pr, target, dir);
    let prm = MaskedDataset::from(&pr);
    let mut model = M::new(&tr, &prm, M::with_epochs(cfg, n));
    let seed = M::seed(&cfg);
    let curve = ev("QUIZ_CURVE", 0usize) == 1;
    for epoch in 1..=n {
        model.fit_epoch(&tr, &prm, epoch);
        if curve && ev("RAW_CURVE", 0usize) == 1 {
            if let Some(r) = model.raw_rmse(&tr, &prm, &pr, seed ^ 0xABCD) {
                teeln!("{}Epoch {epoch:02} | quiz RMSE {r:.5} raw (no averaging; diagnostic only)", ptag());
            }
        }
        if (curve || save_epochs()) && epoch < n {
            let t = std::time::Instant::now();
            model.compute_states(&tr, &prm, seed ^ 0xABCD);
            let p = gen_preds_parallel(&model, &pr);
            if curve {
                let r = rmse_from_preds(&p, &pr);
                teeln!("{}Epoch {epoch:02} | quiz RMSE {r:.5} (diagnostic only; states + preds {:.1}s)", ptag(), t.elapsed().as_secs_f32());
            }
            if save_epochs() { save_epoch(dir, name, split.fulltrain_pr, epoch, &p); }
        }
    }
    model.compute_states(&tr, &prm, seed ^ 0xABCD);
    let p = gen_preds_parallel(&model, &pr);
    if save_epochs() { save_epoch(dir, name, split.fulltrain_pr, n, &p); }
    if curve {
        teeln!("{}Epoch {n:02} | quiz RMSE {:.5} (diagnostic only)", ptag(), rmse_from_preds(&p, &pr));
    }
    ndarray_npy::write_npy(format!("{dir}/{name}.{}.npy", split.fulltrain_pr), &p).unwrap();
    if subscores() { write_subscores(&model, &crate::calc_subscores(&model, &pr), dir, name, split.fulltrain_pr); }
    if class_cols() { write_class_cols(&model.class_cols(&pr), dir, name, split.fulltrain_pr); }
    teeln!("{}{} column written ({n} epochs)", ptag(), split.fulltrain_pr);
}
