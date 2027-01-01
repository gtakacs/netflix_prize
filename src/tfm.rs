// Transformer sequence model (lab, split_3; 2026-12-18): the GRU model of src/gru.rs with the rating
// GRU replaced by one target-aware attention block over the user's rating history. The whole history
// is modelled at once (teacher forcing, causal window) instead of step by step. `fit tfm` runs it.
//
//   r̂(u, i, d) = μ + b_u + b_i + w_b · z + q_i · (p_u + O z)
//   z = LN2(y + FFN(y)),   y = LN1(x_q + W_o MHA(x_q; x_{k}, k ∈ ctx) + b_o),   x_q = e_i + T φ(d)
//   x_k = e_{i_k} + e_rtg[r_k] + T φ(d_k)                                (one token per training rating)
//
// Tokens. Every training rating k of the user is a token x_k (dim D): the item embedding e_{i_k}, the
// rating embedding e_rtg[r_k] and the projected time features T φ(d_k) (T [D, 17], learned). The query
// of a target row (u, i, d) is x_q = e_i + T φ(d): the same item embedding table (no rating, of course).
// Time features φ(day) (17): sin/cos(2π day / P) for the absolute day (days since 1999-11-11) at
// P = 7, 30.44, 365.25, 2000; sin/cos(2π Δ / P) for Δ = days since the user's first training rating at
// P = 30, 180, 730, 3000; and ln(1 + Δ) / 8. (Δ is clamped at 0.)
//
// Causality (as h_{t-1} of the GRU). The user's training ratings in date order, same-day ones
// shuffled per epoch (DAY_SORT=1: by movie id), exactly gru.rs's order. A training rating at position
// j sees the tokens before it in that order (the last W of them); a prediction row of day d sees the
// training tokens dated <= d (the last W of them, same-day order from a fixed seed as gru.rs's state
// pass). Every target also sees a learned null slot (key kn, value vn per head, own bias), so the
// softmax is defined for an empty history (z is then a function of x_q and the null value).
//
// LAYERS=N (default 1): N - 1 stacked causal self-attention layers over the tokens before the
// cross-attention block (post-LN like it), x^(l+1) = SelfLayer_l(x^(l)), x^(0) = x: token k attends to
// itself and the W tokens before it in the user's order (+ the layer's null slot), relative-time bias
// rb_l[h, bucket(d_k - d_k')] (own table per layer), W_o + residual + LN_a, FFN + residual + LN_b; the
// cross-attention then uses K = W_k x^(N-1), V = W_v x^(N-1). x^(l)_k is a function of tokens k-lW..k
// only, so it is the same in every block, for training targets and prediction rows alike; a block
// therefore loads N W tokens before its first target (the W the targets see, and W lookback per self
// layer; layer l computes the rows the layers above it can reach), the lookback-only ones are never
// keys of the cross-attention. Cost: each self layer is about one cross-attention's work on (block +
// up to N W) rows, and the state pass recomputes the lookback per prediction block, so time and the
// per-block scratch grow with N (and W). Own parameters per layer at the end of the dense vector
// (Adam, after the previous layer's), init as the block's from an own RNG stream per layer, so a model
// with fewer layers starts the same.
//
// NO_O=1 (default 0; needs NFEAT == D): the head without O, r̂ = μ + b_u + b_i + w_b · z + q_i · (p_u + z)
// (CE: q_{i,k} · (p_u + z) per class); dL/dz = Σ_k e_k (w_{b,k} + q_{i,k}); O is not allocated, and LN2's
// γ starts at SIGMA_O sqrt D (the scale of O z at init; with γ = 1 the unit-variance z diverged). SUBSCORES:
// mf = q_i · p_u, tfm = w_b · z + q_i · z (the parts still sum to the column).
//
// NO_PU=1 / NO_BU=1 (default 0): the user is defined by its rating
// sequence only. NO_PU drops p_u (r̂ = μ + b_u + b_i + w_b · z + q_i · O z, NO_O: q_i · z; CE per class),
// NO_BU drops b_{u,k}. Not allocated, updated, merged or averaged; both start at 0 otherwise, with no
// RNG draw, so every other parameter starts exactly as without the knobs. SUBSCORES keeps its three
// parts: mf is 0 with NO_PU, bias has no b_u with NO_BU (they still sum to the column).
//
// Attention. NHEAD heads of size D/NHEAD: Q = W_q x_q + b_q, K = W_k x_k, V = W_v x_k,
//   s_{h,k} = Q_h · K_{h,k} / sqrt(D/NHEAD) + rb[h, bucket(d - d_k)],   α = softmax over {null, ctx}
// with a learned per-head relative-time bias (T5/ALiBi-like): bucket(0) = 0, bucket(g) =
// min(NB - 1, 1 + floor(2 log2 g)) (NBUCKET = NB = 24 covers 0..2242 days); the null slot has its own
// per-head bias rb[h, NB]. Then W_o, residual + LayerNorm, FFN = W_2 relu(W_1 y + b_1) + b_2 (FFN units),
// residual + LayerNorm -> z (dim D). z takes the place of h_{t-1} in gru.rs's head (w_b·z, O z); the
// head is the same (K = 1 squared error, CE=1 the 5-class softmax with per-class q_{i,k}, b_{i,k},
// b_{u,k}, w_{b,k}; c_k fixed; same SUBSCORES / CLASS_COLS). z depends on the target item, so the
// history correction is target-aware (unlike h_{t-1}). No day-level NSVD1 GRU part (= NHID_D=0):
// it lives inside GruModel's state and could not be reused cleanly.
//
// Parameters and optimiser. Dense (Adam, β = 0.9/0.999, eps 1e-8, bias-corrected, linear warmup over
// WARMUP steps, lr LR_T x T_DECAY^(epoch-1), AdamW decay REG_T, global-norm clip CLIP_T, on the mean
// gradient of the round): e_rtg (all rows touch it every round, so it is dense here), T, W_q b_q W_k
// W_v kn vn W_o b_o, both LNs, the FFN, rb, and the head's O [F, D] and w_{b,k}. Sparse (SGD as in
// gru.rs, lrs x LR_DECAY^(epoch-1)): q_{i,k}, b_{i,k} per target row; e_i from every token and query
// occurrence (REG_E on the query occurrence only, i.e. once per rating and epoch); p_u, b_u once per
// (user, block). Init: e_i, e_rtg N(0, SIGMA_E), q N(0, SIGMA_I), O N(0, SIGMA_O), T N(0, 0.02),
// W_q,k,v,o N(0, 1/sqrt D), W_1 N(0, sqrt(2/D)), W_2 N(0, 0.5/sqrt FFN), LN γ = 1, everything else 0.
//
// Training. Per user, the targets are processed in blocks of up to BLOCK positions (the block's
// tokens: the W before it and its own), all in parallel (GEMMs for the projections and the FFN, a
// banded loop for the attention). Deterministic data parallelism: NWORK (default 16) logical workers,
// worker k takes the k-th NWORK-th of the epoch's shuffled users; each round every worker processes
// >= BATCH target rows (whole blocks) on its own copy of the item rows (q, b_i, e_i) with the dense
// weights fixed, and writes its users' p_u, b_u in place (users are disjoint). After the round the
// workers' dense gradients are summed in worker order and one Adam step is taken; the item rows any
// worker touched are merged as in gru.rs's SYNC path (base + Σ_k (copy_k - base), or with MERGE=sqrt /
// mean / MERGE_POW=a divided by k^a). The result is a function of (seed, NWORK) only, for any
// RAYON_NUM_THREADS. The prediction pass (states) is per user and deterministic too.
//
// SAVE_TRAIN=1 (needs EPOCHS; output only): after each phase's last epoch, with the final (averaged)
// params, also <name>.<train set>.npy (train_3 / fulltrain, row order, rating scale, as fit2!'s
// save_train: the chains' "w*<name>" residual target) and <name>.ifeat.<train set>.npy = q_i [I, K·F]
// (knnf's factors). Each training rating is predicted causally, as a training target: the last W
// ratings before it in the user's order, same-day order from the prediction pass's fixed seed.
//
//   env RAYON_NUM_THREADS=16 D=32 NHEAD=4 W=64 EPOCHS=3 ./target/release/fit tfm lab-tfm-d32w64 -p pipeline-3.toml
//   GRADCHECK=1 ./target/release/fit tfm lab-tfm-gc --smoke -p pipeline-3.toml       (CE=1 for the CE head)
//   (finite differences of the training loss vs the analytic gradient of every dense block, and of
//    e_i from an SGD step; the analytic pass uses blocks of 16, the loss blocks of 1000, so the
//    block/window bookkeeping is checked too)
//
// Knobs: NFEAT (100) D (32) NHEAD (4) W (64) FFN (2D) NBUCKET (24) BLOCK (256) BATCH (512 rows per
// worker per round) NWORK (16) EPOCHS (20; smoke 2; without EPOCHS the probe-based stop of gru.rs)
// SEED (64) LR_T (1e-3) WARMUP (1000) T_DECAY (LR_DECAY) REG_T (0) CLIP_T (0 = off) LR_U LR_I LR_UB
// LR_IB REG_U REG_I LR_E REG_E LR_DECAY ERR_CLIP SIGMA_I SIGMA_E SIGMA_O (gru.rs's defaults) AVG_START
// AVG_EMA MERGE MERGE_POW CE SUBSCORES CLASS_COLS DAY_SORT PAR_PHASES EVAL_EVERY RAW_CURVE QUIZ_CURVE
// SAVE_EPOCHS (all as in gru.rs) SAVE_TRAIN (0) LAYERS (1) NO_O (0) NO_PU (0) NO_BU (0).

use crate::gru::{self, NC, SeqModel, axpy, ce_loss, dot, ev, gemm, has_knob, ptag, rclass, softmax5, user_order, user_rng};
use crate::{Dataset, MaskedDataset, Regressor, Split, calc_gbias, calc_user_offsets, get_users, lab::LabArgs, rmse_from_preds, gen_preds_parallel};
use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, Normal};
use rayon::prelude::*;

const NONE: usize = usize::MAX;
/// Time features per token / query.
const NT: usize = 17;
/// Days covered by the φ and bucket tables (the data has 0..2242).
const NDAY: usize = 4096;
const PER_A: [f32; 4] = [7.0, 30.4375, 365.25, 2000.0];
const PER_R: [f32; 4] = [30.0, 180.0, 730.0, 3000.0];

#[derive(Clone, Copy, Debug)]
pub struct TfmConfig {
    n_feat: usize,   // F: MF factors
    d: usize,        // D: token / state dim
    n_head: usize,
    win: usize,      // W: context tokens per target
    ffn: usize,      // FFN hidden units
    n_bucket: usize, // relative-time buckets
    block: usize,    // targets per block
    batch: usize,    // target rows per worker per round
    n_work: usize,
    n_epochs: usize,
    seed: u64,
    lr_u: f32, lr_i: f32, lr_ub: f32, lr_ib: f32,
    reg_u: f32, reg_i: f32,
    lr_e: f32, reg_e: f32,
    lr_decay: f32,
    lr_t: f32, warmup: usize, t_decay: f32, wd_t: f32, clip_t: f32,
    err_clip: f32,
    sigma_i: f32, sigma_e: f32, sigma_o: f32,
    avg_start: usize, avg_ema: f32,
    merge_pow: f32,
    n_class: usize,
    layers: usize,   // LAYERS: N >= 2 = N - 1 stacked causal self-attention layers over the tokens first
    no_o: bool,      // NO_O=1: the head uses z itself (NFEAT == D) instead of O z
    no_pu: bool,     // NO_PU=1: no user factor p_u
    no_bu: bool,     // NO_BU=1: no user bias b_{u,k}
}

/// Offsets of the dense blocks inside `TfmModel::w`. Matrices are [out, in] row-major.
#[derive(Clone, Copy, Debug)]
struct TLayout {
    er: usize, tp: usize,                 // e_rtg [5, D], T [D, NT]
    wq: usize, bq: usize, wk: usize, wv: usize, kn: usize, vn: usize, wo: usize, bo: usize,
    g1: usize, c1: usize,                 // LN1 γ, β
    w1: usize, b1: usize, w2: usize, b2: usize,
    g2: usize, c2: usize,                 // LN2 γ, β
    rb: usize,                            // [NHEAD, NB + 1]
    o: usize, ob: usize,                  // O [F, D] (empty with NO_O=1), w_{b,k} [K, D]
    len: usize,
}

impl TLayout {
    fn new(d: usize, ff: usize, nh: usize, nb: usize, f: usize, kc: usize, no_o: bool) -> Self {
        let mut p = 0;
        let mut take = |n: usize| { let s = p; p += n; s };
        let er = take(5 * d); let tp = take(d * NT);
        let wq = take(d * d); let bq = take(d); let wk = take(d * d); let wv = take(d * d);
        let kn = take(d); let vn = take(d); let wo = take(d * d); let bo = take(d);
        let g1 = take(d); let c1 = take(d);
        let w1 = take(ff * d); let b1 = take(ff); let w2 = take(d * ff); let b2 = take(d);
        let g2 = take(d); let c2 = take(d);
        let rb = take(nh * (nb + 1));
        let o = take(if no_o { 0 } else { f * d }); let ob = take(kc * d);
        Self { er, tp, wq, bq, wk, wv, kn, vn, wo, bo, g1, c1, w1, b1, w2, b2, g2, c2, rb, o, ob, len: p }
    }
}

/// LAYERS=2: offsets of the token self-attention layer, after TLayout's blocks (same shapes: W_q b_q
/// W_k W_v kn vn W_o b_o, LN_a, FFN, LN_b, rb [NHEAD, NB + 1]).
#[derive(Clone, Copy, Debug, Default)]
struct SLayout {
    wq: usize, bq: usize, wk: usize, wv: usize, kn: usize, vn: usize, wo: usize, bo: usize,
    g1: usize, c1: usize, w1: usize, b1: usize, w2: usize, b2: usize, g2: usize, c2: usize,
    rb: usize, end: usize,
}

impl SLayout {
    fn new(base: usize, d: usize, ff: usize, nh: usize, nb: usize) -> Self {
        let mut p = base;
        let mut take = |n: usize| { let s = p; p += n; s };
        let wq = take(d * d); let bq = take(d); let wk = take(d * d); let wv = take(d * d);
        let kn = take(d); let vn = take(d); let wo = take(d * d); let bo = take(d);
        let g1 = take(d); let c1 = take(d);
        let w1 = take(ff * d); let b1 = take(ff); let w2 = take(d * ff); let b2 = take(d);
        let g2 = take(d); let c2 = take(d);
        let rb = take(nh * (nb + 1));
        Self { wq, bq, wk, wv, kn, vn, wo, bo, g1, c1, w1, b1, w2, b2, g2, c2, rb, end: p }
    }
}

/// The fixed part: config, layout, tables, c_k.
struct Net {
    cfg: TfmConfig,
    lay: TLayout,
    dh: usize,
    scale: f32,
    ck: [f32; NC],
    bkt: Vec<u16>,   // [NDAY]: bucket of a day gap
    phi_a: Vec<f32>, // [NDAY, 8]
    phi_r: Vec<f32>, // [NDAY, 9]
    sl: Vec<SLayout>, // the LAYERS - 1 self-attention layers (empty with LAYERS=1)
    wlen: usize,
}

/// The sparse item rows (one copy per worker during an epoch).
#[derive(Clone)]
struct Sp { qi: Vec<f32>, bi: Vec<f32>, ei: Vec<f32> } // [I, K, F], [I, K], [I, D]

/// The training set's arrays.
struct Tr<'a> { items: &'a [i32], dates: &'a [i16], raw: &'a [i8], resid: &'a [f32], offs: &'a [usize] }

/// Scratch of one block: nk context tokens, nt targets.
#[derive(Default)]
struct Blk {
    nk: usize, nt: usize,
    first: i16,                                        // the user's first training day
    k_item: Vec<usize>, k_rc: Vec<usize>, k_day: Vec<i16>,
    t_item: Vec<usize>, t_day: Vec<i16>, t_ka: Vec<usize>, t_kb: Vec<usize>, t_tr: Vec<usize>,
    phk: Vec<f32>, x: Vec<f32>, kk: Vec<f32>, vv: Vec<f32>,             // [nk, NT|D]
    phq: Vec<f32>, qin: Vec<f32>, q: Vec<f32>,                          // [nt, NT|D]
    p: Vec<f32>,                                                         // [nt, NHEAD, W + 1]: α (null first)
    a: Vec<f32>, r1: Vec<f32>, xh1: Vec<f32>, y1: Vec<f32>,             // [nt, D]
    h1: Vec<f32>, hr: Vec<f32>,                                          // [nt, FFN]
    r2: Vec<f32>, xh2: Vec<f32>, z: Vec<f32>,                            // [nt, D]
    rs1: Vec<f32>, rs2: Vec<f32>,                                        // [nt]: 1/σ of the LNs
    pk: Vec<f32>, e: Vec<f32>, eq: Vec<f32>,                             // [nt, F], [nt, K], [nt, F]
    dz: Vec<f32>, dy1: Vec<f32>, dh: Vec<f32>, da: Vec<f32>, dq: Vec<f32>, dqin: Vec<f32>,
    dk: Vec<f32>, dv: Vec<f32>, dx: Vec<f32>, dps: Vec<f32>,
    // LAYERS >= 2: tokens 0..k0 are lookback only for the cross-attention (never its keys)
    k0: usize,
    sb: Vec<SBuf>,   // one per self-attention layer
    sdin: Vec<f32>,  // [nk, D]: dL/d(input) of a self layer above the first
}

/// Scratch of one self-attention layer in a block: it computes the rows k0..nk (ns rows; row r of
/// the [ns, ·] arrays is token k0 + r), xc [nk, D] its output (rows < k0 zero).
#[derive(Default)]
struct SBuf {
    k0: usize, s_ka: Vec<usize>, s_kb: Vec<usize>,
    sq: Vec<f32>, sk: Vec<f32>, sv: Vec<f32>, sp: Vec<f32>, sa: Vec<f32>,
    sr1: Vec<f32>, sxh1: Vec<f32>, srs1: Vec<f32>, sy1: Vec<f32>, sh1: Vec<f32>, shr: Vec<f32>,
    sr2: Vec<f32>, sxh2: Vec<f32>, srs2: Vec<f32>, xc: Vec<f32>,
    sdz: Vec<f32>, sdh: Vec<f32>, sda: Vec<f32>, sdq: Vec<f32>, sdk: Vec<f32>, sdv: Vec<f32>,
}

impl Blk {
    fn clear(&mut self) {
        self.k_item.clear(); self.k_rc.clear(); self.k_day.clear();
        self.t_item.clear(); self.t_day.clear(); self.t_ka.clear(); self.t_kb.clear(); self.t_tr.clear();
        self.k0 = 0;
    }
    fn size(&mut self, c: &TfmConfig) {
        let (nk, nt) = (self.k_item.len(), self.t_item.len());
        self.nk = nk; self.nt = nt;
        let (d, ff, f, kc) = (c.d, c.ffn, c.n_feat, c.n_class);
        for v in [&mut self.x, &mut self.kk, &mut self.vv, &mut self.dk, &mut self.dv, &mut self.dx] { v.resize(nk * d, 0.0); }
        self.phk.resize(nk * NT, 0.0);
        self.phq.resize(nt * NT, 0.0);
        for v in [&mut self.qin, &mut self.q, &mut self.a, &mut self.r1, &mut self.xh1, &mut self.y1, &mut self.r2,
                  &mut self.xh2, &mut self.z, &mut self.dz, &mut self.dy1, &mut self.da, &mut self.dq, &mut self.dqin] {
            v.resize(nt * d, 0.0);
        }
        for v in [&mut self.h1, &mut self.hr, &mut self.dh] { v.resize(nt * ff, 0.0); }
        self.p.resize(nt * c.n_head * (c.win + 1), 0.0);
        self.rs1.resize(nt, 0.0); self.rs2.resize(nt, 0.0);
        self.pk.resize(nt * f, 0.0); self.eq.resize(nt * f, 0.0); self.e.resize(nt * kc, 0.0);
        self.dps.resize(c.win + 2, 0.0);
        let ls = c.layers - 1;
        self.sb.resize_with(ls, SBuf::default);
        if ls > 1 { self.sdin.resize(nk * d, 0.0); }
        for (l, s) in self.sb.iter_mut().enumerate() {
            // layer l computes the tokens the layers above it (or the cross-attention) can see:
            // W per layer above it less lookback than the block's k0 (see fill_train)
            s.k0 = self.k0.saturating_sub((ls - 1 - l) * c.win);
            let ns = nk - s.k0;
            let pws = c.win + 2;
            s.s_ka.clear(); s.s_kb.clear();
            for k in s.k0..nk { s.s_ka.push(k.saturating_sub(c.win)); s.s_kb.push(k + 1); }
            for v in [&mut s.sk, &mut s.sv, &mut s.sdk, &mut s.sdv] { v.resize(nk * d, 0.0); }
            for v in [&mut s.sq, &mut s.sa, &mut s.sr1, &mut s.sxh1, &mut s.sy1, &mut s.sr2, &mut s.sxh2,
                      &mut s.sdz, &mut s.sda, &mut s.sdq] { v.resize(ns * d, 0.0); }
            s.xc.resize(nk * d, 0.0);
            for v in [&mut s.sh1, &mut s.shr, &mut s.sdh] { v.resize(ns * ff, 0.0); }
            s.srs1.resize(ns, 0.0); s.srs2.resize(ns, 0.0);
            s.sp.resize(ns * c.n_head * pws, 0.0);
        }
    }
}

/// LayerNorm forward of `n` rows: xh = (x - mean) / σ, y = γ xh + β; rs = 1/σ.
fn ln_fwd(n: usize, d: usize, x: &[f32], g: &[f32], c: &[f32], xh: &mut [f32], rs: &mut [f32], y: &mut [f32]) {
    for j in 0..n {
        let xr = &x[j * d..(j + 1) * d];
        let mean = xr.iter().sum::<f32>() / d as f32;
        let var = xr.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
        let r = 1.0 / (var + 1e-5).sqrt();
        rs[j] = r;
        for k in 0..d {
            let h = (xr[k] - mean) * r;
            xh[j * d + k] = h;
            y[j * d + k] = g[k] * h + c[k];
        }
    }
}

/// LayerNorm backward: `dy` (dL/dy) is replaced by dL/dx; dγ, dβ accumulated into dw[og..], dw[oc..].
fn ln_back(n: usize, d: usize, xh: &[f32], rs: &[f32], g: &[f32], dy: &mut [f32], dw: &mut [f32], og: usize, oc: usize) {
    for j in 0..n {
        let (xr, dr) = (&xh[j * d..(j + 1) * d], &mut dy[j * d..(j + 1) * d]);
        let (mut m1, mut m2) = (0.0f32, 0.0f32);
        for k in 0..d {
            let dxh = dr[k] * g[k];
            dw[og + k] += dr[k] * xr[k];
            dw[oc + k] += dr[k];
            m1 += dxh;
            m2 += dxh * xr[k];
        }
        m1 /= d as f32;
        m2 /= d as f32;
        for k in 0..d { dr[k] = rs[j] * (dr[k] * g[k] - m1 - xr[k] * m2); }
    }
}

/// Σ of the rows of x [n, d] into out.
fn add_rows(out: &mut [f32], x: &[f32], n: usize, d: usize) {
    for j in 0..n { axpy(out, 1.0, &x[j * d..(j + 1) * d]); }
}

impl Net {
    fn new(cfg: TfmConfig, ck: [f32; NC]) -> Self {
        let (d, nh, nb) = (cfg.d, cfg.n_head, cfg.n_bucket);
        assert!(d % nh == 0, "D must be a multiple of NHEAD");
        assert!(nb >= 2);
        let lay = TLayout::new(d, cfg.ffn, nh, nb, cfg.n_feat, cfg.n_class, cfg.no_o);
        let bkt = (0..NDAY).map(|g| if g == 0 { 0 } else { (1 + (2.0 * (g as f64).log2()).floor() as usize).min(nb - 1) as u16 }).collect();
        let tau = 2.0 * std::f32::consts::PI;
        let mut phi_a = vec![0.0f32; NDAY * 8];
        let mut phi_r = vec![0.0f32; NDAY * 9];
        for t in 0..NDAY {
            for (m, &per) in PER_A.iter().enumerate() {
                let ang = tau * t as f32 / per;
                phi_a[t * 8 + 2 * m] = ang.sin(); phi_a[t * 8 + 2 * m + 1] = ang.cos();
            }
            for (m, &per) in PER_R.iter().enumerate() {
                let ang = tau * t as f32 / per;
                phi_r[t * 9 + 2 * m] = ang.sin(); phi_r[t * 9 + 2 * m + 1] = ang.cos();
            }
            phi_r[t * 9 + 8] = (t as f32).ln_1p() / 8.0;
        }
        let mut sl: Vec<SLayout> = Vec::new();
        for _ in 1..cfg.layers {
            let base = sl.last().map_or(lay.len, |s: &SLayout| s.end);
            sl.push(SLayout::new(base, d, cfg.ffn, nh, nb));
        }
        let wlen = sl.last().map_or(lay.len, |s| s.end);
        Self { cfg, lay, dh: d / nh, scale: 1.0 / ((d / nh) as f32).sqrt(), ck, bkt, phi_a, phi_r, sl, wlen }
    }

    #[inline]
    fn phi(&self, day: i16, first: i16, out: &mut [f32]) {
        let a = (day.max(0) as usize).min(NDAY - 1);
        let r = ((day as i32 - first as i32).max(0) as usize).min(NDAY - 1);
        out[..8].copy_from_slice(&self.phi_a[a * 8..(a + 1) * 8]);
        out[8..NT].copy_from_slice(&self.phi_r[r * 9..(r + 1) * 9]);
    }

    #[inline]
    fn bucket(&self, dq: i16, dk: i16) -> usize { self.bkt[((dq as i32 - dk as i32).max(0) as usize).min(NDAY - 1)] as usize }

    /// Block of training targets ord[j0..j1] (positions in the user's order): tokens ord[ks..j1-1],
    /// ks = j0 - W (clamped), target j sees ord[max(ks, j - W)..j].
    /// LAYERS=N >= 2: the tokens start (N - 1) W earlier (ks2), so that every token the targets see has
    /// the W lookback of each of the N - 1 self-attention layers; ranges are relative to ks2, tokens
    /// ks2..ks are lookback only.
    fn fill_train(&self, b: &mut Blk, tr: &Tr, ord: &[usize], j0: usize, j1: usize, first: i16) {
        let win = self.cfg.win;
        let ks0 = j0.saturating_sub(win);
        let ks = ks0.saturating_sub((self.cfg.layers - 1) * win);
        b.clear();
        b.first = first;
        b.k0 = ks0 - ks;
        for &t in &ord[ks..j1 - 1] {
            b.k_item.push(tr.items[t] as usize);
            b.k_rc.push(rclass(tr.raw[t]));
            b.k_day.push(tr.dates[t]);
        }
        for (j, &t) in ord.iter().enumerate().take(j1).skip(j0) {
            b.t_item.push(tr.items[t] as usize);
            b.t_day.push(tr.dates[t]);
            b.t_ka.push(ks0.max(j.saturating_sub(win)) - ks);
            b.t_kb.push(j - ks);
            b.t_tr.push(t);
        }
        b.size(&self.cfg);
    }

    /// Forward of a filled block up to z.
    fn forward(&self, w: &[f32], ei: &[f32], b: &mut Blk) {
        let c = &self.cfg;
        let (d, ff) = (c.d, c.ffn);
        let l = self.lay;
        let (nk, nt) = (b.nk, b.nt);
        let pw = c.win + 1;
        // tokens: x = e_i + e_r + T φ;  K = X W_kᵀ, V = X W_vᵀ
        for k in 0..nk {
            let (i, rc) = (b.k_item[k], b.k_rc[k]);
            let x = &mut b.x[k * d..(k + 1) * d];
            for cc in 0..d { x[cc] = ei[i * d + cc] + w[l.er + rc * d + cc]; }
            self.phi(b.k_day[k], b.first, &mut b.phk[k * NT..(k + 1) * NT]);
        }
        gemm(nk, NT, d, 1.0, &b.phk, NT, 1, &w[l.tp..], 1, NT, 1.0, &mut b.x, d);
        if c.layers >= 2 {
            // LAYERS >= 2: the self layers in turn, then K, V of the last one's xc (rows k0..nk; the
            // lookback rows are never keys)
            for li in 0..b.sb.len() {
                let (lo, hi) = b.sb.split_at_mut(li);
                let x = if li == 0 { &b.x[..] } else { &lo[li - 1].xc[..] };
                self.self_fwd(w, self.sl[li], x, &b.k_day, nk, &mut hi[0]);
            }
            let k0 = b.k0;
            let xc = &b.sb[b.sb.len() - 1].xc;
            gemm(nk - k0, d, d, 1.0, &xc[k0 * d..], d, 1, &w[l.wk..], 1, d, 0.0, &mut b.kk[k0 * d..], d);
            gemm(nk - k0, d, d, 1.0, &xc[k0 * d..], d, 1, &w[l.wv..], 1, d, 0.0, &mut b.vv[k0 * d..], d);
        } else {
            gemm(nk, d, d, 1.0, &b.x, d, 1, &w[l.wk..], 1, d, 0.0, &mut b.kk, d);
            gemm(nk, d, d, 1.0, &b.x, d, 1, &w[l.wv..], 1, d, 0.0, &mut b.vv, d);
        }
        // queries: x_q = e_i + T φ(d);  Q = X_q W_qᵀ + b_q
        for j in 0..nt {
            let i = b.t_item[j];
            b.qin[j * d..(j + 1) * d].copy_from_slice(&ei[i * d..(i + 1) * d]);
            self.phi(b.t_day[j], b.first, &mut b.phq[j * NT..(j + 1) * NT]);
        }
        gemm(nt, NT, d, 1.0, &b.phq, NT, 1, &w[l.tp..], 1, NT, 1.0, &mut b.qin, d);
        gemm(nt, d, d, 1.0, &b.qin, d, 1, &w[l.wq..], 1, d, 0.0, &mut b.q, d);
        for j in 0..nt { axpy(&mut b.q[j * d..(j + 1) * d], 1.0, &w[l.bq..l.bq + d]); }
        // attention over {null, ctx}
        self.attn_fwd(w, l.kn, l.vn, l.rb, &b.q, &b.kk, &b.vv, &b.t_ka, &b.t_kb, &b.t_day, &b.k_day, pw, &mut b.p, &mut b.a);
        // r1 = A W_oᵀ + b_o + x_q;  y = LN1(r1)
        gemm(nt, d, d, 1.0, &b.a, d, 1, &w[l.wo..], 1, d, 0.0, &mut b.r1, d);
        for j in 0..nt {
            let r = &mut b.r1[j * d..(j + 1) * d];
            for cc in 0..d { r[cc] += w[l.bo + cc] + b.qin[j * d + cc]; }
        }
        ln_fwd(nt, d, &b.r1, &w[l.g1..l.g1 + d], &w[l.c1..l.c1 + d], &mut b.xh1, &mut b.rs1, &mut b.y1);
        // FFN: r2 = relu(y W_1ᵀ + b_1) W_2ᵀ + b_2 + y;  z = LN2(r2)
        gemm(nt, d, ff, 1.0, &b.y1, d, 1, &w[l.w1..], 1, d, 0.0, &mut b.h1, ff);
        for j in 0..nt {
            for u in 0..ff {
                let v = b.h1[j * ff + u] + w[l.b1 + u];
                b.h1[j * ff + u] = v;
                b.hr[j * ff + u] = v.max(0.0);
            }
        }
        gemm(nt, ff, d, 1.0, &b.hr, ff, 1, &w[l.w2..], 1, ff, 0.0, &mut b.r2, d);
        for j in 0..nt {
            for cc in 0..d { b.r2[j * d + cc] += w[l.b2 + cc] + b.y1[j * d + cc]; }
        }
        ln_fwd(nt, d, &b.r2, &w[l.g2..l.g2 + d], &w[l.c2..l.c2 + d], &mut b.xh2, &mut b.rs2, &mut b.z);
    }

    /// Multi-head attention of the queries q (rows ka.len()) over {null slot (kn, vn, rb[h, NB]),
    /// keys kk/vv[ka[j]..kb[j]]} with the relative-time bias rb[h, bucket(qday - kday)]: α into p
    /// (stride pw per (row, head), null first), the output into a.
    #[allow(clippy::too_many_arguments)]
    fn attn_fwd(&self, w: &[f32], kn: usize, vn: usize, rb: usize, q: &[f32], kk: &[f32], vv: &[f32],
                ka: &[usize], kb: &[usize], qday: &[i16], kday: &[i16], pw: usize, p: &mut [f32], a: &mut [f32]) {
        let c = &self.cfg;
        let (d, nh, dh, nb) = (c.d, c.n_head, self.dh, c.n_bucket);
        for j in 0..ka.len() {
            let (ka, kb) = (ka[j], kb[j]);
            let tday = qday[j];
            for h in 0..nh {
                let (o0, o1) = (j * d + h * dh, j * d + (h + 1) * dh);
                let qh = &q[o0..o1];
                let base = (j * nh + h) * pw;
                let pr = &mut p[base..base + kb - ka + 1];
                let rbh = rb + h * (nb + 1);
                pr[0] = self.scale * dot(qh, &w[kn + h * dh..kn + (h + 1) * dh]) + w[rbh + nb];
                let mut mx = pr[0];
                for (m, k) in (ka..kb).enumerate() {
                    let s = self.scale * dot(qh, &kk[k * d + h * dh..k * d + (h + 1) * dh]) + w[rbh + self.bucket(tday, kday[k])];
                    pr[m + 1] = s;
                    mx = mx.max(s);
                }
                let mut sum = 0.0f32;
                for v in pr.iter_mut() { *v = (*v - mx).exp(); sum += *v; }
                let inv = 1.0 / sum;
                for v in pr.iter_mut() { *v *= inv; }
                let ah = &mut a[o0..o1];
                for cc in 0..dh { ah[cc] = pr[0] * w[vn + h * dh + cc]; }
                for (m, k) in (ka..kb).enumerate() { axpy(ah, pr[m + 1], &vv[k * d + h * dh..k * d + (h + 1) * dh]); }
            }
        }
    }

    /// Backward of `attn_fwd` from da: dq, dk, dv accumulated (zeroed here: dq over the queries, dk/dv
    /// over all rows), kn, vn and rb gradients into dw.
    #[allow(clippy::too_many_arguments)]
    fn attn_bwd(&self, w: &[f32], kn: usize, vn: usize, rb: usize, q: &[f32], kk: &[f32], vv: &[f32],
                ka: &[usize], kb: &[usize], qday: &[i16], kday: &[i16], pw: usize, p: &[f32], da: &[f32],
                dq: &mut [f32], dk: &mut [f32], dv: &mut [f32], dps: &mut [f32], dw: &mut [f32]) {
        let c = &self.cfg;
        let (d, nh, dh, nb) = (c.d, c.n_head, self.dh, c.n_bucket);
        let (nq, nk) = (ka.len(), kk.len() / d);
        dq[..nq * d].fill(0.0);
        dk[..nk * d].fill(0.0);
        dv[..nk * d].fill(0.0);
        for j in 0..nq {
            let (ka, kb) = (ka[j], kb[j]);
            let n1 = kb - ka + 1;
            let tday = qday[j];
            for h in 0..nh {
                let (o0, o1) = (j * d + h * dh, j * d + (h + 1) * dh);
                let base = (j * nh + h) * pw;
                let pr = &p[base..base + n1];
                let dah = &da[o0..o1];
                let (vn, kn) = (vn + h * dh, kn + h * dh);
                let rbh = rb + h * (nb + 1);
                dps[0] = dot(dah, &w[vn..vn + dh]);
                axpy(&mut dw[vn..vn + dh], pr[0], dah);
                for (m, k) in (ka..kb).enumerate() {
                    let (k0, k1) = (k * d + h * dh, k * d + (h + 1) * dh);
                    dps[m + 1] = dot(dah, &vv[k0..k1]);
                    axpy(&mut dv[k0..k1], pr[m + 1], dah);
                }
                let mut sum = 0.0f32;
                for m in 0..n1 { sum += pr[m] * dps[m]; }
                let ds0 = pr[0] * (dps[0] - sum);
                dw[rbh + nb] += ds0;
                axpy(&mut dq[o0..o1], self.scale * ds0, &w[kn..kn + dh]);
                axpy(&mut dw[kn..kn + dh], self.scale * ds0, &q[o0..o1]);
                for (m, k) in (ka..kb).enumerate() {
                    let ds = pr[m + 1] * (dps[m + 1] - sum);
                    let (k0, k1) = (k * d + h * dh, k * d + (h + 1) * dh);
                    dw[rbh + self.bucket(tday, kday[k])] += ds;
                    axpy(&mut dq[o0..o1], self.scale * ds, &kk[k0..k1]);
                    axpy(&mut dk[k0..k1], self.scale * ds, &q[o0..o1]);
                }
            }
        }
    }

    /// LAYERS >= 2, one self-attention layer (parameters sl) on the input x [nk, D]: for the tokens
    /// k0..nk, causal self-attention over themselves and the W tokens before them (+ null slot, own
    /// relative bias), W_o + residual + LN_a, FFN + residual + LN_b -> s.xc (rows k0..nk).
    fn self_fwd(&self, w: &[f32], sl: SLayout, x: &[f32], kday: &[i16], nk: usize, s: &mut SBuf) {
        let c = &self.cfg;
        let (d, ff) = (c.d, c.ffn);
        let k0 = s.k0;
        let ns = nk - k0;
        let pws = c.win + 2;
        gemm(nk, d, d, 1.0, &x, d, 1, &w[sl.wk..], 1, d, 0.0, &mut s.sk, d);
        gemm(nk, d, d, 1.0, &x, d, 1, &w[sl.wv..], 1, d, 0.0, &mut s.sv, d);
        gemm(ns, d, d, 1.0, &x[k0 * d..], d, 1, &w[sl.wq..], 1, d, 0.0, &mut s.sq, d);
        for r in 0..ns { axpy(&mut s.sq[r * d..(r + 1) * d], 1.0, &w[sl.bq..sl.bq + d]); }
        self.attn_fwd(w, sl.kn, sl.vn, sl.rb, &s.sq, &s.sk, &s.sv, &s.s_ka, &s.s_kb, &kday[k0..], &kday, pws, &mut s.sp, &mut s.sa);
        gemm(ns, d, d, 1.0, &s.sa, d, 1, &w[sl.wo..], 1, d, 0.0, &mut s.sr1, d);
        for r in 0..ns {
            for cc in 0..d { s.sr1[r * d + cc] += w[sl.bo + cc] + x[(k0 + r) * d + cc]; }
        }
        ln_fwd(ns, d, &s.sr1, &w[sl.g1..sl.g1 + d], &w[sl.c1..sl.c1 + d], &mut s.sxh1, &mut s.srs1, &mut s.sy1);
        gemm(ns, d, ff, 1.0, &s.sy1, d, 1, &w[sl.w1..], 1, d, 0.0, &mut s.sh1, ff);
        for r in 0..ns {
            for u in 0..ff {
                let v = s.sh1[r * ff + u] + w[sl.b1 + u];
                s.sh1[r * ff + u] = v;
                s.shr[r * ff + u] = v.max(0.0);
            }
        }
        gemm(ns, ff, d, 1.0, &s.shr, ff, 1, &w[sl.w2..], 1, ff, 0.0, &mut s.sr2, d);
        for r in 0..ns {
            for cc in 0..d { s.sr2[r * d + cc] += w[sl.b2 + cc] + s.sy1[r * d + cc]; }
        }
        s.xc[..k0 * d].fill(0.0);
        ln_fwd(ns, d, &s.sr2, &w[sl.g2..sl.g2 + d], &w[sl.c2..sl.c2 + d], &mut s.sxh2, &mut s.srs2, &mut s.xc[k0 * d..]);
    }

    /// Backward of `self_fwd` from dL/dxc (s.sdz, rows k0..nk): the layer's gradients into dw, dL/dx
    /// of every input row (lookback ones included) into dx [nk, D].
    #[allow(clippy::too_many_arguments)]
    fn self_bwd(&self, w: &[f32], sl: SLayout, x: &[f32], kday: &[i16], nk: usize, s: &mut SBuf, dx: &mut [f32], dps: &mut [f32], dw: &mut [f32]) {
        let c = &self.cfg;
        let (d, ff) = (c.d, c.ffn);
        let k0 = s.k0;
        let ns = nk - k0;
        let pws = c.win + 2;
        ln_back(ns, d, &s.sxh2, &s.srs2, &w[sl.g2..sl.g2 + d], &mut s.sdz, dw, sl.g2, sl.c2);
        gemm(d, ns, ff, 1.0, &s.sdz, 1, d, &s.shr, ff, 1, 1.0, &mut dw[sl.w2..], ff);
        add_rows(&mut dw[sl.b2..sl.b2 + d], &s.sdz, ns, d);
        gemm(ns, d, ff, 1.0, &s.sdz, d, 1, &w[sl.w2..], ff, 1, 0.0, &mut s.sdh, ff);
        for (g, &h) in s.sdh[..ns * ff].iter_mut().zip(&s.sh1) { if h <= 0.0 { *g = 0.0; } }
        gemm(ff, ns, d, 1.0, &s.sdh, 1, ff, &s.sy1, d, 1, 1.0, &mut dw[sl.w1..], d);
        add_rows(&mut dw[sl.b1..sl.b1 + ff], &s.sdh, ns, ff);
        // dy = dr2 + dh W_1 (in sdz)
        gemm(ns, ff, d, 1.0, &s.sdh, ff, 1, &w[sl.w1..], d, 1, 1.0, &mut s.sdz, d);
        ln_back(ns, d, &s.sxh1, &s.srs1, &w[sl.g1..sl.g1 + d], &mut s.sdz, dw, sl.g1, sl.c1);
        // sdz = dr1: W_o, b_o, the residual into dx, dA
        gemm(d, ns, d, 1.0, &s.sdz, 1, d, &s.sa, d, 1, 1.0, &mut dw[sl.wo..], d);
        add_rows(&mut dw[sl.bo..sl.bo + d], &s.sdz, ns, d);
        gemm(ns, d, d, 1.0, &s.sdz, d, 1, &w[sl.wo..], d, 1, 0.0, &mut s.sda, d);
        dx[..k0 * d].fill(0.0);
        dx[k0 * d..nk * d].copy_from_slice(&s.sdz[..ns * d]);
        self.attn_bwd(w, sl.kn, sl.vn, sl.rb, &s.sq, &s.sk[..nk * d], &s.sv, &s.s_ka, &s.s_kb, &kday[k0..], &kday, pws, &s.sp, &s.sda,
                      &mut s.sdq, &mut s.sdk, &mut s.sdv, dps, dw);
        gemm(d, ns, d, 1.0, &s.sdq, 1, d, &x[k0 * d..], d, 1, 1.0, &mut dw[sl.wq..], d);
        add_rows(&mut dw[sl.bq..sl.bq + d], &s.sdq, ns, d);
        gemm(ns, d, d, 1.0, &s.sdq, d, 1, &w[sl.wq..], d, 1, 1.0, &mut dx[k0 * d..], d);
        gemm(d, nk, d, 1.0, &s.sdk, 1, d, &x, d, 1, 1.0, &mut dw[sl.wk..], d);
        gemm(d, nk, d, 1.0, &s.sdv, 1, d, &x, d, 1, 1.0, &mut dw[sl.wv..], d);
        gemm(nk, d, d, 1.0, &s.sdk, d, 1, &w[sl.wk..], d, 1, 1.0, dx, d);
        gemm(nk, d, d, 1.0, &s.sdv, d, 1, &w[sl.wv..], d, 1, 1.0, dx, d);
    }

    /// The K head outputs for user rows (pu, bu), item i, state z (prediction path).
    fn head(&self, w: &[f32], sp: &Sp, pu: &[f32], bu: &[f32], i: usize, z: &[f32]) -> [f32; NC] {
        let (kc, f, d, l) = (self.cfg.n_class, self.cfg.n_feat, self.cfg.d, self.lay);
        let mut s = [0.0f32; NC];
        for c in 0..kc {
            let buc = if bu.is_empty() { 0.0 } else { bu[c] }; // NO_BU
            s[c] = self.ck[c] + buc + sp.bi[i * kc + c] + dot(&w[l.ob + c * d..l.ob + (c + 1) * d], z);
        }
        for k in 0..f {
            let zk = if self.cfg.no_o { z[k] } else { dot(&w[l.o + k * d..l.o + (k + 1) * d], z) };
            let pk = if pu.is_empty() { zk } else { pu[k] + zk }; // NO_PU
            for c in 0..kc { s[c] += sp.qi[(i * kc + c) * f + k] * pk; }
        }
        s
    }

    /// Head of a forwarded training block: pk = p_u + O z, e (CE: g_k), eq = Σ_k e_k q_{i,k}; returns the
    /// loss (0.5 e² or -ln p_r summed) and Σ e² (K = 1) for the log.
    fn head_err(&self, w: &[f32], sp: &Sp, pu: &[f32], bu: &[f32], b: &mut Blk, tr: &Tr) -> (f64, f64) {
        let c = &self.cfg;
        let (kc, f, d, l, nt) = (c.n_class, c.n_feat, c.d, self.lay, b.nt);
        if c.no_o { b.pk[..nt * f].copy_from_slice(&b.z[..nt * d]); } // NO_O: p_u + z (F = D)
        else { gemm(nt, d, f, 1.0, &b.z, d, 1, &w[l.o..], 1, d, 0.0, &mut b.pk, f); }
        let (mut loss, mut se) = (0.0f64, 0.0f64);
        for j in 0..nt {
            let (i, t) = (b.t_item[j], b.t_tr[j]);
            let pk = &mut b.pk[j * f..(j + 1) * f];
            axpy(pk, 1.0, pu);
            let z = &b.z[j * d..(j + 1) * d];
            let mut s = [0.0f32; NC];
            for cc in 0..kc {
                let qr = (i * kc + cc) * f;
                let buc = if bu.is_empty() { 0.0 } else { bu[cc] }; // NO_BU
                s[cc] = self.ck[cc] + buc + sp.bi[i * kc + cc] + dot(&w[l.ob + cc * d..l.ob + (cc + 1) * d], z) + dot(&sp.qi[qr..qr + f], pk);
            }
            let mut e = [0.0f32; NC];
            if kc > 1 {
                let r = rclass(tr.raw[t]);
                loss += ce_loss(&s, r);
                let pr = softmax5(s);
                for k in 0..NC {
                    e[k] = pr[k] - if k == r { 1.0 } else { 0.0 };
                    if c.err_clip > 0.0 { e[k] = e[k].clamp(-c.err_clip, c.err_clip); }
                }
            } else {
                let err = s[0] - tr.resid[t];
                loss += 0.5 * (err as f64) * (err as f64);
                se += (err as f64) * (err as f64);
                e[0] = if c.err_clip > 0.0 { err.clamp(-c.err_clip, c.err_clip) } else { err };
            }
            b.e[j * kc..(j + 1) * kc].copy_from_slice(&e[..kc]);
            let q = &sp.qi[i * kc * f..(i + 1) * kc * f];
            for kf in 0..f {
                let mut v = e[0] * q[kf];
                for k in 1..kc { v += e[k] * q[k * f + kf]; }
                b.eq[j * f + kf] = v;
            }
        }
        (loss, se)
    }

    /// Backward of a block from the head error: dense gradient into `dw`, dL/dx of the tokens in b.dx,
    /// dL/dx_q of the targets in b.dqin.
    fn backward(&self, w: &[f32], b: &mut Blk, dw: &mut [f32]) {
        let c = &self.cfg;
        let (d, ff, f, kc) = (c.d, c.ffn, c.n_feat, c.n_class);
        let l = self.lay;
        let (nk, nt) = (b.nk, b.nt);
        let pw = c.win + 1;
        // head: dz = Σ_k e_k w_{b,k} + eq O;  dO += eqᵀ Z;  dw_{b,k} += Σ e_k z
        for j in 0..nt {
            let dz = &mut b.dz[j * d..(j + 1) * d];
            dz.fill(0.0);
            for k in 0..kc {
                let ek = b.e[j * kc + k];
                axpy(dz, ek, &w[l.ob + k * d..l.ob + (k + 1) * d]);
                axpy(&mut dw[l.ob + k * d..l.ob + (k + 1) * d], ek, &b.z[j * d..(j + 1) * d]);
            }
        }
        if c.no_o {
            // NO_O: dz += Σ_k e_k q_{i,k} (eq), no O
            for (g, &e) in b.dz[..nt * d].iter_mut().zip(&b.eq) { *g += e; }
        } else {
            gemm(nt, f, d, 1.0, &b.eq, f, 1, &w[l.o..], d, 1, 1.0, &mut b.dz, d);
            gemm(f, nt, d, 1.0, &b.eq, 1, f, &b.z, d, 1, 1.0, &mut dw[l.o..], d);
        }
        // LN2 -> dr2 (in dz)
        ln_back(nt, d, &b.xh2, &b.rs2, &w[l.g2..l.g2 + d], &mut b.dz, dw, l.g2, l.c2);
        // FFN
        gemm(d, nt, ff, 1.0, &b.dz, 1, d, &b.hr, ff, 1, 1.0, &mut dw[l.w2..], ff);
        add_rows(&mut dw[l.b2..l.b2 + d], &b.dz, nt, d);
        gemm(nt, d, ff, 1.0, &b.dz, d, 1, &w[l.w2..], ff, 1, 0.0, &mut b.dh, ff);
        for (g, &h) in b.dh[..nt * ff].iter_mut().zip(&b.h1) { if h <= 0.0 { *g = 0.0; } }
        gemm(ff, nt, d, 1.0, &b.dh, 1, ff, &b.y1, d, 1, 1.0, &mut dw[l.w1..], d);
        add_rows(&mut dw[l.b1..l.b1 + ff], &b.dh, nt, ff);
        b.dy1[..nt * d].copy_from_slice(&b.dz[..nt * d]);
        gemm(nt, ff, d, 1.0, &b.dh, ff, 1, &w[l.w1..], d, 1, 1.0, &mut b.dy1, d);
        // LN1 -> dr1 (in dy1)
        ln_back(nt, d, &b.xh1, &b.rs1, &w[l.g1..l.g1 + d], &mut b.dy1, dw, l.g1, l.c1);
        // out projection; residual into dx_q
        gemm(d, nt, d, 1.0, &b.dy1, 1, d, &b.a, d, 1, 1.0, &mut dw[l.wo..], d);
        add_rows(&mut dw[l.bo..l.bo + d], &b.dy1, nt, d);
        gemm(nt, d, d, 1.0, &b.dy1, d, 1, &w[l.wo..], d, 1, 0.0, &mut b.da, d);
        b.dqin[..nt * d].copy_from_slice(&b.dy1[..nt * d]);
        // attention
        self.attn_bwd(w, l.kn, l.vn, l.rb, &b.q, &b.kk, &b.vv, &b.t_ka, &b.t_kb, &b.t_day, &b.k_day, pw, &b.p, &b.da,
                      &mut b.dq, &mut b.dk, &mut b.dv, &mut b.dps, dw);
        // Q, K, V projections
        gemm(d, nt, d, 1.0, &b.dq, 1, d, &b.qin, d, 1, 1.0, &mut dw[l.wq..], d);
        add_rows(&mut dw[l.bq..l.bq + d], &b.dq, nt, d);
        gemm(nt, d, d, 1.0, &b.dq, d, 1, &w[l.wq..], d, 1, 1.0, &mut b.dqin, d);
        if c.layers >= 2 {
            // dL/dxc of the last self layer's rows, then the self layers' backward, top down, into dx
            let k0 = b.k0;
            let ns = nk - k0;
            let ls = b.sb.len();
            {
                let s = &mut b.sb[ls - 1];
                gemm(d, ns, d, 1.0, &b.dk[k0 * d..], 1, d, &s.xc[k0 * d..], d, 1, 1.0, &mut dw[l.wk..], d);
                gemm(d, ns, d, 1.0, &b.dv[k0 * d..], 1, d, &s.xc[k0 * d..], d, 1, 1.0, &mut dw[l.wv..], d);
                gemm(ns, d, d, 1.0, &b.dk[k0 * d..], d, 1, &w[l.wk..], d, 1, 0.0, &mut s.sdz, d);
                gemm(ns, d, d, 1.0, &b.dv[k0 * d..], d, 1, &w[l.wv..], d, 1, 1.0, &mut s.sdz, d);
            }
            for li in (0..ls).rev() {
                let (lo, hi) = b.sb.split_at_mut(li);
                let (x, dx) = if li == 0 { (&b.x[..], &mut b.dx[..]) } else { (&lo[li - 1].xc[..], &mut b.sdin[..]) };
                self.self_bwd(w, self.sl[li], x, &b.k_day, nk, &mut hi[0], dx, &mut b.dps, dw);
                if li > 0 {
                    // the layer below computed rows k0' ..: dL/dx is 0 above them (k0 - W >= k0')
                    let p = &mut lo[li - 1];
                    let r = p.k0;
                    debug_assert!(b.sdin[..r * d].iter().all(|&v| v == 0.0));
                    p.sdz[..(nk - r) * d].copy_from_slice(&b.sdin[r * d..nk * d]);
                }
            }
        } else {
            gemm(d, nk, d, 1.0, &b.dk, 1, d, &b.x, d, 1, 1.0, &mut dw[l.wk..], d);
            gemm(d, nk, d, 1.0, &b.dv, 1, d, &b.x, d, 1, 1.0, &mut dw[l.wv..], d);
            gemm(nk, d, d, 1.0, &b.dk, d, 1, &w[l.wk..], d, 1, 0.0, &mut b.dx, d);
            gemm(nk, d, d, 1.0, &b.dv, d, 1, &w[l.wv..], d, 1, 1.0, &mut b.dx, d);
        }
        // time projection T [D, NT]; e_rtg
        gemm(d, nk, NT, 1.0, &b.dx, 1, d, &b.phk, NT, 1, 1.0, &mut dw[l.tp..], NT);
        gemm(d, nt, NT, 1.0, &b.dqin, 1, d, &b.phq, NT, 1, 1.0, &mut dw[l.tp..], NT);
        for k in 0..nk {
            let rc = b.k_rc[k];
            axpy(&mut dw[l.er + rc * d..l.er + (rc + 1) * d], 1.0, &b.dx[k * d..(k + 1) * d]);
        }
    }

    /// Forward, head, backward and the sparse SGD steps of one filled block of user `u`'s targets.
    /// Returns (loss, Σ e²).
    #[allow(clippy::too_many_arguments)]
    fn train_block(&self, w: &[f32], sp: &mut Sp, pu: &mut [f32], bu: &mut [f32], b: &mut Blk, dw: &mut [f32],
                   tr: &Tr, lr: f32) -> (f64, f64) {
        let c = self.cfg;
        let (d, f, kc, nt) = (c.d, c.n_feat, c.n_class, b.nt);
        self.forward(w, &sp.ei, b);
        let res = self.head_err(w, sp, pu, bu, b, tr);
        self.backward(w, b, dw);
        // q_{i,k}, b_{i,k} per row; b_u, p_u once per block (the forward's values, as gru.rs's segments)
        let mut dbu = [0.0f32; NC];
        for j in 0..nt {
            let i = b.t_item[j];
            let e = &b.e[j * kc..(j + 1) * kc];
            for k in 0..kc {
                let qr = (i * kc + k) * f;
                for kf in 0..f {
                    let q = sp.qi[qr + kf];
                    sp.qi[qr + kf] -= lr * c.lr_i * (e[k] * b.pk[j * f + kf] + c.reg_i * q);
                }
                sp.bi[i * kc + k] -= lr * c.lr_ib * e[k];
                dbu[k] += e[k];
            }
        }
        for k in 0..bu.len() { bu[k] -= lr * c.lr_ub * dbu[k]; } // (empty with NO_BU)
        for kf in 0..pu.len() { // (empty with NO_PU)
            let mut g = 0.0f32;
            for j in 0..nt { g += b.eq[j * f + kf]; }
            pu[kf] -= lr * c.lr_u * (g + c.reg_u * nt as f32 * pu[kf]);
        }
        // e_i: every token occurrence (no reg), every query occurrence (with reg: once per rating)
        let le = lr * c.lr_e;
        for k in 0..b.nk {
            let i = b.k_item[k];
            axpy(&mut sp.ei[i * d..(i + 1) * d], -le, &b.dx[k * d..(k + 1) * d]);
        }
        for j in 0..nt {
            let i = b.t_item[j];
            for cc in 0..d {
                let v = sp.ei[i * d + cc];
                sp.ei[i * d + cc] -= le * (b.dqin[j * d + cc] + c.reg_e * v);
            }
        }
        res
    }
}

/// SAVE_TRAIN=1 (default 0): after the last epoch of each phase also write the training-set column and q_i.
fn save_train() -> bool { ev("SAVE_TRAIN", 0usize) == 1 }

/// SAVE_TRAIN: (preds dir, model name) of this run.
static SAVE_TO: std::sync::OnceLock<(String, String)> = std::sync::OnceLock::new();

/// Averaged copy of every trained parameter (see `TfmModel::update_avg`).
struct Snap { bu: Vec<f32>, pu: Vec<f32>, sp: Sp, w: Vec<f32> }

pub struct TfmModel {
    net: Net,
    bu: Vec<f32>, pu: Vec<f32>, // [U, K], [U, F]
    sp: Sp,
    w: Vec<f32>,
    am: Vec<f32>, av: Vec<f32>,
    step: u64,
    epoch_lr: f32, epoch_lr_t: f32,
    ufirst: Vec<i16>,           // first training day of the user (i16::MAX: none)
    pkey: Vec<(u32, i16, i32)>, // prediction rows (u, day, i), sorted; z rows in pz
    pz: Vec<f32>,
    avg: Option<Snap>, avg_n: usize,
    swapped: bool,
}

#[derive(Clone, Copy)]
struct SPtr(*mut f32);
unsafe impl Send for SPtr {}
unsafe impl Sync for SPtr {}
impl SPtr { #[inline] fn get(&self) -> *mut f32 { self.0 } }

/// base[r*width..(r+1)*width] and the same rows of every copy := base + Σ_k (copy_k - base) (worker
/// order), or divided by k^MERGE_POW over the k copies that changed the element (gru.rs's merge_span),
/// for every row r of `rows`; rows in parallel (each element's sum has a fixed order).
fn merge_rows(base: &mut [f32], copies: &mut [&mut Vec<f32>], rows: &[usize], width: usize, div: &[f32]) {
    let bp = SPtr(base.as_mut_ptr());
    let cps: Vec<SPtr> = copies.iter_mut().map(|c| SPtr(c.as_mut_ptr())).collect();
    rows.par_chunks(64).for_each(|ch| {
        for &r in ch {
            for p in r * width..(r + 1) * width {
                // SAFETY: rows are distinct, so every element is touched by one task only
                unsafe {
                    let b = *bp.get().add(p);
                    let s = if !div.is_empty() {
                        let (mut dd, mut k) = (0.0f32, 0u32);
                        for c in &cps {
                            let dw = *c.get().add(p) - b;
                            if dw != 0.0 { dd += dw; k += 1; }
                        }
                        if k > 0 { b + dd / div[k as usize] } else { b }
                    } else {
                        let mut s = b;
                        for c in &cps { s += *c.get().add(p) - b; }
                        s
                    };
                    *bp.get().add(p) = s;
                    for c in &cps { *c.get().add(p) = s; }
                }
            }
        }
    });
}

/// One logical worker of an epoch: its users, its copy of the item rows and of the dense weights.
struct Wk {
    sp: Sp, w: Vec<f32>, dw: Vec<f32>, b: Blk,
    users: Vec<usize>, qpos: usize,
    cur: usize, ord: Vec<usize>, pos: usize,
    touched: Vec<usize>,
    rows: usize,
    loss: f64, se: f64, nrow: u64,
}

impl Wk {
    /// One round: whole blocks until >= BATCH target rows (or no users left). False when idle.
    fn round(&mut self, net: &Net, tr: &Tr, up: SPtr, ub: SPtr, ufirst: &[i16], epoch: usize, lr: f32) -> bool {
        let c = net.cfg;
        let (f, kc) = (c.n_feat, c.n_class);
        self.dw.fill(0.0);
        self.rows = 0;
        self.touched.clear();
        while self.rows < c.batch {
            if self.cur == NONE || self.pos == self.ord.len() {
                self.cur = NONE;
                while self.qpos < self.users.len() {
                    let u = self.users[self.qpos];
                    self.qpos += 1;
                    if tr.offs[u + 1] > tr.offs[u] {
                        user_order(&mut self.ord, tr.dates, tr.items, tr.offs[u], tr.offs[u + 1], &mut user_rng(c.seed, epoch, u));
                        self.cur = u;
                        self.pos = 0;
                        break;
                    }
                }
                if self.cur == NONE { break; }
            }
            let u = self.cur;
            let (j0, j1) = (self.pos, self.ord.len().min(self.pos + c.block));
            net.fill_train(&mut self.b, tr, &self.ord, j0, j1, ufirst[u]);
            // SAFETY: the users of different workers are disjoint, so are their p_u, b_u rows
            // NO_PU / NO_BU: empty rows (the arrays are not allocated)
            let (fu, ku) = (if c.no_pu { 0 } else { f }, if c.no_bu { 0 } else { kc });
            let (pu, bu) = unsafe {
                (std::slice::from_raw_parts_mut(up.get().add(u * fu), fu), std::slice::from_raw_parts_mut(ub.get().add(u * ku), ku))
            };
            let (lo, se) = net.train_block(&self.w, &mut self.sp, pu, bu, &mut self.b, &mut self.dw, tr, lr);
            self.loss += lo;
            self.se += se;
            self.nrow += (j1 - j0) as u64;
            self.touched.extend_from_slice(&self.b.k_item);
            self.touched.extend_from_slice(&self.b.t_item);
            self.rows += j1 - j0;
            self.pos = j1;
        }
        self.rows > 0
    }
}

impl TfmModel {
    fn tr_view<'a>(tr: &'a Dataset, offs: &'a [usize]) -> Tr<'a> {
        Tr { items: tr.item_idxs.as_slice().unwrap(), dates: tr.dates.as_slice().unwrap(),
             raw: tr.raw_ratings.as_slice().unwrap(), resid: tr.residuals.as_slice().unwrap(), offs }
    }

    /// Adam (AdamW decay, warmup, bias correction) on the dense weights with the summed gradient `g` of
    /// `nrows` target rows.
    fn adam(&mut self, g: &mut [f32], nrows: usize) {
        let c = self.net.cfg;
        let inv = 1.0 / nrows.max(1) as f32;
        g.iter_mut().for_each(|v| *v *= inv);
        if c.clip_t > 0.0 {
            let gn = g.iter().map(|v| v * v).sum::<f32>().sqrt();
            if gn > c.clip_t { let s = c.clip_t / gn; g.iter_mut().for_each(|v| *v *= s); }
        }
        self.step += 1;
        let t = self.step as f64;
        let warm = if c.warmup > 0 { (t / c.warmup as f64).min(1.0) } else { 1.0 };
        let lr = (c.lr_t as f64 * self.epoch_lr_t as f64 * warm) as f32;
        let bc1 = (1.0 - 0.9f64.powf(t)) as f32;
        let bc2 = (1.0 - 0.999f64.powf(t)) as f32;
        for p in 0..self.w.len() {
            let gp = g[p];
            if !gp.is_finite() { continue; }
            self.am[p] = 0.9 * self.am[p] + 0.1 * gp;
            self.av[p] = 0.999 * self.av[p] + 0.001 * gp * gp;
            let mh = self.am[p] / bc1;
            let vh = self.av[p] / bc2;
            self.w[p] -= lr * (mh / (vh.sqrt() + 1e-8) + c.wd_t * self.w[p]);
        }
    }

    /// One epoch of the deterministic multi-worker scheme (see the header).
    fn fit_epoch_sync(&mut self, tr: &Dataset, epoch: usize) -> (f64, f64, u64, usize) {
        let c = self.net.cfg;
        let offs = calc_user_offsets(tr);
        let trv = Self::tr_view(tr, offs.as_slice().unwrap());
        let users = get_users(tr.n_users, true, c.seed, epoch);
        let users = users.as_slice().unwrap();
        let nw = c.n_work.max(1);
        let bs = users.len().div_ceil(nw).max(1);
        let wlen = self.w.len();
        let mut wk: Vec<Wk> = users.chunks(bs).map(|us| Wk {
            sp: self.sp.clone(), w: self.w.clone(), dw: vec![0.0; wlen], b: Blk::default(),
            users: us.to_vec(), qpos: 0, cur: NONE, ord: Vec::new(), pos: 0, touched: Vec::new(), rows: 0,
            loss: 0.0, se: 0.0, nrow: 0,
        }).collect();
        let (f, d, kc, ni) = (c.n_feat, c.d, c.n_class, tr.n_items);
        let div: Vec<f32> = if c.merge_pow == 0.0 { Vec::new() } else { (0..=wk.len()).map(|k| (k.max(1) as f32).powf(c.merge_pow)).collect() };
        let mut mark = vec![false; ni];
        let mut rows_i: Vec<usize> = Vec::new();
        let mut g = vec![0.0f32; wlen];
        let mut rounds = 0usize;
        let (up, ub) = (SPtr(self.pu.as_mut_ptr()), SPtr(self.bu.as_mut_ptr()));
        let lr = self.epoch_lr;
        loop {
            let net = &self.net;
            let ufirst = &self.ufirst;
            let live: Vec<bool> = wk.par_iter_mut().map(|w| w.round(net, &trv, up, ub, ufirst, epoch, lr)).collect();
            if !live.iter().any(|&x| x) { break; }
            rounds += 1;
            // dense: one Adam step on the summed gradient (worker order)
            g.fill(0.0);
            let mut nrows = 0usize;
            for w in &wk { axpy(&mut g, 1.0, &w.dw); nrows += w.rows; }
            self.adam(&mut g, nrows);
            for w in wk.iter_mut() { w.w.copy_from_slice(&self.w); }
            // sparse item rows touched by any worker
            rows_i.clear();
            for w in &wk {
                for &i in &w.touched { if !mark[i] { mark[i] = true; rows_i.push(i); } }
            }
            for &i in &rows_i { mark[i] = false; }
            { let mut v: Vec<&mut Vec<f32>> = wk.iter_mut().map(|w| &mut w.sp.qi).collect(); merge_rows(&mut self.sp.qi, &mut v, &rows_i, kc * f, &div); }
            { let mut v: Vec<&mut Vec<f32>> = wk.iter_mut().map(|w| &mut w.sp.bi).collect(); merge_rows(&mut self.sp.bi, &mut v, &rows_i, kc, &div); }
            { let mut v: Vec<&mut Vec<f32>> = wk.iter_mut().map(|w| &mut w.sp.ei).collect(); merge_rows(&mut self.sp.ei, &mut v, &rows_i, d, &div); }
        }
        let (loss, se, n) = wk.iter().fold((0.0, 0.0, 0u64), |a, w| (a.0 + w.loss, a.1 + w.se, a.2 + w.nrow));
        (loss, se, n, rounds)
    }

    /// z of every row of `pr` (see the header's causality); keys sorted for `z_for`.
    fn compute_states_impl(&mut self, tr: &Dataset, pr: &MaskedDataset, seed: u64) {
        let c = self.net.cfg;
        let d = c.d;
        let offs = calc_user_offsets(tr);
        let trv = Self::tr_view(tr, offs.as_slice().unwrap());
        let mut keys: Vec<(u32, i16, i32)> = (0..pr.n_ratings).map(|k| (pr.user_idxs[k] as u32, pr.dates[k], pr.item_idxs[k])).collect();
        keys.par_sort_unstable();
        keys.dedup();
        // per user ranges of keys
        let mut starts: Vec<(usize, usize, usize)> = Vec::new();
        let mut a = 0;
        while a < keys.len() {
            let mut b = a + 1;
            while b < keys.len() && keys[b].0 == keys[a].0 { b += 1; }
            starts.push((keys[a].0 as usize, a, b));
            a = b;
        }
        let net = &self.net;
        let (w, sp) = (&self.w, &self.sp);
        let ufirst = &self.ufirst;
        let parts: Vec<Vec<f32>> = starts.par_iter().map_init(Blk::default, |b, &(u, lo, hi)| {
            let mut out = vec![0.0f32; (hi - lo) * d];
            let mut ord = Vec::new();
            if u + 1 < offs.len() && offs[u + 1] > offs[u] {
                let mut rng = StdRng::seed_from_u64(seed ^ (u as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                user_order(&mut ord, trv.dates, trv.items, offs[u], offs[u + 1], &mut rng);
            }
            let tdays: Vec<i16> = ord.iter().map(|&t| trv.dates[t]).collect();
            let first = if u < ufirst.len() { ufirst[u] } else { i16::MAX };
            let ends: Vec<usize> = keys[lo..hi].iter().map(|kk| tdays.partition_point(|&x| x <= kk.1)).collect();
            let mut r0 = 0;
            while r0 < ends.len() {
                let ks0 = ends[r0].saturating_sub(c.win);
                let mut r1 = r0 + 1;
                while r1 < ends.len() && r1 - r0 < c.block && ends[r1] - ks0 <= c.block + c.win { r1 += 1; }
                let ke = ends[r1 - 1];
                // LAYERS >= 2: (LAYERS - 1) W more lookback tokens (as fill_train), ranges relative to ks
                let ks = ks0.saturating_sub((c.layers - 1) * c.win);
                b.clear();
                b.first = first;
                b.k0 = ks0 - ks;
                        for &t in &ord[ks..ke] {
                    b.k_item.push(trv.items[t] as usize);
                    b.k_rc.push(rclass(trv.raw[t]));
                    b.k_day.push(trv.dates[t]);
                }
                for r in r0..r1 {
                    let (_, day, i) = keys[lo + r];
                    b.t_item.push(i as usize);
                    b.t_day.push(day);
                    b.t_ka.push(ks0.max(ends[r].saturating_sub(c.win)) - ks);
                    b.t_kb.push(ends[r] - ks);
                    b.t_tr.push(NONE);
                }
                b.size(&c);
                net.forward(w, &sp.ei, b);
                out[r0 * d..r1 * d].copy_from_slice(&b.z[..(r1 - r0) * d]);
                r0 = r1;
            }
            out
        }).collect();
        self.pz = parts.concat();
        self.pkey = keys;
    }

    fn z_for(&self, u: usize, i: usize, day: i32) -> Option<&[f32]> {
        let d = self.net.cfg.d;
        let k = self.pkey.binary_search(&(u as u32, day as i16, i as i32)).ok()?;
        Some(&self.pz[k * d..(k + 1) * d])
    }

    fn head_at(&self, u: usize, i: usize, day: i32) -> [f32; NC] {
        let z = self.z_for(u, i, day).expect("tfm: no state for a prediction row (compute_states not run on this set)");
        self.net.head(&self.w, &self.sp, self.pu_of(u), self.bu_of(u), i, z)
    }

    /// p_u of user u (empty with NO_PU).
    fn pu_of(&self, u: usize) -> &[f32] {
        let f = self.net.cfg.n_feat;
        if self.pu.is_empty() { &[] } else { &self.pu[u * f..(u + 1) * f] }
    }

    /// b_{u,k} of user u (empty with NO_BU).
    fn bu_of(&self, u: usize) -> &[f32] {
        let kc = self.net.cfg.n_class;
        if self.bu.is_empty() { &[] } else { &self.bu[u * kc..(u + 1) * kc] }
    }

    fn swap_avg(&mut self) {
        let a = self.avg.as_mut().unwrap();
        std::mem::swap(&mut self.bu, &mut a.bu); std::mem::swap(&mut self.pu, &mut a.pu);
        std::mem::swap(&mut self.sp, &mut a.sp); std::mem::swap(&mut self.w, &mut a.w);
        self.swapped = !self.swapped;
    }

    /// Fold the current params into the running average and swap the average in (as gru.rs).
    fn update_avg(&mut self) {
        self.avg_n += 1;
        match &mut self.avg {
            None => self.avg = Some(Snap { bu: self.bu.clone(), pu: self.pu.clone(), sp: self.sp.clone(), w: self.w.clone() }),
            Some(a) => {
                let k = if self.net.cfg.avg_ema > 0.0 { 1.0 - self.net.cfg.avg_ema } else { 1.0 / self.avg_n as f32 };
                let mix = |a: &mut Vec<f32>, x: &Vec<f32>| a.par_iter_mut().zip(x.par_iter()).for_each(|(a, x)| *a += k * (x - *a));
                mix(&mut a.bu, &self.bu); mix(&mut a.pu, &self.pu);
                mix(&mut a.sp.qi, &self.sp.qi); mix(&mut a.sp.bi, &self.sp.bi); mix(&mut a.sp.ei, &self.sp.ei);
                mix(&mut a.w, &self.w);
            }
        }
        self.swap_avg();
    }

    /// SAVE_TRAIN=1, after the last epoch (with the averaged params if AVG_START): the predictions of the
    /// training set `tr` in its row order (rating scale, as gen_preds_parallel) to <dir>/<name>.<tr>.npy,
    /// causal as a training target (the last W ratings before it in the user's order, same-day order
    /// from the prediction pass's fixed seed), and q_i [I, K·F] to <dir>/<name>.ifeat.<tr>.npy (knnf).
    fn save_train(&self, tr: &Dataset) {
        let (dir, name) = SAVE_TO.get().expect("SAVE_TO not set");
        let t0 = std::time::Instant::now();
        let c = self.net.cfg;
        let (f, kc, d) = (c.n_feat, c.n_class, c.d);
        let offs = calc_user_offsets(tr);
        let trv = Self::tr_view(tr, offs.as_slice().unwrap());
        let seed = c.seed ^ 0xABCD; // the prediction pass's seed (run_model)
        let parts: Vec<Vec<f32>> = (0..tr.n_users).into_par_iter().map_init(Blk::default, |b, u| {
            let (a, e) = (offs[u], offs[u + 1]);
            let mut out = vec![0.0f32; e - a];
            if e == a { return out; }
            let mut ord = Vec::new();
            let mut rng = StdRng::seed_from_u64(seed ^ (u as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            user_order(&mut ord, trv.dates, trv.items, a, e, &mut rng);
            let (pu, bu) = (self.pu_of(u), self.bu_of(u));
            let mut j0 = 0;
            while j0 < ord.len() {
                let j1 = ord.len().min(j0 + c.block);
                self.net.fill_train(b, &trv, &ord, j0, j1, self.ufirst[u]);
                self.net.forward(&self.w, &self.sp.ei, b);
                for j in 0..b.nt {
                    let (t, i) = (b.t_tr[j], b.t_item[j]);
                    let s = self.net.head(&self.w, &self.sp, pu, bu, i, &b.z[j * d..(j + 1) * d]);
                    let p = if kc == 1 { s[0] } else { let pr = softmax5(s); (0..NC).map(|k| (k + 1) as f32 * pr[k]).sum() };
                    out[t - a] = p + (trv.raw[t] as f32 - trv.resid[t]);
                }
                j0 = j1;
            }
            out
        }).collect();
        let preds = ndarray::Array1::from_vec(parts.concat());
        assert_eq!(preds.len(), tr.n_ratings);
        let se: f64 = preds.iter().zip(tr.raw_ratings.iter()).map(|(p, &r)| { let x = p.clamp(1.0, 5.0) as f64 - r as f64; x * x }).sum();
        ndarray_npy::write_npy(format!("{dir}/{name}.{}.npy", tr.name), &preds).unwrap();
        let q = ndarray::Array2::from_shape_vec((tr.n_items, kc * f), self.sp.qi.clone()).unwrap();
        ndarray_npy::write_npy(format!("{dir}/{name}.ifeat.{}.npy", tr.name), &q).unwrap();
        teeln!("  {}SAVE_TRAIN: {name}.{} (in-sample RMSE {:.5}, clipped) and {name}.ifeat.{} [{} x {}] written ({:.1}s)", ptag(),
               tr.name, (se / tr.n_ratings.max(1) as f64).sqrt(), tr.name, tr.n_items, kc * f, t0.elapsed().as_secs_f32());
    }

    /// Loss of user u's training ratings in `ord`, forward only, blocks of `block` targets.
    fn user_loss(&self, tr: &Tr, u: usize, ord: &[usize], block: usize, b: &mut Blk) -> f64 {
        let mut loss = 0.0;
        let mut j0 = 0;
        while j0 < ord.len() {
            let j1 = ord.len().min(j0 + block);
            self.net.fill_train(b, tr, ord, j0, j1, self.ufirst[u]);
            self.net.forward(&self.w, &self.sp.ei, b);
            loss += self.net.head_err(&self.w, &self.sp, self.pu_of(u), self.bu_of(u), b, tr).0;
            j0 = j1;
        }
        loss
    }

    /// GRADCHECK=1: analytic dense gradient (blocks of 16 targets) of 6 users vs central finite
    /// differences of the loss (blocks of 1000), per parameter block; then e_i from one SGD step.
    fn grad_check(&mut self, tr: &Dataset) {
        let offs = calc_user_offsets(tr);
        let trv = Self::tr_view(tr, offs.as_slice().unwrap());
        let us: Vec<usize> = (0..tr.n_users).filter(|&u| (30..=120).contains(&(offs[u + 1] - offs[u]))).take(6).collect();
        assert!(us.len() == 6, "gradcheck: not enough users");
        let c0 = self.net.cfg;
        let (d, kc, ff) = (c0.d, c0.n_class, c0.ffn);
        let l = self.net.lay;
        // non-degenerate point: larger O, q; random w_b, rb, null slot, LN γ/β, biases
        let mut rng = StdRng::seed_from_u64(7);
        let nrm = Normal::<f32>::new(0.0, 1.0).unwrap();
        for p in l.o..l.ob { self.w[p] *= 30.0; }
        for v in self.sp.qi.iter_mut() { *v *= 30.0; }
        for (a, b, s, off) in [(l.ob, l.ob + kc * d, 0.1, 0.0), (l.rb, l.o, 0.3, 0.0), (l.kn, l.wo, 0.3, 0.0),
                               (l.g1, l.g1 + d, 0.2, 1.0), (l.c1, l.c1 + d, 0.1, 0.0), (l.g2, l.g2 + d, 0.2, 1.0),
                               (l.c2, l.c2 + d, 0.1, 0.0), (l.bq, l.bq + d, 0.1, 0.0), (l.bo, l.bo + d, 0.1, 0.0),
                               (l.b1, l.b1 + ff, 0.1, 0.0), (l.b2, l.b2 + d, 0.1, 0.0)] {
            for p in a..b { self.w[p] = off + s * nrm.sample(&mut rng); }
        }
        for sl in self.net.sl.clone() {
            for (a, b, s, off) in [(sl.rb, sl.end, 0.3, 0.0), (sl.kn, sl.wo, 0.3, 0.0), (sl.g1, sl.g1 + d, 0.2, 1.0),
                                   (sl.c1, sl.c1 + d, 0.1, 0.0), (sl.g2, sl.g2 + d, 0.2, 1.0), (sl.c2, sl.c2 + d, 0.1, 0.0),
                                   (sl.bq, sl.bq + d, 0.1, 0.0), (sl.bo, sl.bo + d, 0.1, 0.0), (sl.b1, sl.b1 + ff, 0.1, 0.0),
                                   (sl.b2, sl.b2 + d, 0.1, 0.0)] {
                for p in a..b { self.w[p] = off + s * nrm.sample(&mut rng); }
            }
        }
        for p in l.tp..l.tp + d * NT { self.w[p] *= 10.0; }
        for v in self.pu.iter_mut() { *v = 0.1 * nrm.sample(&mut rng); }
        let saved = self.net.cfg;
        let mut c = saved;
        c.lr_i = 0.0; c.lr_ib = 0.0; c.lr_u = 0.0; c.lr_ub = 0.0; c.lr_e = 0.0; c.reg_e = 0.0; c.err_clip = 0.0;
        c.block = 16;
        self.net.cfg = c;
        let epoch = 1;
        let orders: Vec<(usize, Vec<usize>)> = us.iter().map(|&u| {
            let mut o = Vec::new();
            user_order(&mut o, trv.dates, trv.items, offs[u], offs[u + 1], &mut user_rng(c.seed, epoch, u));
            (u, o)
        }).collect();
        // analytic: one worker over the 6 users
        let run = |m: &mut TfmModel, lr: f32| -> Vec<f32> {
            let mut w = Wk { sp: m.sp.clone(), w: m.w.clone(), dw: vec![0.0; m.w.len()], b: Blk::default(),
                             users: us.clone(), qpos: 0, cur: NONE, ord: Vec::new(), pos: 0, touched: Vec::new(), rows: 0,
                             loss: 0.0, se: 0.0, nrow: 0 };
            let mut nc = m.net.cfg; nc.batch = usize::MAX; m.net.cfg = nc;
            let (up, ub) = (SPtr(m.pu.as_mut_ptr()), SPtr(m.bu.as_mut_ptr()));
            w.round(&m.net, &trv, up, ub, &m.ufirst, epoch, lr);
            m.sp = w.sp;
            w.dw
        };
        let dw = run(self, 1.0);
        let mut bb = Blk::default();
        let mut loss = |m: &TfmModel| orders.iter().map(|(u, o)| m.user_loss(&trv, *u, o, 1000, &mut bb)).sum::<f64>();
        teeln!("gradcheck: users {:?}, {} target rows, loss {:.4} ({})", us, orders.iter().map(|o| o.1.len()).sum::<usize>(), loss(self),
               if kc > 1 { "CE" } else { "0.5 e²" });
        {
            // the blocking must not change the forward: loss with blocks of 1, 16 (the analytic pass) and 1000
            let lb = |blk: usize| orders.iter().map(|(u, o)| self.user_loss(&trv, *u, o, blk, &mut Blk::default())).sum::<f64>();
            let (l1, l16, l1000) = (lb(1), lb(16), lb(1000));
            teeln!("gradcheck: loss with blocks of 1 / 16 / 1000 targets: {l1:.6} / {l16:.6} / {l1000:.6}");
        }
        let eps: f32 = ev("EPS", 1e-2);
        let step: usize = ev("GC_STEP", 1);
        let blocks = [("e_rtg", l.er, l.tp), ("time proj T", l.tp, l.wq), ("W_q, b_q", l.wq, l.wk), ("W_k", l.wk, l.wv),
                      ("W_v", l.wv, l.kn), ("null k, v", l.kn, l.wo), ("W_o, b_o", l.wo, l.g1), ("LN1", l.g1, l.w1),
                      ("FFN", l.w1, l.g2), ("LN2", l.g2, l.rb), ("rel bias", l.rb, l.o), ("O", l.o, l.ob), ("w_b", l.ob, l.len)];
        // the self layers: "S" (the first), "S2", "S3", ...
        let mut sblocks: Vec<(String, usize, usize)> = Vec::new();
        for (li, sl) in self.net.sl.iter().enumerate() {
            let t = if li == 0 { "S".to_string() } else { format!("S{}", li + 1) };
            for (nm, a, b) in [("W_q, b_q", sl.wq, sl.wk), ("W_k", sl.wk, sl.wv), ("W_v", sl.wv, sl.kn), ("null k, v", sl.kn, sl.wo),
                               ("W_o, b_o", sl.wo, sl.g1), ("LN_a", sl.g1, sl.w1), ("FFN", sl.w1, sl.g2), ("LN_b", sl.g2, sl.rb),
                               ("rel bias", sl.rb, sl.end)] {
                sblocks.push((format!("{t} {nm}"), a, b));
            }
        }
        for (name, a, b) in blocks.into_iter().map(|(n, a, b)| (n.to_string(), a, b)).chain(sblocks) {
            if b <= a { continue; } // O with NO_O=1
            let mut rels: Vec<f64> = Vec::new();
            let (mut num2, mut diff2) = (0.0f64, 0.0f64);
            for p in (a..b).step_by(step) {
                let w0 = self.w[p];
                self.w[p] = w0 + eps; let lp = loss(self);
                self.w[p] = w0 - eps; let lm = loss(self);
                self.w[p] = w0;
                let num = (lp - lm) / (2.0 * eps as f64);
                let ana = dw[p] as f64;
                rels.push((num - ana).abs() / (num.abs() + ana.abs() + 1e-2));
                num2 += num * num;
                diff2 += (num - ana) * (num - ana);
            }
            rels.sort_by(|x, y| x.partial_cmp(y).unwrap());
            let q = |fr: f64| rels[((rels.len() - 1) as f64 * fr) as usize];
            teeln!("gradcheck {name:>12} ({:5} elems): |num| {:.3e}, rel L2 diff {:.2e}, rel err median {:.2e} p90 {:.2e} max {:.2e}",
                   rels.len(), num2.sqrt(), (diff2 / num2.max(1e-30)).sqrt(), q(0.5), q(0.9), q(1.0));
        }
        // e_i: one round with only the e_i step on (lr 1e-4, no reg): analytic grad = -Δe/lr
        let lr = 1e-4f32;
        let mut c2 = self.net.cfg; c2.lr_e = lr; self.net.cfg = c2;
        let e0 = self.sp.ei.clone();
        let sp0 = self.sp.clone();
        run(self, 1.0);
        let ana: Vec<f64> = self.sp.ei.iter().zip(&e0).map(|(a, b)| (*b as f64 - *a as f64) / lr as f64).collect();
        self.sp = sp0;
        let mut c3 = self.net.cfg; c3.lr_e = 0.0; self.net.cfg = c3;
        let mut touched: Vec<usize> = orders.iter().flat_map(|(_, o)| o.iter().map(|&t| trv.items[t] as usize)).collect();
        touched.sort_unstable(); touched.dedup();
        let mut rels: Vec<f64> = Vec::new();
        let (mut num2, mut diff2) = (0.0f64, 0.0f64);
        for (nn, &i) in touched.iter().enumerate() {
            if nn % 3 != 0 { continue; }
            for cc in [0, d / 2] {
                let p = i * d + cc;
                let v0 = self.sp.ei[p];
                self.sp.ei[p] = v0 + eps; let lp = loss(self);
                self.sp.ei[p] = v0 - eps; let lm = loss(self);
                self.sp.ei[p] = v0;
                let num = (lp - lm) / (2.0 * eps as f64);
                rels.push((num - ana[p]).abs() / (num.abs() + ana[p].abs() + 1e-2));
                num2 += num * num;
                diff2 += (num - ana[p]) * (num - ana[p]);
            }
        }
        rels.sort_by(|x, y| x.partial_cmp(y).unwrap());
        let q = |fr: f64| rels[((rels.len() - 1) as f64 * fr) as usize];
        teeln!("gradcheck {:>12} ({:5} elems): |num| {:.3e}, rel L2 diff {:.2e}, rel err median {:.2e} p90 {:.2e} max {:.2e}",
               "e_i", rels.len(), num2.sqrt(), (diff2 / num2.max(1e-30)).sqrt(), q(0.5), q(0.9), q(1.0));
        self.net.cfg = saved;
    }
}

impl Regressor for TfmModel {
    type Config = TfmConfig;

    fn new(tr: &Dataset, _pr: &MaskedDataset, cfg: Self::Config) -> Self {
        for t in 1..tr.n_ratings {
            if tr.user_idxs[t] == tr.user_idxs[t - 1] {
                assert!(tr.dates[t] >= tr.dates[t - 1], "'{}' is not (user, date)-sorted at {t}", tr.name);
            }
        }
        let (f, d, kc, ff) = (cfg.n_feat, cfg.d, cfg.n_class, cfg.ffn);
        let mut ck = [0.0f32; NC];
        if kc > 1 {
            assert!(tr.raw_ratings.iter().zip(tr.residuals.iter()).all(|(&r, &y)| r as f32 == y),
                    "CE=1 needs --target rtg (residuals = ratings)");
            let mut cnt = [0u64; NC];
            for &r in tr.raw_ratings.iter() { cnt[rclass(r)] += 1; }
            let tot: u64 = cnt.iter().sum();
            for c in 0..NC { ck[c] = (cnt[c].max(1) as f64 / tot as f64).ln() as f32; }
            teeln!("{}CE: softmax over ratings 1..5, c_k = ln freq = {:?} (fixed)", ptag(), ck);
        } else {
            ck[0] = calc_gbias(tr);
        }
        let net = Net::new(cfg, ck);
        let l = net.lay;
        let mut rng = StdRng::seed_from_u64(cfg.seed);
        let mut randv = |n: usize, s: f32| -> Vec<f32> {
            if s == 0.0 { return vec![0.0; n]; }
            let dist = Normal::<f32>::new(0.0, s).unwrap();
            (0..n).map(|_| dist.sample(&mut rng)).collect()
        };
        let qi = randv(tr.n_items * kc * f, cfg.sigma_i);
        let ei = randv(tr.n_items * d, cfg.sigma_e);
        let mut w = vec![0.0f32; net.wlen];
        let mut put = |w: &mut Vec<f32>, a: usize, n: usize, s: f32| { w[a..a + n].copy_from_slice(&randv(n, s)); };
        let sd = 1.0 / (d as f32).sqrt();
        put(&mut w, l.er, 5 * d, cfg.sigma_e);
        put(&mut w, l.tp, d * NT, 0.02);
        put(&mut w, l.wq, d * d, sd); put(&mut w, l.wk, d * d, sd); put(&mut w, l.wv, d * d, sd); put(&mut w, l.wo, d * d, sd);
        put(&mut w, l.w1, ff * d, (2.0 / d as f32).sqrt());
        put(&mut w, l.w2, d * ff, 0.5 / (ff as f32).sqrt());
        if !cfg.no_o { put(&mut w, l.o, f * d, cfg.sigma_o); }
        w[l.g1..l.g1 + d].fill(1.0);
        // NO_O: z enters the head as is, so LN2's γ starts at the scale O z had (SIGMA_O sqrt D)
        w[l.g2..l.g2 + d].fill(if cfg.no_o { cfg.sigma_o * (d as f32).sqrt() } else { 1.0 });
        for (li, &sl) in net.sl.iter().enumerate() {
            // each self-attention layer: own RNG stream, so the rest starts as with fewer layers
            let mut rng2 = StdRng::seed_from_u64(cfg.seed ^ 0x5E1F_A77E_0000_0002 ^ ((li as u64) << 40));
            let mut put2 = |w: &mut Vec<f32>, a: usize, n: usize, s: f32| {
                let dist = Normal::<f32>::new(0.0, s).unwrap();
                for v in &mut w[a..a + n] { *v = dist.sample(&mut rng2); }
            };
            put2(&mut w, sl.wq, d * d, sd); put2(&mut w, sl.wk, d * d, sd); put2(&mut w, sl.wv, d * d, sd); put2(&mut w, sl.wo, d * d, sd);
            put2(&mut w, sl.w1, ff * d, (2.0 / d as f32).sqrt());
            put2(&mut w, sl.w2, d * ff, 0.5 / (ff as f32).sqrt());
            w[sl.g1..sl.g1 + d].fill(1.0);
            w[sl.g2..sl.g2 + d].fill(1.0);
        }
        let offs = calc_user_offsets(tr);
        let ufirst = (0..tr.n_users).map(|u| if offs[u + 1] > offs[u] { tr.dates[offs[u]] } else { i16::MAX }).collect();
        let wlen = w.len();
        Self {
            net, bu: if cfg.no_bu { Vec::new() } else { vec![0.0; tr.n_users * kc] },
            pu: if cfg.no_pu { Vec::new() } else { vec![0.0; tr.n_users * f] },
            sp: Sp { qi, bi: vec![0.0; tr.n_items * kc], ei }, w, am: vec![0.0; wlen], av: vec![0.0; wlen], step: 0,
            epoch_lr: 1.0, epoch_lr_t: 1.0, ufirst, pkey: Vec::new(), pz: Vec::new(),
            avg: None, avg_n: 0, swapped: false,
        }
    }

    fn n_epochs(&self) -> usize { self.net.cfg.n_epochs }

    fn predict(&self, u: usize, i: usize, day: i32) -> f32 {
        let s = self.head_at(u, i, day);
        if self.net.cfg.n_class == 1 { return s[0]; }
        let p = softmax5(s);
        (0..NC).map(|c| (c + 1) as f32 * p[c]).sum()
    }

    fn n_subscores(&self) -> usize { 3 }

    fn subscore_names(&self) -> Vec<String> { ["bias", "mf", "tfm"].iter().map(|s| s.to_string()).collect() }

    /// bias = μ + b_u + b_i (NO_BU: no b_u), mf = q_i · p_u (NO_PU: 0), tfm = w_b · z + q_i · O z (NO_O=1: q_i · z) (K = 1 only).
    fn predict_subscores(&self, u: usize, i: usize, day: i32) -> ndarray::Array1<f32> {
        let (f, d, l) = (self.net.cfg.n_feat, self.net.cfg.d, self.net.lay);
        let z = self.z_for(u, i, day).expect("tfm: no state for a prediction row");
        let bias = self.net.ck[0] + self.bu_of(u).first().copied().unwrap_or(0.0) + self.sp.bi[i];
        let mut tf = dot(&self.w[l.ob..l.ob + d], z);
        let mut mf = 0.0f32;
        for k in 0..f {
            let q = self.sp.qi[i * f + k];
            if !self.pu.is_empty() { mf += q * self.pu[u * f + k]; } // NO_PU: mf = 0
            tf += q * if self.net.cfg.no_o { z[k] } else { dot(&self.w[l.o + k * d..l.o + (k + 1) * d], z) };
        }
        ndarray::Array1::from_vec(vec![bias, mf, tf])
    }

    fn fit_epoch(&mut self, tr: &Dataset, _pr: &MaskedDataset, epoch: usize) {
        if ev("GRADCHECK", 0usize) > 0 { self.grad_check(tr); std::process::exit(0); }
        let c = self.net.cfg;
        if self.swapped { self.swap_avg(); }
        self.epoch_lr = c.lr_decay.powi(epoch as i32 - 1);
        self.epoch_lr_t = c.t_decay.powi(epoch as i32 - 1);
        let t0 = std::time::Instant::now();
        let (loss, se, n, rounds) = self.fit_epoch_sync(tr, epoch);
        let t_train = t0.elapsed().as_secs_f32();
        let nf = |v: &[f32]| v.par_iter().filter(|x| !x.is_finite()).count();
        let bad = [("b_u", nf(&self.bu)), ("p_u", nf(&self.pu)), ("q_i", nf(&self.sp.qi)), ("b_i", nf(&self.sp.bi)),
                   ("e_i", nf(&self.sp.ei)), ("W", nf(&self.w))];
        if bad.iter().any(|&(_, k)| k > 0) {
            let s: Vec<String> = bad.iter().filter(|&&(_, k)| k > 0).map(|(nm, k)| format!("{nm} {k}")).collect();
            teeln!("ABORT: non-finite parameters after epoch {epoch} (train {t_train:.1}s): {}", s.join(", "));
            if gru::ph() > 0 { panic!("{}non-finite parameters", ptag()); }
            if let Some(mut f) = crate::LOG_FILE.lock().unwrap().take() { use std::io::Write; let _ = f.flush(); }
            std::process::exit(3);
        }
        let l = self.net.lay;
        let nrm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
        let rowmax = |v: &[f32], w: usize| v.chunks(w.max(1)).map(nrm).fold(0.0f32, f32::max);
        let fit = if c.n_class > 1 { format!("train CE {:.5}", loss / n.max(1) as f64) } else { format!("train RMSE {:.5}", (se / n.max(1) as f64).sqrt()) };
        let warm = if c.warmup > 0 { (self.step as f64 / c.warmup as f64).min(1.0) } else { 1.0 };
        teeln!("  {}epoch {epoch}: train {t_train:.1}s, {fit} (running, {n} rows), {rounds} rounds, adam step {} lr_t {:.2e}, sgd lr x{:.3}", ptag(),
               self.step, c.lr_t as f64 * self.epoch_lr_t as f64 * warm, self.epoch_lr);
        teeln!("  {}diag: |W_qkvo| {:.3} {:.3} {:.3} {:.3} |FFN| {:.3} |T| {:.3} |rb| {:.3} |null| {:.3} |e_r| {:.3} |O| {:.3} |w_b| {:.3}; max|q_i| {:.3} max|e_i| {:.3} max|p_u| {:.3}", ptag(),
               nrm(&self.w[l.wq..l.bq]), nrm(&self.w[l.wk..l.wv]), nrm(&self.w[l.wv..l.kn]), nrm(&self.w[l.wo..l.bo]),
               nrm(&self.w[l.w1..l.g2]), nrm(&self.w[l.tp..l.wq]), nrm(&self.w[l.rb..l.o]), nrm(&self.w[l.kn..l.wo]),
               nrm(&self.w[l.er..l.tp]), nrm(&self.w[l.o..l.ob]), nrm(&self.w[l.ob..l.len]),
               rowmax(&self.sp.qi, c.n_feat), rowmax(&self.sp.ei, c.d), rowmax(&self.pu, c.n_feat));
        if ev("RB_LOG", 0usize) == 1 {
            let nb = c.n_bucket;
            for h in 0..c.n_head {
                let r: Vec<String> = self.w[l.rb + h * (nb + 1)..l.rb + (h + 1) * (nb + 1)].iter().map(|v| format!("{v:.2}")).collect();
                teeln!("  {}rb head {h}: {}", ptag(), r.join(" "));
            }
        }
        if c.avg_start > 0 && epoch >= c.avg_start {
            self.update_avg();
            teeln!("  {}avg: {} epochs folded in", ptag(), self.avg_n);
        }
        if epoch == c.n_epochs && save_train() { self.save_train(tr); }
    }
}

impl SeqModel for TfmModel {
    fn log_scheme(cfg: &TfmConfig) {
        teeln!("training: {} logical workers x >= {} target rows per round, dense Adam on the summed gradient, item rows merged {} (deterministic)",
               cfg.n_work, cfg.batch, match cfg.merge_pow { p if p == 0.0 => "sum".to_string(), p if p == 1.0 => "mean".to_string(), p => format!("sum / k^{p}") });
        teeln!("same-day order: {}", if gru::DAY_SORT.load(std::sync::atomic::Ordering::Relaxed) { "movie id (DAY_SORT=1)" } else { "shuffled" });
    }
    fn n_class(cfg: &TfmConfig) -> usize { cfg.n_class }
    fn with_epochs(mut cfg: TfmConfig, n: usize) -> TfmConfig { cfg.n_epochs = n; cfg }
    fn epochs_of(cfg: &TfmConfig) -> usize { cfg.n_epochs }
    fn seed(cfg: &TfmConfig) -> u64 { cfg.seed }
    fn compute_states(&mut self, tr: &Dataset, pr: &MaskedDataset, seed: u64) { self.compute_states_impl(tr, pr, seed) }
    fn raw_rmse(&mut self, tr: &Dataset, prm: &MaskedDataset, pr: &Dataset, seed: u64) -> Option<f64> {
        if !self.swapped { return None; }
        self.swap_avg();
        self.compute_states_impl(tr, prm, seed);
        let r = rmse_from_preds(&gen_preds_parallel(&*self, pr), pr);
        self.swap_avg();
        Some(r)
    }
    fn class_cols(&self, ds: &Dataset) -> Vec<ndarray::Array1<f32>> {
        let probs: Vec<[f32; NC]> = (0..ds.n_ratings).into_par_iter().map(|j| {
            softmax5(self.head_at(ds.user_idxs[j] as usize, ds.item_idxs[j] as usize, ds.dates[j] as i32))
        }).collect();
        (0..NC - 1).map(|k| ndarray::Array1::from_iter(probs.iter().map(|p| 1.0 + 4.0 * p[k]))).collect()
    }
}

/// The config from the knobs (see the header).
pub fn config(args: &LabArgs) -> TfmConfig {
    gru::DAY_SORT.store(ev("DAY_SORT", 0) == 1, std::sync::atomic::Ordering::Relaxed);
    let ce = ev("CE", 0usize) == 1;
    assert!(!ce || !gru::subscores(), "SUBSCORES=1 is for the squared model only (use CLASS_COLS=1 with CE=1)");
    assert!(ce || !gru::class_cols(), "CLASS_COLS=1 needs CE=1");
    let d: usize = ev("D", 32);
    let lr_decay: f32 = ev("LR_DECAY", 0.95);
    TfmConfig {
        n_feat: ev("NFEAT", 100),
        d,
        n_head: ev("NHEAD", 4),
        win: ev("W", 64usize).max(1),
        ffn: ev("FFN", 2 * d),
        n_bucket: ev("NBUCKET", 24),
        block: ev("BLOCK", 256usize).max(1),
        batch: ev("BATCH", 512usize).max(1),
        n_work: ev("NWORK", 16usize).max(1),
        n_epochs: ev("EPOCHS", if args.sampled() { 2 } else { 20 }),
        seed: ev("SEED", 64),
        lr_u: ev("LR_U", 0.003), lr_i: ev("LR_I", 0.0072),
        lr_ub: ev("LR_UB", 0.006), lr_ib: ev("LR_IB", 0.0072),
        reg_u: ev("REG_U", 0.04), reg_i: ev("REG_I", 0.007),
        lr_e: ev("LR_E", 0.002), reg_e: ev("REG_E", 0.01),
        lr_decay,
        lr_t: ev("LR_T", 1e-3), warmup: ev("WARMUP", 1000), t_decay: ev("T_DECAY", lr_decay),
        wd_t: ev("REG_T", 0.0), clip_t: ev("CLIP_T", 0.0),
        err_clip: ev("ERR_CLIP", 0.0),
        sigma_i: ev("SIGMA_I", 0.005), sigma_e: ev("SIGMA_E", 0.1), sigma_o: ev("SIGMA_O", 0.01),
        avg_start: ev("AVG_START", 0), avg_ema: ev("AVG_EMA", 0.0),
        merge_pow: if has_knob("MERGE_POW") { ev("MERGE_POW", 0.0f32) } else {
            match ev("MERGE", String::from("sum")).as_str() {
                "sum" => 0.0, "mean" => 1.0, "sqrt" => 0.5, m => panic!("MERGE={m}: sum, sqrt or mean (or MERGE_POW=a)"),
            }
        },
        n_class: if ce { NC } else { 1 },
        layers: { let n: usize = ev("LAYERS", 1); assert!(n >= 1, "LAYERS must be >= 1"); n },
        no_o: {
            let no_o = ev("NO_O", 0usize) == 1;
            assert!(!no_o || ev("NFEAT", 100usize) == d, "NO_O=1 needs NFEAT == D (q_i · (p_u + z)): NFEAT {} D {d}", ev("NFEAT", 100usize));
            no_o
        },
        no_pu: ev("NO_PU", 0usize) == 1,
        no_bu: ev("NO_BU", 0usize) == 1,
    }
}

/// Both phases (phase 2 with --final), through gru.rs's drivers.
pub fn run(cfg: TfmConfig, args: &LabArgs, split: Split, prog: &str) {
    if save_train() {
        assert!(has_knob("EPOCHS") || args.sampled(), "SAVE_TRAIN=1 needs EPOCHS (written after the last epoch)");
        let _ = SAVE_TO.set((split.preds_dir.to_string(), args.name.clone()));
    }
    gru::run_model::<TfmModel>(cfg, args, split, prog);
}
