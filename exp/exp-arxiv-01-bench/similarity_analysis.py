#!/usr/bin/env python3
"""
similarity_analysis.py — Spectral similarity: MelTF vs STFT+Mel, MFCCT vs MFCC
=================================================================================
Paper : NDFT as Matrix Multiplication: Efficient Single-Stage Audio
        Frontends for Modern Accelerators
Author: Augusto Camargo — Universidade de São Paulo

For each audio file (durations 1–160 s), computes the feature matrices of
each frontend pair and measures how similar their outputs are, frame-by-frame.

Frontend implementations are copied EXACTLY from the benchmark scripts:
  - MelTF, STFT+Mel  : benchmark_v2_melt.py
  - MFCCT, MFCC      : benchmark_v2_mfcct.py

Fastest-backend reference table (per machine, sum of median_ms across 8 durations):
  Machine    Frontend   Fastest backend    Rationale
  ─────────────────────────────────────────────────────────────────────────
  M4 Pro     MelTF      PyTorch MPS        3.139 ms total  (MLX: 3.157)
  M4 Pro     STFT+Mel   MLX GPU            3.703 ms total
  M4 Pro     MFCCT      PyTorch MPS        3.366 ms total  (MLX: 3.373)
  M4 Pro     MFCC       MLX GPU            3.930 ms total
  H100       MelTF      PyTorch CUDA       0.459 ms total
  H100       STFT+Mel   PyTorch CUDA       0.643 ms total
  V100       MelTF      PyTorch CUDA       1.474 ms total
  V100       STFT+Mel   PyTorch CUDA       1.964 ms total
  A18 Pro    MelTF      PyTorch MPS        6.486 ms total
  A18 Pro    STFT+Mel   PyTorch MPS       18.260 ms total

NOTE: All backends (MPS, CUDA, MLX, NumPy) implement the same float32
arithmetic. The mathematical output is identical regardless of execution
target (modulo float32 rounding, which is negligible). This script runs
the NumPy path — output is bit-compatible with every other backend.

── Anchor comparisons (interpret the cosine_mean for MelTF vs STFT+Mel) ──────

For each clip we compute four comparisons so the raw number is interpretable:

  self       MelTF(clip) vs MelTF(clip)
             Upper bound — identical representations → cosine = 1.000

  method     MelTF(clip) vs STFT+Mel(clip)        ← the comparison of interest
             Same audio, different frontend.

  param      STFT+Mel(clip, F_MAX=7600) vs STFT+Mel(clip, F_MAX=7550)
             Same frontend, tiny parameter shift (~0.67 %).
             Calibrates how sensitive cosine is to small config changes.

  cross      MelTF(clip_A, first N frames) vs STFT+Mel(clip_B, last N frames)
             Different speech content (clip_A starts at t=0, clip_B ends at
             t=160 s; same recording but ~159 s apart — distinct phonetic
             content). Lower bound: unrelated-content baseline.

Reading the table:
  self ≥ method ≥ param  →  MelTF and STFT+Mel differ less than a 0.67 % param shift
  method >> cross        →  the similarity is content-specific, not trivially high

Metrics (frame-level, per audio file):
  - cosine_mean   : mean cosine similarity across frames  (1 = identical)
  - cosine_p5     : 5th-percentile cosine similarity (worst frames)
  - log_mse       : mean squared error on log-mel values
  - log_mae       : mean absolute error on log-mel values
  - corr_mean     : mean Pearson correlation across frames
"""

import csv
import math
import os
from pathlib import Path

import numpy as np
import soundfile as sf

# ── DSP config — IDENTICAL to both benchmark scripts ─────────────────────────
SR        = 16_000
FRAME_LEN = 400        # 25 ms at 16 kHz
HOP_LEN   = 160        # 10 ms hop
N_MELS    = 80
N_MFCC    = 13
F_MIN     = 80.0
F_MAX     = 7_600.0
F_MAX_ALT = 7_550.0    # param-shift anchor: ~0.67 % change in F_MAX

DATASET_DIR  = Path(__file__).parent.parent.parent / "dataset" / "librispeech" / "5-160"
RESULTS_DIR  = Path(__file__).parent / "results_similarity"
DURATIONS    = [1, 3, 5, 10, 20, 40, 80, 160]

# Cross-content anchor: always compare against the LAST N_CROSS frames of
# speech_160s.wav (content from ~158–160 s — different phonetics from any clip
# that starts at t=0).  Capped at 7998 frames (≈80 s) so the tail window never
# overlaps with the clip itself, even for the 160 s duration.
N_CROSS = 7998


# ═══════════════════════════════════════════════════════════════════════════════
# DSP HELPERS — copied verbatim from benchmark_v2_melt.py / benchmark_v2_mfcct.py
# ═══════════════════════════════════════════════════════════════════════════════

def extract_frames(audio, frame_len, hop_len):
    n_frames = max(1, (len(audio) - frame_len) // hop_len + 1)
    idx = np.arange(frame_len)[None, :] + hop_len * np.arange(n_frames)[:, None]
    return audio[idx].astype(np.float32)


def _hz_to_mel(f): return 2595.0 * math.log10(1.0 + f / 700.0)
def _mel_to_hz(m): return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def _hann(N):
    n = np.arange(N, dtype=np.float64)
    return (0.5 - 0.5 * np.cos(2.0 * math.pi * n / (N - 1))).astype(np.float32)


def build_meltf_weights(f_max=F_MAX):
    """Exact copy from benchmark_v2_melt.py :: build_meltf_weights()"""
    mel_pts = np.linspace(_hz_to_mel(F_MIN), _hz_to_mel(f_max), N_MELS + 2)[1:-1]
    freqs   = np.array([_mel_to_hz(m) for m in mel_pts], dtype=np.float64)
    n       = np.arange(FRAME_LEN, dtype=np.float64)
    win     = _hann(FRAME_LEN)
    phase   = 2.0 * math.pi * np.outer(freqs, n) / SR
    W_r = (np.cos(phase) * win).astype(np.float32)
    W_i = (np.sin(phase) * win).astype(np.float32)
    return W_r, W_i


def build_mel_filterbank(f_max=F_MAX):
    """Exact copy from benchmark_v2_melt.py :: build_mel_filterbank()"""
    N_FREQS = FRAME_LEN // 2 + 1
    mel_pts = np.linspace(_hz_to_mel(F_MIN), _hz_to_mel(f_max), N_MELS + 2)
    hz_pts  = np.array([_mel_to_hz(m) for m in mel_pts])
    fbin    = hz_pts / (SR / 2) * (N_FREQS - 1)
    fb = np.zeros((N_MELS, N_FREQS), dtype=np.float32)
    for m in range(1, N_MELS + 1):
        lo, ctr, hi = fbin[m-1], fbin[m], fbin[m+1]
        for k in range(N_FREQS):
            if lo < k < ctr:
                fb[m-1, k] = (k - lo) / (ctr - lo)
            elif ctr <= k < hi:
                fb[m-1, k] = (hi - k) / (hi - ctr)
    return fb


def build_dct_matrix():
    """Exact copy from benchmark_v2_mfcct.py :: build_dct_matrix()"""
    k = np.arange(N_MFCC, dtype=np.float64)[:, None]
    m = np.arange(N_MELS,  dtype=np.float64)[None, :]
    D = np.cos(np.pi * k * (m + 0.5) / N_MELS)
    D[0,  :] *= math.sqrt(1.0 / N_MELS)
    D[1:, :] *= math.sqrt(2.0 / N_MELS)
    return D.astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════════════
# FRONTEND IMPLEMENTATIONS — exact NumPy path from the benchmark scripts
# ═══════════════════════════════════════════════════════════════════════════════

def meltf(X, W_r, W_i):
    """benchmark_v2_melt.py :: meltf_numpy()"""
    return np.log((X @ W_r.T) ** 2 + (X @ W_i.T) ** 2 + 1e-6)


def stft_mel(X, window, fb):
    """benchmark_v2_melt.py :: stft_mel_numpy()"""
    spec = np.abs(np.fft.rfft(X * window, axis=1)) ** 2
    return np.log(spec @ fb.T + 1e-6)


def mfcct(X, W_r, W_i, D):
    """benchmark_v2_mfcct.py :: mfcct_numpy()"""
    S = (X @ W_r.T) ** 2 + (X @ W_i.T) ** 2
    return np.log(S + 1e-6) @ D.T


def mfcc(X, window, fb, D):
    """benchmark_v2_mfcct.py :: mfcc_numpy()"""
    spec = np.abs(np.fft.rfft(X * window, axis=1)) ** 2
    mel  = spec @ fb.T
    return np.log(mel + 1e-6) @ D.T


# ═══════════════════════════════════════════════════════════════════════════════
# SIMILARITY METRICS
# ═══════════════════════════════════════════════════════════════════════════════

def cosine_similarity_matrix(A, B):
    """Row-wise cosine similarity between two [frames, features] matrices."""
    norm_A = np.linalg.norm(A, axis=1, keepdims=True) + 1e-12
    norm_B = np.linalg.norm(B, axis=1, keepdims=True) + 1e-12
    return np.sum((A / norm_A) * (B / norm_B), axis=1)


def pearson_correlation_matrix(A, B):
    """Row-wise Pearson correlation."""
    A_c = A - A.mean(axis=1, keepdims=True)
    B_c = B - B.mean(axis=1, keepdims=True)
    num = np.sum(A_c * B_c, axis=1)
    den = (np.linalg.norm(A_c, axis=1) * np.linalg.norm(B_c, axis=1)) + 1e-12
    return num / den


def frame_metrics(A, B):
    cos  = cosine_similarity_matrix(A, B)
    corr = pearson_correlation_matrix(A, B)
    diff = A - B
    return {
        "cosine_mean": float(np.mean(cos)),
        "cosine_std":  float(np.std(cos)),
        "cosine_p5":   float(np.percentile(cos, 5)),
        "cosine_min":  float(np.min(cos)),
        "corr_mean":   float(np.mean(corr)),
        "log_mse":     float(np.mean(diff ** 2)),
        "log_mae":     float(np.mean(np.abs(diff))),
        "n_frames":    int(A.shape[0]),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# AUDIO LOADER
# ═══════════════════════════════════════════════════════════════════════════════

def load_clip(secs):
    path = DATASET_DIR / f"speech_{secs:03d}s.wav"
    audio, rate = sf.read(str(path), dtype="float32", always_2d=False)
    assert rate == SR, f"Expected {SR} Hz, got {rate}"
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    return audio


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ── canonical weights (F_MAX = 7600) ──────────────────────────────────────
    W_r, W_i       = build_meltf_weights(F_MAX)
    fb              = build_mel_filterbank(F_MAX)
    D               = build_dct_matrix()
    window          = _hann(FRAME_LEN)

    # ── alt weights for param-shift anchor (F_MAX = 7550) ─────────────────────
    W_r_alt, W_i_alt = build_meltf_weights(F_MAX_ALT)
    fb_alt            = build_mel_filterbank(F_MAX_ALT)

    # ── cross-content reference: last N_CROSS frames of the 160 s clip ─────────
    # These frames start at ~(160 - 80) = 80 s into the recording — genuinely
    # different phonetic content from the clips used in the main comparisons
    # (which all start at t = 0).
    audio_160    = load_clip(160)
    tail_samples = audio_160[-(N_CROSS * HOP_LEN + FRAME_LEN):]
    X_tail_full  = extract_frames(tail_samples, FRAME_LEN, HOP_LEN)[:N_CROSS]
    # X_tail_full: [N_CROSS, FRAME_LEN] — reused for every duration below

    sep = "─" * 82

    print("=" * 82)
    print("  SIMILARITY ANALYSIS — MelTF vs STFT+Mel  |  MFCCT vs MFCC")
    print("  Implementations: exact NumPy path from benchmark_v2_melt.py")
    print("                   and benchmark_v2_mfcct.py")
    print(f"  SR={SR}  FRAME_LEN={FRAME_LEN}  HOP_LEN={HOP_LEN}")
    print(f"  N_MELS={N_MELS}  N_MFCC={N_MFCC}  F_MIN={F_MIN}  F_MAX={F_MAX}")
    print("=" * 82)

    # ──────────────────────────────────────────────────────────────────────────
    # SECTION 1 — MELTF vs STFT+MEL  (+ anchor comparisons)
    # ──────────────────────────────────────────────────────────────────────────
    print(f"\n── MelTF vs STFT+Mel  {'─'*50}")
    print(f"  {'Dur':>4}  {'Fr':>5}  "
          f"{'self':>8}  {'method':>8}  {'param':>8}  {'cross':>8}  "
          f"{'corr':>7}  {'log_MAE':>8}")
    print(f"  {'':>4}  {'':>5}  "
          f"{'MvM':>8}  {'MvS':>8}  {'SvS±':>8}  {'MvS↕':>8}  "
          f"{'MvS':>7}  {'MvS':>8}")
    print(f"  {sep}")

    rows_mel = []

    for secs in DURATIONS:
        audio = load_clip(secs)
        X     = extract_frames(audio, FRAME_LEN, HOP_LEN)
        N     = X.shape[0]

        # Anchor 1 — self: MelTF vs MelTF (upper bound, must equal 1.000)
        A_meltf  = meltf(X, W_r, W_i)
        m_self   = frame_metrics(A_meltf, A_meltf)

        # Main comparison — method: MelTF vs STFT+Mel, same audio
        A_stftmel = stft_mel(X, window, fb)
        m_method  = frame_metrics(A_meltf, A_stftmel)

        # Anchor 2 — param shift: STFT+Mel(F_MAX=7600) vs STFT+Mel(F_MAX=7550)
        A_stft_alt = stft_mel(X, window, fb_alt)
        m_param    = frame_metrics(A_stftmel, A_stft_alt)

        # Anchor 3 — cross content: MelTF(first N frames of clip) vs
        #            STFT+Mel(last min(N, N_CROSS) frames of speech_160s.wav).
        # The tail starts at ~80 s into the recording — different phonetics.
        Nc          = min(N, N_CROSS)
        A_stft_tail = stft_mel(X_tail_full[:Nc], window, fb)
        m_cross     = frame_metrics(A_meltf[:Nc], A_stft_tail)

        rows_mel.append({
            "secs": secs, "n_frames": N,
            # self anchor (upper bound) — cosine is always 1.0; corr/mse trivial
            "self_cosine_mean": m_self["cosine_mean"],
            # method: MelTF vs STFT+Mel — full stats
            "method_cosine_mean": m_method["cosine_mean"],
            "method_cosine_std":  m_method["cosine_std"],
            "method_cosine_p5":   m_method["cosine_p5"],
            "method_cosine_min":  m_method["cosine_min"],
            "method_corr_mean":   m_method["corr_mean"],
            "method_log_mse":     m_method["log_mse"],
            "method_log_mae":     m_method["log_mae"],
            # param anchor: STFT+Mel F_MAX=7600 vs F_MAX=7550 — full stats
            "param_cosine_mean": m_param["cosine_mean"],
            "param_cosine_std":  m_param["cosine_std"],
            "param_cosine_p5":   m_param["cosine_p5"],
            "param_cosine_min":  m_param["cosine_min"],
            "param_corr_mean":   m_param["corr_mean"],
            "param_log_mse":     m_param["log_mse"],
            "param_log_mae":     m_param["log_mae"],
            # cross anchor: MelTF[clip] vs STFT+Mel[tail of 160s] — full stats
            "cross_cosine_mean": m_cross["cosine_mean"],
            "cross_cosine_std":  m_cross["cosine_std"],
            "cross_cosine_p5":   m_cross["cosine_p5"],
            "cross_cosine_min":  m_cross["cosine_min"],
            "cross_corr_mean":   m_cross["corr_mean"],
            "cross_log_mse":     m_cross["log_mse"],
            "cross_log_mae":     m_cross["log_mae"],
        })

        print(f"  {secs:4d}s  {N:5d}  "
              f"{m_self['cosine_mean']:8.6f}  "
              f"{m_method['cosine_mean']:8.6f}  "
              f"{m_param['cosine_mean']:8.6f}  "
              f"{m_cross['cosine_mean']:8.6f}  "
              f"{m_method['corr_mean']:7.4f}  "
              f"{m_method['log_mae']:8.4f}")

    # ──────────────────────────────────────────────────────────────────────────
    # SECTION 2 — MFCCT vs MFCC  (+ anchor comparisons)
    # ──────────────────────────────────────────────────────────────────────────
    print(f"\n── MFCCT vs MFCC  {'─'*54}")
    print(f"  {'Dur':>4}  {'Fr':>5}  "
          f"{'self':>8}  {'method':>8}  {'param':>8}  {'cross':>8}  "
          f"{'corr':>7}  {'log_MAE':>8}")
    print(f"  {'':>4}  {'':>5}  "
          f"{'TvT':>8}  {'TvC':>8}  {'CvC±':>8}  {'TvC↕':>8}  "
          f"{'TvC':>7}  {'TvC':>8}")
    print(f"  {sep}")

    rows_mfcc = []

    for secs in DURATIONS:
        audio = load_clip(secs)
        X     = extract_frames(audio, FRAME_LEN, HOP_LEN)
        N     = X.shape[0]

        A_mfcct     = mfcct(X, W_r, W_i, D)
        m_self      = frame_metrics(A_mfcct, A_mfcct)

        A_mfcc      = mfcc(X, window, fb, D)
        m_method    = frame_metrics(A_mfcct, A_mfcc)

        A_mfcc_alt  = mfcc(X, window, fb_alt, D)
        m_param     = frame_metrics(A_mfcc, A_mfcc_alt)

        Nc           = min(N, N_CROSS)
        A_mfcc_tail  = mfcc(X_tail_full[:Nc], window, fb, D)
        m_cross      = frame_metrics(A_mfcct[:Nc], A_mfcc_tail)

        rows_mfcc.append({
            "secs": secs, "n_frames": N,
            "self_cosine_mean": m_self["cosine_mean"],
            "method_cosine_mean": m_method["cosine_mean"],
            "method_cosine_std":  m_method["cosine_std"],
            "method_cosine_p5":   m_method["cosine_p5"],
            "method_cosine_min":  m_method["cosine_min"],
            "method_corr_mean":   m_method["corr_mean"],
            "method_log_mse":     m_method["log_mse"],
            "method_log_mae":     m_method["log_mae"],
            "param_cosine_mean": m_param["cosine_mean"],
            "param_cosine_std":  m_param["cosine_std"],
            "param_cosine_p5":   m_param["cosine_p5"],
            "param_cosine_min":  m_param["cosine_min"],
            "param_corr_mean":   m_param["corr_mean"],
            "param_log_mse":     m_param["log_mse"],
            "param_log_mae":     m_param["log_mae"],
            "cross_cosine_mean": m_cross["cosine_mean"],
            "cross_cosine_std":  m_cross["cosine_std"],
            "cross_cosine_p5":   m_cross["cosine_p5"],
            "cross_cosine_min":  m_cross["cosine_min"],
            "cross_corr_mean":   m_cross["corr_mean"],
            "cross_log_mse":     m_cross["log_mse"],
            "cross_log_mae":     m_cross["log_mae"],
        })

        print(f"  {secs:4d}s  {N:5d}  "
              f"{m_self['cosine_mean']:8.6f}  "
              f"{m_method['cosine_mean']:8.6f}  "
              f"{m_param['cosine_mean']:8.6f}  "
              f"{m_cross['cosine_mean']:8.6f}  "
              f"{m_method['corr_mean']:7.4f}  "
              f"{m_method['log_mae']:8.4f}")

    # ──────────────────────────────────────────────────────────────────────────
    # SUMMARY — where does "method" sit between anchors?
    # ──────────────────────────────────────────────────────────────────────────
    # Use 80 s clip for the anchor summary: largest clip where cross uses the
    # full N_CROSS=7998 tail frames (different content from t≈80–160 s).
    print(f"\n── Anchor summary (80 s clip, {N_CROSS} frames) {'─'*33}")
    r160_mel  = next(r for r in rows_mel  if r["secs"] == 80)
    r160_mfcc = next(r for r in rows_mfcc if r["secs"] == 80)

    def gap_pct(hi, val, lo):
        span = hi - lo
        return (val - lo) / span * 100 if span > 1e-9 else float("nan")

    for label, r in [("MelTF vs STFT+Mel", r160_mel), ("MFCCT vs MFCC", r160_mfcc)]:
        hi  = r["self_cosine_mean"]
        val = r["method_cosine_mean"]
        par = r["param_cosine_mean"]
        lo  = r["cross_cosine_mean"]
        pct = gap_pct(hi, val, lo)
        print(f"\n  {label}")
        print(f"    self  (upper bound) : {hi:.6f}")
        print(f"    param (F_MAX ±0.67%): {par:.6f}  ← how sensitive to small config change")
        print(f"    method (MelTF vs S) : {val:.6f}  ← {pct:.1f}% of the way from cross to self")
        print(f"    cross (lower bound) : {lo:.6f}")

    # ──────────────────────────────────────────────────────────────────────────
    # CSV OUTPUT
    # ──────────────────────────────────────────────────────────────────────────
    fields_mel = [
        "secs", "n_frames",
        "self_cosine_mean",
        "method_cosine_mean", "method_cosine_std", "method_cosine_p5", "method_cosine_min",
        "method_corr_mean", "method_log_mse", "method_log_mae",
        "param_cosine_mean", "param_cosine_std", "param_cosine_p5", "param_cosine_min",
        "param_corr_mean", "param_log_mse", "param_log_mae",
        "cross_cosine_mean", "cross_cosine_std", "cross_cosine_p5", "cross_cosine_min",
        "cross_corr_mean", "cross_log_mse", "cross_log_mae",
    ]

    mel_csv  = RESULTS_DIR / "meltf_vs_stftmel_similarity.csv"
    mfcc_csv = RESULTS_DIR / "mfcct_vs_mfcc_similarity.csv"

    for path, rows in [(mel_csv, rows_mel), (mfcc_csv, rows_mfcc)]:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields_mel)
            w.writeheader()
            for r in rows:
                w.writerow({k: f"{r[k]:.6f}" if isinstance(r[k], float) else r[k]
                            for k in fields_mel})

    print(f"\n  Saved: {mel_csv}")
    print(f"  Saved: {mfcc_csv}")
    print("\nDone.")


if __name__ == "__main__":
    main()
