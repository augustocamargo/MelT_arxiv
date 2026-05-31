#!/usr/bin/env python3
"""
benchmark_v2_mfcct.py -- MFCCT vs MFCC on real LibriSpeech speech audio
========================================================================
Paper : NDFT as Matrix Multiplication: Efficient Single-Stage Audio
        Frontends for Modern Accelerators
Author: Augusto Camargo — Universidade de São Paulo

Companion to : benchmark_v2.py  (MelTF vs STFT+Mel)
Frontends    : MFCCT, MFCC

MFCCT (matmul-native cepstral):
  x  →  [X @ W_r.T]² + [X @ W_i.T]²  →  log  →  log_S @ D.T
  Three precomputed float32 matrix multiplications; no FFT.

MFCC (conventional cepstral baseline):
  x  →  rfft  →  |·|²  →  spec @ fb.T  →  log  →  log_mel @ D.T
  One FFT + one filterbank matmul + one DCT matmul.

Both frontends apply the same orthonormal DCT-II matrix D (scipy/librosa
convention) so outputs are on an identical scale.

Audio files (from dataset/gen_clips.py):
  dataset/librispeech/5-160/speech_005s.wav  ...  speech_160s.wav

Backends  : NumPy, PyTorch CPU, PyTorch CUDA (if available),
            PyTorch MPS (if available), MLX GPU (if available)

Statistical methodology:
  Each (frontend, backend, duration) cell is measured in N_TRIALS
  independent trials.  Each trial: N_WARMUP warmup iterations
  (discarded) + N_TIMED timed iterations.  The representative value
  per trial is the median of its N_TIMED measurements.
  Reported summary: median + IQR (P25, P75) across the N_TRIALS trial
  medians.  Mean and std are also saved for reference.

Usage:
    python exp/exp-arxiv-01-bench/benchmark_v2_mfcct.py
    python exp/exp-arxiv-01-bench/benchmark_v2_mfcct.py --device cpu
    python exp/exp-arxiv-01-bench/benchmark_v2_mfcct.py --device cuda
"""

import argparse
import csv
import datetime
import hashlib
import importlib.metadata as _meta
import importlib.util
import math
import os
import platform
import socket
import subprocess
import subprocess as _sp
import sys
import time
import warnings
from pathlib import Path

# ── thread control — must precede NumPy / PyTorch import ──────────────────────
# Pins both NumPy (OpenBLAS/MKL/Accelerate) and PyTorch CPU to 1 thread so
# the two backends compete for threads equally and results are reproducible
# across machines with different core counts.
os.environ.setdefault("OMP_NUM_THREADS",      "1")
os.environ.setdefault("MKL_NUM_THREADS",      "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import soundfile as sf

warnings.filterwarnings("ignore", category=UserWarning)

# ── paper tag ─────────────────────────────────────────────────────────────────
PAPER = ("NDFT as Matrix Multiplication: Efficient Single-Stage "
         "Audio Frontends for Modern Accelerators")

# ── DSP config ────────────────────────────────────────────────────────────────
SR        = 16_000
FRAME_LEN = 400        # 25 ms at 16 kHz
HOP_LEN   = 160        # 10 ms hop
N_MELS    = 80
N_MFCC    = 13
F_MIN     = 80.0
F_MAX     = 7_600.0
N_WARMUP  = 50
N_TIMED   = 200
N_TRIALS  = 20

DATASET_DIR = Path(__file__).parent.parent.parent / "dataset" / "librispeech" / "5-160"
RESULTS_DIR = Path(__file__).parent / "results_mfcct"

DURATIONS = [1, 3, 5, 10, 20, 40, 80, 160]


# ═══════════════════════════════════════════════════════════════════════════════
# PROVENANCE  (identical to benchmark_v2.py)
# ═══════════════════════════════════════════════════════════════════════════════

def _script_provenance():
    """git:<short-hash>[+dirty], or sha256:<hex12> if git unavailable."""
    path = os.path.abspath(__file__)
    try:
        commit = _sp.check_output(
            ['git', 'rev-parse', '--short', 'HEAD'],
            cwd=os.path.dirname(path), stderr=_sp.DEVNULL
        ).decode().strip()
        dirty = _sp.check_output(
            ['git', 'status', '--porcelain'],
            cwd=os.path.dirname(path), stderr=_sp.DEVNULL
        ).decode().strip()
        return f'git:{commit}' + ('+dirty' if dirty else ''), bool(dirty), False
    except Exception:
        with open(path, 'rb') as f:
            h = hashlib.sha256(f.read()).hexdigest()[:12]
        return f'sha256:{h}', False, True


def _warn_box(title, body_lines, prov):
    W = 64
    hr = '═' * (W + 4)
    def row(s): print('║  ' + s.ljust(W + 2) + '║')
    print('\n╔' + hr + '╗')
    row(title)
    row('')
    for line in body_lines:
        row(line)
    row('')
    row(f'Provenance : {prov}')
    print('╚' + hr + '╝')


def _check_provenance():
    prov, dirty, no_git = _script_provenance()
    if dirty:
        _warn_box(
            '  WARNING: UNCOMMITTED CHANGES DETECTED',
            [
                'Results from this run will NOT be reproducible',
                'from the commit hash alone.  Commit your edits',
                'before running a paper-quality benchmark.',
            ],
            prov,
        )
        ans = input('\n  Continue anyway? [Y/n]: ').strip().lower()
        if ans == 'n':
            print('  Aborted.')
            sys.exit(1)
    elif no_git:
        _warn_box(
            '  WARNING: NO GIT REPOSITORY DETECTED',
            [
                'Provenance is recorded as a file hash only.',
                'Results cannot be traced to a specific commit.',
                'Consider running from inside the git repository.',
            ],
            prov,
        )
        ans = input('\n  Continue anyway? [Y/n]: ').strip().lower()
        if ans == 'n':
            print('  Aborted.')
            sys.exit(1)
    return prov


def _lib_versions():
    pkgs = ['torch', 'numpy', 'soundfile', 'mlx']
    vers = {}
    for pkg in pkgs:
        try:
            vers[pkg] = _meta.version(pkg)
        except Exception:
            try:
                vers[pkg] = __import__(pkg).__version__
            except Exception:
                vers[pkg] = 'n/a'
    return vers


# ═══════════════════════════════════════════════════════════════════════════════
# MACHINE DETECTION  (identical to benchmark_v2.py)
# ═══════════════════════════════════════════════════════════════════════════════

def _slug(s):
    for ch in ' /\\:(),':
        s = s.replace(ch, '_')
    while '__' in s:
        s = s.replace('__', '_')
    return s.strip('_')


def get_machine_id():
    hostname = socket.gethostname()
    info = {
        'hostname':    hostname,
        'os':          platform.platform(),
        'python':      sys.version.split()[0],
        'accelerator': 'unknown',
        'backend':     'cpu',
    }

    # ── NVIDIA via pynvml ────────────────────────────────────────────────────
    try:
        import pynvml as nvml
        nvml.nvmlInit()
        h    = nvml.nvmlDeviceGetHandleByIndex(0)
        name = nvml.nvmlDeviceGetName(h)
        if isinstance(name, bytes):
            name = name.decode()
        info.update(accelerator=name, backend='cuda')
        return f"{_slug(hostname)}_{_slug(name)}", info
    except Exception:
        pass

    # ── NVIDIA via nvidia-smi ────────────────────────────────────────────────
    try:
        r = subprocess.run(
            ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
            capture_output=True, text=True, timeout=5)
        name = r.stdout.strip().splitlines()[0].strip()
        if name:
            info.update(accelerator=name, backend='cuda')
            return f"{_slug(hostname)}_{_slug(name)}", info
    except Exception:
        pass

    # ── Apple Silicon ────────────────────────────────────────────────────────
    if platform.system() == 'Darwin' and platform.machine() == 'arm64':
        chip = 'Apple_Silicon'
        try:
            r = subprocess.run(
                ['system_profiler', 'SPHardwareDataType'],
                capture_output=True, text=True, timeout=10)
            for line in r.stdout.splitlines():
                if 'Chip:' in line:
                    chip = _slug(line.split(':', 1)[1].strip())
                    break
        except Exception:
            pass
        info.update(accelerator=chip, backend='mps')
        return f"{_slug(hostname)}_{chip}", info

    # ── CPU fallback ─────────────────────────────────────────────────────────
    cpu_name = _slug(platform.processor() or 'cpu')
    info.update(accelerator=cpu_name, backend='cpu')
    return f"{_slug(hostname)}_{cpu_name}", info


# ═══════════════════════════════════════════════════════════════════════════════
# DEVICE SETUP  (identical to benchmark_v2.py)
# ═══════════════════════════════════════════════════════════════════════════════

def setup_device(force=None):
    has_torch = importlib.util.find_spec("torch") is not None
    if not has_torch:
        return None
    import torch
    if force:
        dev = torch.device(force)
    elif torch.cuda.is_available():
        dev = torch.device('cuda')
    elif torch.backends.mps.is_available():
        dev = torch.device('mps')
    else:
        dev = torch.device('cpu')
    if dev.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32       = True
        torch.backends.cudnn.benchmark        = False
    torch.set_num_threads(1)
    return dev


def sync(device):
    """Synchronize accelerator before/after timed calls."""
    if device is None:
        return
    import torch
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elif device.type == 'mps':
        torch.mps.synchronize()


# ═══════════════════════════════════════════════════════════════════════════════
# DSP HELPERS  (identical to benchmark_v2.py)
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

def build_meltf_weights():
    mel_pts = np.linspace(_hz_to_mel(F_MIN), _hz_to_mel(F_MAX), N_MELS + 2)[1:-1]
    freqs   = np.array([_mel_to_hz(m) for m in mel_pts], dtype=np.float64)
    n       = np.arange(FRAME_LEN, dtype=np.float64)
    win     = _hann(FRAME_LEN)
    phase   = 2.0 * math.pi * np.outer(freqs, n) / SR
    W_r = (np.cos(phase) * win).astype(np.float32)
    W_i = (np.sin(phase) * win).astype(np.float32)
    return W_r, W_i

def build_mel_filterbank():
    N_FREQS = FRAME_LEN // 2 + 1
    mel_pts = np.linspace(_hz_to_mel(F_MIN), _hz_to_mel(F_MAX), N_MELS + 2)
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
    """
    Orthonormal DCT-II matrix of shape [N_MFCC, N_MELS].

    D[k, m] = w(k) * cos(pi * k * (m + 0.5) / N_MELS)
      w(0)   = sqrt(1 / N_MELS)
      w(k>0) = sqrt(2 / N_MELS)

    This is the scipy / librosa / Kaldi convention.  Both MFCCT and MFCC
    apply the same D, ensuring outputs are on an identical scale and
    coefficient-level comparisons are meaningful.
    """
    k = np.arange(N_MFCC, dtype=np.float64)[:, None]
    m = np.arange(N_MELS,  dtype=np.float64)[None, :]
    D = np.cos(np.pi * k * (m + 0.5) / N_MELS)
    D[0,  :] *= math.sqrt(1.0 / N_MELS)
    D[1:, :] *= math.sqrt(2.0 / N_MELS)
    return D.astype(np.float32)   # [N_MFCC, N_MELS]


# ═══════════════════════════════════════════════════════════════════════════════
# FRONTEND IMPLEMENTATIONS
# ═══════════════════════════════════════════════════════════════════════════════

def mfcct_numpy(X, W_r, W_i, D):
    """MFCCT: MelTF matmul → log → DCT-II matmul.  No FFT."""
    S = (X @ W_r.T) ** 2 + (X @ W_i.T) ** 2   # [frames, N_MELS]
    return np.log(S + 1e-6) @ D.T              # [frames, N_MFCC]

def mfcc_numpy(X, window, fb, D):
    """MFCC: STFT → Mel filterbank → log → DCT-II matmul."""
    spec = np.abs(np.fft.rfft(X * window, axis=1)) ** 2   # [frames, N_FREQS]
    mel  = spec @ fb.T                                      # [frames, N_MELS]
    return np.log(mel + 1e-6) @ D.T                        # [frames, N_MFCC]


# ═══════════════════════════════════════════════════════════════════════════════
# TIMING HARNESS  (identical to benchmark_v2.py)
# ═══════════════════════════════════════════════════════════════════════════════

def bench_numpy(fn, *args):
    trial_medians = []
    for _ in range(N_TRIALS):
        for __ in range(N_WARMUP):
            fn(*args)
        times = []
        for __ in range(N_TIMED):
            t0 = time.perf_counter()
            fn(*args)
            times.append((time.perf_counter() - t0) * 1e3)
        trial_medians.append(float(np.median(times)))
    return np.array(trial_medians)


def bench_torch(fn, sync_fn):
    """Generic PyTorch timer — works for CPU, MPS, and CUDA."""
    trial_medians = []
    for _ in range(N_TRIALS):
        for __ in range(N_WARMUP):
            fn(); sync_fn()
        times = []
        for __ in range(N_TIMED):
            sync_fn()
            t0 = time.perf_counter()
            fn(); sync_fn()
            times.append((time.perf_counter() - t0) * 1e3)
        trial_medians.append(float(np.median(times)))
    return np.array(trial_medians)


def bench_mlx(fn):
    import mlx.core as mx
    trial_medians = []
    for _ in range(N_TRIALS):
        for __ in range(N_WARMUP):
            mx.eval(fn()); mx.synchronize()
        times = []
        for __ in range(N_TIMED):
            mx.synchronize()
            t0 = time.perf_counter()
            mx.eval(fn()); mx.synchronize()
            times.append((time.perf_counter() - t0) * 1e3)
        trial_medians.append(float(np.median(times)))
    return np.array(trial_medians)


def stats(trial_medians):
    median = float(np.median(trial_medians))
    p25    = float(np.percentile(trial_medians, 25))
    p75    = float(np.percentile(trial_medians, 75))
    mean   = float(trial_medians.mean())
    std    = float(trial_medians.std(ddof=1))
    return median, p25, p75, mean, std


# ═══════════════════════════════════════════════════════════════════════════════
# AUDIO LOADER  (identical to benchmark_v2.py)
# ═══════════════════════════════════════════════════════════════════════════════

def load_clips():
    clips = {}
    for secs in DURATIONS:
        path = DATASET_DIR / f"speech_{secs:03d}s.wav"
        if not path.exists():
            print(f"  WARNING: missing {path}")
            continue
        audio, rate = sf.read(str(path), dtype="float32", always_2d=False)
        assert rate == SR, f"Expected {SR} Hz, got {rate} in {path.name}"
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        frames = extract_frames(audio, FRAME_LEN, HOP_LEN)
        clips[secs] = frames
        print(f"  {path.name}  {secs:3d}s  {frames.shape[0]:5d} frames")
    return clips


# ═══════════════════════════════════════════════════════════════════════════════
# OUTPUT — CSV + TXT REPORT  (identical to benchmark_v2.py)
# ═══════════════════════════════════════════════════════════════════════════════

def write_csv_files(results, clips, slug, results_dir):
    results_dir.mkdir(parents=True, exist_ok=True)

    raw_path = results_dir / f"{slug}_mfcct_bench_raw.csv"
    with open(raw_path, "w", newline='') as f:
        w = csv.writer(f)
        w.writerow(["frontend", "backend", "secs", "frames", "trial", "trial_median_ms"])
        for (fe, be, secs), trial_medians in sorted(results.items()):
            B = clips[secs].shape[0] if secs in clips else 0
            for i, tm in enumerate(trial_medians):
                w.writerow([fe, be, secs, B, i, f"{tm:.6f}"])
    print(f"\n  Raw CSV  : {raw_path}")

    csv_path = results_dir / f"{slug}_mfcct_bench.csv"
    with open(csv_path, "w", newline='') as f:
        w = csv.writer(f)
        w.writerow(["frontend", "backend", "secs", "frames",
                    "median_ms", "p25_ms", "p75_ms", "mean_ms", "std_ms", "n_trials"])
        for (fe, be, secs), trial_medians in sorted(results.items()):
            B = clips[secs].shape[0] if secs in clips else 0
            median, p25, p75, mean, std = stats(trial_medians)
            w.writerow([fe, be, secs, B,
                        f"{median:.6f}", f"{p25:.6f}", f"{p75:.6f}",
                        f"{mean:.6f}", f"{std:.6f}", N_TRIALS])
    print(f"  Summary  : {csv_path}")
    return csv_path, raw_path


def plot_results(csv_path, slug, results_dir):
    """
    Best-backend latency chart — dark style matching benchmark_v2.py.
    Saves {slug}_mfcct_bench.png next to the CSV.
    """
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [plot] matplotlib not available — skipping chart.")
        return

    import csv as _csv

    rows = []
    with open(csv_path, newline='') as f:
        rows = list(_csv.DictReader(f))

    backend_map = {
        'MLX GPU':     'MLX',
        'NumPy':       'NumPy',
        'PyTorch CPU': 'PT CPU',
        'PyTorch MPS': 'PT MPS',
        'PyTorch CUDA':'PT CUDA',
    }

    SECS = sorted({int(r['secs']) for r in rows})

    def best_per_secs(frontend):
        result = []
        for s in SECS:
            candidates = [r for r in rows
                          if r['frontend'] == frontend and int(r['secs']) == s]
            if not candidates:
                continue
            best = min(candidates, key=lambda r: float(r['median_ms']))
            result.append({
                'secs':    s,
                'backend': backend_map.get(best['backend'], best['backend']),
                'ms':      float(best['median_ms']),
            })
        return result

    mfcct = best_per_secs('MFCCT')
    mfcc  = best_per_secs('MFCC')
    if not mfcct or not mfcc:
        print("  [plot] not enough data to plot.")
        return

    BG        = '#161616'
    PANEL     = '#1e1e1e'
    MFCCT_C   = '#5BA4CF'
    MFCC_C    = '#D95F5F'
    GRID_C    = '#2a2a2a'
    TICK_C    = '#888888'
    TITLE_C   = '#dddddd'
    SUB_C     = '#555555'
    MFCCT_BOX = '#1c3a54'
    MFCC_BOX  = '#4a1a1a'

    fig, ax = plt.subplots(figsize=(11, 6))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)

    x  = np.arange(len(SECS))
    my = np.array([p['ms'] for p in mfcct])
    sy = np.array([p['ms'] for p in mfcc])

    ax.plot(x, my, color=MFCCT_C, linewidth=2.2, marker='o', markersize=7,
            markerfacecolor=MFCCT_C, markeredgewidth=0, zorder=4,
            label='MFCCT (best backend)')
    ax.plot(x, sy, color=MFCC_C,  linewidth=2.2, linestyle='--', marker='o',
            markersize=7, markerfacecolor=MFCC_C, markeredgewidth=0, zorder=4,
            label='MFCC (best backend)')

    y_max = max(np.max(sy), np.max(my)) * 1.65

    def lbl(xi, y_val, backend, ms_val, line_color, box_color, dy, dx=0):
        ax.annotate(
            f'{backend}\n{ms_val:.3f} ms',
            xy=(xi, y_val),
            xytext=(xi + dx, y_val + dy),
            ha='center', va='center',
            fontsize=8.2,
            color='white',
            fontfamily='monospace',
            bbox=dict(boxstyle='round,pad=0.32', facecolor=box_color,
                      edgecolor=line_color, linewidth=0.8, alpha=0.93),
            arrowprops=dict(arrowstyle='-', color=line_color, lw=0.8),
            zorder=6,
        )

    threshold = y_max * 0.15
    for i in range(len(SECS)):
        m_dy = +y_max * 0.08 if my[i] < threshold else -y_max * 0.09
        s_dy = +y_max * 0.09
        m_dx = -0.05 if my[i] < threshold else 0.0
        s_dx =  0.08 if my[i] < threshold else 0.0
        lbl(i, my[i], mfcct[i]['backend'], my[i], MFCCT_C, MFCCT_BOX, m_dy, m_dx)
        lbl(i, sy[i], mfcc[i]['backend'],  sy[i], MFCC_C,  MFCC_BOX,  s_dy, s_dx)

    ax.set_xlim(-0.55, len(SECS) - 0.45)
    ax.set_ylim(-y_max * 0.02, y_max)

    ax.set_xticks(x)
    ax.set_xticklabels([f'{s}s' for s in SECS], color=TICK_C, fontsize=11)
    ax.tick_params(axis='x', length=0, pad=6)
    ax.tick_params(axis='y', length=3, colors=TICK_C, labelsize=10)

    y_step = 0.20 if y_max <= 2.0 else (1.0 if y_max <= 12.0 else 5.0)
    y_ticks = np.arange(0, y_max + y_step * 0.5, y_step)
    ax.set_yticks(y_ticks)
    ax.set_yticklabels([f'{v:.2f} ms' for v in y_ticks], color=TICK_C, fontsize=10)
    ax.set_ylabel('latency (ms)', color=TICK_C, fontsize=11, labelpad=8)

    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    for spine in ['bottom', 'left']:
        ax.spines[spine].set_color('#333333')

    ax.grid(axis='y', color=GRID_C, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)

    ax.legend(loc='upper left', frameon=False, labelcolor=TITLE_C,
              fontsize=11, handlelength=2.6, handletextpad=0.6)

    fig.text(0.135, 0.935,
             'Labels show the winning backend at each point  ·  lower is better',
             color=SUB_C, fontsize=9, ha='left', va='bottom')

    plt.tight_layout(rect=[0, 0.04, 1, 0.93])

    out = results_dir / f"{slug}_mfcct_bench.png"
    plt.savefig(str(out), dpi=150, facecolor=BG, bbox_inches='tight')
    plt.close()
    print(f"  Chart    : {out}")
    return out


def write_report(results, clips, machine_info, slug, provenance, results_dir,
                 backends_run):
    results_dir.mkdir(parents=True, exist_ok=True)
    txt_path = results_dir / f"{slug}_mfcct_bench.txt"
    sep = '─' * 68

    lines = [
        '=' * 70,
        'LATENCY REPORT  —  MFCCT vs MFCC  (real LibriSpeech audio)',
        f'Paper     : {PAPER}',
        f'Script    : exp-arxiv-01 / benchmark_v2_mfcct.py',
        f'Provenance: {provenance}',
        f'Generated : {datetime.datetime.now().isoformat()}',
        f'Machine   : {slug}',
        f'Host      : {machine_info["hostname"]}',
        f'Accel     : {machine_info["accelerator"]}',
        f'Backend   : {machine_info["backend"]}',
        f'OS        : {machine_info["os"]}',
        f'Python    : {machine_info["python"]}',
        '=' * 70,
        '',
        f'── Libraries  {sep[13:]}',
        *[f'  {k:<14} {v}' for k, v in _lib_versions().items()],
        '',
        f'── DSP Parameters  {sep[18:]}',
        f'  SR={SR}  FRAME_LEN={FRAME_LEN}  HOP_LEN={HOP_LEN}',
        f'  N_MELS={N_MELS}  N_MFCC={N_MFCC}  F_MIN={F_MIN}  F_MAX={F_MAX}',
        f'  DCT: orthonormal DCT-II  (scipy / librosa / Kaldi convention)',
        f'  Durations: {DURATIONS} s',
        '',
        f'── Benchmark Parameters  {sep[23:]}',
        f'  N_WARMUP={N_WARMUP}  N_TIMED={N_TIMED}  N_TRIALS={N_TRIALS}',
        f'  Backends run: {", ".join(backends_run)}',
        f'  Metric: median of {N_TRIALS} trial-medians (each trial = '
        f'median of {N_TIMED} timed calls after {N_WARMUP} warmups)',
        '',
        f'── Results (median_ms)  {sep[22:]}',
        '',
    ]

    all_bes = sorted({k[1] for k in results})
    all_fes = ['MFCCT', 'MFCC']
    col_w   = 14

    header = f'  {"Dur":>5}  {"Frames":>6}'
    for fe in all_fes:
        for be in all_bes:
            header += f'  {(fe[:5]+"·"+be[:8]):>{col_w}}'
    lines.append(header)
    lines.append('  ' + '-' * (len(header) - 2))

    for secs in sorted(clips.keys()):
        B   = clips[secs].shape[0]
        row = f'  {secs:4d}s  {B:6d}'
        for fe in all_fes:
            for be in all_bes:
                arr = results.get((fe, be, secs))
                if arr is not None:
                    row += f'  {float(np.median(arr)):>{col_w}.4f}'
                else:
                    row += f'  {"—":>{col_w}}'
        lines.append(row)

    import io as _io, contextlib as _cl
    _cfg_buf = _io.StringIO()
    with _cl.redirect_stdout(_cfg_buf):
        try:
            np.show_config()
        except Exception as e:
            print(f'  (np.show_config failed: {e})')
    blas_lines = ['  ' + l for l in _cfg_buf.getvalue().splitlines() if l.strip()]

    lines += [
        '',
        f'── NumPy BLAS/LAPACK config  {sep[27:]}',
        *blas_lines,
    ]

    lines += [
        '',
        f'── Best-backend speedup (MFCC best / MFCCT best)  {sep[49:]}',
        '',
        f'  {"Dur":>5}  {"MFCCT best":>24}  {"MFCC best":>24}  {"Speedup":>8}',
        '  ' + '-' * 70,
    ]

    for secs in sorted(clips.keys()):
        m_vals = {k: float(np.median(v)) for k, v in results.items()
                  if k[0] == 'MFCCT' and k[2] == secs}
        s_vals = {k: float(np.median(v)) for k, v in results.items()
                  if k[0] == 'MFCC'  and k[2] == secs}
        if not m_vals or not s_vals:
            continue
        mk  = min(m_vals, key=m_vals.get)
        sk  = min(s_vals, key=s_vals.get)
        mv  = m_vals[mk]; sv = s_vals[sk]
        spd = sv / mv if mv > 0 else float('nan')
        lines.append(
            f'  {secs:4d}s  {mk[1]+" "+f"{mv:.4f}ms":>24}'
            f'  {sk[1]+" "+f"{sv:.4f}ms":>24}  {spd:>7.2f}x'
        )

    lines.append('')

    with open(txt_path, 'w') as f:
        f.write('\n'.join(lines))
    print(f"  Report   : {txt_path}")
    return txt_path


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description=f'exp-arxiv-01 mfcct — {PAPER}')
    ap.add_argument('--device', metavar='DEV',
                    help='Force torch device (cpu / cuda / mps)')
    ap.add_argument('--plot', action='store_true',
                    help='Generate dark-theme latency chart after benchmarking')
    args = ap.parse_args()

    provenance = _check_provenance()

    slug, machine_info = get_machine_id()
    torch_device       = setup_device(args.device)

    has_torch = importlib.util.find_spec("torch") is not None
    has_mlx   = importlib.util.find_spec("mlx")   is not None
    has_cuda  = False
    has_mps   = False
    if has_torch and torch_device is not None:
        import torch
        has_cuda = (torch_device.type == 'cuda')
        has_mps  = (torch_device.type == 'mps')

    backends_available = ['NumPy']
    if has_torch:
        backends_available.append('PyTorch CPU')
    if has_cuda:
        backends_available.append('PyTorch CUDA')
    if has_mps:
        backends_available.append('PyTorch MPS')
    if has_mlx:
        backends_available.append('MLX GPU')

    print("=" * 68)
    print(f"  exp-arxiv-01 mfcct — MFCCT vs MFCC (real audio)")
    print(f"  {PAPER}")
    print(f"  Provenance : {provenance}")
    print(f"  Machine    : {slug}")
    print(f"  Accel      : {machine_info['accelerator']}")
    print(f"  Device     : {torch_device}")
    print(f"  Backends   : {', '.join(backends_available)}  (detected)")
    print(f"  Warmup: {N_WARMUP}   Timed: {N_TIMED}   Trials: {N_TRIALS}")
    print("=" * 68)

    if not DATASET_DIR.exists():
        print(f"\nERROR: dataset not found at {DATASET_DIR}")
        print("  Run:  python dataset/gen_clips.py")
        return

    print(f"\nLoading clips from {DATASET_DIR} ...")
    clips = load_clips()
    if not clips:
        print("No clips loaded. Aborting.")
        return

    W_r_np, W_i_np = build_meltf_weights()
    fb_np           = build_mel_filterbank()
    D_np            = build_dct_matrix()
    window_np       = _hann(FRAME_LEN)

    results      = {}
    backends_run = []

    for secs, X_np in sorted(clips.items()):
        B = X_np.shape[0]
        print(f"\n--- {secs:3d}s  ({B} frames) ---")
        print(f"  {'Frontend':<14}  {'Backend':<16}  {'median ms':>10}  {'[P25, P75]':>20}")
        print(f"  {'-'*65}")

        def row(fe, be, trial_medians):
            median, p25, p75, mean, std = stats(trial_medians)
            results[(fe, be, secs)] = trial_medians
            if be not in backends_run:
                backends_run.append(be)
            print(f"  {fe:<14}  {be:<16}  {median:>10.4f}  [{p25:.4f}, {p75:.4f}]")

        # ── NumPy ─────────────────────────────────────────────────────────────
        row("MFCCT", "NumPy", bench_numpy(mfcct_numpy, X_np, W_r_np, W_i_np, D_np))
        row("MFCC",  "NumPy", bench_numpy(mfcc_numpy,  X_np, window_np, fb_np, D_np))

        # ── PyTorch (CPU / CUDA / MPS) ────────────────────────────────────────
        if has_torch and torch_device is not None:
            import torch
            X_tc   = torch.from_numpy(X_np)
            Wr_tc  = torch.from_numpy(W_r_np)
            Wi_tc  = torch.from_numpy(W_i_np)
            fb_tc  = torch.from_numpy(fb_np)
            D_tc   = torch.from_numpy(D_np)
            win_tc = torch.from_numpy(window_np)

            # CPU
            fn_mt_cpu = lambda: torch.log(
                (X_tc @ Wr_tc.T) ** 2 + (X_tc @ Wi_tc.T) ** 2 + 1e-6
            ) @ D_tc.T
            fn_st_cpu = lambda: torch.log(
                (torch.abs(torch.fft.rfft(X_tc * win_tc)) ** 2) @ fb_tc.T + 1e-6
            ) @ D_tc.T
            row("MFCCT", "PyTorch CPU", bench_torch(fn_mt_cpu, lambda: None))
            row("MFCC",  "PyTorch CPU", bench_torch(fn_st_cpu, lambda: None))

            # CUDA or MPS
            if has_cuda or has_mps:
                dev    = torch_device
                be_lbl = "PyTorch CUDA" if has_cuda else "PyTorch MPS"
                X_dv   = X_tc.to(dev)
                Wr_dv  = Wr_tc.to(dev)
                Wi_dv  = Wi_tc.to(dev)
                fb_dv  = fb_tc.to(dev)
                D_dv   = D_tc.to(dev)
                win_dv = win_tc.to(dev)
                sync_fn = lambda: sync(dev)

                fn_mt_dv = lambda: torch.log(
                    (X_dv @ Wr_dv.T) ** 2 + (X_dv @ Wi_dv.T) ** 2 + 1e-6
                ) @ D_dv.T
                fn_st_dv = lambda: torch.log(
                    (torch.abs(torch.fft.rfft(X_dv * win_dv)) ** 2) @ fb_dv.T + 1e-6
                ) @ D_dv.T
                row("MFCCT", be_lbl, bench_torch(fn_mt_dv, sync_fn))
                row("MFCC",  be_lbl, bench_torch(fn_st_dv, sync_fn))

        # ── MLX ───────────────────────────────────────────────────────────────
        if has_mlx:
            import mlx.core as mx
            X_mx   = mx.array(X_np)
            Wr_mx  = mx.array(W_r_np)
            Wi_mx  = mx.array(W_i_np)
            fb_mx  = mx.array(fb_np)
            D_mx   = mx.array(D_np)
            win_mx = mx.array(window_np)

            fn_mt_mlx = lambda: mx.log(
                (X_mx @ Wr_mx.T) ** 2 + (X_mx @ Wi_mx.T) ** 2 + 1e-6
            ) @ D_mx.T
            fn_st_mlx = lambda: mx.log(
                mx.abs(mx.fft.rfft(X_mx * win_mx)) ** 2 @ fb_mx.T + 1e-6
            ) @ D_mx.T
            row("MFCCT", "MLX GPU", bench_mlx(fn_mt_mlx))
            row("MFCC",  "MLX GPU", bench_mlx(fn_st_mlx))

    # ── stdout summary ────────────────────────────────────────────────────────
    print("\n" + "=" * 90)
    print("  SUMMARY — best backend per (frontend, duration)")
    print("=" * 90)
    print(f"  {'Secs':>5}  {'MFCCT best':>36}  {'MFCC best':>36}  {'Speedup':>8}")
    print(f"  {'-'*90}")

    for secs in sorted(clips.keys()):
        m_vals = {k: np.median(v) for k, v in results.items()
                  if k[0] == 'MFCCT' and k[2] == secs}
        s_vals = {k: np.median(v) for k, v in results.items()
                  if k[0] == 'MFCC'  and k[2] == secs}
        if not m_vals or not s_vals:
            continue
        mk = min(m_vals, key=m_vals.get)
        sk = min(s_vals, key=s_vals.get)
        mv, _, _, _, _ = stats(results[mk])
        sv, _, _, _, _ = stats(results[sk])
        spd = sv / mv if mv > 0 else float('nan')
        print(f"  {secs:4d}s  {mk[1]+' '+f'{mv:.4f}ms':>36}"
              f"  {sk[1]+' '+f'{sv:.4f}ms':>36}  {spd:>7.2f}x")

    print()
    csv_path, _ = write_csv_files(results, clips, slug, RESULTS_DIR)
    write_report(results, clips, machine_info, slug, provenance,
                 RESULTS_DIR, backends_run)

    if args.plot:
        plot_results(csv_path, slug, RESULTS_DIR)

    print(f"\nDone.  Results in {RESULTS_DIR}/{slug}_mfcct_bench.{{csv,txt,png}}")


if __name__ == "__main__":
    main()
