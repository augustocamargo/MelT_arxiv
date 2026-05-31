#!/usr/bin/env python3
"""
energy_melt.py — Energy benchmark: MelTF vs STFT+Mel
======================================================
Paper : NDFT as Matrix Multiplication: Efficient Single-Stage Audio Frontends
        for Modern Accelerators
Author: Augusto Camargo — Universidade de São Paulo

Companion to : benchmark_v2_melt.py  (latency)
Mirrors      : Same durations [1,3,5,10,20,40,80,160], same real LibriSpeech
               audio (dataset/librispeech/5-160/), same
               N_TRIALS × (N_WARMUP + N_TIMED) latency methodology.
               Adds GPU/chip power sampling on top of every (frontend, secs)
               cell — output CSV extends the benchmark CSV with power/energy
               columns so both experiments are directly comparable.

  NVIDIA  : pynvml power sampling at NVML_SAMPLE_MS intervals while
             computation loops for TARGET_ENERGY_S seconds after latency.
             Energy = mean_power_W × mean_call_latency_s × 1000 mJ
  Apple   : powermetrics chip-level GPU+CPU power (requires sudo).
             Falls back to latency-only if not root.
  CPU-only: latency only; energy columns written as NaN.

Usage
-----
    python3 energy_melt.py
    sudo python3 energy_melt.py          # Apple: enables powermetrics
    python3 energy_melt.py --device cuda
    python3 energy_melt.py --plot

Output (results_melt/ — same folder as this script)
----------------------------------------------------
    {slug}_energy_melt.csv
    {slug}_energy_melt.txt
    {slug}_energy_melt.png   (with --plot)

Requirements
------------
    pip install torch numpy soundfile pynvml
"""

import argparse
import csv
import datetime
import math
import os
import hashlib
import platform
import re
import socket
import subprocess
import subprocess as _sp
import sys
import time
import threading
import warnings
from pathlib import Path

# ── thread control — must precede NumPy / PyTorch import ──────────────────────
# Identical to benchmark_v2_melt.py: pins NumPy (OpenBLAS/MKL/Accelerate)
# and PyTorch CPU to 1 thread for reproducibility.
os.environ.setdefault("OMP_NUM_THREADS",      "1")
os.environ.setdefault("MKL_NUM_THREADS",      "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import soundfile as sf
import torch

warnings.filterwarnings("ignore", category=UserWarning)

try:
    import pynvml as nvml
    nvml.nvmlInit()
    HAS_NVML = True
except Exception:
    HAS_NVML = False

# ── paper tag ─────────────────────────────────────────────────────────────────
PAPER = ("NDFT as Matrix Multiplication: Efficient Single-Stage "
         "Audio Frontends for Modern Accelerators")

DATASET_DIR = Path(__file__).parent.parent.parent / "dataset" / "librispeech" / "5-160"
RESULTS_DIR = Path(__file__).parent / "results_melt"

# ── DSP parameters (identical to benchmark_v2_melt.py) ───────────────────────
SR        = 16_000
FRAME_LEN = 400
HOP_LEN   = 160
N_FFT     = 400
N_FREQS   = N_FFT // 2 + 1
N_MELS    = 80
F_MIN     = 80.0
F_MAX     = 7_600.0

# ── benchmark parameters (identical to benchmark_v2_melt.py) ─────────────────
N_WARMUP  = 50
N_TIMED   = 200
N_TRIALS  = 20
DURATIONS = [1, 3, 5, 10, 20, 40, 80, 160]

# ── energy-specific parameters ────────────────────────────────────────────────
N_ENERGY_TRIALS  = 10         # independent power measurement runs (warmup once before all)
TARGET_ENERGY_S  = 2.0        # per NVIDIA trial: loop computation for this many seconds (≥20 pynvml samples @ 100 ms)
N_POWER_WARMUP   = 20         # warmup calls before the first trial (steady-state, not repeated)
NVML_SAMPLE_MS   = 100        # pynvml poll interval (ms)
POWERMETRICS_NS  = 3          # powermetrics -n samples per trial
POWERMETRICS_INT = 500        # powermetrics -i interval (ms); computation loops until pm exits

FRONTEND_NAMES = ['MelTF', 'STFT+Mel']


# ═══════════════════════════════════════════════════════════════════════════════
# PROVENANCE
# ═══════════════════════════════════════════════════════════════════════════════

def _script_provenance():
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
    for l in body_lines:
        row(l)
    row('')
    row(f'Provenance : {prov}')
    print('╚' + hr + '╝')


def _check_provenance():
    prov, dirty, no_git = _script_provenance()
    if dirty:
        _warn_box(
            '  WARNING: UNCOMMITTED CHANGES DETECTED',
            ['Results from this run will NOT be reproducible',
             'from the commit hash alone.  Commit your edits',
             'before running a paper-quality benchmark.'],
            prov,
        )
        if input('\n  Continue anyway? [Y/n]: ').strip().lower() == 'n':
            sys.exit(1)
    elif no_git:
        _warn_box(
            '  WARNING: NO GIT REPOSITORY DETECTED',
            ['Provenance is recorded as a file hash only.',
             'Results cannot be traced to a specific commit.',
             'Consider running from inside the git repository.'],
            prov,
        )
        if input('\n  Continue anyway? [Y/n]: ').strip().lower() == 'n':
            sys.exit(1)
    return prov


def _lib_versions():
    import importlib.metadata as _meta
    vers = {}
    for pkg in ['torch', 'numpy', 'soundfile', 'pynvml']:
        try:
            vers[pkg] = _meta.version(pkg)
        except Exception:
            try:
                vers[pkg] = __import__(pkg).__version__
            except Exception:
                vers[pkg] = 'n/a'
    return vers


# ═══════════════════════════════════════════════════════════════════════════════
# MACHINE DETECTION
# ═══════════════════════════════════════════════════════════════════════════════

def _slug(s):
    for ch in ' /\\:(),':
        s = s.replace(ch, '_')
    while '__' in s:
        s = s.replace('__', '_')
    return s.strip('_')


def get_machine_id():
    hostname = socket.gethostname()
    info = {'hostname': hostname, 'os': platform.platform(),
            'python': sys.version.split()[0],
            'accelerator': 'unknown', 'backend': 'cpu'}
    if HAS_NVML:
        try:
            h = nvml.nvmlDeviceGetHandleByIndex(0)
            name = nvml.nvmlDeviceGetName(h)
            if isinstance(name, bytes): name = name.decode()
            info.update(accelerator=name, backend='cuda')
            return f"{_slug(hostname)}_{_slug(name)}", info
        except Exception:
            pass
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
                           capture_output=True, text=True, timeout=5)
        name = r.stdout.strip().splitlines()[0].strip()
        if name:
            info.update(accelerator=name, backend='cuda')
            return f"{_slug(hostname)}_{_slug(name)}", info
    except Exception:
        pass
    if platform.system() == 'Darwin' and platform.machine() == 'arm64':
        chip = 'Apple_Silicon'
        try:
            r = subprocess.run(['system_profiler', 'SPHardwareDataType'],
                               capture_output=True, text=True, timeout=10)
            for line in r.stdout.splitlines():
                if 'Chip:' in line:
                    chip = _slug(line.split(':', 1)[1].strip()); break
        except Exception:
            pass
        info.update(accelerator=chip, backend='mps')
        return f"{_slug(hostname)}_{chip}", info
    cpu_name = _slug(platform.processor() or 'cpu')
    info.update(accelerator=cpu_name, backend='cpu')
    return f"{_slug(hostname)}_{cpu_name}", info


# ═══════════════════════════════════════════════════════════════════════════════
# DEVICE SETUP
# ═══════════════════════════════════════════════════════════════════════════════

def setup_device(force=None):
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
        torch.backends.cudnn.allow_tf32        = True
        torch.backends.cudnn.benchmark         = False
    torch.set_num_threads(1)
    return dev


def sync(device):
    if device.type == 'cuda':  torch.cuda.synchronize()
    elif device.type == 'mps': torch.mps.synchronize()


# ═══════════════════════════════════════════════════════════════════════════════
# DSP HELPERS  (identical to benchmark_v2_melt.py)
# ═══════════════════════════════════════════════════════════════════════════════

def extract_frames(audio, frame_len, hop_len):
    n_frames = max(1, (len(audio) - frame_len) // hop_len + 1)
    idx = np.arange(frame_len)[None, :] + hop_len * np.arange(n_frames)[:, None]
    return audio[idx].astype(np.float32)

def _hz_to_mel(hz): return 2595.0 * math.log10(1.0 + hz / 700.0)
def _mel_to_hz(mel): return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)
def _hann(N):
    n = np.arange(N, dtype=np.float64)
    return (0.5 - 0.5 * np.cos(2.0 * math.pi * n / (N - 1))).astype(np.float32)

def build_mel_filterbank():
    mel_pts = np.linspace(_hz_to_mel(F_MIN), _hz_to_mel(F_MAX), N_MELS + 2)
    hz_pts  = np.array([_mel_to_hz(m) for m in mel_pts])
    fbin    = hz_pts / (SR / 2) * (N_FREQS - 1)
    fb = np.zeros((N_MELS, N_FREQS), dtype=np.float32)
    for m in range(1, N_MELS + 1):
        lo, ctr, hi = fbin[m-1], fbin[m], fbin[m+1]
        for k in range(N_FREQS):
            if lo < k < ctr:    fb[m-1, k] = (k - lo) / (ctr - lo)
            elif ctr <= k < hi: fb[m-1, k] = (hi - k) / (hi - ctr)
    return fb

def build_meltf_weights():
    mel_pts = np.linspace(_hz_to_mel(F_MIN), _hz_to_mel(F_MAX), N_MELS + 2)[1:-1]
    freqs   = np.array([_mel_to_hz(m) for m in mel_pts], dtype=np.float64)
    n       = np.arange(FRAME_LEN, dtype=np.float64)
    win     = _hann(FRAME_LEN)
    phase   = 2.0 * math.pi * np.outer(freqs, n) / SR
    return (np.cos(phase) * win).astype(np.float32), (np.sin(phase) * win).astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════════════
# AUDIO LOADER  (identical to benchmark_v2_melt.py)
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
# TIMING HARNESS  (identical to benchmark_v2_melt.py)
# ═══════════════════════════════════════════════════════════════════════════════

def bench_torch(fn, sync_fn):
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


def stats(trial_medians):
    return (float(np.median(trial_medians)),
            float(np.percentile(trial_medians, 25)),
            float(np.percentile(trial_medians, 75)),
            float(trial_medians.mean()),
            float(trial_medians.std(ddof=1)))


# ═══════════════════════════════════════════════════════════════════════════════
# POWER SAMPLING — NVIDIA
# ═══════════════════════════════════════════════════════════════════════════════

class NvmlPowerSampler:
    def __init__(self, gpu_idx=0):
        self._handle  = nvml.nvmlDeviceGetHandleByIndex(gpu_idx)
        self._samples = []
        self._stop    = threading.Event()
        self._thread  = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                self._samples.append(nvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0)
            except Exception:
                pass
            self._stop.wait(NVML_SAMPLE_MS / 1000.0)

    def __enter__(self):  self._thread.start(); return self
    def __exit__(self, *_): self._stop.set(); self._thread.join(timeout=2)
    def mean_watts(self): return float(np.mean(self._samples)) if self._samples else float('nan')
    def n_samples(self):  return len(self._samples)


# ═══════════════════════════════════════════════════════════════════════════════
# POWER MEASUREMENT — APPLE
# ═══════════════════════════════════════════════════════════════════════════════

_APPLE_PWR_RE = {
    'GPU Power': re.compile(r'GPU Power:\s*([\d.]+)\s*(mW|W)', re.IGNORECASE),
    'CPU Power': re.compile(r'CPU Power:\s*([\d.]+)\s*(mW|W)', re.IGNORECASE),
}

def apple_measure_power_once(fn, sync_fn):
    """
    One powermetrics trial — caller must warmup before calling this.
    Loops fn() until powermetrics finishes collecting its N samples.
    Returns combined GPU+CPU watts, or nan on failure / no sudo.
    """
    if os.geteuid() != 0:
        return float('nan')
    cmd = ['powermetrics', '--samplers', 'gpu_power,cpu_power',
           '-n', str(POWERMETRICS_NS), '-i', str(POWERMETRICS_INT)]
    try:
        pm = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except Exception:
        return float('nan')
    while pm.poll() is None: fn(); sync_fn()
    try:
        stdout, _ = pm.communicate(timeout=5)
        text = stdout.decode('utf-8', errors='replace')
    except Exception:
        pm.kill(); return float('nan')
    gpu_watts, cpu_watts = [], []
    for line in text.splitlines():
        for key, acc in (('GPU Power', gpu_watts), ('CPU Power', cpu_watts)):
            m = _APPLE_PWR_RE[key].search(line)
            if m:
                val = float(m.group(1))
                acc.append(val / 1000.0 if m.group(2).lower() == 'mw' else val)
    mean_gpu = float(np.mean(gpu_watts)) if gpu_watts else float('nan')
    mean_cpu = float(np.mean(cpu_watts)) if cpu_watts else float('nan')
    if math.isnan(mean_gpu) or math.isnan(mean_cpu):
        return float('nan')
    return mean_gpu + mean_cpu


# ═══════════════════════════════════════════════════════════════════════════════
# CELL RUNNER  — latency (benchmark methodology) + power
# ═══════════════════════════════════════════════════════════════════════════════

def run_cell(fn, sync_fn, device):
    """
    Latency : N_TRIALS × (N_WARMUP + N_TIMED), identical to benchmark_v2_melt.py.
    Power   : warmup once (steady-state), then N_ENERGY_TRIALS independent runs.
              NVIDIA — each trial loops fn() for TARGET_ENERGY_S seconds.
              Apple  — each trial loops fn() until powermetrics finishes.
    Returns : (summary_dict, power_trials_list)
              summary_dict  — flat row for the summary CSV / report.
              power_trials_list — raw per-trial W readings for the raw CSV.
    """
    # ── latency (identical to benchmark) ─────────────────────────────────────
    trial_medians = bench_torch(fn, sync_fn)
    median_ms, p25_ms, p75_ms, mean_ms, std_ms = stats(trial_medians)

    result = {
        'median_ms':      round(median_ms, 6),
        'p25_ms':         round(p25_ms,    6),
        'p75_ms':         round(p75_ms,    6),
        'mean_ms':        round(mean_ms,   6),
        'std_ms':         round(std_ms,    6),
        'n_trials':       N_TRIALS,
        'power_w':        float('nan'),
        'p25_power_w':    float('nan'),
        'p75_power_w':    float('nan'),
        'std_power_w':    float('nan'),
        'n_power_trials': 0,
        'energy_mj':      float('nan'),
        'energy_method':  'none',
    }
    power_trials = []

    # ── power — warmup once, then N_ENERGY_TRIALS ─────────────────────────────
    if device.type == 'cuda' and HAS_NVML:
        for _ in range(N_POWER_WARMUP): fn(); sync_fn()
        for _ in range(N_ENERGY_TRIALS):
            t_start = time.perf_counter()
            with NvmlPowerSampler() as ps:
                while time.perf_counter() - t_start < TARGET_ENERGY_S:
                    sync_fn(); fn(); sync_fn()
            if ps.n_samples() > 0:
                power_trials.append(ps.mean_watts())
        result['energy_method'] = 'pynvml'

    elif device.type == 'mps':
        for _ in range(N_POWER_WARMUP): fn(); sync_fn()
        for _ in range(N_ENERGY_TRIALS):
            w = apple_measure_power_once(fn, sync_fn)
            if not math.isnan(w):
                power_trials.append(w)
        result['energy_method'] = ('powermetrics' if power_trials
                                   else 'timing_only (re-run with sudo for energy)')

    if power_trials:
        pt = np.array(power_trials)
        median_pw = float(np.median(pt))
        result.update(
            power_w        = round(median_pw, 3),
            p25_power_w    = round(float(np.percentile(pt, 25)), 3),
            p75_power_w    = round(float(np.percentile(pt, 75)), 3),
            std_power_w    = round(float(pt.std(ddof=1)) if len(pt) > 1 else 0.0, 3),
            n_power_trials = len(pt),
            energy_mj      = round(median_pw * (median_ms / 1000.0) * 1000.0, 4),
        )

    return result, power_trials


# ═══════════════════════════════════════════════════════════════════════════════
# OUTPUT
# ═══════════════════════════════════════════════════════════════════════════════

def write_csv(rows, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f'  → {path}')


def write_raw_power_csv(power_raw, path):
    """
    power_raw: list of (frontend, secs, frames, device, [power_w per trial])
    Mirrors benchmark's {slug}_bench_raw.csv — one row per trial.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['frontend', 'secs', 'frames', 'device', 'trial', 'power_w'])
        for fe, secs, frames, device, trials in power_raw:
            for i, pw in enumerate(trials):
                w.writerow([fe, secs, frames, device, i, f'{pw:.6f}'])
    print(f'  → {path}')


def write_report(rows, machine_info, slug, path, provenance):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    sep      = '─' * 68
    is_apple = machine_info['backend'] == 'mps'
    is_root  = os.geteuid() == 0

    secs_present = sorted({r['secs'] for r in rows})

    out = [
        '=' * 70,
        'ENERGY REPORT  —  MelTF vs STFT+Mel  (real LibriSpeech audio)',
        f'Paper     : {PAPER}',
        f'Script    : exp-arxiv-02 / energy_melt.py',
        f'Provenance: {provenance}',
        f'Generated : {datetime.datetime.now().isoformat()}',
        f'Machine   : {slug}',
        f'Host      : {machine_info["hostname"]}',
        f'Accel     : {machine_info["accelerator"]}',
        f'Backend   : {machine_info["backend"]}',
        f'OS        : {machine_info["os"]}',
        f'Python    : {machine_info["python"]}',
        f'Energy    : {"pynvml" if not is_apple else ("powermetrics" if is_root else "TIMING ONLY — re-run with sudo")}',
        '=' * 70,
        '',
        f'── Libraries  {sep[13:]}',
        *[f'  {k:<14} {v}' for k, v in _lib_versions().items()],
        '',
        f'── DSP Parameters  {sep[18:]}',
        f'  SR={SR}  FRAME_LEN={FRAME_LEN}  HOP_LEN={HOP_LEN}',
        f'  N_MELS={N_MELS}  F_MIN={F_MIN}  F_MAX={F_MAX}',
        f'  Durations: {DURATIONS} s',
        '',
        f'── Benchmark Parameters  {sep[23:]}',
        f'  N_WARMUP={N_WARMUP}  N_TIMED={N_TIMED}  N_TRIALS={N_TRIALS}',
        f'  Metric: median of {N_TRIALS} trial-medians (each trial = median of {N_TIMED} calls after {N_WARMUP} warmups)',
        f'  (identical to benchmark_v2_melt.py)',
        '',
        f'── Energy Parameters  {sep[20:]}',
        f'  N_ENERGY_TRIALS={N_ENERGY_TRIALS}  TARGET_ENERGY_S={TARGET_ENERGY_S}  N_POWER_WARMUP={N_POWER_WARMUP}  NVML_SAMPLE_MS={NVML_SAMPLE_MS}',
        f'  Warmup: {N_POWER_WARMUP} calls once before all trials (steady-state)',
        '  Formula: energy_mj = median_power_W × median_latency_s × 1000',
        '  NOTE: NVIDIA power includes idle board baseline (not idle-subtracted).',
        '',
    ]
    if is_apple and not is_root:
        out += ['⚠  Apple energy requires sudo.  Re-run: sudo python3 energy_melt.py', '']

    # ── latency table ─────────────────────────────────────────────────────────
    out += [f'── Latency (median_ms)  {sep[22:]}', '']
    col_w = 14
    header = f'  {"Dur":>5}  {"Frames":>6}'
    for fe in FRONTEND_NAMES:
        header += f'  {fe[:12]:>{col_w}}'
    out += [header, '  ' + '-' * (len(header) - 2)]
    for secs in secs_present:
        B   = next((r['frames'] for r in rows if r['secs'] == secs), '?')
        row = f'  {secs:4d}s  {B:6}'
        for fe in FRONTEND_NAMES:
            r = next((r for r in rows if r['frontend'] == fe and r['secs'] == secs), None)
            row += f'  {r["median_ms"]:>{col_w}.4f}' if r else f'  {"—":>{col_w}}'
        out.append(row)

    # ── power table (W, median [P25, P75]) ───────────────────────────────────
    out += ['', f'── Power (W)  median [P25, P75]  {sep[31:]}', '']
    hdr_pw = f'  {"Dur":>5}  {"Frames":>6}'
    for fe in FRONTEND_NAMES:
        hdr_pw += f'  {fe[:16]:>22}'
    out += [hdr_pw, '  ' + '-' * (len(hdr_pw) - 2)]
    for secs in secs_present:
        B   = next((r['frames'] for r in rows if r['secs'] == secs), '?')
        row = f'  {secs:4d}s  {B:6}'
        for fe in FRONTEND_NAMES:
            r = next((r for r in rows if r['frontend'] == fe and r['secs'] == secs), None)
            if r and not math.isnan(r['power_w']):
                row += f'  {r["power_w"]:>6.3f} [{r["p25_power_w"]:>6.3f},{r["p75_power_w"]:>6.3f}]'
            else:
                row += f'  {"n/a":>22}'
        out.append(row)

    # ── energy table ──────────────────────────────────────────────────────────
    out += ['', f'── Energy (mJ)  {sep[14:]}', '']
    header2 = f'  {"Dur":>5}  {"Frames":>6}'
    for fe in FRONTEND_NAMES:
        header2 += f'  {fe[:12]:>{col_w}}'
    out += [header2, '  ' + '-' * (len(header2) - 2)]
    for secs in secs_present:
        B   = next((r['frames'] for r in rows if r['secs'] == secs), '?')
        row = f'  {secs:4d}s  {B:6}'
        for fe in FRONTEND_NAMES:
            r = next((r for r in rows if r['frontend'] == fe and r['secs'] == secs), None)
            if r and not math.isnan(r['energy_mj']):
                row += f'  {r["energy_mj"]:>{col_w}.4f}'
            else:
                row += f'  {"n/a":>{col_w}}'
        out.append(row)

    # ── speedup table ─────────────────────────────────────────────────────────
    out += ['', f'── Speedup — STFT+Mel / MelTF  {sep[30:]}', '',
            f'  {"Dur":>5}  {"MelTF (ms)":>14}  {"STFT+Mel (ms)":>14}  {"Lat ×":>7}'
            f'  {"MelTF (mJ)":>12}  {"STFT+Mel (mJ)":>14}  {"Erg ×":>7}',
            '  ' + '-' * 80]
    for secs in secs_present:
        m = next((r for r in rows if r['frontend'] == 'MelTF'    and r['secs'] == secs), None)
        s = next((r for r in rows if r['frontend'] == 'STFT+Mel' and r['secs'] == secs), None)
        if not m or not s: continue
        lat_spd = s['median_ms'] / m['median_ms'] if m['median_ms'] > 0 else float('nan')
        erg_m   = m['energy_mj']
        erg_s   = s['energy_mj']
        erg_spd = erg_s / erg_m if (not math.isnan(erg_m) and not math.isnan(erg_s) and erg_m > 0) else float('nan')
        out.append(
            f'  {secs:4d}s  {m["median_ms"]:>14.4f}  {s["median_ms"]:>14.4f}  {lat_spd:>6.2f}×'
            f'  {erg_m if not math.isnan(erg_m) else "n/a":>12}  '
            f'{erg_s if not math.isnan(erg_s) else "n/a":>14}  '
            f'{"n/a" if math.isnan(erg_spd) else f"{erg_spd:.2f}×":>7}'
        )
    out += ['',
            'Apple energy = GPU + CPU (chip-level, powermetrics).',
            'NVIDIA energy = GPU die only (pynvml nvmlDeviceGetPowerUsage).', '']

    with open(path, 'w') as f:
        f.write('\n'.join(out))
    print(f'  → {path}')


# ═══════════════════════════════════════════════════════════════════════════════
# PLOT
# ═══════════════════════════════════════════════════════════════════════════════

def plot_results(rows, slug, out_path):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('  [plot] matplotlib not available — skipping.')
        return

    BG        = '#161616'; PANEL    = '#1e1e1e'
    MELTF_C   = '#5BA4CF'; STFT_C   = '#D95F5F'
    GRID_C    = '#2a2a2a'; TICK_C   = '#888888'
    TITLE_C   = '#dddddd'; SUB_C    = '#555555'
    MELTF_BOX = '#1c3a54'; STFT_BOX = '#4a1a1a'

    secs_list = sorted({r['secs'] for r in rows})
    has_energy = any(not math.isnan(r['energy_mj']) for r in rows)
    metric     = 'energy_mj' if has_energy else 'median_ms'
    ylabel     = 'energy (mJ)' if has_energy else 'latency (ms)'

    def series(fe):
        return [next((r[metric] for r in rows
                      if r['frontend'] == fe and r['secs'] == s), float('nan'))
                for s in secs_list]

    my = np.array(series('MelTF'))
    sy = np.array(series('STFT+Mel'))

    fig, ax = plt.subplots(figsize=(11, 6))
    fig.patch.set_facecolor(BG); ax.set_facecolor(PANEL)
    x = np.arange(len(secs_list))

    ax.fill_between(x, my * 0.97, my * 1.03, color=MELTF_C, alpha=0.10, zorder=2)
    ax.fill_between(x, sy * 0.97, sy * 1.03, color=STFT_C,  alpha=0.10, zorder=2)
    ax.plot(x, my, color=MELTF_C, linewidth=2.2, marker='o', markersize=7,
            markerfacecolor=MELTF_C, markeredgewidth=0, zorder=4, label='MelTF')
    ax.plot(x, sy, color=STFT_C,  linewidth=2.2, linestyle='--', marker='o',
            markersize=7, markerfacecolor=STFT_C, markeredgewidth=0, zorder=4,
            label='STFT+Mel')

    y_max     = max(float(np.nanmax(sy)), float(np.nanmax(my))) * 1.65
    threshold = y_max * 0.15
    for i in range(len(secs_list)):
        if math.isnan(my[i]) or math.isnan(sy[i]): continue
        m_dy = +y_max * 0.08 if my[i] < threshold else -y_max * 0.09
        m_dx = -0.05 if my[i] < threshold else 0.0
        s_dx =  0.08 if my[i] < threshold else 0.0
        for yi, color, box, label in [
            (my[i], MELTF_C, MELTF_BOX, f'MelTF\n{my[i]:.3f}'),
            (sy[i], STFT_C,  STFT_BOX,  f'STFT+Mel\n{sy[i]:.3f}'),
        ]:
            dy = m_dy if color == MELTF_C else +y_max * 0.09
            dx = m_dx if color == MELTF_C else s_dx
            ax.annotate(label, xy=(i, yi), xytext=(i + dx, yi + dy),
                        ha='center', va='center', fontsize=8.2, color='white',
                        fontfamily='monospace',
                        bbox=dict(boxstyle='round,pad=0.32', facecolor=box,
                                  edgecolor=color, linewidth=0.8, alpha=0.93),
                        arrowprops=dict(arrowstyle='-', color=color, lw=0.8), zorder=6)

    ax.set_xlim(-0.55, len(secs_list) - 0.45)
    ax.set_ylim(-y_max * 0.02, y_max)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{s}s' for s in secs_list], color=TICK_C, fontsize=11)
    ax.tick_params(axis='x', length=0, pad=6)
    ax.tick_params(axis='y', length=3, colors=TICK_C, labelsize=10)
    ax.set_ylabel(ylabel, color=TICK_C, fontsize=11, labelpad=8)
    for sp in ['top', 'right']:   ax.spines[sp].set_visible(False)
    for sp in ['bottom', 'left']: ax.spines[sp].set_color('#333333')
    ax.grid(axis='y', color=GRID_C, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc='upper left', frameon=False, labelcolor=TITLE_C,
              fontsize=11, handlelength=2.6, handletextpad=0.6)

    plt.subplots_adjust(top=0.80, bottom=0.09, left=0.10, right=0.97)
    fig.text(0.10, 0.96, f'MelTF vs STFT+Mel — {ylabel}  [{slug}]',
             color=TITLE_C, fontsize=13, fontweight='bold', ha='left', va='bottom')
    fig.text(0.10, 0.915,
             'lower is better' + ('' if has_energy else
             '  ·  energy n/a (re-run with sudo / pynvml)'),
             color=SUB_C, fontsize=9, ha='left', va='bottom')
    plt.savefig(str(out_path), dpi=150, facecolor=BG, bbox_inches='tight')
    plt.close()
    print(f'  → {out_path}')


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description=f'exp-arxiv-02 energy_melt — {PAPER}')
    ap.add_argument('--device', metavar='DEV',
                    help='Force torch device (cpu / cuda / mps)')
    ap.add_argument('--plot', action='store_true',
                    help='Generate dark-theme energy chart after benchmarking')
    args = ap.parse_args()

    provenance = _check_provenance()

    slug, machine_info = get_machine_id()
    device = setup_device(args.device)
    machine_info['device'] = str(device)
    is_apple = machine_info['backend'] == 'mps'
    is_root  = os.geteuid() == 0

    print(f'\n[energy_melt] {PAPER}')
    print(f'  provenance: {provenance}')
    print(f'  machine   : {slug}')
    print(f'  device    : {device}  ({machine_info["accelerator"]})')
    print(f'  results → : {RESULTS_DIR}')
    print(f'  warmup={N_WARMUP}  timed={N_TIMED}  trials={N_TRIALS}  energy_trials={N_ENERGY_TRIALS}  energy_target={TARGET_ENERGY_S}s')
    if device.type == 'cuda' and HAS_NVML:
        print(f'  energy    : pynvml (every {NVML_SAMPLE_MS} ms)')
    elif is_apple and is_root:
        print(f'  energy    : powermetrics (root ✓)')
    elif is_apple:
        print(f'  energy    : ⚠ timing only — re-run with sudo for energy')

    if not DATASET_DIR.exists():
        print(f'\nERROR: dataset not found at {DATASET_DIR}')
        print('  Run:  python dataset/gen_clips.py')
        return

    print(f'\nLoading clips from {DATASET_DIR} ...')
    clips = load_clips()
    if not clips:
        print('No clips loaded. Aborting.')
        return

    W_r_np, W_i_np = build_meltf_weights()
    fb_np           = build_mel_filterbank()
    window_np       = _hann(FRAME_LEN)

    Wr_tc  = torch.from_numpy(W_r_np).to(device)
    Wi_tc  = torch.from_numpy(W_i_np).to(device)
    fb_tc  = torch.from_numpy(fb_np).to(device)
    win_tc = torch.from_numpy(window_np).to(device)

    sync_fn = lambda: sync(device)

    results   = []
    power_raw = []   # list of (fe, secs, B, device_str, [power_w per trial])

    print(f'\n{"─"*76}')
    print(f'  {"Frontend":<14}  {"Dur":>5}  {"Frames":>6}  '
          f'{"median ms":>10}  {"P25 ms":>8}  {"P75 ms":>8}  '
          f'{"pwr med W":>10}  {"[P25,P75]":>16}  {"mJ":>8}')
    print(f'  {"─"*73}')

    for secs, X_np in sorted(clips.items()):
        B    = X_np.shape[0]
        X_tc = torch.from_numpy(X_np).to(device)

        fn_meltf = lambda: torch.log(
            (X_tc @ Wr_tc.T) ** 2 + (X_tc @ Wi_tc.T) ** 2 + 1e-6)
        fn_stft  = lambda: torch.log(
            (torch.abs(torch.fft.rfft(X_tc * win_tc)) ** 2) @ fb_tc.T + 1e-6)

        for fe, fn in [('MelTF', fn_meltf), ('STFT+Mel', fn_stft)]:
            r, pw_trials = run_cell(fn, sync_fn, device)
            pwr  = f'{r["power_w"]:.3f}'         if not math.isnan(r['power_w'])   else 'n/a'
            iqr  = f'[{r["p25_power_w"]:.3f},{r["p75_power_w"]:.3f}]' \
                   if not math.isnan(r['p25_power_w']) else 'n/a'
            erg  = f'{r["energy_mj"]:.4f}'        if not math.isnan(r['energy_mj']) else 'n/a'
            print(f'  {fe:<14}  {secs:4d}s  {B:6d}  '
                  f'{r["median_ms"]:>10.4f}  {r["p25_ms"]:>8.4f}  {r["p75_ms"]:>8.4f}  '
                  f'{pwr:>10}  {iqr:>16}  {erg:>8}')
            results.append({'frontend': fe, 'secs': secs, 'frames': B,
                            'device': str(device), **r})
            power_raw.append((fe, secs, B, str(device), pw_trials))

    csv_path = RESULTS_DIR / f'{slug}_energy_melt.csv'
    raw_path = RESULTS_DIR / f'{slug}_energy_melt_raw.csv'
    txt_path = RESULTS_DIR / f'{slug}_energy_melt.txt'
    png_path = RESULTS_DIR / f'{slug}_energy_melt.png'

    write_csv(results, str(csv_path))
    write_raw_power_csv(power_raw, str(raw_path))
    write_report(results, machine_info, slug, str(txt_path), provenance)
    if args.plot:
        plot_results(results, slug, png_path)

    print(f'\n[energy_melt] Done.  Results in {RESULTS_DIR}/{slug}_energy_melt.{{csv,raw.csv,txt'
          + (',png' if args.plot else '') + '}}')


if __name__ == '__main__':
    main()
