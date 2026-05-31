#!/usr/bin/env python3
"""
exp-arxiv-03 — Downstream classification
==========================================
Paper : NDFT as Matrix Multiplication: Efficient Single-Stage Audio Frontends
        for Modern Accelerators
Author: Augusto Camargo — Universidade de São Paulo

Downstream classification benchmark using all matmul-native and baseline
frontends as feature extractors.  Features = mean + std of per-frame spectra
over an utterance (simple but standard baseline).  Classifier: k-NN (k=5).

Dataset format
--------------
    corpus-path/
        class_A/
            file1.wav
            file2.flac
            ...
        class_B/
            ...

Tested on:
    NSynth   — 11-class instrument classification (as in exp-19)
    VoxCeleb1 — 2-class gender classification (as in exp-14-gender)
    Any dataset following the class-per-folder layout above.

HW detection: adapted from exp-21-hinv/hinv.py

Usage
-----
    python3 classify.py --corpus-path /path/to/nsynth/train
    python3 classify.py --corpus-path /path/to/nsynth/train \\
                        --test-path   /path/to/nsynth/test
    python3 classify.py --corpus-path /path/to/voxceleb1 --k 5

Output (./results/)
--------------------
    {slug}_clf_{dataset_name}.csv
    {slug}_clf_{dataset_name}.txt

Requirements
------------
    pip install torch numpy soundfile tqdm scikit-learn
"""

import argparse
import csv
import datetime
import hashlib
import math
import os
import platform
import socket
import subprocess
import subprocess as _sp
import sys
import time
from pathlib import Path

import warnings
import numpy as np
import torch

warnings.filterwarnings('ignore', category=UserWarning, message='.*resized.*')
warnings.filterwarnings('ignore', category=UserWarning, message='.*Resize.*')
try:
    import soundfile as sf
    HAS_SOUNDFILE = True
except ImportError:
    HAS_SOUNDFILE = False

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

try:
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, classification_report
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

# ── provenance ────────────────────────────────────────────────────────────────
PAPER = ("NDFT as Matrix Multiplication: Efficient Single-Stage "
         "Audio Frontends for Modern Accelerators")

def _script_provenance():
    """git:<short-hash>[+dirty], or sha256:<hex12> if git is unavailable."""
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
    """Compute provenance; warn loudly and prompt on dirty or no-git."""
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
    """Collect runtime library versions for the report header."""
    import importlib.metadata as _meta
    pkgs = ['torch', 'numpy', 'soundfile', 'tqdm', 'scikit-learn']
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

# ── signal parameters ─────────────────────────────────────────────────────────
SR        = 16_000
FRAME_LEN = 400
HOP_LEN   = 160
N_FFT     = 400
N_FREQS   = N_FFT // 2 + 1

N_MELS   = 80
N_MFCC   = 13
F_MIN    = 80.0
F_MAX    = 7_600.0

# ── classification parameters ─────────────────────────────────────────────────
K_NEIGHBORS  = 5
TEST_SPLIT   = 0.2      # fraction held out if no separate test path
MAX_FILES_PER_CLASS = None  # None = use all
SEED         = 42


# ═══════════════════════════════════════════════════════════════════════════════
# MACHINE DETECTION  (adapted from exp-21-hinv/hinv.py)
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
            'accelerator': 'unknown', 'backend': 'cpu',
            'cpu_threads': torch.get_num_threads()}
    try:
        import pynvml
        pynvml.nvmlInit()
        h    = pynvml.nvmlDeviceGetHandleByIndex(0)
        name = pynvml.nvmlDeviceGetName(h)
        if isinstance(name, bytes): name = name.decode()
        pynvml.nvmlShutdown()
        info.update(accelerator=name, backend='cuda')
        return f"{_slug(hostname)}_{_slug(name)}", info
    except Exception:
        pass
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=name',
                            '--format=csv,noheader'],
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
        return torch.device(force)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def sync(device):
    if device.type == 'cuda':   torch.cuda.synchronize()
    elif device.type == 'mps':  torch.mps.synchronize()


# ═══════════════════════════════════════════════════════════════════════════════
# WEIGHT BUILDERS  (self-contained copy)
# ═══════════════════════════════════════════════════════════════════════════════

def _hz_to_mel(hz): return 2595.0 * math.log10(1.0 + hz / 700.0)
def _mel_to_hz(mel): return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)
def _hann(n):
    k = np.arange(n)
    return (0.5 - 0.5 * np.cos(2 * np.pi * k / (n - 1))).astype(np.float32)

def build_mel_filterbank():
    fft_f = np.linspace(0.0, SR / 2.0, N_FREQS)
    mpts  = np.linspace(_hz_to_mel(F_MIN), _hz_to_mel(F_MAX), N_MELS + 2)
    hpts  = np.array([_mel_to_hz(m) for m in mpts])
    fb    = np.zeros((N_MELS, N_FREQS), dtype=np.float32)
    for m in range(1, N_MELS + 1):
        fl, fc, fr = hpts[m-1], hpts[m], hpts[m+1]
        fb[m-1] = np.clip(np.minimum((fft_f-fl)/(fc-fl+1e-12),
                                      (fr-fft_f)/(fr-fc+1e-12)), 0.0, 1.0)
    return torch.from_numpy(fb)

def build_meltf_weights():
    mpts  = np.linspace(_hz_to_mel(F_MIN), _hz_to_mel(F_MAX), N_MELS+2)[1:-1]
    freqs = np.array([_mel_to_hz(m) for m in mpts])
    n, w  = np.arange(FRAME_LEN), _hann(FRAME_LEN)
    ph    = 2 * np.pi * np.outer(freqs, n) / SR
    return (torch.from_numpy((np.cos(ph)*w).astype(np.float32)),
            torch.from_numpy((-np.sin(ph)*w).astype(np.float32)))

def build_dct_matrix():
    n = np.arange(N_MELS); k = np.arange(N_MFCC)[:, None]
    D = np.cos(np.pi * k * (2*n+1) / (2*N_MELS)).astype(np.float32)
    D[0] /= math.sqrt(N_MELS); D[1:] *= math.sqrt(2.0 / N_MELS)
    return torch.from_numpy(D)


# ═══════════════════════════════════════════════════════════════════════════════
# FRONTEND IMPLEMENTATIONS  (self-contained copy)
# ═══════════════════════════════════════════════════════════════════════════════

def fe_stft_mel(X, window, W_mel):
    Xw = X * window; spec = torch.fft.rfft(Xw, n=N_FFT)
    return (spec.real**2 + spec.imag**2) @ W_mel.T

def fe_mfcc(X, window, W_mel, D):
    Xw = X * window; spec = torch.fft.rfft(Xw, n=N_FFT)
    mel = (spec.real**2 + spec.imag**2) @ W_mel.T
    return torch.log(mel + 1e-6) @ D.T

def fe_meltf(X, W_r, W_i):
    z_r = X @ W_r.T; z_i = X @ W_i.T; return z_r**2 + z_i**2

def fe_mfcct(X, W_r, W_i, D):
    z_r = X @ W_r.T; z_i = X @ W_i.T
    return torch.log(z_r**2 + z_i**2 + 1e-6) @ D.T


FRONTEND_NAMES = ['STFT+Mel', 'MFCC', 'MelTF', 'MFCCT']

# Cross-frontend pairs: (train_frontend, test_frontend)
# Tests whether matmul-native features generalise to a model trained on conventional ones.
CROSS_PAIRS = [
    ('STFT+Mel', 'MelTF'),   # conventional Mel → matmul-native Mel
    ('MFCC',     'MFCCT'),   # conventional MFCC → matmul-native MFCC
]

def make_fn(name, w):
    return {
        'STFT+Mel': lambda X: fe_stft_mel(X, w['window'], w['W_mel']),
        'MFCC':     lambda X: fe_mfcc(X, w['window'], w['W_mel'], w['D']),
        'MelTF':    lambda X: fe_meltf(X, w['W_mel_r'], w['W_mel_i']),
        'MFCCT':    lambda X: fe_mfcct(X, w['W_mel_r'], w['W_mel_i'], w['D']),
    }[name]


# ═══════════════════════════════════════════════════════════════════════════════
# FEATURE EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════════

def extract_features(audio, fn, device):
    """
    Extract mean+std feature vector from a single audio clip using frontend fn.
    Returns 1D numpy array of length 2 × output_dim.
    """
    n = len(audio)
    starts = np.arange(0, n - FRAME_LEN + 1, HOP_LEN)
    if len(starts) == 0:
        audio  = np.pad(audio, (0, FRAME_LEN - n))
        starts = np.array([0])

    frames = np.stack([audio[s:s+FRAME_LEN] for s in starts]).astype(np.float32)
    X      = torch.from_numpy(frames).to(device)

    with torch.inference_mode():
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            feat = fn(X)      # (T, D)
    feat = feat.cpu().numpy()

    mean = feat.mean(axis=0)
    std  = feat.std(axis=0)
    return np.concatenate([mean, std])


# ═══════════════════════════════════════════════════════════════════════════════
# DATASET LOADER
# ═══════════════════════════════════════════════════════════════════════════════

def load_dataset(dataset_path, max_files_per_class=None, reference_class_names=None):
    """
    Load audio dataset from class-per-folder layout.
    Returns (file_paths, labels, class_names).

    reference_class_names : list or None
        When given, class folders are mapped to their index in this reference
        list (train class order).  Folders whose name is not in the reference
        are skipped with a warning.  This prevents silent label mismatch when
        the canonical test split has a different or incomplete folder ordering.
        Always pass reference_class_names when loading a --test-path.
    """
    if not HAS_SOUNDFILE:
        raise RuntimeError("pip install soundfile")

    p = Path(dataset_path)
    class_dirs = sorted([d for d in p.iterdir() if d.is_dir()])
    if not class_dirs:
        raise RuntimeError(f"No class subdirectories found in {dataset_path}")

    if reference_class_names is not None:
        # Map each test folder to its train label index.
        class_names = reference_class_names
        ref_index   = {name: idx for idx, name in enumerate(reference_class_names)}
        files, labels = [], []
        for cls_dir in class_dirs:
            cls_name = cls_dir.name
            if cls_name not in ref_index:
                print(f'  [warn] test class {cls_name!r} not in train class list — skipped')
                continue
            label_idx = ref_index[cls_name]
            cls_files = sorted(cls_dir.rglob('*.wav')) + sorted(cls_dir.rglob('*.flac'))
            if max_files_per_class:
                rng       = np.random.default_rng(SEED + label_idx)
                cls_files = list(rng.choice(cls_files,
                                            size=min(max_files_per_class, len(cls_files)),
                                            replace=False))
            files  += cls_files
            labels += [label_idx] * len(cls_files)
    else:
        class_names = [d.name for d in class_dirs]
        files, labels = [], []
        for label_idx, cls_dir in enumerate(class_dirs):
            cls_files = sorted(cls_dir.rglob('*.wav')) + sorted(cls_dir.rglob('*.flac'))
            if max_files_per_class:
                rng       = np.random.default_rng(SEED + label_idx)
                cls_files = list(rng.choice(cls_files,
                                            size=min(max_files_per_class, len(cls_files)),
                                            replace=False))
            files  += cls_files
            labels += [label_idx] * len(cls_files)

    print(f'  Dataset: {len(class_names)} classes, {len(files)} files')
    for i, name in enumerate(class_names):
        n = labels.count(i)
        print(f'    [{i:2d}] {name:<30} {n:5d} files')

    return files, labels, class_names


def load_manifest(manifest_path, manifest_root, max_files_per_class=None):
    """
    Load dataset from a manifest CSV (vox1_manifest.csv format).
    Required columns: relative_path, gender.
    manifest_root is prepended to relative_path to get the absolute file path.
    Returns (file_paths, labels, class_names).
    """
    if not HAS_SOUNDFILE:
        raise RuntimeError("pip install soundfile")

    manifest_root = Path(manifest_root)
    rows = []
    with open(manifest_path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    if not rows:
        raise RuntimeError(f"Manifest is empty: {manifest_path}")
    if 'relative_path' not in rows[0] or 'gender' not in rows[0]:
        raise RuntimeError("Manifest must have columns: relative_path, gender")

    class_names = sorted(set(r['gender'] for r in rows))
    gender_to_idx = {g: i for i, g in enumerate(class_names)}

    from collections import defaultdict
    by_class = defaultdict(list)
    for row in rows:
        by_class[row['gender']].append(manifest_root / row['relative_path'])

    files, labels = [], []
    for g in class_names:
        cls_files = sorted(by_class[g])
        if max_files_per_class:
            rng = np.random.default_rng(SEED + gender_to_idx[g])
            cls_files = list(rng.choice(cls_files,
                                        size=min(max_files_per_class, len(cls_files)),
                                        replace=False))
        files  += cls_files
        labels += [gender_to_idx[g]] * len(cls_files)

    print(f'  Manifest: {len(class_names)} classes, {len(files)} files')
    for i, name in enumerate(class_names):
        n = labels.count(i)
        print(f'    [{i:2d}] {name:<30} {n:5d} files')

    return files, labels, class_names


def read_audio(path):
    try:
        audio, sr = sf.read(str(path), dtype='float32', always_2d=False)
        if audio.ndim > 1: audio = audio[:, 0]
        if sr != SR:
            tgt   = int(len(audio) * SR / sr)
            audio = np.interp(np.linspace(0, len(audio)-1, tgt),
                              np.arange(len(audio)), audio)
        return audio.astype(np.float32)
    except Exception:
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# CLASSIFICATION RUNNER
# ═══════════════════════════════════════════════════════════════════════════════

def run_classification(device, weights, train_files, train_labels,
                       test_files, test_labels, class_names, k):
    """Run kNN classification for all frontends. Returns list of result dicts."""
    if not HAS_SKLEARN:
        raise RuntimeError("pip install scikit-learn")

    results = []

    for name in FRONTEND_NAMES:
        fn = make_fn(name, {k2: v.to(device) for k2, v in weights.items()})
        print(f'  {name:<14}', end='', flush=True)

        # ── extract train features ───────────────────────────────────────────
        t0 = time.perf_counter()
        X_train, y_train = [], []
        it = tqdm(train_files, desc=f'{name} train', leave=False) if HAS_TQDM else train_files
        for f, lbl in zip(it, train_labels):
            audio = read_audio(f)
            if audio is None: continue
            feat = extract_features(audio, fn, device)
            X_train.append(feat); y_train.append(lbl)

        # ── extract test features ────────────────────────────────────────────
        X_test, y_test = [], []
        it = tqdm(test_files, desc=f'{name} test', leave=False) if HAS_TQDM else test_files
        for f, lbl in zip(it, test_labels):
            audio = read_audio(f)
            if audio is None: continue
            feat = extract_features(audio, fn, device)
            X_test.append(feat); y_test.append(lbl)

        extract_s = time.perf_counter() - t0

        X_train = np.stack(X_train); y_train = np.array(y_train)
        X_test  = np.stack(X_test);  y_test  = np.array(y_test)

        # ── normalise ────────────────────────────────────────────────────────
        scaler  = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test  = scaler.transform(X_test)

        # ── kNN ─────────────────────────────────────────────────────────────
        knn = KNeighborsClassifier(n_neighbors=k, metric='euclidean',
                                   algorithm='auto', n_jobs=-1)
        knn.fit(X_train, y_train)
        y_pred = knn.predict(X_test)
        acc    = accuracy_score(y_test, y_pred) * 100.0

        results.append({
            'frontend':        name,
            'accuracy_pct':    round(acc, 2),
            'n_train':         len(y_train),
            'n_test':          len(y_test),
            'n_classes':       len(class_names),
            'k':               k,
            'extract_time_s':  round(extract_s, 2),
            'device':          str(device),
            'feature_dim':     X_train.shape[1],
        })
        print(f' acc={acc:.1f}%  ({len(y_train)} train / {len(y_test)} test)',
              flush=True)

    return results


def run_cross_classification(device, weights, train_files, train_labels,
                              test_files, test_labels, class_names, k):
    """Cross-frontend kNN: train features from one frontend, test from another.
    Each pair in CROSS_PAIRS is evaluated independently."""
    if not HAS_SKLEARN:
        raise RuntimeError("pip install scikit-learn")

    results = []

    for train_name, test_name in CROSS_PAIRS:
        w = {k2: v.to(device) for k2, v in weights.items()}
        fn_train = make_fn(train_name, w)
        fn_test  = make_fn(test_name,  w)
        label = f'{train_name}→{test_name}'
        print(f'  {label:<22}', end='', flush=True)

        t0 = time.perf_counter()
        X_train, y_train = [], []
        it = tqdm(train_files, desc=f'{label} train', leave=False) if HAS_TQDM else train_files
        for f, lbl in zip(it, train_labels):
            audio = read_audio(f)
            if audio is None: continue
            feat = extract_features(audio, fn_train, device)
            X_train.append(feat); y_train.append(lbl)

        X_test, y_test = [], []
        it = tqdm(test_files, desc=f'{label} test', leave=False) if HAS_TQDM else test_files
        for f, lbl in zip(it, test_labels):
            audio = read_audio(f)
            if audio is None: continue
            feat = extract_features(audio, fn_test, device)
            X_test.append(feat); y_test.append(lbl)

        extract_s = time.perf_counter() - t0

        X_train = np.stack(X_train); y_train = np.array(y_train)
        X_test  = np.stack(X_test);  y_test  = np.array(y_test)

        scaler  = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test  = scaler.transform(X_test)

        knn = KNeighborsClassifier(n_neighbors=k, metric='euclidean',
                                   algorithm='auto', n_jobs=-1)
        knn.fit(X_train, y_train)
        y_pred = knn.predict(X_test)
        acc    = accuracy_score(y_test, y_pred) * 100.0

        results.append({
            'pair':           label,
            'train_frontend': train_name,
            'test_frontend':  test_name,
            'accuracy_pct':   round(acc, 2),
            'n_train':        len(y_train),
            'n_test':         len(y_test),
            'n_classes':      len(class_names),
            'k':              k,
            'extract_time_s': round(extract_s, 2),
            'device':         str(device),
            'feature_dim':    X_train.shape[1],
        })
        print(f' acc={acc:.1f}%  ({len(y_train)} train / {len(y_test)} test)',
              flush=True)

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# TRAIN/TEST SPLIT
# ═══════════════════════════════════════════════════════════════════════════════

def split_dataset(files, labels, test_fraction, seed):
    """Stratified split. Returns (train_f, train_l, test_f, test_l)."""
    rng  = np.random.default_rng(seed)
    idxs = np.arange(len(files))
    classes = sorted(set(labels))

    train_idx, test_idx = [], []
    for c in classes:
        c_idx = idxs[np.array(labels) == c]
        rng.shuffle(c_idx)
        n_test = max(1, int(len(c_idx) * test_fraction))
        test_idx.extend(c_idx[:n_test].tolist())
        train_idx.extend(c_idx[n_test:].tolist())

    train_f = [files[i] for i in train_idx]
    train_l = [labels[i] for i in train_idx]
    test_f  = [files[i] for i in test_idx]
    test_l  = [labels[i] for i in test_idx]
    return train_f, train_l, test_f, test_l


# ═══════════════════════════════════════════════════════════════════════════════
# OUTPUT
# ═══════════════════════════════════════════════════════════════════════════════

def write_csv(rows, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f'  → {path}')


def write_report(rows, machine_info, slug, class_names, dataset_name, path, provenance):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    sep = '─' * 68
    out = [
        '=' * 70,
        f'CLASSIFICATION REPORT  —  {dataset_name.upper()}',
        f'Paper     : {PAPER}',
        f'Script    : exp-arxiv-03',
        f'Provenance: {provenance}',
        f'Generated : {datetime.datetime.now().isoformat()}',
        f'Machine   : {slug}',
        f'Accel     : {machine_info["accelerator"]}',
        f'CPU threads: {machine_info.get("cpu_threads", "n/a")}  (torch.get_num_threads())',
        f'Classes   : {", ".join(class_names)}',
        '=' * 70,
        '',
        f'── Libraries  {sep[13:]}',
        *[f'  {k:<14} {v}' for k, v in _lib_versions().items()],
        '',
        f'── Pipeline  {sep[12:]}',
        '  Features : per-utterance mean+std of per-frame frontend output.',
        '  Frontend : all 4 frontends evaluated; features extracted on device.',
        '  Scaler   : StandardScaler fit on train set, applied to test set.',
        f'  Classifier: kNN (k={K_NEIGHBORS}), Euclidean distance.',
        '  Split    : stratified by class (--test-split or --test-path).',
        '',
        f'── Results (kNN k={rows[0]["k"]}, mean+std features)  {sep[44:]}',
        '',
        f'  {"Frontend":<14} {"Accuracy":>10}  {"Train":>8}  {"Test":>8}',
        '  ' + '-' * 46,
    ]
    for r in sorted(rows, key=lambda x: -x['accuracy_pct']):
        out.append(f'  {r["frontend"]:<14} {r["accuracy_pct"]:>9.1f}%'
                   f'  {r["n_train"]:>8}  {r["n_test"]:>8}')
    out += ['',
            f'── Notes  {sep[10:]}',
            'Features: per-utterance mean+std of per-frame spectral output.',
            'kNN: Euclidean distance, StandardScaler normalisation.',
            'Frontends: STFT+Mel, MFCC (STFT→Mel→log→DCT), MelTF, MFCCT (MelTF→log→DCT).',
            '']

    with open(path, 'w') as f:
        f.write('\n'.join(out))
    print(f'  → {path}')


def write_cross_report(rows, machine_info, slug, class_names, dataset_name, path, provenance):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    sep = '─' * 68
    out = [
        '=' * 70,
        f'CROSS-FRONTEND REPORT  —  {dataset_name.upper()}',
        f'Paper     : {PAPER}',
        f'Script    : exp-arxiv-03 --cross-eval',
        f'Provenance: {provenance}',
        f'Generated : {datetime.datetime.now().isoformat()}',
        f'Machine   : {slug}',
        f'Accel     : {machine_info["accelerator"]}',
        f'CPU threads: {machine_info.get("cpu_threads", "n/a")}  (torch.get_num_threads())',
        f'Classes   : {", ".join(class_names)}',
        '=' * 70,
        '',
        f'── Pipeline  {sep[12:]}',
        '  Features : per-utterance mean+std of per-frame frontend output.',
        '  Train    : features extracted with the conventional frontend.',
        '  Test     : features extracted with the matmul-native counterpart.',
        '  Scaler   : StandardScaler fit on train features, applied to test.',
        f'  Classifier: kNN (k={K_NEIGHBORS}), Euclidean distance.',
        '',
        f'── Results  {sep[11:]}',
        '',
        f'  {"Pair (train→test)":<24} {"Accuracy":>10}  {"Train":>8}  {"Test":>8}',
        '  ' + '-' * 54,
    ]
    for r in sorted(rows, key=lambda x: -x['accuracy_pct']):
        out.append(f'  {r["pair"]:<24} {r["accuracy_pct"]:>9.1f}%'
                   f'  {r["n_train"]:>8}  {r["n_test"]:>8}')
    out += ['',
            f'── Notes  {sep[10:]}',
            'Interpretation: accuracy close to same-frontend baseline indicates',
            'that matmul-native features occupy a compatible representation space.',
            '']

    with open(path, 'w') as f:
        f.write('\n'.join(out))
    print(f'  → {path}')


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    if not HAS_SKLEARN:
        print('[ERROR] scikit-learn not found. pip install scikit-learn')
        sys.exit(1)
    if not HAS_SOUNDFILE:
        print('[ERROR] soundfile not found. pip install soundfile')
        sys.exit(1)

    ap = argparse.ArgumentParser(
        description=f'exp-arxiv-03 classify — {PAPER}')
    # ── input (one of --corpus-path or --manifest required) ──────────────────
    ap.add_argument('--corpus-path',   metavar='PATH', default=None,
                    help='Dataset root: class-per-folder layout')
    ap.add_argument('--manifest',      metavar='CSV',  default=None,
                    help='Manifest CSV (vox1_manifest.csv). '
                         'Uses relative_path + --manifest-root to locate files.')
    ap.add_argument('--manifest-root', metavar='PATH', default=None,
                    help='Root dir prepended to relative_path in manifest '
                         '(default: directory containing the manifest CSV).')
    # ── split / test ─────────────────────────────────────────────────────────
    ap.add_argument('--test-path',    metavar='PATH', default=None,
                    help='Separate test set (class-per-folder). '
                         'Not used in --manifest mode.')
    ap.add_argument('--test-split',   type=float, default=TEST_SPLIT,
                    help=f'Test fraction when no --test-path (default {TEST_SPLIT})')
    ap.add_argument('--k',            type=int, default=K_NEIGHBORS,
                    help=f'kNN neighbours (default {K_NEIGHBORS})')
    ap.add_argument('--max-per-class',type=int, default=MAX_FILES_PER_CLASS,
                    help='Max files per class (default: all)')
    ap.add_argument('--device',       metavar='DEV')
    ap.add_argument('--dataset-name', metavar='NAME', default=None,
                    help='Name used in output filename (default: corpus/manifest dir name)')
    ap.add_argument('--cross-eval',   action='store_true',
                    help='Also run cross-frontend evaluation (CROSS_PAIRS).')
    args = ap.parse_args()

    if not args.corpus_path and not args.manifest:
        ap.error('one of --corpus-path or --manifest is required')

    provenance = _check_provenance()

    torch.manual_seed(SEED); np.random.seed(SEED)

    slug, machine_info = get_machine_id()
    device = setup_device(args.device)
    machine_info['device'] = str(device)
    _default_name = (Path(args.manifest).stem if args.manifest
                     else Path(args.corpus_path).name)
    dataset_name = args.dataset_name or _default_name

    print(f'\n[exp-arxiv-03] {PAPER}')
    print(f'  provenance: {provenance}')
    print(f'  machine  : {slug}')
    print(f'  device   : {device}  ({machine_info["accelerator"]})')
    print(f'  dataset  : {dataset_name}')
    print(f'  k        : {args.k}')

    # ── Load dataset ─────────────────────────────────────────────────────────
    print('\n[1] Loading dataset ...')

    if args.manifest:
        manifest_root = args.manifest_root or str(Path(args.manifest).parent)
        files, labels, class_names = load_manifest(
            args.manifest, manifest_root, args.max_per_class)
        train_f, train_l, test_f, test_l = split_dataset(
            files, labels, args.test_split, SEED)
    else:
        files, labels, class_names = load_dataset(args.corpus_path,
                                                  args.max_per_class)
        if args.test_path:
            train_f, train_l = files, labels
            # Pass reference_class_names so test labels are assigned from the
            # train class list — avoids silent mislabelling if the canonical test
            # split has a different or incomplete folder ordering (BUG fix).
            test_f, test_l, _ = load_dataset(args.test_path, args.max_per_class,
                                              reference_class_names=class_names)
        else:
            # PITFALL — random file-level split leaks speaker identity for VoxCeleb1.
            # The same speaker's files can appear in both train and test, inflating
            # gender classification accuracy.  For VoxCeleb1 use --test-path with
            # the canonical speaker-disjoint test split instead.
            if 'vox' in dataset_name.lower() or 'celeb' in dataset_name.lower():
                _warn_box(
                    '  WARNING: SPEAKER IDENTITY LEAKAGE RISK',
                    [
                        f'Dataset name "{dataset_name}" looks like VoxCeleb.',
                        'A random file-level split lets the same speaker appear',
                        'in both train and test sets — gender accuracy is inflated.',
                        'Use --test-path with the canonical speaker-disjoint split.',
                        'Paper results MUST use --test-path for VoxCeleb1.',
                    ],
                    provenance,
                )
                ans = input('\n  Continue with file-level split anyway? [Y/n]: ').strip().lower()
                if ans == 'n':
                    print('  Aborted.')
                    sys.exit(1)
            train_f, train_l, test_f, test_l = split_dataset(
                files, labels, args.test_split, SEED)

    print(f'  Train: {len(train_f)}  Test: {len(test_f)}')

    # ── Build weights ─────────────────────────────────────────────────────────
    print('\n[2] Building weight matrices ...')
    W_mel_r, W_mel_i = build_meltf_weights()
    weights = {
        'window':  torch.from_numpy(_hann(FRAME_LEN)),
        'W_mel':   build_mel_filterbank(),
        'W_mel_r': W_mel_r, 'W_mel_i': W_mel_i,
        'D':       build_dct_matrix(),
    }

    # ── Run classification ────────────────────────────────────────────────────
    print('\n[3] Feature extraction + kNN classification ...')
    results = run_classification(device, weights, train_f, train_l,
                                 test_f, test_l, class_names, args.k)

    res_dir = Path('results')
    out_stem = f'{slug}_clf_{_slug(dataset_name)}'
    write_csv(results, str(res_dir / f'{out_stem}.csv'))
    write_report(results, machine_info, slug, class_names,
                 dataset_name, str(res_dir / f'{out_stem}.txt'), provenance)

    if args.cross_eval:
        print('\n[4] Cross-frontend evaluation ...')
        cross_results = run_cross_classification(device, weights, train_f, train_l,
                                                 test_f, test_l, class_names, args.k)
        cross_stem = f'{slug}_crosseval_{_slug(dataset_name)}'
        write_csv(cross_results, str(res_dir / f'{cross_stem}.csv'))
        write_cross_report(cross_results, machine_info, slug, class_names,
                           dataset_name, str(res_dir / f'{cross_stem}.txt'), provenance)
        print(f'  Cross-eval in ./results/{cross_stem}.{{csv,txt}}')

    print(f'\n[exp-arxiv-03] Done. Results in ./results/{out_stem}.{{csv,txt}}')


if __name__ == '__main__':
    main()
