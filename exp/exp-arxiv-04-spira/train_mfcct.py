#!/usr/bin/env python3
"""
train_mfcct.py — CasanovaCNN biomarker training with MFCCT frontend
====================================================================
Drop-in companion to train.py.  Identical architecture, hyperparameters,
and evaluation protocol.  The only difference: the MFCC frontend
(librosa FFT → Mel filterbank → log → DCT) is replaced by MFCCT
(MelTF matmul → log → DCT), i.e. three precomputed dense matmuls with
no FFT.

MFCCT pipeline:
    fragment  →  extract_frames(FRAME_LEN, HOP_LEN)  →  X   [T, FRAME_LEN]
    X @ W_r.T →  real part of Mel projection          [T, N_MELS]
    X @ W_i.T →  imag part of Mel projection          [T, N_MELS]
    S         =  (X @ W_r.T)² + (X @ W_i.T)²         [T, N_MELS]
    log(S+ε) @ D.T                                    [T, N_MFCC]
    transpose →                                       [N_MFCC, T]

W_r, W_i are the MelTF weight matrices (real and imaginary Fourier basis
functions windowed with Hann, evaluated at Mel-scale frequencies).
D is the orthonormal DCT-II matrix (same scipy/librosa/Kaldi convention
used in train.py's librosa.feature.mfcc).

DSP parameters are chosen to match train.py exactly:
    FRAME_LEN = n_fft  = 1200   (75 ms at 16 kHz)
    HOP_LEN   = mfcc_hop = 160  (10 ms hop)
    N_MELS    = 128              (librosa default for melspectrogram)
    N_MFCC    = 40               (same as n_mfcc in train.py)
    F_MIN     = 0.0              (librosa default)
    F_MAX     = 8000.0           (librosa default = sr / 2)

Frame extraction uses no center-padding (center=False semantics), which
matches librosa.feature.mfcc(..., center=False).  To keep T identical
between the two scripts, pass center=False if you ever compare outputs
from train.py directly.

Usage:
    python train_mfcct.py \
        --data-dir  /work/ms/datasets/qcvs-public/zenodo/spira \
        --train-csv /work/ms/datasets/qcvs-public/zenodo/spira/metadata_train.csv \
        --test-csv  /work/ms/datasets/qcvs-public/zenodo/spira/metadata_test.csv \
        --out-dir   outputs_mfcct

Outputs (written to --out-dir):
    spira_mfcct_final_model.pth
    spira_mfcct_fold{k}_best.pth
    spira_mfcct_cv_results.csv
    spira_mfcct_test_results.csv
    spira_mfcct_comparison_table.csv
    training_mfcct.log
"""

import argparse
import csv
import datetime
import json
import logging
import math
import os
import random
import sys
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset, Subset

torch.set_float32_matmul_precision("high")


# =============================================================================
# CONFIGURATION
# =============================================================================
CFG = dict(
    # ── Audio preprocessing ──────────────────────────────────────────────────
    sample_rate     = 16_000,
    window_sec      = 4.0,
    hop_sec         = 1.0,

    # MFCCT parameters — matched to train.py DSP config
    frame_len       = 1200,     # FRAME_LEN = n_fft from train.py (75 ms)
    hop_len         = 160,      # HOP_LEN   = mfcc_hop from train.py (10 ms)
    n_mels          = 128,      # librosa melspectrogram default
    n_mfcc          = 40,       # same as n_mfcc in train.py
    f_min           = 0.0,      # librosa default
    f_max           = 8000.0,   # librosa default (sr / 2)

    # ── Model ────────────────────────────────────────────────────────────────
    dropout         = 0.70,

    # ── Training ─────────────────────────────────────────────────────────────
    batch_size      = 256,
    epochs          = 1000,
    lr              = 1e-3,
    weight_decay    = 0.01,
    warmup_steps    = 50,
    patience        = 50,
    n_folds         = 5,

    # ── Data loading ──────────────────────────────────────────────────────────
    num_workers     = 12,
    prefetch_factor = 4,
    pin_memory      = True,

    # ── Mixed precision ───────────────────────────────────────────────────────
    use_amp         = True,

    # ── Reproducibility ──────────────────────────────────────────────────────
    seed            = 42,
)

# Published results from Casanova et al. ACL 2021.
# Fill in exact numbers from the paper for the comparison table.
PAPER_RESULTS = dict(
    accuracy  = None,
    precision = None,
    recall    = None,
    f1        = None,
    auc       = None,
)

# Baseline MFCC results (train.py) — filled in for easy comparison.
BASELINE_RESULTS = dict(
    accuracy  = 0.9719,
    precision = 0.9663,
    recall    = 0.9813,
    f1        = 0.9737,
    auc       = 0.9976,
)


# =============================================================================
# MFCCT WEIGHT MATRICES  (built once, reused across all dataset items)
# =============================================================================

def _hz_to_mel(f: float) -> float:
    return 2595.0 * math.log10(1.0 + f / 700.0)

def _mel_to_hz(m: float) -> float:
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

def _hann(N: int) -> np.ndarray:
    n = np.arange(N, dtype=np.float64)
    return (0.5 - 0.5 * np.cos(2.0 * math.pi * n / (N - 1))).astype(np.float32)


def build_meltf_weights(frame_len: int, n_mels: int,
                        f_min: float, f_max: float,
                        sr: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Build real (W_r) and imaginary (W_i) MelTF projection matrices.

    W_r[m, n] = cos(2π f_m n / sr) * hann(n)
    W_i[m, n] = sin(2π f_m n / sr) * hann(n)

    where f_m are the N_MELS center frequencies on the Mel scale.

    Shapes: (n_mels, frame_len) each, float32.
    """
    # Handle f_min == 0: _hz_to_mel(0) = 0, which is valid.
    mel_lo  = _hz_to_mel(f_min) if f_min > 0 else 0.0
    mel_hi  = _hz_to_mel(f_max)
    mel_pts = np.linspace(mel_lo, mel_hi, n_mels + 2)[1:-1]   # interior points
    freqs   = np.array([_mel_to_hz(m) for m in mel_pts], dtype=np.float64)
    n       = np.arange(frame_len, dtype=np.float64)
    win     = _hann(frame_len)
    phase   = 2.0 * math.pi * np.outer(freqs, n) / sr
    W_r     = (np.cos(phase) * win).astype(np.float32)   # [n_mels, frame_len]
    W_i     = (np.sin(phase) * win).astype(np.float32)
    return W_r, W_i


def build_dct_matrix(n_mfcc: int, n_mels: int) -> np.ndarray:
    """
    Orthonormal DCT-II matrix of shape [n_mfcc, n_mels].

    D[k, m] = w(k) * cos(π k (m + 0.5) / n_mels)
      w(0)   = sqrt(1 / n_mels)
      w(k>0) = sqrt(2 / n_mels)

    Same scipy / librosa / Kaldi convention as in train.py.
    """
    k = np.arange(n_mfcc, dtype=np.float64)[:, None]
    m = np.arange(n_mels,  dtype=np.float64)[None, :]
    D = np.cos(np.pi * k * (m + 0.5) / n_mels)
    D[0,  :] *= math.sqrt(1.0 / n_mels)
    D[1:, :] *= math.sqrt(2.0 / n_mels)
    return D.astype(np.float32)   # [n_mfcc, n_mels]


def _extract_frames(audio: np.ndarray, frame_len: int,
                    hop_len: int) -> np.ndarray:
    """
    Slice a 1-D signal into overlapping frames without center-padding
    (center=False semantics, matching librosa with center=False).

    Returns float32 array of shape (n_frames, frame_len).
    """
    n_frames = max(1, (len(audio) - frame_len) // hop_len + 1)
    idx      = np.arange(frame_len)[None, :] + hop_len * np.arange(n_frames)[:, None]
    return audio[idx].astype(np.float32)


# Module-level matrices — built in main() before dataset construction.
_W_R: np.ndarray | None = None
_W_I: np.ndarray | None = None
_D:   np.ndarray | None = None


def build_mfcct_matrices(cfg: dict) -> None:
    """Initialise module-level MFCCT matrices from CFG."""
    global _W_R, _W_I, _D
    _W_R, _W_I = build_meltf_weights(
        frame_len = cfg["frame_len"],
        n_mels    = cfg["n_mels"],
        f_min     = cfg["f_min"],
        f_max     = cfg["f_max"],
        sr        = cfg["sample_rate"],
    )
    _D = build_dct_matrix(cfg["n_mfcc"], cfg["n_mels"])


def compute_mfcct(fragment: np.ndarray) -> np.ndarray:
    """
    Compute MFCCT for one audio window using module-level matrices.

    Pipeline:
        fragment → frames X [T, frame_len]
        S = (X @ W_r.T)² + (X @ W_i.T)²   [T, n_mels]
        log(S + 1e-6) @ D.T                 [T, n_mfcc]
        transpose →                         [n_mfcc, T]

    Output shape matches librosa.feature.mfcc(..., center=False):
        (n_mfcc, T)
    """
    X = _extract_frames(fragment, _W_R.shape[1], CFG["hop_len"])   # [T, frame_len]
    S = (X @ _W_R.T) ** 2 + (X @ _W_I.T) ** 2                     # [T, n_mels]
    C = np.log(S + 1e-6) @ _D.T                                    # [T, n_mfcc]
    return C.T                                                      # [n_mfcc, T]


# =============================================================================
# REPRODUCIBILITY
# =============================================================================
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =============================================================================
# AUDIO PREPROCESSING
# =============================================================================
def load_audio(path: Path, sr: int) -> np.ndarray:
    audio, _ = librosa.load(str(path), sr=sr)
    return audio


def sliding_windows(audio: np.ndarray, window_sec: float, hop_sec: float,
                    sr: int) -> list[np.ndarray]:
    win_len  = int(window_sec * sr)
    hop_len  = int(hop_sec   * sr)
    n        = len(audio)
    windows  = []

    if n < win_len:
        windows.append(np.pad(audio, (0, win_len - n)))
        return windows

    for start in range(0, n - win_len + 1, hop_len):
        chunk = audio[start : start + win_len]
        if len(chunk) < win_len:
            chunk = np.pad(chunk, (0, win_len - len(chunk)))
        windows.append(chunk)

    return windows


# =============================================================================
# DATASET
# =============================================================================
class SPIRADataset(Dataset):
    """
    Same as in train.py but calls compute_mfcct() instead of
    librosa.feature.mfcc().  Requires build_mfcct_matrices() to have
    been called before instantiation.
    """

    def __init__(self, csv_path: Path, data_root: Path, cfg: dict):
        self.items: list[tuple[np.ndarray, int]] = []
        self._patient_ids: list[int] = []

        df = pd.read_csv(csv_path)
        for patient_idx, (_, row) in enumerate(df.iterrows()):
            full_path = data_root / row["file_path"]
            label     = int(row["class"])

            audio   = load_audio(full_path, cfg["sample_rate"])
            windows = sliding_windows(
                audio, cfg["window_sec"], cfg["hop_sec"], cfg["sample_rate"]
            )
            for win in windows:
                mfcct = compute_mfcct(win)                    # [n_mfcc, T]
                # Add channel dim: [n_mfcc, T] → [1, n_mfcc, T]
                self.items.append(
                    (np.expand_dims(mfcct, 0).astype(np.float32), label)
                )
                self._patient_ids.append(patient_idx)

        self._patient_ids = np.array(self._patient_ids, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        mfcct, label = self.items[idx]
        return torch.from_numpy(mfcct), torch.tensor(label, dtype=torch.float32)

    @property
    def labels(self) -> np.ndarray:
        return np.array([item[1] for item in self.items], dtype=np.int64)

    @property
    def patient_ids(self) -> np.ndarray:
        return self._patient_ids

    def patient_labels(self) -> tuple[np.ndarray, np.ndarray]:
        unique_pids = np.unique(self._patient_ids)
        labels_arr  = self.labels
        pid_labels  = np.array(
            [labels_arr[self._patient_ids == pid][0] for pid in unique_pids],
            dtype=np.int64,
        )
        return unique_pids, pid_labels


# =============================================================================
# MODEL — CasanovaCNN  (unchanged from train.py)
# =============================================================================
class Mish(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.tanh(F.softplus(x))


def _same_padding(kernel_size: int, dilation: int) -> int:
    return (dilation * (kernel_size - 1) + 1) // 2


class CasanovaCNN(nn.Module):
    def __init__(self, input_shape: tuple[int, int, int],
                 dropout_prob: float = 0.70):
        super().__init__()
        self.act = Mish()

        self.conv1 = nn.Conv2d(input_shape[0], 32, 7,
                               dilation=2, padding=_same_padding(7, 2))
        self.gn1   = nn.GroupNorm(16, 32)
        self.pool1 = nn.MaxPool2d((2, 1))
        self.drop1 = nn.Dropout2d(dropout_prob)

        self.conv2 = nn.Conv2d(32, 16, 5,
                               dilation=2, padding=_same_padding(5, 2))
        self.gn2   = nn.GroupNorm(8, 16)
        self.pool2 = nn.MaxPool2d((2, 1))
        self.drop2 = nn.Dropout2d(dropout_prob)

        self.conv3 = nn.Conv2d(16, 8, 3,
                               dilation=2, padding=_same_padding(3, 2))
        self.gn3   = nn.GroupNorm(4, 8)
        self.pool3 = nn.MaxPool2d((2, 1))
        self.drop3 = nn.Dropout2d(dropout_prob)

        self.conv4 = nn.Conv2d(8, 4, 2,
                               padding=_same_padding(2, 1))
        self.gn4   = nn.GroupNorm(2, 4)
        self.pool4 = nn.MaxPool2d((2, 1))
        self.drop4 = nn.Dropout2d(dropout_prob)

        with torch.no_grad():
            dummy     = torch.zeros(1, *input_shape)
            flat_feat = self._forward_conv(dummy)
            self.flat_size = flat_feat.view(1, -1).size(1)

        self.fc1 = nn.Linear(self.flat_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 1)

    def _forward_conv(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop1(self.pool1(self.act(self.gn1(self.conv1(x)))))
        x = self.drop2(self.pool2(self.act(self.gn2(self.conv2(x)))))
        x = self.drop3(self.pool3(self.act(self.gn3(self.conv3(x)))))
        x = self.drop4(self.pool4(self.act(self.gn4(self.conv4(x)))))
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._forward_conv(x)
        x = x.view(x.size(0), -1)
        x = self.act(self.fc1(x))
        x = self.act(self.fc2(x))
        return self.fc3(x)


# =============================================================================
# LEARNING-RATE SCHEDULER
# =============================================================================
def noam_lr_lambda(step: int, warmup_steps: int = 1000) -> float:
    step = max(step, 1)
    return warmup_steps ** 0.5 * min(step ** -0.5,
                                      step * warmup_steps ** -1.5)


# =============================================================================
# TRAINING HELPERS  (unchanged from train.py)
# =============================================================================
def train_one_epoch(model, loader, optimizer, scheduler, criterion,
                    device, use_amp=False):
    model.train()
    total_loss = correct = n = 0
    amp_dtype  = torch.bfloat16 if use_amp else None

    for X, y in loader:
        X, y = X.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad()

        with torch.autocast(device_type=device.type,
                            dtype=amp_dtype, enabled=use_amp):
            out  = model(X).squeeze(1)
            loss = criterion(out, y)

        loss.backward()
        optimizer.step()
        scheduler.step()

        with torch.no_grad():
            preds    = (out.float() > 0.0).float()
            correct += (preds == y).sum().item()
        n          += y.size(0)
        total_loss += loss.item() * y.size(0)

    return total_loss / n, correct / n


@torch.no_grad()
def evaluate(model, loader, criterion, device, use_amp=False):
    model.eval()
    total_loss = correct = n = 0
    amp_dtype  = torch.bfloat16 if use_amp else None

    for X, y in loader:
        X, y = X.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type,
                            dtype=amp_dtype, enabled=use_amp):
            out  = model(X).squeeze(1)
            loss = criterion(out, y)
        preds       = (out.float() > 0.0).float()
        correct    += (preds == y).sum().item()
        n          += y.size(0)
        total_loss += loss.item() * y.size(0)

    return total_loss / n, correct / n


@torch.no_grad()
def compute_metrics(model, loader, device, threshold=0.5, use_amp=False):
    model.eval()
    all_probs:  list[float] = []
    all_labels: list[int]   = []
    amp_dtype = torch.bfloat16 if use_amp else None

    for X, y in loader:
        with torch.autocast(device_type=device.type,
                            dtype=amp_dtype, enabled=use_amp):
            logits = model(X.to(device, non_blocking=True)).squeeze(1)
        probs = torch.sigmoid(logits).float().cpu().numpy()
        all_probs.extend(probs.tolist())
        all_labels.extend(y.numpy().tolist())

    probs  = np.array(all_probs)
    labels = np.array(all_labels, dtype=int)
    preds  = (probs > threshold).astype(int)

    return dict(
        accuracy  = float(accuracy_score(labels, preds)),
        precision = float(precision_score(labels, preds, zero_division=0)),
        recall    = float(recall_score(labels, preds, zero_division=0)),
        f1        = float(f1_score(labels, preds, zero_division=0)),
        auc       = float(roc_auc_score(labels, probs)),
        confusion_matrix = confusion_matrix(labels, preds).tolist(),
    )


# =============================================================================
# CROSS-VALIDATION
# =============================================================================
def run_cross_validation(full_dataset, cfg, device, out_dir, log):
    unique_pids, pid_labels = full_dataset.patient_labels()
    skf          = StratifiedKFold(n_splits=cfg["n_folds"],
                                   shuffle=True, random_state=cfg["seed"])
    all_pids     = full_dataset.patient_ids
    fold_results = []

    for fold, (tr_pat, vl_pat) in enumerate(
            skf.split(np.zeros(len(unique_pids)), pid_labels), start=1):

        log.info(f"\n{'─'*60}")
        log.info(f"  FOLD {fold} / {cfg['n_folds']}")
        log.info(f"{'─'*60}")

        tr_patients = set(unique_pids[tr_pat])
        vl_patients = set(unique_pids[vl_pat])
        train_idx   = np.where(np.isin(all_pids, list(tr_patients)))[0]
        val_idx     = np.where(np.isin(all_pids, list(vl_patients)))[0]

        log.info(f"  Patients — train: {len(tr_patients)}  val: {len(vl_patients)}")
        log.info(f"  Windows  — train: {len(train_idx)}  val: {len(val_idx)}")

        train_sub = Subset(full_dataset, train_idx)
        val_sub   = Subset(full_dataset, val_idx)
        nw = cfg["num_workers"]
        pf = cfg["prefetch_factor"] if nw > 0 else None
        train_ld  = DataLoader(train_sub, batch_size=cfg["batch_size"],
                               shuffle=True,  num_workers=nw,
                               pin_memory=cfg["pin_memory"],
                               persistent_workers=(nw > 0),
                               prefetch_factor=pf)
        val_ld    = DataLoader(val_sub,   batch_size=cfg["batch_size"],
                               shuffle=False, num_workers=nw,
                               pin_memory=cfg["pin_memory"],
                               persistent_workers=(nw > 0),
                               prefetch_factor=pf)

        sample_shape = full_dataset[0][0].shape
        model  = CasanovaCNN(sample_shape, cfg["dropout"]).to(device)
        crit   = nn.BCEWithLogitsLoss()
        opt    = optim.Adam(model.parameters(),
                            lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        sched  = LambdaLR(opt, lr_lambda=lambda s: noam_lr_lambda(
                              s, cfg["warmup_steps"]))
        use_amp = cfg["use_amp"] and device.type == "cuda"

        best_val_loss = float("inf")
        best_state    = None
        no_improve    = 0

        for epoch in range(1, cfg["epochs"] + 1):
            tr_loss, tr_acc = train_one_epoch(
                model, train_ld, opt, sched, crit, device, use_amp)
            vl_loss, vl_acc = evaluate(model, val_ld, crit, device, use_amp)

            improved = vl_loss < best_val_loss
            if improved:
                best_val_loss = vl_loss
                best_state    = {k: v.cpu().clone()
                                 for k, v in model.state_dict().items()}
                no_improve    = 0
                tag = " ✓"
            else:
                no_improve += 1
                tag = ""

            log.info(
                f"  Fold {fold} | Ep {epoch:4d}/{cfg['epochs']} | "
                f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} | "
                f"vl_loss={vl_loss:.4f} vl_acc={vl_acc:.4f}{tag}"
            )

            if no_improve >= cfg["patience"]:
                log.info(f"  Early stopping at epoch {epoch} "
                         f"(no improvement for {cfg['patience']} epochs)")
                break

        model.load_state_dict(best_state)
        metrics = compute_metrics(model, val_ld, device, use_amp=use_amp)
        metrics["fold"] = fold

        ckpt_path = out_dir / f"spira_mfcct_fold{fold}_best.pth"
        torch.save(best_state, ckpt_path)
        log.info(f"  Fold {fold} checkpoint → {ckpt_path.name}")
        log.info(
            f"  Fold {fold} BEST → "
            f"acc={metrics['accuracy']:.4f}  "
            f"prec={metrics['precision']:.4f}  "
            f"rec={metrics['recall']:.4f}  "
            f"f1={metrics['f1']:.4f}  "
            f"auc={metrics['auc']:.4f}"
        )
        fold_results.append(metrics)

    return fold_results


# =============================================================================
# FINAL MODEL
# =============================================================================
def train_final_model(train_dataset, cfg, device, out_dir, log):
    log.info(f"\n{'═'*60}")
    log.info("  FINAL MODEL — training on full training set")
    log.info(f"{'═'*60}")

    nw = cfg["num_workers"]
    pf = cfg["prefetch_factor"] if nw > 0 else None
    train_ld = DataLoader(train_dataset, batch_size=cfg["batch_size"],
                          shuffle=True, num_workers=nw,
                          pin_memory=cfg["pin_memory"],
                          persistent_workers=(nw > 0),
                          prefetch_factor=pf)

    sample_shape = train_dataset[0][0].shape
    model   = CasanovaCNN(sample_shape, cfg["dropout"]).to(device)
    crit    = nn.BCEWithLogitsLoss()
    opt     = optim.Adam(model.parameters(),
                         lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched   = LambdaLR(opt, lr_lambda=lambda s: noam_lr_lambda(
                           s, cfg["warmup_steps"]))
    use_amp = cfg["use_amp"] and device.type == "cuda"

    best_loss  = float("inf")
    best_state = None

    for epoch in range(1, cfg["epochs"] + 1):
        tr_loss, tr_acc = train_one_epoch(
            model, train_ld, opt, sched, crit, device, use_amp)

        improved = tr_loss < best_loss
        if improved:
            best_loss  = tr_loss
            best_state = {k: v.cpu().clone()
                          for k, v in model.state_dict().items()}

        log.info(
            f"  Final | Ep {epoch:4d}/{cfg['epochs']} | "
            f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f}"
            + (" ✓" if improved else "")
        )

    model.load_state_dict(best_state)
    ckpt_path = out_dir / "spira_mfcct_final_model.pth"
    torch.save(best_state, ckpt_path)
    log.info(f"  Final model checkpoint → {ckpt_path.name}")
    return model


# =============================================================================
# OUTPUT HELPERS
# =============================================================================
def save_cv_results(fold_results, out_dir):
    keys = ["fold", "accuracy", "precision", "recall", "f1", "auc"]
    path = out_dir / "spira_mfcct_cv_results.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in fold_results:
            w.writerow({k: r[k] for k in keys})
    with open(path, "a", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([])
        w.writerow(["metric", "mean", "std"])
        for k in ["accuracy", "precision", "recall", "f1", "auc"]:
            vals = [r[k] for r in fold_results]
            w.writerow([k, f"{np.mean(vals):.4f}", f"{np.std(vals):.4f}"])


def save_test_results(metrics, out_dir):
    path = out_dir / "spira_mfcct_test_results.csv"
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "value"])
        for k in ["accuracy", "precision", "recall", "f1", "auc"]:
            w.writerow([k, f"{metrics[k]:.4f}"])
        w.writerow(["confusion_matrix", str(metrics["confusion_matrix"])])


def save_comparison_table(test_metrics, fold_results, out_dir):
    """
    Comparison table with three columns:
        paper (Casanova 2021) | MFCC baseline (train.py) | MFCCT (this script)
    """
    path    = out_dir / "spira_mfcct_comparison_table.csv"
    metrics = ["accuracy", "precision", "recall", "f1", "auc"]

    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "paper_casanova2021",
                    "baseline_mfcc_test",
                    "mfcct_cv_mean", "mfcct_cv_std", "mfcct_test"])
        for m in metrics:
            paper_val    = PAPER_RESULTS.get(m)
            paper_str    = f"{paper_val:.4f}" if paper_val is not None else "—"
            baseline_str = f"{BASELINE_RESULTS[m]:.4f}"
            cv_vals      = [r[m] for r in fold_results]
            cv_mean      = f"{np.mean(cv_vals):.4f}"
            cv_std       = f"{np.std(cv_vals):.4f}"
            test_val     = f"{test_metrics[m]:.4f}"
            w.writerow([m, paper_str, baseline_str, cv_mean, cv_std, test_val])


# =============================================================================
# MAIN
# =============================================================================
def main(args: argparse.Namespace) -> None:
    if args.epochs:
        CFG["epochs"] = args.epochs
    if args.batch_size:
        CFG["batch_size"] = args.batch_size
    if args.warmup_steps:
        CFG["warmup_steps"] = args.warmup_steps
    if args.num_workers is not None:
        CFG["num_workers"] = args.num_workers
    if args.no_amp:
        CFG["use_amp"] = False

    data_root = Path(args.data_dir).resolve()
    train_csv = Path(args.train_csv).resolve()
    test_csv  = Path(args.test_csv).resolve()
    out_dir   = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    log_path = out_dir / "training_mfcct.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.FileHandler(log_path, mode="w"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    log = logging.getLogger(__name__)

    for p in [train_csv, test_csv]:
        if not p.exists():
            log.error(f"Required file not found: {p}")
            sys.exit(1)

    set_seed(CFG["seed"])
    device_str = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device     = torch.device(device_str)

    if device.type == "cuda":
        gpu_name  = torch.cuda.get_device_name(device)
        gpu_mem   = torch.cuda.get_device_properties(device).total_memory / 1e9
        gpu_str   = f"{gpu_name}  ({gpu_mem:.0f} GB VRAM)"
    else:
        gpu_str   = "CPU (no CUDA device found)"

    log.info("=" * 60)
    log.info("  SPIRA biomarker training — CasanovaCNN + MFCCT frontend")
    log.info(f"  Dataset  : {data_root}")
    log.info(f"  Output   : {out_dir}")
    log.info(f"  Device   : {gpu_str}")
    log.info(f"  AMP      : {'bfloat16' if (CFG['use_amp'] and device.type == 'cuda') else 'disabled'}")
    log.info(f"  Workers  : {CFG['num_workers']}")
    log.info(f"  MFCCT    : frame_len={CFG['frame_len']}  hop={CFG['hop_len']}  "
             f"n_mels={CFG['n_mels']}  n_mfcc={CFG['n_mfcc']}  "
             f"f_min={CFG['f_min']}  f_max={CFG['f_max']}")
    log.info(f"  Config   : {json.dumps(CFG, indent=None)}")
    log.info("=" * 60)

    # ── Build MFCCT matrices once ─────────────────────────────────────────────
    log.info("\n[0/4] Building MFCCT weight matrices ...")
    build_mfcct_matrices(CFG)
    log.info(f"  W_r: {_W_R.shape}  W_i: {_W_I.shape}  D: {_D.shape}")

    # ── Load datasets ─────────────────────────────────────────────────────────
    log.info("\n[1/4] Loading and preprocessing training data ...")
    train_ds = SPIRADataset(train_csv, data_root, CFG)
    log.info(f"  Training windows  : {len(train_ds)}")
    log.info(f"  Feature shape     : {train_ds[0][0].shape}  (1, n_mfcc, T)")

    log.info("\n[2/4] Running 5-fold cross-validation ...")
    fold_results = run_cross_validation(train_ds, CFG, device, out_dir, log)

    log.info(f"\n{'='*60}")
    log.info("  CROSS-VALIDATION SUMMARY")
    log.info(f"{'='*60}")
    for m in ["accuracy", "precision", "recall", "f1", "auc"]:
        vals = [r[m] for r in fold_results]
        log.info(f"  {m:12s}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")
    save_cv_results(fold_results, out_dir)
    log.info(f"\n  CV results → {out_dir}/spira_mfcct_cv_results.csv")

    log.info("\n[3/4] Training final model on full training set ...")
    final_model = train_final_model(train_ds, CFG, device, out_dir, log)

    log.info("\n[4/4] Loading test set and evaluating final model ...")
    test_ds = SPIRADataset(test_csv, data_root, CFG)
    nw      = CFG["num_workers"]
    pf      = CFG["prefetch_factor"] if nw > 0 else None
    test_ld = DataLoader(test_ds, batch_size=CFG["batch_size"],
                         shuffle=False, num_workers=nw,
                         pin_memory=CFG["pin_memory"],
                         persistent_workers=(nw > 0),
                         prefetch_factor=pf)
    use_amp = CFG["use_amp"] and device.type == "cuda"
    test_metrics = compute_metrics(final_model, test_ld, device, use_amp=use_amp)

    log.info(f"\n{'='*60}")
    log.info("  TEST SET RESULTS (final model, MFCCT frontend)")
    log.info(f"{'='*60}")
    for m in ["accuracy", "precision", "recall", "f1", "auc"]:
        log.info(f"  {m:12s}: {test_metrics[m]:.4f}")
    cm = np.array(test_metrics["confusion_matrix"])
    log.info(f"  Confusion matrix:\n{cm}")

    save_test_results(test_metrics, out_dir)
    save_comparison_table(test_metrics, fold_results, out_dir)

    log.info(f"\n  Test results      → {out_dir}/spira_mfcct_test_results.csv")
    log.info(f"  Comparison table  → {out_dir}/spira_mfcct_comparison_table.csv")
    log.info(f"  Final checkpoint  → {out_dir}/spira_mfcct_final_model.pth")
    log.info(f"\nDone — {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


# =============================================================================
# ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train CasanovaCNN on SPIRA with MFCCT frontend",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--data-dir",  required=True)
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--test-csv",  required=True)
    parser.add_argument("--out-dir",   default="outputs_mfcct")
    parser.add_argument("--epochs",      type=int,  default=None)
    parser.add_argument("--batch-size",  type=int,  default=None)
    parser.add_argument("--num-workers", type=int,  default=None)
    parser.add_argument("--no-amp",      action="store_true")
    parser.add_argument("--warmup-steps",type=int,  default=None)
    parser.add_argument("--device",      type=str,  default=None)
    main(parser.parse_args())
