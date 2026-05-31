#!/usr/bin/env python3
"""
train.py — CasanovaCNN biomarker training for SPIRA Dataset V2
==============================================================
Trains the CasanovaCNN model (Casanova et al., ACL 2021) on the SPIRA
respiratory disease dataset. The model classifies short audio windows as
either COVID-positive (class 1) or healthy control (class 0), using
40-dimensional MFCC features as input.

This script reproduces the biomarker described in:

    Casanova E., Junior A.C., Gris I., Junior J.P.P., Aluísio S., Oliveira O.B.
    "SPIRA: An Integrated System for COVID-19 Patient Risk Assessment using
    Acoustic Indices and Respiratory Signals."
    Proceedings of ACL 2021.

Pipeline overview:
    WAV files → 4-second windows → 40-dim MFCC (shape: 1×40×T)
    → CasanovaCNN → binary prediction (COVID+ vs. healthy)

The trained checkpoint saved here is used downstream by the QCVS
(Quality Control for Vocal Signals) module to test whether it can detect
when noisy recordings will cause the biomarker to produce wrong predictions.

Usage:
    python train.py \
        --data-dir  /work/ms/datasets/qcvs-public/zenodo/spira \
        --train-csv /work/ms/datasets/qcvs-public/zenodo/spira/metadata_train.csv \
        --test-csv  /work/ms/datasets/qcvs-public/zenodo/spira/metadata_test.csv \
        --out-dir   /work/ms/notebooks/exp/qcvs-public/vb/spira/01_spira_biomarker/outputs

    # Override number of epochs (useful for quick tests)
    python train.py ... --epochs 100

    # Use GPU explicitly
    python train.py ... --device cuda

Outputs (written to ./outputs/ by default, override with --out-dir):
    spira_final_model.pth          — final model trained on full training set
    spira_fold{k}_best.pth         — per-fold best checkpoint (5 files)
    spira_cv_results.csv           — per-fold validation metrics
    spira_test_results.csv         — test-set metrics
    spira_comparison_table.csv     — our results vs. published paper numbers
    training.log                   — full epoch-by-epoch log
"""

import argparse
import csv
import datetime
import json
import logging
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

# Enable TF32 on Ampere/Hopper GPUs (H100, A100).
# TF32 uses the same exponent range as float32 but rounds the mantissa to
# 10 bits before matrix multiplications → ~8× faster on tensor cores with
# negligible accuracy loss for training.
torch.set_float32_matmul_precision("high")


# =============================================================================
# CONFIGURATION
# All hyperparameters and paths are defined here so they are easy to find,
# audit, and override via CLI flags.
# =============================================================================
CFG = dict(
    # ── Audio preprocessing ──────────────────────────────────────────────────
    sample_rate     = 16_000,   # resample all WAVs to 16 kHz
    window_sec      = 4.0,      # window length in seconds
    hop_sec         = 1.0,      # hop between windows (in seconds)
    n_mfcc          = 40,       # number of MFCC coefficients
    n_fft           = 1200,     # FFT window size (samples) for MFCC
    mfcc_hop        = 160,      # hop length (samples) inside MFCC computation

    # ── Model ────────────────────────────────────────────────────────────────
    dropout         = 0.70,     # dropout probability on all Conv2D layers

    # ── Training ─────────────────────────────────────────────────────────────
    batch_size      = 256,      # H100 80 GB: large batch saturates the GPU.
                                # SPIRA train set ≈ 500–800 windows, so this
                                # gives ~3–4 steps/epoch — still fine.
                                # Use --batch-size 30 to reproduce the original
                                # m-exp-62 behaviour on a smaller GPU.
    epochs          = 1000,     # upper bound; early stopping kicks in first
    lr              = 1e-3,     # Adam initial learning rate
    weight_decay    = 0.01,     # Adam L2 regularisation
    warmup_steps    = 50,       # Noam scheduler warmup steps.
                                # With batch=256 and ~700 windows, there are
                                # only ~3 steps/epoch → 50 steps ≈ 17 warmup
                                # epochs, which is plenty for this dataset size.
    patience        = 50,       # early-stopping: stop if val loss doesn't
                                # improve for this many epochs
    n_folds         = 5,        # stratified k-fold splits

    # ── Data loading (hardware) ───────────────────────────────────────────────
    # Target machine: 16-core CPU, 268 GB RAM, H100 80 GB.
    # All MFCCs are pre-computed and held in RAM (SPIRA is small enough to fit
    # easily — roughly 500–800 windows × ~0.1 MB each ≈ < 1 GB total).
    # Workers are therefore I/O-free; their job is to collate tensors and keep
    # the GPU pipeline full. 12 workers leave 4 cores for the main process.
    num_workers     = 12,       # parallel DataLoader workers.
                                # Override with --num-workers.
    prefetch_factor = 4,        # batches queued per worker ahead of the GPU.
                                # With fast RAM and 12 workers this costs ~
                                # 12 × 4 × batch_size × tensor_bytes of RAM,
                                # which is negligible on 268 GB.
    pin_memory      = True,     # page-lock host memory for faster CPU→GPU DMA

    # ── Mixed precision ───────────────────────────────────────────────────────
    use_amp         = True,     # enable bfloat16 autocast (H100 native).
                                # No GradScaler needed: bfloat16 has the same
                                # exponent range as float32 so no overflow risk.
                                # Disable with --no-amp if you see NaN losses.

    # ── Reproducibility ──────────────────────────────────────────────────────
    seed            = 42,
)

# Published results from Casanova et al. ACL 2021 (for the comparison table).
# Update these values if you have the exact numbers from the paper.
PAPER_RESULTS = dict(
    accuracy  = None,   # fill in from paper, e.g. 0.9500
    precision = None,
    recall    = None,
    f1        = None,
    auc       = None,
)


# =============================================================================
# REPRODUCIBILITY
# =============================================================================
def set_seed(seed: int) -> None:
    """Fix all random seeds for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    # benchmark=False keeps cuDNN deterministic. benchmark=True would pick
    # faster CUDA kernels but can select non-deterministic algorithms —
    # incompatible with deterministic=True.
    torch.backends.cudnn.benchmark = False


# =============================================================================
# AUDIO PREPROCESSING
# =============================================================================
def load_audio(path: Path, sr: int) -> np.ndarray:
    """
    Load a WAV file and resample to `sr` Hz.
    Returns a 1-D float32 numpy array.
    """
    audio, _ = librosa.load(str(path), sr=sr)
    return audio


def sliding_windows(audio: np.ndarray, window_sec: float, hop_sec: float,
                    sr: int) -> list[np.ndarray]:
    """
    Split a 1-D audio signal into overlapping fixed-length windows.

    Parameters
    ----------
    audio       : 1-D signal at sample rate `sr`
    window_sec  : window length in seconds
    hop_sec     : hop between successive windows in seconds
    sr          : sample rate (Hz)

    Returns
    -------
    List of windows, each of length `window_sec * sr` samples.
    Short recordings are zero-padded to produce at least one window.
    """
    win_len  = int(window_sec * sr)
    hop_len  = int(hop_sec   * sr)
    n        = len(audio)
    windows  = []

    if n < win_len:
        # Recording shorter than one window → pad and return single window
        windows.append(np.pad(audio, (0, win_len - n)))
        return windows

    for start in range(0, n - win_len + 1, hop_len):
        chunk = audio[start : start + win_len]
        if len(chunk) < win_len:
            chunk = np.pad(chunk, (0, win_len - len(chunk)))
        windows.append(chunk)

    return windows


def compute_mfcc(fragment: np.ndarray, sr: int, n_mfcc: int,
                 n_fft: int, hop_length: int) -> np.ndarray:
    """
    Compute a 2-D MFCC matrix for one audio window.

    Returns shape (n_mfcc, T) where T = ceil(len(fragment) / hop_length).
    """
    return librosa.feature.mfcc(
        y=fragment, sr=sr,
        n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length,
    )


# =============================================================================
# DATASET
# =============================================================================
class SPIRADataset(Dataset):
    """
    PyTorch Dataset for the SPIRA Dataset V2.

    Reads a metadata CSV produced by the SPIRA team (columns: file_path, class),
    loads each WAV file, slices it into 4-second windows with 1-second hop,
    and converts every window to a 40-dim MFCC matrix.

    Each item is a tuple:
        (mfcc_tensor, label)
    where mfcc_tensor has shape (1, n_mfcc, T) — the leading 1 is the
    channel dimension expected by CasanovaCNN's Conv2D layers.

    Parameters
    ----------
    csv_path  : path to metadata_train.csv or metadata_test.csv
    data_root : root directory; file_path values in the CSV are relative to it
    cfg       : configuration dict (uses audio/MFCC keys)
    """

    def __init__(self, csv_path: Path, data_root: Path, cfg: dict):
        self.items: list[tuple[np.ndarray, int]] = []
        # patient_ids[i] = CSV row index of the audio file that window i came from.
        # Used by run_cross_validation to split at the patient level, not the
        # window level — preventing data leakage between train and val folds.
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
                mfcc = compute_mfcc(
                    win, cfg["sample_rate"],
                    cfg["n_mfcc"], cfg["n_fft"], cfg["mfcc_hop"],
                )
                # Add channel dim: (n_mfcc, T) → (1, n_mfcc, T)
                self.items.append((np.expand_dims(mfcc, 0).astype(np.float32), label))
                self._patient_ids.append(patient_idx)

        self._patient_ids = np.array(self._patient_ids, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        mfcc, label = self.items[idx]
        return torch.from_numpy(mfcc), torch.tensor(label, dtype=torch.float32)

    @property
    def labels(self) -> np.ndarray:
        """Return all window-level labels as a numpy array."""
        return np.array([item[1] for item in self.items], dtype=np.int64)

    @property
    def patient_ids(self) -> np.ndarray:
        """
        CSV-row index for each window.

        patient_ids[i] == patient_ids[j] means windows i and j came from the
        same audio file. Used by run_cross_validation to split at the patient
        level so no patient's windows appear in both train and val — preventing
        data leakage.
        """
        return self._patient_ids

    def patient_labels(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Return (unique_patient_ids, one_label_per_patient).
        Used for stratified splitting: the stratification label is the patient's
        class, not the individual window's class.
        """
        unique_pids = np.unique(self._patient_ids)
        labels_arr  = self.labels
        pid_labels  = np.array(
            [labels_arr[self._patient_ids == pid][0] for pid in unique_pids],
            dtype=np.int64,
        )
        return unique_pids, pid_labels


# =============================================================================
# MODEL — CasanovaCNN
# =============================================================================
class Mish(nn.Module):
    """
    Mish activation function: x * tanh(softplus(x)).
    Used in all convolutional and fully-connected layers of CasanovaCNN.
    Reference: Misra (2019), https://arxiv.org/abs/1908.08681
    """
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.tanh(F.softplus(x))


def _same_padding(kernel_size: int, dilation: int) -> int:
    """
    Return the padding that keeps spatial dimensions unchanged after a
    dilated convolution (equivalent to TensorFlow 'SAME' padding).
    """
    return (dilation * (kernel_size - 1) + 1) // 2


class CasanovaCNN(nn.Module):
    """
    CasanovaCNN — the SPIRA respiratory disease biomarker.

    Architecture:
        4 × dilated Conv2D block (GroupNorm → Mish → MaxPool → Dropout2D)
            Block 1: 1 → 32 channels, kernel 7×7, dilation 2, pool (2,1)
            Block 2: 32 → 16 channels, kernel 5×5, dilation 2, pool (2,1)
            Block 3: 16 → 8  channels, kernel 3×3, dilation 2, pool (2,1)
            Block 4: 8  → 4  channels, kernel 2×2, dilation 1, pool (2,1)
        Flatten
        FC 128 → 64 → 1 (raw logit; apply sigmoid externally)

    Note: MaxPool is applied only along the frequency (MFCC coefficient)
    axis, not the time axis — this preserves temporal information.

    Parameters
    ----------
    input_shape   : (C, H, W) = (1, n_mfcc, T) — shape of one MFCC tensor
    dropout_prob  : Dropout2D probability applied after each conv block
    """

    def __init__(self, input_shape: tuple[int, int, int],
                 dropout_prob: float = 0.70):
        super().__init__()
        self.act = Mish()

        # ── Convolutional blocks ──────────────────────────────────────────
        self.conv1 = nn.Conv2d(input_shape[0], 32, 7,
                               dilation=2, padding=_same_padding(7, 2))
        self.gn1   = nn.GroupNorm(16, 32)
        self.pool1 = nn.MaxPool2d((2, 1))   # halve frequency axis only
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

        # Infer flattened size dynamically (avoids hard-coding T)
        with torch.no_grad():
            dummy     = torch.zeros(1, *input_shape)
            flat_feat = self._forward_conv(dummy)
            self.flat_size = flat_feat.view(1, -1).size(1)

        # ── Fully-connected head ──────────────────────────────────────────
        self.fc1 = nn.Linear(self.flat_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 1)

    def _forward_conv(self, x: torch.Tensor) -> torch.Tensor:
        """Run only the convolutional blocks (used to infer flat_size)."""
        x = self.drop1(self.pool1(self.act(self.gn1(self.conv1(x)))))
        x = self.drop2(self.pool2(self.act(self.gn2(self.conv2(x)))))
        x = self.drop3(self.pool3(self.act(self.gn3(self.conv3(x)))))
        x = self.drop4(self.pool4(self.act(self.gn4(self.conv4(x)))))
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Input  : (B, 1, n_mfcc, T)
        Output : (B, 1) — raw logit (apply torch.sigmoid() to get probability)
        """
        x = self._forward_conv(x)
        x = x.view(x.size(0), -1)          # flatten
        x = self.act(self.fc1(x))
        x = self.act(self.fc2(x))
        return self.fc3(x)   # raw logit — apply sigmoid externally for probabilities


# =============================================================================
# LEARNING-RATE SCHEDULER
# =============================================================================
def noam_lr_lambda(step: int, warmup_steps: int = 1000) -> float:
    """
    Noam (transformer) learning-rate schedule.
    Linearly warms up for `warmup_steps`, then decays as 1/sqrt(step).
    Applied via LambdaLR so it works per-optimizer-step, not per-epoch.
    """
    step = max(step, 1)
    return warmup_steps ** 0.5 * min(step ** -0.5,
                                      step * warmup_steps ** -1.5)


# =============================================================================
# TRAINING HELPERS
# =============================================================================
def train_one_epoch(model: nn.Module, loader: DataLoader,
                    optimizer: optim.Optimizer, scheduler: LambdaLR,
                    criterion: nn.Module, device: torch.device,
                    use_amp: bool = False) -> tuple[float, float]:
    """
    Run one full training epoch.

    When use_amp=True, wraps each forward pass in torch.autocast with
    bfloat16 (H100 native precision). No GradScaler is needed because
    bfloat16 has the same exponent range as float32.

    Returns (mean_loss, accuracy) over the epoch.
    """
    model.train()
    total_loss = correct = n = 0
    amp_dtype  = torch.bfloat16 if use_amp else None

    for X, y in loader:
        X, y = X.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad()

        with torch.autocast(device_type=device.type,
                            dtype=amp_dtype, enabled=use_amp):
            out  = model(X).squeeze(1)      # (B,)
            loss = criterion(out, y)

        loss.backward()
        optimizer.step()
        scheduler.step()

        with torch.no_grad():
            preds    = (out.float() > 0.0).float()   # logit > 0 ↔ prob > 0.5
            correct += (preds == y).sum().item()
        n          += y.size(0)
        total_loss += loss.item() * y.size(0)

    return total_loss / n, correct / n


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader,
             criterion: nn.Module, device: torch.device,
             use_amp: bool = False) -> tuple[float, float]:
    """
    Evaluate the model on `loader` without gradient computation.
    Returns (mean_loss, accuracy).
    """
    model.eval()
    total_loss = correct = n = 0
    amp_dtype  = torch.bfloat16 if use_amp else None

    for X, y in loader:
        X, y = X.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type,
                            dtype=amp_dtype, enabled=use_amp):
            out  = model(X).squeeze(1)
            loss = criterion(out, y)
        preds       = (out.float() > 0.0).float()   # logit > 0 ↔ prob > 0.5
        correct    += (preds == y).sum().item()
        n          += y.size(0)
        total_loss += loss.item() * y.size(0)

    return total_loss / n, correct / n


@torch.no_grad()
def compute_metrics(model: nn.Module, loader: DataLoader,
                    device: torch.device, threshold: float = 0.5,
                    use_amp: bool = False) -> dict:
    """
    Compute full classification metrics on `loader`.

    Returns a dict with keys:
        accuracy, precision, recall, f1, auc, confusion_matrix
    """
    model.eval()
    all_probs: list[float] = []
    all_labels: list[int]  = []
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
def run_cross_validation(full_dataset: SPIRADataset, cfg: dict,
                         device: torch.device, out_dir: Path,
                         log: logging.Logger) -> list[dict]:
    """
    Run stratified k-fold cross-validation on `full_dataset`.

    For each fold:
        - Train CasanovaCNN with early stopping (patience on val loss)
        - Save the best fold checkpoint to out_dir/spira_fold{k}_best.pth
        - Compute full validation metrics at the best checkpoint

    Returns
    -------
    List of per-fold metric dicts (one entry per fold).
    """
    # Split at the PATIENT level, not the window level.
    # m-exp-62 achieved this by saving per-fold temp CSVs; here we use
    # patient_ids to find which windows belong to each fold's patients.
    # This prevents data leakage: without this, windows from the same patient
    # could appear in both train and val, inflating validation metrics.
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

        # Map patient splits → window indices
        tr_patients = set(unique_pids[tr_pat])
        vl_patients = set(unique_pids[vl_pat])
        train_idx   = np.where(np.isin(all_pids, list(tr_patients)))[0]
        val_idx     = np.where(np.isin(all_pids, list(vl_patients)))[0]

        log.info(f"  Patients — train: {len(tr_patients)}  val: {len(vl_patients)}")
        log.info(f"  Windows  — train: {len(train_idx)}  val: {len(val_idx)}")

        # ── Build fold loaders ────────────────────────────────────────────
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

        # ── Build model + optimiser ───────────────────────────────────────
        sample_shape = full_dataset[0][0].shape   # (1, n_mfcc, T)
        model  = CasanovaCNN(sample_shape, cfg["dropout"]).to(device)
        crit   = nn.BCEWithLogitsLoss()   # fused sigmoid+BCE — safe with autocast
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

        # ── Reload best weights and compute metrics ───────────────────────
        model.load_state_dict(best_state)
        metrics = compute_metrics(model, val_ld, device, use_amp=use_amp)
        metrics["fold"] = fold

        ckpt_path = out_dir / f"spira_fold{fold}_best.pth"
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
# FINAL MODEL (trained on full training set)
# =============================================================================
def train_final_model(train_dataset: SPIRADataset, cfg: dict,
                      device: torch.device, out_dir: Path,
                      log: logging.Logger) -> nn.Module:
    """
    Train a single model on the entire training set (no validation split).
    Uses the same architecture and hyperparameters as the CV folds.
    Saves the best checkpoint (by training loss) to out_dir/spira_final_model.pth.

    This is the model used for downstream QCVS inference.
    """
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
    crit    = nn.BCEWithLogitsLoss()   # fused sigmoid+BCE — safe with autocast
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
    ckpt_path = out_dir / "spira_final_model.pth"
    torch.save(best_state, ckpt_path)
    log.info(f"  Final model checkpoint → {ckpt_path.name}")
    return model


# =============================================================================
# OUTPUT HELPERS
# =============================================================================
def save_cv_results(fold_results: list[dict], out_dir: Path) -> None:
    """Write per-fold CV metrics to spira_cv_results.csv."""
    keys = ["fold", "accuracy", "precision", "recall", "f1", "auc"]
    path = out_dir / "spira_cv_results.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in fold_results:
            w.writerow({k: r[k] for k in keys})

    # Append mean ± std summary row
    with open(path, "a", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([])
        w.writerow(["metric", "mean", "std"])
        for k in ["accuracy", "precision", "recall", "f1", "auc"]:
            vals = [r[k] for r in fold_results]
            w.writerow([k, f"{np.mean(vals):.4f}", f"{np.std(vals):.4f}"])


def save_test_results(metrics: dict, out_dir: Path) -> None:
    """Write test-set metrics to spira_test_results.csv."""
    path = out_dir / "spira_test_results.csv"
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "value"])
        for k in ["accuracy", "precision", "recall", "f1", "auc"]:
            w.writerow([k, f"{metrics[k]:.4f}"])
        cm = metrics["confusion_matrix"]
        w.writerow(["confusion_matrix", str(cm)])


def save_comparison_table(test_metrics: dict, fold_results: list[dict],
                          out_dir: Path) -> None:
    """
    Write spira_comparison_table.csv — our results vs. Casanova et al. 2021.

    Columns: metric | paper (Casanova 2021) | ours (CV mean ± std) | ours (test)
    """
    path = out_dir / "spira_comparison_table.csv"
    metrics = ["accuracy", "precision", "recall", "f1", "auc"]

    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "paper_casanova2021", "ours_cv_mean", "ours_cv_std",
                    "ours_test"])
        for m in metrics:
            paper_val = PAPER_RESULTS.get(m)
            paper_str = f"{paper_val:.4f}" if paper_val is not None else "—"

            cv_vals  = [r[m] for r in fold_results]
            cv_mean  = f"{np.mean(cv_vals):.4f}"
            cv_std   = f"{np.std(cv_vals):.4f}"
            test_val = f"{test_metrics[m]:.4f}"

            w.writerow([m, paper_str, cv_mean, cv_std, test_val])


# =============================================================================
# MAIN
# =============================================================================
def main(args: argparse.Namespace) -> None:
    # ── Apply CLI overrides to CFG ────────────────────────────────────────────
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

    # ── Paths ─────────────────────────────────────────────────────────────────
    data_root = Path(args.data_dir).resolve()
    train_csv = Path(args.train_csv).resolve()
    test_csv  = Path(args.test_csv).resolve()
    out_dir   = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Logging ───────────────────────────────────────────────────────────────
    log_path = out_dir / "training.log"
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

    # ── Validate paths ────────────────────────────────────────────────────────
    for p in [train_csv, test_csv]:
        if not p.exists():
            log.error(f"Required file not found: {p}")
            log.error("  → Run:  python train.py --data-dir /path/to/SPIRA_Dataset_V2")
            sys.exit(1)

    # ── Setup ─────────────────────────────────────────────────────────────────
    set_seed(CFG["seed"])
    device_str = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device     = torch.device(device_str)

    # ── GPU info ──────────────────────────────────────────────────────────────
    # Target hardware: NVIDIA H100 80 GB SXM5 (Hopper architecture).
    # The script also runs on A100, consumer GPUs, and CPU — slower but correct.
    if device.type == "cuda":
        gpu_name  = torch.cuda.get_device_name(device)
        gpu_mem   = torch.cuda.get_device_properties(device).total_memory / 1e9
        gpu_str   = f"{gpu_name}  ({gpu_mem:.0f} GB VRAM)"
    else:
        gpu_str   = "CPU (no CUDA device found)"

    log.info("=" * 60)
    log.info("  SPIRA biomarker training — CasanovaCNN")
    log.info(f"  Dataset  : {data_root}")
    log.info(f"  Output   : {out_dir}")
    log.info(f"  Device   : {gpu_str}")
    log.info(f"  AMP      : {'bfloat16' if (CFG['use_amp'] and device.type == 'cuda') else 'disabled'}")
    log.info(f"  Workers  : {CFG['num_workers']}")
    log.info(f"  Config   : {json.dumps(CFG, indent=None)}")
    log.info("=" * 60)

    # ── Load datasets ─────────────────────────────────────────────────────────
    log.info("\n[1/4] Loading and preprocessing training data ...")
    train_ds = SPIRADataset(train_csv, data_root, CFG)
    log.info(f"  Training windows  : {len(train_ds)}")

    log.info("\n[2/4] Running 5-fold cross-validation ...")
    fold_results = run_cross_validation(train_ds, CFG, device, out_dir, log)

    # ── Print CV summary ──────────────────────────────────────────────────────
    log.info(f"\n{'='*60}")
    log.info("  CROSS-VALIDATION SUMMARY")
    log.info(f"{'='*60}")
    for m in ["accuracy", "precision", "recall", "f1", "auc"]:
        vals = [r[m] for r in fold_results]
        log.info(f"  {m:12s}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")
    save_cv_results(fold_results, out_dir)
    log.info(f"\n  CV results → {out_dir}/spira_cv_results.csv")

    # ── Final model ───────────────────────────────────────────────────────────
    log.info("\n[3/4] Training final model on full training set ...")
    final_model = train_final_model(train_ds, CFG, device, out_dir, log)

    # ── Test evaluation ───────────────────────────────────────────────────────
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
    log.info("  TEST SET RESULTS (final model)")
    log.info(f"{'='*60}")
    for m in ["accuracy", "precision", "recall", "f1", "auc"]:
        log.info(f"  {m:12s}: {test_metrics[m]:.4f}")
    cm = np.array(test_metrics["confusion_matrix"])
    log.info(f"  Confusion matrix:\n{cm}")

    save_test_results(test_metrics, out_dir)
    save_comparison_table(test_metrics, fold_results, out_dir)

    log.info(f"\n  Test results      → {out_dir}/spira_test_results.csv")
    log.info(f"  Comparison table  → {out_dir}/spira_comparison_table.csv")
    log.info(f"  Final checkpoint  → {out_dir}/spira_final_model.pth")
    log.info(f"\nDone — {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


# =============================================================================
# ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train CasanovaCNN on SPIRA Dataset V2 (COVID-19 biomarker)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--data-dir", required=True,
        help="Root directory containing the clean SPIRA WAV files. "
             "file_path values in the metadata CSVs are relative to this directory.",
    )
    parser.add_argument(
        "--train-csv", required=True,
        help="Path to metadata_train.csv. Columns: file_path, class.",
    )
    parser.add_argument(
        "--test-csv", required=True,
        help="Path to metadata_test.csv. Columns: file_path, class.",
    )
    parser.add_argument(
        "--out-dir", default="outputs",
        help="Directory where checkpoints and result files are written "
             "(default: ./outputs/).",
    )
    parser.add_argument(
        "--epochs", type=int, default=None,
        help=f"Maximum training epochs per fold (default: {CFG['epochs']}). "
             "Early stopping may stop training earlier.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=None,
        help=f"Mini-batch size (default: {CFG['batch_size']}).",
    )
    parser.add_argument(
        "--num-workers", type=int, default=None,
        help=f"DataLoader worker processes (default: {CFG['num_workers']}). "
             "Set to 0 to disable multiprocessing (useful for debugging).",
    )
    parser.add_argument(
        "--no-amp", action="store_true",
        help="Disable bfloat16 automatic mixed precision. "
             "Use this if you observe NaN losses or on GPUs that do not "
             "support bfloat16 (pre-Ampere, i.e. older than A100/H100).",
    )
    parser.add_argument(
        "--warmup-steps", type=int, default=None,
        help=f"Noam LR scheduler warmup steps (default: {CFG['warmup_steps']}). "
             "Lower values (e.g. 50) converge faster on CPU / small datasets. "
             "Higher values (e.g. 1000) are better when training on GPU with large batches.",
    )
    parser.add_argument(
        "--device", type=str, default=None,
        help="Compute device: 'cuda', 'cuda:1', 'cpu', etc. "
             "(default: cuda if available, else cpu).",
    )
    main(parser.parse_args())
