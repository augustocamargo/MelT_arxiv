# MelT: GEMM-Native NDFT for Efficient Single-Stage Audio Frontends on Modern Accelerators

**Augusto Camargo · Marcelo Finger**  
Instituto de Ciências Matemáticas e de Computação, University of São Paulo, Brazil

> *Preprint targeting arXiv (cs.SD / eess.AS) → ICASSP 2027*

---

## Overview

Modern audio networks are deployed on accelerators whose peak throughput comes from dense linear algebra, yet the dominant frontend — STFT followed by sparse Mel filterbank aggregation — remains structurally heterogeneous. This mismatch introduces memory-bandwidth, kernel-dispatch, and intermediate-allocation overhead.

**MelT** reformulates acoustic feature extraction as a single dense matrix multiplication: Mel-spaced Non-Uniform Discrete Fourier Transform (NDFT) bases are precomputed and applied to time-domain frames via GEMM, eliminating the STFT + filterbank two-stage pipeline entirely.

Key results across four hardware platforms (NVIDIA H100, NVIDIA V100, Apple M4 Pro, Apple A18 Pro):

- **1.92×–3.75× latency speedup** over conventional STFT+Mel
- **Up to 3.52× energy reduction**
- **MFCCT** (cepstral extension) achieves F₁ = 0.9860 on SPIRA COVID-19 detection vs. 0.9737 for standard MFCC

---

## Repository Structure

```
MelFTF/
├── arXiv/                    # Paper source (LaTeX)
│   └── MelTF_main.tex
├── dataset/                  # Dataset generation scripts
│   ├── gen_clips.py
│   └── gen_librispeech.py
└── exp/
    ├── exp-arxiv-01-bench/   # Latency benchmark (4 machines)
    ├── exp-arxiv-02-energy/  # Energy/power telemetry
    ├── exp-arxiv-03-clf/     # VoxCeleb1 gender classification
    └── exp-arxiv-04-spira/   # SPIRA respiratory classification
```

---

## Dataset

The dataset used in the experiments (VoxCeleb1 clips and SPIRA recordings) is archived on Zenodo:

> **DOI: [10.5281/zenodo.20471349](https://doi.org/10.5281/zenodo.20471349)**

Download and place the contents under `dataset/` before running experiments.

---

## Experiments

Each subdirectory under `exp/` is self-contained with its own scripts and results. Run experiments in order:

| Experiment | Description |
|---|---|
| `exp-arxiv-01-bench` | Cross-platform latency benchmark |
| `exp-arxiv-02-energy` | Hardware-telemetry energy benchmark |
| `exp-arxiv-03-clf` | VoxCeleb1 downstream classification |
| `exp-arxiv-04-spira` | SPIRA COVID-19 respiratory classification |

---

## Citation

If you use this work, please cite:

```bibtex
@article{camargo2026melt,
  title   = {MelT: GEMM-Native NDFT for Efficient Single-Stage Audio Frontends on Modern Accelerators},
  author  = {Camargo, Augusto and Finger, Marcelo},
  year    = {2026},
  note    = {Preprint}
}
```

---

## License

To be determined upon publication.
