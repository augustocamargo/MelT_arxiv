# SPIRA Biomarker (CasanovaCNN)

Faithful replication of the CasanovaCNN model from:

> Casanova E., Gris L., Camargo A., da Silva D., Gazzola M., Sabino E.,
> Levin A., Candido Jr A., Aluísio S., Finger M.
> "Deep Learning against COVID-19: Respiratory Insufficiency Detection
>  in Brazilian Portuguese Speech."
> *Findings of ACL-IJCNLP 2021*, pp. 625–633.
> DOI: [10.18653/v1/2021.findings-acl.55](https://doi.org/10.18653/v1/2021.findings-acl.55)

## Source code DOI

https://github.com/SPIRA-COVID19/SPIRA-ACL2021 *(no separate DOI — dataset and code co-hosted)*

## Dataset DOI

https://drive.google.com/file/d/1Bv0d3uwBB-52MBmtN2A_qNoaBIxUkN9y/view?usp=sharing *(no formal DOI — Google Drive)*

## Dataset used in this replication (qcvs-public)


https://doi.org/10.5281/zenodo.XXXXXXX

## Results

Paper reports only Accuracy across all experiments (Table 2) and F1 for the best experiment (Exp. 3.5, windowing, without noise insertion) in the text.

| metric | paper (Exp. 3.5) | ours (CV mean ± std) | ours (test) |
|--------|-----------------|----------------------|-------------|
| Accuracy  | 0.9167 ± 0.0298 | 0.9611 ± 0.0071 | 0.9719 |
| Precision | —               | 0.9607 ± 0.0120 | 0.9663 |
| Recall    | —               | 0.9830 ± 0.0067 | 0.9813 |
| F1        | 0.90            | 0.9717 ± 0.0054 | 0.9737 |
| AUC       | —               | 0.9853 ± 0.0058 | 0.9976 |

## Run

```bash
cd /work/ms/notebooks/exp/qcvs-public/vb/spira
mkdir -p outputs
nohup python train.py \
    --data-dir  /work/ms/datasets/qcvs-public/zenodo/spira \
    --train-csv /work/ms/datasets/qcvs-public/zenodo/spira/metadata_train.csv \
    --test-csv  /work/ms/datasets/qcvs-public/zenodo/spira/metadata_test.csv \
    --out-dir   outputs \
    > outputs/stdout.log 2>&1 &
echo $!
```

## Outputs

| file | description |
|------|-------------|
| `outputs/spira_final_model.pth` | Final model trained on full training set |
| `outputs/spira_fold{1-5}_best.pth` | Per-fold best checkpoints (5 files) |
| `outputs/spira_cv_results.csv` | Per-fold CV metrics + mean ± std |
| `outputs/spira_test_results.csv` | Test-set metrics |
| `outputs/spira_comparison_table.csv` | Our results vs. paper |
| `outputs/training.log` | Full epoch-by-epoch log |
| `outputs/stdout.log` | stdout/stderr (tqdm, warnings) |

## Key hyperparameters

- SR=16000, window=4s, hop=1s, n_mfcc=40, n_fft=1200, mfcc_hop=160
- CasanovaCNN: 4× dilated Conv2D + GroupNorm + Mish + MaxPool(2,1) + Dropout(0.7)
- Optimizer: Adam lr=1e-3, weight_decay=0.01, Noam LR schedule, warmup_steps=50
- 5-fold StratifiedKFold, early stopping patience=50, max_epochs=1000, seed=42
- Mixed precision: bfloat16 (H100/A100); disable with `--no-amp`
