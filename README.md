# Major Project: Non-Intrusive Load Monitoring (NILM)

Non-Intrusive Load Monitoring estimates how much power each household appliance uses from a single
measurement of the whole house's power (the mains). This project compares four NILM methods on the
UK-DALE dataset and then transfers the two deep-learning methods to the Indian iAWE dataset.

| Method | Type |
|---|---|
| CO: Combinatorial Optimisation | classical baseline |
| FHMM: Factorial Hidden Markov Model | classical, probabilistic |
| Seq2Seq CNN (Zhang et al., 2018) | deep learning |
| Seq2Point CNN (Zhang et al., 2018) | deep learning |

## Main results

UK-DALE, average over 13 appliances in houses 1, 2 and 5 (chronological 80/20 train/test split):

| Method | MAE (W) ↓ | SAE (%) ↓ | F1 (%) ↑ |
|---|---:|---:|---:|
| CO | 88.95 | 430.7 | – |
| FHMM | 36.18 | 96.5 | 39.2 |
| **Seq2Seq** | **10.00** | **20.6** | **66.4** |
| Seq2Point | 11.34 | 25.3 | 63.5 |

- Both CNNs are far more accurate than CO and FHMM, and Seq2Seq is slightly ahead of Seq2Point.
- On the five appliances reported by Zhang et al. (2018), both CNNs reach errors in the paper's range
  (see [RESULTS.md](RESULTS.md) for why the comparison is not like-for-like).
- On iAWE, the models give useful estimates for the fridge, air conditioner and computer (F1 84–91%).
  Pre-training on UK-DALE gives a small gain for Seq2Seq and none on average for Seq2Point.
  A UK-DALE model used on iAWE without any iAWE training is clearly worse.

**All tables, per-appliance results and findings are in [RESULTS.md](RESULTS.md).**

## Repository structure

```text
.
├── README.md
├── RESULTS.md              # all results of all experiments
├── requirements.txt
├── notebooks/              # the full pipeline, run in numeric order
├── results/                # metrics CSVs (and locally saved model checkpoints)
└── data/                   # datasets, not in Git (see below)
```

### Notebooks

| Notebook | Purpose | Main outputs |
|---|---|---|
| `01_dataset_exploration` | explore the raw UK-DALE file | |
| `02_data_selection` | choose houses, appliances and periods | |
| `03_fundamental_data_cleaning` | clean UK-DALE and resample it to 6 seconds | `data/processed/ukdale_fundamental_cleaned_6s.h5` |
| `04_CO_preparation` | CO training and testing | `results/co_*.csv` |
| `05_fhmm_ukdale` | FHMM development | |
| `06_fhmm_evalutaion_metrics` | FHMM for all 13 appliances and its metrics | `results/final_fhmm_results*.csv` |
| `07_seq2seq_ukdale` | train and test Seq2Seq, one model per appliance | `results/seq2seq_*.csv`, `results/seq2seq_models/` |
| `08_seq2point_ukdale` | train and test Seq2Point, one model per appliance | `results/seq2point_*.csv`, `results/seq2point_models/` |
| `09_iawe_cleaning` | clean iAWE into the same 6-second format as UK-DALE | `data/processed/iawe_cleaned_6s.h5`, `results/iawe_cleaning_summary.csv` |
| `10_seq2seq_transfer_ukdale_to_iawe` | Seq2Seq on iAWE: scratch vs fine-tuned from UK-DALE vs zero-shot | `results/iawe_seq2seq_*.csv` |
| `11_seq2point_transfer_ukdale_to_iawe` | the same for Seq2Point | `results/iawe_seq2point_*.csv` |

`Final_IAWE_Cleaned.ipynb` and `IAWE_cleaning_and_CO_FHMM.ipynb` are earlier iAWE experiments and are not
part of the final pipeline (notebooks 09–11 replace them).

## Setup

### 1. Python environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The Seq2Seq and Seq2Point notebooks use PyTorch and pick the device automatically: NVIDIA GPU (CUDA),
Apple Silicon GPU (MPS) or CPU. A GPU is strongly recommended.

### 2. Data

The datasets are too large for Git, and `data/` is excluded by `.gitignore`. Place the files as follows:

```text
data/
├── processed/
│   └── ukdale_fundamental_cleaned_6s.h5   # cleaned UK-DALE
└── iawe/
    └── iawe.h5                            # raw iAWE, NILMTK HDF5 format
```

- **Cleaned UK-DALE:** download `ukdale_fundamental_cleaned_6s.h5` from the
  [Kaggle dataset](https://www.kaggle.com/datasets/harmanjeetkaur12/ukdale-cleaned-dataset). Alternatively,
  put the raw `ukdale.h5` in `data/processed/` and create the cleaned file with notebooks 01–03.
- **iAWE:** the NILMTK-format `iawe.h5`. Notebook 09 creates `data/processed/iawe_cleaned_6s.h5` from it.

### 3. Run order

Open the notebooks from the `notebooks/` folder (they use paths relative to it) and run them in numeric order.
Dependencies between them:

- 04 and 06–08 need the cleaned UK-DALE file.
- 10 needs the models saved by 07 and the cleaned iAWE file from 09.
- 11 needs the models saved by 08 and the cleaned iAWE file from 09.

Run the training notebooks one at a time if they share a single GPU. On an Apple Silicon laptop, notebooks 07 and 08 each
take roughly 1–3 hours for all 13 appliances (training and testing).

Notebook 08 can retrain only some appliances: set `RETRAIN_ONLY` in its configuration cell, and the other
appliances will load their saved models and cached test predictions.

## Trained models

Model checkpoints (`*.pt`, about 125 MB each) are **not** stored in Git: they are excluded by `.gitignore`
and are larger than GitHub's 100 MB file limit. Running notebooks 07, 08, 10 and 11 recreates them in:

```text
results/seq2seq_models/          results/iawe_seq2seq_models/
results/seq2point_models/        results/iawe_seq2point_models/
```

## Reference

Zhang, C., Zhong, M., Wang, Z., Goddard, N., & Sutton, C. (2018). *Sequence-to-point learning with neural
networks for non-intrusive load monitoring.* Proceedings of the AAAI Conference on Artificial Intelligence, 32(1).
