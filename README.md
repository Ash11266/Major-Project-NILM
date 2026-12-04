# Major Project: Non-Intrusive Load Monitoring (NILM)

This repository contains the NILM project notebooks, baseline CO results, Seq2Point training/evaluation code, experiment outputs, and reports.

## Dataset

The cleaned UK-DALE HDF5 file is too large to store in this Git repository. Download `ukdale_fundamental_cleaned_6s.h5` from the public [Kaggle dataset](https://www.kaggle.com/datasets/harmanjeetkaur12/ukdale-cleaned-dataset) and place it at:

```text
data/processed/ukdale_fundamental_cleaned_6s.h5
```

The HDF5 file is intentionally excluded by `.gitignore`. The dataset page is also referenced in the notebooks where iAWE data is used.

## Setup

Create and activate a Python environment, then install the dependencies:

```bash
python -m pip install -r requirements.txt
```

The training script expects the cleaned HDF5 table format created by the cleaning notebook. Example run:

```bash
python src/train_seq2point.py \
  --data data/processed/ukdale_fundamental_cleaned_6s.h5 \
  --house 1 --appliance fridge_freezer \
  --row-start 9145525 --max-samples 1964072 \
  --max-train-samples 200000 --window 599 --epochs 3
```

Outputs are written to `results/seq2point/` unless `--output` is provided. Model `.pt` checkpoints are tracked with Git LFS. Install Git LFS before cloning or pulling if you need checkpoint files.

## Key reports and outputs

- `reports/next-step-audit.md` — audit of the midterm baseline and project roadmap.
- `reports/multi-appliance-extension.md` — House 1 comparison across multiple appliances and periods, including limitations of activity-selected test windows.
- `reports/chronological-fullsegment-benchmark.md` — fixed chronological benchmark on the full continuous House 1 fridge-freezer segment.
- `results/multi_appliance_comparison.csv` — consolidated appliance comparison.
- `results/chronological_fullsegment_fridge/` — fixed-split metrics, timestamped test predictions, plot, and selected model checkpoint.

Results are development experiments on UK-DALE. See the reports for data splits, metrics, thresholds, and limits on generalization.
