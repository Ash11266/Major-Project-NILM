# NILM project: midterm audit and execution plan

## What is present in the repository

The repository contains the data preparation and CO notebooks plus committed result CSVs. It does **not** contain the raw or cleaned UK-DALE/iAWE HDF5 datasets: `data/` is ignored by Git and the notebooks read files under `../data/processed/`. The iAWE notebook also refers to a Kaggle-mounted HDF5 path. Therefore these committed artifacts are not enough to rerun CO or train a model here.

The CO outputs in `results/co_metrics.csv` and `results/co_energy_comparison.csv` match the midterm slide’s figures. The slides say CO overestimates energy for all 13 appliance targets. The CSV supports this: SAE ratios range from 0.1726 (House 2 kettle) to 15.9085 (House 1 microwave), or 17.26% to 1,590.85% error.

## Audit findings to resolve before claiming a model improvement

1. **Energy unit labels are wrong.** `04_CO_preparation.ipynb` multiplies the sum of watts by 6 seconds and divides by 3600, producing Wh, while the slides present these numbers as kWh. Divide those saved values by 1,000 for kWh. For example, the House 1 microwave actual/estimated values are about 29.90/505.61 kWh, not 29,902.77/505,609.58 kWh.
2. **The saved baseline has no F1 or NDE.** It reports MAE, RMSE, and SAE. Add event classification and NDE with explicit definitions before making a three-way CO/FHMM/Seq2Point comparison.
3. **CO forces all aggregate load into monitored appliances.** Its Cartesian state search selects the closest monitored combination without a residual or unknown-load state. This can inflate appliance estimates. Keep this CO implementation as a transparent reference, but report its limitation and consider a residual/unknown-load alternative as a separate baseline.
4. **The all-appliance inner join changes the evaluation population.** In cell 19, each house is reduced to timestamps present for every selected appliance. Report retained samples and date ranges; consider evaluating each appliance on its own paired mains/appliance valid intervals so one appliance's missing data does not discard another's data.
5. **Gap handling must match the model's windowing.** The training starter below requires continuous fixed-interval data. Split at gaps rather than creating windows across missing periods. Check that any model and baseline use matching eligible timestamps.
6. **The result tables are evidence of prior outputs, not a reproducible run.** Save configs, code versions, predictions, data versions, metric definitions, and train/validation/test date boundaries for each new experiment.

## Next experiment: one appliance, one house

Start with a continuous, cleaned UK-DALE House 1 fridge-freezer series if that key has sufficient samples. The starter model script expects `/house_1/fridge_freezer` in `ukdale_fundamental_cleaned_6s.h5`, with `mains` and `appliance` columns.

From the repository root, after placing the dataset at the documented path and installing `requirements.txt`:

```bash
python src/train_seq2point.py \
  --data data/processed/ukdale_fundamental_cleaned_6s.h5 \
  --house 1 --appliance fridge_freezer --epochs 10
```

This starter uses a 599-sample (59m54s at 6 s/sample) input window, chronological 64%/16%/20% train/validation/test periods, training-only input normalization, best validation checkpoint selection, and nonnegative-clipped output metrics. It saves a checkpoint, per-sample test predictions, and a JSON metrics file in `results/seq2point/`. Its default ON threshold (50 W) is only a working value; verify it against the appliance and declare the chosen threshold in the report. Check window size/model memory and convergence on the available hardware before expanding runs.

Compare the resulting predictions to CO on exactly the same test timestamps. The current stored CO CSV has aggregate metrics only, not sample-level predictions, so regenerate CO on the same appliance-specific split to make the comparison fair. Use MAE and RMSE for power, F1 with a stated ON threshold, SAE with a stated formula, and NDE with a stated formula. Show a few representative time-series plots, both normal operation and difficult/low-duty-cycle periods.

## Roadmap and exit criteria

### Phase A — Data and metric integrity

- Obtain the UK-DALE HDF5 and verify the expected house/appliance keys.
- Check timestamps, sample period, units, missing values, outliers, and appliance mapping.
- Correct the Wh/kWh labels and regenerate the energy table.
- Specify F1 threshold and NDE formula, and verify formulas on a small hand-checked sample.
- Save an appliance-wise split and record exact date boundaries.

**Exit:** one reproducible CO result with predictions and metrics for a documented test interval.

### Phase B — Single-appliance Seq2Point

- Train House 1 fridge-freezer first, with a validation set and untouched final test set.
- Inspect training/validation curves, prediction traces, residuals, and event metrics.
- Compare CO and Seq2Point on identical test timestamps.
- Repeat with a different seed only after the first run works, to assess stability.

**Exit:** saved model, config, predictions, results, and fair baseline comparison; no test data used for tuning.

### Phase C — Baselines and scale-up

- Run FHMM on the same house/appliances and data splits if the implementation/runtime is manageable.
- Expand to a few appliances with adequate signal/event coverage, then other houses.
- Test transfer/generalization using a held-out house only if the data provides compatible appliance channels.
- Keep per-appliance results and failure cases visible; do not hide weak appliances in an average.

**Exit:** defensible CO/FHMM/deep-learning comparison with limitations and runtime recorded.

### Phase D — iAWE validation

- Confirm iAWE meter mappings, units, timestamps, sampling, and which labels are actually available.
- State the transfer experiment clearly: UK-DALE-trained direct inference versus fine-tuning on an iAWE training period.
- Keep an iAWE test period unused for tuning; report results separately from UK-DALE.

**Exit:** explicit evidence for or against transfer to the Indian household dataset.

### Phase E — Hardware gate, demo, and report

- Agree with the supervisor on a model performance/reliability threshold and hardware go/no-go decision.
- If proceeding, validate the sensor/acquisition plan and safe lab procedure, log timestamped measurements, then test inference on recorded streams before live operation.
- Build a minimal dashboard to display aggregate input, appliance estimates, energy summaries, and model limitations.
- Finish the report with reproducible methods, results, failure analysis, costs, and a concise demonstration.

**Exit:** integrated demo only if model and sensing work justify it; otherwise present the evaluated software prototype and a documented hardware design.

## Priority order

1. Get the ignored HDF5 data available locally.
2. Correct energy units and document the evaluation split/metrics.
3. Run the one-appliance Seq2Point experiment and regenerate CO predictions on the same test samples.
4. Add FHMM and expand appliance coverage only after that comparison is trustworthy.
5. Validate iAWE transfer.
6. Make the hardware decision, then dashboard/report.

The project slide’s October–November 2026 milestones have passed as of December 2026. Replan these phases as remaining-week milestones with the supervisor rather than keeping obsolete dates.
