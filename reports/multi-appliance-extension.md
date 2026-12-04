# House 1 multi-appliance extension

## What was run

Seq2Point was trained for three epochs with a 599-sample input window, seed 42, and a chronological 64%/16%/20% train/validation/test split. Checkpoints were selected by validation MSE. The original multi-appliance CO state-combination method was rerun on the same held-out target timestamps for each comparison.

The first fridge-freezer experiment (December 2014–January 2015) used its own continuous segment and gave a second fridge-freezer period comparison in March 2015. For additional appliances, an exploratory scan searched the longer continuous House 1 interval for a shared 250,000-sample period with nonzero test events across targets. The chosen window was March 4–21, 2015. This choice was made after examining target activity counts, so these results are useful for development but are **not an unbiased final test**; a final benchmark should use a prespecified chronological holdout or report all windows.

The March window is continuous and timestamp-matched for dishwasher, television, fridge-freezer, and microwave. The oven channel has a gap; the run uses its longest continuous segment (228,948 samples, ending March 20), so its exact test timestamps differ from the other appliances. For every appliance individually, Seq2Point and CO were scored on the same timestamps and ground truth.

Event F1 uses a 50 W threshold for fridge-freezer, dishwasher, television, and microwave. Oven power stays below 50 W for nearly all test samples, so its primary F1 uses 10 W; at 50 W there are only 20 positive samples. The same threshold is applied to Seq2Point and CO for each target. Thresholds are provisional and should be justified from appliance behavior before final reporting.

## Held-out results

| Appliance / test period | ON threshold | Positive test samples | MAE Seq / CO (W) | F1 Seq / CO | SAE Seq / CO |
|---|---:|---:|---:|---:|---:|
| Fridge-freezer, Dec–Jan | 50 W | 11,618 | 8.93 / 14.72 | 0.895 / 0.716 | 0.0025 / 0.2049 |
| Fridge-freezer, March | 50 W | 19,474 | 31.60 / 100.35 | 0.710 / 0.592 | 0.3159 / 2.2541 |
| Dishwasher, March | 50 W | 1,666 | 16.43 / 86.30 | 0.706 / 0.123 | 0.1521 / 1.6558 |
| Television, March | 50 W | 7,115 | 11.94 / 52.86 | 0.738 / 0.323 | 0.3551 / 2.6266 |
| Microwave, March | 50 W | 520 | 26.78 / 103.80 | 0.235 / 0.033 | 0.4224 / 6.2848 |
| Oven, March | 10 W | 1,149 | 2.25 / 18.87 | 0.054 / 0.057 | 0.1169 / 4.4355 |

SAE is absolute energy error divided by actual energy. NDE and RMSE are also included in the CSV and metrics JSON files. Energy values use 6-second power samples and are reported in kWh.

## Findings

- Seq2Point lowers MAE, RMSE, SAE, and NDE versus the original CO baseline in all listed target-period comparisons.
- F1 improves for fridge-freezer, dishwasher, television, and microwave in the shared March window. Oven F1 remains very low and is slightly below CO even at the 10 W threshold; the appliance has weak, low-power labels in this selected segment.
- Fridge-freezer performance varies by period: energy error is about 0.25% in the first test period and about 31.6% in March. This variation means the first-period result should not be treated as typical.
- Dishwasher and television runs on the earlier December–January slice had 0 and 1 positive samples at 50 W, respectively. Their F1 scores from that slice are not useful; those outputs are retained separately in the result folders, while the table uses the more active March window.
- Microwave F1 is only 0.235 and oven F1 is near zero. These remain clear failure cases despite lower average power error than CO.

The March interval was selected based on labeled activity, and one model can still look favorable on a selected period. The next validation should use a fixed chronological split on the full continuous segment, evaluate all appliance windows, include multiple seeds, and report per-house/per-appliance results before hardware decisions.

## Files

- `results/multi_appliance_comparison.csv`: consolidated table with test dates, thresholds, positive counts, and metrics.
- `results/seq2point_extended/`: first fridge-freezer run, checkpoint, predictions, metrics, and plot.
- `results/seq2point_fridge_freezer_period2/`, `results/seq2point_dishwasher_period2/`, `results/seq2point_television_period2/`, `results/seq2point_microwave_period2/`, and `results/seq2point_oven_period2_full/`: March runs with checkpoints, metrics, and test predictions.
- `src/train_seq2point.py`: reusable trainer/evaluator. It supports date-bounded intervals and evaluation of a saved checkpoint.
