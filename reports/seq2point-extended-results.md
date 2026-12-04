# Extended Seq2Point experiment and CO comparison

## Run configuration

- Dataset: cleaned UK-DALE HDF5, House 1.
- Target: fridge-freezer; the comparison uses the original House 1 monitored set (dishwasher, television, fridge-freezer, microwave, oven).
- Continuous interval: 250,000 samples from the start of a verified continuous House 1 segment, 2014-12-16 02:01:36 UTC through 2015-01-02 10:11:36 UTC (about 17.4 days).
- Chronological split: 64% training, 16% validation, 20% test. Test: 2014-12-29 23:03:36 to 2015-01-02 10:11:36 UTC (about 3.5 days).
- Seq2Point: 599 samples per input window (598 intervals = 59 min 48 sec), three epochs, CPU, seed 42. Best checkpoint selected by validation MSE (epoch 3).
- ON threshold for event F1: 50 W, held constant for both methods as a provisional threshold.
- CO: same timestamp split and House 1 appliance channels; each appliance learns three active KMeans states from training samples above 1 W plus a zero state; inference chooses the five-appliance combination whose summed power is closest to mains, matching the project's original CO method.

## Held-out test metrics

| Metric | Seq2Point | Original multi-appliance CO |
|---|---:|---:|
| MAE (W) | 8.93 | 14.72 |
| RMSE (W) | 25.05 | 39.85 |
| F1 at 50 W | 0.895 | 0.716 |
| Precision | 0.957 | 0.660 |
| Recall | 0.841 | 0.782 |
| SAE ratio | 0.0025 | 0.2049 |
| NDE | 0.2388 | 0.6043 |
| Actual fridge-freezer energy (kWh) | 1.8086 | 1.8086 |
| Estimated fridge-freezer energy (kWh) | 1.8041 | 2.1791 |

SAE is absolute total-energy difference divided by actual energy. NDE is squared sample-wise error sum divided by squared ground-truth sum. Energy uses 6-second samples: sum(power W) × 6 / 3,600,000 = kWh.

## Reading the result

On this specific test interval, Seq2Point improves over the reproduced original CO baseline on all reported metrics. Its energy estimate is within about 0.25% of actual energy, and the 50 W F1 is 0.895. CO remains a meaningful baseline: its F1 is 0.716, but it overestimates the target appliance's energy by about 20.5% on this interval.

This is promising evidence for the next project stage, not a final generalization claim. It is one house, one target appliance, one continuous period, one seed, three epochs, and a single provisional ON threshold. The final held-out test is short relative to the full dataset, and thresholds/window/training settings have not been tuned across multiple periods. Next, repeat on later/other continuous periods and other appliances, check stability across seeds, justify the ON threshold, then validate transfer to iAWE. Do not use this one run alone to authorize hardware procurement.

## Reproducible outputs

- `results/seq2point_extended/house1_fridge_freezer_metrics.json`: settings and metrics.
- `results/seq2point_extended/house1_fridge_freezer_predictions.csv`: timestamp-aligned actual, Seq2Point, and CO test predictions.
- `results/seq2point_extended/house1_fridge_freezer.pt`: selected model checkpoint.
