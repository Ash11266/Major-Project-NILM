# Seq2Point pilot result

## Run setup

- Dataset: public `ukdale_fundamental_cleaned_6s.h5`, House 1 fridge-freezer pair.
- The first 100,000 chronological rows were inspected. Because that span contains gaps, the run used its longest continuous segment: 48,330 samples from 2013-03-21 13:34:06 to 2013-03-24 22:07:00 UTC.
- Split: chronological 64% train, 16% validation, 20% test. Test period: 2013-03-24 05:57:30 to 2013-03-24 22:02:06 UTC.
- Input window: 99 samples (9 minutes 54 seconds); one epoch; CPU; random seed 42.
- Appliance ON threshold for F1: 50 W. This is a provisional threshold, not yet justified from project requirements or appliance-specific event labeling.
- The comparator is a **single-target CO-like state selection** over the target appliance's learned states, choosing the state nearest to mains power. It is not the repository's full multi-appliance CO implementation.

## Held-out test metrics

| Metric | Seq2Point | Single-target CO-like comparator |
|---|---:|---:|
| MAE (W) | 34.05 | 271.94 |
| RMSE (W) | 43.72 | 441.53 |
| F1 at 50 W | 0.095 | 0.524 |
| Precision | 0.277 | 0.355 |
| Recall | 0.057 | 1.000 |
| SAE ratio | 0.0050 | 8.4039 |
| NDE | 0.564 | 57.473 |
| Estimated energy (kWh) | 0.5169 | 4.8857 |
| Actual energy (kWh) | 0.5195 | 0.5195 |

Definitions: SAE = absolute total-energy difference divided by actual total energy; NDE = sum of squared sample-wise errors divided by sum of squared ground-truth power. Energy is calculated from 6-second power samples: sum(W) × 6 / 3,600,000 = kWh.

## Interpretation

For this pilot segment, Seq2Point estimates aggregate energy much better and has much lower power errors than the one-target state comparator. However, its F1 is only 0.095 because it misses most samples over the provisional 50 W ON threshold. The comparator's F1 is higher because it predicts ON almost everywhere, but its power and energy estimates are very poor. These results show why energy error and event detection need to be evaluated together.

This is a smoke-test/pilot, not a final benchmark: it covers only about 3.4 days, uses one training epoch and a shorter-than-standard input window, and uses one arbitrary F1 threshold. The current CO comparator is also intentionally simplified and is not the original multi-appliance CO model. Do not claim general performance from this run.

## Next runs

1. Review the target and predictions in `results/seq2point_pilot/house1_fridge_freezer_predictions.csv`; examine the saved metrics JSON and confirm the 50 W event threshold.
2. Use longer continuous segments and multiple epochs; select the checkpoint on validation only. Increase the input window to the intended Seq2Point setting (e.g. 599 samples) once compute capacity is adequate.
3. Regenerate the original multi-appliance CO predictions on the exact same continuous segment and test timestamps, adding a residual/unknown-load state if doing so as a distinct improved baseline.
4. Report all metrics per appliance and repeat over multiple houses/periods before making a model or hardware decision.
