# Fixed chronological House 1 benchmark

## Protocol

This run uses the longest continuous House 1 fridge-freezer segment in the cleaned UK-DALE HDF5: 1,964,072 samples from December 16, 2014 to May 1, 2015. The split is chronological: 64% train, 16% validation, 20% final test. The final test spans April 4–May 1, 2015 and was not used to select the window, tune the model, or set the 50 W ON threshold.

Seq2Point used a 599-sample window, three epochs, seed 42, and validation-MSE checkpoint selection. The CPU runtime made full training at every training timestamp impractical, so 200,000 evenly spaced target samples were used across the full 1,256,623-target training interval. Validation (314,156 targets) and test (392,695 targets) use their complete intervals. Input normalization is fit using the selected training samples only.

The original CO combination method was rerun on the same test mains timestamps. CO appliance states were fit from the same chronological training period, using up to 200,000 evenly spaced active readings per appliance; inference used the five House 1 appliance state sets and chose the combination closest to aggregate mains.

## Final held-out test result

| Metric | Seq2Point | Original multi-appliance CO |
|---|---:|---:|
| MAE | 20.51 W | 71.67 W |
| RMSE | 36.82 W | 147.18 W |
| F1 at 50 W | 0.814 | 0.602 |
| Precision | 0.859 | 0.513 |
| Recall | 0.774 | 0.727 |
| SAE ratio | 0.0038 | 1.3057 |
| NDE | 0.317 | 5.067 |
| Actual energy | 24.814 kWh | 24.814 kWh |
| Estimated energy | 24.720 kWh | 57.213 kWh |

The final test contains 392,695 samples, of which 156,301 are at or above the 50 W appliance-ON threshold. SAE is absolute total-energy error divided by actual energy. NDE is the sum of squared sample errors divided by the sum of squared ground-truth power. Energy is computed from 6-second samples.

## Interpretation and limits

On this fixed final period, Seq2Point improves on CO in power error, event F1, NDE, and energy estimation. The estimated fridge-freezer energy is about 0.38% below actual; CO overestimates it by about 130.6%.

This is a more defensible holdout than the activity-selected March experiments. It is still one house and one appliance, and the training set uses an evenly spaced 200,000-sample subset rather than every available training target. The chosen ON threshold should be justified for the final report. A next replication should use another appliance or house under a fixed split declared before examining test labels. Hardware decisions should wait for that replication.

## Artifacts

- `results/chronological_fullsegment_fridge/house1_fridge_freezer_metrics.json`: full configuration and metrics.
- `results/chronological_fullsegment_fridge/house1_fridge_freezer_predictions.csv`: timestamp-aligned test predictions from Seq2Point and CO.
- `results/chronological_fullsegment_fridge/house1_fridge_freezer.pt`: best validation checkpoint.
- `results/chronological_fullsegment_fridge/chronological_test_comparison.png`: first 2,000 test samples.
