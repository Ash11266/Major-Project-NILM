# Project Summary: Non-Intrusive Load Monitoring on UK-DALE and iAWE

This document summarises everything done in the project: data preparation, the four disaggregation models
built on UK-DALE (CO, FHMM, Seq2Seq, Seq2Point), the transfer of the deep-learning models to the Indian iAWE
dataset, and every result, table and chart. All numbers are taken from the CSV files in [`results/`](results/);
all images are in [`figures/`](figures/).

**Contents**

1. [Project overview](#1-project-overview)
2. [Data preparation](#2-data-preparation)
3. [Models built on UK-DALE](#3-models-built-on-uk-dale)
4. [UK-DALE results](#4-uk-dale-results)
5. [iAWE data cleaning](#5-iawe-data-cleaning)
6. [iAWE results: Seq2Seq and Seq2Point transfer learning](#6-iawe-results-seq2seq-and-seq2point-transfer-learning)
7. [iAWE results: CO and FHMM (earlier notebook)](#7-iawe-results-co-and-fhmm-earlier-notebook)
8. [Conclusions and limitations](#8-conclusions-and-limitations)
9. [Files and notebooks](#9-files-and-notebooks)

---

## 1. Project overview

**Non-Intrusive Load Monitoring (NILM)** estimates the power drawn by each appliance in a house from a single
measurement of the total (mains) power. The project:

1. cleaned 13 appliance instances from **UK-DALE** houses 1, 2 and 5 into a common 6-second format;
2. built four NILM models on UK-DALE: **CO**, **FHMM**, **Seq2Seq CNN** and **Seq2Point CNN** (Zhang et al., 2018);
3. evaluated all four on identical chronological test periods with regression and ON/OFF classification metrics;
4. cleaned the Indian **iAWE** dataset into the same format; and
5. transferred the Seq2Seq and Seq2Point models to iAWE, comparing training from scratch, fine-tuning a UK-DALE
   model, and using a UK-DALE model without iAWE training (zero-shot).

![Figure 1: The NILM idea: one aggregate signal is separated into appliance signals (illustration).](figures/nilm_concept.png)

*Figure 1: The NILM idea: one aggregate signal is separated into appliance signals (illustration).*

![Figure 2: Complete project pipeline, with notebook numbers.](figures/pipeline.png)

*Figure 2: Complete project pipeline, with notebook numbers.*


**Headline results (UK-DALE, average over 13 appliances):**

| Method | MAE (W) ↓ | SAE (%) ↓ | F1 (%) ↑ |
|---|---:|---:|---:|
| CO | 88.95 | 430.7 | – |
| FHMM | 36.18 | 96.5 | 39.2 |
| **Seq2Seq** | **10.00** | **20.6** | **66.4** |
| Seq2Point | 11.34 | 25.3 | 63.5 |

---

## 2. Data preparation

### 2.1 UK-DALE (notebooks 01–03)

| House | Appliances | Test readings (6 s) | Test period |
|---|---|---:|---:|
| 1 | dishwasher, fridge-freezer, microwave, oven, television | 4,171,241 | ≈ 290 days |
| 2 | dishwasher, fridge, kettle, rice cooker, washing machine | 302,592 | ≈ 21 days |
| 5 | fridge-freezer, washer-dryer, electric oven | 380,145 | ≈ 26 days |

Cleaning steps (notebook 03):

1. Load active power of the mains and each appliance meter (houses 1, 2, 5; houses 3 and 4 were inspected but not used).
2. Align everything on a 6-second grid.
3. Find gaps (missing readings) and classify them by length.
4. Linearly interpolate gaps of **≤ 5 minutes** only, and only if valid readings exist on both sides; longer gaps stay missing.
5. Keep only time stamps where both the mains and the appliance are valid.
6. Validate and identify continuous segments; save to `data/processed/ukdale_fundamental_cleaned_6s.h5`
   (one table per house/appliance: time stamp, mains, appliance).

![Figure 3: Raw UK-DALE House 1 appliance signals inspected during data selection.](figures/ukdale_h1_raw.png)

*Figure 3: Raw UK-DALE House 1 appliance signals inspected during data selection.*


**Split used by every model:** chronological, first **80% train**, last **20% test**, per house. For the CNNs,
the last 10% of the training period is the validation set (early stopping). All four models are tested on exactly
the same readings.

---

## 3. Models built on UK-DALE

### 3.1 Combinatorial Optimisation (CO), notebook 04

- **States:** for each appliance, k-means (k = 3) on training readings above 1 W, plus an explicit OFF state of 0 W, so 4 states per appliance.
- **Search space:** all state combinations: 4⁵ = 1,024 (houses 1 and 2), 4³ = 64 (house 5).
- **Inference:** for every test reading, choose the combination whose total power is closest to the mains reading (vectorised, chunks of 100,000).
- **Weakness:** no time dynamics, so the estimates switch rapidly and unmodelled background load gets assigned to modelled appliances.

### 3.2 Factorial Hidden Markov Model (FHMM), notebooks 05–06

- **States:** fixed thresholds per appliance, for example [1, 50, 500] W (4 states) for the dishwasher, kettle, microwave, rice cooker and washing machine; [1, 50, 150] W for the television; [1] W (OFF/ON) for fridge-freezers. The House 2 fridge has a single ON state, because it is never OFF in training.
- **Emissions:** a Gaussian per state (mean and variance from the training data).
- **Transitions:** counted from consecutive training readings, excluding jumps across gaps, with 10⁻³ smoothing, plus initial-state probabilities.
- **Background load:** mains minus the sum of the modelled appliances; its mean and variance are added to every joint state.
- **Inference:** factorised Viterbi (Numba-compiled) on the joint state space (512 states in House 1, 256 in House 2), in chunks of 20,000 readings. The House 5 results come from an earlier version of the same procedure.

![Figure 4: House 5 appliance power distributions used to choose FHMM state thresholds.](figures/fhmm_power_dist.png)

*Figure 4: House 5 appliance power distributions used to choose FHMM state thresholds.*

![Figure 5: Distribution of the unmodelled background power.](figures/fhmm_background.png)

*Figure 5: Distribution of the unmodelled background power.*


### 3.3 Seq2Seq and Seq2Point CNNs, notebooks 07–08

Both use the network of Zhang et al. (2018); only the output layer differs.

![Figure 6: CNN architecture: 5 Conv1D layers (30/30/40/50/50 filters, kernels 10/8/6/5/5), Dense 1024, Dropout 0.2.](figures/cnn_arch.png)

*Figure 6: CNN architecture: 5 Conv1D layers (30/30/40/50/50 filters, kernels 10/8/6/5/5), Dense 1024, Dropout 0.2.*


| Setting | Seq2Seq | Seq2Point |
|---|---|---|
| Input | 599 mains readings (≈ 1 hour) | 599 mains readings (≈ 1 hour) |
| Output | appliance power for all 599 readings | appliance power at the window midpoint |
| Parameters | 31,321,199 | 30,708,249 |
| Checkpoint size | ≈ 125 MB | ≈ 125 MB |
| Normalisation | z-score with training mean/std (mains and appliance) | same |
| Training windows / epoch | 100,000 random windows from continuous segments; 50% contain appliance activity | same (after the fix in §4.5) |
| Validation | 10,000 fixed windows from the last 10% of the training period | same |
| Optimiser, loss | Adam, lr 1e-3, MSE, batch 256 | same |
| Epochs | up to 10, early stopping with patience 3 | same |
| Inference | windows every 60 readings, overlapping predictions averaged | one centred window per reading, edges padded |
| Output post-processing | negatives set to 0 | negatives set to 0 |

**Training summary (best epoch / epochs run, best validation MSE on normalised data):**

| House | Appliance | Seq2Seq best / run epochs | Seq2Seq best val. MSE | Seq2Point best / run epochs | Seq2Point best val. MSE |
|---|---|---:|---:|---:|---:|
| 1 | dishwasher | 9 / 10 | 0.249 | 2 / 5 | 0.544 |
| 1 | television | 9 / 10 | 0.295 | 10 / 10 | 0.320 |
| 1 | fridge freezer | 10 / 10 | 0.254 | 10 / 10 | 0.517 |
| 1 | microwave | 10 / 10 | 0.181 | 10 / 10 | 0.182 |
| 1 | oven | 1 / 4 | 1.930 | 3 / 6 | 2.008 |
| 2 | kettle | 10 / 10 | 0.035 | 4 / 7 | 0.039 |
| 2 | rice cooker | 7 / 10 | 1.106 | 8 / 10 | 1.096 |
| 2 | washing machine | 8 / 10 | 0.127 | 10 / 10 | 0.131 |
| 2 | dishwasher | 8 / 10 | 0.028 | 10 / 10 | 0.020 |
| 2 | fridge | 9 / 10 | 0.360 | 9 / 10 | 0.337 |
| 5 | fridge freezer | 9 / 10 | 0.144 | 8 / 10 | 0.130 |
| 5 | washer dryer | 5 / 8 | 0.130 | 3 / 6 | 0.102 |
| 5 | electric oven | 10 / 10 | 0.064 | 10 / 10 | 0.059 |

![Figure 7: Seq2Seq training (blue) and validation (orange) loss, House 2.](figures/s2s_loss_h2.png)

*Figure 7: Seq2Seq training (blue) and validation (orange) loss, House 2.*

![Figure 8: Seq2Point training and validation loss, House 2.](figures/s2p_loss_h2.png)

*Figure 8: Seq2Point training and validation loss, House 2.*


---

## 4. UK-DALE results

**Metrics.** MAE and RMSE (W) measure the per-reading error. SAE (%) is the relative error of the total energy
over the test period. Accuracy, precision, recall and F1 treat each reading as ON or OFF using a threshold:
**1 W for fridges and fridge-freezers, 50 W for all other appliances**. CO was evaluated with regression metrics.

### 4.1 Overall averages (13 appliances)

| Method | MAE (W) | RMSE (W) | SAE (%) | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| CO | 88.95 | 224.93 | 430.69 | – | – | – | – |
| FHMM | 36.18 | 137.54 | 96.51 | 87.01 | 35.24 | 67.47 | 39.19 |
| Seq2Seq | 10.00 | 45.49 | 20.58 | 92.68 | 54.60 | 89.95 | 66.37 |
| Seq2Point | 11.34 | 53.12 | 25.27 | 92.70 | 52.15 | 88.66 | 63.52 |

![Figure 9: Average MAE, SAE and F1 per method.](figures/overall.png)

*Figure 9: Average MAE, SAE and F1 per method.*


### 4.2 MAE per appliance (W, lower is better; best in bold)

| House | Appliance | CO | FHMM | Seq2Seq | Seq2Point |
|---|---|---:|---:|---:|---:|
| 1 | dishwasher | 79.93 | 60.36 | **17.08** | 26.30 |
| 1 | fridge freezer | 93.14 | 37.98 | **11.44** | 11.96 |
| 1 | microwave | 71.59 | 9.95 | **3.49** | 5.69 |
| 1 | oven | 15.13 | **1.18** | 6.19 | 5.95 |
| 1 | television | 80.17 | 20.62 | **9.96** | 11.93 |
| 2 | dishwasher | 66.37 | 18.18 | **6.90** | 9.19 |
| 2 | fridge | 53.90 | 39.99 | 10.37 | **7.93** |
| 2 | kettle | 24.70 | **2.22** | 3.53 | 3.83 |
| 2 | rice cooker | 45.56 | 11.69 | **2.13** | 2.24 |
| 2 | washing machine | 73.18 | 20.59 | **5.16** | 5.70 |
| 5 | fridge freezer | 173.76 | 43.34 | 10.19 | **10.17** |
| 5 | washer dryer | 294.45 | 120.82 | **21.34** | 25.52 |
| 5 | electric oven | 84.41 | 83.40 | 22.21 | **21.00** |
|  | **Average** | 88.95 | 36.18 | **10.00** | 11.34 |

![Figure 10: MAE per appliance for all four methods.](figures/mae_all.png)

*Figure 10: MAE per appliance for all four methods.*


### 4.3 RMSE per appliance (W, lower is better)

| House | Appliance | CO | FHMM | Seq2Seq | Seq2Point |
|---|---|---:|---:|---:|---:|
| 1 | dishwasher | 304.0 | 308.0 | **101.3** | 153.1 |
| 1 | fridge freezer | 171.7 | 64.3 | **26.7** | 27.7 |
| 1 | microwave | 213.2 | 121.1 | **36.3** | 45.3 |
| 1 | oven | 23.5 | 16.4 | **9.2** | 9.4 |
| 1 | television | 175.6 | 44.6 | **20.5** | 26.0 |
| 2 | dishwasher | 243.5 | 114.3 | **45.3** | 55.8 |
| 2 | fridge | 124.0 | 47.4 | 28.9 | **26.9** |
| 2 | kettle | 189.0 | 72.5 | **45.0** | 47.2 |
| 2 | rice cooker | 99.8 | 68.4 | **17.0** | 18.9 |
| 2 | washing machine | 242.6 | 185.0 | **46.2** | 54.2 |
| 5 | fridge freezer | 301.9 | 68.9 | **20.9** | 21.5 |
| 5 | washer dryer | 425.1 | 318.9 | **84.9** | 93.3 |
| 5 | electric oven | 410.1 | 358.3 | **109.3** | 111.3 |
|  | **Average** | 224.9 | 137.5 | **45.5** | 53.1 |

### 4.4 SAE per appliance (%, lower is better)

| House | Appliance | CO | FHMM | Seq2Seq | Seq2Point |
|---|---|---:|---:|---:|---:|
| 1 | dishwasher | 91.5 | 136.1 | 25.2 | **21.7** |
| 1 | fridge freezer | 189.0 | 61.4 | **1.8** | 4.1 |
| 1 | microwave | 1,590.8 | 207.7 | **20.5** | 59.1 |
| 1 | oven | 331.1 | **12.9** | 133.3 | 128.4 |
| 1 | television | 411.4 | 94.6 | **17.6** | 29.1 |
| 2 | dishwasher | 55.6 | 39.4 | **10.2** | 17.4 |
| 2 | fridge | 70.5 | 17.3 | 6.8 | **5.0** |
| 2 | kettle | 17.3 | 2.3 | **1.7** | 8.6 |
| 2 | rice cooker | 1,349.8 | 348.5 | 35.1 | **25.6** |
| 2 | washing machine | 465.9 | 19.2 | **7.0** | **7.0** |
| 5 | fridge freezer | 337.6 | 8.6 | **7.1** | 9.3 |
| 5 | washer dryer | 469.9 | 97.6 | **0.3** | 2.7 |
| 5 | electric oven | 218.8 | 208.8 | **0.9** | 10.5 |
|  | **Average** | 430.7 | 96.5 | **20.6** | 25.3 |

![Figure 11: SAE per appliance (log scale).](figures/sae_all.png)

*Figure 11: SAE per appliance (log scale).*


**Energy over the test period:**

| House | Appliance | Actual (kWh) | CO (kWh) | Seq2Seq (kWh) | Seq2Point (kWh) |
|---|---|---:|---:|---:|---:|
| 1 | dishwasher | 296.1 | 566.9 | 370.8 | 360.2 |
| 1 | fridge freezer | 280.3 | 810.0 | 285.2 | 268.8 |
| 1 | microwave | 29.9 | 505.6 | 36.0 | 47.6 |
| 1 | oven | 26.9 | 116.1 | 62.8 | 61.5 |
| 1 | television | 123.8 | 633.2 | 145.6 | 159.9 |
| 2 | dishwasher | 20.6 | 32.1 | 22.7 | 24.2 |
| 2 | fridge | 20.0 | 34.1 | 21.4 | 21.0 |
| 2 | kettle | 10.0 | 11.7 | 10.2 | 10.9 |
| 2 | rice cooker | 1.7 | 24.2 | 2.3 | 2.1 |
| 2 | washing machine | 6.4 | 36.2 | 6.8 | 5.9 |
| 5 | fridge freezer | 23.7 | 103.5 | 25.3 | 25.9 |
| 5 | washer dryer | 33.0 | 188.4 | 33.0 | 33.9 |
| 5 | electric oven | 21.7 | 69.1 | 21.5 | 19.4 |

### 4.5 Classification per appliance

**F1 (%):**

| House | Appliance | FHMM | Seq2Seq | Seq2Point |
|---|---|---:|---:|---:|
| 1 | dishwasher | 24.7 | **72.5** | 69.8 |
| 1 | fridge freezer | 34.0 | 67.4 | **74.7** |
| 1 | microwave | 39.0 | **41.7** | 25.9 |
| 1 | oven | 0.0 | 0.0 | 0.0 |
| 1 | television | 63.3 | **87.1** | 78.8 |
| 2 | dishwasher | 32.0 | 85.2 | **90.2** |
| 2 | fridge | **100.0** | **100.0** | 99.7 |
| 2 | kettle | **95.3** | 78.6 | 67.2 |
| 2 | rice cooker | 28.4 | **66.2** | 62.0 |
| 2 | washing machine | 12.5 | **70.3** | 65.3 |
| 5 | fridge freezer | 40.1 | **65.6** | 61.9 |
| 5 | washer dryer | 24.1 | **70.4** | 65.1 |
| 5 | electric oven | 16.0 | 57.9 | **65.2** |
|  | **Average** | 39.2 | **66.4** | 63.5 |

![Figure 12: F1 score per appliance.](figures/f1_all.png)

*Figure 12: F1 score per appliance.*


**Accuracy (%):**

| House | Appliance | FHMM | Seq2Seq | Seq2Point |
|---|---|---:|---:|---:|
| 1 | dishwasher | 81.7 | **97.5** | 97.2 |
| 1 | fridge freezer | 61.1 | 59.0 | **71.3** |
| 1 | microwave | **99.3** | **99.3** | 98.6 |
| 1 | oven | 99.9 | **100.0** | **100.0** |
| 1 | television | 82.3 | **95.6** | 92.1 |
| 2 | dishwasher | 88.5 | 99.0 | **99.4** |
| 2 | fridge | **100.0** | **100.0** | 99.4 |
| 2 | kettle | **99.9** | 99.6 | 99.4 |
| 2 | rice cooker | 97.2 | **99.4** | 99.3 |
| 2 | washing machine | 97.8 | **99.1** | 99.0 |
| 5 | fridge freezer | 60.7 | **63.8** | 57.4 |
| 5 | washer dryer | 83.7 | **95.3** | 94.0 |
| 5 | electric oven | 78.8 | 97.3 | **97.9** |
|  | **Average** | 87.0 | 92.7 | **92.7** |

**Precision (%):**

| House | Appliance | FHMM | Seq2Seq | Seq2Point |
|---|---|---:|---:|---:|
| 1 | dishwasher | 14.4 | **57.9** | 55.5 |
| 1 | fridge freezer | **60.9** | 50.9 | 59.7 |
| 1 | microwave | 25.0 | **26.4** | 14.9 |
| 1 | oven | 0.0 | 0.0 | 0.0 |
| 1 | television | 47.4 | **82.5** | 68.9 |
| 2 | dishwasher | 19.3 | 76.1 | **86.0** |
| 2 | fridge | 100.0 | 100.0 | 100.0 |
| 2 | kettle | **95.7** | 64.8 | 50.7 |
| 2 | rice cooker | 16.6 | **49.7** | 45.2 |
| 2 | washing machine | 11.3 | **55.8** | 53.5 |
| 5 | fridge freezer | 42.4 | **48.9** | 44.8 |
| 5 | washer dryer | 16.4 | **54.5** | 48.5 |
| 5 | electric oven | 8.7 | 42.4 | **50.1** |
|  | **Average** | 35.2 | **54.6** | 52.2 |

**Recall (%):**

| House | Appliance | FHMM | Seq2Seq | Seq2Point |
|---|---|---:|---:|---:|
| 1 | dishwasher | 87.3 | **97.0** | 94.0 |
| 1 | fridge freezer | 23.6 | **99.9** | 99.7 |
| 1 | microwave | 88.0 | **99.1** | 98.6 |
| 1 | oven | 0.0 | 0.0 | 0.0 |
| 1 | television | **95.5** | 92.2 | 92.0 |
| 2 | dishwasher | 92.8 | **96.8** | 94.8 |
| 2 | fridge | **100.0** | **100.0** | 99.4 |
| 2 | kettle | 94.9 | **99.8** | **99.8** |
| 2 | rice cooker | **99.7** | 99.0 | 98.6 |
| 2 | washing machine | 13.9 | **95.1** | 83.8 |
| 5 | fridge freezer | 38.1 | **99.8** | **99.8** |
| 5 | washer dryer | 45.7 | **99.3** | 98.7 |
| 5 | electric oven | **97.7** | 91.3 | 93.3 |
|  | **Average** | 67.5 | **90.0** | 88.7 |

### 4.6 Example estimates

**CO**: switches rapidly and assigns power to the wrong appliance:

![Figure 13: CO, House 2 fridge.](figures/co_h2_fridge.png)

*Figure 13: CO, House 2 fridge.*

![Figure 14: CO, House 1 microwave (many false activations: SAE 1,591%).](figures/co_h1_microwave.png)

*Figure 14: CO, House 1 microwave (many false activations: SAE 1,591%).*


**FHMM**: smoother, but coarse states:

![Figure 15: FHMM, House 5 fridge-freezer (predicted ON throughout this excerpt).](figures/fhmm_h5_ff.png)

*Figure 15: FHMM, House 5 fridge-freezer (predicted ON throughout this excerpt).*

![Figure 16: FHMM, House 5 washer-dryer.](figures/fhmm_h5_wd.png)

*Figure 16: FHMM, House 5 washer-dryer.*


**Seq2Seq**:

![Figure 17: Seq2Seq, House 2 kettle.](figures/s2s_h2_kettle.png)

*Figure 17: Seq2Seq, House 2 kettle.*

![Figure 18: Seq2Seq, House 2 washing machine.](figures/s2s_h2_wm.png)

*Figure 18: Seq2Seq, House 2 washing machine.*

![Figure 19: Seq2Seq, House 1 dishwasher.](figures/s2s_h1_dw.png)

*Figure 19: Seq2Seq, House 1 dishwasher.*

![Figure 20: Seq2Seq, House 2 fridge.](figures/s2s_h2_fridge.png)

*Figure 20: Seq2Seq, House 2 fridge.*

![Figure 21: Seq2Seq, House 1 oven: failure case (ON only 0.04% of the time).](figures/s2s_h1_oven.png)

*Figure 21: Seq2Seq, House 1 oven: failure case (ON only 0.04% of the time).*

![Figure 22: Seq2Seq confusion matrices, House 5.](figures/s2s_cm_h5.png)

*Figure 22: Seq2Seq confusion matrices, House 5.*


**Seq2Point**:

![Figure 23: Seq2Point, House 2 dishwasher.](figures/s2p_h2_dw.png)

*Figure 23: Seq2Point, House 2 dishwasher.*

![Figure 24: Seq2Point, House 1 microwave (detects the activation, but with small false peaks).](figures/s2p_h1_mw.png)

*Figure 24: Seq2Point, House 1 microwave (detects the activation, but with small false peaks).*

![Figure 25: Seq2Point, House 5 fridge-freezer (small output during OFF periods, so false positives at the 1 W threshold).](figures/s2p_h5_ff.png)

*Figure 25: Seq2Point, House 5 fridge-freezer (small output during OFF periods, so false positives at the 1 W threshold).*

![Figure 26: Seq2Point, House 5 washer-dryer.](figures/s2p_h5_wd.png)

*Figure 26: Seq2Point, House 5 washer-dryer.*

![Figure 27: Seq2Point confusion matrices, House 5.](figures/s2p_cm_h5.png)

*Figure 27: Seq2Point confusion matrices, House 5.*


### 4.7 Seq2Point sampling fix

The first Seq2Point version forced the **midpoint** to be ON in 50% of the training windows, whereas the natural ON rate
is 0.04–0.8% for the microwave, kettle and oven. This made the network over-predict. The fix uses the Seq2Seq rule
(the appliance is ON **anywhere in the window**), and all 13 models were retrained with it.

| Appliance | MAE before (W) | MAE after (W) | SAE before (%) | SAE after (%) | Precision before (%) | Precision after (%) |
|---|---:|---:|---:|---:|---:|---:|
| Kettle (H2) | 16.54 | 3.83 | 72.6 | 8.6 | 9.0 | 50.7 |
| Microwave (H1) | 32.28 | 5.69 | 732.5 | 59.1 | 3.7 | 14.9 |

![Figure 28: Seq2Point before and after the sampling fix.](figures/s2p_fix.png)

*Figure 28: Seq2Point before and after the sampling fix.*


### 4.8 Comparison with Zhang et al. (2018)

| Appliance | S2P MAE (ours) | S2P MAE (paper) | S2S MAE (ours) | S2S MAE (paper) | S2P SAE (ours) | S2P SAE (paper) | S2S SAE (ours) | S2S SAE (paper) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Kettle (H2) | 3.83 | 7.44 | 3.53 | 9.22 | 0.086 | 0.069 | 0.017 | 0.309 |
| Microwave (H1) | 5.69 | 8.66 | 3.49 | 13.62 | 0.591 | 0.486 | 0.205 | 0.205 |
| Fridge (H2) | 7.93 | 20.89 | 10.37 | 24.49 | 0.050 | 0.121 | 0.068 | 0.373 |
| Dishwasher (H2) | 9.19 | 27.70 | 6.90 | 32.52 | 0.174 | 0.645 | 0.102 | 0.779 |
| Washing machine (H2) | 5.70 | 12.66 | 5.16 | 10.15 | 0.070 | 0.284 | 0.070 | 0.453 |
| **Average** | **6.47** | 15.47 | **5.89** | 18.00 | **0.194** | 0.321 | **0.092** | 0.424 |

![Figure 29: MAE compared with Zhang et al. (2018).](figures/paper_cmp.png)

*Figure 29: MAE compared with Zhang et al. (2018).*


⚠️ **Not like-for-like:** the paper tests on House 2 after training on other houses (an unseen house); here each model is
trained and tested on different periods of the same house, which is easier. The comparison shows that the implementation
performs in the expected range.

### 4.9 Key findings (UK-DALE)

- The CNNs beat the classical models by a wide margin: Seq2Seq MAE is about 3.6× lower than FHMM and 9× lower than CO.
- Seq2Seq is slightly better than Seq2Point overall (best MAE on 8 of 13 appliances), likely because averaging ≈ 10 overlapping windows per reading smooths its output.
- FHMM is best on the House 2 kettle (F1 95.3%) and the House 1 oven (MAE 1.18 W): single, distinctive power levels.
- The **House 1 oven** fails for every method (ON only 0.04% of the test period, F1 = 0).
- **Fridge-freezers** have low accuracy (57–71%) for the CNNs despite good energy estimates (SAE 2–9%), because of the 1 W ON threshold.

---

## 5. iAWE data cleaning (notebook 09)

Raw iAWE (`data/iawe/iawe.h5`): one house in Delhi, 24 May – 5 Aug 2013, mains (2 phases) and 10 appliance meters at 1 Hz.

1. Load active power; mark faults (negative values, the 32,767 W water-motor fault value) as missing.
2. Resample to 6 s (mean) and sum the two mains phases.
3. Diagnose how each meter records data (share recorded, recording runs, mains step at run start).
4. Interpolate gaps of ≤ 5 minutes. **Air conditioner 1** logs only while ON, so its missing readings are filled with 0 W.
5. Pair mains and appliance readings; keep appliances with ≥ 24 h of paired data and real OFF periods.
6. Save `data/processed/iawe_cleaned_6s.h5` (same format as UK-DALE) and `results/iawe_cleaning_summary.csv`.

| Appliance | Paired hours | Segments | Longest segment (h) | ON threshold (W) | Time ON (%) | Mean power (W) | Used |
|---|---:|---:|---:|---:|---:|---:|:---:|
| fridge | 1,342.6 | 100 | 76.2 | 50 | 64.5 | 59.8 | ✅ |
| air conditioner 1 | 1,330.5 | 66 | 85.1 | 100 | 8.3 | 141.0 | ✅ |
| air conditioner 2 | 143.3 | 99 | 8.2 | 100 | 100.0 | 1,306.1 | ❌ |
| washing machine | 8.2 | 27 | 0.7 | 50 | 99.2 | 203.9 | ❌ |
| computer | 694.3 | 217 | 17.3 | 15 | 87.6 | 33.3 | ✅ |
| clothes iron | 2.9 | 13 | 0.4 | 100 | 30.4 | 273.9 | ❌ |
| unknown | 4.3 | 11 | 2.4 | 100 | 9.3 | 77.8 | ❌ |
| television | 134.5 | 201 | 2.7 | 20 | 100.0 | 73.6 | ❌ |
| water filter | 556.8 | 41 | 51.8 | 20 | 1.3 | 1.0 | ✅ |
| water motor | 773.3 | 64 | 76.2 | 100 | 0.2 | 1.4 | ✅ |

Excluded: **air conditioner 2** and **television** (data lost at random, so no OFF examples); **washing machine**,
**clothes iron** and **unknown** (only 3–8 hours of data).

![Figure 30: Paired hours per iAWE appliance (blue = used).](figures/iawe_hours.png)

*Figure 30: Paired hours per iAWE appliance (blue = used).*

![Figure 31: One day of cleaned iAWE data: mains and fridge.](figures/iawe_fridge_day.png)

*Figure 31: One day of cleaned iAWE data: mains and fridge.*

![Figure 32: One day of cleaned iAWE data: mains and air conditioner 1.](figures/iawe_ac_day.png)

*Figure 32: One day of cleaned iAWE data: mains and air conditioner 1.*


---

## 6. iAWE results: Seq2Seq and Seq2Point transfer learning

**Setup (notebooks 10 and 11):** chronological 80/20 split per appliance (last 10% of training = validation).

| Approach | What it is | Learning rate |
|---|---|---|
| **Scratch** | random start, trained on iAWE only | 1e-3 |
| **Fine-tuned** | starts from a UK-DALE model, all layers trained on iAWE | 1e-4 |
| **Zero-shot** | UK-DALE fridge model used as is, without iAWE training (fridge only) | – |

Other settings: up to 20 epochs of 20,000 windows, 5,000 validation windows, patience 4, same random seed for
every model. iAWE ON thresholds: fridge 50 W, AC 100 W, computer 15 W, water filter 20 W, water motor 100 W.

### 6.1 Choosing the UK-DALE source model

All 13 UK-DALE models were fine-tuned for 2 epochs on each iAWE appliance; the one with the lowest validation MSE was used.

**Seq2Seq:**

| iAWE appliance | Best source | Val. MSE | 2nd best | Val. MSE | Worst source | Val. MSE |
|---|---|---:|---|---:|---|---:|
| fridge | House 1 fridge freezer | 0.826 | House 2 fridge | 0.836 | House 1 television | 0.962 |
| air conditioner 1 | House 1 television | 0.049 | House 1 dishwasher | 0.058 | House 1 microwave | 0.140 |
| computer | House 5 washer dryer | 1.620 | House 2 dishwasher | 1.676 | House 1 oven | 1.751 |
| water filter | House 5 washer dryer | 0.710 | House 1 fridge freezer | 0.718 | House 2 dishwasher | 0.748 |
| water motor | House 2 kettle | 0.068 | House 1 dishwasher | 0.069 | House 5 fridge freezer | 0.201 |

**Seq2Point:**

| iAWE appliance | Best source | Val. MSE | 2nd best | Val. MSE | Worst source | Val. MSE |
|---|---|---:|---|---:|---|---:|
| fridge | House 5 electric oven | 0.847 | House 2 dishwasher | 0.857 | House 1 oven | 0.991 |
| air conditioner 1 | House 5 washer dryer | 0.063 | House 2 washing machine | 0.072 | House 1 microwave | 0.389 |
| computer | House 1 fridge freezer | 1.543 | House 5 washer dryer | 1.621 | House 1 television | 1.782 |
| water filter | House 2 washing machine | 0.805 | House 2 rice cooker | 0.808 | House 1 fridge freezer | 0.837 |
| water motor | House 2 kettle | 0.033 | House 1 dishwasher | 0.038 | House 5 fridge freezer | 0.135 |

### 6.2 Seq2Seq on iAWE

| Appliance | Approach | UK-DALE source | MAE (W) | RMSE (W) | SAE (%) | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| fridge | Scratch | none | 25.82 | 33.69 | 4.95 | 76.62 | 82.29 | 88.75 | 85.40 |
| fridge | Fine-tuned | House 1 fridge freezer | 25.60 | 33.97 | 2.79 | 76.59 | 88.54 | 79.96 | 84.03 |
| fridge | Zero-shot | House 1 fridge freezer | 28.35 | 36.45 | 10.65 | 69.02 | 84.53 | 73.19 | 78.45 |
| air conditioner 1 | Scratch | none | 35.47 | 130.92 | 2.89 | 97.81 | 80.68 | 99.11 | 88.95 |
| air conditioner 1 | Fine-tuned | House 1 television | 38.77 | 132.50 | 8.57 | 97.58 | 78.59 | 100.00 | 88.01 |
| computer | Scratch | none | 18.38 | 21.14 | 28.00 | 75.21 | 75.21 | 100.00 | 85.85 |
| computer | Fine-tuned | House 5 washer dryer | 18.32 | 21.15 | 28.17 | 75.21 | 75.21 | 100.00 | 85.85 |
| water filter | Scratch | none | 1.38 | 4.82 | 41.05 | 98.85 | 0.00 | 0.00 | 0.00 |
| water filter | Fine-tuned | House 5 washer dryer | 1.31 | 4.48 | 35.22 | 98.80 | 44.07 | 18.93 | 26.48 |
| water motor | Scratch | none | 5.68 | 108.90 | 157.20 | 99.57 | 9.15 | 72.22 | 16.25 |
| water motor | Fine-tuned | House 2 kettle | 3.90 | 109.11 | 46.40 | 99.68 | 9.76 | 53.70 | 16.52 |

**Average over 5 appliances:**

| Approach (5 appliances) | MAE (W) | RMSE (W) | SAE (%) | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Scratch | 17.34 | 59.89 | 46.82 | 89.61 | 49.47 | 72.02 | 55.29 |
| Fine-tuned | 17.58 | 60.24 | 24.23 | 89.57 | 59.24 | 70.52 | 60.18 |

**Confusion counts:**

| Appliance | Approach | TN | FP | FN | TP |
|---|---|---:|---:|---:|---:|
| fridge | Scratch | 13,308 | 23,698 | 13,965 | 110,146 |
| fridge | Fine-tuned | 24,166 | 12,840 | 24,871 | 99,240 |
| fridge | Zero-shot | 20,377 | 16,629 | 33,277 | 90,834 |
| air conditioner 1 | Scratch | 142,112 | 3,367 | 126 | 14,061 |
| air conditioner 1 | Fine-tuned | 141,614 | 3,865 | 0 | 14,187 |
| computer | Scratch | 0 | 20,659 | 0 | 62,662 |
| computer | Fine-tuned | 0 | 20,659 | 0 | 62,662 |
| water filter | Scratch | 66,052 | 0 | 766 | 0 |
| water filter | Fine-tuned | 65,868 | 184 | 621 | 145 |
| water motor | Scratch | 92,357 | 387 | 15 | 39 |
| water motor | Fine-tuned | 92,476 | 268 | 25 | 29 |

**Energy:**

| Appliance | Approach | Actual (Wh) | Estimated (Wh) | Energy error (%) |
|---|---|---:|---:|---:|
| fridge | Scratch | 17,207 | 18,058 | 4.9 |
| fridge | Fine-tuned | 17,207 | 17,688 | 2.8 |
| fridge | Zero-shot | 17,207 | 15,375 | 10.6 |
| air conditioner 1 | Scratch | 40,311 | 39,145 | 2.9 |
| air conditioner 1 | Fine-tuned | 40,311 | 43,765 | 8.6 |
| computer | Scratch | 3,630 | 4,647 | 28.0 |
| computer | Fine-tuned | 3,630 | 4,653 | 28.2 |
| water filter | Scratch | 98 | 138 | 41.1 |
| water filter | Fine-tuned | 98 | 133 | 35.2 |
| water motor | Scratch | 269 | 692 | 157.2 |
| water motor | Fine-tuned | 269 | 394 | 46.4 |

**Training:**

| Appliance | Approach | Source | Best epoch | Epochs run | Val. MSE before training | Best val. MSE |
|---|---|---|---:|---:|---:|---:|
| fridge | Scratch | none | 1 | 5 | 0.964 | 0.939 |
| fridge | Fine-tuned | House 1 fridge freezer | 1 | 5 | 1.060 | 0.826 |
| air conditioner 1 | Scratch | none | 3 | 7 | 0.547 | 0.076 |
| air conditioner 1 | Fine-tuned | House 1 television | 2 | 6 | 0.415 | 0.049 |
| computer | Scratch | none | 1 | 5 | 1.851 | 1.576 |
| computer | Fine-tuned | House 5 washer dryer | 5 | 9 | 1.668 | 1.571 |
| water filter | Scratch | none | 0 | 4 | 0.740 | 0.740 |
| water filter | Fine-tuned | House 5 washer dryer | 13 | 17 | 0.799 | 0.593 |
| water motor | Scratch | none | 0 | 4 | 0.063 | 0.063 |
| water motor | Fine-tuned | House 2 kettle | 0 | 4 | 0.068 | 0.068 |

![Figure 33: Seq2Seq on iAWE: MAE and F1 by approach.](figures/iawe_s2s.png)

*Figure 33: Seq2Seq on iAWE: MAE and F1 by approach.*

![Figure 34: Seq2Seq validation loss per epoch on iAWE (epoch 0 = before training).](figures/iawe_s2s_val.png)

*Figure 34: Seq2Seq validation loss per epoch on iAWE (epoch 0 = before training).*

![Figure 35: Seq2Seq, iAWE air conditioner 1.](figures/iawe_s2s_ac.png)

*Figure 35: Seq2Seq, iAWE air conditioner 1.*

![Figure 36: Seq2Seq, iAWE fridge, including the zero-shot UK-DALE model.](figures/iawe_s2s_fridge.png)

*Figure 36: Seq2Seq, iAWE fridge, including the zero-shot UK-DALE model.*


### 6.3 Seq2Point on iAWE

| Appliance | Approach | UK-DALE source | MAE (W) | RMSE (W) | SAE (%) | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| fridge | Scratch | none | 27.67 | 33.74 | 12.47 | 78.44 | 88.61 | 82.63 | 85.52 |
| fridge | Fine-tuned | House 5 electric oven | 27.67 | 33.95 | 10.17 | 77.20 | 89.13 | 80.18 | 84.42 |
| fridge | Zero-shot | House 1 fridge freezer | 33.97 | 40.23 | 26.90 | 62.92 | 87.21 | 60.78 | 71.63 |
| air conditioner 1 | Scratch | none | 39.72 | 133.78 | 6.94 | 97.44 | 78.32 | 98.39 | 87.21 |
| air conditioner 1 | Fine-tuned | House 5 washer dryer | 38.05 | 136.57 | 0.14 | 98.36 | 85.05 | 98.98 | 91.49 |
| computer | Scratch | none | 18.33 | 21.14 | 26.75 | 75.21 | 75.21 | 100.00 | 85.85 |
| computer | Fine-tuned | House 1 fridge freezer | 19.14 | 21.85 | 32.54 | 75.21 | 75.21 | 100.00 | 85.85 |
| water filter | Scratch | none | 1.43 | 4.83 | 46.48 | 98.85 | 0.00 | 0.00 | 0.00 |
| water filter | Fine-tuned | House 2 washing machine | 1.21 | 4.79 | 20.74 | 98.85 | 0.00 | 0.00 | 0.00 |
| water motor | Scratch | none | 4.65 | 109.58 | 99.84 | 99.67 | 11.93 | 72.22 | 20.47 |
| water motor | Fine-tuned | House 2 kettle | 10.32 | 109.62 | 412.02 | 99.67 | 0.00 | 0.00 | 0.00 |

**Average over 5 appliances:**

| Approach (5 appliances) | MAE (W) | RMSE (W) | SAE (%) | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Scratch | 18.36 | 60.61 | 38.50 | 89.92 | 50.81 | 70.65 | 55.81 |
| Fine-tuned | 19.28 | 61.36 | 95.12 | 89.86 | 49.88 | 55.83 | 52.35 |

**Confusion counts:**

| Appliance | Approach | TN | FP | FN | TP |
|---|---|---:|---:|---:|---:|
| fridge | Scratch | 23,826 | 13,180 | 21,552 | 102,559 |
| fridge | Fine-tuned | 24,872 | 12,134 | 24,600 | 99,511 |
| fridge | Zero-shot | 25,939 | 11,067 | 48,682 | 75,429 |
| air conditioner 1 | Scratch | 141,615 | 3,864 | 229 | 13,958 |
| air conditioner 1 | Fine-tuned | 143,011 | 2,468 | 144 | 14,043 |
| computer | Scratch | 0 | 20,659 | 0 | 62,662 |
| computer | Fine-tuned | 0 | 20,659 | 0 | 62,662 |
| water filter | Scratch | 66,052 | 0 | 766 | 0 |
| water filter | Fine-tuned | 66,052 | 0 | 766 | 0 |
| water motor | Scratch | 92,456 | 288 | 15 | 39 |
| water motor | Fine-tuned | 92,489 | 255 | 54 | 0 |

**Energy:**

| Appliance | Approach | Actual (Wh) | Estimated (Wh) | Energy error (%) |
|---|---|---:|---:|---:|
| fridge | Scratch | 17,207 | 15,061 | 12.5 |
| fridge | Fine-tuned | 17,207 | 15,457 | 10.2 |
| fridge | Zero-shot | 17,207 | 12,578 | 26.9 |
| air conditioner 1 | Scratch | 40,311 | 43,107 | 6.9 |
| air conditioner 1 | Fine-tuned | 40,311 | 40,254 | 0.1 |
| computer | Scratch | 3,630 | 4,602 | 26.8 |
| computer | Fine-tuned | 3,630 | 4,812 | 32.5 |
| water filter | Scratch | 98 | 144 | 46.5 |
| water filter | Fine-tuned | 98 | 118 | 20.7 |
| water motor | Scratch | 269 | 538 | 99.8 |
| water motor | Fine-tuned | 269 | 1,377 | 412.0 |

**Training:**

| Appliance | Approach | Source | Best epoch | Epochs run | Val. MSE before training | Best val. MSE |
|---|---|---|---:|---:|---:|---:|
| fridge | Scratch | none | 1 | 5 | 0.973 | 0.863 |
| fridge | Fine-tuned | House 5 electric oven | 2 | 6 | 0.925 | 0.847 |
| air conditioner 1 | Scratch | none | 8 | 12 | 0.546 | 0.067 |
| air conditioner 1 | Fine-tuned | House 5 washer dryer | 5 | 9 | 0.459 | 0.058 |
| computer | Scratch | none | 2 | 6 | 1.854 | 1.517 |
| computer | Fine-tuned | House 1 fridge freezer | 0 | 4 | 1.543 | 1.543 |
| water filter | Scratch | none | 0 | 4 | 0.823 | 0.823 |
| water filter | Fine-tuned | House 2 washing machine | 6 | 10 | 0.822 | 0.788 |
| water motor | Scratch | none | 0 | 4 | 0.029 | 0.029 |
| water motor | Fine-tuned | House 2 kettle | 0 | 4 | 0.033 | 0.033 |

![Figure 37: Seq2Point on iAWE: MAE and F1 by approach.](figures/iawe_s2p.png)

*Figure 37: Seq2Point on iAWE: MAE and F1 by approach.*

![Figure 38: Seq2Point, iAWE air conditioner 1.](figures/iawe_s2p_ac.png)

*Figure 38: Seq2Point, iAWE air conditioner 1.*

![Figure 39: Seq2Point, iAWE computer.](figures/iawe_s2p_computer.png)

*Figure 39: Seq2Point, iAWE computer.*


### 6.4 Key findings (iAWE, CNNs)

- **Fine-tuning helps Seq2Seq a little:** average SAE 24.2% vs 46.8%, F1 60.2% vs 55.3% (MAE about the same).
- **No average gain for Seq2Point:** the fine-tuned water-motor model failed (SAE 412%, F1 0); but the fine-tuned air conditioner model was the best model of the iAWE study (SAE 0.14%, F1 91.5%).
- **Zero-shot is clearly worse** (fridge MAE 28.35 / 33.97 W vs 25.6–27.7 W), so iAWE training data is needed.
- The best UK-DALE source is often a *different* appliance (e.g. the television for the AC), so pre-training acts as a general starting point.
- The **computer** is predicted ON all the time (TN = 0); the **water filter** and **water motor** are too rarely ON (1.3%, 0.2%) to learn reliably.
- The fridge, AC and computer reach F1 84–91%.

---

## 7. iAWE results: CO and FHMM (earlier notebook)

CO and FHMM were **not** part of the notebook 09–11 iAWE pipeline. The only CO/FHMM results on iAWE come from the
earlier teammate notebook `notebooks/IAWE_cleaning_and_CO_FHMM.ipynb`, which used **NILMTK's `CO` and `FHMMExact`**
with a **different setup**:

| | Earlier CO/FHMM notebook | Seq2Seq / Seq2Point (notebooks 09–11) |
|---|---|---|
| Data period | 13 Jul – 4 Aug 2013 (rows where *all* meters were valid) | full recording per appliance |
| Resolution | 1 minute (31,681 readings) | 6 seconds |
| Split | 70% train / 30% test (9,505 test readings) | 80% train / 20% test per appliance |
| Appliances | all 9 meters modelled together | 5 usable appliances, one model each |
| ON threshold | 10% of the appliance's maximum test power | fixed per appliance (Section 6) |

⚠️ Because the data, period, resolution, split and thresholds differ, **these numbers cannot be compared directly with
Section 6.** ("wet appliance" is meter 11, called *water filter* in notebook 09.)

**CO on iAWE:**

| Appliance | MAE (W) | RMSE (W) | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) | Energy error (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| fridge | 45.62 | 59.06 | 53.4 | 77.7 | 56.6 | 65.5 | 15.9 |
| air conditioner 1 | 81.47 | 317.34 | 93.8 | 64.1 | 82.2 | 72.0 | 11.3 |
| air conditioner 2 | 170.08 | 355.72 | 64.0 | 13.0 | 84.0 | 22.5 | 122.0 |
| washing machine | 116.49 | 179.00 | 52.3 | 0.3 | 35.9 | 0.6 | 13,246.6 |
| computer | 24.72 | 32.95 | 49.2 | 41.4 | 60.7 | 49.2 | 109.3 |
| clothes iron | 69.88 | 206.91 | 87.2 | 0.3 | 36.4 | 0.7 | 12,764.0 |
| unknown | 0.00 | 0.00 | 100.0 | 0.0 | 0.0 | 0.0 | – |
| television | 40.51 | 54.30 | 44.6 | 14.9 | 58.2 | 23.7 | 289.6 |
| wet appliance (water filter) | 18.33 | 25.13 | 40.7 | 1.8 | 65.4 | 3.4 | 2,324.9 |

**FHMM on iAWE:**

| Appliance | MAE (W) | RMSE (W) | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) | Energy error (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| fridge | 35.57 | 51.52 | 63.4 | 80.7 | 69.9 | 74.9 | 6.0 |
| air conditioner 1 | 47.77 | 254.11 | 97.5 | 94.9 | 78.5 | 85.9 | 20.2 |
| air conditioner 2 | 68.41 | 252.29 | 96.2 | 67.7 | 74.9 | 71.1 | 18.0 |
| washing machine | 146.87 | 174.80 | 29.4 | 0.4 | 66.7 | 0.8 | 16,794.5 |
| computer | 14.65 | 17.90 | 40.5 | 40.5 | 100.0 | 57.6 | 6.7 |
| clothes iron | 122.16 | 274.25 | 80.2 | 0.2 | 27.3 | 0.3 | 22,418.1 |
| unknown | 65.36 | 237.63 | 92.4 | 0.0 | 0.0 | 0.0 | – |
| television | 46.52 | 58.23 | 36.4 | 11.3 | 48.3 | 18.3 | 326.0 |
| wet appliance (water filter) | 7.46 | 9.58 | 39.2 | 1.6 | 62.7 | 3.2 | 866.0 |

**Overall (all 9 appliances):** CO F1 26.4%, accuracy 65.0%; FHMM F1 34.7%, accuracy 63.9%.

For orientation only, the appliances that appear in both studies:

| Appliance | CO MAE / F1 | FHMM MAE / F1 | Seq2Seq MAE / F1 (lowest-MAE model) | Seq2Point MAE / F1 (lowest-MAE model) |
|---|---:|---:|---:|---:|
| fridge | 45.6 W / 65.5% | 35.6 W / 74.9% | 25.6 W / 84.0% (fine-tuned) | 27.7 W / 85.5% (scratch) |
| air conditioner 1 | 81.5 W / 72.0% | 47.8 W / 85.9% | 35.5 W / 89.0% (scratch) | 38.0 W / 91.5% (fine-tuned) |
| computer | 24.7 W / 49.2% | 14.6 W / 57.6% | 18.3 W / 85.8% (fine-tuned) | 18.3 W / 85.8% (scratch) |
| water filter | 18.3 W / 3.4% | 7.5 W / 3.2% | 1.3 W / 26.5% (fine-tuned) | 1.2 W / 0.0% (fine-tuned) |

The direction matches UK-DALE (CNNs ahead of FHMM, FHMM ahead of CO), but for a fair iAWE comparison, CO and FHMM
would need to be rerun on `iawe_cleaned_6s.h5` with the same split and thresholds.

---

## 8. Conclusions and limitations

**Conclusions**

1. On UK-DALE, the CNN models (Seq2Seq, Seq2Point) outperform CO and FHMM on almost every appliance and metric.
2. Seq2Seq is slightly better than Seq2Point on this data (MAE 10.00 vs 11.34 W, F1 66.4% vs 63.5%).
3. Both CNNs reach errors in the range reported by Zhang et al. (2018).
4. How the training windows are sampled matters a lot for rarely used appliances (the Seq2Point fix gave a 4–6× lower MAE).
5. On iAWE, CNN NILM works for the fridge, AC and computer (F1 84–91%). UK-DALE pre-training gives a modest gain for Seq2Seq and none on average for Seq2Point; zero-shot transfer is clearly worse.

**Limitations**

- Within-house testing (same house for training and testing); a cross-house test would be harder and more realistic.
- Fixed ON thresholds; the 1 W fridge threshold lowers classification scores for regression models.
- Rarely used appliances (House 1 oven, iAWE water filter and motor) are not learned reliably.
- The iAWE test periods are short (≈ 5–11 days per appliance).
- The iAWE CO/FHMM results come from a different setup (Section 7).
- Houses 1 and 2 FHMM values are stored to the precision of the saved notebook output.

---

## 9. Files and notebooks

| Notebook | Purpose | Outputs |
|---|---|---|
| 01_dataset_exploration | explore raw UK-DALE | – |
| 02_data_selection | choose houses, appliances, periods | – |
| 03_fundamental_data_cleaning | clean UK-DALE to 6 s | `data/processed/ukdale_fundamental_cleaned_6s.h5` |
| 04_CO_preparation | CO model and evaluation | `results/co_metrics.csv`, `co_energy_comparison.csv` |
| 05_fhmm_ukdale | FHMM development | – |
| 06_fhmm_evalutaion_metrics | FHMM on 13 appliances | `results/final_fhmm_results*.csv` |
| 07_seq2seq_ukdale | Seq2Seq training and testing | `results/seq2seq_*.csv`, `results/seq2seq_models/` |
| 08_seq2point_ukdale | Seq2Point training and testing | `results/seq2point_*.csv`, `results/seq2point_models/` |
| 09_iawe_cleaning | clean iAWE to 6 s | `data/processed/iawe_cleaned_6s.h5`, `results/iawe_cleaning_summary.csv` |
| 10_seq2seq_transfer_ukdale_to_iawe | Seq2Seq scratch / fine-tuned / zero-shot | `results/iawe_seq2seq_*.csv` |
| 11_seq2point_transfer_ukdale_to_iawe | Seq2Point scratch / fine-tuned / zero-shot | `results/iawe_seq2point_*.csv` |
| IAWE_cleaning_and_CO_FHMM (earlier) | NILMTK CO and FHMM on iAWE | results in the notebook output only |

Model checkpoints (`*.pt`, ≈ 125 MB each) are not stored in Git; rerunning notebooks 07, 08, 10 and 11 recreates them.

### Appendix: full per-appliance tables (UK-DALE)

**CO**

| House | Appliance | MAE (W) | RMSE (W) | SAE (%) |
|---|---|---:|---:|---:|
| 1 | dishwasher | 79.93 | 303.95 | 91.5 |
| 1 | fridge freezer | 93.14 | 171.74 | 189.0 |
| 1 | microwave | 71.59 | 213.20 | 1,590.8 |
| 1 | oven | 15.13 | 23.52 | 331.1 |
| 1 | television | 80.17 | 175.60 | 411.4 |
| 2 | dishwasher | 66.37 | 243.54 | 55.6 |
| 2 | fridge | 53.90 | 124.03 | 70.5 |
| 2 | kettle | 24.70 | 189.02 | 17.3 |
| 2 | rice cooker | 45.56 | 99.75 | 1,349.8 |
| 2 | washing machine | 73.18 | 242.62 | 465.9 |
| 5 | fridge freezer | 173.76 | 301.93 | 337.6 |
| 5 | washer dryer | 294.45 | 425.09 | 469.9 |
| 5 | electric oven | 84.41 | 410.11 | 218.8 |

**FHMM**

| House | Appliance | MAE (W) | RMSE (W) | SAE (%) | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) | TN | FP | FN | TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | dishwasher | 60.36 | 308.00 | 136.07 | 81.69 | 14.37 | 87.34 | 24.69 | 3,282,148 | 745,761 | 18,144 | 125,188 |
| 1 | fridge freezer | 37.98 | 64.27 | 61.44 | 61.11 | 60.88 | 23.59 | 34.00 | 2,131,085 | 268,502 | 1,353,799 | 417,855 |
| 1 | microwave | 9.95 | 121.10 | 207.70 | 99.34 | 25.04 | 88.02 | 38.98 | 4,134,845 | 26,385 | 1,199 | 8,812 |
| 1 | oven | 1.18 | 16.43 | 12.90 | 99.93 | 0.00 | 0.00 | 0.00 | 4,168,226 | 1,302 | 1,713 | 0 |
| 1 | television | 20.62 | 44.60 | 94.60 | 82.32 | 47.37 | 95.51 | 63.33 | 2,796,575 | 707,721 | 29,922 | 637,023 |
| 2 | dishwasher | 18.18 | 114.26 | 39.42 | 88.53 | 19.30 | 92.75 | 31.95 | 259,720 | 34,084 | 637 | 8,151 |
| 2 | fridge | 39.99 | 47.38 | 17.30 | 100.00 | 100.00 | 100.00 | 100.00 | 0 | 0 | 0 | 302,592 |
| 2 | kettle | 2.22 | 72.48 | 2.32 | 99.94 | 95.70 | 94.92 | 95.31 | 300,562 | 83 | 99 | 1,848 |
| 2 | rice cooker | 11.69 | 68.43 | 348.54 | 97.23 | 16.58 | 99.70 | 28.43 | 292,555 | 8,369 | 5 | 1,663 |
| 2 | washing machine | 20.59 | 185.03 | 19.23 | 97.78 | 11.33 | 13.86 | 12.47 | 295,387 | 3,750 | 2,976 | 479 |
| 5 | fridge freezer | 43.34 | 68.87 | 8.60 | 60.65 | 42.41 | 38.11 | 40.15 | 180,411 | 68,106 | 81,465 | 50,163 |
| 5 | washer dryer | 120.82 | 318.88 | 97.65 | 83.74 | 16.37 | 45.66 | 24.10 | 308,531 | 50,127 | 11,677 | 9,810 |
| 5 | electric oven | 83.40 | 358.26 | 208.82 | 78.84 | 8.73 | 97.70 | 16.02 | 292,022 | 80,267 | 181 | 7,675 |

**Seq2Seq**

| House | Appliance | MAE (W) | RMSE (W) | SAE (%) | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) | TN | FP | FN | TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | dishwasher | 17.08 | 101.31 | 25.23 | 97.47 | 57.86 | 97.03 | 72.49 | 3,926,630 | 101,279 | 4,260 | 139,072 |
| 1 | fridge freezer | 11.44 | 26.69 | 1.76 | 59.01 | 50.89 | 99.92 | 67.43 | 690,991 | 1,708,596 | 1,396 | 1,770,258 |
| 1 | microwave | 3.49 | 36.30 | 20.54 | 99.33 | 26.38 | 99.13 | 41.67 | 4,133,529 | 27,701 | 87 | 9,924 |
| 1 | oven | 6.19 | 9.16 | 133.33 | 99.96 | 0.00 | 0.00 | 0.00 | 4,169,528 | 0 | 1,713 | 0 |
| 1 | television | 9.96 | 20.51 | 17.59 | 95.63 | 82.49 | 92.23 | 87.09 | 3,373,691 | 130,605 | 51,808 | 615,137 |
| 2 | dishwasher | 6.90 | 45.33 | 10.21 | 99.02 | 76.08 | 96.77 | 85.18 | 291,130 | 2,674 | 284 | 8,504 |
| 2 | fridge | 10.37 | 28.89 | 6.77 | 99.97 | 100.00 | 99.97 | 99.99 | 0 | 0 | 89 | 302,503 |
| 2 | kettle | 3.53 | 44.96 | 1.72 | 99.65 | 64.76 | 99.85 | 78.56 | 299,587 | 1,058 | 3 | 1,944 |
| 2 | rice cooker | 2.13 | 16.97 | 35.08 | 99.44 | 49.68 | 98.98 | 66.16 | 299,252 | 1,672 | 17 | 1,651 |
| 2 | washing machine | 5.16 | 46.16 | 7.00 | 99.08 | 55.79 | 95.05 | 70.31 | 296,535 | 2,602 | 171 | 3,284 |
| 5 | fridge freezer | 10.19 | 20.90 | 7.15 | 63.77 | 48.86 | 99.78 | 65.60 | 111,065 | 137,452 | 291 | 131,337 |
| 5 | washer dryer | 21.34 | 84.87 | 0.28 | 95.28 | 54.53 | 99.32 | 70.41 | 340,866 | 17,792 | 147 | 21,340 |
| 5 | electric oven | 22.21 | 109.27 | 0.88 | 97.26 | 42.43 | 91.33 | 57.94 | 362,555 | 9,734 | 681 | 7,175 |

**Seq2Point**

| House | Appliance | MAE (W) | RMSE (W) | SAE (%) | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) | TN | FP | FN | TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | dishwasher | 26.30 | 153.13 | 21.67 | 97.21 | 55.53 | 94.01 | 69.82 | 3,920,014 | 107,895 | 8,585 | 134,747 |
| 1 | fridge freezer | 11.96 | 27.69 | 4.09 | 71.33 | 59.74 | 99.71 | 74.71 | 1,209,116 | 1,190,471 | 5,225 | 1,766,429 |
| 1 | microwave | 5.69 | 45.32 | 59.08 | 98.64 | 14.89 | 98.62 | 25.87 | 4,104,791 | 56,439 | 138 | 9,873 |
| 1 | oven | 5.95 | 9.40 | 128.36 | 99.96 | 0.00 | 0.00 | 0.00 | 4,169,528 | 0 | 1,713 | 0 |
| 1 | television | 11.93 | 25.96 | 29.15 | 92.09 | 68.92 | 92.00 | 78.80 | 3,227,544 | 276,752 | 53,331 | 613,614 |
| 2 | dishwasher | 9.19 | 55.82 | 17.40 | 99.40 | 85.99 | 94.81 | 90.19 | 292,447 | 1,357 | 456 | 8,332 |
| 2 | fridge | 7.93 | 26.90 | 5.01 | 99.38 | 100.00 | 99.38 | 99.69 | 0 | 0 | 1,872 | 300,720 |
| 2 | kettle | 3.83 | 47.19 | 8.59 | 99.37 | 50.70 | 99.79 | 67.24 | 298,756 | 1,889 | 4 | 1,943 |
| 2 | rice cooker | 2.24 | 18.89 | 25.55 | 99.33 | 45.18 | 98.56 | 61.96 | 298,929 | 1,995 | 24 | 1,644 |
| 2 | washing machine | 5.70 | 54.17 | 6.96 | 98.98 | 53.50 | 83.85 | 65.32 | 296,619 | 2,518 | 558 | 2,897 |
| 5 | fridge freezer | 10.17 | 21.48 | 9.35 | 57.39 | 44.82 | 99.82 | 61.86 | 86,764 | 161,753 | 235 | 131,393 |
| 5 | washer dryer | 25.52 | 93.33 | 2.72 | 94.01 | 48.54 | 98.70 | 65.07 | 336,174 | 22,484 | 280 | 21,207 |
| 5 | electric oven | 21.00 | 111.35 | 10.54 | 97.94 | 50.15 | 93.33 | 65.24 | 365,000 | 7,289 | 524 | 7,332 |
