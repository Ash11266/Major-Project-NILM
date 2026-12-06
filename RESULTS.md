# Results: NILM on UK-DALE and iAWE

All results of the simulations in this project, collected from the CSV files in [`results/`](results/).
Four disaggregation methods were tested on UK-DALE (13 appliances in 3 houses), and the two deep-learning
methods were then transferred to the Indian iAWE dataset (5 appliances).

**Contents**

1. [Experimental setup](#1-experimental-setup)
2. [UK-DALE: comparison of all four methods](#2-uk-dale-comparison-of-all-four-methods)
3. [UK-DALE: comparison with Zhang et al. (2018)](#3-uk-dale-comparison-with-zhang-et-al-2018)
4. [iAWE: data cleaning](#4-iawe-data-cleaning)
5. [iAWE: transfer learning from UK-DALE](#5-iawe-transfer-learning-from-uk-dale)
6. [Conclusions and limitations](#6-conclusions-and-limitations)
7. [Appendix: full per-method tables](#7-appendix-full-per-method-tables)

---

## 1. Experimental setup

| | UK-DALE | iAWE |
|---|---|---|
| Data | cleaned UK-DALE, 6-second readings | raw iAWE (1 Hz) cleaned and resampled to 6 s (notebook 09) |
| Houses / appliances | House 1: dishwasher, fridge-freezer, microwave, oven, television<br>House 2: dishwasher, fridge, kettle, rice cooker, washing machine<br>House 5: fridge-freezer, washer-dryer, electric oven | one house: fridge, air conditioner 1, computer, water filter, water motor |
| Train / test split | chronological, first 80% train, last 20% test, per house | chronological, first 80% train, last 20% test, per appliance |
| Test size | House 1: 4,171,241 readings (≈ 290 days)<br>House 2: 302,592 (≈ 21 days)<br>House 5: 380,145 (≈ 26 days) | 66,818 to 161,117 readings per appliance (≈ 5 to 11 days) |
| Validation | Seq2Seq / Seq2Point: last 10% of the training period, used for early stopping | same |

**Methods**

| Method | Notebook | Summary |
|---|---|---|
| CO (Combinatorial Optimisation) | 04 | chooses the combination of appliance states whose total best matches the mains reading |
| FHMM (Factorial Hidden Markov Model) | 05, 06 | one HMM per appliance (states from power thresholds), decoded jointly with a factorised Viterbi algorithm |
| Seq2Seq CNN | 07 | Zhang et al. (2018) network: 5 convolution layers + dense layer; a 599-reading (≈ 1 hour) mains window → the appliance's power over the whole window. Test predictions are averaged over overlapping windows (stride 60). |
| Seq2Point CNN | 08 | same network, but predicts only the midpoint of the window; one window per test reading |

Seq2Seq and Seq2Point train one model per appliance: up to 10 epochs of 100,000 random windows, early stopping
with patience 3, learning rate 1e-3, batch size 256. Half of each epoch's windows contain appliance activity.

**Metrics**

| Metric | Meaning | Better |
|---|---|---|
| MAE (W) | mean absolute error of the estimated power | lower |
| RMSE (W) | root mean squared error (penalises large errors more) | lower |
| SAE (%) | signal aggregate error: \|estimated energy − actual energy\| / actual energy over the test period | lower |
| Accuracy, Precision, Recall, F1 (%) | ON/OFF classification: the appliance counts as ON above a threshold (UK-DALE: 1 W for fridges and fridge-freezers, 50 W for all others; iAWE: see section 4) | higher |
| TN / FP / FN / TP | confusion-matrix counts behind the classification metrics | |

CO was evaluated with regression metrics only, so it has no classification scores.

---

## 2. UK-DALE: comparison of all four methods

### 2.1 Overall averages (13 appliances)

| Method | MAE (W) | RMSE (W) | SAE (%) | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| CO | 88.95 | 224.93 | 430.69 | – | – | – | – |
| FHMM | 36.18 | 137.54 | 96.51 | 87.01 | 35.24 | 67.47 | 39.19 |
| Seq2Seq | 10.00 | 45.49 | 20.58 | 92.68 | 54.60 | 89.95 | 66.37 |
| Seq2Point | 11.34 | 53.12 | 25.27 | 92.70 | 52.15 | 88.66 | 63.52 |

### 2.2 MAE per appliance (W, lower is better; best in bold)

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
| | **Average** | 88.95 | 36.18 | **10.00** | 11.34 |

### 2.3 SAE per appliance (%, lower is better; best in bold)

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
| 2 | washing machine | 465.9 | 19.2 | 7.0 | **7.0** |
| 5 | fridge freezer | 337.6 | 8.6 | **7.1** | 9.3 |
| 5 | washer dryer | 469.9 | 97.6 | **0.3** | 2.7 |
| 5 | electric oven | 218.8 | 208.8 | **0.9** | 10.5 |
| | **Average** | 430.7 | 96.5 | **20.6** | 25.3 |

### 2.4 F1 per appliance (%, higher is better; best in bold)

| House | Appliance | FHMM | Seq2Seq | Seq2Point |
|---|---|---:|---:|---:|
| 1 | dishwasher | 24.7 | **72.5** | 69.8 |
| 1 | fridge freezer | 34.0 | 67.4 | **74.7** |
| 1 | microwave | 39.0 | **41.7** | 25.9 |
| 1 | oven | 0.0 | 0.0 | 0.0 |
| 1 | television | 63.3 | **87.1** | 78.8 |
| 2 | dishwasher | 32.0 | 85.2 | **90.2** |
| 2 | fridge | **100.0** | 100.0 | 99.7 |
| 2 | kettle | **95.3** | 78.6 | 67.2 |
| 2 | rice cooker | 28.4 | **66.2** | 62.0 |
| 2 | washing machine | 12.5 | **70.3** | 65.3 |
| 5 | fridge freezer | 40.1 | **65.6** | 61.9 |
| 5 | washer dryer | 24.1 | **70.4** | 65.1 |
| 5 | electric oven | 16.0 | 57.9 | **65.2** |
| | **Average** | 39.2 | **66.4** | 63.5 |

### 2.5 Findings

- **The deep-learning methods are far more accurate than the classical ones.** Seq2Seq cuts the average MAE from
  88.95 W (CO) and 36.18 W (FHMM) to 10.00 W, and the energy error (SAE) from 431% and 97% to 21%.
- **Seq2Seq is the best method overall**, slightly ahead of Seq2Point: it has the lowest MAE on 8 of 13
  appliances and the highest average F1 (66.4% vs 63.5%). The gap between the two is small.
- **FHMM still wins on two short, high-power appliances:** House 1 oven (MAE 1.18 W) and House 2 kettle (F1 95.3%).
- **House 1 oven defeats every method.** It is ON for only 0.04% of the test period (1,713 readings), so no model
  detects it (F1 = 0) and the deep models overestimate its energy (SAE ≈ 130%).
- **Fridge-freezers in Houses 1 and 5 have low classification accuracy (57–71%) for the deep models** although
  their regression is good (SAE 2–9%). This comes from the 1 W ON threshold: small non-zero predictions while
  the compressor is off count as "ON".
- **Microwave precision is low for all methods (15–26%)**: the microwave is rarely used, and small false
  activations outnumber the real ones.

---

## 3. UK-DALE: comparison with Zhang et al. (2018)

Zhang et al. report MAE and SAE (as a fraction, not %) for five UK-DALE appliances. Our values for the same
appliances are taken from House 2, except the microwave, which is only metered in House 1 in our selection.

| Appliance | Seq2Point MAE (ours) | Seq2Point MAE (paper) | Seq2Seq MAE (ours) | Seq2Seq MAE (paper) | Seq2Point SAE (ours) | Seq2Point SAE (paper) | Seq2Seq SAE (ours) | Seq2Seq SAE (paper) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Kettle (H2) | 3.83 | 7.44 | 3.53 | 9.22 | 0.086 | 0.069 | 0.017 | 0.309 |
| Microwave (H1) | 5.69 | 8.66 | 3.49 | 13.62 | 0.591 | 0.486 | 0.205 | 0.205 |
| Fridge (H2) | 7.93 | 20.89 | 10.37 | 24.49 | 0.050 | 0.121 | 0.068 | 0.373 |
| Dishwasher (H2) | 9.19 | 27.70 | 6.90 | 32.52 | 0.174 | 0.645 | 0.102 | 0.779 |
| Washing machine (H2) | 5.70 | 12.66 | 5.16 | 10.15 | 0.070 | 0.284 | 0.070 | 0.453 |
| **Average** | **6.47** | 15.47 | **5.89** | 18.00 | **0.194** | 0.321 | **0.092** | 0.424 |

Our MAE is lower than the paper's for every appliance with both networks. Seq2Point SAE is slightly worse
than the paper for the kettle and the microwave.

**The comparison is not like-for-like.** The paper trains on other houses and tests on House 2, which the
model has never seen. Here every model is trained and tested on different periods of the **same** house,
which is an easier task. The numbers show that the implementation performs in the expected range, not that
it outperforms the paper.

**Seq2Point sampling fix.** A first version of notebook 08 chose training windows so that half had the
appliance ON *at the midpoint*. For rarely used appliances this showed the network ON far more often than in
reality (50% instead of 0.04–0.8%), and it over-predicted. Changing the rule to "the appliance is ON somewhere
in the window" (the Seq2Seq rule) fixed this:

| Appliance | MAE before fix | MAE after fix | SAE before fix | SAE after fix |
|---|---:|---:|---:|---:|
| Kettle (H2) | 16.54 | 3.83 | 0.726 | 0.086 |
| Microwave (H1) | 32.28 | 5.69 | 7.325 | 0.591 |

---

## 4. iAWE: data cleaning

Notebook 09 converts the raw iAWE recording (≈ 73 days, 24 May – 5 Aug 2013) to the same 6-second format as
UK-DALE: sensor faults removed (negative values and the 32,767 W fault value), the two mains phases summed,
gaps of up to 5 minutes interpolated. The air conditioner 1 meter only logs while the AC is running, so its
missing readings are filled with 0 W.

| Appliance | Paired hours | ON threshold (W) | Time ON (%) | Mean power (W) | Used | Reason if not used |
|---|---:|---:|---:|---:|:---:|---|
| fridge | 1,342.6 | 50 | 64.5 | 59.8 | ✅ | |
| air conditioner 1 | 1,330.5 | 100 | 8.3 | 141.0 | ✅ | |
| computer | 694.3 | 15 | 87.6 | 33.3 | ✅ | |
| water filter | 556.8 | 20 | 1.3 | 1.0 | ✅ | |
| water motor | 773.3 | 100 | 0.2 | 1.4 | ✅ | |
| air conditioner 2 | 143.3 | 100 | 100.0 | 1,306.1 | ❌ | data lost at random, no OFF readings |
| television | 134.5 | 20 | 100.0 | 73.6 | ❌ | data lost at random, no OFF readings |
| washing machine | 8.2 | 50 | 99.2 | 203.9 | ❌ | too little data |
| clothes iron | 2.9 | 100 | 30.4 | 273.9 | ❌ | too little data |
| unknown | 4.3 | 100 | 9.3 | 77.8 | ❌ | too little data |

---

## 5. iAWE: transfer learning from UK-DALE

Each iAWE appliance was modelled in up to three ways and tested on the same iAWE test period (notebooks 10 and 11):

- **Scratch:** trained on iAWE only (learning rate 1e-3).
- **Fine-tuned:** starts from a UK-DALE model and is trained further on iAWE (learning rate 1e-4). The UK-DALE
  starting model was chosen by fine-tuning all 13 UK-DALE models for 2 epochs and keeping the one with the
  lowest iAWE validation loss.
- **Zero-shot:** a UK-DALE fridge model used as is, without iAWE training (fridge only, the one appliance both
  datasets share).

Training: up to 20 epochs of 20,000 windows, early stopping with patience 4, same random seed for every model.

### 5.1 Seq2Seq on iAWE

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

Average over the 5 appliances:

| Approach (5 appliances) | MAE (W) | RMSE (W) | SAE (%) | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fine-tuned | 17.58 | 60.24 | 24.23 | 89.57 | 59.24 | 70.52 | 60.18 |
| Scratch | 17.34 | 59.89 | 46.82 | 89.61 | 49.47 | 72.02 | 55.29 |

### 5.2 Seq2Point on iAWE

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

Average over the 5 appliances:

| Approach (5 appliances) | MAE (W) | RMSE (W) | SAE (%) | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fine-tuned | 19.28 | 61.36 | 95.12 | 89.86 | 49.88 | 55.83 | 52.35 |
| Scratch | 18.36 | 60.61 | 38.50 | 89.92 | 50.81 | 70.65 | 55.81 |

### 5.3 Findings

- **Fine-tuning gives a small gain for Seq2Seq, none for Seq2Point.** Fine-tuned Seq2Seq has a better average SAE
  (24.2% vs 46.8%) and F1 (60.2% vs 55.3%) than scratch, with almost the same MAE. For Seq2Point, scratch is better
  on average; the fine-tuned water motor model fails (SAE 412%, F1 0).
- **The best result per appliance is mixed:** fine-tuning helps the air conditioner (Seq2Point SAE 0.1%, F1 91.5%),
  water filter and water motor (Seq2Seq), while scratch is as good or better for the fridge and computer.
- **Zero-shot transfer is clearly worse than training on iAWE** (fridge MAE 28.3–34.0 W vs 25.6–27.7 W), so the two
  datasets differ enough that iAWE training data is needed.
- **The UK-DALE starting model that worked best was usually not the "same" appliance** (e.g. the House 1 television
  for the AC, the House 5 washer-dryer for the water filter). Pre-training helps mostly as a general starting point.
- **Computer:** every model predicts it as always ON (TN = 0, accuracy = the share of ON readings, 75.2%); the
  computer rarely drops below its 15 W threshold, and the models do not detect these OFF periods.
- **Water filter and water motor** are almost always OFF (1.3% and 0.2% ON) and consume little energy, so their
  classification scores are low and their SAE values are large relative percentages of very small energies.
- Validation loss stopped improving within 0–5 epochs for most iAWE models: the iAWE training sets are small
  (≈ 2 to 6 weeks of data per appliance).

---

## 6. Conclusions and limitations

**Conclusions**

1. On UK-DALE, the CNN methods (Seq2Seq, Seq2Point) outperform CO and FHMM on almost every appliance and metric,
   by a factor of about 3.6 in MAE over FHMM and 9 over CO.
2. Seq2Seq is slightly better than Seq2Point on this data (average MAE 10.00 vs 11.34 W, F1 66.4% vs 63.5%).
3. Both networks reach errors in the range reported by Zhang et al. (2018) for the same appliances.
4. On iAWE, both networks give useful estimates for the fridge, air conditioner and computer (F1 84–91%).
   Pre-training on UK-DALE helps Seq2Seq a little and Seq2Point not at all on average; a UK-DALE model used
   without iAWE training is clearly worse.

**Limitations**

- Within-house test: every model is tested on later data from the same house it was trained on. A cross-house
  test (train on some houses, test on an unseen one) would be harder and more realistic.
- The ON thresholds are fixed per appliance; the 1 W fridge threshold strongly lowers classification accuracy for
  regression models. A threshold tuned on validation data would give fairer classification scores.
- House 1 oven (UK-DALE) and the iAWE water filter and water motor are used too rarely to be learned reliably.
- Houses 1 and 2 FHMM values are stored to the precision of the saved notebook output (see
  [`results/final_fhmm_results.csv`](results/final_fhmm_results.csv)).
- The iAWE test periods are short (5–11 days per appliance), so iAWE results vary more between runs.

---

## 7. Appendix: full per-method tables

### 7.1 CO (UK-DALE)

| House | Appliance | MAE (W) | RMSE (W) | SAE (%) | Actual energy (kWh) | Estimated energy (kWh) |
|---|---|---:|---:|---:|---:|---:|
| 1 | dishwasher | 79.93 | 303.95 | 91.5 | 296.1 | 566.9 |
| 1 | fridge freezer | 93.14 | 171.74 | 189.0 | 280.3 | 810.0 |
| 1 | microwave | 71.59 | 213.20 | 1,590.8 | 29.9 | 505.6 |
| 1 | oven | 15.13 | 23.52 | 331.1 | 26.9 | 116.1 |
| 1 | television | 80.17 | 175.60 | 411.4 | 123.8 | 633.2 |
| 2 | dishwasher | 66.37 | 243.54 | 55.6 | 20.6 | 32.1 |
| 2 | fridge | 53.90 | 124.03 | 70.5 | 20.0 | 34.1 |
| 2 | kettle | 24.70 | 189.02 | 17.3 | 10.0 | 11.7 |
| 2 | rice cooker | 45.56 | 99.75 | 1,349.8 | 1.7 | 24.2 |
| 2 | washing machine | 73.18 | 242.62 | 465.9 | 6.4 | 36.2 |
| 5 | fridge freezer | 173.76 | 301.93 | 337.6 | 23.7 | 103.5 |
| 5 | washer dryer | 294.45 | 425.09 | 469.9 | 33.0 | 188.4 |
| 5 | electric oven | 84.41 | 410.11 | 218.8 | 21.7 | 69.1 |

### 7.2 FHMM (UK-DALE)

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

### 7.3 Seq2Seq (UK-DALE)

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

### 7.4 Seq2Point (UK-DALE)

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

### 7.5 Source files

| File | Content |
|---|---|
| `results/co_metrics.csv`, `results/co_energy_comparison.csv` | CO |
| `results/final_fhmm_results.csv`, `results/final_fhmm_results_with_average.csv` | FHMM |
| `results/seq2seq_metrics.csv`, `seq2seq_overall_scores.csv`, `seq2seq_energy_comparison.csv`, `seq2seq_training_summary.csv` | Seq2Seq on UK-DALE |
| `results/seq2point_metrics.csv`, `seq2point_overall_scores.csv`, `seq2point_energy_comparison.csv`, `seq2point_training_summary.csv` | Seq2Point on UK-DALE |
| `results/method_comparison_all_methods.csv` | MAE, RMSE and SAE of all four methods in one table |
| `results/iawe_cleaning_summary.csv` | iAWE appliance usability |
| `results/iawe_seq2seq_*.csv`, `results/iawe_seq2point_*.csv` | iAWE transfer metrics, source screening, energy and training summaries |
