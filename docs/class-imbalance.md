# Predicting the contamination class from particle profiles only

Inputs: the 72-hour × 50-level WaComM particle profile of each sample and its
depth mask. MPN and CLASS are used only as labels. All numbers below are
reproduced by:

```bash
tools/analyze-class-dataset.py                 # section 1
tools/benchmark-class-imbalance.py             # sections 3-5 → report.json
```

[`report.json`](../data/outputs/class-imbalance/report.json) holds every metric, confusion matrix and decision
rule, plus provenance (code hashes, package versions, data fingerprint). The
numbers here come from the Linux server run (`.venv-full`: scikit-learn 1.9.1,
torch 2.15 CPU, aeon 1.6). That run includes the thesis CNN and MiniRocket.

## 1. The dataset

| | |
|---|---|
| samples / sampling days / areas | 1017 / 257 / 24 (median 3 samples per day, max 17) |
| stored CLASS 0–5 | 241 / 617 / 100 / 43 / 14 / 2 |
| regulatory class A ≤230 / B ≤4600 / C >4600 | 858 (84.4%) / 143 (14.1%) / 16 (1.6%) |
| MPN values | discrete. 67 (490 samples) and 18 (237) are the laboratory's reporting floor |
| wet levels (mask = 1) | median 31 of 51 (range 8–51). 1.3% of wet cells are archive gaps |
| profiles with no particles in 72 h | 141 (14%). 31% of all sample-hours are zero |
| profiles with an identical copy | 526 in 208 groups; **52 groups have conflicting CLASS** |
| days with at least one exceedance | 80; on those days 44% of samples exceed |

Findings that shape the method:

- **Class 0 is a reporting artefact, not contamination.** 222 of the 241
  class-0 samples are from 2023, when results below detection began to be
  reported as 18 instead of 67. In 2023 there are only 28 class-1 samples.
  Particles cannot predict how the laboratory reported a result.
- **Classes 4 and 5 are almost empty.** There are 16 samples in total, and
  class 5 has 2, both from 2022. Six classes cannot be learned or validated, so
  the primary target is the regulatory **A / B / C**: class 0+1, 2+3 and 4+5
  (Reg. (EU) 2019/627 limits 230 and 4600).
- **Identical inputs carry different labels.** Samples taken at the same site
  and hour share one profile. In 52 such groups the labels disagree, which sets
  a hard ceiling on accuracy. A random split puts copies on both sides and
  inflates scores. Validation must group by time.
- **Exceedances cluster in time.** Samples from the same day are not
  independent, so folds are grouped by ISO week.
- **The univariate signal is very weak and unstable.** Mean particles over
  72 h has Spearman ρ = 0.01 against log MPN. Its AUC for CLASS ≥ 2 is 0.61 in
  2021, 0.50 in 2022, 0.63 in 2023 and **0.40 in 2024** (inverted). The class
  medians do not differ (Kruskal–Wallis p = 0.53).

## 2. Algorithms and imbalance techniques

Candidates were chosen for small, imbalanced, multichannel time series of
1017 samples. All were run under the same protocol.

| Family | Model | Representation |
|---|---|---|
| linear | logistic regression, L2, class weights | 290 summary features: 5 depth bands + column total × 5 windows × 8 statistics, plus coverage and mask |
| linear + oversampling | logistic regression, SMOTE inside each training fold | same |
| kernel | SVM RBF, class weights, Platt probabilities | same |
| bagging | random forest, balanced-subsample weights | same |
| undersampling ensemble | balanced random forest (each tree sees balanced bootstrap) | same |
| boosting | histogram gradient boosting, class weights, depth 3 | same |
| time-series kernels | ROCKET (2000 random dilated kernels) + logistic | 5 depth-band series + column total + band coverage (11 × 71 h) |
| time-series kernels | MiniRocket (10 000 features) + logistic | same |
| ensemble | soft vote of the 3 best on development | — |
| **thesis** | KNN k=5; KNN k=5 + SMOTE (training rows only); 1-D CNN | thesis 72 h water-column series |

Techniques against imbalance and over-fitting, and whether they were used here:

1. **Merge classes that cannot be learned** (0+1, 4+5). Used. This is the
   largest single gain in stability.
2. **Resample only inside training folds** (SMOTE, undersampling ensembles).
   Used. SMOTE before the split, as in the thesis, puts synthetic copies of
   test rows into training (see section 5).
3. **Cost-sensitive learning**: class weights (balanced or balanced subsample).
   Used.
4. **Cost-sensitive decisions**: a cost matrix applied to predicted
   probabilities, with per-class scales tuned on out-of-fold predictions. Used.
   This is the main One Health lever (section 4).
5. **Leakage-safe validation**: folds grouped by week so that identical
   profiles and same-day samples never straddle a split, 2024 scored once, and
   model choice made before the holdout. Used.
6. **Capacity control**: strong L2 (C = 0.05 on summaries, 0.005 on ROCKET
   features), shallow boosting with min_samples_leaf = 20, forests with leaf
   size ≥ 2–5, and a small CNN. Hyperparameters were fixed a priori, not
   searched.
7. **Uncertainty**: 95% intervals from a bootstrap over sampling days, and
   comparison with the best constant policy. Used.
8. Not used, for future work: focal loss (available in `thesis_class.CompactCNN`),
   ordinal models, and calibration with isotonic regression once more C cases
   exist.

## 3. Training and test results

Development: 2021–2023 (805 samples: A 681, B 111, C 13), 5 folds grouped by
week. Holdout: 2024 (212 samples: A 177, B 32, C 3). Cost is per sample, using
the section 4 matrix; lower is better.

| Model (2024 holdout) | dev cost | **cost** | unsafe recall | C recall | alert precision | alert rate | unsafe AUC | 95% CI cost − constant |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| always A (best constant policy) | 0.851 | 0.896 | 0.00 | 0.00 | — | 0.00 | 0.50 | — |
| always B (flag everything) | | 0.906 | 1.00 | 0.00 | 0.17 | 1.00 | | |
| soft vote: ROCKET, MiniRocket, SVM | 0.817 | **0.816** | 0.40 | 0.00 | 0.21 | 0.32 | 0.50 | −0.35 … +0.14 |
| logistic, SMOTE in fold | 0.878 | 0.849 | 0.40 | 0.00 | 0.23 | 0.29 | 0.57 | −0.36 … +0.23 |
| logistic, class weights | 0.896 | 0.858 | 0.89 | 0.00 | 0.18 | 0.80 | 0.56 | −0.35 … +0.29 |
| random forest, class weights | 0.829 | 0.863 | 0.89 | 0.00 | 0.17 | 0.84 | 0.52 | −0.32 … +0.27 |
| **ROCKET + logistic (selected on development)** | 0.804 | 0.887 | 0.86 | 0.00 | 0.17 | 0.83 | 0.52 | −0.31 … +0.30 |
| MiniRocket + logistic | 0.805 | 0.887 | 0.29 | 0.00 | 0.19 | 0.25 | 0.50 | −0.21 … +0.20 |
| thesis KNN k=5 | 0.817 | 0.906 | 0.00 | 0.00 | 0.00 | 0.01 | 0.48 | +0.00 … +0.03 |
| thesis 1-D CNN | 0.770 | 0.915 | 0.09 | 0.00 | 0.14 | 0.10 | 0.61 | −0.10 … +0.12 |
| thesis KNN k=5 + SMOTE (train only) | 0.878 | 0.943 | 0.46 | **0.67** | 0.15 | 0.52 | 0.45 | −0.19 … +0.28 |
| gradient boosting, class weights | 0.825 | 0.958 | 0.11 | 0.00 | 0.11 | 0.17 | 0.57 | −0.07 … +0.18 |
| SVM RBF, class weights | 0.817 | 1.047 | 0.31 | 0.00 | 0.11 | 0.46 | 0.46 | −0.04 … +0.33 |
| balanced random forest | 0.862 | 1.085 | 0.34 | 0.00 | 0.11 | 0.53 | 0.41 | +0.02 … +0.37 |

Unsafe recall is the fraction of true B or C samples flagged as B or C. C
recall is the fraction of true C samples predicted as C.

Confusion matrices for 2024 (rows true A, B, C; columns predicted A, B, C):

```
selected ROCKET + logistic     soft vote (best on 2024)     thesis KNN + SMOTE
[[ 32 142   3]                 [[124  53   0]               [[ 83  88   6]
 [  3  29   0]                  [ 19  13   0]                [ 18  14   0]
 [  2   1   0]]                 [  2   1   0]]               [  1   0   2]]
```

Stored six-level CLASS, with argmax decisions, as a reference:

- **2024 macro-F1 is 0.06–0.11 for every model**, below the constant
  "class 1" baseline (0.15).
- **Development balanced accuracy is 0.15–0.22**, against 0.17 for chance.

## 4. One Health: false negatives cost more

The decision rule minimizes expected cost under a matrix fixed before any
result was seen. Rows are the true class, columns the predicted class:

|        | pred A | pred B | pred C |
|---|---:|---:|---:|
| true A | 0 | 1 | 2 |
| true B | **5** | 0 | 1 |
| true C | **10** | **5** | 0 |

- **Under-prediction costs 5 to 10 times more than a false alarm.** Each
  model's class scales are tuned on its out-of-fold development predictions
  and then frozen for 2024. The argmax results are also in `report.json`.
- **The trivial policies define the bar.** "Always A" costs 0.896 per sample
  on 2024 and misses every unsafe sample. "Always B" costs 0.906, catches every
  unsafe sample, and alerts on 100% of harvests. A useful model must beat both.
- **Recall needs a higher alert rate than prevalence.** The class-weighted
  logistic, random forest and ROCKET models flag 80–84% of samples to catch
  86–89% of unsafe ones. That is barely better than flagging everything, since
  the precision of 0.17–0.18 equals the prevalence (0.17).
- **No model recognizes class C** except KNN + SMOTE, which caught 2 of the
  3 C samples in 2024. It also predicted 6 A samples as C and misclassified
  most other samples.

## 5. Comparison with the thesis

| Protocol (thesis KNN k=5, thesis 4 classes) | accuracy |
|---|---:|
| thesis protocol: SMOTE on all rows, then a 35-row test split (200 repeats) | 72.3% (60–83%) |
| same, **labels randomly permuted** | 69.7% |
| SMOTE on training rows only | 39.1% |
| split grouped by sampling day | 34.3% |
| train on 2021–2023, test on 2024 | 39.2% (majority class 68.9%) |

The thesis's reported accuracy comes from SMOTE leakage. Shuffled labels score
almost the same. On this 1017-sample dataset, under the protocol of section 3:

- **KNN** almost never warns (2 alerts in 212 samples, cost 0.906).
- **The 1-D CNN** has the best development cost (0.770) but only 0.915 on
  2024, with 9% unsafe recall. Its development advantage did not carry over.
- **KNN + SMOTE** is the only model that hits class C, but its overall cost
  (0.943) is worse than the constant policy.

The proposed models are not clearly better. The soft vote has the best 2024
cost (0.816) and logistic + SMOTE the best unsafe AUC (0.57), but every 95%
interval includes zero.

## 6. Overall analysis and recommended production methodology

**Can the class be predicted from the particle profiles alone? Not yet.**
On 2024:

- **No model is reliably better than the best constant policy.** All 13
  intervals include zero; the balanced random forest is significantly worse.
- **Development ranking does not predict holdout ranking.** The best on
  development was the CNN (0.770), then ROCKET (0.804). The best on 2024 was
  the soft vote (0.816), which is −9% against the constant policy but not
  significant.
- **Threshold-free discrimination of unsafe samples is at chance**
  (AUC 0.41–0.61).
- **Decisions on such weak scores are fragile.** The same code and data on
  macOS arm64 (numpy 2.5) and Linux x86_64 (numpy 2.3) gave gradient boosting
  a 2024 cost of 0.769 and 0.958 respectively. Its AUC barely moved (0.56 vs
  0.57); the tuned decision boundary sits on near-ties.

This agrees with the dataset analysis: the simulated exposure has no stable
monotone relation with the laboratory result. In 2024 it is inverted. When the
inputs carry no signal, a classifier cannot improve on the base rate, however
the imbalance is handled.

**The methodology to use in production, for this model and for any successor:**

1. **Target.** Use regulatory classes A/B/C, or the binary unsafe screening
   (MPN > 230). Never use the six stored classes, and never class 0, which
   depends on the laboratory's reporting floor.
2. **Data preparation.** Keep the mask and coverage as inputs, so that missing
   data is not read as zero exposure. Do not remove "noisy" samples using the
   label. Deduplicate or group identical profiles.
3. **Imbalance.** Train with class weights. Use SMOTE only inside training
   folds, if at all. Move the One Health asymmetry into an explicit cost matrix
   agreed with the competent veterinary authority, not into resampling.
4. **Model.** Use a soft-vote ensemble of simple, strongly regularized models:
   logistic on summary features, ROCKET/MiniRocket, and SVM. Report calibrated
   probabilities, not only a class. Deep models are not justified at this
   sample size.
5. **Validation.**
   - Grouped-by-week CV for choices.
   - A frozen, one-shot temporal holdout (the next year).
   - Bootstrap intervals by sampling day.
   - Mandatory comparison with the constant policies ("always A", "flag all").
6. **Deployment gate.** Release only if the holdout cost interval is entirely
   below the best constant policy, and unsafe recall is at least the agreed
   minimum (for example 0.9) at an alert rate clearly below 100%. No
   configuration passes on 2024.
7. **Reproducibility.**
   - Lock the environment, and the platform too, because decisions depend on
     near-ties.
   - Write provenance (code hashes, data fingerprint) into every report.
   - Retrain and revalidate every year.

**What would most likely make the class predictable:**

- **Real sampling times.** Every sample is stamped 10 or 11 UTC.
- **Source loads in WaComM.** Combined-sewer overflows and river discharge
  driven by rainfall, not constant release.
- **Site-history and rainfall predictors.** These are the only inputs with a
  repeatable, if weak, signal in this repository; see the
  [exceedance report](exceedance.md).
- **More class-C events,** pooled across years and regions.
