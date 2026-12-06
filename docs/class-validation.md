# Validation of the stored CLASS target

## Current 71-hour × 50-depth inputs

The current classifier reads `CLASS` directly and uses only `particles` and
`mask`. It retains depths 1–50 m and the 71 hours before sampling. The
exported surface row and sampling-hour column are excluded. The seabed mask
and hourly observation mask are separate, so valid zeros remain observable.
Summary features are computed from the retained particles.

All runs below use the same 211-profile 2024 holdout as the earlier runs.

| Model | Macro-F1 ↑ | Balanced accuracy ↑ | Accuracy ↑ |
|---|---:|---:|---:|
| Training majority class | 0.181 | 0.200 | 82.5% |
| Unweighted ensemble | 0.123 | 0.105 | 43.1% |
| Ordinal logistic regression | 0.127 | 0.106 | 43.6% |
| Balanced random forest | 0.045 | 0.026 | 10.9% |
| MiniRocket | 0.127 | 0.095 | 33.6% |
| DrCIF | 0.131 | 0.111 | 46.0% |
| Ordinal and time series vote | 0.122 | 0.099 | 40.8% |

None of the restricted-input classifiers beat the majority baseline.
[Trained ensemble and confusion matrices](../data/outputs/class-validation/particles-71x50/report.json) ·
[Additional models](../data/outputs/class-validation/particles-71x50-benchmark.json) ·
[Elevated-class screening](../data/outputs/class-validation/particles-71x50-screening/screening.json)

[Conservative decision rule and comparison](class-validation-conservative.md)

[Equal-class benchmark and rare-class support](class-validation-all-classes.md)

[Thesis-inspired KNN, focal CNN and ensemble benchmark](class-validation-thesis.md)

## Earlier feature set

The sections below describe historical runs, which used the full 51-depth,
72-hour export and its supplied totals. The current commands use the
restricted layout above and produce separate reports.

The concentration-profile ensemble did not beat the training majority class
on 2024 macro-F1 or accuracy. Full SMOTE improved balanced accuracy by
recovering the two class 0 items, at the cost of 123 false positives for that
class. Partial SMOTE reduced synthetic oversampling but did not improve
holdout performance. The results do not support operational use.

All 1,017 profiles have a stored integer `CLASS`. The classifier reads that
field directly and uses only concentration profiles, totals, and validity
features as inputs. Neither `MPN` nor `CLASS` enters feature construction.

| Sampling year | Class 0 | Class 1 | Class 2 | Class 3 | Class 4 | Class 5 |
|---|---:|---:|---:|---:|---:|---:|
| 2021 | 4 | 159 | 17 | 4 | 2 | 0 |
| 2022 | 13 | 255 | 39 | 19 | 7 | 2 |
| 2023 | 222 | 28 | 19 | 13 | 2 | 0 |
| 2024 | 2 | 175 | 25 | 7 | 3 | 0 |
| **Total** | **241** | **617** | **100** | **43** | **14** | **2** |

Lab provenance from the earlier dataset audit identifies 233 records where
`NEGATIVO` was encoded as 18 MPN. These records fall in class 0 and remain
in the classification task. There are also 49 groups with multiple stored
classes at the same selected model cell and time.

The latest 52 UTC sampling days form the holdout, from 4 January to
4 September 2024. The three expanding validation folds and the holdout group
records by UTC day and have a 72-hour gap. Holdout training used 805 profiles,
with class counts `[239, 442, 75, 36, 11, 2]`. The 211 holdout profiles had
counts `[2, 174, 25, 7, 3, 0]`. Both class 5 records fell in the second
validation fold, which had no earlier class 5 training examples.

| Model | Macro-F1 ↑ | Balanced accuracy ↑ | Accuracy ↑ |
|---|---:|---:|---:|
| Training majority class (class 1) | **0.181** | 0.200 | **0.825** |
| Unweighted ensemble | 0.127 | 0.106 | 0.436 |
| Weighted ensemble | 0.123 | 0.098 | 0.403 |
| Ensemble with original full SMOTE expert | 0.114 | 0.280 | 0.341 |
| Ensemble with partial SMOTE expert | 0.113 | 0.086 | 0.355 |
| Five exposure windows, unweighted logistic control | 0.181 | 0.200 | 0.825 |
| Depth and coverage only, unweighted logistic control | 0.174 | 0.185 | 0.763 |

Macro-F1 and balanced accuracy average over classes present in the evaluation
set. Full confusion matrices and support preserve all six labels. The
five-window control predicted class 1 throughout the holdout. The optional
ROCKET expert and geographic holdout were outside this comparison.

The full SMOTE variant fills classes up to majority size in its summary
expert. The revised `--balance smote` balances that expert toward the geometric
mean of each eligible class count and the majority count. Only classes with
at least three training records receive synthetic samples. All scaling,
imputation, weighting and sampling are performed within the training partition.
Predicted scores are uncalibrated. The exported classifiers were refitted on
all 1,017 profiles after evaluation, and the reported metrics are from models
trained on earlier data.

[Unweighted](../data/outputs/class-validation/none/report.json) · [Weighted](../data/outputs/class-validation/weighted/report.json) ·
[Original SMOTE](../data/outputs/class-validation/smote/report.json) · [Partial SMOTE](../data/outputs/class-validation/partial-smote/report.json) ·
[Simpler controls](../data/outputs/class-validation/controls.json)

## Additional models

The follow-up benchmark uses the same three expanding development folds and
the same 211-profile 2024 holdout. The target remains the original six-level
`CLASS`. It compares ordinal logistic regression, balanced random forest,
MiniRocket, DrCIF, and an equal vote of the ordinal and two time series models.
The ordinal model fits a logistic classifier for each successive class
threshold and uses the differences between monotone threshold scores to
obtain six class scores. The time series models use five depth-band particle
totals and their five observed-depth fractions as hourly channels. The
classifier inputs exclude laboratory results and source metadata.

Reproduce the benchmark from the repository root after installing the
machine learning dependencies and the optional `aeon` package:

```bash
.venv/bin/python -m pip install -r requirements-ml.txt 'aeon>=1.3,<2'
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python tools/benchmark-class.py
```

The dataset audit found 52 groups with exactly matching particle arrays,
depth masks, and particle totals but different stored classes. They contain
174 profiles. At least 69 of those labels would disagree with any single
deterministic prediction per group, even in a fit to these same profiles.
Lab provenance also shows that 222 of the 233 mapped `NEGATIVO` records came
from the 2023 source workbook and none came from 2024. The cause of the
reporting shift requires checking with the laboratory.

| Model | Mean development macro-F1 | 2024 macro-F1 | 2024 balanced accuracy | 2024 accuracy |
|---|---:|---:|---:|---:|
| Training majority class | 0.098 | 0.181 | 0.200 | 82.5% |
| Ordinal logistic regression | 0.098 | 0.117 | 0.095 | 39.3% |
| Balanced random forest | 0.132 | 0.027 | 0.015 | 6.2% |
| MiniRocket | 0.104 | 0.147 | 0.309 | 43.1% |
| DrCIF | 0.098 | 0.128 | 0.105 | 43.1% |
| Ordinal and time series vote | 0.100 | 0.133 | 0.301 | 42.7% |

MiniRocket identified both class 0 profiles and one of 25 class 2 profiles.
It predicted class 0 for 97 profiles, so there were 95 false positives.
It recognized zero class 3 or 4 profiles. Average precision for ranking
`CLASS >= 2` was 0.196 against a prevalence baseline of 0.166. For
`CLASS >= 3`, MiniRocket scored 0.041 against a baseline of 0.047.
Balanced random forest ranked first on development macro-F1 and last on the
2024 holdout. Its 24 class 5 predictions had zero matches in the holdout,
which contained no class 5 observations.

Keep MiniRocket as a research comparator. First verify how laboratory
reporting changed and audit the conflicting duplicate input groups.
Collect more independent dates for classes 3–5 and test extra predictors
available before sampling, such as rainfall and discharge, in ablation
experiments. An ordinal threshold score can be evaluated as an additional
screening metric if useful for the decision, while retaining the stored
six-level `CLASS` as the training target. Use a fresh chronological period
to confirm any improvement, because these comparisons reuse the 2024 data.

[Additional per-class results and confusion matrices](../data/outputs/class-validation/additional-models.json)

[Lab review and elevated-class screening follow-up](class-validation-followup.md)
