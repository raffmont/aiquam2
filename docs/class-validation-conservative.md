# Conservative CLASS decision rule

The revised classifier reduced false class 0 predictions from 88 to zero
compared with the previous unweighted ensemble. Accuracy rose from 43.1% to
76.3% on the same 211-profile 2024 holdout, below the 82.5% majority baseline.

| Model | Macro-F1 | Balanced accuracy | Accuracy | False class 0 predictions |
|---|---:|---:|---:|---:|
| Previous 71 × 50 ensemble | 0.123 | 0.105 | 43.1% | 88 |
| Conservative rule | 0.174 | 0.185 | 76.3% | 0 |
| Always predict class 1 | 0.181 | 0.200 | 82.5% | 0 |

The rule predicted class 1 for 196 profiles and class 2 for 15. All 161
correct predictions were class 1. Of the 15 class 2 predictions, 13 were
actually class 1 and two were class 4. The rule missed all class 2–4 cases at
their exact class and both class 0 cases. Class 5 had no holdout observations.

All predictors derive from `particles` and `mask` in the same 71-hour ×
50-depth layout. The experiment compared four regularized models and their
equal vote. It downweighted identical inputs within the same UTC day by
the inverse square root of their training-fold multiplicity. The selected
model is an Extra Trees classifier with five mean-exposure windows and
a minimum leaf size of 15. Its decision rule multiplies the scores of
classes 2–5 by three before taking the largest score. Classes 0 and 1 retain
their original relative weight.

Selection used three expanding folds. The objective was mean macro-F1 with
two constraints in each development fold. Accuracy had to stay within
five percentage points of the fold's training majority baseline, and the
rule could predict classes other than 1 for at most 10% of validation rows.
That cap is a development selection constraint. The final model was fitted
on all 1,017 profiles after evaluation.

An accuracy-only guard performed poorly under the class shift, predicting
class 0 for 203 of 211 holdout rows. The final constraints were specified
after earlier 2024 results had been seen. The 2024 comparison is exploratory
and requires a fresh chronological period for confirmation. Keep the
majority baseline as the reference for six-class prediction.

Reproduce and run the experimental model with:

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python tools/improve-class.py
.venv/bin/python tools/predict-mpn.py path/to/profile.json \
  --model data/outputs/class-validation/conservative/model.joblib \
  --output data/outputs/class-predictions.json
```

The prediction command marks the adjusted scores as decision weighted.
They are not calibrated class probabilities.

[Selected rule and confusion matrices](../data/outputs/class-validation/conservative/report.json) ·
[Accuracy-only experiment](../data/outputs/class-validation/conservative/accuracy-only-guard.json)
