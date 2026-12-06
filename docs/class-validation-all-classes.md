# Equal-class CLASS benchmark

This benchmark keeps the stored six-class target and derives all predictors
from the 71-hour × 50-depth particle matrix and its mask. It compares
class-weighted logistic regression and Extra Trees with unweighted models
and their vote. Classes receive equal weight under macro-F1 and balanced
accuracy. Two additional criteria use the geometric mean of class recalls,
with a 0.02 floor, either pooled or using each class's worst development
period. These criteria reward coverage of multiple classes. The earlier
majority-prediction guard is disabled for this benchmark.

Scores and class-specific multipliers were selected using the three expanding
development folds. The primary export uses the worst-period coverage
criterion. Its result and the pooled rules were poor on the 211-profile 2024
holdout. The simpler unadjusted class-weighted models recovered more classes
on this holdout, an exploratory observation on a period already examined.

| Model | Balanced accuracy | Macro-F1 | Accuracy | Correct classes |
|---|---:|---:|---:|---|
| Majority baseline | 0.200 | 0.181 | 82.5% | 1 |
| Previous conservative rule | 0.185 | 0.174 | 76.3% | 1 |
| Class-weighted compact forest | 0.318 | 0.141 | 29.9% | 0, 1, 2, 3 |
| Class-weighted compact logistic | 0.389 | 0.105 | 13.7% | 0, 1, 3, 4 |
| Pooled equal-class recall rule | 0.208 | 0.019 | 4.3% | 0, 1 |
| Development-selected worst-period coverage rule | 0.033 | 0.019 | 2.4% | 1, 3 |

| Actual class | Total samples | Independent UTC sampling days | 2024 holdout | Correct, compact forest | Correct, compact logistic |
|---|---:|---:|---:|---:|---:|
| 0 | 241 | 80 | 2 | 2 | 2 |
| 1 | 617 | 190 | 174 | 57 | 24 |
| 2 | 100 | 65 | 25 | 3 | 0 |
| 3 | 43 | 28 | 7 | 1 | 1 |
| 4 | 14 | 8 | 3 | 0 | 2 |
| 5 | 2 | 1 | 0 | — | — |

Both class 5 profiles come from 28 December 2022. They stay together in
chronological validation. No fold has class 5 in both its training and
validation sets, so class 5 cannot be tuned or independently assessed. It
remains present in the six-output models. The compact logistic classifier
predicted class 5 for 71 holdout rows and the compact forest predicted it
for 11. All were false positives. Compact logistic recognized two class 4
profiles, but only two out of 52 of its class 4 predictions were correct.
Sampling more independent dates for classes 4 and 5 is necessary to validate
the full class range. Revisit the lab reporting shift and exact-input label
conflicts before further tuning.

Reproduce the benchmark with:

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python tools/improve-class.py --all-classes
```

[Full metrics and confusion matrices](../data/outputs/class-validation/all-classes/report.json) ·
[Compact forest](../data/outputs/class-validation/all-classes/weighted_forest_exposure_windows.joblib) ·
[Compact logistic](../data/outputs/class-validation/all-classes/weighted_logistic_exposure_windows.joblib)
