# Thesis-inspired CLASS benchmark

Ciro Giuseppe De Vita's thesis *Predicting the bacteria contamination in
farmed mussels at scale* reports five-neighbour KNN as its strongest
individual model (Table 6.1, printed p. 97). KNN classified 32 of 35
evaluation samples correctly. The thesis describes a 105-sample
2022–2023 dataset, four contamination classes, manual review, missing-data
interpolation and SMOTE (Chapter 5). It represents each farm with area-wide
particle totals (Listings 5.1–5.2). Its four-class score has a different
target, feature construction and evaluation cohort from this benchmark.

The current benchmark keeps the stored six-class `CLASS` labels and all
1,017 profiles. Inputs use only `particles` and `mask`, retaining depths
1–50 m and the 71 hours before sampling. The thesis's area aggregation
motivated a KNN variant that sums across retained depths at each hour and
includes hourly observation coverage. Our profiles cover one selected
cell per sample, so these are depth sums. A matched coverage-only KNN
control uses the same algorithm with the concentrations removed.

Other tested adaptations include:

- Five-neighbour KNN over recent exposure means. The SMOTE variant
  partially augments scaled exposure summaries within training folds.
  Synthesis requires class records from at least three independent UTC
  sampling days. It does not create particles, masks or synthetic class 5 examples.
- A KNN variant that takes its five neighbours from distinct sampling days.
- A regularized linear model inspired by DLinear's trend decomposition.
  It uses a nine-hour moving average and a residual component.
- A compact temporal CNN with weighted focal loss (`gamma=1.5`) and a
  matched weighted cross-entropy control. Both use the same architecture,
  seed, training-fold class weights and 25 epochs.
- A vote from the column KNN, trend/residual model, and focal CNN. Mean
  class scores decide a tied vote.

The benchmark uses the same three expanding development folds, 72-hour
purge and 211-profile 2024 holdout as the earlier runs. The exported
`model.joblib` is the candidate chosen by mean development macro-F1 and
refitted on all profiles. The two column KNN variants are exported
separately as experimental comparators. No lab label was changed.

| Model | 2024 macro-F1 | Balanced accuracy | Accuracy |
|---|---:|---:|---:|
| Training majority class | 0.181 | 0.200 | 82.5% |
| Column KNN | 0.179 | 0.341 | 47.9% |
| Column KNN, distinct neighbour days | 0.139 | 0.307 | 45.0% |
| Coverage-only KNN | 0.169 | 0.168 | 69.2% |
| Exposure-window KNN | 0.158 | 0.331 | 55.0% |
| Exposure-window KNN with SMOTE | 0.135 | 0.302 | 43.1% |
| Trend/residual logistic regression | 0.139 | 0.122 | 50.2% |
| Mask-only logistic regression | 0.180 | 0.199 | 82.0% |
| Focal CNN | 0.103 | 0.076 | 31.3% |
| Weighted cross-entropy CNN | 0.086 | 0.060 | 24.6% |
| Hard-vote ensemble | 0.147 | 0.117 | 39.8% |

Column KNN recovered both class 0 profiles, 95 of 174 class 1 profiles and
four of 25 class 2 profiles. Its class 0 precision was 2/79 and its class 2
precision was 4/22. It recovered no class 3 or 4 profiles and the holdout
contained no class 5 profiles. Restricting neighbours to distinct days
removed the class 2 gain. Column KNN improved balanced accuracy over the
matched coverage-only KNN, at the cost of overall accuracy. The higher
balanced accuracy is therefore evidence of a recall tradeoff on this
holdout, and it needs confirmation on new dates.

Exposure-window KNN with SMOTE won mean development macro-F1 (0.161), but
its holdout macro-F1 fell below plain exposure-window KNN (0.135 vs 0.158).
The focal CNN outperformed its cross-entropy control on holdout macro-F1,
but both correctly predicted only class 1. The hard-vote ensemble trailed
column KNN. Keep column KNN as a research comparator. If the original
WaCoMM archive and farm polygons can be joined, the next thesis-inspired
ablation is area-wide aggregation versus a single selected cell on the
same samples, without filtering samples on agreement with their labels.
That requires a separate input scope because this benchmark uses only
the current JSON fields.

With the project's machine learning dependencies and CPU PyTorch installed:

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python tools/benchmark-thesis-class.py
```

[Per-class metrics and confusion matrices](../data/outputs/class-validation/thesis/report.json)
