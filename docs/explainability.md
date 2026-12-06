# What the CLASS models rely on

[`tools/explain-class.py`](../tools/explain-class.py) fits two transparent
models on the 290 named summary features (`summary_feature_names` in
`mpn_model.py`): L2 logistic regression and extra trees. It fits them on the
805 development profiles and explains them on the untouched 211-profile 2024
holdout used by every other benchmark. Columns are permuted in interpretable
groups (one shared row permutation per group, 30 repeats). Groups are
defined by:

- **kind:** particle level, particle dynamics, hourly coverage, depth mask
- **depth band:** 1–5 m to 36–50 m, plus the retained total
- **look-back window:** 6 h to 72 h

Skill is `1 − logloss(model) / logloss(training class prior)`, so a value
above 0 beats the prior. A positive drop means the model needs the group to
generalize. A negative drop means permuting the group *improves* the 2024
predictions.

| Model | 2024 log-loss skill | 2024 balanced accuracy |
|---|---:|---:|
| Logistic regression | −0.44 | 0.084 |
| Extra trees | −0.61 | 0.098 |

Both models are worse than the training class prior, and worse than chance
balanced accuracy (0.20 for the five classes present).

| Permuted group | Logistic skill drop | Trees skill drop |
|---|---:|---:|
| All particle values (level + dynamics) | −0.050 ± 0.023 | −0.205 ± 0.048 |
| Particle level | +0.074 ± 0.020 | −0.286 ± 0.033 |
| Particle dynamics | +0.057 ± 0.018 | −0.303 ± 0.040 |
| Hourly coverage | +0.062 ± 0.011 | −0.020 ± 0.024 |
| Depth mask | +0.064 ± 0.018 | −0.097 ± 0.045 |

## Findings

- **Particle values hurt on 2024.** Permuting all of them together improves
  both models' log-loss and raises balanced accuracy for both (by 0.10 and
  0.09). The models do use the particle signal, but the relationships learned
  from 2021–2023 do not hold in 2024.
- **The logistic drops come from correlated features.** Single particle
  groups show positive logistic drops, but the joint permutation does not.
  Shuffling one correlated group creates input combinations never seen in
  training, and that is what makes predictions worse.
- **No group helps consistently.** No feature group gives a reliable,
  generalizable gain. This agrees with the benchmarks, the screening study
  and the thesis-protocol replication
  ([thesis review](thesis-review.md)).
- **The largest logistic coefficients look like noise.** They are 24-hour
  slopes in individual bands and one depth-mask level (28 m), a pattern
  consistent with fitting noise rather than a physical exposure response.

Permutation importance with correlated features is approximate. Use it to
check whether a model generalizes, not as a causal attribution.
[Full results](../data/outputs/explainability/class-importance.json) include every group, all repeats
summarized, the column lists and the provenance of the run.
