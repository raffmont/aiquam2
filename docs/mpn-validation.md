# MPN validation on the 2021–2024 dataset

The original ensemble underperformed the training median on the 2024 holdout,
with and without rare-target weighting. The five-window exposure model trained
on numeric laboratory reports improved log-scale error, but a coverage-only
control matched it and the median still had lower absolute error. These
results provide insufficient evidence to use the profiles as an operational
MPN predictor.

The audit included all 1,017 profiles, each with 51 depths and 72 hourly columns,
across 257 sampling dates and 24 areas. There were 109 distinct stored MPN
values, ranging from 1 to 64,000, with median 67. There were 490 records at
67, and 237 at 18. The laboratory provenance matched all profiles and showed
that 233 records at 18 came from `NEGATIVO`, leaving four actual numeric reports
of 18. There were 141 profiles with zero observed particles in the depth-range
total and 99 with at least one unavailable hour. At the selected model cell
and timestamp, 211 groups contained repeated samples (473 profiles), and 86
of those groups had different stored MPNs. Mean observed exposure and stored
MPN had a Spearman correlation of 0.033 across profiles.

The comparison used three expanding folds, a 72-hour gap, and a 211-profile
holdout spanning 4 January to 4 September 2024 (52 sampling dates). Profiles
on the same UTC day stay together. The original model trained on 805 profiles
before the holdout. The numeric-only sensitivity analysis excluded
`NEGATIVO` by provenance after fixing the folds, leaving 572 training profiles
and the same 211 holdout profiles. The three original validation folds contained
7, 72 and 154 mapped negatives, respectively. The third numeric-only validation
fold had just 21 profiles. The 2024 holdout had no mapped negatives.

| Model | Training labels | Holdout RMSLE | Holdout MAE (MPN) |
|---|---|---:|---:|
| Training median (67) | Either scope | 1.138 | **313.1** |
| Original weighted ensemble | Stored MPN | 1.270 | 330.4 |
| Original unweighted ensemble | Stored MPN | 1.265 | 326.2 |
| Original unweighted ensemble | Numeric only | 1.192 | 349.5 |
| Five exposure windows | Stored MPN | 1.140 | 317.5 |
| Five exposure windows | Numeric only | **1.056** | 336.5 |
| Depth and coverage only | Numeric only | 1.057 | 335.0 |
| Area and season only | Numeric only | 1.233 | 378.9 |

Lower values are better. The five-window model fits ridge regression
(`alpha=100`) to log-transformed observed mean particle counts over the
most recent 6, 12, 24, 48 and 72 hours. The controls use the same ridge
pipeline, with median imputation and standardization fit on each training
partition. The coverage control uses the binary depth mask and fractions
of valid hours for each band and window. The area and season control uses
area indicators and annual sine/cosine terms. The optional ROCKET expert,
new-area holdout and SMOTE classification were outside this comparison.
Classification would require a defined MPN target boundary.

On numeric-only development folds, the five-window model's RMSLE was
1.308, 1.342 and 2.322, versus 1.424, 1.512 and 2.807 for the median.
On the 2024 holdout, the RMSLE difference from the median was −0.082
(approximate 95% interval −0.168 to +0.066 from 5,000 paired sampling-day
bootstrap resamples). The largest holdout prediction was 148, versus a
largest observed value of 24,000. The five-window fit is a research baseline
for log-scale prediction conditional on numeric reporting. Predicting
all reporting outcomes would require modelling the original lab result
status and validating it on a later period with both statuses represented.
The same 2024 holdout is used for these exploratory comparisons. Use an
independent later period to confirm performance of any selected approach.

[Dataset audit and control results](../data/outputs/mpn-validation/audit.json) ·
[Full ensemble metrics](../data/outputs/mpn-validation/ensemble-comparison.json) ·
[Five-window run report](../data/outputs/mpn-validation/numeric-exposure/report.json)
