# Exceedance of 230 E. coli MPN/100 g: drivers, site history and the operational model

`tools/train-exceedance.py` (report: [`report.json`](../data/outputs/exceedance/report.json)) changes the
target and the inputs. It does not tune the earlier CLASS models further.

**Why the target changed.** The six-level CLASS cannot be learned as stated.
Class 0 exists almost only in 2023, when the laboratory changed how it reported
results below detection (222 of 233 class-0 samples). Classes 3–5 have too few
samples. The decision that matters for harvesting is whether a sample exceeds
the class A limit (MPN > 230). The reporting change does not affect that
target: both <18 and 67 are compliant.

**New inputs.** These come from `tools/extract-drivers.py`, run on the CCMMMA
archive. Every input is known before sampling.

| Group | Features |
|---|---|
| history | previous results in the same area at least 2 days earlier: shrunk exceedance rate, last result (log MPN, exceeded), days since it, number of samples |
| season | day-of-year sine and cosine |
| weather | WRF rain (RAINC+RAINNC) over land cells within 10 km and 25 km, over 24, 72 and 168 h; surface runoff over 24 and 72 h; SST at the nearest sea cell |
| particles | WaComM mean particles over the last 6, 12, 24, 48 and 71 h |

WRF covers 2022–2024: 855 of 1017 samples have complete windows, and 2021 is
imputed. The operational AIQUAM++ output (`aiq3 class_predict`) exists for 468
samples, from 2022 to 2024.

**Protocol.** Logistic regression and gradient boosting were fitted on 8 feature
sets, using the same three expanding, purged (72 h) development folds as the
other benchmarks. The best mean development AP was selected before the 2024
holdout was scored. The holdout has 211 samples, of which 35 exceed (16.6%). The
alert threshold maximizes F1 on pooled development predictions.

## Results

| Model (2024 holdout) | AP | ROC-AUC | Brier skill |
|---|---:|---:|---:|
| prior (training prevalence) | 0.166 | 0.50 | 0 |
| **history+season+weather, logistic (selected on development, AP 0.34)** | 0.172 | 0.51 | −0.05 |
| history, boosting (ablation, best on holdout) | 0.288 | 0.61 | +0.02 |
| history, logistic (ablation) | 0.224 | 0.60 | +0.01 |
| weather, logistic (ablation) | 0.142 | 0.43 | −0.07 |
| particles, logistic (ablation) | 0.157 | 0.41 | −0.02 |
| operational aiq3, class ≥ 2 as alert (158 of 211 covered) | recall 0 of 21 | | |

- **The pre-selected model does not beat the prior on 2024.** The 95% interval
  of AP minus the prior, from a bootstrap over sampling days, is −0.02 to +0.11.
  Its alert rule would flag 162 of 211 samples and catch 28 of 35 exceedances,
  with precision 0.17.
- **Rain is a real driver, but it did not carry into 2024.** In 2023,
  exceedances followed rain. The median 72 h rain within 10 km was 7.9 mm
  before an exceedance and 0.2 mm otherwise (AUC 0.74). In 2022 rain was barely
  related (AUC 0.51). None of the 35 exceedances in 2024 had more than 5 mm of
  rain in the previous 72 h (AUC 0.40). The development folds include 2023, so
  selection favoured weather.
- **Site history is the only signal that holds every year.** The last result
  in the same area has AUC 0.58 in 2022, 0.77 in 2023 and 0.60 in 2024. A model
  using only history is the best on 2024 (AP 0.29 against 0.17). However, it was
  identified from the holdout, so this is evidence for the next pre-registered
  test, not a validated result.
- **Particle exposure is not predictive.** Its AUC on 2024 is about 0.4, and
  inverted, matching the permutation results in the
  [explainability report](explainability.md).
- **The operational thesis model almost never warns.** It predicted class ≥ 2
  for 2 of 158 covered samples in 2024 and 8 of 309 in 2022–2023. It caught 0 of
  21 and 1 of 33 exceedances respectively.

## What would improve prediction

1. **Use the actual sampling time.** All profiles are timed at 10 or 11 UTC,
   which suggests a nominal time. Rain-driven events last hours to a day, so a
   wrong date or time weakens every driver.
2. **Add river and outfall drivers.** Sarno discharge, combined-sewer overflow
   events and rain on the catchments draining to each farm, not only rain within
   10–25 km.
3. **Validate across years, not on one year.** One holdout year with 20
   exceedance days cannot separate a weak driver from a year-specific one.
   Report leave-one-year-out results alongside the 2024 test.
4. **Pre-register history+season as the baseline** that any
   simulation-based model must beat on 2025 data.
