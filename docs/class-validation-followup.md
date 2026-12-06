# CLASS label audit and screening

The [label review](../data/outputs/class-validation/followup/label-review.json) links the 233 `NEGATIVO` records to the
original workbook, sheet, row and lab result. Of these, 11 are from 2022 and
222 are from 2023. It also lists all 174 records in the 52 groups where
identical particle arrays, depth masks, and totals correspond to different
stored `CLASS` labels. The files are ready for a lab review. No source labels
were modified.

The [screening report](../data/outputs/class-validation/followup/screening.json) uses the stored six-class target and
scores `CLASS >= 2` and `CLASS >= 3` by summing the relevant class scores.
Each model and cutoff gets a threshold that maximizes F1 on pooled predictions
from three expanding development folds. Exact ties favor the higher threshold.
The evaluation then applies the fixed thresholds to the same 211-profile 2024
holdout as the preceding benchmarks. Those historical tests do not provide
an independent confirmation period. The available inputs describe conditions
at sampling, so this is a screening study at sampling time.

The comparison fits identical regularized logistic models to concentration
summaries, water-depth history, and both together. Water-depth features use
seafloor depth and hourly model water depth before the sampling hour. MiniRocket
uses the same depth bands as the additional-models benchmark. Average precision
measures ranking across thresholds. Alert precision and recall measure the
decision at the fixed threshold.

| Model | AP for CLASS ≥ 2 | True / false alerts | AP for CLASS ≥ 3 | True / false alerts |
|---|---:|---:|---:|---:|
| Training prior | 0.166 | 35 / 176 | 0.047 | 10 / 201 |
| Concentration profile | 0.174 | 18 / 95 | 0.037 | 0 / 20 |
| Water-depth context | 0.203 | 35 / 176 | 0.041 | 10 / 201 |
| Profile plus water-depth context | 0.161 | 30 / 140 | 0.034 | 8 / 191 |
| MiniRocket | 0.189 | 35 / 176 | 0.038 | 0 / 36 |

The holdout contains 35 profiles with `CLASS >= 2` and 10 with
`CLASS >= 3`. Adding water-depth context to concentration summaries lowered
average precision at both cutoffs. The two highest ranking scores for
`CLASS >= 2` flagged every holdout profile at their development thresholds.
No tested approach provided a useful elevated-class alert on this holdout.

To reproduce from the repository root with the ML dependencies and optional
`aeon` package installed:

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python \
  tools/evaluate-class-screening.py --minirocket
```

No matched rainfall and discharge series were available in the workspace.
To run that ablation, independently match each area to its contributing
catchment and join available rainfall and discharge using
`--hydro-features path/to/features.json`. Supply a JSON array with one record
per `AREA_ID` and `DATE_TIME` pair and these fields:

- `rain_24h_mm`, `rain_72h_mm` for catchment rainfall totals.
- `discharge_24h_mean_m3s`, `discharge_72h_mean_m3s` for mean discharge.
- `window_end` for the latest contributing observation time and
  `available_at` for when all values were available. All timestamps must
  include a timezone. The join requires `window_end <= available_at <= DATE_TIME`
  and complete coverage of the profiles used in the comparison.

Candidate sources are the [Campania regional monitoring portal](https://centrofunzionale.regione.campania.it/dati),
[ERA5-Land precipitation](https://confluence.ecmwf.int/pages/viewpage.action?pageId=536226853),
and [GloFAS historical discharge](https://ewds.climate.copernicus.eu/datasets/cems-glofas-historical?tab=overview).
Reanalysis is a retrospective source. An operational evaluation needs data
with known release times, such as archived observations or forecasts issued
before the sample.
