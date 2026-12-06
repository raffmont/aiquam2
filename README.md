# AIQUAM2

Tools for homogenizing bivalve laboratory samples and extracting WaComM profiles.
Python 3.12 or newer is required. Install dependencies with
`python -m pip install -r requirements.txt` in a virtual environment.

Rebuild the authoritative samples CSV from the original laboratory records
and the WaCoMM archive on the server. Each sampling time uses its matching
history file to check water cells, adjust coordinates, assign `h` in meters
as `SEAFLOOR_DEPTH`, write adjustment notes, and evaluate `ACTIVE`:

```bash
.venv/bin/python tools/prepare-samples.py \
  --excel data/samples/from_lab --areas data/banchi.geojson \
  --wacomm 'file:///storage/ccmmma/prometeo/data/opendap/wcm3/d03/history/YYYY/MM/DD/wcm3_d03_YYYYMMDDZHH00.nc' \
  --output data/outputs/lab-homogenization-2021-2024/bivalve_lab_samples.csv
```

On `ccmmma@193.205.230.6`, the project is deployed in
`/home/ccmmma/devel/aiquam2`. Run the first five active M007/P026 rows in CSV order:

```bash
cd /home/ccmmma/devel/aiquam2
.venv/bin/python -u tools/create-dataset.py \
  'file:///storage/ccmmma/prometeo/data/opendap/wcm3/d03/history/YYYY/MM/DD/wcm3_d03_YYYYMMDDZHH00.nc' \
  --samples data/outputs/lab-homogenization-2021-2024/bivalve_lab_samples.csv \
  --output-dir data/outputs/dataset-2021-2024 \
  --matrix M007 --parameter P026 --limit 5 \
  --max_depth 50 --max_hours 72 --interpolate-time \
  --number_of_samples 8 --sample_position_range 150 --plot
```

Filtering for matrix, parameter, and active status precedes the limit.
Inactive samples are excluded by default. `--no-active-only` explicitly includes
them. Remove `--limit 5` to process all active matching rows.
Each profile contains 51 depth rows (0–50 m) and 72 hourly columns, newest
first, including the sampling hour. Missing internal archive hours are linearly
interpolated; missing hours at the edges remain null. `manifest.json` records
the settings, selected sample IDs, ACTIVE flags, and per-sample completion or
failure. The command exits unsuccessfully if any profile fails.

Default output names are `YYYYMMDDZHH00_ID.json` and
`YYYYMMDDZHH00_ID.png`, using the sample's UTC sampling hour (minutes are `00`).
For example, sample `1043A-100866-B` at `2021-10-19T10:00:00Z` produces
`20211019Z1000_1043A-100866-B.json` and `.png`. Explicit `--output` and
`--plot` filenames in the single-sample command override these defaults.

Vertical levels. WaComM history stores integer particle counts on 30
uniform sigma layers that follow the free surface. The dataset needs one level
per meter: level k is centered at k m and covers [k-0.5, k+0.5]. Level 0 starts
at the surface; the deepest level ends at min(max depth, h + zeta). Levels
whose center lies below the hourly water depth are null. The particles are
**redistributed, not interpolated**. Each sigma layer's particles are assumed
uniform within that layer only. They are split among the levels the layer
overlaps, in proportion to the overlap thickness, using integer
largest-remainder rounding per layer (ties go to the shallower level). Every
particle is assigned to exactly one level, so observed hours hold whole
particles. Each hourly `particle_totals` entry has three series:
`water_column` (raw sum of the sigma counts), `depth_range` (sum of the 0–50 m
levels) and `below_max_depth` (particles deeper than 50 m, zero when the column
is shallower). For every hour, `depth_range + below_max_depth == water_column`
exactly. Extraction and `tools/verify-dataset.py` both check this against
the native netCDF.

Classes. `CLASS` follows the official Reg. (EU) 2019/627 E. coli ranges
(MPN/100 g), with inclusive limits: 0 = A ≤230, 1 = B ≤4600, 2 = C ≤46000,
3 = prohibited. `CLASS_NAME` and `CLASS_SCHEME` are stored with it.

Time-interpolated hours are linear in time and may be fractional. With
`--particles_as_integers` they are rounded by largest remainder, and a
fractional hourly total is rejected. `--plot` writes a PNG per sample using the
same profile data.

`tools/prepare-samples.py --help` documents rebuilding the homogenized workbook
from the original laboratory spreadsheets and matching model grids.

Missing matching archive files produce inactive rows with blank depth and a
specific note. No other date or model grid supplies a replacement depth.
The `.provenance.json` alongside the CSV records history checks, original rows,
grid indices, code mappings, settings and the CSV SHA-256 checksum. Keep this
file with the downloaded CSV for future development. The historical XLSX is
not the source for this rebuilt CSV. Plot labels come from this provenance;
dataset extraction checks the CSV depth against WaCoMM `h` at the sampling hour.
Plots show WaCoMM bathymetry (`h`) and hourly total water depth (`h + zeta`),
which can differ because of the free surface.

Position measurements: `--number_of_samples 8 --sample_position_range 150`
evaluates the recorded position and seven reproducible random positions drawn
uniformly in a disk of radius 150 m. A proposal whose nearest model cell is
land/dry is rejected and redrawn. Eight measurements may map to fewer than
eight distinct model cells; duplicate cells are evaluated once. There is a
bounded rejection limit, after which the sample is recorded as failed.
The selected measurement maximizes the mean hourly 0–max-depth particle total;
equal signals prefer the shorter geodesic distance from the recorded position.
MPN is never used in selection. This maximizes a nearby modeled signal and
should be accounted for when interpreting associations with MPN.
JSON stores all positions, cell indices, distances, signals, random seed,
selected position, original position/depth, and archive quality. The original
samples CSV is preserved. Depth in the selected profile comes from that
measurement's WaCoMM sampling-hour cell. Plots use the selected coordinates.
Missing, malformed, or dry historical hours are logged and interpolated only
between available hours with `--interpolate-time`; unbracketed gaps remain null.
The sampling-hour grid must be valid. Failures are isolated per sample and
written to the manifest.
`--workers 4` uses four isolated processes; netCDF is not shared between threads.
`--resume` retains completed outputs only when the CSV, extraction settings,
and numerical extraction source hashes match. Failed or unfinished samples
are retried. Worker count may change when resuming.

## Reproducibility, replicability and explainability

- **One command** reruns the unit tests, the thesis-protocol replication,
  the explainability analysis and the CLASS ensemble from the shipped
  profiles in `data/outputs/dataset-2021-2024/data` (identical to the extraction
  output). `--full` adds the torch and aeon benchmarks:

  ```bash
  python -m venv .venv && .venv/bin/python -m pip install -r requirements-lock.txt
  tools/reproduce.sh
  ```

- **Exact environment:** `requirements-lock.txt` pins the versions used for
  the current results. `requirements*.txt` keep the compatible ranges.
- **Provenance in every report:** each report JSON has a `provenance` block
  with the command line, Python and package versions, thread limits, the
  SHA-256 of every file in `tools/`, and a fingerprint of the input profiles.
  A report can be matched to the exact code and data that produced it. The
  2024 CLASS ensemble metrics were reproduced exactly on a second machine
  with a newer scikit-learn.
- **Explainability:** `tools/explain-class.py` reports grouped permutation
  importance on the 2024 holdout, by kind, depth band and look-back window.
  `summary_feature_names()` names all 290 summary features. Predictions now
  carry `input_quality` (observed, interpolated and unfilled hours), so each
  prediction shows how much of its input was interpolated. See the
  [explainability report](docs/explainability.md).
- **Replicating the thesis:** see the [thesis review](docs/thesis-review.md).

## Homogenized labels and clean-room analysis

`tools/homogenize-dataset.py` writes `data/outputs/dataset-2021-2024-homogenized/`.
It changes every MPN of 18 (the 2023 "NEGATIVO" reporting) to 67, the latest
laboratory labelling. It then assigns each sample its legal class under
Reg. (EU) 2019/627: `CLASS` 0 = A ≤230, 1 = B ≤4600, 2 = C ≤46000,
3 = prohibited. The reported MPN and the previous class are kept.
`tools/cleanroom-analysis.py` analyses that dataset independently of all other
project code:

```bash
.venv/bin/python tools/homogenize-dataset.py   # Python >= 3.11, standard library only
.venv/bin/python tools/cleanroom-analysis.py
```

See the [clean-room analysis](docs/cleanroom-analysis.md).

## Cost-sensitive class prediction from particles only

`tools/analyze-class-dataset.py` describes the 1017 profiles: label artefacts,
duplicates and per-year signal. `tools/benchmark-class-imbalance.py` predicts
the regulatory class (A ≤230, B ≤4600, C >4600) from the particle profile and
mask alone. It compares class weights, in-fold SMOTE, undersampling ensembles,
ROCKET/MiniRocket and the thesis models (KNN, KNN + SMOTE, 1-D CNN). Decisions
use a One Health cost matrix, in which missing an unsafe sample costs 5–10
times a false alarm. Folds are grouped by week, and 2024 is scored once. The
CNN and MiniRocket run when torch and aeon are installed (`.venv-full`):

```bash
.venv-full/bin/python tools/benchmark-class-imbalance.py
```

No model is reliably better than the best constant policy on 2024. See the
[class-imbalance report](docs/class-imbalance.md) for the
analysis and the recommended production methodology.

## Predicting exceedance of 230 MPN/100 g

`tools/extract-drivers.py` reads the CCMMMA WRF and AIQUAM++ archives, so it is
run on the server. For every profile it writes rain, runoff and SST before
sampling, plus the operational thesis model's class, to
`data/outputs/drivers-2021-2024/drivers.json`. `tools/train-exceedance.py`
predicts MPN > 230 from area history, season, weather and particle exposure.
The model is selected on development folds and tested once on 2024, with the
operational model as a comparator:

```bash
.venv/bin/python tools/extract-drivers.py      # on the server
.venv/bin/python tools/train-exceedance.py
```

Rain explained the 2023 exceedances but not the 2024 ones. Only same-area
history kept a signal every year. The operational model caught 0 of 21
exceedances in 2024. See the [exceedance report](docs/exceedance.md).

## Predicting the stored CLASS from concentration profiles

Install the machine learning dependencies with
`.venv/bin/python -m pip install -r requirements-ml.txt`. Train using the
existing official `CLASS` values in the JSON profiles (Reg. (EU) 2019/627:
0 = A ≤230, 1 = B ≤4600, 2 = C ≤46000, 3 = prohibited):

```bash
.venv/bin/python tools/train-mpn.py --task classification --balance none \
  --dataset data/outputs/dataset-2021-2024/data --output-dir data/outputs/class-validation/particles-71x50
.venv/bin/python tools/predict-mpn.py path/to/profile.json \
  --model data/outputs/class-validation/particles-71x50/model.joblib \
  --output data/outputs/class-predictions.json
```

The label is read directly from `CLASS`. Predictors use only `particles` and
`mask`, retaining depths 1–50 m and lags 1–71 hours. The exporter stores
depth 0 and the sampling hour as the first row and column, respectively.
The classifier drops those and orders the retained hours oldest first.
Precropped inputs can be stored in either orientation, with hours still
newest first and depths starting at 1 m.

The temporal input retains a particle channel, an observed-value channel
and a seabed mask channel per depth. Mask 0 excludes that depth, even if a
number is present. Mask 1 with a null particle count indicates an unobserved
hour. A finite zero at a valid depth is an observed zero. The summary
experts derive all aggregates from this same array. The output contains
`CLASS_predicted` and four uncalibrated scores in class order A, B, C,
prohibited. See the [CLASS validation report](docs/class-validation.md) for
results and the distinction from prior feature sets; those reports predate the
official classes and the sigma redistribution and used the earlier six-level CLASS.

[Thesis review](docs/thesis-review.md) audits the thesis evaluation
protocol; `tools/replicate-thesis-protocol.py` reproduces its ~90% accuracy
under leakage and shows honest splits fall below the majority-class rate.

## Predicting MPN from concentration profiles

Install the additional machine learning dependencies in the project environment:

```bash
.venv/bin/python -m pip install -r requirements-ml.txt
```

Once the full JSON dataset is available, train numerical MPN prediction with:

```bash
.venv/bin/python tools/train-mpn.py \
  --dataset data/outputs/dataset-2021-2024/data \
  --output-dir data/outputs/mpn-model
```

The target is the JSON `MPN` field. This defaults to **regression**, predicting
`log1p(MPN)` and converting the result back to nonnegative MPN. It emphasizes
multiplicative differences; the back-transformed prediction is not an unbiased
estimate of arithmetic mean MPN. The tool rejects constant targets.
All profile files must have the same depth/hour shape, matrix, parameter and
depth reference. The manifest, verification and download-checksum JSON files
are excluded. Invalid
profiles, missing training targets and duplicate ID/time pairs cause an error.

The [full-dataset validation](docs/mpn-validation.md) compares the
ensemble with a median baseline and simpler models. For numerical laboratory
reports, reproduce the five-window exposure model with:

```bash
.venv/bin/python tools/train-mpn.py \
  --dataset data/outputs/dataset-2021-2024/data \
  --regression-model exposure --balance none \
  --numeric-lab-provenance data/outputs/lab-homogenization-2021-2024/bivalve_lab_samples.provenance.json \
  --output-dir data/outputs/mpn-validation/numeric-exposure
```

The provenance join preserves true numeric results of 18 and excludes source
results labelled `NEGATIVO`. Filtering takes place after defining the splits so
the evaluation dates are comparable. The exposure model assumes a numeric
reporting outcome and provides a research estimate. The validation report
describes its comparison with a coverage-only control.

The collection of experts comprises:

- Extra Trees on physical exposure summaries.
- Histogram gradient boosting on the same summaries.
- A regularized linear model on the complete log-transformed temporal profiles,
  with a validity channel for every depth.
- An optional convolutional expert with `--rocket`: MiniRocket for regression,
  or MultiRocket–Hydra for classification. Install it separately using
  `.venv/bin/python -m pip install 'aeon>=1.3,<2'`.

The ensemble equally averages expert predictions on the log scale for regression
or class scores for classification. No ensemble weights are fitted to the test
set. Features include the supplied water-column and depth-range totals plus
particle exposure in five depth bands over 6/12/24/48/72-hour windows: mean,
variability, peak, cumulative count, nonzero fraction, trend, and time since peak.
Input columns are reversed to chronological order. Zero counts remain distinct
from missing depths and archive gaps. IDs, timestamps, area names, laboratory
codes and MPN never enter the predictors. The depth mask is retained.

By default, `--balance weighted` gives the tree experts inverse-square-root
frequency weights and partially oversamples rare ranges for the temporal expert.
For numerical regression, ranges are fixed half-decade bins of `log10(1+MPN)`;
these are balancing strata, not scientific or regulatory classes. For
classification, the explicit classes supply the strata. Partial oversampling
raises each stratum toward the geometric mean of its size and the largest
stratum's size. Compare against `--balance none` in a separate output directory.
All balancing, imputation and scaling are fitted inside each training partition.

The optional legacy MPN classification mode accepts user-supplied boundaries.
For example, using **illustrative, non-regulatory** boundaries of 100 and 1000:

```bash
.venv/bin/python tools/train-mpn.py \
  --dataset data/outputs/dataset-2021-2024/data \
  --output-dir data/outputs/mpn-classes \
  --task classification --class-boundaries 100 1000 --balance smote
```

This defines class 0 as MPN < 100, class 1 as 100 <= MPN < 1000, and class 2 as
MPN >= 1000. Classification predicts a range, not a numerical MPN. Choose
boundaries appropriate to the actual analysis before evaluating. SMOTE adds a
fourth expert: logistic regression trained on synthetic **scaled numerical
summary features**, rather than mixing physical depth–time profiles or masks.
Its neighbour count adapts to the smallest training class. If a training class
has only one instance, that expert falls back to random oversampling. A training
partition containing only one class is rejected. Classification scores after
balancing are uncalibrated and should not be interpreted as risk probabilities.

Validation defaults to the latest 20% of UTC sampling days as an untouched
holdout. Earlier data undergo expanding-window cross-validation, keeping every
sampling day together across sites. Training observations within one complete
profile duration of validation/test data are purged (72 hours for this dataset).
This gap prevents overlapping input histories across temporal partitions.
`--purge-hours` can increase the gap, and `--folds` controls the number of folds.
For generalization to new locations, `--split area` instead holds out entire
`AREA_ID` groups; its folds are grouped by area and are not chronological.
Neither mode resamples validation or test data. Additional related samples
spanning different days/areas must be deduplicated or grouped upstream if needed.

Outputs include `report.json`, `validation-predictions.json`,
`holdout-predictions.json`, and `model.joblib`. The report records exact partition
membership, source file hashes, configuration, versions, per-expert metrics and
a training-only baseline. Regression reports MAE, RMSE, RMSLE, and error by target
range; classification reports macro-F1, balanced accuracy, class recall and
confusion matrices. Compare these against the baseline before deployment.
After evaluation, `model.joblib` is refitted on all eligible labelled profiles. The
holdout scores describe the earlier development-only fit, not that refitted
artifact. Use a fresh future dataset for further unbiased evaluation.

Predict a file or directory, with or without an `MPN` field:

```bash
.venv/bin/python tools/predict-mpn.py \
  data/outputs/dataset-2021-2024/data \
  --model data/outputs/mpn-model/model.joblib \
  --output data/outputs/mpn-predictions.json
```

Prediction validates the input schema against training. Numerical outputs include
each expert's prediction and the ensemble prediction. Classification outputs
include the predicted class and the ensemble class scores. Use the same Python
environment for training and prediction, and load only trusted joblib models.

Run the machine learning checks with:

```bash
.venv/bin/python -m unittest discover -s tools -p 'test_mpn_model.py' -v
```

Validation commands on the server:

```bash
.venv/bin/python tools/verify-samples.py data/outputs/lab-homogenization-2021-2024/bivalve_lab_samples.csv
.venv/bin/python tools/verify-dataset.py data/outputs/dataset-2021-2024 \
  --samples data/outputs/lab-homogenization-2021-2024/bivalve_lab_samples.csv
```

The sample verifier reopens each used history and checks the CSV depths against
the assigned `h` cells. The dataset verifier checks active selection, integer
levels, exact depth-bin sums, and both total series against native sigma-layer
counts for available archive hours. It saves `verification.json` in the dataset.
