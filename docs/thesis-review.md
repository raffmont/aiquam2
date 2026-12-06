# Review of the thesis *Predicting the bacteria contamination in farmed mussels at scale*

C. G. De Vita, Ph.D. thesis, XXXVII cycle, University of Naples "Parthenope"
(draft PDF, 153 pages). Page numbers below are the printed ones.

## Verdict

The engineering contribution holds up: the WRF → ROMS → WaComM++ → AIQUAM++
chain, the DagOnStar orchestration, the MPI/OpenMP/CUDA inference engine and
the operational deployment. The predictive claim does not hold up: "90% accuracy
in classifying contamination levels" (Abstract, Sec. 1.5, Sec. 7.1). The
evaluation protocol in Chapters 5–6 has two kinds of leakage, label-aware sample
selection and SMOTE before the split. Rebuilt on this repository's 2021–2024
data, that protocol gives ~90% even though honest splits of the same data
do worse than always predicting the most common class. With randomly permuted
labels, it still gives 70–82%.

The thesis should present the predictive component as a feasibility prototype
and drop the 90% figure, unless it is re-evaluated with the protocol in
[Required fixes](#required-fixes-before-submission).

## 1. Critical: the reported accuracy is an artefact of the protocol

### 1.1 The test set contains synthetic samples

Chapter 5 (p. 81) gives 105 real samples: class 0 = 62, class 1 = 12,
class 2 = 29, class 3 = 2. SMOTE expands them to 248 rows (62 per class).
Table 6.1 (p. 97) evaluates on 35 rows: **8 / 9 / 9 / 9** per class.

- Only **2** real samples exceed 4600 MPN, yet the test set has **9**.
- Only **12** real samples fall in class 1, yet the test set has 9, which
  would leave 3 for training.
- The real majority class (62 samples) gets only 8 test rows.

The only composition consistent with these numbers is a stratified split of the
SMOTE-balanced 248 rows (35/248 ≈ 14%). So SMOTE ran **before** the split. This
contradicts p. 80: "SMOTE is applied to the training set". Every class-3 test
row is an interpolation between the same two real points, and those points are
in the training set. That explains why **all seven models score 9/9 (100%) on
>4600**: the task is trivial, not a sign of skill.

### 1.2 Samples were selected using the label

Sec. 5.3 (p. 75–76) removes data points that "do not show meaningful
correlations" between particle concentration and bacterial contamination. A
person looking at the label did this through the Talco interface. Keeping only
the samples that agree with the expected relationship builds the conclusion
into the dataset. The 2022–2023 restriction (p. 80, "more coherent") is the
same kind of label-informed choice.

### 1.3 Replication on independent data

[`tools/replicate-thesis-protocol.py`](../tools/replicate-thesis-protocol.py)
rebuilds a thesis-like input: a univariate 72-hour water-column particle series,
gaps interpolated. It also uses the thesis's four classes (≤78, ≤230, ≤4600,
>4600) and its best model (5-NN). Each run draws 105 real 2022–2023 profiles
with the thesis class composition, over 200 seeds
([full results](../data/outputs/thesis-review/protocol-replication.json)).

| Protocol | Accuracy (5–95%) | Majority-class rate of test set |
|---|---:|---:|
| Thesis: SMOTE on all rows, then 35-row stratified split | 72.3% (59.9–82.9) | 25.7% |
| Same, **labels randomly permuted** | 69.7% (57.1–82.9) | 25.7% |
| Thesis + label-aware cleaning (keep rows whose neighbours share their label) | **89.8%** (82.9–97.1) | 25.7% |
| Same, **labels randomly permuted** | **82.0%** (71.3–91.4) | 25.7% |
| Honest: split real rows first, SMOTE on training only | 39.1% (25.7–54.3) | 58.5% |
| Honest, sampling days kept on one side | 34.3% (18.9–51.3) | 59.1% |
| Honest, train 2021–2023 and test all of 2024 (212 profiles) | 39.2% | 68.9% |

The leaky protocol with cleaning reproduces the thesis headline: 89.8% here,
91.4% for KNN in Table 6.1. Permuted labels lose only 8 points. In the example
run, the >4600 class is 9/9 correct with permuted labels too, as in Table 6.1.
Under honest splits, KNN is **worse than predicting the majority class**. This
matches the repository's larger benchmarks on the 2024 holdout: no classifier
beat the majority baseline on macro-F1
([class validation](class-validation.md),
[thesis-inspired benchmark](class-validation-thesis.md)).

Limits of the replication: the thesis summed `conc` over each farm polygon
plus a 2-cell halo, while these profiles use one cell chosen within 150 m. The
manual cleaning is only approximated by the neighbour-agreement rule. Neither
limit affects the main point: under the thesis protocol, a model with no real
signal still scores 70–82%.

### 1.4 Other evaluation weaknesses

- **The ensemble is never evaluated.** The Abstract, Sec. 4.2 and Sec. 6.4
  present majority voting as the final predictor, but Table 6.1 reports only
  individual models. The "90%" matches KNN alone (91.4%). Tie-breaking (7
  voters, 4 classes) is unspecified. Sec. 1.5 and the Fig. 4.1 caption say
  "*weighted* majority vote", while Sec. 4.2 and 6.4 say plain majority.
- **There is no baseline.** The majority-class rate and a persistence or
  area-climatology control are absent.
- **n = 35 with no uncertainty.** The 95% Wilson interval for 32/35 is
  78–97%. All seven models are within ~1–2 test samples of each other on three
  of four classes.
- **The split is undefined.** Train/validation/test sizes, randomisation and
  grouping are not given. Repeated samples on the same day and farm, which
  have identical inputs, end up on both sides of a random split. This
  repository found 52 groups of identical inputs with conflicting labels.
- **Early stopping and model selection use the same small validation set**
  that guides the choice among seven architectures.
- **Sec. 7.1 / Fig. 7.1 is anecdotal.** One 2024 site and event, chosen
  after the fact, does not validate a forecast. The 2024 test above is the
  systematic version.

## 2. Labels and domain

- **The class thresholds are inconsistent.** Chapter 5 (p. 80) uses ≤78 / ≤230
  / ≤4600 / >4600. Chapter 6 and Table 6.1 use 0–67 / 67–230. This is not
  cosmetic: **490 of the 1,017 profiles here have MPN = 67**, so the choice
  between 67 and 78 decides the class of almost half the data.
- **The thresholds are not regulatory.** Reg. (EU) 2019/627 classifies areas
  by E. coli/100 g: class A ≤230 (80% of samples, the rest ≤700); class B ≤4600
  (90%, the rest ≤46,000); class C ≤46,000. The 78/67 boundary has no legal
  meaning, and the class ">230–4600" merges the A tolerance band (≤700) with B.
  This repository's six classes follow the legal limits (18 / 230 / 700 / 4600
  / 46,000).
- **Class 0 depends on how the lab reports results.** In the source workbooks,
  222 of the 233 "NEGATIVO" results (stored as 18) come from 2023. The
  thesis's class 0 dominance (62/105, 2022–2023 data) is likely partly a
  change in reporting, not exposure ([label review](class-validation-followup.md)).
- **p. 10:** "Class B … with *stricter* microbial contamination limits than
  Class A" is backwards. Class B limits are looser.
- **p. 7–8:** Reg. (EC) 1881/2006 sets no limit for copper. The 0.5 mg/kg
  limit in bivalves is for **mercury** (lead 1.5, cadmium 1.0 are correct).
  1881/2006 has been replaced by Reg. (EU) 2023/915.
- **p. 5–6, 9:** D.Lgs. 530/92 / Dir. 91/492/EEC and Reg. 853–854/2004 are
  cited as current. Official controls now fall under Reg. (EU) 2017/625 and
  2019/627, and the 230/700 market criterion under Reg. (EC) 2073/2005 as
  amended. D.Lgs. 152/99 has been replaced by D.Lgs. 152/2006, and its
  "seven macro-descriptors" list should be checked against the source.
- **The physics–biology link is assumed, not shown.** Inert particles with no
  decay (Sec. 3.1.3) treat a bacterial load as conservative. E. coli die-off
  (T90 of hours, depending on light, temperature and salinity) and mussel
  uptake and depuration kinetics are not modelled or discussed. This
  repository found a Spearman correlation of 0.033 between mean exposure and
  MPN ([MPN validation](mpn-validation.md)).

## 3. Code in the thesis (Listings 5.1–5.2, p. 74–75)

1. **Listing 5.1 never stores its result.** `data` is filled, then
   `db.session.commit()` runs without assigning it to `measurement.timeseries`.
   Either the listing is truncated or the code has a bug.
2. **The sampling time is fixed at 10:00 Europe/Rome** for every sample. The
   lab sheets carry only dates. The assumption needs stating and a sensitivity
   check (this repository uses noon).
3. **Failures become data.** `getConc` returns `-100` on *any* exception
   (bare `except Exception`). Unless every −100 is later caught, missing
   archive hours enter the series as negative concentrations, and
   interpolation (Sec. 5.3.1) can spread them. Return `NaN` and log the error.
4. **The halo is asymmetric.** `range(i_min - 2, i_max + 2)` covers −2…+1
   cells, because `range` excludes its stop value. Use `i_max + 3`.
5. **The aggregate scales with farm size.** Summing `conc` over the bounding
   box and *all* sigma levels makes large or deep farms look more exposed. It
   also ignores the layers where mussels hang and sigma-layer thickness. Use a
   mean over the polygon cells, or a sum weighted by cell volume, restricted
   to the farmed depth range.
6. **Small issues.** Only `coordinates[0][0]` (the first polygon of a
   MultiPolygon) defines the box. The netCDF `Dataset` is never closed. `bbox`
   is unused. 73 values (hours 0…72) are called a "72-hour" series, and
   Listing 4.2 confirms `input_shape [1, 73, 1]`.
7. **Inputs do not match Sec. 3.1.4.** That section says the inputs include
   temperature and salinity. Listings 4.2 and 5.1 show a univariate particle
   series.

## 4. Internal inconsistencies and typos

| Where | Issue | Fix |
|---|---|---|
| Table 6.1 | 8/9 printed as 88.8%, 31/35 as 88.5%, 29/35 as 82.8%, 5/9 as 55.5%, 6/9 as 66.6%, 7/9 as 77.7% (elsewhere 77.8%) | Round consistently: 88.9, 88.6, 82.9, 55.6, 66.7, 77.8 |
| Sec. 6.3.7 vs Table 6.1 | Text: KNN 88.9% on 0–67 and 66.6% on 67–230. Table: 8/8 (100%) and 9/9 (100%), with 6/9 on 230–4600 | Align the text with the table. 8/8 cannot give 88.9% |
| Sec. 6.4 bullet on KNN | Says "100%" on lowest and highest, then "moderately well for 230–4600 … lower accuracy of 66.6%" | One statement |
| Sec. 6.3.1 | Informer called "conservative" (errs toward the higher class) but then said to misclassify ">4600 into a lower class" | Check the confusion matrix and pick one |
| Sec. 6.3.3 | The CNN confusion matrix is cited as Fig. 6.4 (DLinear) | Fig. 6.6 |
| Sec. 6.3.2–6.3.6 | Class labels 0–67 vs Chapter 5's ≤78 | Use one set of thresholds |
| Sec. 6.2.1 | Focal loss uses a scalar α (0.35–0.75) for 4 classes. A scalar only rescales the loss and does not rebalance classes | Per-class α vector, or say α is unused |
| Sec. 6.3 | DLinear "strong seasonal and trend components" | A 72-hour window cannot show seasonality; say diurnal or tidal |
| Ch. 6 intro | Lists six models, but KNN is the seventh in 6.3.7 | Add KNN |
| Sec. 7.1 | ">90% in moderate and high contamination" | Table 6.1 KNN: 66.7% on 230–4600 |
| Eq. 3.10 | Lower limit `t` | `t₁` |
| Sec. 3.1.3 | "Algorithm 0" | Algorithm 1 |
| Sec. 4.1.5 | DTW defined with `arg min` and an over-indexed path `w1,…,wk,wK` | `min` over paths `W = (w1,…,wK)` |
| Chapter 5 class list | Order 0, 2, 1, 3 | 0, 1, 2, 3 |
| "Class 3.0" (p. 81) | Float leaks into prose | Class 3 |
| Abstracts #1 (EMS 2024) | Its abstract text is a copy of the federated-learning paper's abstract | Insert the EMS abstract |
| Journal #1 abstract | "exstimulate" | "estimate"/"simulate" |
| Conference #2 | No year; repository link instead of the DOI | Add year and DOI |
| Abstract | "Escherichia Coli" | *Escherichia coli* |
| Sec. 5.4.1 | SMOTE with default k = 5 cannot run on a 2-sample class | State the k used (k = 1 at most for class 3) |

## Required fixes before submission

1. **Re-evaluate honestly.** Split first, by sampling day or later period,
   with no row of a day or farm on both sides. Apply SMOTE (if used) inside
   the training fold only. Keep a final test period, such as 2024, untouched.
   Report the majority-class baseline, balanced accuracy and macro-F1,
   per-class confusion matrices, and intervals over repeated splits.
2. **Remove label-aware cleaning,** or replace it with rules fixed before
   looking at labels (archive completeness, sampling metadata). Report how
   many samples each rule removes.
3. **Evaluate the actual ensemble** with the stated voting rule and
   tie-breaking, and say whether votes are weighted. If not weighted, remove
   "weighted".
4. **Use regulatory classes** (≤230, ≤700, ≤4600, >4600) or justify 78/67.
   Use one definition throughout and say how "<18"/NEGATIVO is encoded.
5. **Reframe the claims** (Abstract, 1.5, 7.1, Conclusion). Present AIQUAM++
   as an operational, scalable inference framework whose predictive skill is
   preliminary. The honest numbers above, and the repository's 2024 holdout
   results, should be reported as they are.
6. **Fix the regulatory errors** in Sec. 1.2.3 and 1.3 and the Listing 5.x
   bugs, and correct the table and typos above.

## Suggested next steps for the science

- **Change the target.** An operational decision is binary: will the next
  sample exceed 230 (or 700)? Score it with precision and recall at a fixed
  alert rate, against prevalence. The repository's screening study
  ([followup](class-validation-followup.md)) is a start.
- **Add the drivers the particles leave out:** catchment rainfall and river
  or overflow discharge (with release times known in advance), sea
  temperature, salinity and solar radiation (for die-off), and a decay term
  in WaComM++.
- **Model the reporting process:** censoring at <18 and the lab change in
  2023.
- **Compare area-wide aggregation with a single selected cell** on the same
  samples. This needs the WaComM archive and the farm polygons.
- **Confirm any improvement on a future period** (2025+), never on data
  already used to choose a model.

To reproduce the replication from the repository root:

```bash
.venv/bin/python tools/replicate-thesis-protocol.py
```
