# Clean-room analysis of the homogenized 2021–2024 dataset

## Homogenization and legal classes

`tools/homogenize-dataset.py` writes `data/outputs/dataset-2021-2024-homogenized/`
and leaves the verified original untouched.

**Reporting floor.** Every MPN of 18 becomes 67, the latest laboratory
labelling of a negative result. That is 237 samples:

- 233 were "NEGATIVO" in the source sheets, which `prepare-samples.py` had
  mapped to 18: 11 in 2022 and 222 in 2023.
- 4 were numeric "18" results in 2021.

Each changed profile keeps `MPN_REPORTED`, `MPN_HOMOGENIZED` and
`LAB_RESULT_STATUS`. Fourteen other numeric results below 67 (1, 10, 20, 25,
45, 64) are genuine reports and are unchanged.

**Legal class per sample.** The classes follow Reg. (EU) 2019/627, Articles
53–55 (E. coli MPN per 100 g), with inclusive limits:

| CLASS | CLASS_NAME | MPN | samples |
|---:|---|---|---:|
| 0 | A | ≤ 230 | 858 |
| 1 | B | 230 – 4600 | 143 |
| 2 | C | 4600 – 46000 | 14 |
| 3 | prohibited | > 46000 | 2 |

- **Tolerance bands.** `LEGAL_TOLERANCE` marks results inside the bands the
  regulation tolerates for a minority of an area's samples: 100 samples in A's
  230–700 band, and 14 in B's 4600–46000 band.
- **Stored class.** `tools/create-dataset.py` now stores this official class
  in `CLASS`; the homogenization checks it and stops on any mismatch.
- **The homogenization changes no legal class,** because 18 and 67 are both
  class A. It matters only for MPN regression and the old class 0.

`homogenization.json` lists every changed sample, with the source and output
fingerprints and the tool hash.

## Clean-room protocol

`tools/cleanroom-analysis.py` was written from the documented file format
only:

- 51 depth rows (0–50 m)
- 72 hourly columns, newest first, including the sampling hour
- a binary depth mask
- MPN and CLASS labels

It imports no project module and reuses no earlier feature, model or result.
These were fixed before running it:

- five questions
- eight exposure features
- a regularized logistic model (C = 0.1, class weights)
- the validation splits
- a fixed seed and 500 label permutations

One exploratory check (E1) was added after seeing Q2 and is labelled as such.
Results go to `data/outputs/cleanroom/report.json`.

```bash
.venv/bin/python tools/homogenize-dataset.py   # Python >= 3.11, standard library only
.venv/bin/python tools/cleanroom-analysis.py
```

"Unsafe" means MPN > 230 (class B or worse): 159 samples, 15.6%.

## Results

### Q1 – Integrity: no issues

All 1017 profiles pass every check:

- 51 × 72 shape and a binary mask
- no values below the seabed and no negative counts
- the levels sum to the stored 0–50 m hourly total
- no MPN of 18 remains
- CLASS equals the legal rule
- every time has a timezone
- no duplicate ID and time

### Q2 – Labels

| year | A | B | C | prohibited | unsafe |
|---|---:|---:|---:|---:|---:|
| 2021 | 163 | 21 | 2 | 0 | 12% |
| 2022 | 268 | 58 | 7 | 2 | 20% |
| 2023 | 250 | 32 | 2 | 0 | 12% |
| 2024 | 177 | 32 | 3 | 0 | 17% |

- **Before homogenization, 2023 looked like a different dataset**, with 222
  class-0 samples. Now its class distribution matches the other years.
- **MPN is coarse.** There are 108 distinct values; 67 alone accounts for 727
  samples and 230 for 24.
- **Season.** The unsafe fraction peaks in February (28%) and December (22%)
  and is lowest in September (3%).
- **Area classification.** Applying the regulation to each area and year with
  at least 6 samples gives 33 A, 23 B, 2 C and 2 not classifiable (19 have too
  few samples).
- **Areas keep their class from year to year.** 1500012 and 1500032 are B in
  all four years; 1500013 and 1500021 are A in all four years.

### Q3 – Replicates: the labels themselves are noisy

There are 345 groups of samples from the same area at the same hour,
containing 873 samples and 733 pairs. They share the same simulated exposure.

- **Pair agreement.** Safe/unsafe agreement between pairs is 87.6%, against
  73.6% expected by chance: Cohen's κ = 0.53, which is only moderate.
- **Group agreement.** 285 of the 345 groups agree on the legal class.
- **Conflicts.** 37 groups of byte-identical particle profiles, with 135
  samples, contain both safe and unsafe results.

Sampling and laboratory variability alone flip the safe/unsafe outcome in
about one pair of replicates in eight. A per-sample predictor that sees only
the exposure cannot do better than these replicates agree with each other.

### Q4 – Exposure versus safety: no significant difference

The table gives the Mann–Whitney AUC of unsafe against safe. Values above 0.5
mean more particles in unsafe samples; q is the Benjamini–Hochberg-adjusted p
over all 40 tests.

| feature | all years | 2021 | 2022 | 2023 | 2024 |
|---|---:|---:|---:|---:|---:|
| water-column mean, 72 h | 0.53 | 0.62 | 0.51 | 0.63 | 0.41 |
| water-column mean, 24 h | 0.54 | 0.66 | 0.53 | 0.62 | 0.37 |
| water-column max, 72 h | 0.55 | 0.63 | 0.53 | 0.62 | 0.42 |
| hours with particles | 0.50 | 0.67 | 0.48 | 0.59 | 0.38 |
| 0–10 m layer mean, 72 h | 0.53 | 0.61 | 0.53 | 0.63 | 0.40 |
| 0–10 m layer mean, 24 h | 0.54 | 0.65 | 0.55 | 0.60 | 0.38 |
| hours since particles | 0.51 | 0.35 | 0.47 | 0.51 | 0.63 |
| water levels | 0.49 | 0.52 | 0.46 | 0.48 | 0.49 |

- **No test is significant** after correction (smallest q = 0.07).
- **The direction flips in 2024.** In 2021 and 2023 unsafe samples had
  somewhat more particles. In 2024 they had fewer: unsafe samples received
  less simulated contamination.

### Q5 – Prediction: indistinguishable from shuffled labels

| validation | AUC | average precision (prevalence 0.156) | 95% permutation null AUC | p |
|---|---:|---:|---|---:|
| 5-fold grouped by week | 0.50 | 0.17 | 0.42–0.56 | 0.54 |
| leave one year out | 0.45 | 0.14 | 0.43–0.56 | 0.92 |

Leave-one-year-out AUC by test year: 2021 0.45, 2022 0.47, 2023 0.49,
2024 0.37.

### E1 – Area history (exploratory)

For each year from 2022 on, the area's unsafe fraction in earlier years was
used to rank that year's samples. The AUCs are 0.46 (2022), 0.67 (2023) and
0.52 (2024).

Areas keep their legal class across years, but past rates rank individual
samples well only in 2023.

## Conclusions

1. **The homogenized dataset is internally consistent.** The 2023 artefact
   is gone, and the legal class is a deterministic function of MPN.
2. **The labels set a hard ceiling.** Replicates with identical exposure
   agree only moderately (κ = 0.53). Per-sample accuracy is bounded well below
   100% whatever the model.
3. **The particle exposure as simulated carries no detectable information**
   about whether a sample is safe. None of the pre-specified features differs
   significantly. A regularized model is indistinguishable from shuffled labels
   under both validation schemes, and the relationship reverses in 2024.
4. **What is stable is spatial and seasonal.** Some areas are B every year,
   and unsafe results concentrate in winter.
5. **For operational use,**
   - classify areas from their history and season, as the regulation itself
     does over a series of samples;
   - treat the particle model as a hypothesis to improve, not as a predictor.

   The particle model needs real sampling times, time-varying source loads
   (sewer overflows, river discharge) and validation against these replicate
   limits.

These conclusions agree with the earlier, independently coded studies
([class-imbalance](class-imbalance.md), [exceedance](exceedance.md)). This
analysis shares no code with them.
