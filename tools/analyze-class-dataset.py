#!/usr/bin/env python3
"""Describe the 1017-profile dataset for CLASS prediction: labels, masks, duplicates, signal.

Usage: tools/analyze-class-dataset.py [dataset_dir]
"""

import collections
import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kruskal, spearmanr
from sklearn.metrics import roc_auc_score

source = sys.argv[1] if len(sys.argv) > 1 else "data/outputs/dataset-2021-2024/data"
R = [json.loads(Path(p).read_text()) for p in sorted(glob.glob(f"{source}/*.json"))]
R = [r for r in R if "particles" in r]
print("n", len(R))
cls = np.array([r["CLASS"] for r in R])
yr = np.array([r["DATE_TIME"][:4] for r in R])
mpn = np.array([r["MPN"] for r in R])
print("CLASS overall", dict(sorted(collections.Counter(cls).items())))
for y in sorted(set(yr)):
    print(" ", y, dict(sorted(collections.Counter(cls[yr == y]).items())))
print("MPN values top", collections.Counter(mpn).most_common(10))
P = np.array([np.array(r["particles"], dtype=float) for r in R])  # n,51,72
M = np.array([r["mask"] for r in R])
wet = M.sum(1)
print("wet levels (mask sum) quantiles", np.percentile(wet, [0, 10, 25, 50, 75, 90, 100]))
print("levels with mask 1 but null values frac", np.mean(np.isnan(P)[M[:, :, None].repeat(72, 2) == 1]))
print("null hours per sample (all wet levels null) median", np.median(np.isnan(P).all(1).sum(1)))
tot = np.nansum(P, axis=1)  # n,72
print("all-zero profiles", int((tot == 0).all(1).sum()), "frac hours zero", float((tot == 0).mean()))
print("total particles per hour quantiles", np.percentile(tot, [50, 75, 90, 99, 100]))
h = [hashlib.md5(np.nan_to_num(p, nan=-1).tobytes() + bytes(m)).hexdigest() for p, m in zip(P, M)]
c = collections.Counter(h)
dup = sum(v for v in c.values() if v > 1)
print("profiles sharing an identical copy", dup, "groups", sum(1 for v in c.values() if v > 1))
conf = collections.defaultdict(set)
for hh, k in zip(h, cls):
    conf[hh].add(k)
print("identical-profile groups with conflicting CLASS", sum(1 for v in conf.values() if len(v) > 1))
days = collections.Counter(r["DATE_TIME"][:10] for r in R)
print("sampling days", len(days), "samples/day median", np.median(list(days.values())), "max", max(days.values()))
areas = collections.Counter(r["AREA_ID"] for r in R)
print("areas", len(areas))
# per-day class homogeneity
dd = collections.defaultdict(list)
for r in R:
    dd[r["DATE_TIME"][:10]].append(r["CLASS"] >= 1)  # official class B or worse: MPN > 230
hi = [v for v in dd.values() if any(v)]
print("days with >=1 exceedance", len(hi), "mean fraction exceeding on those days", np.mean([np.mean(v) for v in hi]))
lt = np.log1p(tot)
feats = {
    "mean_72h": lt.mean(1),
    "mean_24h": lt[:, :24].mean(1),
    "max_72h": lt.max(1),
    "nonzero_frac": (tot > 0).mean(1),
    "wet_levels": wet,
    "surface_mean": np.log1p(np.nan_to_num(P[:, 1:6])).sum(1).mean(1),
}
yb = cls >= 1
for k, v in feats.items():
    print(
        f"{k:14s} spearman vs logMPN {spearmanr(v, np.log10(mpn)).correlation:+.3f}  AUC(CLASS>=1) all {roc_auc_score(yb, v):.3f} ",
        " ".join(f"{y}:{roc_auc_score(yb[yr == y], v[yr == y]):.2f}" for y in sorted(set(yr))),
    )
print("kruskal mean_72h by class p=", kruskal(*[feats["mean_72h"][cls == k] for k in np.unique(cls)]).pvalue)
for k in np.unique(cls):
    print(
        " class",
        k,
        "median mean_72h",
        round(float(np.median(feats["mean_72h"][cls == k])), 3),
        "n",
        int((cls == k).sum()),
    )
