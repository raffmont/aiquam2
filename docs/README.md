# Reports

| Report | Topic |
|---|---|
| [cleanroom-analysis.md](cleanroom-analysis.md) | Homogenized labels (MPN 18→67, legal Reg. (EU) 2019/627 classes) and an independent clean-room analysis |
| [thesis-review.md](thesis-review.md) | Audit and replication of the PhD thesis protocol |
| [class-imbalance.md](class-imbalance.md) | Cost-sensitive regulatory-class prediction from particles only; recommended production methodology |
| [exceedance.md](exceedance.md) | MPN > 230 with site history, WRF rain/runoff/SST and the operational aiq3 comparator |
| [explainability.md](explainability.md) | Grouped permutation importance of the CLASS models |
| [class-validation.md](class-validation.md) | CLASS ensemble validation ([thesis](class-validation-thesis.md), [follow-up](class-validation-followup.md), [all classes](class-validation-all-classes.md), [conservative](class-validation-conservative.md)) |
| [mpn-validation.md](mpn-validation.md) | Full-dataset MPN regression validation |

The JSON results these reports link to live under `data/outputs/`. That folder
is git-ignored with the rest of `data/`, so those links resolve only in a
working copy that holds the data. Each JSON carries a `provenance` block (code
hashes, package versions, data fingerprint). It can be regenerated with
`tools/reproduce.sh` (`--full` for the torch/aeon benchmarks), and
`tools/extract-drivers.py` runs on the CCMMMA server.
