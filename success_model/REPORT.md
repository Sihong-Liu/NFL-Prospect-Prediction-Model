# Drafted-only success model report

This experiment changes only the graded-population filter. The AV/availability label, all 32 features, candidate models, tuning objective, and prospect population are unchanged. The baseline is commit `bd9a0f4`; both versions use the same input CSV. Cole's production models are a separate experiment on a separate branch.

The college-data shortcut is substantially reduced for QB. The selected drafted-only tree is Extra Trees with `min_samples_leaf=5`.

| QB feature | Baseline tree importance | Drafted-only tree importance |
|---|---:|---:|
| `has_college_stats` | 51.180% | 1.833% |
| `college_pass_yds` | 2.255% | 5.162% |
| `college_pass_td` | 2.231% | 5.468% |

The aggregate comparison below sums the top-10 hit counts over positions. For a like-for-like evaluation, the baseline column uses the old model's existing drafted-only output, rather than its output including undrafted players. All comparisons use the same drafted, labeled test players: 230 in 2018 (57 successful) and 222 in 2019 (42 successful).

| Year | Baseline tree | New tree | Baseline logistic | New logistic | Draft order |
|---|---:|---:|---:|---:|---:|
| 2018 | 31 | 32 | 30 | 30 | 40 |
| 2019 | 21 | 23 | 25 | 26 | 34 |

The new per-position results are:

| Position | Year | Players | Successful | Tree top-10 | Logistic top-10 | Draft-order top-10 |
|---|---:|---:|---:|---:|---:|---:|
| DB | 2018 | 42 | 11 | 3 | 3 | 6 |
| DB | 2019 | 49 | 4 | 1 | 2 | 2 |
| DL | 2018 | 38 | 7 | 4 | 2 | 3 |
| DL | 2019 | 29 | 6 | 4 | 4 | 6 |
| LB | 2018 | 34 | 9 | 5 | 5 | 7 |
| LB | 2019 | 29 | 7 | 5 | 5 | 5 |
| OL | 2018 | 35 | 10 | 3 | 4 | 5 |
| OL | 2019 | 39 | 8 | 3 | 4 | 5 |
| QB | 2018 | 10 | 3 | 3 | 3 | 3 |
| QB | 2019 | 10 | 2 | 2 | 2 | 2 |
| RB | 2018 | 20 | 2 | 2 | 2 | 2 |
| RB | 2019 | 22 | 5 | 2 | 2 | 5 |
| ST | 2018 | 6 | 3 | 3 | 3 | 3 |
| ST | 2019 | 5 | 1 | 1 | 1 | 1 |
| TE | 2018 | 15 | 7 | 5 | 5 | 6 |
| TE | 2019 | 14 | 3 | 2 | 3 | 3 |
| WR | 2018 | 30 | 5 | 4 | 3 | 5 |
| WR | 2019 | 25 | 6 | 3 | 3 | 5 |

QB has exactly 10 test players per year, and ST has fewer than 10. Their top-10 counts select the entire position group and cannot show ranking improvement. QB average precision gives a more useful diagnostic:

| Year | Players | Successful | Baseline tree AP | New tree AP | Baseline logistic AP | New logistic AP | Draft-order AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2018 | 10 | 3 | 0.7556 | 0.6667 | 1.0000 | 1.0000 | 0.7556 |
| 2019 | 10 | 2 | 0.2679 | 0.1736 | 0.5000 | 0.2917 | 1.0000 |

Removing the shortcut does not establish improved QB prediction: QB AP declined despite the more credible importance profile. Across positions, the tree gained one top-10 hit in 2018 and two in 2019, but draft order still leads. Small QB and ST samples limit the strength of these comparisons. The whole drafted-class top-20 results are tree/logistic/draft-order hits of 10/10/17 in 2018 and 7/4/16 in 2019.

Validation used Python 3.13.3 and scikit-learn 1.9.1. The new data tests first failed against the old implementation (4 failed, 2 passed); the full suite then passed (15 passed). The original training script regenerated all eight CSVs and nine local model bundles. Additional artifact checks verified that all 452 test predictions are drafted, both within-position comparison tables are identical, all 1,693 prospect rows are preserved, and every saved bundle retains the original feature list. No importance threshold was used to tune or pass a test.
