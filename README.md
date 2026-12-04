# NFL Prospect Prediction Model
Step 1: Define "successful" using the existing AV/availability composite exported by `success_label_and_inputs.ipynb`. Quality is the higher of a player's career AV percentile and AV-per-16-games percentile against drafted training players at the same position who reached 16 games. Availability is `100 * min(g, 80) / 80`. The composite is `0.6 * quality + 0.4 * availability`, and a score of at least 85 is successful. Players with fewer than 16 games score zero. This is not the previously proposed three-starter-season-or-Pro-Bowl label.

Step 2: Decide what the computer gets to look at. It should only see things a team knows before the draft: height, weight, combine results (40-yard dash, bench press, jumps) and college stats. It must not see NFL stats like Pro Bowls or games played. Those are the answers, so letting it see them would be cheating.

Step 3: Clean the data. This was Sarah's job, so someone else needs to take it over. In practice it means:

Open the file in Python. It uses semicolons instead of commas, so load it with pd.read_csv('nfl_draft_dataset.csv', sep=';').
Delete the three nearly empty columns: Wonderlic, 3-cone and 60-yard shuttle.
Fill in blank values so the computer doesn't crash on them.

Step 4: Split the players into groups by draft year.

Use the `group` column from Ben's `success_label_and_inputs.ipynb`.

| Group | Draft classes | Use |
|---|---|---|
| train | 1987-2014 | Fit preprocessing and models on drafted, labeled players only. |
| tune | 2015-2017 | Choose model settings using drafted, labeled players only. |
| test | 2018-2019 | Compare final models and draft order on the same drafted, labeled players. |
| prospect | 2020 onward | Rank players within each class. Ben's historical export covers 2020-2024. Sihong's prediction deliverable covers 2025-2026. |

Step 5: Set up the "real scouts" score to compare against. Draft position is the scouts' opinion: a 1st overall pick is who scouts thought was best. Your computer's guesses get compared against that.

Step 6: Train the computer. Use a Python library called scikit-learn and try two methods:

Logistic regression: a simple method that gives each stat a weight, so you can see how much it matters.
Random Forest and Extra Trees: tree ensembles that can capture nonlinear relationships.

Each one is about 5 lines of code.

Step 7: Give it the exam. Have each method guess which 2018–2019 players became successful, then score how often it was right compared with draft position.

Step 8: Find out which stats mattered most. Look at the weights from the simple method for each position. For example, does the 40-yard dash matter more for receivers than for linemen?

Step 9: Make charts. One chart comparing the computer to the scouts, and one showing the most important stats for each position.

Step 10: Write the report and clean up GitHub. Explain each step above, show the charts, and list what didn't work. Add a README that explains how to run the code.

| Member | Responsibility | Handoff |
|---|---|---|
| **Ben** | **Data preparation and labels.** Prepare one row per player, standardize the pre-draft features, and export the existing AV/availability composite success label. | A historical player table and a list of model input columns. Use the same column names and units for the 2025–2026 prospect data. |
| **Kevin** | **Model training.** Train logistic regression and tree ensembles on drafted, labeled **1987-2014** players and tune on drafted, labeled **2015-2017** players. Generate success probabilities for the drafted, labeled **2018-2019** test players. | Two saved model pipelines, a table of test predictions keyed by player, and feature importance values for your charts. |
| **Cole** | **Scouting baseline and evaluation.** Rank the **2018-2019** test players by actual draft pick within each class. Compare that ranking with both models on the same players using an agreed metric, such as how many successful players each ranking places in its top 20. | A comparison table for your charts and a short interpretation for the report. |
| **Sihong** | **Prediction pipeline and visualization.** Load Kevin’s saved pipelines, score the **2025–2026** prospects, and rank them within each class. Turn Cole’s comparison table and Kevin’s feature importance values into figures. | A runnable prediction script or notebook, a prospect rankings CSV, and report figures. |

## Success models: how to run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
python train_success_models.py
```

The script trains one model per position (QB, RB, WR, TE, OL, DL, LB, DB, ST) on the existing `successful` label from `nfl_data_labeled.csv`. It fits on `train` (1987-2014), picks the model and settings on `tune` (2015-2017) by average precision, refits on train + tune, and evaluates once on `test` (2018-2019). These three splits require `drafted=True` and a nonmissing label: 5,156 train, 674 tune, and 452 test players. Drafted players without a career AV record remain ungraded and excluded. Inputs remain the same 32 pre-draft columns, including all college statistics and missingness flags; `drafted`, `draft_pick`, `year`, and `age` are not model inputs.

| File in `outputs/success_models/` | Contents |
|---|---|
| `tune_results.csv` | Average precision on the tune classes for every candidate model |
| `model_choices.csv` | Selected tree model and logistic regression settings per position |
| `feature_importance.csv` | Tree importances and logistic regression coefficients per position |
| `test_predictions.csv` | 2018-2019 players with model probabilities, scout score and true label |
| `scout_comparison_by_position.csv` | Successful players in each ranking's top 10, per position and class |
| `scout_comparison_by_position_drafted_only.csv` | Compatibility copy of the same comparison; all test players are now drafted |
| `scout_comparison_full_class.csv` | Successful players in each ranking's top 20 across the drafted, labeled class |
| `prospect_rankings.csv` | 2020-2024 players ranked within position and class |

Saved models go to `models/success/{POSITION}.joblib` and are not committed; rerun the script to regenerate them. Each file is a dict with `tree`, `logistic` and `features`:

```python
import joblib
bundle = joblib.load("models/success/WR.joblib")
probabilities = bundle["tree"].predict_proba(prospects[bundle["features"]])[:, 1]
```

The prospect split is unchanged, including undrafted players. Its predictions come from models fitted and evaluated on drafted players, so scores for undrafted prospects are outside the validated population and should not be interpreted as calibrated success probabilities for all prospects.

Training and evaluation exclude undrafted players because the source label automatically marks them unsuccessful. This removes the shortcut from college-data availability to draft status to the target. The two within-position comparison CSVs intentionally remain identical for compatibility. Feature importance can diagnose this shortcut, but its decline does not prove that every data-coverage bias has disappeared.

## Drafted-only success model report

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
