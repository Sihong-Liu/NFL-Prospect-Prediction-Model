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
