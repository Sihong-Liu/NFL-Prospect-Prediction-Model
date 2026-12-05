# NFL Prospect Prediction Model

## Repository layout

```text
data/
├── raw/                      # Original CSV and Excel source data
└── processed/                # Cleaned and labeled CSVs
notebooks/                    # Collection, cleaning, and success-label notebooks
docs/                         # Project proposal
success_model/                # Model code, dependencies, tests, results, and report
```

Run notebooks with the repository root or `notebooks/` as the working directory. They resolve data paths from the repository layout.

## Project workflow

Step 1: Define "successful" using the existing AV/availability composite exported by `notebooks/success_label_and_inputs.ipynb`. Quality is the higher of a player's career AV percentile and AV-per-16-games percentile against drafted training players at the same position who reached 16 games. Availability is `100 * min(g, 80) / 80`. The composite is `0.6 * quality + 0.4 * availability`, and a score of at least 85 is successful. Players with fewer than 16 games score zero. This is not the previously proposed three-starter-season-or-Pro-Bowl label.

Step 2: Decide what the computer gets to look at. It should only see things a team knows before the draft: height, weight, combine results (40-yard dash, bench press, jumps) and college stats. It must not see NFL stats like Pro Bowls or games played. Those are the answers, so letting it see them would be cheating.

Step 3: Clean the data. This was Sarah's job, so someone else needs to take it over. In practice it means:

Open the file in Python. It uses semicolons instead of commas, so load it with pd.read_csv('data/raw/nfl_draft_dataset.csv', sep=';').
Delete the three nearly empty columns: Wonderlic, 3-cone and 60-yard shuttle.
Fill in blank values so the computer doesn't crash on them.

Step 4: Split the players into groups by draft year.

Use the `group` column from Ben's `notebooks/success_label_and_inputs.ipynb`.

| Group | Draft classes | Use |
|---|---|---|
| train | 1987-2014 | Fit preprocessing and models on drafted, labeled players only. |
| tune | 2015-2017 | Choose model settings using drafted, labeled players only. |
| test | 2018-2019 | Compare final models and draft order on the same drafted, labeled players. |
| prospect | 2020 onward | Rank players within each class. The historical export and prediction deliverable cover 2020-2024. |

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
| **Ben** | **Data preparation and labels.** Prepare one row per player, standardize the pre-draft features, and export the existing AV/availability composite success label. | A historical player table and a list of model input columns. Use the same column names and units for the 2020–2024 prospect data. |
| **Kevin** | **Model training.** Train logistic regression and tree ensembles on drafted, labeled **1987-2014** players and tune on drafted, labeled **2015-2017** players. Generate success probabilities for the drafted, labeled **2018-2019** test players. | Two saved model pipelines, a table of test predictions keyed by player, and feature importance values for your charts. |
| **Cole** | **Scouting baseline and evaluation.** Rank the **2018-2019** test players by actual draft pick within each class. Compare that ranking with both models on the same players using an agreed metric, such as how many successful players each ranking places in its top 20. | A comparison table for your charts and a short interpretation for the report. |
| **Sihong** | **Prediction pipeline and visualization.** Load Kevin’s saved pipelines, score the **2020–2024** prospects, and rank them within each class. Turn Cole’s comparison table and Kevin’s feature importance values into figures. | A runnable prediction script or notebook, a prospect rankings CSV, and report figures. |

## Success models

The per-position success model code, dependencies, tests, and result CSVs are grouped in [`success_model/`](success_model/README.md). See its [run instructions](success_model/README.md) and [drafted-only evaluation report](success_model/REPORT.md). The shared input dataset is `data/processed/nfl_data_labeled.csv`; the labeling notebook is `notebooks/success_label_and_inputs.ipynb`.
