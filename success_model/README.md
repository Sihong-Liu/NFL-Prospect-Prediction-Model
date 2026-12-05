# Success models

This folder contains the per-position success model pipeline. The shared labeled dataset is `data/processed/nfl_data_labeled.csv`, and the data preparation notebooks live in `notebooks/`. Paths in this document are relative to the repository root unless stated otherwise.

```text
success_model/
├── README.md                  # Setup and run instructions
├── REPORT.md                  # Drafted-only evaluation report
├── requirements.txt
├── pytest.ini
├── train_success_models.py    # Training and CSV export entry point
├── success_models/            # Data, modeling, and evaluation modules
├── tests/
├── outputs/                   # Committed result CSVs
└── models/                    # Regenerated .joblib bundles (gitignored)
```

## How to run

Run these commands from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r success_model/requirements.txt
python -m pytest -q success_model
python success_model/train_success_models.py
```

You can also run `python train_success_models.py` and `python -m pytest -q` from inside `success_model/`. Default input and output paths are resolved relative to the code, so both working directories use the same files. Override them with `--data`, `--output-dir`, and `--model-dir`; explicit relative paths are resolved from your current working directory.

The script trains one model per position (QB, RB, WR, TE, OL, DL, LB, DB, ST) on the existing `successful` label from `nfl_data_labeled.csv`. It fits on `train` (1987-2014), picks the model and settings on `tune` (2015-2017) by average precision, refits on train + tune, and evaluates once on `test` (2018-2019). These three splits require `drafted=True` and a nonmissing label: 5,156 train, 674 tune, and 452 test players. Drafted players without a career AV record remain ungraded and excluded. Inputs remain the same 32 pre-draft columns, including all college statistics and missingness flags; `drafted`, `draft_pick`, `year`, and `age` are not model inputs.

| File in `success_model/outputs/` | Contents |
|---|---|
| `tune_results.csv` | Average precision on the tune classes for every candidate model |
| `model_choices.csv` | Selected tree model and logistic regression settings per position |
| `feature_importance.csv` | Tree importances and logistic regression coefficients per position |
| `test_predictions.csv` | 2018-2019 players with model probabilities, scout score and true label |
| `scout_comparison_by_position.csv` | Successful players in each ranking's top 10, per position and class |
| `scout_comparison_by_position_drafted_only.csv` | Compatibility copy of the same comparison; all test players are now drafted |
| `scout_comparison_full_class.csv` | Successful players in each ranking's top 20 across the drafted, labeled class |
| `prospect_rankings.csv` | 2020-2024 players ranked within position and class |

Saved models go to `success_model/models/{POSITION}.joblib` and are not committed; rerun the script to regenerate them. Each file is a dict with `tree`, `logistic` and `features`:

```python
import joblib
bundle = joblib.load("success_model/models/WR.joblib")
probabilities = bundle["tree"].predict_proba(prospects[bundle["features"]])[:, 1]
```

The prospect split is unchanged, including undrafted players. Its predictions come from models fitted and evaluated on drafted players, so scores for undrafted prospects are outside the validated population and should not be interpreted as calibrated success probabilities for all prospects.

Training and evaluation exclude undrafted players because the source label automatically marks them unsuccessful. This removes the shortcut from college-data availability to draft status to the target. The two within-position comparison CSVs intentionally remain identical for compatibility. Feature importance can diagnose this shortcut, but its decline does not prove that every data-coverage bias has disappeared.

See [REPORT.md](REPORT.md) for the drafted-only results and limitations.
