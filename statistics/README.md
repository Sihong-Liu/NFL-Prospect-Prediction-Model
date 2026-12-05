# Statistics and Figure Generation

This folder contains Sihong's ranking comparisons and figure-generation workflow.
It produces five figures from existing model exports: two scout-agreement
heatmaps, a test-set Precision@20 chart, and two position-specific feature plots.
It does **not** train models or regenerate their predictions.

## 1. Setup

Run every command below from the **repository root**, not from this folder.
Use the Python environment in which you want to run the plotting scripts.

```powershell
python -m pip install pandas numpy matplotlib scipy
```

For the original training workflow and its separate dependencies, see the
[success-model README](../success_model/README.md).

### Scripts

- [compare_rankings.py](./compare_rankings.py): verifies player identities,
  matches covered drafted players, and builds comparison tables with ranks.
- [plot_results.py](./plot_results.py): reads the comparison/model-export CSVs
  and writes figures and correlation summaries.
- [test_scout_comparison.py](./test_scout_comparison.py): regression checks for
  identity matching, ranking, annual aggregation, and existing plotting options.

### Required inputs

| Input | Purpose |
| --- | --- |
| [Kevin prospect rankings](../success_model/outputs/prospect_rankings.csv) | Tree and Logistic probabilities, player IDs, draft years and picks |
| [Cole five-year grades](../PositionAverageCalculations/Outputs/finalOutputs/position_2020_2024_player_grades.csv) | Production scores, player names, schools and positions for 2020–2024 |
| [Raw draft dataset](../data/raw/nfl_draft_dataset.csv) | Canonical schools, player IDs and actual draft picks; semicolon-separated |
| [Full-class test comparison](../success_model/outputs/scout_comparison_full_class.csv) | 2018/2019 top-20 hit counts and `k` |
| [Feature importance export](../success_model/outputs/feature_importance.csv) | `position`, `feature`, `tree_importance`, `logistic_coefficient` |

The heatmaps also read the generated [2024 comparison](./comparison_2024.csv)
and [five-year comparison](./comparison_2020_2024.csv). If these tables already
reflect the current model exports, skip rebuilding them.

## 2. Generate all five figures

With the comparison tables in place, this **PowerShell** command generates all
five figures and both correlation-summary CSVs:

```powershell
python statistics/plot_results.py `
  --scout-comparison statistics/comparison_2024.csv `
  --scout-comparison-multiyear statistics/comparison_2020_2024.csv `
  --test-precision success_model/outputs/scout_comparison_full_class.csv `
  --position-importance success_model/outputs/feature_importance.csv `
  --output-dir figures
```

The backticks are PowerShell line continuations; do not put spaces after them.
Alternatively, place the entire command on one line without the backticks.

The output directory is created if needed. Existing outputs with the same names
are overwritten. Plotting does not modify input CSVs.

## 3. Rebuild comparison tables after model-score updates

If Kevin's probabilities, Cole's scores, player coverage, or raw draft identities
change, rebuild the comparisons **before** plotting. Update the upstream CSVs
using their owning workflows first; these commands only consume those exports.

### 2024 comparison

```powershell
python statistics/compare_rankings.py `
  --rankings success_model/outputs/prospect_rankings.csv `
  --grades PositionAverageCalculations/Outputs/finalOutputs/position_2020_2024_player_grades.csv `
  --draft-data data/raw/nfl_draft_dataset.csv `
  --year 2024 `
  --output statistics/comparison_2024.csv
```

### 2020–2024 comparison

```powershell
python statistics/compare_rankings.py `
  --rankings success_model/outputs/prospect_rankings.csv `
  --grades PositionAverageCalculations/Outputs/finalOutputs/position_2020_2024_player_grades.csv `
  --draft-data data/raw/nfl_draft_dataset.csv `
  --years 2020 2021 2022 2023 2024 `
  --output statistics/comparison_2020_2024.csv
```

Then run the all-figures command in section 2. Rebuilding comparisons intentionally
replaces the generated comparison CSVs, not the source model exports.

The multi-year plot checks its 2024 slice against
[comparison_2024.csv](./comparison_2024.csv), by default. To audit an update
against an older reference, keep that older CSV separately and pass
`--scout-reference PATH_TO_OLD_REFERENCE.csv`; do not overwrite that reference
first. A mismatch at two decimal places stops the multi-year export.

## 4. Generate individual figures

### 2024 scout-agreement heatmap

```powershell
python statistics/plot_results.py --scout-comparison statistics/comparison_2024.csv --output-dir figures
```

### Five-year mean-annual scout-agreement heatmap

```powershell
python statistics/plot_results.py --scout-comparison-multiyear statistics/comparison_2020_2024.csv --output-dir figures
```

### Test-set Precision@20

```powershell
python statistics/plot_results.py --test-precision success_model/outputs/scout_comparison_full_class.csv --output-dir figures
```

### Tree and Logistic top-five feature plots

This option generates both feature figures together:

```powershell
python statistics/plot_results.py --position-importance success_model/outputs/feature_importance.csv --output-dir figures
```

## 5. Outputs

| Output | Contents |
| --- | --- |
| [2024 heatmap](../figures/scout_comparison_2024.png) | Position-wise agreement with actual 2024 draft order |
| [Five-year heatmap](../figures/scout_comparison_2020_2024.png) | Equal-weight mean annual Spearman correlation for each position/model |
| [Annual correlations](../figures/scout_comparison_annual_2020_2024.csv) | 40 rows: year, position, `n`, `tree_spearman`, `logistic_spearman`, `cole_spearman` |
| [Mean annual correlations](../figures/scout_comparison_mean_2020_2024.csv) | Position totals, three mean correlations, and model-specific valid-year counts |
| [Test precision chart](../figures/test_precision_at_20.png) | Tree, Logistic Regression and Draft Order Precision@20, grouped by test year |
| [Tree feature plot](../figures/tree_top5_features_by_position.png) | 3×3 panels showing each position's five highest tree importances |
| [Logistic feature plot](../figures/logistic_top5_features_by_position.png) | 3×3 panels selecting by absolute coefficient, while displaying signed values and zero lines |

The two generated player comparison tables stay in this folder. The multi-year
table includes player IDs and schools so identity matches can be inspected.
Use `--output-dir` to send plots and correlation summaries to another directory.

## 6. Calculations and validation

### Scout agreement

- Compare only drafted players with actual draft picks and finite scores from
  all three models. Kevin is checked against raw data by year/player ID; Cole is
  matched by year, position, name and school before joining by player ID.
- Check unique player IDs and draft picks within each year. For example, the
  2023 pick 242 must be Anthony Johnson of Iowa State (`JohnAn08`), not his
  undrafted Virginia namesake.
- Rank actual picks ascending and model scores descending **within each
  year/position**. Use average ranks for ties, then calculate Spearman correlation
  with the draft ranks. A constant ranking has undefined correlation (`N/A`).
- Average the five annual correlations with **equal weight per year**, not by
  pooling player ranks or weighting by player count. Exclude undefined annual
  coefficients from the mean and report the valid-year count; cells with fewer
  than five valid years display that count.
- Both heatmaps use the same diverging palette with a fixed range of −1 to 1,
  centered at zero. Five-year row labels show the total matched player count.
- These correlations measure **agreement with actual draft order**, not accuracy
  in predicting NFL career success.

The current cohort checks are:

| Year | Matched drafted players |
| --- | ---: |
| 2020 | 209 |
| 2021 | 200 |
| 2022 | 208 |
| 2023 | 211 |
| 2024 | 231 |

Each year has eight positions (DB, DL, LB, OL, QB, RB, TE, WR), for 1,059 players
in total. The five-year export verifies all 24 correlations for 2024 against the
single-year reference to two decimal places before writing its outputs.

### Test precision

Read the exported hit counts directly and divide each by the CSV's `k`, which
must equal 20. Require exactly one row for each of 2018 and 2019. The y-axis is
0–100%, and each bar is annotated with `hits/20`.

| Year | Tree | Logistic Regression | Draft Order |
| --- | --- | --- | --- |
| 2018 | 10/20 = 50% | 10/20 = 50% | 17/20 = 85% |
| 2019 | 7/20 = 35% | 4/20 = 20% | 16/20 = 80% |

These values describe the current export and should change if upstream results
change. The plotting script does not hard-code these six hit counts.

### Feature plots

Require nine positions (the eight above plus ST), each with 32 unique features:
288 rows, no missing/nonfinite values, and nonnegative tree importances.
Select five tree features by descending `tree_importance`, and five Logistic
features by descending absolute `logistic_coefficient`. Preserve the original
coefficient signs. Feature names are shown exactly as exported, including
missingness indicators. Panels have independent x-axis scales, noted on the plots.

### If the data structure changes

The current workflow deliberately checks the documented years, cohort sizes,
feature counts and `k`. Updating values under the same schema is supported;
changing the cohort or schema may require corresponding code/test updates.
Investigate matching and filtering first rather than bypassing a failed check.
The expected annual counts are defined in
[compare_rankings.py](./compare_rankings.py); single-year defaults and feature/test
validation are in [plot_results.py](./plot_results.py).

## 7. Checks and compatibility

```powershell
python -m unittest discover -s statistics -p test_scout_comparison.py -v
python statistics/compare_rankings.py --help
python statistics/plot_results.py --help
```

The original `--comparison` option (long-form hit-count CSV) and `--importance`
option (`model`, `feature`, `importance`, optional `position`) remain available.
They use different schemas from the new `--test-precision` and
`--position-importance` options; use the appropriate flag for each export.

Plots use Matplotlib's noninteractive `Agg` backend and do not require a desktop
plot window. After generation, open the PNGs to check labels and layout.
