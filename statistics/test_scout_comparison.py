"""Regression checks for draft identity matching and equal-year scout summaries.

Run from the repository root: python -m unittest discover -s statistics -p test_scout_comparison.py
"""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from compare_rankings import EXPECTED_COUNTS, compare
from plot_results import (CORRELATION_COLUMNS, SCOUT_MODELS, annual_scout_comparison_table,
                          draw_scout_heatmap, mean_annual_scout_comparison,
                          scout_comparison_table)

ROOT = Path(__file__).resolve().parents[1]


class ScoutComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kevin = pd.read_csv(ROOT / "success_model/outputs/prospect_rankings.csv")
        cls.cole = pd.read_csv(ROOT / "PositionAverageCalculations/Outputs/finalOutputs/position_2020_2024_player_grades.csv")
        cls.raw = pd.read_csv(ROOT / "data/raw/nfl_draft_dataset.csv", sep=";", low_memory=False)
        cls.players = pd.concat([compare(cls.kevin, cls.cole, year, cls.raw)[0]
                                 for year in EXPECTED_COUNTS], ignore_index=True)
        cls.reference = pd.read_csv(ROOT / "statistics/comparison_2024.csv")

    def test_cohort_counts_and_unique_picks(self):
        self.assertEqual(self.players.groupby("year").size().to_dict(), EXPECTED_COUNTS)
        self.assertFalse(self.players.duplicated(["year", "draft_pick"]).any())
        self.assertFalse(self.players.duplicated(["year", "player_id"]).any())
        self.assertTrue(np.isfinite(self.players[list(SCOUT_MODELS)]).all().all())

    def test_anthony_johnson_is_iowa_state_not_virginia(self):
        anthony = self.players.loc[self.players.year.eq(2023) & self.players.draft_pick.eq(242)]
        self.assertEqual(len(anthony), 1)
        self.assertEqual(anthony.iloc[0]["name"], "Anthony Johnson")
        self.assertEqual(anthony.iloc[0]["college"], "Iowa State")
        self.assertEqual(anthony.iloc[0]["player_id"], "JohnAn08")
        expected = self.cole.loc[self.cole.draft_year.eq(2023)
                                 & self.cole.name.eq("Anthony Johnson")
                                 & self.cole.college.eq("Iowa State"), "total_score_points"].iloc[0]
        self.assertEqual(anthony.iloc[0]["total_score_points"], expected)

    def test_reject_conflicting_draft_identity_and_duplicate_picks(self):
        kevin = self.kevin.copy()
        kevin.loc[kevin.player_id.eq("JohnAn08"), "draft_pick"] = 241
        with self.assertRaisesRegex(ValueError, "metadata disagrees"):
            compare(kevin, self.cole, 2023, self.raw)
        raw = self.raw.copy()
        raw.loc[raw.player_id.eq("JohnAn08"), "draft_pick"] = 241
        with self.assertRaisesRegex(ValueError, "draft picks"):
            compare(self.kevin, self.cole, 2023, raw)

    def test_2024_matches_reference_and_legacy_comparison(self):
        old = scout_comparison_table(self.reference)
        new = scout_comparison_table(self.players.loc[self.players.year.eq(2024)])
        pd.testing.assert_frame_equal(new, old, atol=1e-14, rtol=1e-14)
        legacy, _ = compare(self.kevin, self.cole, 2024)
        pd.testing.assert_frame_equal(scout_comparison_table(legacy), old, atol=1e-14, rtol=1e-14)
        annual = annual_scout_comparison_table(self.players)
        self.assertEqual(annual.shape, (40, 6))
        self.assertFalse(annual[list(CORRELATION_COLUMNS.values())].isna().any().any())

    def test_ties_constants_and_row_order(self):
        data = self.reference.copy()
        qb = data.index[data.position.eq("QB")]
        data.loc[qb[:4], "tree_rank"] = 1
        expected = data.loc[qb, "tree_rank"].rank(method="average").corr(
            data.loc[qb, "draft_rank"].rank(method="average"))
        actual = scout_comparison_table(data)
        self.assertAlmostEqual(actual.loc["QB", "tree_rank"], expected)
        pd.testing.assert_frame_equal(actual, scout_comparison_table(data.sample(frac=1, random_state=24)))
        data.loc[qb, "tree_rank"] = 1
        self.assertTrue(pd.isna(scout_comparison_table(data).loc["QB", "tree_rank"]))

    def test_equal_year_weights_and_missing_year_annotation(self):
        annual = pd.DataFrame({"year": list(EXPECTED_COUNTS), "position": ["QB"] * 5,
                               "n": [1, 100, 1, 1, 1], "tree_spearman": [1, -1, 1, 1, 1],
                               "logistic_spearman": [np.nan, -1, 1, 1, 1],
                               "cole_spearman": [np.nan] * 5})
        summary, valid = mean_annual_scout_comparison(annual)
        self.assertAlmostEqual(summary.loc["QB", "tree_spearman"], 0.6)
        self.assertAlmostEqual(summary.loc["QB", "logistic_spearman"], 0.5)
        self.assertEqual(valid.loc["QB"].tolist(), [5, 4, 0])
        figures = []
        def capture(figure, *args, **kwargs):
            figures.append(figure)
        with patch("matplotlib.figure.Figure.savefig", capture):
            draw_scout_heatmap(summary.rename(columns={v: k for k, v in CORRELATION_COLUMNS.items()}),
                               "unused.png", "Test", valid)
        ax = figures[0].axes[0]
        labels = [text.get_text() for text in ax.texts]
        self.assertIn("0.50\n(4/5 years)", labels)
        self.assertIn("N/A\n(0/5 years)", labels)
        self.assertEqual((ax.images[0].norm.vmin, ax.images[0].norm.vcenter,
                          ax.images[0].norm.vmax), (-1, 0, 1))

    def test_existing_cli_flags_still_work(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            pd.DataFrame({"year": [2018, 2018, 2019, 2019], "method": ["A", "B", "A", "B"],
                          "top_k": [20] * 4, "successful_in_top_k": [8, 9, 10, 11]}).to_csv(
                              folder / "comparison.csv", index=False)
            pd.DataFrame({"model": ["Tree"], "feature": ["x"], "importance": [1.0]}).to_csv(
                folder / "importance.csv", index=False)
            subprocess.run([sys.executable, str(ROOT / "statistics/plot_results.py"),
                            "--comparison", str(folder / "comparison.csv"),
                            "--importance", str(folder / "importance.csv"),
                            "--scout-comparison", str(ROOT / "statistics/comparison_2024.csv"),
                            "--output-dir", str(folder)], check=True, capture_output=True)
            for name in ["model_vs_draft_order.png", "feature_importance.png", "scout_comparison_2024.png"]:
                self.assertTrue((folder / name).is_file())


if __name__ == "__main__":
    unittest.main()
