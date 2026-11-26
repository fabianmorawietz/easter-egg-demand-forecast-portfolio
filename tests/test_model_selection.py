import sys
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.model_selection import (
    choose_model,
    nested_selection,
    simplest_within_tolerance,
    wape,
)


def detail(errors_by_season: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Ein Fall je Saison mit Ist 100 und Prognosen 100 + Fehler."""
    rows = []
    for season, errors in errors_by_season.items():
        row = {"target_saison": season, "ist": 100.0}
        row.update({model: 100.0 + error for model, error in errors.items()})
        rows.append(row)
    return pd.DataFrame(rows)


class WapeTests(unittest.TestCase):
    def test_wape_is_absolute_error_over_actual(self) -> None:
        self.assertAlmostEqual(
            wape(pd.Series([100.0, 50.0]), pd.Series([90.0, 70.0])),
            30 / 150,
        )

    def test_wape_without_actual_volume_is_undefined(self) -> None:
        self.assertTrue(np.isnan(wape(pd.Series([0.0]), pd.Series([5.0]))))


class SimplicityTests(unittest.TestCase):
    def test_simpler_model_wins_within_tolerance(self) -> None:
        scores = {"einfach": 0.205, "aufwendig": 0.200}

        chosen = simplest_within_tolerance(scores, ["einfach", "aufwendig"], 0.01)

        self.assertEqual(chosen, "einfach")

    def test_clearly_better_complex_model_wins(self) -> None:
        scores = {"einfach": 0.30, "aufwendig": 0.20}

        chosen = simplest_within_tolerance(scores, ["einfach", "aufwendig"], 0.01)

        self.assertEqual(chosen, "aufwendig")


class NestedSelectionTests(unittest.TestCase):
    def test_choice_uses_only_earlier_seasons(self) -> None:
        # Modell A ist anfangs perfekt und wird später schlecht, B umgekehrt.
        data = detail(
            {
                "2018/19": {"A": 0, "B": 50},
                "2019/20": {"A": 0, "B": 50},
                "2020/21": {"A": 0, "B": 50},
                "2021/22": {"A": 90, "B": 0},
                "2022/23": {"A": 90, "B": 0},
            }
        )

        result = nested_selection(data, ["A", "B"], "ist", default="B", min_history=3)
        choices = result.choices.set_index("target_saison")["gewaehltes_modell"]

        # Die ersten drei Saisons nutzen den Standard, danach zählt nur die
        # Vergangenheit: Für 2021/22 war bis dahin A besser.
        self.assertEqual(choices["2020/21"], "B")
        self.assertEqual(choices["2021/22"], "A")
        self.assertAlmostEqual(result.forecast.iloc[3], 190.0)
        # Der schlechte Treffer von A in 2021/22 ist bekannt, sobald 2022/23
        # gewählt wird; über vier Saisons ist A aber weiterhin besser (90 zu 150).
        self.assertEqual(choices["2022/23"], "A")

    def test_default_is_kept_without_clear_advantage(self) -> None:
        data = detail(
            {
                "2018/19": {"standard": 10, "neu": 9.5},
                "2019/20": {"standard": 10, "neu": 9.5},
                "2020/21": {"standard": 10, "neu": 9.5},
                "2021/22": {"standard": 10, "neu": 9.5},
            }
        )

        choice = choose_model(data, ["standard", "neu"], "ist", default="standard")

        self.assertEqual(choice.model, "standard")
        self.assertAlmostEqual(choice.wape_expected, 0.10)

    def test_clearly_better_model_replaces_default(self) -> None:
        data = detail(
            {
                "2018/19": {"standard": 30, "neu": 5},
                "2019/20": {"standard": 30, "neu": 5},
                "2020/21": {"standard": 30, "neu": 5},
                "2021/22": {"standard": 30, "neu": 5},
                "2022/23": {"standard": 30, "neu": 5},
            }
        )

        choice = choose_model(data, ["neu", "standard"], "ist", default="standard")

        self.assertEqual(choice.model, "neu")
        # Nach einem Wechsel gilt der ehrliche Fehler der zeitkorrekten Auswahl,
        # der die drei Anfangssaisons mit dem Standard enthält.
        self.assertAlmostEqual(choice.wape_expected, (3 * 30 + 2 * 5) / 500)
        self.assertIn("deutlich genauer", choice.reason)


if __name__ == "__main__":
    unittest.main()
