import sys
from pathlib import Path
import unittest

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.order_timing import (
    calendar_to_easter_weeks,
    rolling_shape_backtest,
    season_max_week,
    shape_profiles,
)


def weekly(rows: list[tuple[str, str, int, float]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["kundennummer", "saison", "wochen_bis_ostern", "eier"])
    frame["kundennummer"] = frame["kundennummer"].astype("string")
    return frame


def calendar(rows: list[tuple[str, str, int, float]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["kundennummer", "saison", "saisonwoche", "eier"])
    frame["kundennummer"] = frame["kundennummer"].astype("string")
    return frame


class CalendarMappingTests(unittest.TestCase):
    def test_mapping_keeps_the_total_share(self) -> None:
        curve = pd.Series({1: 0.5, 10: 0.5})

        mapped = calendar_to_easter_weeks(curve, "2024/25")

        self.assertAlmostEqual(mapped.sum(), 1.0)
        self.assertTrue(set(mapped.index).issubset(range(season_max_week("2024/25") + 1)))

    def test_first_season_week_lands_far_before_easter(self) -> None:
        mapped = calendar_to_easter_weeks(pd.Series({1: 1.0}), "2024/25")

        # Anfang September liegt bei Ostern am 20.04.2025 rund 33 Wochen davor.
        self.assertGreaterEqual(mapped.idxmax(), 31)


class ShapeProfileTests(unittest.TestCase):
    def setUp(self) -> None:
        self.easter = weekly(
            [
                ("A", "2022/23", 8, 100),
                ("A", "2023/24", 8, 100),
                ("B", "2022/23", 1, 100),
                ("B", "2023/24", 1, 100),
            ]
        )
        self.calendar = calendar(
            [
                ("A", "2022/23", 20, 100),
                ("A", "2023/24", 20, 100),
                ("B", "2022/23", 28, 100),
                ("B", "2023/24", 28, 100),
            ]
        )

    def test_every_profile_sums_to_one(self) -> None:
        profiles = shape_profiles(
            "A",
            "2024/25",
            ["2022/23", "2023/24"],
            pd.Index(["A", "B"], dtype="string"),
            self.easter,
            self.calendar,
        )

        for model, curve in profiles.items():
            self.assertAlmostEqual(curve.sum(), 1.0, msg=model)

    def test_unsmoothed_curve_is_the_customers_own(self) -> None:
        profiles = shape_profiles(
            "A",
            "2024/25",
            ["2022/23", "2023/24"],
            pd.Index(["A", "B"], dtype="string"),
            self.easter,
            self.calendar,
        )

        self.assertAlmostEqual(profiles["kundenkurve_ungeglaettet"][8], 1.0)
        # Die allgemeine Kurve teilt sich auf A und B auf.
        self.assertAlmostEqual(profiles["allgemeine_kurve"][8], 0.5)
        # Zwei Saisons mit Glättung 2 ergeben ein Gewicht von 50 %.
        self.assertAlmostEqual(profiles["kundenkurve_geglaettet"][8], 0.75)


class ShapeBacktestTests(unittest.TestCase):
    def test_curves_never_use_the_target_season(self) -> None:
        history = [
            ("A", "2021/22", 8, 100),
            ("A", "2022/23", 8, 100),
            ("A", "2023/24", 8, 100),
        ]
        selection = {"2024/25": pd.DataFrame({"kundennummer": pd.array(["A"], dtype="string")})}
        calendar_rows = calendar([("A", season, 20, 100) for _, season, _, _ in history])
        base = rolling_shape_backtest(weekly(history), calendar_rows, selection)
        with_target = rolling_shape_backtest(
            weekly([*history, ("A", "2024/25", 1, 999)]),
            calendar_rows,
            selection,
        )

        # Ohne Zielsaison gibt es nichts zu prüfen; mit ihr bleiben die Kurven
        # unverändert, nur die Ist-Mengen kommen hinzu.
        self.assertTrue(base.empty)
        shares = with_target.set_index("wochen_bis_ostern")["anteil_kundenkurve_ungeglaettet"]
        self.assertAlmostEqual(shares[8], 1.0)
        self.assertAlmostEqual(shares[1], 0.0)
        self.assertEqual(with_target["actual_eier"].sum(), 999)


if __name__ == "__main__":
    unittest.main()
