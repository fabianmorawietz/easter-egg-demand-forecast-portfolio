import sys
from pathlib import Path
import unittest

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import add_easter_season_columns
from src.purchase_forecast import (
    add_nested_blend,
    purchase_snapshot,
    rolling_purchase_backtest,
    season_for_date,
    season_totals,
    summarize_purchase_backtest,
)


def sales_for_seasons(
    seasons: dict[str, list[tuple[int, int]]],
    produktgruppe: str = "bunte_eier_34_20",
) -> pd.DataFrame:
    """Baut Verkäufe aus (Tage vor Ostern, Eier) je Saison.

    Der Ostersonntag wird aus der Saisonbezeichnung abgeleitet, damit die
    Saisonspalten exakt so entstehen wie in der echten Aufbereitung.
    """
    from src.preprocessing import easter_sunday

    rows = []
    for season, entries in seasons.items():
        easter_year = int(season.split("/")[0]) + 1
        easter_date = easter_sunday(easter_year)
        for index, (days_before, eggs) in enumerate(entries):
            rows.append(
                {
                    "kundennummer": f"K{index}",
                    "belegnummer": f"RE{easter_year}{index}",
                    "datum": easter_date - pd.Timedelta(days=days_before),
                    "artikelnummer": "34",
                    "produktgruppe": produktgruppe,
                    "anzahl_eier": eggs,
                }
            )
    return add_easter_season_columns(pd.DataFrame(rows))


class SeasonTotalsTests(unittest.TestCase):
    def test_cutoff_splits_before_and_after(self) -> None:
        sales = sales_for_seasons(
            {"2023/24": [(30, 600), (21, 300), (20, 100), (5, 200)]}
        )

        totals = season_totals(sales, "bunte_eier_34_20", cutoff_days=21)
        row = totals.iloc[0]

        # 30 und 21 Tage vor Ostern liegen am oder vor dem Stichtag.
        self.assertEqual(row["eier_bis_stichtag"], 900)
        self.assertEqual(row["eier_nach_stichtag"], 300)
        self.assertEqual(row["eier_gesamt"], 1200)
        self.assertAlmostEqual(row["anteil_bis_stichtag"], 0.75)

    def test_other_product_groups_are_ignored(self) -> None:
        sales = pd.concat(
            [
                sales_for_seasons({"2023/24": [(30, 600), (5, 400)]}),
                sales_for_seasons(
                    {"2023/24": [(30, 9000), (5, 9000)]},
                    produktgruppe="lohnfaerben",
                ),
            ],
            ignore_index=True,
        )

        totals = season_totals(sales, "bunte_eier_34_20", cutoff_days=21)

        self.assertEqual(totals["eier_gesamt"].iat[0], 1000)


class RollingBacktestTests(unittest.TestCase):
    def _four_stable_seasons(self) -> pd.DataFrame:
        return sales_for_seasons(
            {
                "2020/21": [(30, 600), (5, 400)],
                "2021/22": [(30, 600), (5, 400)],
                "2022/23": [(30, 600), (5, 400)],
                "2023/24": [(30, 900), (5, 600)],
            }
        )

    def test_backtest_starts_only_after_enough_history(self) -> None:
        backtest = rolling_purchase_backtest(
            self._four_stable_seasons(),
            "bunte_eier_34_20",
            history_seasons=3,
        )

        # Erst die vierte Saison hat drei abgeschlossene Vorsaisons.
        self.assertEqual(backtest["saison"].tolist(), ["2023/24"])

    def test_forecast_uses_only_previous_seasons(self) -> None:
        backtest = rolling_purchase_backtest(
            self._four_stable_seasons(),
            "bunte_eier_34_20",
            history_seasons=3,
        )
        row = backtest.iloc[0]

        # Sichtbarer Anteil der Vorsaisons: 600 von 1000 entspricht 60 Prozent.
        self.assertAlmostEqual(row["erwarteter_sichtbarer_anteil"], 0.6)
        # Sichtbar sind 900 Eier, hochgerechnet also 1500 in der Saison.
        self.assertAlmostEqual(row["prognose_saisonmenge"], 1500.0)
        self.assertAlmostEqual(row["prognose_restmenge"], 600.0)
        self.assertAlmostEqual(row["tatsaechliche_restmenge"], 600.0)
        # Der naive Vergleich mittelt die tatsächlichen Restmengen der Vorsaisons.
        self.assertAlmostEqual(row["restmenge_naiv"], 400.0)

    def test_remaining_estimate_is_never_negative(self) -> None:
        sales = sales_for_seasons(
            {
                "2020/21": [(30, 200), (5, 800)],
                "2021/22": [(30, 200), (5, 800)],
                "2022/23": [(30, 200), (5, 800)],
                # In der Zielsaison ist zum Stichtag bereits alles berechnet.
                "2023/24": [(30, 5000), (5, 0)],
            }
        )

        backtest = rolling_purchase_backtest(sales, "bunte_eier_34_20")

        self.assertGreaterEqual(backtest["prognose_restmenge"].iat[0], 0.0)


class NestedBlendTests(unittest.TestCase):
    def _backtest_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "saison": ["2019/20", "2020/21", "2021/22", "2022/23"],
                "prognose_restmenge": [100.0, 100.0, 100.0, 100.0],
                "restmenge_naiv": [200.0, 200.0, 200.0, 200.0],
                "tatsaechliche_restmenge": [100.0, 100.0, 100.0, 100.0],
                "fehler_restmenge": [0.0, 0.0, 0.0, 0.0],
                "fehler_naiv": [100.0, 100.0, 100.0, 100.0],
                "erwarteter_sichtbarer_anteil": [0.6, 0.6, 0.6, 0.6],
            }
        )

    def test_early_seasons_use_fixed_fallback_weight(self) -> None:
        blended = add_nested_blend(self._backtest_frame(), min_history=3)

        self.assertEqual(
            blended["gewicht_hochrechnung"].tolist()[:3],
            [0.5, 0.5, 0.5],
        )

    def test_weight_is_learned_from_earlier_seasons_only(self) -> None:
        blended = add_nested_blend(self._backtest_frame(), min_history=3)

        # Die Hochrechnung traf in allen Vorsaisons exakt, das Gewicht geht
        # daher für die letzte Saison auf 1.
        self.assertEqual(blended["gewicht_hochrechnung"].iat[-1], 1.0)
        self.assertAlmostEqual(blended["prognose_restmenge_kombiniert"].iat[-1], 100.0)

    def test_empty_backtest_keeps_columns(self) -> None:
        blended = add_nested_blend(pd.DataFrame(columns=self._backtest_frame().columns))

        self.assertTrue(blended.empty)
        self.assertIn("prognose_restmenge_kombiniert", blended.columns)

    def test_summary_reports_all_three_methods(self) -> None:
        blended = add_nested_blend(self._backtest_frame(), min_history=3)

        summary = summarize_purchase_backtest(blended)

        self.assertEqual(summary["testsaisons"], 4)
        self.assertAlmostEqual(summary["wape_restmenge_hochrechnung"], 0.0)
        self.assertAlmostEqual(summary["wape_restmenge_naiv"], 1.0)
        self.assertIn("wape_restmenge_kombiniert", summary)


class SeasonForDateTests(unittest.TestCase):
    def test_september_starts_the_next_season(self) -> None:
        self.assertEqual(season_for_date(pd.Timestamp("2026-08-31")), "2025/26")
        self.assertEqual(season_for_date(pd.Timestamp("2026-09-01")), "2026/27")

    def test_spring_still_belongs_to_the_running_season(self) -> None:
        self.assertEqual(season_for_date(pd.Timestamp("2027-03-07")), "2026/27")


class SnapshotTests(unittest.TestCase):
    def test_snapshot_reports_deadline_and_ripening(self) -> None:
        sales = sales_for_seasons(
            {
                "2020/21": [(30, 600), (5, 400)],
                "2021/22": [(30, 600), (5, 400)],
                "2022/23": [(30, 600), (5, 400)],
                "2023/24": [(30, 900)],
            }
        )

        snapshot = purchase_snapshot(sales, "bunte_eier_34_20", "2023/24")

        # Ostersonntag 2024 war der 31. März, Gründonnerstag der 28. März.
        self.assertEqual(snapshot["stichtag"], pd.Timestamp("2024-03-10"))
        self.assertEqual(snapshot["letzter_verkaufstag"], pd.Timestamp("2024-03-28"))
        self.assertEqual(snapshot["tage_stichtag_bis_letzter_verkaufstag"], 18)
        self.assertEqual(snapshot["faerbbar_ab"], pd.Timestamp("2024-03-24"))
        self.assertAlmostEqual(snapshot["prognose_restmenge"], 600.0)

    def test_without_orders_remaining_is_the_usual_rest_not_the_whole_season(self) -> None:
        sales = sales_for_seasons(
            {
                "2020/21": [(30, 600), (5, 400)],
                "2021/22": [(30, 600), (5, 400)],
                "2022/23": [(30, 600), (5, 400)],
            }
        )

        snapshot = purchase_snapshot(sales, "bunte_eier_34_20", "2023/24", blend_weight=0.3)

        self.assertAlmostEqual(snapshot["prognose_restmenge"], 400.0)
        self.assertAlmostEqual(snapshot["prognose_saisonmenge"], 1000.0)

    def test_blend_weight_is_applied_when_given(self) -> None:
        sales = sales_for_seasons(
            {
                "2020/21": [(30, 600), (5, 400)],
                "2021/22": [(30, 600), (5, 400)],
                "2022/23": [(30, 600), (5, 400)],
                "2023/24": [(30, 900)],
            }
        )

        snapshot = purchase_snapshot(
            sales,
            "bunte_eier_34_20",
            "2023/24",
            blend_weight=0.5,
        )

        # Hochrechnung 600, naiver Vergleich 400, Mischung zur Hälfte 500.
        self.assertAlmostEqual(snapshot["prognose_restmenge_hochrechnung"], 600.0)
        self.assertAlmostEqual(snapshot["restmenge_naiv"], 400.0)
        self.assertAlmostEqual(snapshot["prognose_restmenge"], 500.0)


if __name__ == "__main__":
    unittest.main()
