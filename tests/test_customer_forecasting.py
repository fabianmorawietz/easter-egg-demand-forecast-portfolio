import sys
from pathlib import Path
import unittest

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.feature_engineering import (
    build_customer_season_panel,
    build_customer_week_panel,
    next_season,
    select_key_customers,
)
from src.evaluation import rolling_nowcast_backtest
from src.easter_weather_experiment import (
    build_easter_weather_season_table,
)
from src.models import baseline_quantity_predictions
from src.weather import build_weather_week_panel


def sample_egg_sales() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "kundennummer": ["A", "A", "B", "B", "B"],
            "saison": [
                "2022/23",
                "2024/25",
                "2022/23",
                "2023/24",
                "2024/25",
            ],
            "ist_saison": [True] * 5,
            "belegnummer": ["A1", "A2", "B1", "B2", "B3"],
            "datum": pd.to_datetime(
                [
                    "2023-03-01",
                    "2025-03-01",
                    "2023-02-01",
                    "2024-02-01",
                    "2025-02-01",
                ]
            ),
            "anzahl_eier": [100, 150, 80, 90, 100],
            "umsatz_netto": [20, 30, 16, 18, 20],
            "produktgruppe": [
                "bunte_eier_34_20",
                "lohnfaerben",
                "bunte_eier_34_20",
                "bunte_eier_34_20",
                "bunte_eier_34_20",
            ],
            "tage_bis_ostern": [39, 50, 67, 59, 75],
            "wochen_bis_ostern": [5, 7, 9, 8, 10],
        }
    )


class CustomerForecastingTests(unittest.TestCase):
    def test_customer_panel_contains_inactive_seasons_and_future_features(self) -> None:
        panel = build_customer_season_panel(
            sample_egg_sales(),
            forecast_season="2025/26",
        )

        customer_a = panel.loc[panel["kundennummer"] == "A"].set_index("saison")
        self.assertEqual(customer_a.loc["2023/24", "eier"], 0)
        self.assertFalse(customer_a.loc["2023/24", "active"])
        self.assertEqual(customer_a.loc["2024/25", "eier_lag1"], 0)
        self.assertEqual(customer_a.loc["2024/25", "saisons_seit_aktiv"], 1)
        self.assertEqual(customer_a.loc["2025/26", "eier_lag1"], 150)
        self.assertFalse(customer_a.loc["2025/26", "target_observed"])

    def test_key_customer_selection_uses_requested_known_season(self) -> None:
        panel = build_customer_season_panel(sample_egg_sales())
        selected = select_key_customers(panel, "2024/25", top_n=1)

        self.assertEqual(selected.tolist(), ["A"])

    def test_weekly_shares_sum_to_one_per_customer_season(self) -> None:
        weekly = build_customer_week_panel(sample_egg_sales())
        totals = weekly.groupby(
            ["kundennummer", "saison"]
        )["anteil_saisonmenge"].sum()

        self.assertTrue(totals.eq(1).all())

    def test_quantity_baselines_use_only_lagged_values(self) -> None:
        data = pd.DataFrame(
            {
                "eier_lag1": [100.0],
                "eier_lag2": [80.0],
                "eier_lag3": [60.0],
                "eier_gewichtet_3": [88.0],
            }
        )
        predictions = baseline_quantity_predictions(data)

        self.assertEqual(predictions.loc[0, "letzte_saison"], 100)
        self.assertEqual(predictions.loc[0, "gewichtete_3"], 88)
        self.assertEqual(predictions.loc[0, "median_3"], 80)
        self.assertEqual(predictions.loc[0, "gedaempfter_trend"], 98)

    def test_next_season(self) -> None:
        self.assertEqual(next_season("2025/26"), "2026/27")

    def test_nowcast_keeps_preseason_forecast_until_first_order(self) -> None:
        customer_backtest = pd.DataFrame(
            {
                "target_saison": ["2024/25"],
                "kundennummer": ["A"],
                "prior_rank": [1],
                "actual_eier": [1_000.0],
                "forecast_segmentierte_regel": [800.0],
            }
        )
        customer_week = pd.DataFrame(
            {
                "saison": ["2023/24", "2024/25"],
                "kundennummer": ["A", "A"],
                "wochen_bis_ostern": [20, 5],
                "eier": [900.0, 1_000.0],
            }
        )

        detail, _ = rolling_nowcast_backtest(
            customer_backtest,
            customer_week,
            cutoffs=(24, 4),
        )
        before_start = detail.loc[
            detail["cutoff_wochen_bis_ostern"].eq(24)
        ].iloc[0]
        after_start = detail.loc[
            detail["cutoff_wochen_bis_ostern"].eq(4)
        ].iloc[0]

        self.assertFalse(before_start["started"])
        self.assertEqual(before_start["forecast_nowcast"], 800.0)
        self.assertTrue(after_start["started"])
        self.assertGreaterEqual(
            after_start["forecast_nowcast"],
            after_start["observed_eier"],
        )
        self.assertGreaterEqual(after_start["forecast_restmenge"], 0)

    def test_weather_week_uses_only_previous_week_as_lag(self) -> None:
        weather = pd.DataFrame(
            {
                "date": pd.to_datetime(["2025-03-01", "2025-03-08"]),
                "temperature_mean_c": [10.0, 20.0],
                "temperature_min_c": [5.0, 15.0],
                "precipitation_mm": [1.0, 2.0],
                "sunshine_hours": [3.0, 4.0],
            }
        )

        weekly = build_weather_week_panel(weather)
        later_week = weekly.loc[
            weekly["wochen_bis_ostern"].eq(6)
        ].iloc[0]

        self.assertEqual(later_week["temperatur_mittel_c"], 20.0)
        self.assertEqual(
            later_week["temperatur_mittel_c_vorwoche"],
            10.0,
        )

    def test_easter_weather_windows_use_only_days_before_easter(self) -> None:
        egg_sales = pd.DataFrame(
            {
                "ist_saison": [True, True],
                "saison": ["2024/25", "2024/25"],
                "osterjahr": [2025, 2025],
                "osterdatum": pd.to_datetime(
                    ["2025-04-20", "2025-04-20"]
                ),
                "produktgruppe": ["bunte_eier_34_20", "bunte_eier_44"],
                "tage_bis_ostern": [1, 8],
                "anzahl_eier": [100, 200],
            }
        )
        weather = pd.DataFrame(
            {
                "date": pd.to_datetime(
                    ["2025-04-18", "2025-04-19", "2025-04-20"]
                ),
                "temperature_mean_c": [10.0, 11.0, 12.0],
                "precipitation_mm": [0.0, 1.0, 2.0],
                "sunshine_hours": [5.0, 4.0, 3.0],
            }
        )

        table = build_easter_weather_season_table(egg_sales, weather)
        all_eggs = table.loc[table["produktgruppe"].eq("alle_gruppen")]

        self.assertEqual(
            all_eggs.loc[
                all_eggs["verkaufsfenster_tage"].eq(7),
                "fenster_eier",
            ].iloc[0],
            100,
        )
        self.assertEqual(
            all_eggs.loc[
                all_eggs["verkaufsfenster_tage"].eq(10),
                "fenster_eier",
            ].iloc[0],
            300,
        )


if __name__ == "__main__":
    unittest.main()
