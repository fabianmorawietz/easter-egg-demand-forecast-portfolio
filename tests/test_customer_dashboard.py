import sys
from dataclasses import replace
from pathlib import Path
import unittest

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.customer_dashboard import (
    DashboardData,
    customer_replay,
    customer_snapshot,
    future_four_week_windows,
)
from src.preprocessing import easter_sunday


TARGET = "2025/26"
EASTER = easter_sunday(2026)


def evaluation(not_reliable: bool = False) -> dict:
    return {
        "anpassung": {
            "frueh": {"verfahren": "bisherige_regel"},
            "mittel": {"verfahren": "bisherige_regel"},
            "spaet": {"verfahren": "vorab_plus_rest"},
        },
        "menge": {"nicht_belastbar": not_reliable},
    }


class CustomerDashboardTests(unittest.TestCase):
    def _data(self, with_current_order: bool) -> DashboardData:
        egg_sales = pd.DataFrame(
            {
                "kundennummer": ["A"] if with_current_order else [],
                "saison": [TARGET] if with_current_order else [],
                "datum": [EASTER - pd.Timedelta(weeks=5)] if with_current_order else [],
                "anzahl_eier": [100] if with_current_order else [],
                "belegnummer": ["R1"] if with_current_order else [],
                "produktgruppe": ["bunte_eier_34_20"] if with_current_order else [],
            }
        )
        weekly = pd.DataFrame(
            {
                "kundennummer": ["A", "A", "B", "B"],
                "saison": [TARGET] * 4,
                "wochen_bis_ostern": [10, 2, 10, 2],
                "anteil_saisonmenge": [0.4, 0.6, 0.4, 0.6],
                "kurve": ["kundenkurve_geglaettet"] * 4,
            }
        )
        windows = pd.DataFrame(
            {
                "kundennummer": ["A", "A"],
                "zeitblock": [2, 0],
                "saisons_mit_bestellung": [3, 2],
                "saisons_betrachtet": [3, 3],
            }
        )
        # Fünf frühere Saisons, in denen das Verfahren beim Kunden A genau traf.
        update_backtest = pd.DataFrame(
            {
                "target_saison": ["2020/21", "2021/22", "2022/23", "2023/24", "2024/25"],
                "kundennummer": ["A"] * 5,
                "wochen_bis_ostern": [5] * 5,
                "bisher_bestellt": [50.0] * 5,
                "vorabprognose": [200.0] * 5,
                "gesamt_gewaehlt": [200.0] * 5,
                "actual_eier": [200.0] * 5,
            }
        )
        intervals = pd.DataFrame(
            {
                "wochen_bis_ostern": list(range(26, 0, -1)),
                "untere_grenze": [0.8] * 26,
                "obere_grenze": [1.2] * 26,
            }
        )
        return DashboardData(
            produktgruppe="bunte_eier_34_20",
            egg_sales=egg_sales,
            customer_season=pd.DataFrame(),
            customer_week=pd.DataFrame(),
            forecast=pd.DataFrame(
                {
                    "kundennummer": ["A", "B"],
                    "saison": [TARGET, TARGET],
                    "forecast_eier": [200, 100],
                    "forecast_untere_grenze": [150, 70],
                    "forecast_obere_grenze": [260, 130],
                    "kundentyp": ["stabil", "stabil"],
                    "ausgewaehltes_modell": ["segmentierte_regel"] * 2,
                }
            ),
            weekly_forecast=weekly,
            window_forecast=windows,
            update_backtest=update_backtest,
            update_intervals=intervals,
            evaluation=evaluation(),
        )

    def test_before_first_order_keeps_prior_forecast(self) -> None:
        data = self._data(with_current_order=False)

        snapshot = customer_snapshot(data, "A", "2025-12-01")

        self.assertEqual(snapshot.stage, "noch keine Bestellung")
        self.assertEqual(snapshot.estimated_total, 200)
        self.assertEqual(snapshot.estimated_remaining, 200)

    def test_before_season_uses_prior_interval_and_all_windows(self) -> None:
        data = self._data(with_current_order=False)

        snapshot = customer_snapshot(data, "A", "2025-08-15")
        windows = future_four_week_windows(data, snapshot)

        self.assertEqual(snapshot.stage, "vor Saisonbeginn")
        self.assertEqual(snapshot.expected_visible_share, 0)
        self.assertEqual((snapshot.lower_total, snapshot.upper_total), (150, 260))
        self.assertAlmostEqual(windows["erwartete_eier"].sum(), 200)

    def test_late_season_uses_the_chosen_method(self) -> None:
        data = self._data(with_current_order=True)
        as_of = EASTER - pd.Timedelta(weeks=5)

        snapshot = customer_snapshot(data, "A", as_of)

        # Fünf Wochen vor Ostern gilt "Vorab plus Rest": 100 bestellt, laut
        # Kurve wären 40 % üblich, also kommen 60 % der Vorabprognose hinzu.
        self.assertEqual(snapshot.method_key, "vorab_plus_rest")
        self.assertAlmostEqual(snapshot.expected_visible_share, 0.4)
        self.assertAlmostEqual(snapshot.estimated_total, 100 + 200 * 0.6)
        self.assertAlmostEqual(snapshot.estimated_remaining, 120)
        self.assertAlmostEqual(snapshot.lower_total, 220 * 0.8)
        self.assertAlmostEqual(snapshot.upper_total, 220 * 1.2)
        self.assertEqual(snapshot.quality, "gut")
        windows = future_four_week_windows(data, snapshot)
        self.assertAlmostEqual(windows["erwartete_eier"].sum(), 120)
        # Die Restmenge liegt nur noch im letzten Fenster vor Gründonnerstag.
        self.assertEqual(windows["zeitfenster_bis"].max(), EASTER - pd.Timedelta(days=3))

    def test_snapshot_reports_gruendonnerstag_as_deadline(self) -> None:
        data = self._data(with_current_order=True)
        as_of = EASTER - pd.Timedelta(weeks=5)

        snapshot = customer_snapshot(data, "A", as_of)

        self.assertEqual(snapshot.last_selling_day, EASTER - pd.Timedelta(days=3))
        self.assertEqual(snapshot.days_to_last_selling_day, 32)

    def test_other_product_groups_do_not_count_as_observed(self) -> None:
        data = self._data(with_current_order=True)
        foreign = replace(
            data,
            egg_sales=data.egg_sales.assign(produktgruppe="lohnfaerben"),
        )

        snapshot = customer_snapshot(foreign, "A", EASTER - pd.Timedelta(weeks=5))

        self.assertEqual(snapshot.observed_eggs, 0)
        self.assertEqual(snapshot.stage, "noch keine Bestellung")

    def test_unreliable_group_is_never_rated_as_good(self) -> None:
        data = replace(self._data(with_current_order=True), evaluation=evaluation(True))

        snapshot = customer_snapshot(data, "A", EASTER - pd.Timedelta(weeks=5))

        self.assertEqual(snapshot.quality, "nicht belastbar")

    def test_missing_export_does_not_count_as_missing_orders(self) -> None:
        # Die Daten enden vor Saisonbeginn: Ein fehlender Export darf die
        # Vorabprognose nicht senken, auch wenn der Stichtag spät liegt.
        data = self._data(with_current_order=False)
        data = replace(
            data,
            egg_sales=pd.DataFrame(
                {
                    "kundennummer": ["B"],
                    "saison": ["2024/25"],
                    "datum": [pd.Timestamp("2025-05-01")],
                    "anzahl_eier": [10],
                    "belegnummer": ["R0"],
                    "produktgruppe": ["bunte_eier_34_20"],
                }
            ),
        )

        snapshot = customer_snapshot(data, "A", EASTER - pd.Timedelta(weeks=2))
        windows = future_four_week_windows(data, snapshot)

        self.assertEqual(snapshot.stage, "noch keine Daten")
        self.assertEqual(snapshot.estimated_total, 200)
        self.assertAlmostEqual(windows["erwartete_eier"].sum(), 200)

    def test_update_stops_at_the_latest_known_order_date(self) -> None:
        data = self._data(with_current_order=True)
        late = EASTER - pd.Timedelta(weeks=2)

        snapshot = customer_snapshot(data, "A", late)

        # Bekannt ist nur der Stand fünf Wochen vor Ostern; die Schätzung ist
        # deshalb dieselbe wie an jenem Tag und nicht künstlich gesenkt.
        self.assertEqual(snapshot.knowledge_date, EASTER - pd.Timedelta(weeks=5))
        self.assertAlmostEqual(snapshot.estimated_total, 100 + 200 * 0.6)

    def test_replay_returns_the_customers_backtest_path(self) -> None:
        data = self._data(with_current_order=True)

        replay = customer_replay(data, "A")

        self.assertEqual(replay["target_saison"].nunique(), 3)
        self.assertTrue((replay["actual_eier"] == 200).all())


if __name__ == "__main__":
    unittest.main()
