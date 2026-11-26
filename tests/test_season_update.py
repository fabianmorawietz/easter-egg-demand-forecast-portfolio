import sys
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.season_update import (
    phase_for_weeks,
    rolling_update_backtest,
    update_forecasts,
    visible_share,
)


def one(values: dict[str, np.ndarray], method: str) -> float:
    return float(values[method][0])


class UpdateFormulaTests(unittest.TestCase):
    def test_formulas_for_a_customer_ahead_of_plan(self) -> None:
        # Vorab 1000, bisher 600 bestellt, üblich wären erst 40 %.
        values = update_forecasts([600], [1000], [0.4], [8])

        self.assertAlmostEqual(one(values, "vorabprognose"), 1000)
        self.assertAlmostEqual(one(values, "hochrechnung"), 1500)
        self.assertAlmostEqual(one(values, "vorab_plus_rest"), 600 + 1000 * 0.6)
        self.assertAlmostEqual(one(values, "mischung_50"), 0.5 * 1500 + 0.5 * 1200)
        self.assertAlmostEqual(one(values, "benktander"), 0.4 * 1500 + 0.6 * 1200)

    def test_no_estimate_is_below_the_observed_quantity(self) -> None:
        values = update_forecasts([5000], [1000], [0.9], [2])

        for method, estimate in values.items():
            self.assertGreaterEqual(float(estimate[0]), 5000, method)

    def test_pace_is_bounded_by_the_prior(self) -> None:
        # Sehr früher Einzelauftrag: 1 % üblich, aber schon 100 Eier bestellt.
        values = update_forecasts([100], [1000], [0.01], [20])

        self.assertAlmostEqual(one(values, "hochrechnung"), 4000)

    def test_customer_without_orders_keeps_prior_for_pace(self) -> None:
        values = update_forecasts([0], [1000], [0.5], [6])

        self.assertAlmostEqual(one(values, "hochrechnung"), 1000)
        # "Vorab plus Rest" rechnet ehrlich mit, dass die Hälfte schon fehlt.
        self.assertAlmostEqual(one(values, "vorab_plus_rest"), 500)

    def test_previous_rule_switches_by_weeks_to_easter(self) -> None:
        early = update_forecasts([600], [1000], [0.4], [14])
        late = update_forecasts([600], [1000], [0.4], [3])

        self.assertAlmostEqual(one(early, "bisherige_regel"), 1000)
        self.assertAlmostEqual(one(late, "bisherige_regel"), 1500)

    def test_phases(self) -> None:
        self.assertEqual(phase_for_weeks(20), "frueh")
        self.assertEqual(phase_for_weeks(12), "frueh")
        self.assertEqual(phase_for_weeks(8), "mittel")
        self.assertEqual(phase_for_weeks(5), "spaet")


class VisibleShareTests(unittest.TestCase):
    def setUp(self) -> None:
        self.easter = pd.Timestamp("2025-04-20")
        self.start = pd.Timestamp("2024-09-01")
        # Je ein Viertel in den Wochen 3, 2, 1 und 0 vor Ostern.
        self.profile = pd.Series(0.25, index=[0, 1, 2, 3])

    def test_full_weeks_match_the_backtest(self) -> None:
        # Genau zwei Wochen vor Ostern sind die Wochen 3 und 2 vergangen.
        as_of = self.easter - pd.Timedelta(days=14)

        share = visible_share(self.profile, as_of, self.easter, self.start)

        self.assertAlmostEqual(share, 0.5)

    def test_partial_week_counts_elapsed_days(self) -> None:
        # Drei Tage später sind drei weitere Tage von Woche 1 vergangen.
        as_of = self.easter - pd.Timedelta(days=11)

        share = visible_share(self.profile, as_of, self.easter, self.start)

        self.assertAlmostEqual(share, 0.5 + 0.25 * 3 / 7)

    def test_before_season_nothing_is_visible(self) -> None:
        share = visible_share(
            self.profile,
            self.start - pd.Timedelta(days=1),
            self.easter,
            self.start,
        )

        self.assertEqual(share, 0.0)


class UpdateBacktestTests(unittest.TestCase):
    def test_backtest_only_sees_weeks_up_to_the_cutoff(self) -> None:
        shape_detail = pd.DataFrame(
            {
                "target_saison": ["2024/25"] * 3,
                "kundennummer": ["A"] * 3,
                "wochen_bis_ostern": [6, 3, 0],
                "actual_eier": [100.0, 200.0, 300.0],
                "anteil_kurve": [0.2, 0.3, 0.5],
            }
        )
        priors = pd.DataFrame(
            {"target_saison": ["2024/25"], "kundennummer": ["A"], "vorabprognose": [500.0]}
        )

        detail = rolling_update_backtest(
            shape_detail, "kurve", priors, cutoffs=(6, 3, 1)
        ).set_index("wochen_bis_ostern")

        self.assertEqual(detail.loc[6, "bisher_bestellt"], 100)
        self.assertEqual(detail.loc[3, "bisher_bestellt"], 300)
        self.assertEqual(detail.loc[1, "bisher_bestellt"], 300)
        self.assertAlmostEqual(detail.loc[3, "sichtbarer_anteil"], 0.5)
        self.assertEqual(detail.loc[3, "actual_restmenge"], 300)
        self.assertAlmostEqual(detail.loc[3, "gesamt_vorab_plus_rest"], 300 + 500 * 0.5)


if __name__ == "__main__":
    unittest.main()
