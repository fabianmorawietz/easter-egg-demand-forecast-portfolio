import sys
from pathlib import Path
import unittest

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.customer_ranking import (
    RankingMethod,
    choose_ranking_method,
    rank_customers,
    revenue_history,
    rolling_ranking_backtest,
)


def panel(revenue: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Baut ein minimales Kunden-Saison-Panel aus {Kunde: {Saison: Umsatz}}.

    Wie im echten Panel fehlen Zeilen vor dem ersten Kauf eines Kunden, und
    eine Saison ohne Kauf danach steht mit null darin.
    """
    rows = [
        {
            "kundennummer": customer,
            "saison": season,
            "umsatz": value,
            "eier": value * 10,
            "target_observed": True,
        }
        for customer, seasons in revenue.items()
        for season, value in seasons.items()
    ]
    return pd.DataFrame(rows)


class CustomerTypeTests(unittest.TestCase):
    def test_types_follow_history_and_variation(self) -> None:
        data = panel(
            {
                "STABIL": {"2021/22": 100, "2022/23": 110, "2023/24": 90},
                "NEU": {"2023/24": 500},
                "SPRUNG": {"2021/22": 10, "2022/23": 400, "2023/24": 20},
                "LUECKE": {"2021/22": 100, "2022/23": 0, "2023/24": 100},
            }
        )

        history = revenue_history(data, "2024/25")

        self.assertEqual(history.loc["STABIL", "kundentyp"], "stabil")
        self.assertEqual(history.loc["NEU", "kundentyp"], "neu")
        self.assertEqual(history.loc["SPRUNG", "kundentyp"], "schwankend")
        # Eine Saison ohne Kauf macht einen Kunden schwankend, auch wenn die
        # übrigen Saisons gleich hoch sind.
        self.assertEqual(history.loc["LUECKE", "kundentyp"], "schwankend")
        self.assertEqual(history.loc["NEU", "saisons_historie"], 1)

    def test_newest_season_is_lag_one(self) -> None:
        data = panel({"A": {"2021/22": 1, "2022/23": 2, "2023/24": 3}})

        history = revenue_history(data, "2024/25")

        self.assertEqual(history.loc["A", "umsatz_lag1"], 3)
        self.assertEqual(history.loc["A", "umsatz_lag3"], 1)


class RankingTests(unittest.TestCase):
    def test_stable_customers_are_ranked_by_average(self) -> None:
        data = panel(
            {
                "A": {"2021/22": 100, "2022/23": 100, "2023/24": 130},
                "B": {"2021/22": 120, "2022/23": 120, "2023/24": 120},
            }
        )

        ranked = rank_customers(data, "2024/25", k=2)

        # A hatte zuletzt mehr, im Durchschnitt aber weniger als B.
        self.assertEqual(ranked["kundennummer"].tolist(), ["B", "A"])
        self.assertAlmostEqual(ranked.loc[0, "ranglistenwert"], 120)

    def test_method_variants_change_only_their_customer_type(self) -> None:
        data = panel(
            {
                "NEU": {"2023/24": 300},
                "SPRUNG": {"2021/22": 10, "2022/23": 400, "2023/24": 20},
            }
        )
        method = RankingMethod(neu="halbe_letzte_saison", schwankend="maximum")

        ranked = rank_customers(data, "2024/25", k=2, method=method).set_index(
            "kundennummer"
        )

        self.assertAlmostEqual(ranked.loc["NEU", "ranglistenwert"], 150)
        self.assertAlmostEqual(ranked.loc["SPRUNG", "ranglistenwert"], 400)

    def test_ranking_never_looks_at_the_target_season(self) -> None:
        base = {
            "A": {"2022/23": 100, "2023/24": 100},
            "B": {"2022/23": 50, "2023/24": 50},
        }
        with_future = {
            "A": {**base["A"], "2024/25": 1},
            "B": {**base["B"], "2024/25": 10_000},
        }

        ranked_base = rank_customers(panel(base), "2024/25", k=1)
        ranked_future = rank_customers(panel(with_future), "2024/25", k=1)

        self.assertEqual(ranked_base["kundennummer"].tolist(), ["A"])
        self.assertEqual(ranked_future["kundennummer"].tolist(), ["A"])

    def test_customers_without_positive_score_are_not_selected(self) -> None:
        data = panel(
            {
                "AKTIV": {"2023/24": 10},
                "INAKTIV": {"2022/23": 0, "2023/24": 0},
            }
        )

        ranked = rank_customers(data, "2024/25", k=5)

        self.assertEqual(ranked["kundennummer"].tolist(), ["AKTIV"])


class RankingBacktestTests(unittest.TestCase):
    def _data(self) -> pd.DataFrame:
        return panel(
            {
                "GROSS": {
                    "2019/20": 100,
                    "2020/21": 100,
                    "2021/22": 100,
                    "2022/23": 100,
                    "2023/24": 100,
                },
                "KLEIN": {
                    "2019/20": 10,
                    "2020/21": 10,
                    "2021/22": 10,
                    "2022/23": 10,
                    "2023/24": 10,
                },
            }
        )

    def test_coverage_is_share_of_next_season_revenue(self) -> None:
        detail = rolling_ranking_backtest(
            self._data(),
            k=1,
            first_target_season="2020/21",
            methods=[RankingMethod()],
        )

        # Der große Kunde wird immer gewählt und trägt 100 von 110.
        self.assertTrue((detail["abdeckung"].round(4) == round(100 / 110, 4)).all())
        self.assertTrue((detail["treffer_topk"] == 1.0).all())

    def test_default_rule_is_kept_without_proven_advantage(self) -> None:
        detail = rolling_ranking_backtest(
            self._data(),
            k=1,
            first_target_season="2020/21",
        )

        method, reason = choose_ranking_method(detail)

        # Alle Varianten wählen denselben Kunden; es gibt keinen Grund zu wechseln.
        self.assertEqual(method, RankingMethod())
        self.assertIn("Standardregel", reason)


if __name__ == "__main__":
    unittest.main()
