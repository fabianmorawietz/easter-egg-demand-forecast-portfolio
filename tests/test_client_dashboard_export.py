import json
import re
import sys
from pathlib import Path
import unittest

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.client_dashboard_export import (
    fluctuation_shares,
    previous_season_error,
    render_html,
    switching_customers,
    verdict,
)


def sales(rows: list[tuple[str, str, str, int]]) -> pd.DataFrame:
    return pd.DataFrame(
        rows,
        columns=["kundennummer", "saison", "produktgruppe", "anzahl_eier"],
    ).assign(ist_saison=True)


SEASONS = ["2021/22", "2022/23", "2023/24", "2024/25", "2025/26"]


class SwitchingCustomerTests(unittest.TestCase):
    def test_customer_alternating_between_groups_is_found(self) -> None:
        own = [90_000, 0, 90_000, 0, 90_000]
        rows = []
        for season, value in zip(SEASONS, own):
            rows.append(("WECHSEL", season, "bunte_eier_44", value))
            rows.append(("WECHSEL", season, "lohnfaerben", 90_000 - value))
        result = switching_customers(sales(rows))

        self.assertEqual(result["kunde"].tolist(), ["WECHSEL"])
        self.assertAlmostEqual(result["zusammen"].iat[0], 90_000)

    def test_steady_buyer_is_not_a_switcher(self) -> None:
        rows = []
        for season in SEASONS:
            rows.append(("STETIG", season, "bunte_eier_44", 50_000))
            rows.append(("STETIG", season, "lohnfaerben", 1_000))

        self.assertTrue(switching_customers(sales(rows)).empty)


    def test_single_switch_is_not_a_switcher(self) -> None:
        rows = []
        for season, value in zip(SEASONS, [0, 0, 90_000, 90_000, 90_000]):
            rows.append(("EINMAL", season, "bunte_eier_44", value))
            rows.append(("EINMAL", season, "lohnfaerben", 90_000 - value))

        self.assertTrue(switching_customers(sales(rows)).empty)

    def test_tiny_moves_do_not_count_as_switching(self) -> None:
        rows = []
        for season, value in zip(SEASONS, [4_000, 0, 4_000, 0, 4_000]):
            rows.append(("KLEIN", season, "bunte_eier_44", value + 20_000))
            rows.append(("KLEIN", season, "lohnfaerben", 4_000 - value))

        self.assertTrue(switching_customers(sales(rows)).empty)


class FluctuationTests(unittest.TestCase):
    def test_shares_separate_one_off_orders_from_switchers(self) -> None:
        rows = [("EINMAL", "2022/23", "bunte_eier_44", 300_000)]
        rows += [("STETIG", season, "bunte_eier_44", 50_000) for season in SEASONS]
        for season, value in zip(SEASONS, [100_000, 0, 100_000, 0, 0]):
            rows.append(("GROSS", season, "bunte_eier_44", value))
        for season, value in zip(SEASONS, [0, 25_000, 0, 0, 0]):
            rows.append(("KLEIN", season, "bunte_eier_44", value))
        listed = pd.DataFrame({"kunde": ["GROSS", "KLEIN"]})

        shares = fluctuation_shares(sales(rows), listed)

        # Änderungen: EINMAL 600.000, GROSS 300.000, KLEIN 50.000, STETIG 0.
        self.assertAlmostEqual(shares["einmalig"], 600 / 950)
        self.assertAlmostEqual(shares["groesster_wechsler"], 300 / 950)
        self.assertAlmostEqual(shares["weitere_wechsler"], 50 / 950)


class SummaryTests(unittest.TestCase):
    def test_previous_season_error_covers_mean_and_worst_season(self) -> None:
        totals = pd.Series({"2022/23": 100.0, "2023/24": 100.0, "2024/25": 200.0})

        error = previous_season_error(totals)

        self.assertAlmostEqual(error["mittel"], 100 / 300)
        self.assertAlmostEqual(error["maximal"], 0.5)

    def test_verdict_follows_expected_error(self) -> None:
        self.assertEqual(
            verdict({"menge": {"nicht_belastbar": True, "wape_erwartet": 1.2}}),
            "nicht belastbar",
        )
        self.assertEqual(
            verdict({"menge": {"nicht_belastbar": False, "wape_erwartet": 0.2}}),
            "brauchbar",
        )
        self.assertEqual(
            verdict({"menge": {"nicht_belastbar": False, "wape_erwartet": 0.5}}),
            "grobe Orientierung",
        )


class RenderTests(unittest.TestCase):
    def test_data_cannot_break_out_of_the_script_tag(self) -> None:
        html = render_html(
            {"text": "</script><b>x</b>"},
            template='<script id="daten" type="application/json">__DATA__</script>',
        )

        self.assertEqual(html.count("</script>"), 1)
        embedded = re.search(r'json">(.*)</script>', html).group(1)
        self.assertEqual(json.loads(embedded)["text"], "</script><b>x</b>")

    def test_page_works_without_internet(self) -> None:
        template = (PROJECT_ROOT / "src" / "client_dashboard_template.html").read_text(
            encoding="utf-8"
        )

        # Der SVG-Namensraum ist nur eine Kennung und lädt nichts nach.
        references = re.findall(r'(?:src|href)="https?://', template)
        self.assertEqual(references, [])
        self.assertNotIn("<link", template)


if __name__ == "__main__":
    unittest.main()
