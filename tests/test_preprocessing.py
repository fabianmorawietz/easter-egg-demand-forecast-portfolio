import sys
from pathlib import Path
import unittest

import pandas as pd

# Direkter Aufruf (`python tests/test_preprocessing.py`) startet Python im
# tests-Ordner. Das Projektverzeichnis muss daher für `src` ergänzt werden.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.business_rules import load_business_rules
from src.preprocessing import (
    add_easter_season_columns,
    build_egg_sales,
    build_invoice_history,
    clean_order_lines,
    data_quality_summary,
)


def sample_lines() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Kundennummer": ["KUNDE_A", "KUNDE_A", "KUNDE_B", "KUNDE_C"],
            "Artikelnummer": ["34", "20", "44", "34"],
            "Artikelbezeichnung": [
                "Bunte Eier A",
                "Bunte Eier B",
                "Bunte Eier B",
                "Bunte Eier C",
            ],
            "Belegnummer": ["RE9900001", "RE9900001", "LI9900002", "955"],
            "Datum": ["2026-07-28", "2026-07-28", "2026-07-27", "2026-07-27"],
            "Buchungsmenge": [2, 3, 4, "0,5"],
            "ges. Preis (Netto)": [20.00, 30.00, 40.00, "5,00"],
        }
    )


class PreprocessingTests(unittest.TestCase):
    def test_only_sales_prefixes_become_invoices(self) -> None:
        lines = clean_order_lines(sample_lines())
        invoices, customer_year = build_invoice_history(lines)

        # Die präfixlose Belegnummer 955 ist ein Einkauf und keine Rechnung.
        self.assertEqual(set(invoices["belegnummer"]), {"RE9900001", "LI9900002"})
        self.assertEqual(invoices.loc[invoices["belegnummer"] == "RE9900001", "rechnungswert_netto"].iat[0], 50.00)
        self.assertEqual(customer_year["jahresumsatz_netto"].sum(), 90.00)

    def test_document_types_are_classified_by_prefix(self) -> None:
        raw = sample_lines()
        raw["Belegnummer"] = ["RE1", "LI1", "Inventur 2026", "2.2025.18"]
        lines = clean_order_lines(raw)

        self.assertEqual(
            lines.sort_values("source_row")["belegart"].tolist(),
            ["verkauf", "verkauf", "sonstige_buchung", "einkauf"],
        )

    def test_reused_invoice_number_on_another_date_is_a_separate_event(self) -> None:
        raw = sample_lines()
        raw.loc[1, "Datum"] = "2026-07-29"
        lines = clean_order_lines(raw)
        invoices, _ = build_invoice_history(lines)

        self.assertEqual(len(invoices), 3)

    def test_missing_transaction_fields_are_quarantined_not_dropped(self) -> None:
        raw = sample_lines()
        raw.loc[0, "Belegnummer"] = None
        raw.loc[1, "Buchungsmenge"] = None
        raw.loc[2, "ges. Preis (Netto)"] = None

        lines = clean_order_lines(raw)
        summary = data_quality_summary(lines)
        invoices, _ = build_invoice_history(lines)

        self.assertEqual(summary["positions_total"], 4)
        self.assertEqual(summary["positions_without_belegnummer"], 1)
        # Ohne Belegnummer, ohne Menge und der Einkauf fallen heraus; der
        # fehlende Preis allein macht eine Position nicht unbrauchbar.
        self.assertEqual(summary["positions_forecast_eligible"], 1)
        # Die Zeile ohne Belegnummer und der Einkauf sind keine Rechnungen.
        self.assertEqual(len(invoices), 2)
        self.assertTrue(invoices.loc[invoices["belegnummer"] == "LI9900002", "rechnungswert_netto"].isna().iat[0])

    def test_egg_sales_are_grouped_netted_and_converted_to_eggs(self) -> None:
        raw = pd.DataFrame(
            {
                "Kundennummer": ["KUNDE_TEST"] * 8,
                "Artikelnummer": ["34", "34", "44", "26", "50", "34", "34", "20"],
                "Artikelbezeichnung": [
                    # Die Bezeichnung ist bewusst uneinheitlich: Sie darf die
                    # Zuordnung nicht mehr beeinflussen.
                    'Hausmarke Bunte Eier Klasse "M"',
                    "Brucheier Bodenhaltung",
                    'Bunte Eier "BIO"',
                    "Eierhöcker Kunststoff",
                    "Lohnfärben Klasse M",
                    'Bunte Eier Klasse "M"',
                    'Bunte Eier Klasse "M"',
                    'Bunte Eier Klasse "M"',
                ],
                "Belegnummer": [
                    "RE1",
                    "RE1",
                    "RE2",
                    "RE3",
                    "RE4",
                    "Jahresabschluss 2025",
                    "955",
                    "RE5",
                ],
                "Datum": ["2026-01-01"] * 8,
                "Buchungsmenge": [10, -2, "0,666", 10, 10, 100, 7, 5],
                "ges. Preis (Netto)": [1000, 200, 66.6, 20, 100, 10000, 300, None],
            }
        )

        egg_sales = build_egg_sales(clean_order_lines(raw))

        # RE3 ist Verpackung ohne Produktgruppe, der Abschlussbeleg und die
        # präfixlose Einkaufszeile zählen nicht als Verkauf.
        self.assertEqual(set(egg_sales["belegnummer"]), {"RE1", "RE2", "RE4", "RE5"})

        re1 = egg_sales.loc[egg_sales["belegnummer"] == "RE1"]
        # Beide Zeilen liegen auf Artikel 34 und werden trotz unterschiedlicher
        # Bezeichnung zu einer Gruppe saldiert.
        self.assertEqual(len(re1), 1)
        self.assertEqual(re1["einheiten_netto"].iat[0], 8)
        self.assertEqual(re1["anzahl_eier"].iat[0], 2880)
        self.assertEqual(re1["produktgruppe"].iat[0], "bunte_eier_34_20")
        self.assertEqual(re1["umsatz_netto"].iat[0], 800)
        self.assertTrue(re1["enthaelt_storno"].iat[0])
        self.assertEqual(re1["saison"].iat[0], "2025/26")

        self.assertEqual(
            egg_sales.loc[egg_sales["belegnummer"] == "RE2", "anzahl_eier"].iat[0],
            240,
        )
        self.assertEqual(
            egg_sales.loc[egg_sales["belegnummer"] == "RE4", "produktgruppe"].iat[0],
            "lohnfaerben",
        )
        # Ein fehlender Preis lässt die Menge unberührt und nur den Umsatz offen.
        re5 = egg_sales.loc[egg_sales["belegnummer"] == "RE5"]
        self.assertEqual(re5["anzahl_eier"].iat[0], 1800)
        self.assertTrue(pd.isna(re5["umsatz_netto"].iat[0]))

    def test_collective_article_excludes_unrelated_positions(self) -> None:
        raw = pd.DataFrame(
            {
                "Kundennummer": ["KUNDE_TEST"] * 3,
                "Artikelnummer": ["50", "50", "50"],
                "Artikelbezeichnung": [
                    "Lohnfärben Bodenhaltung",
                    "Eierhöcker Plastik gebraucht",
                    "Spedition",
                ],
                "Belegnummer": ["RE1", "RE2", "RE3"],
                "Datum": ["2026-01-01"] * 3,
                "Buchungsmenge": [10, 30000, 1],
                "ges. Preis (Netto)": [100, 5000, 250],
            }
        )

        lines = clean_order_lines(raw)
        egg_sales = build_egg_sales(lines)

        self.assertEqual(lines["artfremde_position"].sum(), 2)
        self.assertEqual(set(egg_sales["belegnummer"]), {"RE1"})
        self.assertEqual(egg_sales["anzahl_eier"].iat[0], 3600)

    def test_excluded_customer_never_counts_as_sale(self) -> None:
        # Die Nummer kommt aus der Konfiguration, damit keine Kundennummer im
        # Testcode steht.
        excluded = next(iter(load_business_rules()["excluded_customers"]))
        raw = sample_lines()
        raw["Kundennummer"] = [excluded, excluded, "KUNDE_B", "KUNDE_C"]

        lines = clean_order_lines(raw)
        invoices, _ = build_invoice_history(lines)
        egg_sales = build_egg_sales(lines)
        summary = data_quality_summary(lines)

        # Die Rechnung RE9900001 gehört der ausgeschlossenen Nummer und fällt
        # weg, obwohl sie formal ein Verkauf auf Artikel 34 und 20 ist.
        self.assertEqual(set(invoices["belegnummer"]), {"LI9900002"})
        self.assertNotIn(excluded, set(egg_sales["kundennummer"]))
        self.assertEqual(summary["positions_ausgeschlossene_kunden"], 2)
        self.assertEqual(summary["positions_ausgeschlossene_kunden_als_verkauf"], 2)
        # Die Zeilen bleiben zur Nachvollziehbarkeit in den Positionsdaten.
        self.assertEqual(int(lines["ausgeschlossener_kunde"].sum()), 2)

    def test_empty_result_keeps_season_columns(self) -> None:
        raw = sample_lines()
        raw["Belegnummer"] = ["Inventur"] * 4

        egg_sales = build_egg_sales(clean_order_lines(raw))

        self.assertTrue(egg_sales.empty)
        self.assertIn("gruendonnerstag", egg_sales.columns)

    def test_easter_season_boundaries(self) -> None:
        dates = pd.DataFrame(
            {
                "datum": pd.to_datetime(
                    ["2024-08-31", "2024-09-01", "2025-04-20", "2025-04-21"]
                )
            }
        )

        result = add_easter_season_columns(dates)

        self.assertTrue(pd.isna(result.loc[0, "saison"]))
        self.assertEqual(result.loc[1, "saison"], "2024/25")
        self.assertEqual(result.loc[2, "saison"], "2024/25")
        self.assertTrue(pd.isna(result.loc[3, "saison"]))
        self.assertEqual(result.loc[1, "saisonstart"], pd.Timestamp("2024-09-01"))
        self.assertEqual(result.loc[2, "osterdatum"], pd.Timestamp("2025-04-20"))
        self.assertEqual(result.loc[2, "tage_bis_ostern"], 0)
        self.assertEqual(result.loc[1, "saisonwoche"], 1)
        self.assertEqual(
            result["ausserhalb_saison"].tolist(),
            [True, False, False, True],
        )

    def test_gruendonnerstag_is_the_operational_deadline(self) -> None:
        # Ostersonntag 2025 war der 20. April, Gründonnerstag der 17. April.
        dates = pd.DataFrame(
            {"datum": pd.to_datetime(["2025-04-17", "2025-04-18", "2025-04-20"])}
        )

        result = add_easter_season_columns(dates)

        self.assertEqual(result.loc[0, "gruendonnerstag"], pd.Timestamp("2025-04-17"))
        self.assertEqual(result.loc[0, "tage_bis_gruendonnerstag"], 0)
        self.assertEqual(result.loc[1, "tage_bis_gruendonnerstag"], -1)
        # Die Saison endet weiterhin am Ostersonntag, damit Karfreitag und
        # Karsamstag nicht verloren gehen.
        self.assertEqual(result["ist_saison"].tolist(), [True, True, True])
        self.assertEqual(
            result["nach_letztem_verkaufstag"].tolist(),
            [False, True, True],
        )


if __name__ == "__main__":
    unittest.main()
