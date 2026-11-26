"""Bereinigung und Aggregation vertraulicher Bestellpositionsdaten.

Das Belegpräfix entscheidet über die fachliche Bedeutung eines Belegs:

* ``RE`` und ``LI`` sind Verkäufe an Kunden.
* Eine präfixlose Zahl ist ein Einkauf der Färberei, kein Verkauf.
* Alle übrigen Präfixe (Kasse, Inventur, Korrektur, Abschluss …) und Zeilen
  ohne Belegnummer sind interne Buchungen und zählen nicht als Verkauf.

Ob eine Position zu einer Produktgruppe gehört, entscheidet ausschließlich die
Artikelnummer. Die Artikelbezeichnung wird nur noch mitgeführt, nie ausgewertet.

Kundennummern unter ``excluded_customers`` in ``config/business_rules.json``
sind keine Kunden, etwa die eigene Nummer der Färberei. Ihre Positionen bleiben
zur Nachvollziehbarkeit erhalten, zählen aber nie als Rechnung oder Verkauf.
Die Rohdatei wird nur gelesen und niemals verändert.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.business_rules import article_to_product_group, load_business_rules


_RULES = load_business_rules()
EGGS_PER_UNIT = int(_RULES["default_eggs_per_unit"])
SEASON_START_MONTH = int(_RULES["season_start_month"])
SEASON_START_DAY = int(_RULES["season_start_day"])
LAST_SELLING_DAY_OFFSET = int(_RULES["last_selling_day_offset_days"])
SALES_PREFIXES = tuple(_RULES["sales_document_prefixes"])
EXCLUDED_CUSTOMERS = frozenset(str(customer) for customer in _RULES["excluded_customers"])

VERKAUF = "verkauf"
EINKAUF = "einkauf"
SONSTIGE = "sonstige_buchung"
OHNE_BELEG = "ohne_beleg"

REQUIRED_COLUMNS = {
    "Kundennummer": "kundennummer",
    "Artikelnummer": "artikelnummer",
    "Artikelbezeichnung": "artikelbezeichnung",
    "Belegnummer": "belegnummer",
    "Datum": "datum",
    "Buchungsmenge": "buchungsmenge",
    "ges. Preis (Netto)": "netto_preis",
}


class DataValidationError(ValueError):
    """Die Quelldaten können nicht eindeutig für die Prognose verwendet werden."""


def _identifier(value: object) -> str | pd.NA:
    """Bewahrt Nummern als Text und entfernt nur eine Excel-Nachkommastelle .0."""
    if pd.isna(value):
        return pd.NA
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    text = str(value).strip()
    return text if text else pd.NA


def _as_number(series: pd.Series) -> pd.Series:
    """Liest Zahlen aus Excel sowie deutsche Textformate robust ein (Mengen und Preise als Zahlen einlesen)."""
    def convert(value: object) -> object:
        if isinstance(value, str):
            value = value.strip()
            if "," in value:
                value = value.replace(".", "").replace(",", ".")
        return value

    return pd.to_numeric(series.map(convert), errors="coerce")


def document_prefix(series: pd.Series) -> pd.Series:
    """Liest das führende Buchstabenpräfix einer Belegnummer aus.

    Für eine präfixlose Zahl wie ``955`` oder ``2.2025.18`` ist das Ergebnis ein
    leerer Text; fehlende Belegnummern bleiben fehlend.
    """
    text = series.astype("string").str.strip()
    return text.str.extract(r"^([^0-9]*)", expand=False).str.strip()


def classify_documents(series: pd.Series) -> pd.Series:
    """Ordnet jede Belegnummer ihrer fachlichen Bedeutung zu."""
    prefix = document_prefix(series)
    result = pd.Series(SONSTIGE, index=series.index, dtype="string")
    result = result.mask(prefix.eq(""), EINKAUF)
    result = result.mask(prefix.isin(SALES_PREFIXES), VERKAUF)
    return result.mask(series.isna(), OHNE_BELEG)


def clean_order_lines(raw: pd.DataFrame) -> pd.DataFrame:
    """Validiert Positionsdaten und erzeugt einen nachvollziehbaren Arbeitsdatensatz."""
    missing = set(REQUIRED_COLUMNS).difference(raw.columns)
    if missing:
        raise DataValidationError(f"Fehlende Pflichtspalten: {', '.join(sorted(missing))}")

    lines = raw.loc[:, list(REQUIRED_COLUMNS)].rename(columns=REQUIRED_COLUMNS).copy()
    lines.insert(0, "source_row", raw.index.to_series().add(2).to_numpy())

    for column in ("kundennummer", "artikelnummer", "belegnummer"):
        lines[column] = lines[column].map(_identifier).astype("string")
    lines["artikelbezeichnung"] = lines["artikelbezeichnung"].astype("string").str.strip()
    lines["datum"] = pd.to_datetime(lines["datum"], errors="coerce")
    lines["buchungsmenge"] = _as_number(lines["buchungsmenge"])
    lines["netto_preis"] = _as_number(lines["netto_preis"])

    identity_columns = ["kundennummer", "artikelnummer", "datum"]
    invalid = lines[lines[identity_columns].isna().any(axis=1)]
    if not invalid.empty:
        preview = ", ".join(map(str, invalid["source_row"].head(10)))
        raise DataValidationError(f"Fehlende Kunden-, Artikel- oder Datumswerte in Excel-Zeilen: {preview}")

    # Fehlende Belegnummern, Mengen oder Preise werden nicht stillschweigend
    # gelöscht. Sie bleiben für die Qualitätsprüfung erhalten, sind aber nur
    # dort auswertbar, wo die jeweils nötigen Werte vorhanden sind.
    lines["has_belegnummer"] = lines["belegnummer"].notna()
    lines["has_buchungsmenge"] = lines["buchungsmenge"].notna()
    lines["has_netto_preis"] = lines["netto_preis"].notna()
    lines["belegart"] = classify_documents(lines["belegnummer"])
    lines["produktgruppe"] = (
        lines["artikelnummer"]
        .astype("string")
        .map(article_to_product_group(_RULES))
        .astype("string")
    )
    # Einzelne Artikelnummern werden im Quellsystem als Sammelnummer genutzt und
    # tragen neben Eiern auch Verpackung, Fracht oder Anlagegüter. Für solche
    # Gruppen verlangt die Konfiguration zusätzlich ein Bezeichnungsmuster,
    # damit artfremde Positionen nicht mit 360 Eiern je Einheit hochgerechnet
    # werden. Alle übrigen Gruppen entscheiden allein über die Artikelnummer.
    lines["artfremde_position"] = False
    for group, pattern in _RULES["product_group_description_filters"].items():
        in_group = lines["produktgruppe"].eq(group)
        matches = lines["artikelbezeichnung"].fillna("").str.contains(
            pattern,
            regex=True,
        )
        lines.loc[in_group & ~matches, "artfremde_position"] = True
    lines["ausgeschlossener_kunde"] = lines["kundennummer"].isin(EXCLUDED_CUSTOMERS)
    lines["is_invoice_eligible"] = (
        lines["belegart"].eq(VERKAUF) & ~lines["ausgeschlossener_kunde"]
    )
    # Für die Prognose zählt allein die Buchungsmenge. Ein fehlender Preis
    # macht eine Position nicht unbrauchbar, er kostet nur den Umsatzwert.
    lines["is_forecast_eligible"] = (
        lines["belegart"].eq(VERKAUF)
        & lines["produktgruppe"].notna()
        & ~lines["artfremde_position"]
        & ~lines["ausgeschlossener_kunde"]
        & lines["has_buchungsmenge"]
    )

    return lines.sort_values(["kundennummer", "datum", "belegnummer", "source_row"]).reset_index(drop=True)


def build_invoice_history(order_lines: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregiert Verkaufspositionen zu Rechnungen und Kundenjahren.

    Berücksichtigt werden nur Belege mit einem Verkaufspräfix. Da einzelne
    Belegnummern bei einem Kunden an verschiedenen Tagen erneut vorkommen
    können, gehört das Datum zwingend zum Rechnungsschlüssel.
    """
    invoice_lines = order_lines.loc[order_lines["is_invoice_eligible"]].copy()
    invoices = (
        invoice_lines.groupby(["kundennummer", "belegnummer", "datum"], as_index=False, dropna=False)
        .agg(
            positionsanzahl=("source_row", "size"),
            artikelanzahl=("artikelnummer", "nunique"),
            fehlende_mengenpositionen=("has_buchungsmenge", lambda values: int((~values).sum())),
            fehlende_preispositionen=("has_netto_preis", lambda values: int((~values).sum())),
            rechnungsmenge=("buchungsmenge", lambda values: values.sum(min_count=1)),
            rechnungswert_netto=("netto_preis", lambda values: values.sum(min_count=1)),
        )
        .sort_values(["kundennummer", "datum", "belegnummer"])
        .reset_index(drop=True)
    )
    invoices.loc[invoices["fehlende_mengenpositionen"] > 0, "rechnungsmenge"] = pd.NA
    invoices.loc[invoices["fehlende_preispositionen"] > 0, "rechnungswert_netto"] = pd.NA
    invoices["jahr"] = invoices["datum"].dt.year

    customer_year = (
        invoices.groupby(["kundennummer", "jahr"], as_index=False)
        .agg(
            rechnungsanzahl=("belegnummer", "size"),
            rechnungen_mit_fehlender_menge=("fehlende_mengenpositionen", lambda values: int((values > 0).sum())),
            rechnungen_mit_fehlendem_preis=("fehlende_preispositionen", lambda values: int((values > 0).sum())),
            jahresmenge=("rechnungsmenge", lambda values: values.sum(min_count=1)),
            jahresumsatz_netto=("rechnungswert_netto", lambda values: values.sum(min_count=1)),
        )
        .sort_values(["kundennummer", "jahr"])
        .reset_index(drop=True)
    )
    return invoices, customer_year


def easter_sunday(year: int) -> pd.Timestamp:
    """Berechnet den Ostersonntag im gregorianischen Kalender."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    ell = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ell) // 451
    month = (h + ell - 7 * m + 114) // 31
    day = (h + ell - 7 * m + 114) % 31 + 1
    return pd.Timestamp(year=year, month=month, day=day)


def add_easter_season_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Ordnet Verkäufe der Saison vom 1. September bis Ostersonntag zu.

    Die Saison wird nach den beiden beteiligten Kalenderjahren benannt:
    ``2024/25`` läuft vom 01.09.2024 bis einschließlich Ostersonntag 2025.
    Verkäufe nach Ostern bis 31. August bleiben im Datensatz, erhalten aber
    keine Saisonzuordnung und werden als ``ausserhalb_saison`` markiert.
    """
    result = data.copy()
    dates = pd.to_datetime(result["datum"], errors="raise")
    candidate_easter_year = (
        dates.dt.year + dates.dt.month.ge(SEASON_START_MONTH).astype(int)
    )
    # ``map`` liefert bei einer leeren Tabelle eine Serie ohne Datumstyp. Ohne
    # die ausdrückliche Umwandlung schlagen die folgenden Datumsdifferenzen fehl.
    season_starts = pd.to_datetime(
        candidate_easter_year.map(
            lambda year: pd.Timestamp(
                year=int(year) - 1,
                month=SEASON_START_MONTH,
                day=SEASON_START_DAY,
            )
        )
    )
    easter_dates = pd.to_datetime(
        candidate_easter_year.map(lambda year: easter_sunday(int(year)))
    )
    is_in_season = dates.ge(season_starts) & dates.le(easter_dates)

    season_labels = candidate_easter_year.map(
        lambda year: f"{int(year) - 1}/{int(year) % 100:02d}"
    ).astype("string")
    result["saison"] = season_labels.where(is_in_season, pd.NA)
    result["osterjahr"] = candidate_easter_year.where(is_in_season).astype("Int64")
    result["saisonstart"] = season_starts.where(is_in_season)
    result["osterdatum"] = easter_dates.where(is_in_season)
    result["tage_bis_ostern"] = (
        (easter_dates - dates).dt.days.where(is_in_season).astype("Int64")
    )
    result["wochen_bis_ostern"] = (
        result["tage_bis_ostern"].floordiv(7).astype("Int64")
    )
    result["saisonwoche"] = (
        (dates - season_starts)
        .dt.days.floordiv(7)
        .add(1)
        .where(is_in_season)
        .astype("Int64")
    )
    # Gründonnerstag ist der letzte Verkaufstag und damit der operative
    # Zieltermin. Die Saison endet weiterhin am Ostersonntag, damit die
    # wenigen Buchungen an Karfreitag und Karsamstag nicht verloren gehen.
    gruendonnerstag = easter_dates - pd.Timedelta(days=LAST_SELLING_DAY_OFFSET)
    result["gruendonnerstag"] = gruendonnerstag.where(is_in_season)
    result["tage_bis_gruendonnerstag"] = (
        (gruendonnerstag - dates).dt.days.where(is_in_season).astype("Int64")
    )
    result["nach_letztem_verkaufstag"] = is_in_season & dates.gt(gruendonnerstag)
    result["ist_saison"] = is_in_season
    result["ausserhalb_saison"] = ~is_in_season
    return result


def build_egg_sales(order_lines: pd.DataFrame) -> pd.DataFrame:
    """Erzeugt sichere, stornobereinigte Eierverkäufe je Produktgruppe.

    Die Zuordnung zu einer Produktgruppe erfolgt allein über die Artikelnummer.
    Die Artikelbezeichnung bleibt zur Nachvollziehbarkeit erhalten, hat aber
    keinen Einfluss mehr auf die Klassifizierung. Als Verkauf zählen nur Belege
    mit einem Verkaufspräfix; präfixlose Einkäufe, interne Buchungen und Zeilen
    ohne Belegnummer bleiben außen vor.

    Positionen werden je Kunde, Beleg, Datum und Artikel saldiert. Damit heben
    sich die typischen Lohnfärben-Paare aus negativer und positiver Buchung
    unabhängig von abweichenden Bezeichnungen sauber auf. Ausgegeben werden nur
    Gruppen mit vollständiger Menge und positiver Nettomenge.
    """
    lines = order_lines.copy()
    candidates = lines.loc[lines["is_forecast_eligible"]].copy()
    candidates["verkaufseinheiten"] = candidates["buchungsmenge"].clip(lower=0)
    candidates["stornoeinheiten"] = -candidates["buchungsmenge"].clip(upper=0)
    candidates["storno_position"] = candidates["buchungsmenge"].lt(0)

    # Die Quelldatei führt den Nettopreis bei negativen Mengen häufig positiv.
    # Für den stornobereinigten Umsatz wird das Vorzeichen daher aus der Menge
    # übernommen; der Betrag des ausgewiesenen Preises bleibt unverändert.
    quantity_sign = (
        candidates["buchungsmenge"].gt(0).astype(int)
        - candidates["buchungsmenge"].lt(0).astype(int)
    )
    candidates["umsatz_netto_signiert"] = candidates["netto_preis"].abs() * quantity_sign

    keys = [
        "kundennummer",
        "belegnummer",
        "datum",
        "artikelnummer",
        "produktgruppe",
    ]
    egg_sales = (
        candidates.groupby(keys, as_index=False, dropna=False)
        .agg(
            positionsanzahl=("source_row", "size"),
            erste_quellzeile=("source_row", "min"),
            letzte_quellzeile=("source_row", "max"),
            fehlende_mengenpositionen=(
                "has_buchungsmenge",
                lambda values: int((~values).sum()),
            ),
            fehlende_preispositionen=(
                "has_netto_preis",
                lambda values: int((~values).sum()),
            ),
            storno_positionen=("storno_position", "sum"),
            verkaufseinheiten_brutto=(
                "verkaufseinheiten",
                lambda values: values.sum(min_count=1),
            ),
            stornoeinheiten=(
                "stornoeinheiten",
                lambda values: values.sum(min_count=1),
            ),
            einheiten_netto=("buchungsmenge", lambda values: values.sum(min_count=1)),
            umsatz_netto=(
                "umsatz_netto_signiert",
                lambda values: values.sum(min_count=1),
            ),
        )
        .reset_index(drop=True)
    )

    # Der Umsatz bleibt unbestimmt, wenn eine Preisposition fehlt. Die Menge
    # ist davon unberührt und bleibt für die Prognose verwendbar.
    egg_sales.loc[egg_sales["fehlende_preispositionen"] > 0, "umsatz_netto"] = pd.NA
    egg_sales = egg_sales.loc[
        (egg_sales["fehlende_mengenpositionen"] == 0)
        & (egg_sales["einheiten_netto"] > 0)
    ].copy()
    egg_sales["jahr"] = egg_sales["datum"].dt.year
    per_article = {
        str(article): int(value)
        for article, value in _RULES[
            "eggs_per_unit_by_article_number"
        ].items()
    }
    egg_sales["eier_pro_einheit"] = (
        egg_sales["artikelnummer"]
        .astype("string")
        .map(per_article)
        .fillna(EGGS_PER_UNIT)
        .astype("Int64")
    )
    # Teilmengen werden in den Quelldaten teilweise gerundet gespeichert
    # (z. B. 0,666 statt exakt 2/3). Eine physische Eieranzahl ist ganzzahlig.
    egg_sales["anzahl_eier"] = (
        egg_sales["einheiten_netto"]
        .mul(egg_sales["eier_pro_einheit"])
        .round()
        .astype("Int64")
    )
    egg_sales["enthaelt_storno"] = egg_sales["storno_positionen"] > 0
    egg_sales = add_easter_season_columns(egg_sales)

    columns = [
        "kundennummer",
        "belegnummer",
        "datum",
        "jahr",
        "saison",
        "osterjahr",
        "saisonstart",
        "osterdatum",
        "tage_bis_ostern",
        "wochen_bis_ostern",
        "gruendonnerstag",
        "tage_bis_gruendonnerstag",
        "nach_letztem_verkaufstag",
        "saisonwoche",
        "ist_saison",
        "ausserhalb_saison",
        "artikelnummer",
        "produktgruppe",
        "positionsanzahl",
        "erste_quellzeile",
        "letzte_quellzeile",
        "storno_positionen",
        "enthaelt_storno",
        "verkaufseinheiten_brutto",
        "stornoeinheiten",
        "einheiten_netto",
        "eier_pro_einheit",
        "anzahl_eier",
        "umsatz_netto",
    ]
    return (
        egg_sales.loc[:, columns]
        .sort_values(["kundennummer", "datum", "belegnummer", "artikelnummer"])
        .reset_index(drop=True)
    )


def data_quality_summary(order_lines: pd.DataFrame) -> dict[str, int]:
    """Liefert Kennzahlen, ohne problematische Zeilen zu verwerfen."""
    summary = {
        "positions_total": len(order_lines),
        "positions_without_belegnummer": int((~order_lines["has_belegnummer"]).sum()),
        "positions_without_buchungsmenge": int((~order_lines["has_buchungsmenge"]).sum()),
        "positions_without_netto_preis": int((~order_lines["has_netto_preis"]).sum()),
        "positions_forecast_eligible": int(order_lines["is_forecast_eligible"].sum()),
        "positions_invoice_eligible": int(order_lines["is_invoice_eligible"].sum()),
    }
    for belegart, count in order_lines["belegart"].value_counts().items():
        summary[f"positions_belegart_{belegart}"] = int(count)
    in_groups = order_lines["produktgruppe"].notna()
    summary["positions_in_produktgruppen"] = int(in_groups.sum())
    for group, count in order_lines.loc[in_groups, "produktgruppe"].value_counts().items():
        summary[f"positions_produktgruppe_{group}"] = int(count)
    excluded = order_lines["ausgeschlossener_kunde"]
    summary["positions_ausgeschlossene_kunden"] = int(excluded.sum())
    summary["positions_ausgeschlossene_kunden_in_produktgruppen"] = int(
        (excluded & in_groups).sum()
    )
    summary["positions_ausgeschlossene_kunden_als_verkauf"] = int(
        (excluded & in_groups & order_lines["belegart"].eq(VERKAUF)).sum()
    )
    artfremd = order_lines["artfremde_position"] & order_lines["belegart"].eq(VERKAUF)
    summary["positions_artfremd_ausgeschlossen"] = int(artfremd.sum())
    summary["einheiten_artfremd_ausgeschlossen"] = int(
        round(float(order_lines.loc[artfremd, "buchungsmenge"].sum()))
    )
    return summary


def prepare_datasets(input_path: str | Path, sheet_name: str = "History") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Liest die Excel-Rohdatei und erzeugt Positions-, Rechnungs- und Jahresdaten."""
    raw = pd.read_excel(input_path, sheet_name=sheet_name)
    order_lines = clean_order_lines(raw)
    invoices, customer_year = build_invoice_history(order_lines)
    return order_lines, invoices, customer_year


def save_datasets(input_path: str | Path, output_dir: str | Path, sheet_name: str = "History") -> None:
    """Speichert lokale Analyseartefakte als Parquet, ohne die Rohdatei anzutasten."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    order_lines, invoices, customer_year = prepare_datasets(input_path, sheet_name)
    egg_sales = build_egg_sales(order_lines)
    order_lines.to_parquet(output / "order_lines.parquet", index=False)
    invoices.to_parquet(output / "invoices.parquet", index=False)
    customer_year.to_parquet(output / "customer_year.parquet", index=False)
    egg_sales.to_parquet(output / "egg_sales.parquet", index=False)
    pd.Series(data_quality_summary(order_lines)).to_json(output / "data_quality_summary.json", indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bereitet Bestellpositionsdaten lokal auf.")
    parser.add_argument("input_path", help="Pfad zur Excel-Rohdatei")
    parser.add_argument("--sheet", default="History", help="Name des Quellblatts")
    parser.add_argument("--output-dir", default="data/processed", help="Lokaler Ausgabeordner")
    args = parser.parse_args()
    save_datasets(args.input_path, args.output_dir, args.sheet)


if __name__ == "__main__":
    main()
