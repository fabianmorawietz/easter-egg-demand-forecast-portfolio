"""Erzeugt eine eigenständige Dashboard-Datei für den Auftraggeber.

Die Datei ist eine einzelne HTML-Seite ohne Server, Installation oder
Internetzugriff. Sie zeigt den Stand zum Erstellungstag und wird nach einem
neuen Export aus den Pipeline-Ergebnissen neu erzeugt. Sie enthält
Kundennummern und bleibt deshalb außerhalb der Versionierung.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.business_rules import load_business_rules
from src.customer_dashboard import (
    available_product_groups,
    customer_replay,
    customer_season_history,
    customer_snapshot,
    future_four_week_windows,
    load_dashboard_data,
)
from src.feature_engineering import season_sort_key
from src.model_catalog import QUANTITY_MODEL_INFO, explanation, label


DEFAULT_OUTPUT = "reports/kundenversion/Eierprognose_Dashboard.html"
TEMPLATE_PATH = Path(__file__).with_name("client_dashboard_template.html")
GROUP_ORDER = ["bunte_eier_34_20", "bunte_eier_44", "lohnfaerben"]
SWITCH_GROUP = "bunte_eier_44"
SWITCH_PARTNER = "lohnfaerben"
SWITCH_MIN_SEASONS = 4
SWITCH_MIN_EGGS = 20_000
SWITCH_MIN_SMOOTHING = 0.25
SWITCH_MIN_COUNTER_MOVES = 4
SWITCH_MIN_MOVE_EGGS = 5_000
ONE_OFF_MIN_SEASON_SHARE = 0.9
ONE_OFF_MIN_EGGS = 100_000
TOTALS_FIRST_SEASON = "2016/17"


def _number(value: object) -> float | None:
    """Macht Werte JSON-tauglich; fehlende Werte werden zu ``None``."""
    if value is None or pd.isna(value):
        return None
    return float(value)


def verdict(evaluation: dict) -> str:
    """Einschätzung einer Produktgruppe wie im Modellvergleich."""
    quantity = evaluation["menge"]
    if quantity["nicht_belastbar"]:
        return "nicht belastbar"
    return "brauchbar" if quantity["wape_erwartet"] <= 0.35 else "grobe Orientierung"


def group_totals(egg_sales: pd.DataFrame, group: str) -> pd.Series:
    """Saisonmenge aller Kunden einer Produktgruppe."""
    rows = egg_sales.loc[egg_sales["ist_saison"] & egg_sales["produktgruppe"].eq(group)]
    totals = rows.groupby("saison")["anzahl_eier"].sum().astype(float)
    return totals.loc[sorted(totals.index, key=season_sort_key)]


def previous_season_error(totals: pd.Series) -> dict[str, float | None]:
    """Abweichung der einfachen Schätzung „wie letzte Saison“ im Rücktest."""
    seasons = list(totals.index)
    pairs = [
        (totals.iloc[position], totals.iloc[position - 1])
        for position, season in enumerate(seasons)
        if position > 0
        and season_sort_key(season) >= season_sort_key(TOTALS_FIRST_SEASON)
    ]
    if not pairs:
        return {"mittel": None, "maximal": None}
    actual = np.array([pair[0] for pair in pairs])
    previous = np.array([pair[1] for pair in pairs])
    errors = np.abs(previous - actual)
    return {
        "mittel": float(errors.sum() / actual.sum()),
        "maximal": float((errors / actual).max()),
    }


def _season_sales(egg_sales: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    """Saisonverkäufe der Gruppen ab der ersten Saison mit allen Artikeln."""
    rows = egg_sales.loc[egg_sales["ist_saison"] & egg_sales["produktgruppe"].isin(groups)]
    first = season_sort_key(TOTALS_FIRST_SEASON)
    return rows.loc[rows["saison"].map(season_sort_key) >= first]


def switching_customers(
    egg_sales: pd.DataFrame,
    group: str = SWITCH_GROUP,
    partner: str = SWITCH_PARTNER,
) -> pd.DataFrame:
    """Findet Kunden, die zwischen einer Eiergruppe und dem Lohnfärben wechseln.

    Ein Wechselkunde kauft beides, seine Mengen schwanken zusammen betrachtet
    deutlich weniger, und mehrfach verschob sich spürbare Menge gegenläufig
    zwischen beiden Teilen. Ein einmaliger Wechsel genügt nicht: Dort sagt die
    letzte Saison bereits, was zu erwarten ist.
    """
    sales = _season_sales(egg_sales, [group, partner])
    seasons = sorted(sales["saison"].unique(), key=season_sort_key)
    wide = sales.pivot_table(
        index="kundennummer",
        columns=["produktgruppe", "saison"],
        values="anzahl_eier",
        aggfunc="sum",
    ).astype(float).fillna(0.0)

    def series(name: str) -> pd.DataFrame:
        if name not in wide.columns.get_level_values(0):
            return pd.DataFrame(0.0, index=wide.index, columns=seasons)
        return wide[name].reindex(columns=seasons, fill_value=0.0)

    own, other = series(group), series(partner)
    rows = []
    for customer in wide.index:
        combined = own.loc[customer] + other.loc[customer]
        active = np.flatnonzero(combined.to_numpy() > 0)
        if active.size == 0:
            continue
        span = seasons[active[0]:active[-1] + 1]
        own_total = own.loc[customer].sum()
        if (
            len(span) < SWITCH_MIN_SEASONS
            or own_total < SWITCH_MIN_EGGS
            or other.loc[customer].sum() <= 0
        ):
            continue
        own_values = own.loc[customer, span]
        combined_values = combined.loc[span]
        if own_values.mean() <= 0 or combined_values.mean() <= 0:
            continue
        smoothing = (
            own_values.std(ddof=1) / own_values.mean()
            - combined_values.std(ddof=1) / combined_values.mean()
        )
        if smoothing < SWITCH_MIN_SMOOTHING:
            continue
        own_moves = own.loc[customer].diff().iloc[1:]
        other_moves = other.loc[customer].diff().iloc[1:]
        counter_moves = (
            (own_moves * other_moves < 0)
            & (own_moves.abs() >= SWITCH_MIN_MOVE_EGGS)
            & (other_moves.abs() >= SWITCH_MIN_MOVE_EGGS)
        ).sum()
        if counter_moves < SWITCH_MIN_COUNTER_MOVES:
            continue
        recent = seasons[-3:]
        rows.append(
            {
                "kunde": str(customer),
                "saisons": recent,
                "eigen": [float(own.at[customer, season]) for season in recent],
                "lohn": [float(other.at[customer, season]) for season in recent],
                "zusammen": float(combined.loc[recent].mean()),
                "gesamtmenge": float(own_total),
                "hoechstmenge": float(own.loc[customer].max()),
            }
        )
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    return result.sort_values("zusammen", ascending=False).reset_index(drop=True)


def fluctuation_shares(
    egg_sales: pd.DataFrame,
    switchers: pd.DataFrame,
    group: str = SWITCH_GROUP,
) -> dict[str, float]:
    """Zeigt, wer die Änderungen der Gruppe von Saison zu Saison verursacht.

    Mengenanteile sagen nicht, wie viel Unsicherheit eine Nachfrage beseitigt.
    Gemessen wird deshalb die Summe der Änderungen je Kunde. Als Einmalauftrag
    gilt ein großer Kunde, dessen Menge fast ganz in einer Saison liegt.
    """
    wide = _season_sales(egg_sales, [group]).pivot_table(
        index="kundennummer",
        columns="saison",
        values="anzahl_eier",
        aggfunc="sum",
    ).astype(float).fillna(0.0)
    wide = wide[sorted(wide.columns, key=season_sort_key)]
    wide.index = wide.index.astype(str)
    changes = wide.diff(axis=1).iloc[:, 1:].abs().sum(axis=1)
    totals = wide.sum(axis=1)
    one_off = (wide.max(axis=1) / totals >= ONE_OFF_MIN_SEASON_SHARE) & (totals >= ONE_OFF_MIN_EGGS)
    listed = switchers["kunde"].astype(str).tolist()
    largest, others = listed[:1], listed[1:]
    return {
        "einmalig": float(changes[one_off].sum() / changes.sum()),
        "groesster_wechsler": float(changes.reindex(largest).sum() / changes.sum()),
        "weitere_wechsler": float(changes.reindex(others).sum() / changes.sum()),
    }


def _customer_payload(data, row: pd.Series, as_of: pd.Timestamp) -> dict:
    customer = str(row["kundennummer"])
    snapshot = customer_snapshot(data, customer, as_of)
    windows = future_four_week_windows(data, snapshot)
    history = customer_season_history(data, customer, snapshot.season, limit=8)
    replay = customer_replay(data, customer)
    return {
        "nummer": customer,
        "rang": int(row["rang"]),
        "typ": snapshot.customer_segment,
        "stufe": snapshot.stage,
        "vorab": snapshot.prior_forecast,
        "schaetzung": snapshot.estimated_total,
        "unten": snapshot.lower_total,
        "oben": snapshot.upper_total,
        "bestellt": snapshot.observed_eggs,
        "rest": snapshot.estimated_remaining,
        "qualitaet": snapshot.quality,
        "fehler": _number(snapshot.historical_wape),
        "testsaisons": snapshot.test_seasons,
        "historie": [
            {"saison": str(item.saison), "eier": float(item.eier)}
            for item in history.itertuples(index=False)
        ],
        "fenster": [
            {
                "von": item.zeitfenster_von.date().isoformat(),
                "bis": item.zeitfenster_bis.date().isoformat(),
                "eier": float(item.erwartete_eier),
                "bestellt_in": int(item.saisons_mit_bestellung),
                "von_saisons": int(item.saisons_betrachtet),
            }
            for item in windows.itertuples(index=False)
        ],
        "rueckblick": [
            {
                "saison": str(season),
                "ist": float(rows["actual_eier"].iat[0]),
                "punkte": [
                    {"woche": int(point.wochen_bis_ostern), "wert": float(point.gesamt_gewaehlt)}
                    for point in rows.sort_values(
                        "wochen_bis_ostern", ascending=False
                    ).itertuples(index=False)
                ],
            }
            for season, rows in replay.groupby("target_saison", sort=True)
        ],
    }


def build_payload(
    processed_dir: str | Path = "data/processed",
    as_of: pd.Timestamp | None = None,
) -> dict:
    """Stellt alle Inhalte der Kundenversion zusammen."""
    directory = Path(processed_dir)
    as_of = pd.Timestamp(as_of if as_of is not None else pd.Timestamp.today()).normalize()
    rules = load_business_rules()
    available = available_product_groups(directory)
    groups = [group for group in GROUP_ORDER if group in available]

    payload_groups = []
    egg_sales = None
    for group in groups:
        data = load_dashboard_data(directory, group)
        egg_sales = data.egg_sales
        evaluation = data.evaluation
        totals = group_totals(egg_sales, group)
        quantity_model = str(evaluation["menge"]["modell"])
        forecast = data.forecast.sort_values("rang")
        payload_groups.append(
            {
                "id": group,
                "name": rules["product_group_labels"].get(group, group),
                "artikel": [str(item) for item in rules["product_groups"][group]],
                "beschaffung": group in rules["purchase_relevant_product_groups"],
                "einschaetzung": verdict(evaluation),
                "nicht_belastbar": data.not_reliable,
                "fehler_je_kunde": evaluation["menge"]["wape_erwartet"],
                "fehler_summe": evaluation["menge"]["wape_summe_topk"],
                "fehler_zeitpunkt": evaluation["zeitpunkt"]["wape_erwartet"],
                "fehler_gesamtmenge": previous_season_error(totals),
                "verfahren": label(QUANTITY_MODEL_INFO, quantity_model),
                "verfahren_text": explanation(QUANTITY_MODEL_INFO, quantity_model),
                "summe": evaluation["prognose"],
                "gesamtmengen": [
                    {"saison": str(season), "eier": float(value)}
                    for season, value in totals.tail(10).items()
                ],
                "kunden": [
                    _customer_payload(data, row, as_of)
                    for _, row in forecast.iterrows()
                ],
            }
        )

    purchase_path = directory / "purchase_decision_snapshot.parquet"
    purchase = []
    if purchase_path.exists():
        for row in pd.read_parquet(purchase_path).itertuples(index=False):
            purchase.append(
                {
                    "gruppe": rules["product_group_labels"].get(row.produktgruppe, row.produktgruppe),
                    "stichtag": pd.Timestamp(row.stichtag).date().isoformat(),
                    "faerbbar_ab": pd.Timestamp(row.faerbbar_ab).date().isoformat(),
                    "letzter_verkaufstag": pd.Timestamp(row.letzter_verkaufstag).date().isoformat(),
                    "rest": _number(row.prognose_restmenge),
                    "bestand_bekannt": bool(row.eier_bis_stichtag > 0),
                }
            )

    switchers = switching_customers(egg_sales) if egg_sales is not None else pd.DataFrame()
    switch_share = None
    if egg_sales is not None and not switchers.empty:
        switch_share = fluctuation_shares(egg_sales, switchers)

    dates = pd.to_datetime(egg_sales["datum"]) if egg_sales is not None else pd.Series(dtype="datetime64[ns]")
    return {
        "erstellt": as_of.date().isoformat(),
        "datenstand": dates.max().date().isoformat() if not dates.empty else None,
        "k": int(rules["key_customer_count"]),
        "gruppen": payload_groups,
        "einkauf": purchase,
        "wechselkunden": json.loads(switchers.to_json(orient="records")) if not switchers.empty else [],
        "wechsel_anteil": switch_share,
    }


def render_html(payload: dict, template: str | None = None) -> str:
    """Setzt die Daten in die Seite ein, ohne das Skript-Tag aufbrechen zu können."""
    template = template if template is not None else TEMPLATE_PATH.read_text(encoding="utf-8")
    data = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    return template.replace("__DATA__", data)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Erzeugt die eigenständige Dashboard-Datei für den Auftraggeber."
    )
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--stichtag", help="Stichtag im Format JJJJ-MM-TT; Standard: heute.")
    args = parser.parse_args()
    payload = build_payload(args.processed_dir, args.stichtag)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_html(payload), encoding="utf-8")
    print(f"{output} ({output.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
