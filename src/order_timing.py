"""Wann bestellt ein Kunde? Bestellkurven über die Wochen bis Ostern.

Eine Bestellkurve verteilt die Saisonmenge eines Kunden auf die Wochen vor
Ostern: Woche 0 ist die Osterwoche, Woche 8 die achte Woche davor. Getestet
wird, welche Kurve die tatsächlichen Bestellzeitpunkte am besten trifft.

Alle Kurven entstehen ausschließlich aus den drei Saisons vor der Zielsaison.
Das Modul kommt ohne scikit-learn aus, damit das Dashboard dieselben Kurven
verwenden kann.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.business_rules import load_business_rules
from src.feature_engineering import season_sort_key
from src.model_selection import wape
from src.preprocessing import easter_sunday


HISTORY_LENGTH = 3
SELECTION_RESOLUTION_WEEKS = 4

# Von einfach nach individuell sortiert: Bei praktisch gleicher Trefferquote
# gewinnt die weiter vorn stehende Kurve.
SHAPE_MODELS = [
    "allgemeine_kurve",
    "kundenkurve_stark_geglaettet",
    "kundenkurve_geglaettet",
    "kundenkurve_ungeglaettet",
    "kundenkurve_letzte_saison",
    "kundenkurve_kalender",
    "je_kunde_gewaehlt",
]
DEFAULT_SHAPE_MODEL = "kundenkurve_geglaettet"

# Wie stark die eigene Kurve eines Kunden zählt: Gewicht = Saisons /
# (Saisons + Glättung). Eine größere Glättung zieht die Kundenkurve stärker zur
# allgemeinen Kurve hin.
SHRINKAGE = {
    "kundenkurve_stark_geglaettet": 6.0,
    "kundenkurve_geglaettet": 2.0,
    "kundenkurve_ungeglaettet": 0.0,
    # Eine einzige Saison zählt halb, die andere Hälfte kommt von der
    # allgemeinen Kurve der drei Vorsaisons.
    "kundenkurve_letzte_saison": 1.0,
    "kundenkurve_kalender": 2.0,
}


def season_bounds(season: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    rules = load_business_rules()
    easter_year = season_sort_key(season)
    start = pd.Timestamp(
        year=easter_year - 1,
        month=int(rules["season_start_month"]),
        day=int(rules["season_start_day"]),
    )
    return start, easter_sunday(easter_year)


def season_max_week(season: str) -> int:
    start, easter = season_bounds(season)
    return int((easter - start).days // 7)


def season_week_panel(
    egg_sales: pd.DataFrame,
    produktgruppe: str,
) -> pd.DataFrame:
    """Eiermengen je Kunde, Saison und Kalenderwoche seit Saisonbeginn."""
    sales = egg_sales.loc[
        egg_sales["ist_saison"]
        & egg_sales["saison"].notna()
        & egg_sales["produktgruppe"].eq(produktgruppe)
    ]
    return (
        sales.groupby(["kundennummer", "saison", "saisonwoche"], as_index=False)[
            "anzahl_eier"
        ]
        .sum()
        .rename(columns={"anzahl_eier": "eier"})
        .astype({"kundennummer": "string", "saisonwoche": int})
    )


def _normalize(curve: pd.Series) -> pd.Series:
    total = float(curve.sum())
    return curve / total if total > 0 else curve


def _curves(
    weekly: pd.DataFrame,
    axis: str,
    customer: str,
    seasons: list[str],
    peers: pd.Index,
    shrinkage: float,
) -> tuple[pd.Series, pd.Series]:
    """Allgemeine Kurve der Vergleichskunden und geglättete Kundenkurve."""
    relevant = weekly.loc[weekly["saison"].isin(seasons)]
    peer_rows = relevant.loc[relevant["kundennummer"].isin(peers)]
    general = peer_rows.groupby(axis)["eier"].sum()
    if general.sum() <= 0:
        general = relevant.groupby(axis)["eier"].sum()
    general = _normalize(general)

    own_rows = relevant.loc[relevant["kundennummer"].eq(customer)]
    own = own_rows.groupby(axis)["eier"].sum()
    if own.sum() <= 0:
        return general, general
    own = _normalize(own)
    index = general.index.union(own.index)
    general = general.reindex(index, fill_value=0.0)
    own = own.reindex(index, fill_value=0.0)
    active_seasons = own_rows.loc[own_rows["eier"] > 0, "saison"].nunique()
    weight = active_seasons / (active_seasons + shrinkage) if shrinkage else 1.0
    return general, _normalize(weight * own + (1 - weight) * general)


def calendar_to_easter_weeks(curve: pd.Series, season: str) -> pd.Series:
    """Überträgt eine Kurve nach Kalenderwochen auf die Wochen bis Ostern.

    Jede Kalenderwoche wird gleichmäßig auf ihre Tage verteilt; jeder Tag fällt
    in genau eine Woche vor Ostern der Zielsaison. Wochen nach Ostern entfallen.
    """
    start, easter = season_bounds(season)
    days = pd.date_range(start, easter, freq="D")
    offsets = (days - start).days
    season_week = pd.Series(offsets // 7 + 1, index=days)
    weeks_to_easter = pd.Series((easter - days).days // 7, index=days)
    days_per_week = season_week.value_counts()
    per_day = (
        curve.reindex(season_week.to_numpy()).fillna(0.0).to_numpy()
        / days_per_week.reindex(season_week.to_numpy()).to_numpy()
    )
    result = pd.Series(per_day, index=weeks_to_easter.to_numpy()).groupby(level=0).sum()
    return _normalize(result)


def shape_profiles(
    customer: str,
    target_season: str,
    history_seasons: list[str],
    peers: pd.Index,
    easter_weekly: pd.DataFrame,
    calendar_weekly: pd.DataFrame,
) -> dict[str, pd.Series]:
    """Berechnet alle Kandidatenkurven eines Kunden für die Zielsaison.

    Ergebnis je Modell ist eine Kurve über die Wochen bis Ostern der
    Zielsaison, die sich zu eins summiert.
    """
    max_week = season_max_week(target_season)
    weeks = pd.RangeIndex(0, max_week + 1)
    within = easter_weekly.loc[easter_weekly["wochen_bis_ostern"].le(max_week)]

    profiles: dict[str, pd.Series] = {}
    general = None
    for model in (
        "kundenkurve_stark_geglaettet",
        "kundenkurve_geglaettet",
        "kundenkurve_ungeglaettet",
    ):
        general, own = _curves(
            within,
            "wochen_bis_ostern",
            customer,
            history_seasons,
            peers,
            SHRINKAGE[model],
        )
        profiles[model] = own
    profiles["allgemeine_kurve"] = general

    last_rows = within.loc[
        within["saison"].eq(history_seasons[-1])
        & within["kundennummer"].eq(customer)
    ]
    last_curve = last_rows.groupby("wochen_bis_ostern")["eier"].sum()
    if last_curve.sum() > 0:
        index = general.index.union(last_curve.index)
        weight = 1.0 / (1.0 + SHRINKAGE["kundenkurve_letzte_saison"])
        profiles["kundenkurve_letzte_saison"] = _normalize(
            weight * _normalize(last_curve).reindex(index, fill_value=0.0)
            + (1 - weight) * general.reindex(index, fill_value=0.0)
        )
    else:
        # Ohne Kauf in der letzten Saison gibt es keine eigene Kurve; dann gilt
        # die allgemeine Kurve der drei Vorsaisons.
        profiles["kundenkurve_letzte_saison"] = general

    calendar_general, calendar_own = _curves(
        calendar_weekly,
        "saisonwoche",
        customer,
        history_seasons,
        peers,
        SHRINKAGE["kundenkurve_kalender"],
    )
    profiles["kundenkurve_kalender"] = calendar_to_easter_weeks(
        calendar_own if calendar_own.sum() > 0 else calendar_general,
        target_season,
    )

    return {
        model: _normalize(curve.reindex(weeks, fill_value=0.0))
        for model, curve in profiles.items()
    }


def rolling_shape_backtest(
    customer_week: pd.DataFrame,
    calendar_week: pd.DataFrame,
    key_customers_by_season: dict[str, pd.DataFrame],
    history_length: int = HISTORY_LENGTH,
) -> pd.DataFrame:
    """Berechnet je Zielsaison, Kunde und Woche alle Kurvenanteile und Ist-Mengen.

    Die Kurven stützen sich nur auf die Saisons vor der Zielsaison. Kunden
    ohne Bestellung in der Zielsaison bleiben enthalten, damit sich daraus
    später auch der Gesamtfehler aus Menge und Zeitpunkt berechnen lässt.
    """
    customer_week = customer_week.assign(
        kundennummer=customer_week["kundennummer"].astype("string")
    )
    seasons = sorted(customer_week["saison"].unique(), key=season_sort_key)
    rows: list[pd.DataFrame] = []
    for target, selection in key_customers_by_season.items():
        if target not in seasons or selection.empty:
            continue
        position = seasons.index(target)
        history = seasons[max(0, position - history_length):position]
        if not history:
            continue
        peers = pd.Index(selection["kundennummer"].astype("string"))
        actual = customer_week.loc[
            customer_week["saison"].eq(target)
            & customer_week["kundennummer"].isin(peers)
        ]
        easter_history = customer_week.loc[customer_week["saison"].isin(history)]
        calendar_history = calendar_week.loc[calendar_week["saison"].isin(history)]
        for customer in peers:
            profiles = shape_profiles(
                customer,
                target,
                history,
                peers,
                easter_history,
                calendar_history,
            )
            frame = pd.DataFrame(
                {f"anteil_{model}": curve for model, curve in profiles.items()}
            )
            frame.index.name = "wochen_bis_ostern"
            frame = frame.reset_index()
            observed = (
                actual.loc[actual["kundennummer"].eq(customer)]
                .groupby("wochen_bis_ostern")["eier"]
                .sum()
            )
            frame["actual_eier"] = (
                frame["wochen_bis_ostern"].map(observed).fillna(0.0)
            )
            frame.insert(0, "kundennummer", customer)
            frame.insert(0, "target_saison", target)
            rows.append(frame)
    if not rows:
        return pd.DataFrame()
    detail = pd.concat(rows, ignore_index=True)
    detail["kundennummer"] = detail["kundennummer"].astype("string")
    return add_customer_choice(detail)


def _block_frame(
    detail: pd.DataFrame,
    columns: list[str],
    resolution: int,
) -> pd.DataFrame:
    return (
        detail.assign(zeitblock=detail["wochen_bis_ostern"] // resolution)
        .groupby(["target_saison", "kundennummer", "zeitblock"], as_index=False)[
            columns
        ]
        .sum()
    )


def shape_forecasts(
    detail: pd.DataFrame,
    totals: pd.Series | None = None,
    resolution: int = SELECTION_RESOLUTION_WEEKS,
    models: list[str] | None = None,
) -> pd.DataFrame:
    """Verteilt eine Saisonmenge mit jeder Kurve auf Zeitblöcke.

    Ohne ``totals`` wird die tatsächliche Saisonmenge verteilt. So misst der
    Fehler allein, ob die Zeitpunkte stimmen. Mit ``totals`` (je Saison und
    Kunde) misst er Menge und Zeitpunkt zusammen.
    """
    models = models or [
        column.removeprefix("anteil_")
        for column in detail.columns
        if column.startswith("anteil_")
    ]
    frame = detail.copy()
    key = ["target_saison", "kundennummer"]
    if totals is None:
        season_total = frame.groupby(key)["actual_eier"].transform("sum")
    else:
        lookup = totals.rename("saisonmenge").reset_index()
        lookup["kundennummer"] = lookup["kundennummer"].astype("string")
        season_total = (
            frame[key]
            .merge(lookup, on=key, how="left")["saisonmenge"]
            .fillna(0.0)
            .to_numpy(dtype=float)
        )
    for model in models:
        frame[f"forecast_{model}"] = frame[f"anteil_{model}"] * season_total
    return _block_frame(
        frame,
        ["actual_eier", *[f"forecast_{model}" for model in models]],
        resolution,
    )


def add_customer_choice(
    detail: pd.DataFrame,
    min_history: int = 2,
) -> pd.DataFrame:
    """Wählt je Kunde zwischen allgemeiner und geglätteter Kundenkurve.

    Maßgeblich ist allein, welche der beiden Kurven bei diesem Kunden in den
    früheren Testsaisons besser getroffen hat. Mit weniger als ``min_history``
    früheren Saisons bleibt es bei der geglätteten Kundenkurve.
    """
    options = ["allgemeine_kurve", "kundenkurve_geglaettet"]
    blocks = shape_forecasts(
        detail,
        resolution=SELECTION_RESOLUTION_WEEKS,
        models=options,
    )
    seasons = sorted(detail["target_saison"].unique(), key=season_sort_key)
    choice: dict[tuple[str, str], str] = {}
    for customer, customer_blocks in blocks.groupby("kundennummer"):
        for season in seasons:
            earlier = customer_blocks.loc[
                customer_blocks["target_saison"].map(season_sort_key)
                < season_sort_key(season)
            ]
            earlier = earlier.loc[
                earlier.groupby("target_saison")["actual_eier"].transform("sum") > 0
            ]
            if earlier["target_saison"].nunique() < min_history:
                chosen = DEFAULT_SHAPE_MODEL
            else:
                errors = {
                    option: wape(earlier["actual_eier"], earlier[f"forecast_{option}"])
                    for option in options
                }
                chosen = min(errors, key=errors.get)
            choice[(season, str(customer))] = chosen

    result = detail.copy()
    chosen_model = pd.Series(
        [
            choice.get((season, str(customer)), DEFAULT_SHAPE_MODEL)
            for season, customer in zip(result["target_saison"], result["kundennummer"])
        ],
        index=result.index,
    )
    result["anteil_je_kunde_gewaehlt"] = np.where(
        chosen_model.eq("allgemeine_kurve"),
        result["anteil_allgemeine_kurve"],
        result["anteil_kundenkurve_geglaettet"],
    )
    result["kurve_je_kunde"] = chosen_model
    return result


def shape_error_summary(
    detail: pd.DataFrame,
    totals: pd.Series | None = None,
    resolutions: tuple[int, ...] = (1, 2, 4),
) -> pd.DataFrame:
    """Fehler je Kurve und Auflösung. Nur Kunden mit Bestellung zählen beim
    reinen Zeitpunktfehler, sonst gäbe es nichts zu verteilen."""
    models = [model for model in SHAPE_MODELS if f"anteil_{model}" in detail]
    rows = []
    for resolution in resolutions:
        blocks = shape_forecasts(detail, totals, resolution, models)
        if totals is None:
            blocks = blocks.loc[
                blocks.groupby(["target_saison", "kundennummer"])[
                    "actual_eier"
                ].transform("sum")
                > 0
            ]
        for model in models:
            rows.append(
                {
                    "modell": model,
                    "aufloesung_wochen": resolution,
                    "wape": wape(blocks["actual_eier"], blocks[f"forecast_{model}"]),
                }
            )
    return pd.DataFrame(rows)


def _customer_choice_for_next_season(
    shape_detail: pd.DataFrame,
    customer: str,
    min_history: int = 2,
) -> str:
    """Kurvenwahl je Kunde für die kommende Saison aus allen Testsaisons."""
    options = ["allgemeine_kurve", "kundenkurve_geglaettet"]
    rows = shape_detail.loc[shape_detail["kundennummer"].astype(str).eq(str(customer))]
    if rows.empty:
        return DEFAULT_SHAPE_MODEL
    blocks = shape_forecasts(rows, resolution=SELECTION_RESOLUTION_WEEKS, models=options)
    blocks = blocks.loc[
        blocks.groupby("target_saison")["actual_eier"].transform("sum") > 0
    ]
    if blocks["target_saison"].nunique() < min_history:
        return DEFAULT_SHAPE_MODEL
    errors = {
        option: wape(blocks["actual_eier"], blocks[f"forecast_{option}"])
        for option in options
    }
    return min(errors, key=errors.get)


def forecast_profiles(
    customer_week: pd.DataFrame,
    calendar_week: pd.DataFrame,
    selection: pd.DataFrame,
    target_season: str,
    model: str,
    shape_detail: pd.DataFrame | None = None,
    history_length: int = HISTORY_LENGTH,
) -> pd.DataFrame:
    """Bestellkurven der ausgewählten Kunden für die kommende Saison."""
    customer_week = customer_week.assign(
        kundennummer=customer_week["kundennummer"].astype("string")
    )
    seasons = sorted(customer_week["saison"].unique(), key=season_sort_key)
    history = [
        season
        for season in seasons
        if season_sort_key(season) < season_sort_key(target_season)
    ][-history_length:]
    peers = pd.Index(selection["kundennummer"].astype("string"))
    easter_history = customer_week.loc[customer_week["saison"].isin(history)]
    calendar_history = calendar_week.loc[calendar_week["saison"].isin(history)]

    rows = []
    for customer in peers:
        profiles = shape_profiles(
            customer,
            target_season,
            history,
            peers,
            easter_history,
            calendar_history,
        )
        chosen = model
        if model == "je_kunde_gewaehlt":
            chosen = (
                _customer_choice_for_next_season(shape_detail, customer)
                if shape_detail is not None
                else DEFAULT_SHAPE_MODEL
            )
        curve = profiles[chosen]
        rows.append(
            pd.DataFrame(
                {
                    "kundennummer": customer,
                    "saison": target_season,
                    "wochen_bis_ostern": curve.index.astype(int),
                    "anteil_saisonmenge": curve.to_numpy(dtype=float),
                    "kurve": chosen,
                }
            )
        )
    if not rows:
        return pd.DataFrame(
            columns=["kundennummer", "saison", "wochen_bis_ostern", "anteil_saisonmenge", "kurve"]
        )
    result = pd.concat(rows, ignore_index=True)
    result["kundennummer"] = result["kundennummer"].astype("string")
    return result


def window_order_frequency(
    customer_week: pd.DataFrame,
    customers: pd.Index,
    target_season: str,
    history_length: int = HISTORY_LENGTH,
    resolution: int = SELECTION_RESOLUTION_WEEKS,
) -> pd.DataFrame:
    """Zählt, in wie vielen der letzten Saisons ein Kunde je Zeitfenster bestellt hat."""
    seasons = sorted(customer_week["saison"].unique(), key=season_sort_key)
    history = [
        season
        for season in seasons
        if season_sort_key(season) < season_sort_key(target_season)
    ][-history_length:]
    rows = customer_week.loc[
        customer_week["saison"].isin(history)
        & customer_week["kundennummer"].astype(str).isin(customers.astype(str))
        & customer_week["eier"].gt(0)
    ].assign(zeitblock=lambda frame: frame["wochen_bis_ostern"] // resolution)
    counts = (
        rows.groupby(["kundennummer", "zeitblock"])["saison"]
        .nunique()
        .rename("saisons_mit_bestellung")
        .reset_index()
    )
    counts["kundennummer"] = counts["kundennummer"].astype("string")
    counts["saisons_betrachtet"] = len(history)
    return counts
