"""Merkmale und Panels für kundenbezogene Eierprognosen."""

from __future__ import annotations

import numpy as np
import pandas as pd


def season_sort_key(season: str) -> int:
    """Liefert das Osterjahr einer Saisonbezeichnung wie ``2025/26``."""
    start_year = int(str(season).split("/")[0])
    return start_year + 1


def next_season(season: str) -> str:
    """Erhöht eine Saisonbezeichnung um ein Jahr."""
    easter_year = season_sort_key(season) + 1
    return f"{easter_year - 1}/{easter_year % 100:02d}"


def select_key_customers(
    customer_season: pd.DataFrame,
    season: str,
    top_n: int = 25,
) -> pd.Index:
    """Wählt Topkunden ausschließlich anhand einer bereits bekannten Saison."""
    selected = (
        customer_season.loc[
            (customer_season["saison"] == season)
            & customer_season["active"]
        ]
        .nlargest(top_n, "eier")
        ["kundennummer"]
    )
    return pd.Index(selected, dtype="string")


def _weighted_recent_mean(frame: pd.DataFrame, prefix: str) -> pd.Series:
    weights = (0.6, 0.3, 0.1)
    values = [frame[f"{prefix}_lag{lag}"] for lag in range(1, 4)]
    numerator = sum(
        value.fillna(0).mul(weight)
        for value, weight in zip(values, weights)
    )
    denominator = sum(
        value.notna().astype(float).mul(weight)
        for value, weight in zip(values, weights)
    )
    return numerator.div(denominator.where(denominator > 0))


def _add_history_features(panel: pd.DataFrame) -> pd.DataFrame:
    result = panel.sort_values(["kundennummer", "season_index"]).copy()
    grouped = result.groupby("kundennummer", sort=False)

    for lag in range(1, 6):
        result[f"eier_lag{lag}"] = grouped["eier"].shift(lag)
        result[f"active_lag{lag}"] = grouped["active"].shift(lag).astype("Float64")

    for column in ("umsatz", "belege", "aktive_tage", "gruppenanteil"):
        result[f"{column}_lag1"] = grouped[column].shift(1)

    result["eier_mittel_3"] = result[
        ["eier_lag1", "eier_lag2", "eier_lag3"]
    ].mean(axis=1, skipna=True)
    result["eier_gewichtet_3"] = _weighted_recent_mean(result, "eier")
    result["aktivquote_3"] = result[
        ["active_lag1", "active_lag2", "active_lag3"]
    ].mean(axis=1, skipna=True)
    result["aktivquote_5"] = result[
        [f"active_lag{lag}" for lag in range(1, 6)]
    ].mean(axis=1, skipna=True)
    result["wachstum_lag1"] = (
        result["eier_lag1"]
        .div(result["eier_lag2"].where(result["eier_lag2"] > 0))
        .sub(1)
        .clip(lower=-1, upper=5)
    )
    result["tenure_saisons"] = grouped.cumcount()

    seasons_since_active: list[int] = []
    for _, customer_rows in result.groupby("kundennummer", sort=False):
        since = 0
        for row in customer_rows.itertuples(index=False):
            seasons_since_active.append(since)
            since = 0 if bool(row.active) else since + 1
    result["saisons_seit_aktiv"] = seasons_since_active

    return result


def build_customer_season_panel(
    egg_sales: pd.DataFrame,
    forecast_season: str | None = None,
    produktgruppe: str | None = None,
) -> pd.DataFrame:
    """Erzeugt eine lückenlose Kunden-Saison-Tabelle ab dem ersten Eierkauf.

    Mit ``produktgruppe`` wird das Panel auf eine einzelne Produktgruppe
    eingeschränkt. Die Mengen anderer Gruppen fließen dann nur noch als
    Mischungsmerkmal ``gruppenanteil`` ein, nicht mehr in die Zielgröße.

    Nullzeilen nach dem ersten Kauf sind bewusst enthalten: Sie repräsentieren
    eine inaktive Saison und bilden damit das Ziel für die Aktivitätsprognose.
    """
    sales = egg_sales.loc[
        egg_sales["ist_saison"] & egg_sales["saison"].notna()
    ].copy()
    sales["belegereignis"] = (
        sales["belegnummer"].astype("string")
        + "|"
        + sales["datum"].dt.strftime("%Y-%m-%d")
    )
    # Der Anteil der Gruppe am gesamten Eiergeschäft eines Kunden bleibt auch
    # dann bekannt, wenn die Zielgröße nur eine Gruppe umfasst.
    customer_totals = (
        sales.groupby(["kundennummer", "saison"], as_index=False)["anzahl_eier"]
        .sum()
        .rename(columns={"anzahl_eier": "eier_alle_gruppen"})
    )
    if produktgruppe is not None:
        sales = sales.loc[sales["produktgruppe"].eq(produktgruppe)].copy()

    observed = (
        sales.groupby(["kundennummer", "saison"], as_index=False)
        .agg(
            eier=("anzahl_eier", "sum"),
            umsatz=("umsatz_netto", "sum"),
            belege=("belegereignis", "nunique"),
            aktive_tage=("datum", "nunique"),
            erster_kauf_tage_vor_ostern=("tage_bis_ostern", "max"),
            letzter_kauf_tage_vor_ostern=("tage_bis_ostern", "min"),
        )
        .merge(customer_totals, on=["kundennummer", "saison"], how="left")
    )

    observed_seasons = sorted(
        observed["saison"].unique(),
        key=season_sort_key,
    )
    all_seasons = list(observed_seasons)
    if forecast_season is not None and forecast_season not in all_seasons:
        all_seasons.append(forecast_season)
        all_seasons.sort(key=season_sort_key)
    season_index = {season: index for index, season in enumerate(all_seasons)}

    observed["season_index"] = observed["saison"].map(season_index)
    first_index = observed.groupby("kundennummer")["season_index"].min()

    grid = pd.MultiIndex.from_tuples(
        [
            (customer, season)
            for customer, start_index in first_index.items()
            for season in all_seasons[int(start_index):]
        ],
        names=["kundennummer", "saison"],
    )
    panel = (
        observed.set_index(["kundennummer", "saison"])
        .reindex(grid)
        .reset_index()
    )
    panel["season_index"] = panel["saison"].map(season_index)
    panel["osterjahr"] = panel["saison"].map(season_sort_key).astype(int)
    panel["target_observed"] = panel["saison"].isin(observed_seasons)

    zero_columns = [
        "eier",
        "umsatz",
        "belege",
        "aktive_tage",
        "eier_alle_gruppen",
    ]
    for column in zero_columns:
        panel[column] = panel[column].fillna(0)

    panel["active"] = panel["eier"] > 0
    panel["gruppenanteil"] = panel["eier"].div(
        panel["eier_alle_gruppen"].where(panel["eier_alle_gruppen"] > 0)
    )
    panel["preis_pro_ei"] = panel["umsatz"].div(
        panel["eier"].where(panel["eier"] > 0)
    )
    panel = _add_history_features(panel)
    # Die Gesamtmenge der Produktgruppe je Saison erlaubt es, ältere
    # Kundenmengen auf die heutige Marktgröße umzurechnen. Jede Saison sieht nur
    # die Gesamtmengen abgeschlossener Vorsaisons.
    group_totals = (
        panel.loc[panel["target_observed"]]
        .groupby("season_index")["eier"]
        .sum()
    )
    for lag in range(1, 4):
        panel[f"gruppe_eier_lag{lag}"] = (
            panel["season_index"].sub(lag).map(group_totals)
        )
    return panel.sort_values(
        ["season_index", "kundennummer"]
    ).reset_index(drop=True)


def build_customer_week_panel(
    egg_sales: pd.DataFrame,
    produktgruppe: str | None = None,
) -> pd.DataFrame:
    """Aggregiert Eiermengen auf Kunde, Saison und Wochen bis Ostern."""
    sales = egg_sales.loc[
        egg_sales["ist_saison"] & egg_sales["saison"].notna()
    ].copy()
    if produktgruppe is not None:
        sales = sales.loc[sales["produktgruppe"].eq(produktgruppe)].copy()
    weekly = (
        sales.groupby(
            ["kundennummer", "saison", "wochen_bis_ostern"],
            as_index=False,
        )
        .agg(
            eier=("anzahl_eier", "sum"),
            umsatz=("umsatz_netto", "sum"),
            belege=("belegnummer", "nunique"),
        )
    )
    season_totals = weekly.groupby(
        ["kundennummer", "saison"]
    )["eier"].transform("sum")
    weekly["anteil_saisonmenge"] = weekly["eier"] / season_totals
    weekly["osterjahr"] = weekly["saison"].map(season_sort_key).astype(int)
    return weekly.sort_values(
        ["osterjahr", "kundennummer", "wochen_bis_ostern"],
        ascending=[True, True, False],
    ).reset_index(drop=True)
