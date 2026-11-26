"""Berechnet nachvollziehbare Einzelkunden-Snapshots für das lokale Dashboard.

Das Dashboard entscheidet nichts selbst, was die Prognosepipeline bereits
entschieden hat: Vorabprognose, Bestellkurve, Anpassungsverfahren und Spannen
stammen aus den gespeicherten Artefakten. Für den gewählten Stichtag werden nur
die bis dahin eingegangenen Bestellungen eingerechnet, und zwar mit denselben
Formeln wie im Rücktest (``src.season_update``).

Das Modul kommt ohne scikit-learn aus, weil die Dashboard-Umgebung es nicht
enthält.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.business_rules import load_business_rules
from src.feature_engineering import season_sort_key
from src.model_catalog import SHAPE_MODEL_INFO, UPDATE_METHOD_INFO, label
from src.preprocessing import easter_sunday
from src.season_update import (
    BACKTEST_CUTOFFS,
    PHASE_LABELS,
    phase_for_weeks,
    update_forecasts,
    visible_share,
)


WINDOW_WEEKS = 4
MIN_TEST_SEASONS_FOR_QUALITY = 5


@dataclass(frozen=True)
class DashboardData:
    produktgruppe: str
    egg_sales: pd.DataFrame
    customer_season: pd.DataFrame
    customer_week: pd.DataFrame
    forecast: pd.DataFrame
    weekly_forecast: pd.DataFrame
    window_forecast: pd.DataFrame
    update_backtest: pd.DataFrame
    update_intervals: pd.DataFrame
    evaluation: dict

    @property
    def method_by_phase(self) -> dict[str, str]:
        return {
            phase: str(values["verfahren"])
            for phase, values in self.evaluation["anpassung"].items()
        }

    @property
    def not_reliable(self) -> bool:
        return bool(self.evaluation["menge"]["nicht_belastbar"])


@dataclass(frozen=True)
class CustomerSnapshot:
    customer: str
    season: str
    as_of: pd.Timestamp
    season_start: pd.Timestamp
    easter_date: pd.Timestamp
    last_selling_day: pd.Timestamp
    days_to_last_selling_day: int
    data_until: pd.Timestamp
    knowledge_date: pd.Timestamp
    stage: str
    cutoff_weeks: int
    phase: str
    prior_forecast: float
    observed_eggs: float
    expected_visible_share: float
    estimated_total: float
    estimated_remaining: float
    lower_total: float
    upper_total: float
    method: str
    method_key: str
    quantity_model: str
    curve: str
    historical_wape: float | None
    test_seasons: int
    quality: str
    last_order_date: pd.Timestamp | None
    order_count: int
    customer_segment: str


def available_product_groups(
    processed_dir: str | Path = "data/processed",
) -> list[str]:
    """Nennt die Produktgruppen, für die bereits eine Prognose vorliegt."""
    directory = Path(processed_dir)
    groups = {
        path.stem.split("__", 1)[1]
        for path in directory.glob("key_customer_forecast_*__*.parquet")
    }
    rules = load_business_rules()
    ordered = [
        group for group in rules["forecast_product_groups"] if group in groups
    ]
    return ordered or sorted(groups)


def load_dashboard_data(
    processed_dir: str | Path = "data/processed",
    produktgruppe: str | None = None,
) -> DashboardData:
    """Lädt nur lokale, bereits erzeugte Analyseartefakte einer Produktgruppe."""
    directory = Path(processed_dir)
    groups = available_product_groups(directory)
    if not groups:
        raise FileNotFoundError(
            "Keine Topkundenprognose gefunden. Bitte zuerst "
            "`python -B -m src.prediction` ausführen."
        )
    group = produktgruppe or groups[0]
    if group not in groups:
        raise FileNotFoundError(
            f"Für die Produktgruppe {group} liegt keine Prognose vor. "
            f"Vorhanden: {', '.join(groups)}"
        )

    forecast_path = sorted(directory.glob(f"key_customer_forecast_*__{group}.parquet"))[-1]
    season_tag = forecast_path.stem.removeprefix("key_customer_forecast_").split("__")[0]
    required = {
        "weekly": directory / f"key_customer_weekly_forecast_{season_tag}__{group}.parquet",
        "windows": directory / f"key_customer_4week_forecast_{season_tag}__{group}.parquet",
        "update": directory / f"key_customer_update_backtest__{group}.parquet",
        "intervals": directory / f"key_customer_update_intervals__{group}.parquet",
        "evaluation": directory / f"key_customer_model_evaluation__{group}.json",
    }
    missing = [path.name for path in required.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Die Prognoseartefakte sind unvollständig oder stammen von einer "
            f"älteren Version ({', '.join(missing)}). Bitte "
            "`python -B -m src.prediction` erneut ausführen."
        )
    return DashboardData(
        produktgruppe=group,
        egg_sales=pd.read_parquet(directory / "egg_sales.parquet"),
        customer_season=pd.read_parquet(directory / f"customer_season_eggs__{group}.parquet"),
        customer_week=pd.read_parquet(directory / f"customer_week_eggs__{group}.parquet"),
        forecast=pd.read_parquet(forecast_path),
        weekly_forecast=pd.read_parquet(required["weekly"]),
        window_forecast=pd.read_parquet(required["windows"]),
        update_backtest=pd.read_parquet(required["update"]),
        update_intervals=pd.read_parquet(required["intervals"]),
        evaluation=json.loads(required["evaluation"].read_text(encoding="utf-8")),
    )


def season_bounds(season: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    rules = load_business_rules()
    easter_year = season_sort_key(season)
    return (
        pd.Timestamp(
            year=easter_year - 1,
            month=int(rules["season_start_month"]),
            day=int(rules["season_start_day"]),
        ),
        easter_sunday(easter_year),
    )


def _quality(test_seasons: int, wape: float | None) -> str:
    if test_seasons < MIN_TEST_SEASONS_FOR_QUALITY or wape is None or np.isnan(wape):
        return "zu wenig Historie"
    if wape <= 0.15:
        return "gut"
    if wape <= 0.25:
        return "mittel"
    return "schwach"


def _backtest_cutoff(cutoff_weeks: int) -> int:
    """Nächster Stichtag, für den es Rücktestwerte gibt."""
    return int(np.clip(cutoff_weeks, min(BACKTEST_CUTOFFS), max(BACKTEST_CUTOFFS)))


def customer_profile(data: DashboardData, customer: str) -> pd.Series:
    """Gespeicherte Bestellkurve des Kunden für die Prognosesaison."""
    rows = data.weekly_forecast.loc[
        data.weekly_forecast["kundennummer"].astype(str).eq(str(customer))
    ]
    return rows.set_index("wochen_bis_ostern")["anteil_saisonmenge"].astype(float)


def customer_historical_error(
    data: DashboardData,
    customer: str,
    cutoff_weeks: int,
) -> tuple[float | None, int]:
    """Fehler des gewählten Verfahrens bei diesem Kunden in früheren Saisons."""
    rows = data.update_backtest.loc[
        data.update_backtest["kundennummer"].astype(str).eq(str(customer))
        & data.update_backtest["wochen_bis_ostern"].eq(_backtest_cutoff(cutoff_weeks))
    ]
    actual = rows["actual_eier"].sum()
    if rows.empty or actual <= 0:
        return None, int(len(rows))
    error = float((rows["gesamt_gewaehlt"] - rows["actual_eier"]).abs().sum() / actual)
    return error, int(len(rows))


def customer_snapshot(
    data: DashboardData,
    customer: str,
    as_of: str | pd.Timestamp,
) -> CustomerSnapshot:
    """Erstellt die operative Sicht für einen Topkunden und einen Stichtag."""
    customer = str(customer)
    forecast_rows = data.forecast.loc[
        data.forecast["kundennummer"].astype(str).eq(customer)
    ]
    if forecast_rows.empty:
        raise KeyError(
            f"Kunde {customer} ist nicht in der aktuellen Topkundenprognose."
        )
    forecast_row = forecast_rows.iloc[0]
    season = str(forecast_row["saison"])
    season_start, easter_date = season_bounds(season)
    rules = load_business_rules()
    last_selling_day = easter_date - pd.Timedelta(
        days=int(rules["last_selling_day_offset_days"])
    )
    as_of_timestamp = pd.Timestamp(as_of).normalize()
    effective_date = min(max(as_of_timestamp, season_start), easter_date)
    cutoff_weeks = max(int((easter_date - effective_date).days // 7), 0)

    # Bestellungen sind nur bis zum letzten eingespielten Export bekannt. Ohne
    # diese Grenze würde ein fehlender Export wie ausbleibende Bestellungen
    # wirken und die Schätzung fälschlich senken.
    all_dates = pd.to_datetime(data.egg_sales["datum"], errors="coerce")
    data_until = (
        pd.Timestamp(all_dates.max()).normalize() if all_dates.notna().any() else as_of_timestamp
    )
    knowledge_date = min(as_of_timestamp, data_until)
    knowledge_cutoff = max(
        int((easter_date - min(max(knowledge_date, season_start), easter_date)).days // 7),
        0,
    )

    target_sales = data.egg_sales.loc[
        data.egg_sales["kundennummer"].astype(str).eq(customer)
        & data.egg_sales["saison"].astype("string").eq(season)
        & data.egg_sales["produktgruppe"].eq(data.produktgruppe)
    ].copy()
    if not target_sales.empty:
        target_sales["datum"] = pd.to_datetime(target_sales["datum"], errors="raise")
        target_sales = target_sales.loc[target_sales["datum"].le(knowledge_date)]
    observed = float(target_sales["anzahl_eier"].sum())
    prior = float(forecast_row["forecast_eier"])

    profile = customer_profile(data, customer)
    share = visible_share(profile, knowledge_date, easter_date, season_start)
    phase = phase_for_weeks(knowledge_cutoff)
    method = data.method_by_phase[phase]
    estimate = float(
        update_forecasts([observed], [prior], [share], [knowledge_cutoff])[method][0]
    )

    before_season = as_of_timestamp < season_start
    no_season_data = knowledge_date < season_start
    if before_season:
        stage = "vor Saisonbeginn"
    elif no_season_data:
        stage = "noch keine Daten"
    elif as_of_timestamp > easter_date:
        stage = "Saison abgeschlossen"
    elif observed <= 0:
        stage = "noch keine Bestellung"
    else:
        stage = "laufende Saison"

    if before_season or no_season_data:
        lower = float(forecast_row["forecast_untere_grenze"])
        upper = float(forecast_row["forecast_obere_grenze"])
    else:
        factors = data.update_intervals.set_index("wochen_bis_ostern")
        cutoff = _backtest_cutoff(knowledge_cutoff)
        lower_factor = float(factors.loc[cutoff, "untere_grenze"]) if cutoff in factors.index else 0.0
        upper_factor = float(factors.loc[cutoff, "obere_grenze"]) if cutoff in factors.index else 2.0
        lower = max(observed, estimate * lower_factor)
        upper = max(observed, estimate * upper_factor)

    historical_wape, test_seasons = customer_historical_error(
        data,
        customer,
        max(BACKTEST_CUTOFFS) if before_season or no_season_data else knowledge_cutoff,
    )
    quality = (
        "nicht belastbar"
        if data.not_reliable
        else _quality(test_seasons, historical_wape)
    )
    curve_key = str(
        data.weekly_forecast.loc[
            data.weekly_forecast["kundennummer"].astype(str).eq(customer), "kurve"
        ].iat[0]
    ) if not profile.empty else ""

    last_order = (
        pd.Timestamp(target_sales["datum"].max()) if not target_sales.empty else None
    )
    order_count = target_sales[["belegnummer", "datum"]].drop_duplicates().shape[0]
    return CustomerSnapshot(
        customer=customer,
        season=season,
        as_of=as_of_timestamp,
        season_start=season_start,
        easter_date=easter_date,
        last_selling_day=last_selling_day,
        days_to_last_selling_day=int((last_selling_day - as_of_timestamp).days),
        data_until=data_until,
        knowledge_date=knowledge_date,
        stage=stage,
        cutoff_weeks=cutoff_weeks,
        phase=PHASE_LABELS[phase],
        prior_forecast=prior,
        observed_eggs=observed,
        expected_visible_share=share,
        estimated_total=estimate,
        estimated_remaining=max(estimate - observed, 0.0),
        lower_total=lower,
        upper_total=upper,
        method=label(UPDATE_METHOD_INFO, method),
        method_key=method,
        quantity_model=str(forecast_row.get("ausgewaehltes_modell", "")),
        curve=label(SHAPE_MODEL_INFO, curve_key),
        historical_wape=historical_wape,
        test_seasons=test_seasons,
        quality=quality,
        last_order_date=last_order,
        order_count=order_count,
        customer_segment=str(forecast_row["kundentyp"]),
    )


def customer_season_history(
    data: DashboardData,
    customer: str,
    before_season: str,
    limit: int = 6,
) -> pd.DataFrame:
    history = data.customer_season.loc[
        data.customer_season["kundennummer"].astype(str).eq(str(customer))
        & data.customer_season["target_observed"]
        & (
            data.customer_season["saison"].map(season_sort_key)
            < season_sort_key(before_season)
        )
    ][
        [
            "saison",
            "eier",
            "eier_alle_gruppen",
            "gruppenanteil",
            "umsatz",
            "belege",
            "aktive_tage",
        ]
    ].copy()
    history["eier_andere_gruppen"] = (
        history["eier_alle_gruppen"].sub(history["eier"]).clip(lower=0)
    )
    return history.tail(limit).reset_index(drop=True)


def cumulative_history(
    data: DashboardData,
    customer: str,
    before_season: str,
    limit: int = 5,
) -> pd.DataFrame:
    history = data.customer_week.loc[
        data.customer_week["kundennummer"].astype(str).eq(str(customer))
        & (
            data.customer_week["saison"].map(season_sort_key)
            < season_sort_key(before_season)
        )
    ].copy()
    seasons = sorted(
        history["saison"].unique(),
        key=season_sort_key,
    )[-limit:]
    history = history.loc[history["saison"].isin(seasons)]
    history = (
        history.groupby(
            ["saison", "wochen_bis_ostern"],
            as_index=False,
        )["eier"]
        .sum()
        .sort_values(
            ["saison", "wochen_bis_ostern"],
            ascending=[True, False],
        )
    )
    totals = history.groupby("saison")["eier"].transform("sum")
    history["kumuliert"] = history.groupby("saison")["eier"].cumsum()
    history["kumuliert_anteil"] = history["kumuliert"] / totals
    return history


def current_order_history(
    data: DashboardData,
    customer: str,
    season: str,
    as_of: pd.Timestamp,
) -> pd.DataFrame:
    rows = data.egg_sales.loc[
        data.egg_sales["kundennummer"].astype(str).eq(str(customer))
        & data.egg_sales["saison"].astype("string").eq(season)
        & data.egg_sales["produktgruppe"].eq(data.produktgruppe)
    ].copy()
    if not rows.empty:
        rows["datum"] = pd.to_datetime(rows["datum"], errors="raise")
        rows = rows.loc[rows["datum"].le(as_of)]
    if rows.empty:
        return pd.DataFrame(
            columns=[
                "datum",
                "belegnummer",
                "produktgruppe",
                "anzahl_eier",
                "umsatz_netto",
            ]
        )
    return (
        rows.groupby(["datum", "belegnummer", "produktgruppe"], as_index=False)
        .agg(
            anzahl_eier=("anzahl_eier", "sum"),
            umsatz_netto=("umsatz_netto", "sum"),
        )
        .sort_values("datum", ascending=False)
        .reset_index(drop=True)
    )


def future_four_week_windows(
    data: DashboardData,
    snapshot: CustomerSnapshot,
) -> pd.DataFrame:
    """Verteilt die erwartete Restmenge mit der Bestellkurve auf Zeitfenster.

    Liegt der Stichtag mitten in einer Woche, zählt von dieser Woche nur der
    noch ausstehende Teil. Die Spalte ``saisons_mit_bestellung`` zeigt, in wie
    vielen der letzten Saisons der Kunde im jeweiligen Fenster bestellt hat.
    """
    columns = [
        "zeitblock",
        "zeitfenster_von",
        "zeitfenster_bis",
        "erwartete_eier",
        "saisons_mit_bestellung",
        "saisons_betrachtet",
    ]
    profile = customer_profile(data, snapshot.customer)
    if profile.empty or snapshot.stage == "Saison abgeschlossen":
        return pd.DataFrame(columns=columns)

    weights = profile.copy()
    full_season = snapshot.stage in ("vor Saisonbeginn", "noch keine Daten")
    if not full_season:
        # Offen ist alles nach dem letzten bekannten Bestelldatum.
        days_before = int((snapshot.easter_date - snapshot.knowledge_date).days)
        week, offset = divmod(days_before, 7)
        weights = weights.where(weights.index <= week, 0.0)
        if week in weights.index:
            weights.loc[week] = weights.loc[week] * offset / 7
    if weights.sum() <= 0:
        return pd.DataFrame(columns=columns)

    weekly = (weights / weights.sum() * snapshot.estimated_remaining).rename("erwartete_eier")
    windows = (
        weekly.to_frame()
        .assign(zeitblock=lambda frame: frame.index // WINDOW_WEEKS)
        .groupby("zeitblock", as_index=False)["erwartete_eier"]
        .sum()
    )
    windows = windows.loc[windows["erwartete_eier"] > 0]
    lower_days = windows["zeitblock"] * WINDOW_WEEKS * 7
    upper_days = lower_days + WINDOW_WEEKS * 7 - 1
    earliest = (
        snapshot.season_start
        if full_season
        else max(snapshot.season_start, snapshot.knowledge_date + pd.Timedelta(days=1))
    )
    windows["zeitfenster_von"] = (
        snapshot.easter_date - pd.to_timedelta(upper_days, unit="D")
    ).clip(lower=earliest)
    windows["zeitfenster_bis"] = (
        snapshot.easter_date - pd.to_timedelta(lower_days, unit="D")
    ).clip(upper=snapshot.last_selling_day)

    frequency = data.window_forecast.loc[
        data.window_forecast["kundennummer"].astype(str).eq(snapshot.customer),
        ["zeitblock", "saisons_mit_bestellung", "saisons_betrachtet"],
    ]
    windows = windows.merge(frequency, on="zeitblock", how="left")
    windows["saisons_mit_bestellung"] = windows["saisons_mit_bestellung"].fillna(0).astype(int)
    windows["saisons_betrachtet"] = (
        windows["saisons_betrachtet"].fillna(0).astype(int)
    )
    return windows.sort_values("zeitfenster_von").reset_index(drop=True)[columns]


def customer_replay(
    data: DashboardData,
    customer: str,
    limit: int = 3,
) -> pd.DataFrame:
    """Wie hätte sich die Prognose in früheren Saisons für diesen Kunden entwickelt?

    Grundlage ist der wochenweise Rücktest mit genau den Verfahren, die heute
    gewählt sind.
    """
    rows = data.update_backtest.loc[
        data.update_backtest["kundennummer"].astype(str).eq(str(customer)),
        [
            "target_saison",
            "wochen_bis_ostern",
            "bisher_bestellt",
            "vorabprognose",
            "gesamt_gewaehlt",
            "actual_eier",
        ],
    ]
    seasons = sorted(rows["target_saison"].unique(), key=season_sort_key)[-limit:]
    return rows.loc[rows["target_saison"].isin(seasons)].reset_index(drop=True)
