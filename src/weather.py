"""Abruf, Qualitätsprüfung und Aggregation täglicher Wetterdaten.

Die Funktionen sind bewusst unabhängig von Kundendaten. Als Standardquelle wird
die Open-Meteo Archive API verwendet; im Training können die Daten aber auch
aus einer gespeicherten CSV-Datei oder einem anderen Loader kommen.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any, Callable
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd

from src.preprocessing import add_easter_season_columns


ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
REQUIRED_COLUMNS = {"date", "temperature_mean_c", "precipitation_mm"}


@dataclass(frozen=True)
class WeatherValidationResult:
    """Bereinigte Wetterdaten und Hinweise zur Datenqualität."""

    data: pd.DataFrame
    issues: tuple[str, ...]


def get_weather_history(
    latitude: float,
    longitude: float,
    start_date: date | str,
    end_date: date | str,
    *,
    timeout_seconds: int = 30,
) -> pd.DataFrame:
    """Lädt tägliche historische Wetterdaten für einen Standort.

    Die Rückgabe hat bewusst stabile Spaltennamen, unabhängig vom externen API-
    Schema. Der Aufruf sollte in der Pipeline gecacht werden, damit Trainings
    reproduzierbar bleiben und die Datenquelle nicht unnötig belastet wird.
    """

    start = _as_date(start_date)
    end = _as_date(end_date)
    if start > end:
        raise ValueError("start_date darf nicht nach end_date liegen.")

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "timezone": "auto",
        "daily": (
            "temperature_2m_mean,temperature_2m_min,temperature_2m_max,"
            "precipitation_sum,rain_sum,sunshine_duration,weather_code"
        ),
    }
    request_url = f"{ARCHIVE_URL}?{urlencode(params)}"

    try:
        with urlopen(request_url, timeout=timeout_seconds) as response:  # nosec B310 -- feste HTTPS-URL
            payload = json.load(response)
    except OSError as error:
        raise RuntimeError(f"Wetterdaten konnten nicht geladen werden: {error}") from error

    daily = payload.get("daily")
    if not daily or not daily.get("time"):
        raise RuntimeError("Die Wetterquelle hat keine täglichen Daten geliefert.")

    return pd.DataFrame(
        {
            "date": pd.to_datetime(daily["time"]),
            "temperature_mean_c": daily.get("temperature_2m_mean"),
            "temperature_min_c": daily.get("temperature_2m_min"),
            "temperature_max_c": daily.get("temperature_2m_max"),
            "precipitation_mm": daily.get("precipitation_sum"),
            "rain_mm": daily.get("rain_sum"),
            "sunshine_hours": _seconds_to_hours(daily.get("sunshine_duration")),
            "weather_code": daily.get("weather_code"),
            "latitude": latitude,
            "longitude": longitude,
        }
    )


def validate_weather_data(weather: pd.DataFrame) -> WeatherValidationResult:
    """Normalisiert Wetterdaten und meldet fehlende oder unplausible Werte."""

    missing_columns = REQUIRED_COLUMNS - set(weather.columns)
    if missing_columns:
        raise ValueError(f"Wetterdaten enthalten Pflichtspalten nicht: {sorted(missing_columns)}")

    data = weather.copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data = data.dropna(subset=["date"]).sort_values("date")
    issues: list[str] = []

    duplicate_dates = int(data.duplicated(subset=["date"]).sum())
    if duplicate_dates:
        issues.append(f"{duplicate_dates} doppelte Wettertage entfernt.")
        data = data.drop_duplicates(subset=["date"], keep="last")

    numeric_columns = [
        column
        for column in (
            "temperature_mean_c",
            "temperature_min_c",
            "temperature_max_c",
            "precipitation_mm",
            "rain_mm",
            "sunshine_hours",
        )
        if column in data.columns
    ]
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    if "precipitation_mm" in data.columns:
        invalid_rain = data["precipitation_mm"] < 0
        if invalid_rain.any():
            issues.append(f"{int(invalid_rain.sum())} negative Niederschlagswerte verworfen.")
            data.loc[invalid_rain, "precipitation_mm"] = pd.NA

    missing_values = int(data[numeric_columns].isna().sum().sum()) if numeric_columns else 0
    if missing_values:
        issues.append(f"{missing_values} fehlende Wettermesswerte vorhanden.")

    return WeatherValidationResult(data=data.reset_index(drop=True), issues=tuple(issues))


def aggregate_weather_before_easter(
    weather: pd.DataFrame,
    easter_date: date | str,
    *,
    window_days: int = 14,
    baseline_temperature_c: float | None = None,
) -> dict[str, float | int | None]:
    """Erzeugt Wettermerkmale für den Zeitraum *vor* Ostern.

    Der Ostersonntag selbst ist absichtlich ausgeschlossen: Für eine
    Vorbestellprognose sollen nur Informationen aus der Vergangenheit eingehen.
    """

    if window_days <= 0:
        raise ValueError("window_days muss größer als 0 sein.")

    validated = validate_weather_data(weather).data
    easter = _as_date(easter_date)
    start = pd.Timestamp(easter - timedelta(days=window_days))
    end = pd.Timestamp(easter - timedelta(days=1))
    period = validated.loc[validated["date"].between(start, end)].copy()
    prefix = f"{window_days}d_before_easter"

    if period.empty:
        return {
            f"weather_observations_{prefix}": 0,
            f"mean_temperature_{prefix}": None,
            f"rainfall_sum_{prefix}": None,
            f"sunshine_hours_{prefix}": None,
            f"rainy_days_{prefix}": None,
            f"frost_days_{prefix}": None,
            f"good_weather_days_{prefix}": None,
            f"temperature_deviation_{prefix}": None,
        }

    sunshine = period.get("sunshine_hours", pd.Series(0.0, index=period.index)).fillna(0)
    mean_temperature = period["temperature_mean_c"]
    precipitation = period["precipitation_mm"]
    minimum_temperature = period.get("temperature_min_c", mean_temperature)
    good_weather = (mean_temperature >= 12) & (precipitation <= 1) & (sunshine >= 4)

    temperature_deviation = (
        float(mean_temperature.mean() - baseline_temperature_c)
        if baseline_temperature_c is not None
        else None
    )
    return {
        f"weather_observations_{prefix}": int(len(period)),
        f"mean_temperature_{prefix}": _finite_or_none(mean_temperature.mean()),
        f"rainfall_sum_{prefix}": _finite_or_none(precipitation.sum(min_count=1)),
        f"sunshine_hours_{prefix}": _finite_or_none(sunshine.sum(min_count=1)),
        f"rainy_days_{prefix}": int((precipitation > 0.1).sum()),
        f"frost_days_{prefix}": int((minimum_temperature < 0).sum()),
        f"good_weather_days_{prefix}": int(good_weather.sum()),
        f"temperature_deviation_{prefix}": temperature_deviation,
    }


def create_weather_features(
    customers: pd.DataFrame,
    easter_dates: pd.DataFrame,
    *,
    window_days: int = 14,
    weather_loader: Callable[..., pd.DataFrame] = get_weather_history,
) -> pd.DataFrame:
    """Erstellt Wetterfeatures je Kunde und Jahr.

    ``customers`` benötigt ``customer_id``, ``latitude`` und ``longitude``;
    ``easter_dates`` benötigt ``year`` und ``easter_date``. Der Loader ist
    austauschbar, damit Tests und gespeicherte Wetterdaten ohne Netzwerk laufen.
    """

    required_customers = {"customer_id", "latitude", "longitude"}
    required_easter_dates = {"year", "easter_date"}
    if missing := required_customers - set(customers.columns):
        raise ValueError(f"customers enthält Pflichtspalten nicht: {sorted(missing)}")
    if missing := required_easter_dates - set(easter_dates.columns):
        raise ValueError(f"easter_dates enthält Pflichtspalten nicht: {sorted(missing)}")

    results: list[dict[str, Any]] = []
    cache: dict[tuple[float, float, int], pd.DataFrame] = {}
    for customer in customers.itertuples(index=False):
        for easter_row in easter_dates.itertuples(index=False):
            easter = _as_date(getattr(easter_row, "easter_date"))
            year = int(getattr(easter_row, "year"))
            latitude, longitude = float(customer.latitude), float(customer.longitude)
            cache_key = (latitude, longitude, year)
            if cache_key not in cache:
                cache[cache_key] = weather_loader(
                    latitude=latitude,
                    longitude=longitude,
                    start_date=easter - timedelta(days=window_days),
                    end_date=easter - timedelta(days=1),
                )

            features = aggregate_weather_before_easter(
                cache[cache_key], easter, window_days=window_days
            )
            results.append({"customer_id": customer.customer_id, "year": year, **features})

    return pd.DataFrame(results)


def build_weather_week_panel(weather: pd.DataFrame) -> pd.DataFrame:
    """Aggregiert bekanntes Tageswetter auf Oster-Saisonwochen.

    Die Merkmale mit Suffix ``_vorwoche`` stammen ausschließlich aus der
    chronologisch vorherigen Woche. Sie können deshalb zur Prognose der
    aktuellen Bestellwoche verwendet werden, ohne später eingetretenes Wetter
    vorwegzunehmen.
    """
    daily = validate_weather_data(weather).data.rename(
        columns={"date": "datum"}
    )
    daily = add_easter_season_columns(daily)
    daily = daily.loc[daily["ist_saison"]].copy()
    if daily.empty:
        return pd.DataFrame()

    sunshine = daily.get(
        "sunshine_hours",
        pd.Series(0.0, index=daily.index),
    )
    minimum_temperature = daily.get(
        "temperature_min_c",
        daily["temperature_mean_c"],
    )
    daily["regentag"] = daily["precipitation_mm"].gt(0.1).astype(int)
    daily["frosttag"] = minimum_temperature.lt(0).astype(int)
    daily["sonnenstunden"] = pd.to_numeric(
        sunshine,
        errors="coerce",
    ).fillna(0)

    weekly = (
        daily.groupby(
            ["saison", "osterjahr", "wochen_bis_ostern"],
            as_index=False,
        )
        .agg(
            wettertage=("datum", "nunique"),
            temperatur_mittel_c=("temperature_mean_c", "mean"),
            niederschlag_mm=("precipitation_mm", "sum"),
            sonnenstunden=("sonnenstunden", "sum"),
            regentage=("regentag", "sum"),
            frosttage=("frosttag", "sum"),
        )
        .sort_values(
            ["osterjahr", "wochen_bis_ostern"],
            ascending=[True, False],
        )
        .reset_index(drop=True)
    )
    lag_columns = [
        "wettertage",
        "temperatur_mittel_c",
        "niederschlag_mm",
        "sonnenstunden",
        "regentage",
        "frosttage",
    ]
    for column in lag_columns:
        weekly[f"{column}_vorwoche"] = weekly.groupby(
            "saison",
            sort=False,
        )[column].shift(1)
    return weekly


def _as_date(value: date | str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(value)


def _seconds_to_hours(values: list[float | None] | None) -> list[float | None] | None:
    if values is None:
        return None
    return [None if value is None else value / 3600 for value in values]


def _finite_or_none(value: Any) -> float | None:
    return None if pd.isna(value) else float(value)
