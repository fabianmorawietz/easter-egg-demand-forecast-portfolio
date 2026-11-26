"""Zeitlich korrekter Backtest für regionales Wetter und Bestellzeitpunkte."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.evaluation import (
    rolling_weather_shape_backtest,
    summarize_weather_shape_backtest,
)
from src.weather import build_weather_week_panel, get_weather_history


# Platzhalter: geografische Mitte Deutschlands. Der echte Standort des
# Betriebs ist in dieser Portfolio-Fassung bewusst nicht enthalten.
DEFAULT_LATITUDE = 51.1634
DEFAULT_LONGITUDE = 10.4477


def _load_or_download_weather(
    path: Path,
    *,
    latitude: float,
    longitude: float,
    start_date: str,
    end_date: str,
    refresh: bool,
) -> pd.DataFrame:
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    weather = get_weather_history(
        latitude=latitude,
        longitude=longitude,
        start_date=start_date,
        end_date=end_date,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    weather.to_parquet(path, index=False)
    return weather


def _write_report(
    path: Path,
    summary: pd.DataFrame,
    robustness: pd.DataFrame,
    sensitivity: pd.DataFrame,
    *,
    latitude: float,
    longitude: float,
    daily_rows: int,
    first_date: pd.Timestamp,
    last_date: pd.Timestamp,
) -> None:
    one_week = summary.loc[summary["aufloesung_wochen"].eq(1)]
    four_week = summary.loc[summary["aufloesung_wochen"].eq(4)]
    baseline_four = float(
        four_week.loc[
            four_week["modell"].eq("customer_shape"),
            "wape_shape",
        ].iloc[0]
    )
    weather_four = float(
        four_week.loc[
            four_week["modell"].eq("weather_shape"),
            "wape_shape",
        ].iloc[0]
    )
    difference = weather_four - baseline_four
    interpretation = (
        "Das Wettermodell verbessert die zeitliche Verteilung."
        if difference < 0
        else (
            "Das Wettermodell verbessert die zeitliche Verteilung im "
            "Backtest nicht."
        )
    )
    display = summary.copy()
    display["wape_shape"] = display["wape_shape"].mul(100)
    display["bias_shape"] = display["bias_shape"].mul(100)
    display = display.rename(
        columns={
            "modell": "Modell",
            "aufloesung_wochen": "Fenstergroesse_Wochen",
            "wape_shape": "Verteilungsfehler_Prozent",
            "bias_shape": "Bias_Prozent",
            "testsaisons": "Testsaisons",
        }
    )
    robustness_display = robustness.copy()
    for column in ["baseline_wape", "weather_wape"]:
        robustness_display[column] = robustness_display[column].mul(100)
    robustness_display = robustness_display.rename(
        columns={
            "pruefung": "Pruefung",
            "baseline_wape": "Baselinefehler_Prozent",
            "weather_wape": "Wetterfehler_Prozent",
            "testsaisons": "Testsaisons",
        }
    )
    sensitivity_display = sensitivity.copy()
    for column in ["baseline_wape", "weather_wape"]:
        sensitivity_display[column] = sensitivity_display[column].mul(100)
    sensitivity_display = sensitivity_display.rename(
        columns={
            "wetterzeitpunkt": "Wetterzeitpunkt",
            "ridge_alpha": "Regularisierungsstaerke",
            "baseline_wape": "Baselinefehler_Prozent",
            "weather_wape": "Wetterfehler_Prozent",
        }
    )
    lines = [
        "# Wetter-Evaluation für den Bestellzeitpunkt",
        "",
        (
            f"- Repräsentativer Standort: "
            f"({latitude:.4f}, {longitude:.4f})"
        ),
        f"- Wettertage: {daily_rows:,}",
        f"- Zeitraum: {first_date.date()} bis {last_date.date()}",
        "",
        "## Fragestellung",
        "",
        (
            "Geprüft wird, ob das bereits bekannte Wetter der Vorwoche die "
            "Verteilung der Eierbestellungen auf die Wochen vor Ostern "
            "verbessert. Die gesamte Saisonmenge wird dabei bewusst nicht "
            "durch Wetter verändert."
        ),
        (
            "Das Modell verwendet Temperatur, Niederschlag, Sonnenstunden, "
            "Regen- und Frosttage der jeweiligen Vorwoche. Für jede "
            "historische Testsaison durfte es ausschließlich frühere "
            "Saisons zum Lernen verwenden."
        ),
        "",
        "## Ergebnis",
        "",
        display.to_markdown(index=False, floatfmt=".2f"),
        "",
        (
            f"Bei Vierwochenfenstern verändert sich der Fehler von "
            f"{baseline_four:.1%} auf {weather_four:.1%}. "
            f"{interpretation}"
        ),
        "",
        "## Robustheitsprüfungen",
        "",
        robustness_display.to_markdown(index=False, floatfmt=".2f"),
        "",
        (
            "Auch wenn nur die letzten fünf Testsaisons oder nur die letzten "
            "acht Wochen vor Ostern betrachtet werden, liegt das Wettermodell "
            "hinter der bisherigen Kundenkurve."
        ),
        (
            "Der Test `Gleiches Wochenwetter, obere Grenze` verwendet sogar "
            "das tatsächlich eingetretene Wetter der Bestellwoche. Dieses "
            "Wissen wäre bei einer echten Vorhersage noch nicht vollständig "
            "verfügbar und stellt deshalb eine optimistische Obergrenze dar. "
            "Auch sie verbessert die Prognose nicht."
        ),
        "",
        "### Empfindlichkeit gegenüber der Modellstärke",
        "",
        sensitivity_display.to_markdown(index=False, floatfmt=".2f"),
        "",
        (
            "Eine hohe Regularisierungsstärke zwingt die Wetterkorrektur "
            "nahe an null. Der Fehler nähert sich dann lediglich wieder der "
            "Baseline, unterschreitet sie aber nicht. Das negative Ergebnis "
            "ist daher nicht nur Folge einer einzelnen aggressiven "
            "Modelleinstellung."
        ),
        "",
        "## Einordnung",
        "",
        (
            "Dies ist ein Test für beobachtetes Vorwochenwetter, nicht für "
            "eine langfristige Wettervorhersage. Einen fairen Test echter "
            "historischer Wetterprognosen können wir wegen der kürzeren "
            "Verfügbarkeit solcher Archive erst für jüngere Saisons "
            "durchführen."
        ),
        (
            "Wetter wird nur dann in die Hauptprognose übernommen, wenn es "
            "den zeitlich korrekten Backtest stabil verbessert. Andernfalls "
            "bleibt es eine erklärende Zusatzinformation."
        ),
        "",
        "### Einwochen-Details",
        "",
        one_week.to_markdown(index=False, floatfmt=".4f"),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def run_weather_experiment(
    *,
    latitude: float = DEFAULT_LATITUDE,
    longitude: float = DEFAULT_LONGITUDE,
    refresh: bool = False,
    output_dir: str | Path = "data/processed",
    external_dir: str | Path = "data/external",
    report_path: str | Path = "reports/weather_evaluation.md",
) -> dict[str, object]:
    output = Path(output_dir)
    external = Path(external_dir)
    daily_path = external / "weather_site_daily.parquet"
    daily = _load_or_download_weather(
        daily_path,
        latitude=latitude,
        longitude=longitude,
        start_date="2011-01-01",
        end_date="2026-04-05",
        refresh=refresh,
    )
    weather_week = build_weather_week_panel(daily)
    customer_week_backtest = pd.read_parquet(
        output / "key_customer_week_backtest.parquet"
    )
    detail, summary = rolling_weather_shape_backtest(
        customer_week_backtest,
        weather_week,
    )
    if detail.empty:
        raise RuntimeError(
            "Der Wetter-Backtest hat keine auswertbaren Zeilen erzeugt."
        )
    recent_seasons = sorted(detail["target_saison"].unique())[-5:]
    recent_summary = summarize_weather_shape_backtest(
        detail.loc[detail["target_saison"].isin(recent_seasons)]
    )
    close_summary = summarize_weather_shape_backtest(
        detail.loc[detail["wochen_bis_ostern"].le(8)]
    )
    _, same_week_summary = rolling_weather_shape_backtest(
        customer_week_backtest,
        weather_week,
        weather_timing="same_week_upper_bound",
    )

    def comparison_row(
        label: str,
        evaluated_summary: pd.DataFrame,
    ) -> dict[str, object]:
        four = evaluated_summary.loc[
            evaluated_summary["aufloesung_wochen"].eq(4)
        ]
        return {
            "pruefung": label,
            "baseline_wape": float(
                four.loc[
                    four["modell"].eq("customer_shape"),
                    "wape_shape",
                ].iloc[0]
            ),
            "weather_wape": float(
                four.loc[
                    four["modell"].eq("weather_shape"),
                    "wape_shape",
                ].iloc[0]
            ),
            "testsaisons": int(four["testsaisons"].max()),
        }

    robustness = pd.DataFrame(
        [
            comparison_row("Alle auswertbaren Saisons", summary),
            comparison_row("Letzte fünf Testsaisons", recent_summary),
            comparison_row("Nur letzte acht Wochen", close_summary),
            comparison_row(
                "Gleiches Wochenwetter, obere Grenze",
                same_week_summary,
            ),
        ]
    )
    sensitivity_rows: list[dict[str, object]] = []
    for timing in ["previous_week", "same_week_upper_bound"]:
        for alpha in [1.0, 10.0, 100.0, 1_000.0, 10_000.0]:
            _, variant_summary = rolling_weather_shape_backtest(
                customer_week_backtest,
                weather_week,
                ridge_alpha=alpha,
                weather_timing=timing,
            )
            row = comparison_row("", variant_summary)
            sensitivity_rows.append(
                {
                    "wetterzeitpunkt": timing,
                    "ridge_alpha": alpha,
                    "baseline_wape": row["baseline_wape"],
                    "weather_wape": row["weather_wape"],
                }
            )
    sensitivity = pd.DataFrame(sensitivity_rows)

    weather_week.to_parquet(
        output / "weather_site_week.parquet",
        index=False,
    )
    detail.to_parquet(
        output / "key_customer_weather_backtest.parquet",
        index=False,
    )
    summary.to_parquet(
        output / "key_customer_weather_summary.parquet",
        index=False,
    )
    robustness.to_parquet(
        output / "key_customer_weather_robustness.parquet",
        index=False,
    )
    sensitivity.to_parquet(
        output / "key_customer_weather_sensitivity.parquet",
        index=False,
    )
    _write_report(
        Path(report_path),
        summary,
        robustness,
        sensitivity,
        latitude=latitude,
        longitude=longitude,
        daily_rows=len(daily),
        first_date=pd.to_datetime(daily["date"]).min(),
        last_date=pd.to_datetime(daily["date"]).max(),
    )

    four_week = summary.loc[summary["aufloesung_wochen"].eq(4)]
    result = {
        "latitude": latitude,
        "longitude": longitude,
        "weather_days": len(daily),
        "evaluated_seasons": int(summary["testsaisons"].max()),
        "baseline_wape_4_weeks": float(
            four_week.loc[
                four_week["modell"].eq("customer_shape"),
                "wape_shape",
            ].iloc[0]
        ),
        "weather_wape_4_weeks": float(
            four_week.loc[
                four_week["modell"].eq("weather_shape"),
                "wape_shape",
            ].iloc[0]
        ),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--latitude", type=float, default=DEFAULT_LATITUDE)
    parser.add_argument("--longitude", type=float, default=DEFAULT_LONGITUDE)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    result = run_weather_experiment(
        latitude=args.latitude,
        longitude=args.longitude,
        refresh=args.refresh,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
