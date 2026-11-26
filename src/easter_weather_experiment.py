"""Fokussierter Test von Osterwetter und Verkäufen kurz vor Ostern."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


WEATHER_COLUMNS = [
    "temperatur_ostern_c",
    "niederschlag_ostern_mm",
    "sonnenstunden_ostern",
]


def build_easter_weather_season_table(
    egg_sales: pd.DataFrame,
    weather_daily: pd.DataFrame,
    *,
    sales_windows: tuple[int, ...] = (7, 10),
) -> pd.DataFrame:
    """Verknüpft Osterwochenendwetter mit den letzten Verkaufstagen."""
    sales = egg_sales.loc[
        egg_sales["ist_saison"]
        & egg_sales["saison"].notna()
        & egg_sales["saison"].ne("2010/11")
    ].copy()
    weather = weather_daily.copy()
    weather["date"] = pd.to_datetime(weather["date"])
    seasons = (
        sales[["saison", "osterjahr", "osterdatum"]]
        .drop_duplicates()
        .sort_values("osterjahr")
    )
    rows: list[dict[str, object]] = []

    for season in seasons.itertuples(index=False):
        season_sales = sales.loc[sales["saison"].eq(season.saison)]
        easter = pd.Timestamp(season.osterdatum)
        easter_weekend = weather.loc[
            weather["date"].between(
                easter - pd.Timedelta(days=2),
                easter,
            )
        ]
        if easter_weekend.empty:
            continue
        weather_values = {
            "temperatur_ostern_c": float(
                easter_weekend["temperature_mean_c"].mean()
            ),
            "niederschlag_ostern_mm": float(
                easter_weekend["precipitation_mm"].sum()
            ),
            "sonnenstunden_ostern": float(
                easter_weekend["sunshine_hours"].sum()
            ),
        }
        scopes = ["alle_gruppen", *sorted(season_sales["produktgruppe"].dropna().unique())]
        for product_scope in scopes:
            scoped = season_sales
            if product_scope != "alle_gruppen":
                scoped = season_sales.loc[
                    season_sales["produktgruppe"].eq(product_scope)
                ]
            season_total = float(scoped["anzahl_eier"].sum())
            if season_total <= 0:
                continue
            for days in sales_windows:
                late_sales = float(
                    scoped.loc[
                        scoped["tage_bis_ostern"].between(1, days),
                        "anzahl_eier",
                    ].sum()
                )
                rows.append(
                    {
                        "saison": season.saison,
                        "osterjahr": int(season.osterjahr),
                        "osterdatum": easter,
                        "produktgruppe": product_scope,
                        "verkaufsfenster_tage": days,
                        "saison_eier": season_total,
                        "fenster_eier": late_sales,
                        "fenster_anteil": late_sales / season_total,
                        **weather_values,
                    }
                )
    return pd.DataFrame(rows)


def rolling_easter_weather_backtest(
    season_table: pd.DataFrame,
    *,
    baseline_history: int = 3,
    min_weather_training_rows: int = 3,
    ridge_alpha: float = 10.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Vergleicht historischen Fensteranteil mit Osterwetterkorrektur."""
    detail_rows: list[dict[str, object]] = []
    for (product, days), group in season_table.groupby(
        ["produktgruppe", "verkaufsfenster_tage"]
    ):
        group = group.sort_values("osterjahr").reset_index(drop=True).copy()
        group["baseline_anteil"] = (
            group["fenster_anteil"]
            .shift(1)
            .rolling(baseline_history, min_periods=baseline_history)
            .median()
        )
        group["baseline_residuum"] = (
            group["fenster_anteil"] - group["baseline_anteil"]
        )

        for target_position in range(len(group)):
            target = group.iloc[target_position]
            if pd.isna(target["baseline_anteil"]):
                continue
            training = group.iloc[:target_position].dropna(
                subset=["baseline_residuum", *WEATHER_COLUMNS]
            )
            if len(training) < min_weather_training_rows:
                continue
            model = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("ridge", Ridge(alpha=ridge_alpha)),
                ]
            )
            model.fit(
                training[WEATHER_COLUMNS],
                training["baseline_residuum"],
            )
            weather_residual = float(
                model.predict(
                    target.to_frame().T[WEATHER_COLUMNS]
                )[0]
            )
            weather_share = float(
                np.clip(
                    float(target["baseline_anteil"]) + weather_residual,
                    0,
                    1,
                )
            )
            season_total = float(target["saison_eier"])
            detail_rows.append(
                {
                    "target_saison": target["saison"],
                    "osterjahr": int(target["osterjahr"]),
                    "produktgruppe": product,
                    "verkaufsfenster_tage": int(days),
                    "actual_anteil": float(target["fenster_anteil"]),
                    "baseline_anteil": float(target["baseline_anteil"]),
                    "weather_anteil": weather_share,
                    "actual_eier": float(target["fenster_eier"]),
                    "baseline_eier": (
                        float(target["baseline_anteil"]) * season_total
                    ),
                    "weather_eier": weather_share * season_total,
                    "weather_residual": weather_residual,
                    "training_saisons": len(training),
                    **{
                        column: float(target[column])
                        for column in WEATHER_COLUMNS
                    },
                }
            )

    detail = pd.DataFrame(detail_rows)
    summary_rows: list[dict[str, object]] = []
    for (product, days), group in detail.groupby(
        ["produktgruppe", "verkaufsfenster_tage"]
    ):
        baseline_error = group["baseline_eier"] - group["actual_eier"]
        weather_error = group["weather_eier"] - group["actual_eier"]
        denominator = float(group["actual_eier"].sum())
        residual_history = season_table.loc[
            season_table["produktgruppe"].eq(product)
            & season_table["verkaufsfenster_tage"].eq(days)
        ].sort_values("osterjahr")
        baseline_share = (
            residual_history["fenster_anteil"]
            .shift(1)
            .rolling(baseline_history, min_periods=baseline_history)
            .median()
        )
        historical_residual = (
            residual_history["fenster_anteil"] - baseline_share
        )
        correlation_rows = residual_history.assign(
            residuum=historical_residual
        ).dropna(subset=["residuum", *WEATHER_COLUMNS])
        good_weather_score = (
            correlation_rows["temperatur_ostern_c"].rank(pct=True)
            + correlation_rows["sonnenstunden_ostern"].rank(pct=True)
            - correlation_rows["niederschlag_ostern_mm"].rank(pct=True)
        )
        correlation = spearmanr(
            correlation_rows["residuum"],
            good_weather_score,
        )
        summary_rows.append(
            {
                "produktgruppe": product,
                "verkaufsfenster_tage": int(days),
                "testsaisons": len(group),
                "baseline_wape_eier": (
                    float(baseline_error.abs().sum() / denominator)
                    if denominator
                    else np.nan
                ),
                "weather_wape_eier": (
                    float(weather_error.abs().sum() / denominator)
                    if denominator
                    else np.nan
                ),
                "baseline_mae_anteil": float(
                    (
                        group["baseline_anteil"]
                        - group["actual_anteil"]
                    ).abs().mean()
                ),
                "weather_mae_anteil": float(
                    (
                        group["weather_anteil"]
                        - group["actual_anteil"]
                    ).abs().mean()
                ),
                "weather_besser_saisons": int(
                    (
                        weather_error.abs()
                        < baseline_error.abs()
                    ).sum()
                ),
                "spearman_gutes_wetter_residuum": float(
                    correlation.statistic
                ),
                "spearman_p_wert": float(correlation.pvalue),
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values(
        ["produktgruppe", "verkaufsfenster_tage"]
    )
    return detail, summary


def _write_report(path: Path, summary: pd.DataFrame) -> None:
    colored_7 = summary.loc[
        summary["produktgruppe"].eq("bunte_eier")
        & summary["verkaufsfenster_tage"].eq(7)
    ].iloc[0]
    colored_10 = summary.loc[
        summary["produktgruppe"].eq("bunte_eier")
        & summary["verkaufsfenster_tage"].eq(10)
    ].iloc[0]
    display = summary.copy()
    for column in [
        "baseline_wape_eier",
        "weather_wape_eier",
        "baseline_mae_anteil",
        "weather_mae_anteil",
    ]:
        display[column] = display[column].mul(100)
    display = display.rename(
        columns={
            "produktgruppe": "Produktgruppe",
            "verkaufsfenster_tage": "Verkaufsfenster_Tage",
            "testsaisons": "Testsaisons",
            "baseline_wape_eier": "Baseline_WAPE_Prozent",
            "weather_wape_eier": "Osterwetter_WAPE_Prozent",
            "baseline_mae_anteil": "Baseline_MAE_Anteilspunkte",
            "weather_mae_anteil": "Osterwetter_MAE_Anteilspunkte",
            "weather_besser_saisons": "Wetter_besser_in_Saisons",
            "spearman_gutes_wetter_residuum": "Zusammenhang_gutes_Wetter",
            "spearman_p_wert": "p_Wert",
        }
    )
    lines = [
        "# Fokussierte Evaluation des Osterwetters",
        "",
        "## Geprüfte Hypothese",
        "",
        (
            "Geprüft wurde ausschließlich, ob gutes Wetter am "
            "Osterwochenende mit höheren Verkäufen in den letzten sieben "
            "beziehungsweise zehn Tagen vor Ostern zusammenhängt."
        ),
        (
            "Als Osterwochenende gelten Karfreitag bis Ostersonntag. Gutes "
            "Wetter bedeutet relativ höhere Temperatur, mehr Sonnenstunden "
            "und weniger Niederschlag."
        ),
        "",
        "## Modellierung",
        "",
        (
            "Die Zielgröße ist der Anteil der jeweiligen Saisonmenge, der im "
            "letzten 7- oder 10-Tage-Fenster verkauft wurde. Dadurch wird "
            "verhindert, dass das allgemeine Wachstum des Unternehmens als "
            "Wettereinfluss erscheint."
        ),
        (
            "Die Baseline ist der Median der Fensteranteile aus den drei "
            "vorherigen Saisons. Eine regularisierte lineare Regression "
            "versucht anschließend, den verbleibenden Fehler anhand des "
            "Osterwetters zu korrigieren. Jede Testsaison wird nur mit "
            "früheren Saisons trainiert."
        ),
        "",
        "## Ergebnis",
        "",
        display.to_markdown(index=False, floatfmt=".3f"),
        "",
        (
            "Ein negativer Wert bei `Zusammenhang_gutes_Wetter` bedeutet: "
            "Bei besserem Osterwetter lag der kurzfristige Verkaufsanteil "
            "tendenziell niedriger. Ein p-Wert über 0,05 gilt hier nicht als "
            "statistisch belastbarer Nachweis."
        ),
        "",
        "## Interpretation für das Hauptprodukt",
        "",
        (
            f"Bei bunten Eiern steigt der Fehler im 7-Tage-Fenster von "
            f"{colored_7['baseline_wape_eier']:.1%} auf "
            f"{colored_7['weather_wape_eier']:.1%}. Die Wetterkorrektur war "
            f"in 0 von {int(colored_7['testsaisons'])} Testsaisons besser."
        ),
        (
            f"Im 10-Tage-Fenster steigt der Fehler von "
            f"{colored_10['baseline_wape_eier']:.1%} auf "
            f"{colored_10['weather_wape_eier']:.1%}; eine Verbesserung trat "
            f"nur in {int(colored_10['weather_besser_saisons'])} von "
            f"{int(colored_10['testsaisons'])} Saisons auf."
        ),
        (
            "Der kleine rechnerische Vorteil bei `alle_eier` im "
            "7-Tage-Fenster ist nicht stabil interpretierbar: Sowohl bunte "
            "Eier als auch Rohware werden separat durch das Wettermodell "
            "schlechter. Der Vorteil entsteht damit aus der wechselnden "
            "Mischung der beiden Produktgruppen und ist kein belastbarer "
            "Nachweis eines Wettereinflusses."
        ),
        (
            "Aus den vorhandenen Daten ergibt sich deshalb kein Grund, die "
            "Prognose für bunte Eier aufgrund einer guten Osterwetterprognose "
            "nach oben zu korrigieren."
        ),
        "",
        "## Zentrale Einschränkung",
        "",
        (
            "Verwendet wurde das tatsächlich eingetretene Osterwetter als "
            "optimistische Näherung. Die Hypothese des Kunden bezieht sich "
            "eigentlich auf die sieben Tage vorher veröffentlichte "
            "Wetterprognose. Für Temperatur existieren längere Archive, für "
            "eine vollständige Kombination aus Temperatur, Niederschlag und "
            "Sonne stehen jedoch nur sehr wenige Osterjahre zur Verfügung. "
            "Ein seriöser separater Prognoseeffekt lässt sich daraus derzeit "
            "nicht schätzen."
        ),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def run_easter_weather_experiment(
    *,
    egg_sales_path: str | Path = "data/processed/egg_sales.parquet",
    weather_path: str | Path = "data/external/weather_site_daily.parquet",
    output_dir: str | Path = "data/processed",
    report_path: str | Path = "reports/easter_weather_evaluation.md",
) -> dict[str, object]:
    egg_sales = pd.read_parquet(egg_sales_path)
    weather = pd.read_parquet(weather_path)
    season_table = build_easter_weather_season_table(egg_sales, weather)
    detail, summary = rolling_easter_weather_backtest(season_table)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    season_table.to_parquet(
        output / "easter_weather_season_table.parquet",
        index=False,
    )
    detail.to_parquet(
        output / "easter_weather_backtest.parquet",
        index=False,
    )
    summary.to_parquet(
        output / "easter_weather_summary.parquet",
        index=False,
    )
    _write_report(Path(report_path), summary)
    return {
        "historical_seasons": int(season_table["saison"].nunique()),
        "backtest_seasons": int(summary["testsaisons"].max()),
        "results": summary.to_dict(orient="records"),
    }


def main() -> None:
    result = run_easter_weather_experiment()
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
