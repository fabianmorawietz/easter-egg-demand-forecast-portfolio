"""Prognosepipeline: Welcher große Kunde bestellt wann wie viel?

Für jede Produktgruppe laufen vier Bausteine nacheinander, jeweils mit einem
zeitkorrekten Rücktest über die vergangenen Saisons:

1. Rangliste: die k umsatzstärksten Kunden (``src.customer_ranking``)
2. Saisonmenge: einfache Regeln und lernende Verfahren (``src.evaluation``)
3. Bestellzeitpunkte: verschiedene Bestellkurven (``src.order_timing``)
4. Anpassung während der Saison: Verfahren je Saisonphase
   (``src.season_update``)

Welches Verfahren gewinnt, entscheidet ``src.model_selection`` nach festen,
nachvollziehbaren Regeln. Mit den gewählten Verfahren wird anschließend die
kommende Saison prognostiziert. ``src.forecast_report`` erklärt alle Schritte
in einem Bericht.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.business_rules import load_business_rules
from src.customer_ranking import (
    RankingMethod,
    choose_ranking_method,
    describe_method,
    key_customers_by_season,
    nested_ranking_selection,
    rank_customers,
    rolling_ranking_backtest,
)
from src.evaluation import (
    DEFAULT_QUANTITY_MODEL,
    QUANTITY_MODELS,
    quantity_forecasts,
    rolling_quantity_backtest,
    training_rows,
)
from src.feature_engineering import (
    build_customer_season_panel,
    build_customer_week_panel,
    next_season,
    season_sort_key,
)
from src.model_catalog import (
    QUANTITY_MODEL_INFO,
    SHAPE_MODEL_INFO,
    UPDATE_METHOD_INFO,
    label,
)
from src.model_selection import ModelChoice, choose_model, wape
from src.order_timing import (
    DEFAULT_SHAPE_MODEL,
    SELECTION_RESOLUTION_WEEKS,
    SHAPE_MODELS,
    forecast_profiles,
    rolling_shape_backtest,
    season_bounds,
    season_week_panel,
    shape_error_summary,
    shape_forecasts,
    window_order_frequency,
)
from src.season_update import (
    DEFAULT_UPDATE_METHOD,
    PHASES,
    UPDATE_METHODS,
    interval_factors,
    rolling_update_backtest,
)


FIRST_TARGET_SEASON = "2016/17"
PRIOR_INTERVAL_QUANTILES = (0.10, 0.90)


def artifact_path(output_dir: Path, stem: str, produktgruppe: str, suffix: str = ".parquet") -> Path:
    """Hängt die Produktgruppe an einen Artefaktnamen an.

    Jede Produktgruppe wird eigenständig prognostiziert und schreibt deshalb
    einen eigenen Satz Artefakte.
    """
    return output_dir / f"{stem}__{produktgruppe}{suffix}"


@dataclass
class GroupAnalysis:
    """Alle Zwischenergebnisse einer Produktgruppe, für Artefakte und Bericht."""

    produktgruppe: str
    k: int
    source_season: str
    target_season: str
    customer_season: pd.DataFrame
    customer_week: pd.DataFrame
    ranking_detail: pd.DataFrame
    ranking_nested: pd.DataFrame
    ranking_method: RankingMethod
    ranking_reason: str
    quantity_detail: pd.DataFrame
    quantity_learned: pd.DataFrame
    quantity_choice: ModelChoice
    shape_detail: pd.DataFrame
    shape_choice: ModelChoice
    shape_errors: pd.DataFrame
    update_detail: pd.DataFrame
    update_choices: dict[str, ModelChoice]
    update_intervals: pd.DataFrame
    forecast: pd.DataFrame
    weekly_forecast: pd.DataFrame
    window_forecast: pd.DataFrame
    learned_weights: dict[str, float]
    summary: dict[str, object]


def _backtest_seasons(customer_season: pd.DataFrame) -> list[str]:
    seasons = sorted(
        customer_season.loc[customer_season["target_observed"], "saison"].unique(),
        key=season_sort_key,
    )
    return [
        season
        for season in seasons[1:]
        if season_sort_key(season) >= season_sort_key(FIRST_TARGET_SEASON)
    ]


def _ratio_factors(actual: pd.Series, forecast: pd.Series) -> tuple[float, float]:
    """Spanne aus dem Verhältnis Ist zu Prognose in den Testsaisons.

    Die Faktoren bedeuten: In acht von zehn vergangenen Fällen lag das Ist
    zwischen unterer und oberer Grenze mal Prognose.
    """
    usable = forecast > 0
    ratio = (actual[usable] / forecast[usable]).clip(0, 10)
    if ratio.empty:
        return 0.0, 2.0
    lower, upper = PRIOR_INTERVAL_QUANTILES
    return float(ratio.quantile(lower)), float(ratio.quantile(upper))


def _window_forecast(
    weekly: pd.DataFrame,
    frequency: pd.DataFrame,
    target_season: str,
    history_count: int,
) -> pd.DataFrame:
    """Fasst die Wochenprognose zu Vierwochenfenstern mit Kalenderdaten zusammen."""
    rules = load_business_rules()
    season_start, easter = season_bounds(target_season)
    last_selling_day = easter - pd.Timedelta(days=int(rules["last_selling_day_offset_days"]))
    windows = (
        weekly.assign(zeitblock=weekly["wochen_bis_ostern"] // SELECTION_RESOLUTION_WEEKS)
        .groupby(["kundennummer", "saison", "zeitblock", "kurve"], as_index=False)[
            ["anteil_saisonmenge", "forecast_eier"]
        ]
        .sum()
    )
    lower_days = windows["zeitblock"] * SELECTION_RESOLUTION_WEEKS * 7
    upper_days = lower_days + SELECTION_RESOLUTION_WEEKS * 7 - 1
    windows["zeitfenster_von"] = (
        easter - pd.to_timedelta(upper_days, unit="D")
    ).clip(lower=season_start)
    # Nach Gründonnerstag wird nichts mehr verkauft; das letzte Fenster endet dort.
    windows["zeitfenster_bis"] = (
        easter - pd.to_timedelta(lower_days, unit="D")
    ).clip(upper=last_selling_day)
    windows = windows.merge(
        frequency[["kundennummer", "zeitblock", "saisons_mit_bestellung"]],
        on=["kundennummer", "zeitblock"],
        how="left",
    )
    windows["saisons_mit_bestellung"] = windows["saisons_mit_bestellung"].fillna(0).astype(int)
    windows["saisons_betrachtet"] = history_count
    return windows.sort_values(["kundennummer", "zeitblock"], ascending=[True, False])


def analyze_group(
    egg_sales: pd.DataFrame,
    produktgruppe: str,
    k: int,
) -> GroupAnalysis:
    """Führt alle Rücktests einer Produktgruppe aus und prognostiziert die nächste Saison."""
    group_sales = egg_sales.loc[egg_sales["produktgruppe"].eq(produktgruppe)]
    if group_sales.empty:
        raise ValueError(f"Produktgruppe {produktgruppe} kommt in den Verkäufen nicht vor.")
    observed = sorted(
        group_sales.loc[group_sales["ist_saison"], "saison"].dropna().unique(),
        key=season_sort_key,
    )
    source_season = observed[-1]
    target_season = next_season(source_season)

    customer_season = build_customer_season_panel(
        egg_sales,
        forecast_season=target_season,
        produktgruppe=produktgruppe,
    )
    customer_week = build_customer_week_panel(egg_sales, produktgruppe=produktgruppe)
    calendar_week = season_week_panel(egg_sales, produktgruppe)
    backtest_seasons = _backtest_seasons(customer_season)

    # 1. Wer sind die größten Kunden?
    ranking_detail = rolling_ranking_backtest(customer_season, k, FIRST_TARGET_SEASON)
    ranking_nested = nested_ranking_selection(ranking_detail)
    ranking_method, ranking_reason = choose_ranking_method(ranking_detail)
    keys = key_customers_by_season(customer_season, backtest_seasons, k, ranking_method)

    # 2. Wie viel bestellen sie in der Saison?
    quantity_detail, quantity_learned = rolling_quantity_backtest(customer_season, keys)
    quantity_columns = [f"forecast_{model}" for model in QUANTITY_MODELS]
    quantity_choice = choose_model(
        quantity_detail,
        quantity_columns,
        "actual_eier",
        f"forecast_{DEFAULT_QUANTITY_MODEL}",
        labeler=lambda name: label(QUANTITY_MODEL_INFO, name),
    )
    quantity_detail["forecast_zeitkorrekt"] = quantity_choice.nested.forecast.to_numpy()
    quantity_detail["modell_zeitkorrekt"] = quantity_detail["target_saison"].map(
        quantity_choice.nested.choices.set_index("target_saison")["gewaehltes_modell"]
    )
    # Die Vorabprognose, mit der alle weiteren Schritte rechnen: Bleibt es beim
    # Standard, ist es dessen Rücktestprognose; nach einem Wechsel die der
    # zeitkorrekten Auswahl. So passen alle Fehlerangaben zum erwarteten Fehler.
    quantity_detail["forecast_vorab"] = (
        quantity_detail[quantity_choice.default]
        if quantity_choice.model == quantity_choice.default
        else quantity_detail["forecast_zeitkorrekt"]
    ).astype(float)
    quantity_model = quantity_choice.model.removeprefix("forecast_")

    # 3. Wann bestellen sie?
    shape_detail = rolling_shape_backtest(customer_week, calendar_week, keys)
    shape_blocks = shape_forecasts(shape_detail, resolution=SELECTION_RESOLUTION_WEEKS)
    shape_blocks = shape_blocks.loc[
        shape_blocks.groupby(["target_saison", "kundennummer"])["actual_eier"].transform("sum") > 0
    ]
    shape_choice = choose_model(
        shape_blocks,
        [f"forecast_{model}" for model in SHAPE_MODELS],
        "actual_eier",
        f"forecast_{DEFAULT_SHAPE_MODEL}",
        labeler=lambda name: label(SHAPE_MODEL_INFO, name),
    )
    shape_model = shape_choice.model.removeprefix("forecast_")
    quantity_totals = quantity_detail.set_index(["target_saison", "kundennummer"])[
        "forecast_vorab"
    ]
    shape_errors = pd.concat(
        [
            shape_error_summary(shape_detail).assign(messung="nur_zeitpunkt"),
            shape_error_summary(shape_detail, totals=quantity_totals).assign(
                messung="menge_und_zeitpunkt"
            ),
        ],
        ignore_index=True,
    )

    # 4. Wie passt sich die Prognose während der Saison an?
    priors = quantity_detail[["target_saison", "kundennummer"]].assign(
        vorabprognose=quantity_detail["forecast_vorab"]
    )
    update_detail = rolling_update_backtest(shape_detail, shape_model, priors)
    update_choices = {}
    for phase in PHASES:
        phase_rows = update_detail.loc[update_detail["phase"].eq(phase)]
        update_choices[phase] = choose_model(
            phase_rows,
            [f"rest_{method}" for method in UPDATE_METHODS],
            "actual_restmenge",
            f"rest_{DEFAULT_UPDATE_METHOD}",
            labeler=lambda name: label(UPDATE_METHOD_INFO, name),
        )
    method_by_phase = {
        phase: choice.model.removeprefix("rest_") for phase, choice in update_choices.items()
    }
    update_detail["verfahren"] = update_detail["phase"].map(method_by_phase)
    update_detail["gesamt_gewaehlt"] = np.select(
        [update_detail["verfahren"].eq(method) for method in UPDATE_METHODS],
        [update_detail[f"gesamt_{method}"] for method in UPDATE_METHODS],
        default=np.nan,
    )
    update_intervals = interval_factors(update_detail, method_by_phase)

    # 5. Prognose der kommenden Saison mit den gewählten Verfahren.
    selection = rank_customers(customer_season, target_season, k, ranking_method)
    target_rows = customer_season.loc[
        customer_season["saison"].eq(target_season)
        & customer_season["kundennummer"].isin(selection["kundennummer"])
    ].copy()
    forecasts, learned_weights = quantity_forecasts(
        training_rows(customer_season, target_season),
        target_rows,
    )
    forecast = pd.concat(
        [target_rows[["kundennummer", "saison", "eier_lag1", "eier_lag2", "eier_lag3"]], forecasts],
        axis=1,
    )
    forecast["kundennummer"] = forecast["kundennummer"].astype("string")
    forecast = selection.merge(forecast, on="kundennummer", how="left")
    forecast["ausgewaehltes_modell"] = quantity_model
    forecast["forecast_eier"] = (
        forecast[f"forecast_{quantity_model}"].astype(float).round().astype("Int64")
    )
    lower_factor, upper_factor = _ratio_factors(
        quantity_detail["actual_eier"],
        quantity_detail["forecast_vorab"],
    )
    forecast["forecast_untere_grenze"] = (
        forecast["forecast_eier"].astype(float).mul(lower_factor).round().astype("Int64")
    )
    forecast["forecast_obere_grenze"] = (
        forecast["forecast_eier"].astype(float).mul(upper_factor).round().astype("Int64")
    )
    active_history = (
        customer_season.loc[
            customer_season["target_observed"]
            & customer_season["active"]
            & (customer_season["osterjahr"] < season_sort_key(target_season))
        ]
        .groupby("kundennummer")["saison"]
        .nunique()
    )
    forecast["aktive_saisons_bisher"] = (
        forecast["kundennummer"].map(active_history).fillna(0).astype(int)
    )
    # Kompatibilität mit älteren Auswertungen, die Rang und Segment so benennen.
    forecast["prior_rank"] = forecast["rang"]
    forecast["kundensegment"] = forecast["kundentyp"]

    weekly = forecast_profiles(
        customer_week,
        calendar_week,
        selection,
        target_season,
        shape_model,
        shape_detail,
    )
    weekly = weekly.merge(
        forecast[["kundennummer", "forecast_eier"]], on="kundennummer", how="left"
    )
    weekly["forecast_eier"] = weekly["anteil_saisonmenge"] * weekly["forecast_eier"].astype(float)
    frequency = window_order_frequency(
        customer_week,
        pd.Index(selection["kundennummer"]),
        target_season,
    )
    windows = _window_forecast(
        weekly,
        frequency,
        target_season,
        history_count=min(3, len(observed)),
    )

    analysis = GroupAnalysis(
        produktgruppe=produktgruppe,
        k=k,
        source_season=source_season,
        target_season=target_season,
        customer_season=customer_season,
        customer_week=customer_week,
        ranking_detail=ranking_detail,
        ranking_nested=ranking_nested,
        ranking_method=ranking_method,
        ranking_reason=ranking_reason,
        quantity_detail=quantity_detail,
        quantity_learned=quantity_learned,
        quantity_choice=quantity_choice,
        shape_detail=shape_detail,
        shape_choice=shape_choice,
        shape_errors=shape_errors,
        update_detail=update_detail,
        update_choices=update_choices,
        update_intervals=update_intervals,
        forecast=forecast,
        weekly_forecast=weekly,
        window_forecast=windows,
        learned_weights=learned_weights,
        summary={},
    )
    analysis.summary = summarize_analysis(analysis, lower_factor, upper_factor)
    return analysis


def summarize_analysis(
    analysis: GroupAnalysis,
    lower_factor: float,
    upper_factor: float,
) -> dict[str, object]:
    """Kennzahlen und Begründungen, die Dashboard und Bericht anzeigen."""
    quantity = analysis.quantity_detail
    seasonal_sums = quantity.groupby("target_saison")[
        ["actual_eier", "forecast_vorab"]
    ].sum()
    # Für die Summe aller Topkunden gleichen sich Einzelabweichungen aus. Ihre
    # Spanne wird deshalb aus den Summen der Testsaisons abgeleitet.
    sum_lower, sum_upper = _ratio_factors(
        seasonal_sums["actual_eier"],
        seasonal_sums["forecast_vorab"],
    )
    candidates = analysis.ranking_detail.loc[analysis.ranking_detail["kandidat"]]
    chosen_ranking = candidates.loc[candidates["methode"].eq(analysis.ranking_method.name)]
    shape_model = analysis.shape_choice.model.removeprefix("forecast_")
    shape_errors = analysis.shape_errors.set_index(["messung", "modell", "aufloesung_wochen"])["wape"]
    expected_quantity_wape = analysis.quantity_choice.wape_expected
    update = {}
    for phase, choice in analysis.update_choices.items():
        update[phase] = {
            "verfahren": choice.model.removeprefix("rest_"),
            "begruendung": choice.reason,
            "wape_restmenge_standard": choice.wape_default,
            "wape_restmenge_zeitkorrekt": choice.wape_nested,
            "wape_restmenge_gewaehlt": choice.wape_chosen,
            "wape_restmenge_erwartet": choice.wape_expected,
        }
    forecast = analysis.forecast
    forecast_sum = float(forecast["forecast_eier"].fillna(0).sum())
    return {
        "produktgruppe": analysis.produktgruppe,
        "k": analysis.k,
        "source_season": analysis.source_season,
        "target_season": analysis.target_season,
        "testsaisons": int(quantity["target_saison"].nunique()),
        "testfaelle": int(len(quantity)),
        "rangliste": {
            "methode": analysis.ranking_method.name,
            "beschreibung": describe_method(analysis.ranking_method),
            "ist_standardregel": analysis.ranking_method == RankingMethod(),
            "neu": analysis.ranking_method.neu,
            "schwankend": analysis.ranking_method.schwankend,
            "stabil": analysis.ranking_method.stabil,
            "begruendung": analysis.ranking_reason,
            "abdeckung": float(chosen_ranking["abdeckung"].mean()),
            "abdeckung_bestmoeglich": float(chosen_ranking["abdeckung_bestmoeglich"].mean()),
            "treffer_topk": float(chosen_ranking["treffer_topk"].mean()),
            "abdeckung_zeitkorrekt": float(analysis.ranking_nested["abdeckung"].mean()),
        },
        "menge": {
            "modell": analysis.quantity_choice.model.removeprefix("forecast_"),
            "begruendung": analysis.quantity_choice.reason,
            "wape_standard": analysis.quantity_choice.wape_default,
            "wape_zeitkorrekt": analysis.quantity_choice.wape_nested,
            "wape_erwartet": expected_quantity_wape,
            "wape_gewaehlt_im_nachhinein": analysis.quantity_choice.wape_chosen,
            "bestes_im_nachhinein": analysis.quantity_choice.best_in_hindsight.removeprefix("forecast_"),
            "wape_bestes_im_nachhinein": analysis.quantity_choice.wape_best_in_hindsight,
            "wape_summe_topk": wape(
                seasonal_sums["actual_eier"], seasonal_sums["forecast_vorab"]
            ),
            "anteil_kunden_ohne_kauf": float((~quantity["actual_active"]).mean()),
            # Ohne Vorsprung vor der Nullprognose sind Einzelkundenzahlen
            # keine Entscheidungsgrundlage.
            "nicht_belastbar": bool(expected_quantity_wape >= 1.0),
            "spanne_faktor_unten": lower_factor,
            "spanne_faktor_oben": upper_factor,
        },
        "zeitpunkt": {
            "modell": shape_model,
            "begruendung": analysis.shape_choice.reason,
            "wape_4_wochen": float(shape_errors.get(("nur_zeitpunkt", shape_model, 4), np.nan)),
            "wape_2_wochen": float(shape_errors.get(("nur_zeitpunkt", shape_model, 2), np.nan)),
            "wape_1_woche": float(shape_errors.get(("nur_zeitpunkt", shape_model, 1), np.nan)),
            "wape_menge_und_zeitpunkt_4_wochen": float(
                shape_errors.get(("menge_und_zeitpunkt", shape_model, 4), np.nan)
            ),
            "wape_zeitkorrekt": analysis.shape_choice.wape_nested,
            "wape_erwartet": analysis.shape_choice.wape_expected,
        },
        "anpassung": update,
        "gelernte_gewichte": analysis.learned_weights,
        "prognose": {
            "kunden": int(len(forecast)),
            "summe_eier": int(forecast_sum),
            "summe_untere_grenze": int(round(forecast_sum * sum_lower)),
            "summe_obere_grenze": int(round(forecast_sum * sum_upper)),
        },
    }


def write_artifacts(analysis: GroupAnalysis, output_dir: str | Path) -> None:
    """Speichert alle Ergebnisse einer Produktgruppe lokal als Parquet und JSON."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    group = analysis.produktgruppe
    season_tag = analysis.target_season.replace("/", "_")
    frames = {
        "customer_season_eggs": analysis.customer_season,
        "customer_week_eggs": analysis.customer_week,
        "key_customer_ranking_backtest": analysis.ranking_detail,
        "key_customer_backtest": analysis.quantity_detail,
        "key_customer_shape_backtest": analysis.shape_detail,
        "key_customer_update_backtest": analysis.update_detail,
        "key_customer_update_intervals": analysis.update_intervals,
        f"key_customer_forecast_{season_tag}": analysis.forecast,
        f"key_customer_weekly_forecast_{season_tag}": analysis.weekly_forecast,
        f"key_customer_4week_forecast_{season_tag}": analysis.window_forecast,
    }
    for stem, frame in frames.items():
        frame.to_parquet(artifact_path(output, stem, group), index=False)
    artifact_path(output, "key_customer_model_evaluation", group, ".json").write_text(
        json.dumps(analysis.summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def run_forecast_pipeline(
    egg_sales_path: str | Path,
    output_dir: str | Path,
    report_path: str | Path,
    k: int,
    produktgruppen: list[str],
) -> list[GroupAnalysis]:
    from src.forecast_report import write_report

    egg_sales = pd.read_parquet(egg_sales_path)
    analyses = [analyze_group(egg_sales, group, k) for group in produktgruppen]
    for analysis in analyses:
        write_artifacts(analysis, output_dir)
    write_report(analyses, Path(report_path))
    return analyses


def main() -> None:
    rules = load_business_rules()
    parser = argparse.ArgumentParser(
        description="Testet Prognoseverfahren und prognostiziert die größten Kunden."
    )
    parser.add_argument("--egg-sales", default="data/processed/egg_sales.parquet")
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument(
        "--report",
        default="reports/key_customer_model_comparison.md",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=int(rules["key_customer_count"]),
        help="Anzahl der umsatzstärksten Kunden je Produktgruppe.",
    )
    parser.add_argument(
        "--produktgruppe",
        action="append",
        help=(
            "Produktgruppe aus config/business_rules.json. Mehrfach angebbar; "
            "ohne Angabe laufen alle konfigurierten Prognosegruppen."
        ),
    )
    args = parser.parse_args()
    groups = args.produktgruppe or list(rules["forecast_product_groups"])
    analyses = run_forecast_pipeline(
        args.egg_sales,
        args.output_dir,
        args.report,
        args.k,
        groups,
    )
    print(json.dumps([analysis.summary for analysis in analyses], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
