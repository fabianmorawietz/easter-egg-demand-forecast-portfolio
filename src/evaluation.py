"""Zeitlich korrekte Backtests für Kunden- und Bestellverlaufsmodelle."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.feature_engineering import season_sort_key, select_key_customers
from src.models import (
    baseline_quantity_predictions,
    fit_activity_model,
    fit_conditional_quantity_model,
    fit_learned_weights,
    fit_median_boosting,
    historical_activity_probability,
    predict_activity_probability,
    predict_conditional_quantity,
    predict_learned_weights,
    predict_median_boosting,
)
from src.preprocessing import easter_sunday


# Kandidaten für die Saisonmenge, sortiert von einfach nach aufwendig. Die
# Reihenfolge ist fachlich bedeutsam: Bei praktisch gleicher Genauigkeit
# gewinnt das weiter vorn stehende, also einfachere Verfahren.
BASELINE_QUANTITY_MODELS = [
    "letzte_saison",
    "mittel_3",
    "median_3",
    "gewichtete_3",
    "kombination_regeln",
    "gedaempfter_trend",
    "segmentierte_regel",
    "gewichtet_mit_marktwachstum",
]
RULE_QUANTITY_MODELS = [*BASELINE_QUANTITY_MODELS, "historisch_x_gewichtet"]
LEARNED_QUANTITY_MODELS = [
    "gelernte_gewichte",
    "pooled_aktiv",
    "pooled_erwartungswert",
    "boosting_median",
]
QUANTITY_MODELS = [*RULE_QUANTITY_MODELS, *LEARNED_QUANTITY_MODELS]
DEFAULT_QUANTITY_MODEL = "segmentierte_regel"


def quantity_forecasts(
    training: pd.DataFrame,
    target_rows: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Berechnet alle Mengenkandidaten für die Zielzeilen.

    ``training`` darf ausschließlich Saisons vor der Zielsaison enthalten. Neben
    den Prognosen wird festgehalten, was die lernenden Verfahren gelernt haben,
    damit der Bericht es offenlegen kann.
    """
    activity_model = fit_activity_model(training)
    quantity_model = fit_conditional_quantity_model(training)
    median_model = fit_median_boosting(training)
    weights = fit_learned_weights(training)

    baselines = baseline_quantity_predictions(target_rows)
    probability_logistic = predict_activity_probability(activity_model, target_rows)
    probability_history = historical_activity_probability(target_rows)
    conditional = predict_conditional_quantity(quantity_model, target_rows)

    forecasts = pd.DataFrame(index=target_rows.index)
    for model in BASELINE_QUANTITY_MODELS:
        forecasts[f"forecast_{model}"] = baselines[model].astype(float)
    forecasts["forecast_historisch_x_gewichtet"] = (
        probability_history.to_numpy() * baselines["gewichtete_3"].to_numpy()
    )
    forecasts["forecast_gelernte_gewichte"] = predict_learned_weights(
        weights,
        target_rows,
    )
    forecasts["forecast_pooled_aktiv"] = conditional
    forecasts["forecast_pooled_erwartungswert"] = probability_logistic * conditional
    forecasts["forecast_boosting_median"] = predict_median_boosting(
        median_model,
        target_rows,
    )
    forecasts["prob_active_historisch"] = probability_history.to_numpy()
    forecasts["prob_active_logistic"] = probability_logistic
    learned = {
        "gewicht_letzte_saison": float(weights[0]),
        "gewicht_vorletzte_saison": float(weights[1]),
        "gewicht_drittletzte_saison": float(weights[2]),
    }
    return forecasts, learned


def training_rows(customer_season: pd.DataFrame, target_season: str) -> pd.DataFrame:
    """Alle abgeschlossenen Kunden-Saisons vor der Zielsaison mit Vorgeschichte."""
    return customer_season.loc[
        customer_season["target_observed"]
        & (customer_season["osterjahr"] < season_sort_key(target_season))
        & (customer_season["tenure_saisons"] >= 1)
    ].copy()


def rolling_quantity_backtest(
    customer_season: pd.DataFrame,
    key_customers_by_season: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Testet alle Mengenmodelle Saison für Saison mit dem damaligen Wissen.

    ``key_customers_by_season`` enthält je Zielsaison die Rangliste, die nur aus
    Vorsaisons gebildet wurde. Zurück kommen die Einzelfälle sowie je Saison,
    welche Gewichte das lernende Gewichtsmodell gefunden hat.
    """
    observed = set(
        customer_season.loc[customer_season["target_observed"], "saison"]
    )
    folds: list[pd.DataFrame] = []
    learned_rows: list[dict[str, object]] = []
    for target, selection in key_customers_by_season.items():
        if target not in observed or selection.empty:
            continue
        training = training_rows(customer_season, target)
        test = customer_season.loc[
            customer_season["saison"].eq(target)
            & customer_season["kundennummer"].isin(selection["kundennummer"])
        ].copy()
        if test.empty or training["active"].nunique() < 2:
            continue

        forecasts, learned = quantity_forecasts(training, test)
        fold = test[["kundennummer", "saison", "active", "eier", "umsatz"]].rename(
            columns={
                "saison": "target_saison",
                "active": "actual_active",
                "eier": "actual_eier",
                "umsatz": "actual_umsatz",
            }
        )
        fold = pd.concat([fold, forecasts], axis=1)
        fold["forecast_nullprognose"] = 0.0
        fold = fold.merge(
            selection[["kundennummer", "rang", "kundentyp", "ranglistenwert"]],
            on="kundennummer",
            how="left",
        )
        folds.append(fold)
        learned_rows.append({"target_saison": target, **learned})

    if not folds:
        return pd.DataFrame(), pd.DataFrame()
    detail = pd.concat(folds, ignore_index=True)
    detail["kundennummer"] = detail["kundennummer"].astype("string")
    return detail, pd.DataFrame(learned_rows)


def _previous_season(seasons: list[str], season: str) -> str:
    position = seasons.index(season)
    if position == 0:
        raise ValueError(f"Keine Vorsaison für {season}")
    return seasons[position - 1]


def _season_max_week(season: str) -> int:
    easter_year = season_sort_key(season)
    start = pd.Timestamp(year=easter_year - 1, month=9, day=1)
    return int((easter_sunday(easter_year) - start).days // 7)


def _quantity_metrics(
    backtest: pd.DataFrame,
    prediction_column: str,
) -> dict[str, float]:
    actual = backtest["actual_eier"].to_numpy(dtype=float)
    predicted = backtest[prediction_column].to_numpy(dtype=float)
    error = predicted - actual
    denominator = actual.sum()
    return {
        "mae_eier": float(np.mean(np.abs(error))),
        "wape": float(np.abs(error).sum() / denominator) if denominator else np.nan,
        "bias_pct": float(error.sum() / denominator) if denominator else np.nan,
        "rmse_eier": float(np.sqrt(np.mean(np.square(error)))),
    }


def summarize_quantity_backtest(backtest: pd.DataFrame) -> pd.DataFrame:
    """Vergleicht Mengenmodelle auf allen historischen Topkunden-Fällen."""
    model_columns = [
        column
        for column in backtest.columns
        if column.startswith("forecast_")
    ]
    rows = []
    for column in model_columns:
        metrics = _quantity_metrics(backtest, column)
        top5 = _quantity_metrics(
            backtest.loc[backtest["prior_rank"] <= 5],
            column,
        )
        rows.append(
            {
                "modell": column.removeprefix("forecast_"),
                **metrics,
                "wape_prior_top5": top5["wape"],
            }
        )
    return pd.DataFrame(rows).sort_values("wape").reset_index(drop=True)


def summarize_activity_backtest(backtest: pd.DataFrame) -> pd.DataFrame:
    """Bewertet probabilistische Aktivitätsmodelle."""
    actual = backtest["actual_active"].astype(int)
    rows = []
    for column in [
        "prob_active_immer",
        "prob_active_historisch",
        "prob_active_logistic",
    ]:
        probability = backtest[column].clip(1e-6, 1 - 1e-6)
        inactive_actual = 1 - actual
        inactivity_probability = 1 - probability
        rows.append(
            {
                "modell": column.removeprefix("prob_active_"),
                "brier": brier_score_loss(actual, probability),
                "roc_auc_active": (
                    roc_auc_score(actual, probability)
                    if actual.nunique() > 1
                    else np.nan
                ),
                "average_precision_inactive": (
                    average_precision_score(
                        inactive_actual,
                        inactivity_probability,
                    )
                    if inactive_actual.sum() > 0
                    else np.nan
                ),
                "mittlere_prognose_aktiv": float(probability.mean()),
                "tatsaechliche_aktivquote": float(actual.mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("brier").reset_index(drop=True)


def rolling_customer_backtest(
    customer_season: pd.DataFrame,
    top_n: int = 25,
    first_target_season: str = "2016/17",
) -> pd.DataFrame:
    """Testet jede Zielsaison nur mit zu diesem Zeitpunkt bekannten Daten."""
    seasons = sorted(
        customer_season.loc[
            customer_season["target_observed"], "saison"
        ].unique(),
        key=season_sort_key,
    )
    # Die erste beobachtete Saison einer Produktgruppe kann kein Testziel sein,
    # weil ihr jede Vorsaison fehlt. Bei Gruppen mit kurzer Historie beginnt der
    # Backtest daher später als bei den langlebigen Artikeln.
    target_seasons = [
        season
        for season in seasons[1:]
        if season_sort_key(season) >= season_sort_key(first_target_season)
    ]
    backtests: list[pd.DataFrame] = []

    for target_season in target_seasons:
        previous = _previous_season(seasons, target_season)
        target_index = season_sort_key(target_season)
        key_customers = select_key_customers(
            customer_season,
            previous,
            top_n=top_n,
        )
        if len(key_customers) == 0:
            continue

        training = customer_season.loc[
            customer_season["target_observed"]
            & (customer_season["osterjahr"] < target_index)
            & (customer_season["tenure_saisons"] >= 1)
        ].copy()
        test = customer_season.loc[
            (customer_season["saison"] == target_season)
            & customer_season["kundennummer"].isin(key_customers)
        ].copy()
        if test.empty or training["active"].nunique() < 2:
            continue

        activity_model = fit_activity_model(training)
        quantity_model = fit_conditional_quantity_model(training)
        baselines = baseline_quantity_predictions(test)
        probability_logistic = predict_activity_probability(
            activity_model,
            test,
        )
        probability_history = historical_activity_probability(test)
        conditional_quantity = predict_conditional_quantity(
            quantity_model,
            test,
        )

        previous_rows = customer_season.loc[
            (customer_season["saison"] == previous)
            & customer_season["kundennummer"].isin(key_customers)
        ][["kundennummer", "eier"]].copy()
        previous_rows["prior_rank"] = previous_rows["eier"].rank(
            method="min",
            ascending=False,
        )
        fold = test[
            ["kundennummer", "saison", "active", "eier"]
        ].rename(
            columns={
                "saison": "target_saison",
                "active": "actual_active",
                "eier": "actual_eier",
            }
        )
        fold = fold.merge(
            previous_rows[["kundennummer", "prior_rank"]],
            on="kundennummer",
            how="left",
        )
        fold["prob_active_immer"] = 1.0
        fold["prob_active_historisch"] = probability_history.to_numpy()
        fold["prob_active_logistic"] = probability_logistic
        fold["forecast_letzte_saison"] = baselines[
            "letzte_saison"
        ].to_numpy()
        fold["forecast_gewichtete_3"] = baselines[
            "gewichtete_3"
        ].to_numpy()
        fold["forecast_median_3"] = baselines[
            "median_3"
        ].to_numpy()
        fold["forecast_gedaempfter_trend"] = baselines[
            "gedaempfter_trend"
        ].to_numpy()
        fold["forecast_segmentierte_regel"] = baselines[
            "segmentierte_regel"
        ].to_numpy()
        fold["forecast_pooled_aktiv"] = conditional_quantity
        fold["forecast_pooled_erwartungswert"] = (
            probability_logistic * conditional_quantity
        )
        fold["forecast_historisch_x_gewichtet"] = (
            probability_history.to_numpy()
            * baselines["gewichtete_3"].to_numpy()
        )
        backtests.append(fold)

    if not backtests:
        return pd.DataFrame()
    return pd.concat(backtests, ignore_index=True)


def _profile_from_history(
    weekly_history: pd.DataFrame,
    customer: str,
    history_seasons: list[str],
    peer_customers: pd.Index,
    max_week: int,
    shrinkage: float = 2.0,
) -> tuple[pd.Series, pd.Series]:
    relevant = weekly_history.loc[
        weekly_history["saison"].isin(history_seasons)
        & weekly_history["wochen_bis_ostern"].le(max_week)
    ]
    peers = relevant.loc[
        relevant["kundennummer"].isin(peer_customers)
    ]
    global_curve = peers.groupby("wochen_bis_ostern")["eier"].sum()
    if global_curve.sum() == 0:
        global_curve = relevant.groupby("wochen_bis_ostern")["eier"].sum()
    global_profile = global_curve / global_curve.sum()

    customer_rows = relevant.loc[
        relevant["kundennummer"].eq(customer)
    ]
    customer_curve = customer_rows.groupby("wochen_bis_ostern")["eier"].sum()
    active_seasons = customer_rows["saison"].nunique()
    if customer_curve.sum() == 0:
        return global_profile, global_profile

    customer_profile = customer_curve / customer_curve.sum()
    index = global_profile.index.union(customer_profile.index)
    global_profile = global_profile.reindex(index, fill_value=0)
    customer_profile = customer_profile.reindex(index, fill_value=0)
    weight = active_seasons / (active_seasons + shrinkage)
    shrunk = weight * customer_profile + (1 - weight) * global_profile
    return global_profile, shrunk / shrunk.sum()


def rolling_week_profile_backtest(
    customer_season: pd.DataFrame,
    customer_week: pd.DataFrame,
    top_n: int = 25,
    first_target_season: str = "2016/17",
    history_length: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Misst, ob individuelle Bestellkurven besser als eine Gesamtkurve sind."""
    seasons = sorted(
        customer_season.loc[
            customer_season["target_observed"], "saison"
        ].unique(),
        key=season_sort_key,
    )
    # Wie im Mengen-Backtest scheidet die erste beobachtete Saison als Testziel
    # aus, weil sie keine Vorsaison als Kurvenquelle hat.
    target_seasons = [
        season
        for season in seasons[1:]
        if season_sort_key(season) >= season_sort_key(first_target_season)
    ]
    rows: list[dict[str, object]] = []

    for target in target_seasons:
        previous = _previous_season(seasons, target)
        target_position = seasons.index(target)
        history_seasons = seasons[
            max(0, target_position - history_length):target_position
        ]
        key_customers = select_key_customers(
            customer_season,
            previous,
            top_n=top_n,
        )
        max_week = _season_max_week(target)

        target_weekly = customer_week.loc[
            customer_week["saison"].eq(target)
            & customer_week["kundennummer"].isin(key_customers)
        ]
        actual_totals = target_weekly.groupby("kundennummer")["eier"].sum()

        for customer, actual_total in actual_totals.items():
            global_profile, customer_profile = _profile_from_history(
                customer_week,
                customer,
                history_seasons,
                key_customers,
                max_week,
            )
            actual_curve = (
                target_weekly.loc[
                    target_weekly["kundennummer"].eq(customer)
                ]
                .groupby("wochen_bis_ostern")["eier"]
                .sum()
            )
            index = (
                actual_curve.index
                .union(global_profile.index)
                .union(customer_profile.index)
            )
            for week in index:
                rows.append(
                    {
                        "target_saison": target,
                        "kundennummer": customer,
                        "wochen_bis_ostern": int(week),
                        "actual_eier": float(actual_curve.get(week, 0)),
                        "forecast_global_shape": float(
                            global_profile.get(week, 0) * actual_total
                        ),
                        "forecast_customer_shape": float(
                            customer_profile.get(week, 0) * actual_total
                        ),
                    }
                )

    detail = pd.DataFrame(rows)
    if detail.empty:
        return detail, pd.DataFrame()
    summary = summarize_week_profile_backtest(detail)
    return detail, summary


def summarize_week_profile_backtest(
    detail: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for resolution in (1, 4):
        evaluated = detail.copy()
        evaluated["zeitblock"] = (
            evaluated["wochen_bis_ostern"] // resolution
        )
        evaluated = (
            evaluated.groupby(
                ["target_saison", "kundennummer", "zeitblock"],
                as_index=False,
            )[
                [
                    "actual_eier",
                    "forecast_global_shape",
                    "forecast_customer_shape",
                ]
            ]
            .sum()
        )
        denominator = evaluated["actual_eier"].sum()
        for column in ["forecast_global_shape", "forecast_customer_shape"]:
            absolute_error = (
                evaluated[column] - evaluated["actual_eier"]
            ).abs()
            rows.append(
                {
                    "modell": column.removeprefix("forecast_"),
                    "aufloesung_wochen": resolution,
                    "wape_shape": (
                        float(absolute_error.sum() / denominator)
                        if denominator
                        else np.nan
                    ),
                    "mae_eier_pro_kundenblock": float(
                        absolute_error.mean()
                    ),
                }
            )
    return pd.DataFrame(rows).sort_values("wape_shape").reset_index(drop=True)


def rolling_nowcast_backtest(
    customer_backtest: pd.DataFrame,
    customer_week: pd.DataFrame,
    history_length: int = 3,
    cutoffs: tuple[int, ...] = (24, 20, 16, 12, 8, 4, 2),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aktualisiert Saisonmengen mit bis zum Stichtag sichtbaren Bestellungen.

    Vor dem ersten Auftrag bleibt die historische Saisonprognose unverändert.
    Sobald ein Kunde bestellt hat, wird seine bisherige Bestellgeschwindigkeit
    mit seiner geschrumpften historischen Bestellkurve kombiniert.
    """
    seasons = sorted(
        customer_week["saison"].unique(),
        key=season_sort_key,
    )
    rows: list[dict[str, object]] = []

    for target, target_rows in customer_backtest.groupby("target_saison"):
        target_position = seasons.index(target)
        history_seasons = seasons[
            max(0, target_position - history_length):target_position
        ]
        peer_customers = pd.Index(
            target_rows["kundennummer"],
            dtype="string",
        )
        max_week = _season_max_week(target)
        target_weekly = customer_week.loc[
            customer_week["saison"].eq(target)
            & customer_week["kundennummer"].isin(peer_customers)
        ]

        for backtest_row in target_rows.itertuples(index=False):
            global_profile, customer_profile = _profile_from_history(
                customer_week,
                backtest_row.kundennummer,
                history_seasons,
                peer_customers,
                max_week,
            )
            actual_curve = (
                target_weekly.loc[
                    target_weekly["kundennummer"].eq(
                        backtest_row.kundennummer
                    )
                ]
                .groupby("wochen_bis_ostern")["eier"]
                .sum()
            )
            prior_forecast = float(
                backtest_row.forecast_segmentierte_regel
            )

            for cutoff in cutoffs:
                observed = float(
                    actual_curve.loc[
                        actual_curve.index >= cutoff
                    ].sum()
                )
                expected_observed_share = float(
                    customer_profile.loc[
                        customer_profile.index >= cutoff
                    ].sum()
                )
                global_expected_observed_share = float(
                    global_profile.loc[
                        global_profile.index >= cutoff
                    ].sum()
                )
                started = observed > 0

                if started and expected_observed_share > 0:
                    pace_estimate = observed / expected_observed_share
                    if prior_forecast > 0:
                        pace_estimate = float(
                            np.clip(
                                pace_estimate,
                                0.25 * prior_forecast,
                                4.0 * prior_forecast,
                            )
                        )
                    reliability = (
                        expected_observed_share
                        / (expected_observed_share + 0.25)
                    )
                    nowcast = (
                        (1 - reliability) * prior_forecast
                        + reliability * pace_estimate
                    )
                else:
                    pace_estimate = prior_forecast
                    reliability = 0.0
                    nowcast = prior_forecast

                if started and global_expected_observed_share > 0:
                    global_pace_estimate = (
                        observed / global_expected_observed_share
                    )
                    if prior_forecast > 0:
                        global_pace_estimate = float(
                            np.clip(
                                global_pace_estimate,
                                0.25 * prior_forecast,
                                4.0 * prior_forecast,
                            )
                        )
                    global_reliability = (
                        global_expected_observed_share
                        / (global_expected_observed_share + 0.25)
                    )
                    global_nowcast = (
                        (1 - global_reliability) * prior_forecast
                        + global_reliability * global_pace_estimate
                    )
                else:
                    global_pace_estimate = prior_forecast
                    global_reliability = 0.0
                    global_nowcast = prior_forecast

                nowcast = max(observed, nowcast)
                global_nowcast = max(observed, global_nowcast)
                rows.append(
                    {
                        "target_saison": target,
                        "kundennummer": backtest_row.kundennummer,
                        "prior_rank": backtest_row.prior_rank,
                        "cutoff_wochen_bis_ostern": cutoff,
                        "started": started,
                        "actual_eier": float(backtest_row.actual_eier),
                        "observed_eier": observed,
                        "actual_restmenge": max(
                            float(backtest_row.actual_eier) - observed,
                            0,
                        ),
                        "expected_observed_share": expected_observed_share,
                        "global_expected_observed_share": (
                            global_expected_observed_share
                        ),
                        "update_weight": reliability,
                        "global_update_weight": global_reliability,
                        "forecast_preseason": prior_forecast,
                        "forecast_pace_only": max(
                            observed,
                            pace_estimate,
                        ),
                        "forecast_global_pace": max(
                            observed,
                            global_pace_estimate,
                        ),
                        "forecast_global_nowcast": global_nowcast,
                        "forecast_nowcast": nowcast,
                        "forecast_restmenge": max(nowcast - observed, 0),
                    }
                )

    detail = pd.DataFrame(rows)
    summary = summarize_nowcast_backtest(detail)
    return detail, summary


def summarize_nowcast_backtest(detail: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cutoff, cutoff_rows in detail.groupby(
        "cutoff_wochen_bis_ostern",
        sort=False,
    ):
        for model in (
            "forecast_preseason",
            "forecast_pace_only",
            "forecast_nowcast",
        ):
            error = cutoff_rows[model] - cutoff_rows["actual_eier"]
            denominator = cutoff_rows["actual_eier"].sum()
            if model == "forecast_nowcast":
                predicted_remaining = cutoff_rows["forecast_restmenge"]
            else:
                predicted_remaining = (
                    cutoff_rows[model] - cutoff_rows["observed_eier"]
                ).clip(lower=0)
            remaining_error = (
                predicted_remaining - cutoff_rows["actual_restmenge"]
            )
            remaining_denominator = cutoff_rows["actual_restmenge"].sum()
            rows.append(
                {
                    "cutoff_wochen_bis_ostern": int(cutoff),
                    "modell": model.removeprefix("forecast_"),
                    "wape_gesamt": (
                        float(error.abs().sum() / denominator)
                        if denominator
                        else np.nan
                    ),
                    "bias_gesamt": (
                        float(error.sum() / denominator)
                        if denominator
                        else np.nan
                    ),
                    "wape_restmenge": (
                        float(
                            remaining_error.abs().sum()
                            / remaining_denominator
                        )
                        if remaining_denominator
                        else np.nan
                    ),
                    "anteil_bereits_sichtbar": float(
                        cutoff_rows["observed_eier"].sum()
                        / denominator
                    )
                    if denominator
                    else np.nan,
                    "kunden_bereits_gestartet": int(
                        cutoff_rows["started"].sum()
                    ),
                    "kundenfaelle": len(cutoff_rows),
                }
            )
    return pd.DataFrame(rows).sort_values(
        ["cutoff_wochen_bis_ostern", "wape_gesamt"],
        ascending=[False, True],
    ).reset_index(drop=True)


WEATHER_FEATURE_COLUMNS = [
    "temperatur_mittel_c_vorwoche",
    "niederschlag_mm_vorwoche",
    "sonnenstunden_vorwoche",
    "regentage_vorwoche",
    "frosttage_vorwoche",
]
CURRENT_WEATHER_FEATURE_COLUMNS = [
    "temperatur_mittel_c",
    "niederschlag_mm",
    "sonnenstunden",
    "regentage",
    "frosttage",
]


def rolling_weather_shape_backtest(
    customer_week_backtest: pd.DataFrame,
    weather_week: pd.DataFrame,
    *,
    min_training_seasons: int = 2,
    ridge_alpha: float = 10.0,
    weather_timing: str = "previous_week",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prüft, ob bekanntes Vorwochenwetter den Bestellzeitpunkt verbessert.

    Die Kundenprognosen werden zunächst je Saison und Woche aggregiert. Das
    Wettermodell lernt ausschließlich aus früheren Zielsaisons, ob die
    tatsächliche Wochenmenge systematisch über oder unter der bereits
    zeitkorrekten Kunden-Formkurve lag.
    """
    portfolio = (
        customer_week_backtest.groupby(
            ["target_saison", "wochen_bis_ostern"],
            as_index=False,
        )[
            [
                "actual_eier",
                "forecast_customer_shape",
            ]
        ]
        .sum()
        .rename(columns={"target_saison": "saison"})
    )
    if weather_timing == "previous_week":
        feature_columns = WEATHER_FEATURE_COLUMNS
    elif weather_timing == "same_week_upper_bound":
        feature_columns = CURRENT_WEATHER_FEATURE_COLUMNS
    else:
        raise ValueError(
            "weather_timing muss 'previous_week' oder "
            "'same_week_upper_bound' sein."
        )
    weather_columns = [
        "saison",
        "wochen_bis_ostern",
        *feature_columns,
    ]
    portfolio = portfolio.merge(
        weather_week[weather_columns],
        on=["saison", "wochen_bis_ostern"],
        how="left",
        validate="one_to_one",
    )
    seasons = sorted(portfolio["saison"].unique(), key=season_sort_key)
    rows: list[pd.DataFrame] = []

    for target_position, target in enumerate(seasons):
        training_seasons = seasons[:target_position]
        if len(training_seasons) < min_training_seasons:
            continue
        training = portfolio.loc[
            portfolio["saison"].isin(training_seasons)
        ].copy()
        test = portfolio.loc[portfolio["saison"].eq(target)].copy()
        usable_training = training.dropna(
            subset=feature_columns
        ).copy()
        usable_test = test.dropna(
            subset=feature_columns
        ).copy()
        if len(usable_training) < 20 or usable_test.empty:
            continue

        baseline_training = usable_training[
            "forecast_customer_shape"
        ].clip(lower=0)
        weather_residual = (
            np.log1p(usable_training["actual_eier"])
            - np.log1p(baseline_training)
        )
        anomaly_columns: list[str] = []
        for feature in feature_columns:
            expected_by_week = usable_training.groupby(
                "wochen_bis_ostern"
            )[feature].mean()
            anomaly_column = f"{feature}_abweichung"
            usable_training[anomaly_column] = (
                usable_training[feature]
                - usable_training["wochen_bis_ostern"].map(
                    expected_by_week
                )
            )
            usable_test[anomaly_column] = (
                usable_test[feature]
                - usable_test["wochen_bis_ostern"].map(expected_by_week)
            )
            anomaly_columns.append(anomaly_column)
        model = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=ridge_alpha)),
            ]
        )
        model.fit(
            usable_training[anomaly_columns],
            weather_residual,
        )
        correction = np.clip(
            model.predict(usable_test[anomaly_columns]),
            -1.0,
            1.0,
        )
        usable_test["forecast_weather_raw"] = (
            usable_test["forecast_customer_shape"].clip(lower=0)
            * np.exp(correction)
        )
        baseline_total = float(
            usable_test["forecast_customer_shape"].sum()
        )
        corrected_total = float(usable_test["forecast_weather_raw"].sum())
        normalization = (
            baseline_total / corrected_total
            if corrected_total > 0
            else 1.0
        )
        usable_test["forecast_weather_shape"] = (
            usable_test["forecast_weather_raw"] * normalization
        )
        usable_test["weather_correction_factor"] = np.exp(correction)
        usable_test["training_seasons"] = len(training_seasons)
        rows.append(usable_test)

    if not rows:
        return pd.DataFrame(), pd.DataFrame()
    detail = pd.concat(rows, ignore_index=True)
    detail = detail.rename(columns={"saison": "target_saison"})
    summary = summarize_weather_shape_backtest(detail)
    return detail, summary


def summarize_weather_shape_backtest(detail: pd.DataFrame) -> pd.DataFrame:
    """Vergleicht die Kunden-Formkurve mit ihrer Wetterkorrektur."""
    rows: list[dict[str, float | int | str]] = []
    for resolution in (1, 4):
        evaluated = detail.copy()
        evaluated["zeitblock"] = (
            evaluated["wochen_bis_ostern"] // resolution
        )
        evaluated = (
            evaluated.groupby(
                ["target_saison", "zeitblock"],
                as_index=False,
            )[
                [
                    "actual_eier",
                    "forecast_customer_shape",
                    "forecast_weather_shape",
                ]
            ]
            .sum()
        )
        denominator = float(evaluated["actual_eier"].sum())
        for column in [
            "forecast_customer_shape",
            "forecast_weather_shape",
        ]:
            error = evaluated[column] - evaluated["actual_eier"]
            rows.append(
                {
                    "modell": column.removeprefix("forecast_"),
                    "aufloesung_wochen": resolution,
                    "wape_shape": (
                        float(error.abs().sum() / denominator)
                        if denominator
                        else np.nan
                    ),
                    "bias_shape": (
                        float(error.sum() / denominator)
                        if denominator
                        else np.nan
                    ),
                    "testsaisons": int(
                        evaluated["target_saison"].nunique()
                    ),
                }
            )
    return pd.DataFrame(rows).sort_values(
        ["aufloesung_wochen", "wape_shape"]
    ).reset_index(drop=True)
