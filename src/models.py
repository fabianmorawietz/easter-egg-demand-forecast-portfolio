"""Einfache, robuste Basismodelle für Kundenprognosen."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = [
    "eier_lag1",
    "eier_lag2",
    "eier_lag3",
    "eier_lag4",
    "eier_lag5",
    "active_lag1",
    "active_lag2",
    "active_lag3",
    "active_lag4",
    "active_lag5",
    "eier_mittel_3",
    "eier_gewichtet_3",
    "aktivquote_3",
    "aktivquote_5",
    "wachstum_lag1",
    "umsatz_lag1",
    "belege_lag1",
    "aktive_tage_lag1",
    "gruppenanteil_lag1",
    "tenure_saisons",
    "saisons_seit_aktiv",
]


def _imputer() -> SimpleImputer:
    # Merkmale ohne einen einzigen Wert (etwa die fünfte Vorsaison bei jungen
    # Produktgruppen) bleiben als leere Spalte erhalten, statt still zu
    # verschwinden. So hat jedes Modell immer dieselben Eingaben.
    return SimpleImputer(
        strategy="median",
        add_indicator=True,
        keep_empty_features=True,
    )


def _regression_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("imputer", _imputer()),
            (
                "model",
                HistGradientBoostingRegressor(
                    learning_rate=0.05,
                    max_iter=200,
                    max_leaf_nodes=15,
                    min_samples_leaf=20,
                    l2_regularization=1.0,
                    random_state=42,
                ),
            ),
        ]
    )


def _activity_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("imputer", _imputer()),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    C=0.5,
                    max_iter=2_000,
                    random_state=42,
                ),
            ),
        ]
    )


def fit_activity_model(training: pd.DataFrame) -> Pipeline:
    """Trainiert eine gepoolte Aktivitätswahrscheinlichkeit."""
    model = _activity_pipeline()
    model.fit(
        training[FEATURE_COLUMNS],
        training["active"].astype(int),
    )
    return model


def predict_activity_probability(
    model: Pipeline,
    data: pd.DataFrame,
) -> np.ndarray:
    return model.predict_proba(data[FEATURE_COLUMNS])[:, 1]


def historical_activity_probability(data: pd.DataFrame) -> pd.Series:
    """Beta-geglättete Aktivitätsquote der bis zu fünf letzten Saisons."""
    columns = [f"active_lag{lag}" for lag in range(1, 6)]
    available = data[columns].notna().sum(axis=1)
    active = data[columns].fillna(0).sum(axis=1)
    return active.add(1).div(available.add(2))


def fit_conditional_quantity_model(training: pd.DataFrame) -> Pipeline:
    """Schätzt die Menge unter der Bedingung, dass der Kunde aktiv ist."""
    active_training = training.loc[training["active"]].copy()
    model = _regression_pipeline()
    model.fit(
        active_training[FEATURE_COLUMNS],
        np.log1p(active_training["eier"]),
    )
    return model


def predict_conditional_quantity(
    model: Pipeline,
    data: pd.DataFrame,
) -> np.ndarray:
    prediction = np.expm1(model.predict(data[FEATURE_COLUMNS]))
    return np.clip(prediction, a_min=0, a_max=None)


def baseline_quantity_predictions(data: pd.DataFrame) -> pd.DataFrame:
    """Erzeugt transparente Mengenbaselines ohne Modelltraining."""
    result = pd.DataFrame(index=data.index)
    result["letzte_saison"] = data["eier_lag1"].fillna(0).clip(lower=0)
    result["gewichtete_3"] = (
        data["eier_gewichtet_3"]
        .fillna(result["letzte_saison"])
        .clip(lower=0)
    )
    recent = data[["eier_lag1", "eier_lag2", "eier_lag3"]]
    result["median_3"] = recent.median(axis=1, skipna=True).fillna(
        result["letzte_saison"]
    )

    recent_change = (
        data["eier_lag1"].fillna(0) - data["eier_lag2"].fillna(
            data["eier_lag1"].fillna(0)
        )
    )
    damped = result["gewichtete_3"] + 0.5 * recent_change
    upper_bound = (
        data[["eier_lag1", "eier_lag2", "eier_lag3"]]
        .max(axis=1, skipna=True)
        .fillna(0)
        .mul(3)
    )
    result["gedaempfter_trend"] = damped.clip(lower=0).clip(
        upper=upper_bound.where(upper_bound > 0)
    )
    history_count = recent.notna().sum(axis=1)
    coefficient_of_variation = recent.std(axis=1, ddof=1).div(
        recent.mean(axis=1).where(recent.mean(axis=1) > 0)
    )
    result["segmentierte_regel"] = result["gewichtete_3"]
    result.loc[
        coefficient_of_variation.gt(0.50),
        "segmentierte_regel",
    ] = result["median_3"]
    result.loc[
        history_count.lt(3),
        "segmentierte_regel",
    ] = result["letzte_saison"]

    result["mittel_3"] = recent.mean(axis=1, skipna=True).fillna(
        result["letzte_saison"]
    )
    # Mehrere einfache Regeln zu mitteln gleicht deren typische Fehler aus.
    result["kombination_regeln"] = result[
        ["letzte_saison", "gewichtete_3", "median_3"]
    ].mean(axis=1)
    result["gewichtet_mit_marktwachstum"] = _market_scaled_weighted_mean(
        data
    ).fillna(result["gewichtete_3"])
    return result


def _market_scaled_weighted_mean(data: pd.DataFrame) -> pd.Series:
    """Gewichteter Mittelwert, bei dem ältere Saisons auf die heutige
    Marktgröße der Produktgruppe umgerechnet werden.

    Ist die Gruppe insgesamt gewachsen, zählt eine ältere Kundenmenge
    entsprechend mehr. Ohne Gesamtmengen bleibt das Ergebnis leer.
    """
    total_columns = [f"gruppe_eier_lag{lag}" for lag in range(1, 4)]
    if not set(total_columns).issubset(data.columns):
        return pd.Series(np.nan, index=data.index)

    weights = (0.6, 0.3, 0.1)
    latest_total = data["gruppe_eier_lag1"].astype(float)
    numerator = pd.Series(0.0, index=data.index)
    denominator = pd.Series(0.0, index=data.index)
    for lag, weight in zip(range(1, 4), weights):
        value = data[f"eier_lag{lag}"].astype(float)
        total = data[f"gruppe_eier_lag{lag}"].astype(float)
        usable = value.notna() & total.gt(0) & latest_total.gt(0)
        scaled = value * latest_total / total
        numerator = numerator + scaled.where(usable, 0.0) * weight
        denominator = denominator + usable.astype(float) * weight
    return numerator.div(denominator.where(denominator > 0)).clip(lower=0)


def _lag_matrix(data: pd.DataFrame) -> np.ndarray:
    """Letzte drei Saisons als Matrix; fehlende ältere Saisons übernehmen den
    jüngeren bekannten Wert, damit kurze Historien nicht als Null zählen."""
    lag1 = data["eier_lag1"].astype(float).fillna(0.0)
    lag2 = data["eier_lag2"].astype(float).fillna(lag1)
    lag3 = data["eier_lag3"].astype(float).fillna(lag2)
    return np.column_stack([lag1, lag2, lag3])


def _best_weights(
    lags: np.ndarray,
    target: np.ndarray,
    candidates: np.ndarray,
    chunk: int = 256,
) -> np.ndarray:
    best_error = np.inf
    best = candidates[0]
    for start in range(0, len(candidates), chunk):
        block = candidates[start:start + chunk]
        errors = np.abs(target[:, None] - lags @ block.T).sum(axis=0)
        position = int(np.argmin(errors))
        if errors[position] < best_error:
            best_error = float(errors[position])
            best = block[position]
    return best


def fit_learned_weights(training: pd.DataFrame) -> np.ndarray:
    """Lernt, wie stark die letzten drei Saisons zählen sollen.

    Gesucht werden nicht negative Gewichte, deren Prognosen in der
    Vergangenheit den kleinsten absoluten Fehler hatten. Die Summe darf von 1
    abweichen: Unter 1 bedeutet, dass Kunden typischerweise schrumpfen oder
    abspringen, über 1, dass sie wachsen. Die Suche läuft erst grob, dann fein
    um das beste grobe Ergebnis.
    """
    lags = _lag_matrix(training)
    target = training["eier"].astype(float).to_numpy()

    coarse_axis = np.round(np.arange(0.0, 1.21, 0.1), 2)
    coarse = np.array(
        [
            weights
            for weights in np.array(np.meshgrid(*[coarse_axis] * 3)).T.reshape(-1, 3)
            if 0.5 <= weights.sum() <= 1.5
        ]
    )
    best = _best_weights(lags, target, coarse)

    fine_axes = [
        np.clip(np.round(np.arange(value - 0.1, value + 0.101, 0.02), 3), 0, None)
        for value in best
    ]
    fine = np.unique(
        np.array(np.meshgrid(*fine_axes)).T.reshape(-1, 3),
        axis=0,
    )
    return _best_weights(lags, target, fine)


def predict_learned_weights(weights: np.ndarray, data: pd.DataFrame) -> np.ndarray:
    return np.clip(_lag_matrix(data) @ weights, a_min=0, a_max=None)


def fit_median_boosting(training: pd.DataFrame) -> Pipeline:
    """Gradient Boosting, das direkt den absoluten Fehler minimiert.

    Das ältere gepoolte Modell lernt auf logarithmierten Mengen und schätzt
    dadurch große, schwankende Kunden systematisch zu niedrig. Dieses Modell
    lernt auf den echten Eiermengen und optimiert dasselbe Fehlermaß, nach dem
    alle Modelle bewertet werden.
    """
    model = Pipeline(
        [
            ("imputer", _imputer()),
            (
                "model",
                HistGradientBoostingRegressor(
                    loss="absolute_error",
                    learning_rate=0.05,
                    max_iter=300,
                    max_leaf_nodes=15,
                    min_samples_leaf=20,
                    l2_regularization=1.0,
                    random_state=42,
                ),
            ),
        ]
    )
    model.fit(training[FEATURE_COLUMNS], training["eier"].astype(float))
    return model


def predict_median_boosting(model: Pipeline, data: pd.DataFrame) -> np.ndarray:
    return np.clip(model.predict(data[FEATURE_COLUMNS]), a_min=0, a_max=None)
