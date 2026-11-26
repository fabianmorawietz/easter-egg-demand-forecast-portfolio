"""Ehrliche Modellauswahl für alle Prognosebausteine.

Wer aus vielen Modellen nachträglich das beste heraussucht, überschätzt dessen
Genauigkeit: Ein Teil des Vorsprungs ist Zufall. Deshalb wird hier jede
Auswahl so wiederholt, wie sie damals hätte stattfinden können. Für jede
Testsaison zählt nur, welches Modell in den Saisons davor am besten war.

Zwei Regeln halten das Ergebnis nachvollziehbar:

* Liegen mehrere Modelle innerhalb einer kleinen Toleranz gleichauf, gewinnt
  das einfachere. Die Modelllisten sind deshalb immer von einfach nach
  aufwendig sortiert.
* Ein Modell ersetzt das bewährte Standardverfahren nur dann, wenn die
  zeitkorrekte Auswahl um mehr als diese Toleranz genauer war als das
  Standardverfahren selbst. Kleinere Vorsprünge sind nicht von Zufall zu
  unterscheiden.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.feature_engineering import season_sort_key


def percent(value: float) -> str:
    """Prozentangabe im deutschen Format für Begründungstexte."""
    if value is None or not np.isfinite(value):
        return "–"
    return f"{value * 100:.1f} %".replace(".", ",")


def wape(actual: pd.Series, predicted: pd.Series) -> float:
    """Gewichteter absoluter Prozentfehler: Summe der Abweichungen / Summe Ist."""
    actual = pd.to_numeric(actual, errors="coerce").astype(float)
    predicted = pd.to_numeric(predicted, errors="coerce").astype(float)
    denominator = actual.sum()
    if denominator <= 0:
        return float("nan")
    return float((predicted - actual).abs().sum() / denominator)


def bias(actual: pd.Series, predicted: pd.Series) -> float:
    """Systematische Abweichung: positiv heißt im Mittel zu hoch geschätzt."""
    actual = pd.to_numeric(actual, errors="coerce").astype(float)
    predicted = pd.to_numeric(predicted, errors="coerce").astype(float)
    denominator = actual.sum()
    if denominator <= 0:
        return float("nan")
    return float((predicted - actual).sum() / denominator)


def score_models(
    detail: pd.DataFrame,
    models: list[str],
    actual: str,
) -> pd.DataFrame:
    """Bewertet jedes Modell über alle Fälle gemeinsam."""
    rows = [
        {
            "modell": model,
            "wape": wape(detail[actual], detail[model]),
            "bias": bias(detail[actual], detail[model]),
            "mae": float((detail[model] - detail[actual]).abs().mean()),
        }
        for model in models
    ]
    return pd.DataFrame(rows).sort_values("wape").reset_index(drop=True)


def seasonal_scores(
    detail: pd.DataFrame,
    models: list[str],
    actual: str,
    season_column: str = "target_saison",
) -> pd.DataFrame:
    """WAPE je Saison und Modell, um Ausreißersaisons sichtbar zu machen."""
    rows = []
    for season, rows_in_season in detail.groupby(season_column):
        for model in models:
            rows.append(
                {
                    season_column: season,
                    "modell": model,
                    "wape": wape(rows_in_season[actual], rows_in_season[model]),
                }
            )
    table = pd.DataFrame(rows)
    return table.pivot(index=season_column, columns="modell", values="wape").loc[
        sorted(table[season_column].unique(), key=season_sort_key)
    ]


DEFAULT_TOLERANCE = 0.01


def simplest_within_tolerance(
    scores: dict[str, float],
    models: list[str],
    tolerance: float = DEFAULT_TOLERANCE,
) -> str | None:
    """Wählt das einfachste Modell, das höchstens ``tolerance`` schlechter ist
    als das beste. ``models`` muss von einfach nach aufwendig sortiert sein."""
    valid = {model: value for model, value in scores.items() if np.isfinite(value)}
    if not valid:
        return None
    best = min(valid.values())
    for model in models:
        if model in valid and valid[model] <= best + tolerance:
            return model
    return min(valid, key=valid.get)


@dataclass(frozen=True)
class NestedSelection:
    """Ergebnis einer zeitkorrekten Auswahl."""

    choices: pd.DataFrame
    forecast: pd.Series


def nested_selection(
    detail: pd.DataFrame,
    models: list[str],
    actual: str,
    default: str,
    season_column: str = "target_saison",
    min_history: int = 3,
    tolerance: float = DEFAULT_TOLERANCE,
) -> NestedSelection:
    """Wiederholt die Modellwahl für jede Saison mit dem damaligen Wissen.

    Bis mindestens ``min_history`` frühere Testsaisons vorliegen, gilt das
    Standardmodell. Danach wird das einfachste Modell gewählt, dessen
    gemeinsamer Fehler über alle früheren Testsaisons höchstens ``tolerance``
    über dem kleinsten lag.
    """
    seasons = sorted(detail[season_column].unique(), key=season_sort_key)
    forecast = pd.Series(np.nan, index=detail.index, dtype=float)
    choices = []
    for position, season in enumerate(seasons):
        earlier = detail.loc[detail[season_column].isin(seasons[:position])]
        if len(seasons[:position]) < min_history or earlier.empty:
            chosen = default
        else:
            scores = {
                model: wape(earlier[actual], earlier[model]) for model in models
            }
            chosen = simplest_within_tolerance(scores, models, tolerance) or default
        mask = detail[season_column].eq(season)
        forecast.loc[mask] = detail.loc[mask, chosen].astype(float)
        choices.append({season_column: season, "gewaehltes_modell": chosen})
    return NestedSelection(pd.DataFrame(choices), forecast)


@dataclass(frozen=True)
class ModelChoice:
    """Gewähltes Modell samt den Zahlen, die die Entscheidung begründen."""

    model: str
    default: str
    reason: str
    wape_default: float
    wape_nested: float
    wape_chosen: float
    best_in_hindsight: str
    wape_best_in_hindsight: float
    nested: NestedSelection

    @property
    def wape_expected(self) -> float:
        """Fehler, mit dem man künftig rechnen sollte.

        Bleibt es beim Standard, ist dessen Rücktestfehler ehrlich, weil der
        Standard schon vorher feststand. Nach einem Wechsel zählt der Fehler
        der zeitkorrekten Auswahl, denn nur er enthält den Zufallsanteil, der
        in jeder nachträglichen Auswahl steckt.
        """
        return self.wape_nested if self.model != self.default else self.wape_default


def choose_model(
    detail: pd.DataFrame,
    models: list[str],
    actual: str,
    default: str,
    season_column: str = "target_saison",
    min_history: int = 3,
    tolerance: float = DEFAULT_TOLERANCE,
    labeler: Callable[[str], str] = lambda name: name,
) -> ModelChoice:
    """Entscheidet, welches Modell für die nächste Saison verwendet wird.

    Kandidat ist das einfachste Modell, das über alle Testsaisons höchstens
    ``tolerance`` schlechter war als das beste. Es ersetzt das Standardmodell
    aber nur, wenn die zeitkorrekte Auswahl um mehr als ``tolerance`` genauer
    war als der Standard. Sonst bleibt es beim Standard, weil der Vorsprung
    nicht verlässlich war. ``labeler`` übersetzt Modellnamen für die
    Begründung in lesbare Bezeichnungen.
    """
    nested = nested_selection(
        detail,
        models,
        actual,
        default,
        season_column=season_column,
        min_history=min_history,
        tolerance=tolerance,
    )
    scores = {model: wape(detail[actual], detail[model]) for model in models}
    best = min(scores, key=scores.get)
    candidate = simplest_within_tolerance(scores, models, tolerance) or default
    wape_default = scores.get(default, wape(detail[actual], detail[default]))
    wape_nested = wape(detail[actual], nested.forecast)
    name = labeler

    if candidate != default and wape_nested < wape_default - tolerance:
        model = candidate
        reason = (
            f"„{name(candidate)}“, weil die zeitkorrekte Auswahl deutlich genauer "
            f"war als das bisherige Verfahren „{name(default)}“ "
            f"({percent(wape_nested)} gegenüber {percent(wape_default)})."
        )
        if candidate != best:
            reason += (
                f" „{name(best)}“ war im Nachhinein minimal besser "
                f"({percent(scores[best])}); bei so kleinem Abstand gewinnt das "
                "einfachere Verfahren."
            )
    else:
        model = default
        if candidate == default:
            reason = (
                f"„{name(default)}“ bleibt, weil es auch im Nachhinein zu den "
                "besten Verfahren gehört."
            )
        else:
            comparison = (
                f"Im Nachhinein wirkte „{name(candidate)}“ besser "
                f"({percent(scores[candidate])})"
                if scores[candidate] < wape_default
                else (
                    f"„{name(candidate)}“ wäre ähnlich genau und einfacher "
                    f"gewesen ({percent(scores[candidate])})"
                )
            )
            reason = (
                f"„{name(default)}“ bleibt. {comparison}, aber die zeitkorrekte "
                "Auswahl war nicht um mehr als einen Prozentpunkt genauer "
                f"({percent(wape_nested)} gegenüber {percent(wape_default)})."
            )
    return ModelChoice(
        model=model,
        default=default,
        reason=reason,
        wape_default=wape_default,
        wape_nested=wape_nested,
        wape_chosen=scores.get(model, wape_default),
        best_in_hindsight=best,
        wape_best_in_hindsight=scores[best],
        nested=nested,
    )
