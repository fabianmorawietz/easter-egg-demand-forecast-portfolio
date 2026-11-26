"""Wie passt sich die Prognose während der Saison an?

Drei Größen bestimmen jede Aktualisierung:

* ``P``, die Vorabprognose der Saisonmenge vor Saisonbeginn,
* ``O``, die bis zum Stichtag tatsächlich bestellte Menge,
* ``q``, der Anteil der Saisonmenge, der laut Bestellkurve des Kunden bis zum
  Stichtag üblicherweise schon bestellt ist.

Daraus lassen sich mehrere nachvollziehbare Schätzungen der Saisonmenge
ableiten. Drei davon stammen aus der Versicherungsmathematik, wo aus bereits
gemeldeten Schäden auf das Gesamtjahr geschlossen wird:

* ``hochrechnung``: ``O / q``. Wer bis heute die Hälfte seiner üblichen Menge
  bestellt hat, bestellt am Ende wohl das Doppelte. Begrenzt auf 25 bis 400
  Prozent der Vorabprognose, damit wenige frühe Bestellungen nicht explodieren.
* ``vorab_plus_rest``: ``O + P · (1 − q)``. Was bestellt ist, zählt; für den
  noch offenen Teil der Saison gilt die Vorabprognose anteilig.
* ``benktander``: Mischung beider mit dem Gewicht ``q``. Je weiter die Saison
  fortgeschritten ist, desto mehr zählt die Hochrechnung.

Dazu kommen feste Mischungen, die Vorabprognose ohne Anpassung und die bisher
im Dashboard verwendete Regel. Keine Schätzung liegt je unter ``O``.

Das Modul kommt ohne scikit-learn aus, weil das Dashboard dieselben Formeln
verwendet wie der Rücktest.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.feature_engineering import season_sort_key


# Von einfach nach aufwendig sortiert: Bei praktisch gleicher Genauigkeit
# gewinnt das weiter vorn stehende Verfahren.
UPDATE_METHODS = [
    "vorabprognose",
    "hochrechnung",
    "vorab_plus_rest",
    "mischung_25",
    "mischung_50",
    "mischung_75",
    "benktander",
    "bisherige_regel",
]
DEFAULT_UPDATE_METHOD = "bisherige_regel"

# Saisonphasen in Wochen vor Ostern. Je Phase wird ein eigenes Verfahren
# gewählt, damit sich die Regel über die Saison nicht wöchentlich ändert.
PHASES = {
    "frueh": (12, 99),
    "mittel": (6, 11),
    "spaet": (0, 5),
}
PHASE_LABELS = {
    "frueh": "ab 12 Wochen vor Ostern",
    "mittel": "6 bis 11 Wochen vor Ostern",
    "spaet": "die letzten 5 Wochen",
}
BACKTEST_CUTOFFS = tuple(range(26, 0, -1))

PACE_LOWER = 0.25
PACE_UPPER = 4.0


def phase_for_weeks(weeks_to_easter: float) -> str:
    for phase, (lower, upper) in PHASES.items():
        if lower <= weeks_to_easter <= upper:
            return phase
    return "frueh" if weeks_to_easter > 0 else "spaet"


def pace_estimate(
    observed: np.ndarray,
    prior: np.ndarray,
    share: np.ndarray,
) -> np.ndarray:
    """Hochrechnung aus dem Bestelltempo; ohne Bestellung gilt die Vorabprognose."""
    observed = np.asarray(observed, dtype=float)
    prior = np.asarray(prior, dtype=float)
    share = np.asarray(share, dtype=float)
    started = (observed > 0) & (share > 0)
    pace = np.where(started, observed / np.where(share > 0, share, 1.0), prior)
    bounded = np.where(
        prior > 0,
        np.clip(pace, PACE_LOWER * prior, PACE_UPPER * prior),
        pace,
    )
    return np.maximum(bounded, observed)


def update_forecasts(
    observed: np.ndarray,
    prior: np.ndarray,
    share: np.ndarray,
    weeks_to_easter: np.ndarray,
) -> dict[str, np.ndarray]:
    """Berechnet die Saisonmenge nach allen Verfahren auf einmal."""
    observed = np.asarray(observed, dtype=float)
    prior = np.asarray(prior, dtype=float)
    share = np.clip(np.asarray(share, dtype=float), 0.0, 1.0)
    weeks = np.asarray(weeks_to_easter, dtype=float)

    pace = pace_estimate(observed, prior, share)
    plus_rest = observed + prior * (1 - share)
    results = {
        "vorabprognose": prior,
        "hochrechnung": pace,
        "vorab_plus_rest": plus_rest,
        "mischung_25": 0.25 * pace + 0.75 * plus_rest,
        "mischung_50": 0.50 * pace + 0.50 * plus_rest,
        "mischung_75": 0.75 * pace + 0.25 * plus_rest,
        "benktander": share * pace + (1 - share) * plus_rest,
    }

    # Bisherige Dashboard-Regel: Vorabprognose vor der ersten Bestellung und ab
    # zwölf Wochen, Hochrechnung in den letzten fünf Wochen, dazwischen eine
    # vorsichtige Mischung.
    weight = share / (share + 0.25)
    blended = (1 - weight) * prior + weight * pace
    started = observed > 0
    results["bisherige_regel"] = np.select(
        [~started | (weeks >= 12), weeks <= 5],
        [prior, pace],
        default=blended,
    )
    return {
        method: np.maximum(values, observed) for method, values in results.items()
    }


def visible_share(
    profile: pd.Series,
    as_of: pd.Timestamp,
    easter_date: pd.Timestamp,
    season_start: pd.Timestamp,
) -> float:
    """Typisch bereits bestellter Anteil der Saisonmenge an einem Stichtag.

    ``profile`` verteilt die Saisonmenge auf die Wochen bis Ostern. Woche ``w``
    umfasst die Tage ``7w`` bis ``7w + 6`` vor Ostern. Liegt der Stichtag
    mitten in einer Woche, zählt deren Anteil nur für die bereits vergangenen
    Tage. An Wochenenden vor Ostern entspricht das genau dem Rücktest.
    """
    as_of = pd.Timestamp(as_of).normalize()
    if as_of < season_start:
        return 0.0
    if as_of >= easter_date:
        return 1.0
    days_before = int((easter_date - as_of).days)
    week, offset = divmod(days_before, 7)
    full = float(profile.loc[profile.index > week].sum())
    partial = float(profile.get(week, 0.0)) * (7 - offset) / 7
    return min(full + partial, 1.0)


def rolling_update_backtest(
    shape_detail: pd.DataFrame,
    shape_model: str,
    priors: pd.DataFrame,
    cutoffs: tuple[int, ...] = BACKTEST_CUTOFFS,
) -> pd.DataFrame:
    """Spielt jede Testsaison Woche für Woche durch.

    Für jeden Stichtag ``c`` Wochen vor Ostern ist alles sichtbar, was in den
    Wochen ab ``c`` bestellt wurde. Die Vorabprognose stammt aus dem
    zeitkorrekten Mengenrücktest, die Bestellkurve aus dem Kurvenrücktest.
    ``priors`` enthält je Saison und Kunde die Spalten ``target_saison``,
    ``kundennummer`` und ``vorabprognose``.
    """
    share_column = f"anteil_{shape_model}"
    weekly = shape_detail[
        ["target_saison", "kundennummer", "wochen_bis_ostern", "actual_eier", share_column]
    ]
    rows = []
    for (season, customer), customer_weeks in weekly.groupby(
        ["target_saison", "kundennummer"]
    ):
        weeks = customer_weeks["wochen_bis_ostern"].to_numpy()
        actual = customer_weeks["actual_eier"].to_numpy(dtype=float)
        share = customer_weeks[share_column].to_numpy(dtype=float)
        total = float(actual.sum())
        for cutoff in cutoffs:
            visible = weeks >= cutoff
            rows.append(
                {
                    "target_saison": season,
                    "kundennummer": customer,
                    "wochen_bis_ostern": cutoff,
                    "actual_eier": total,
                    "bisher_bestellt": float(actual[visible].sum()),
                    "sichtbarer_anteil": float(share[visible].sum()),
                }
            )
    detail = pd.DataFrame(rows)
    if detail.empty:
        return detail
    detail["kundennummer"] = detail["kundennummer"].astype("string")
    prior_lookup = priors[["target_saison", "kundennummer", "vorabprognose"]].assign(
        kundennummer=priors["kundennummer"].astype("string")
    )
    detail = detail.merge(prior_lookup, on=["target_saison", "kundennummer"], how="left")
    detail["vorabprognose"] = detail["vorabprognose"].fillna(0.0)
    detail["phase"] = detail["wochen_bis_ostern"].map(phase_for_weeks)
    detail["actual_restmenge"] = (
        detail["actual_eier"] - detail["bisher_bestellt"]
    ).clip(lower=0)

    forecasts = update_forecasts(
        detail["bisher_bestellt"],
        detail["vorabprognose"],
        detail["sichtbarer_anteil"],
        detail["wochen_bis_ostern"],
    )
    for method, values in forecasts.items():
        detail[f"gesamt_{method}"] = values
        detail[f"rest_{method}"] = values - detail["bisher_bestellt"].to_numpy()
    return detail.sort_values(
        ["target_saison", "kundennummer", "wochen_bis_ostern"],
        ascending=[True, True, False],
        key=lambda values: (
            values.map(season_sort_key) if values.name == "target_saison" else values
        ),
    ).reset_index(drop=True)


def interval_factors(
    detail: pd.DataFrame,
    method_by_phase: dict[str, str],
    lower_quantile: float = 0.10,
    upper_quantile: float = 0.90,
) -> pd.DataFrame:
    """Leitet je Stichtag eine Spanne aus den historischen Abweichungen ab.

    Verglichen wird die tatsächliche Saisonmenge mit der geschätzten. Die
    Faktoren sagen: In acht von zehn vergangenen Fällen lag die tatsächliche
    Menge zwischen ``untere_grenze`` und ``obere_grenze`` mal der Schätzung.
    """
    rows = []
    for cutoff, cutoff_rows in detail.groupby("wochen_bis_ostern"):
        method = method_by_phase[phase_for_weeks(cutoff)]
        estimate = cutoff_rows[f"gesamt_{method}"]
        usable = estimate > 0
        ratio = (cutoff_rows.loc[usable, "actual_eier"] / estimate[usable]).clip(0, 10)
        if ratio.empty:
            continue
        rows.append(
            {
                "wochen_bis_ostern": int(cutoff),
                "verfahren": method,
                "untere_grenze": float(ratio.quantile(lower_quantile)),
                "obere_grenze": float(ratio.quantile(upper_quantile)),
                "faelle": int(len(ratio)),
            }
        )
    return pd.DataFrame(rows).sort_values("wochen_bis_ostern", ascending=False)
