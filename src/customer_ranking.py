"""Wer sind die größten Kunden einer Produktgruppe?

Die Rangliste entscheidet, auf welche Kunden sich Prognose, Backtests und
Dashboard konzentrieren. Sie beruht auf dem Umsatz der jeweiligen
Produktgruppe in den letzten drei Saisons vor der Zielsaison und unterscheidet
drei Kundentypen:

* ``stabil``: mindestens zwei Saisons Historie, in jeder davon gekauft und mit
  einer Schwankung (Variationskoeffizient) von höchstens 0,5. Bewertet wird nach
  Vorgabe des Auftraggebers immer mit dem Durchschnitt.
* ``neu``: erst eine Saison Historie.
* ``schwankend``: alle übrigen, also Kunden mit Kauflücken oder starken
  Ausschlägen.

Für neue und schwankende Kunden ist offen, welche Kennzahl ihre Bedeutung am
besten abbildet. Deshalb werden mehrere Varianten zeitkorrekt getestet. Eine
Rangliste ist gut, wenn die ausgewählten Kunden in der folgenden Saison einen
möglichst großen Teil des Gruppenumsatzes ausmachen.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

from src.feature_engineering import season_sort_key


HISTORY_SEASONS = 3
STABLE_MAX_VARIATION = 0.5

NEU = "neu"
STABIL = "stabil"
SCHWANKEND = "schwankend"

# Kennzahlen je Kundentyp. Jede Funktion erhält die Werte der letzten drei
# Saisons als Matrix: Spalte 0 ist die letzte, Spalte 2 die drittletzte Saison.
# Ein fehlender Wert bedeutet "damals noch kein Kunde", eine Null "Kunde, aber
# in dieser Saison nichts gekauft".
WEIGHTS_60_30_10 = np.array([0.6, 0.3, 0.1])


def _mean_available(values: np.ndarray) -> np.ndarray:
    return np.nanmean(values, axis=1)


def _median_available(values: np.ndarray) -> np.ndarray:
    return np.nanmedian(values, axis=1)


def _weighted_available(values: np.ndarray) -> np.ndarray:
    weights = np.where(np.isnan(values), 0.0, WEIGHTS_60_30_10)
    return np.nansum(values * weights, axis=1) / weights.sum(axis=1)


def _last_season(values: np.ndarray) -> np.ndarray:
    return np.nan_to_num(values[:, 0], nan=0.0)


def _maximum_available(values: np.ndarray) -> np.ndarray:
    return np.nanmax(values, axis=1)


NEW_CUSTOMER_SCORES = {
    "letzte_saison": lambda values: _last_season(values),
    "halbe_letzte_saison": lambda values: 0.5 * _last_season(values),
    # Entspricht einem Dreisaisondurchschnitt, bei dem die Saisons vor dem
    # ersten Kauf als null zählen.
    "drittel_letzte_saison": lambda values: _last_season(values) / 3,
}
VOLATILE_SCORES = {
    "durchschnitt": _mean_available,
    "median": _median_available,
    "gewichtet_60_30_10": _weighted_available,
    "letzte_saison": _last_season,
    "maximum": _maximum_available,
}
STABLE_SCORE = "durchschnitt"

DEFAULT_NEW_METHOD = "letzte_saison"
DEFAULT_VOLATILE_METHOD = "durchschnitt"


@dataclass(frozen=True)
class RankingMethod:
    """Eine vollständige Ranglistenregel: Kennzahl je Kundentyp und Messgröße."""

    neu: str = DEFAULT_NEW_METHOD
    schwankend: str = DEFAULT_VOLATILE_METHOD
    stabil: str = STABLE_SCORE
    messgroesse: str = "umsatz"

    @property
    def name(self) -> str:
        if self.messgroesse != "umsatz":
            return f"{self.messgroesse}_{self.stabil}"
        if self.stabil == self.neu == self.schwankend:
            return f"alle_{self.stabil}"
        return f"neu_{self.neu}__schwankend_{self.schwankend}"


def candidate_methods() -> list[RankingMethod]:
    """Alle Varianten, zwischen denen die Auswahl entscheiden darf.

    Stabile Kunden werden immer mit dem Durchschnitt bewertet; getestet werden
    nur die Kennzahlen für neue und schwankende Kunden.
    """
    return [
        RankingMethod(neu=new, schwankend=volatile)
        for new, volatile in product(NEW_CUSTOMER_SCORES, VOLATILE_SCORES)
    ]


def benchmark_methods() -> list[RankingMethod]:
    """Vergleichsregeln, die nur zur Einordnung dienen."""
    return [
        RankingMethod(
            neu="letzte_saison",
            schwankend="letzte_saison",
            stabil="letzte_saison",
        ),
        RankingMethod(
            neu="letzte_saison",
            schwankend="durchschnitt",
            stabil="durchschnitt",
        ),
        # Die bisherige Auswahl nach Eiern der letzten Saison.
        RankingMethod(
            neu="letzte_saison",
            schwankend="letzte_saison",
            stabil="letzte_saison",
            messgroesse="eier",
        ),
    ]


def _observed_seasons(customer_season: pd.DataFrame) -> list[str]:
    return sorted(
        customer_season.loc[customer_season["target_observed"], "saison"].unique(),
        key=season_sort_key,
    )


def revenue_history(
    customer_season: pd.DataFrame,
    target_season: str,
    measure: str = "umsatz",
    history: int = HISTORY_SEASONS,
) -> pd.DataFrame:
    """Sammelt je Kunde die Werte der letzten Saisons vor der Zielsaison.

    Ergebnis ist eine Zeile je Kunde mit mindestens einer Saison Historie. Die
    Kundentypen werden ausschließlich aus diesen bereits abgeschlossenen
    Saisons bestimmt.
    """
    seasons = [
        season
        for season in _observed_seasons(customer_season)
        if season_sort_key(season) < season_sort_key(target_season)
    ][-history:]
    columns = [f"{measure}_lag{lag}" for lag in range(1, history + 1)]
    if not seasons:
        return pd.DataFrame(
            columns=[*columns, "saisons_historie", "variationskoeffizient", "kundentyp"]
        )

    known = customer_season.loc[
        customer_season["target_observed"]
        & customer_season["saison"].isin(seasons)
    ]
    wide = known.pivot_table(
        index="kundennummer",
        columns="saison",
        values=measure,
        aggfunc="sum",
    )
    # Spalte 1 ist immer die jüngste Saison. Saisons, die vor dem ersten Kauf
    # eines Kunden liegen, fehlen im Panel und bleiben deshalb leer.
    wide = wide.reindex(columns=list(reversed(seasons)))
    wide.columns = columns[: len(seasons)]
    for column in columns[len(seasons):]:
        wide[column] = np.nan
    wide = wide[columns]

    values = wide.to_numpy(dtype=float, na_value=np.nan)
    observed = ~np.isnan(values)
    count = observed.sum(axis=1)
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(values, axis=1)
        spread = np.nanstd(values, axis=1, ddof=1)
        variation = np.where(mean > 0, spread / mean, np.nan)
    all_positive = np.all(np.where(observed, values > 0, True), axis=1)

    result = wide.copy()
    result["saisons_historie"] = count
    result["variationskoeffizient"] = variation
    result["kundentyp"] = np.select(
        [
            count == 1,
            (count >= 2) & all_positive & (variation <= STABLE_MAX_VARIATION),
        ],
        [NEU, STABIL],
        default=SCHWANKEND,
    )
    return result.loc[count > 0]


def customer_scores(history: pd.DataFrame, method: RankingMethod) -> pd.Series:
    """Berechnet den Ranglistenwert je Kunde nach den Regeln der Methode."""
    columns = [
        column
        for column in history.columns
        if column.startswith(f"{method.messgroesse}_lag")
    ]
    values = history[columns].to_numpy(dtype=float, na_value=np.nan)
    scores = np.zeros(len(history))
    types = history["kundentyp"].to_numpy()
    by_type = {
        STABIL: VOLATILE_SCORES.get(method.stabil, _mean_available),
        SCHWANKEND: VOLATILE_SCORES[method.schwankend],
        NEU: NEW_CUSTOMER_SCORES[method.neu],
    }
    # Leere Zeilen (nur fehlende Werte) lösen bei nanmean & Co. Warnungen aus;
    # sie ergeben einen Wert von null und sind damit korrekt behandelt.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for customer_type, function in by_type.items():
            mask = types == customer_type
            if mask.any():
                scores[mask] = function(values[mask])
    return pd.Series(np.nan_to_num(scores, nan=0.0), index=history.index)


def rank_customers(
    customer_season: pd.DataFrame,
    target_season: str,
    k: int,
    method: RankingMethod | None = None,
) -> pd.DataFrame:
    """Wählt die k größten Kunden für eine Zielsaison.

    Verwendet werden nur Saisons vor der Zielsaison. Kunden ohne positiven
    Ranglistenwert werden nicht ausgewählt; die Liste kann dann kürzer als k
    sein.
    """
    method = method or RankingMethod()
    history = revenue_history(customer_season, target_season, method.messgroesse)
    if history.empty:
        return pd.DataFrame(
            columns=["kundennummer", "rang", "ranglistenwert", "kundentyp"]
        )
    history = history.assign(ranglistenwert=customer_scores(history, method))
    lag1 = f"{method.messgroesse}_lag1"
    ranked = (
        history.loc[history["ranglistenwert"] > 0]
        .reset_index()
        # Gleichstände werden reproduzierbar über die letzte Saison und die
        # Kundennummer aufgelöst.
        .sort_values(
            ["ranglistenwert", lag1, "kundennummer"],
            ascending=[False, False, True],
            na_position="last",
        )
        .head(k)
        .reset_index(drop=True)
    )
    ranked.insert(1, "rang", np.arange(1, len(ranked) + 1))
    ranked["kundennummer"] = ranked["kundennummer"].astype("string")
    return ranked


def _season_revenue(customer_season: pd.DataFrame, season: str) -> pd.Series:
    rows = customer_season.loc[
        customer_season["target_observed"] & customer_season["saison"].eq(season)
    ]
    return rows.groupby("kundennummer")["umsatz"].sum()


def rolling_ranking_backtest(
    customer_season: pd.DataFrame,
    k: int,
    first_target_season: str = "2016/17",
    methods: list[RankingMethod] | None = None,
) -> pd.DataFrame:
    """Prüft je Zielsaison, wie viel Folgeumsatz jede Rangliste abdeckt.

    Für jede Saison wird die Rangliste nur aus den Vorsaisons gebildet. Die
    Abdeckung ist der Anteil des tatsächlichen Gruppenumsatzes der Zielsaison,
    den die ausgewählten Kunden erzielt haben. Zum Vergleich steht die
    Abdeckung der tatsächlich größten k Kunden, die niemand vorab kennen kann.
    """
    methods = methods or [*candidate_methods(), *benchmark_methods()]
    candidate_names = {method.name for method in candidate_methods()}
    seasons = _observed_seasons(customer_season)
    targets = [
        season
        for season in seasons[1:]
        if season_sort_key(season) >= season_sort_key(first_target_season)
    ]
    rows: list[dict[str, object]] = []
    for target in targets:
        actual = _season_revenue(customer_season, target)
        total = float(actual.sum())
        if total <= 0:
            continue
        actual_top = set(actual.sort_values(ascending=False).head(k).index)
        oracle = float(actual.loc[list(actual_top)].sum() / total)
        for method in methods:
            selected = rank_customers(customer_season, target, k, method)
            chosen = set(selected["kundennummer"].astype(str))
            covered = float(actual.reindex(list(chosen)).fillna(0).sum())
            rows.append(
                {
                    "target_saison": target,
                    "methode": method.name,
                    "neu": method.neu,
                    "schwankend": method.schwankend,
                    "stabil": method.stabil,
                    "messgroesse": method.messgroesse,
                    "kandidat": method.name in candidate_names,
                    "ausgewaehlte_kunden": len(chosen),
                    "abdeckung": covered / total,
                    "abdeckung_bestmoeglich": oracle,
                    "treffer_topk": len(chosen & actual_top) / k,
                }
            )
    return pd.DataFrame(rows)


def summarize_ranking_backtest(detail: pd.DataFrame) -> pd.DataFrame:
    """Mittelt Abdeckung und Treffer je Methode über alle Testsaisons."""
    return (
        detail.groupby(
            ["methode", "neu", "schwankend", "stabil", "messgroesse", "kandidat"],
            as_index=False,
        )
        .agg(
            testsaisons=("target_saison", "nunique"),
            abdeckung=("abdeckung", "mean"),
            abdeckung_bestmoeglich=("abdeckung_bestmoeglich", "mean"),
            treffer_topk=("treffer_topk", "mean"),
        )
        .sort_values("abdeckung", ascending=False)
        .reset_index(drop=True)
    )


def nested_ranking_selection(
    detail: pd.DataFrame,
    min_history: int = 3,
) -> pd.DataFrame:
    """Wählt die Ranglistenmethode je Zielsaison nur aus früheren Saisons.

    So lässt sich ehrlich messen, wie gut die Auswahl selbst funktioniert. Bis
    genügend Testsaisons vorliegen, gilt die Standardregel aus Vorgabe des
    Auftraggebers: Durchschnitt, für neue Kunden die einzige bekannte Saison.
    """
    default = RankingMethod().name
    candidates = detail.loc[detail["kandidat"]]
    seasons = sorted(candidates["target_saison"].unique(), key=season_sort_key)
    rows: list[dict[str, object]] = []
    for position, season in enumerate(seasons):
        earlier = candidates.loc[candidates["target_saison"].isin(seasons[:position])]
        if earlier["target_saison"].nunique() < min_history:
            chosen = default
        else:
            chosen = str(
                earlier.groupby("methode")["abdeckung"].mean().idxmax()
            )
        result = candidates.loc[
            candidates["target_saison"].eq(season)
            & candidates["methode"].eq(chosen)
        ].iloc[0]
        rows.append(
            {
                "target_saison": season,
                "gewaehlte_methode": chosen,
                "abdeckung": float(result["abdeckung"]),
                "abdeckung_bestmoeglich": float(result["abdeckung_bestmoeglich"]),
                "treffer_topk": float(result["treffer_topk"]),
            }
        )
    return pd.DataFrame(rows)


def method_from_name(name: str) -> RankingMethod:
    """Stellt eine Kandidatenmethode aus ihrem Namen wieder her."""
    for method in [*candidate_methods(), *benchmark_methods()]:
        if method.name == name:
            return method
    raise KeyError(f"Unbekannte Ranglistenmethode: {name}")


def describe_method(method: RankingMethod) -> str:
    """Beschreibt eine Ranglistenregel in einem Satz."""
    from src.model_catalog import RANKING_VARIANT_INFO

    return (
        "stabile Kunden nach "
        f"{RANKING_VARIANT_INFO.get(method.stabil, method.stabil)}, neue nach "
        f"{RANKING_VARIANT_INFO.get(method.neu, method.neu)}, schwankende nach "
        f"{RANKING_VARIANT_INFO.get(method.schwankend, method.schwankend)}"
    )


def choose_ranking_method(
    detail: pd.DataFrame,
    min_history: int = 3,
    tolerance: float = 0.01,
) -> tuple[RankingMethod, str]:
    """Wählt die Ranglistenmethode für die kommende Saison.

    Die Standardregel des Auftraggebers wird nur verlassen, wenn die
    zeitkorrekte Auswahl im Rücktest um mehr als ``tolerance`` mehr
    Folgeumsatz abgedeckt hat als die Standardregel selbst. Sonst wäre die
    vermeintlich bessere Methode nur ein Zufallstreffer der Vergangenheit.
    Zurückgegeben wird die Methode und eine kurze Begründung für den Bericht.
    """
    from src.model_selection import percent

    default = RankingMethod()
    candidates = detail.loc[detail["kandidat"]]
    if candidates.empty:
        return default, "Standardregel, weil keine Testsaisons vorliegen"

    nested = nested_ranking_selection(detail, min_history=min_history)
    default_coverage = candidates.loc[
        candidates["methode"].eq(default.name)
        & candidates["target_saison"].isin(nested["target_saison"])
    ]["abdeckung"].mean()
    nested_coverage = nested["abdeckung"].mean()
    if not nested_coverage > default_coverage + tolerance:
        return default, (
            f"Standardregel ({describe_method(default)}), weil die zeitkorrekte "
            "Auswahl einer anderen Kennzahl nicht um mehr als einen Prozentpunkt "
            f"mehr Folgeumsatz abdeckt ({percent(nested_coverage)} gegenüber "
            f"{percent(default_coverage)})"
        )
    best = method_from_name(
        str(candidates.groupby("methode")["abdeckung"].mean().idxmax())
    )
    return best, (
        f"{describe_method(best)}, weil die zeitkorrekte Auswahl deutlich mehr "
        f"Folgeumsatz abdeckt als die Standardregel ({percent(nested_coverage)} "
        f"gegenüber {percent(default_coverage)})"
    )


def key_customers_by_season(
    customer_season: pd.DataFrame,
    seasons: list[str],
    k: int,
    method: RankingMethod,
) -> dict[str, pd.DataFrame]:
    """Bildet für jede Saison die Rangliste aus den jeweiligen Vorsaisons."""
    return {
        season: rank_customers(customer_season, season, k, method)
        for season in seasons
    }
