"""Einkaufsentscheidung drei Wochen vor Ostern.

Zu diesem Zeitpunkt kauft die Färberei noch einmal in größerer Menge rohe Eier
ein. Rohe Eier sind unkritisch: Sie lassen sich weiterverkaufen. Die eigentliche
Frage ist, wie viele davon gefärbt werden sollen. Dieses Modul schätzt deshalb
die gesamte noch ausstehende Nachfrage der laufenden Saison je Produktgruppe.

Die Schätzung läuft bewusst aggregiert über alle Kunden und nicht nur über die
Topkunden, weil für den Einkauf die Gesamtmenge zählt. Sie stützt sich auf eine
einzige, gut prüfbare Größe: den Anteil der Saisonmenge, der zum Stichtag
historisch bereits berechnet war.

Alle historischen Anteile stammen ausschließlich aus abgeschlossenen Saisons vor
der jeweiligen Zielsaison. Damit bleibt der Rücktest zeitlich korrekt.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.business_rules import load_business_rules
from src.feature_engineering import season_sort_key
from src.preprocessing import SEASON_START_MONTH, easter_sunday


_RULES = load_business_rules()
CUTOFF_WEEKS = int(_RULES["purchase_decision_weeks_before_easter"])
CUTOFF_DAYS = CUTOFF_WEEKS * 7
RIPENING_DAYS = int(_RULES["ripening_days"])
LAST_SELLING_DAY_OFFSET = int(_RULES["last_selling_day_offset_days"])
DEFAULT_HISTORY_SEASONS = 3


def season_totals(
    egg_sales: pd.DataFrame,
    produktgruppe: str,
    cutoff_days: int = CUTOFF_DAYS,
) -> pd.DataFrame:
    """Stellt je Saison die zum Stichtag sichtbare Menge der Gesamtmenge gegenüber.

    ``tage_bis_ostern`` zählt rückwärts. Eine Buchung liegt genau dann am oder
    vor dem Stichtag, wenn sie mindestens ``cutoff_days`` Tage vor Ostern liegt.
    """
    sales = egg_sales.loc[
        egg_sales["ist_saison"]
        & egg_sales["saison"].notna()
        & egg_sales["produktgruppe"].eq(produktgruppe)
    ].copy()
    if sales.empty:
        raise ValueError(f"Keine Saisonverkäufe für Produktgruppe {produktgruppe}.")

    sichtbar = sales["anzahl_eier"].where(
        sales["tage_bis_ostern"].ge(cutoff_days),
        0,
    )
    sales = sales.assign(eier_sichtbar=sichtbar)
    totals = (
        sales.groupby("saison", as_index=False)
        .agg(
            eier_gesamt=("anzahl_eier", "sum"),
            eier_bis_stichtag=("eier_sichtbar", "sum"),
            kunden=("kundennummer", "nunique"),
        )
        .sort_values("saison", key=lambda values: values.map(season_sort_key))
        .reset_index(drop=True)
    )
    totals["eier_nach_stichtag"] = (
        totals["eier_gesamt"] - totals["eier_bis_stichtag"]
    )
    totals["anteil_bis_stichtag"] = totals["eier_bis_stichtag"].div(
        totals["eier_gesamt"].where(totals["eier_gesamt"] > 0)
    )
    return totals


def season_for_date(reference: pd.Timestamp) -> str:
    """Bestimmt die Ostersaison, in die ein Datum fällt.

    Ein Datum ab dem Saisonstartmonat gehört bereits zur Saison des folgenden
    Osterfestes. Damit zeigt die Einkaufssicht immer die laufende Saison und
    nicht die zuletzt abgeschlossene.
    """
    reference = pd.Timestamp(reference)
    easter_year = reference.year + (1 if reference.month >= SEASON_START_MONTH else 0)
    return f"{easter_year - 1}/{easter_year % 100:02d}"


def _expected_share(history: pd.DataFrame) -> float:
    """Mittelt den sichtbaren Anteil über die herangezogenen Vorsaisons."""
    shares = history["anteil_bis_stichtag"].dropna()
    if shares.empty:
        return float("nan")
    return float(shares.mean())


def rolling_purchase_backtest(
    egg_sales: pd.DataFrame,
    produktgruppe: str,
    cutoff_days: int = CUTOFF_DAYS,
    history_seasons: int = DEFAULT_HISTORY_SEASONS,
) -> pd.DataFrame:
    """Prüft die Restmengenschätzung zeitlich korrekt über alle Testsaisons.

    Für jede Zielsaison werden nur die davor abgeschlossenen Saisons verwendet.
    Als Vergleich dient die einfachste sinnvolle Alternative: der Mittelwert der
    tatsächlichen Restmengen der Vorsaisons.
    """
    totals = season_totals(egg_sales, produktgruppe, cutoff_days)
    rows: list[dict[str, object]] = []

    for position in range(history_seasons, len(totals)):
        history = totals.iloc[max(0, position - history_seasons):position]
        target = totals.iloc[position]
        expected_share = _expected_share(history)
        if not np.isfinite(expected_share) or expected_share <= 0:
            continue

        observed = float(target["eier_bis_stichtag"])
        actual_remaining = float(target["eier_nach_stichtag"])
        estimated_total = observed / expected_share
        # Die Restmenge kann nie negativ sein.
        estimated_remaining = max(estimated_total - observed, 0.0)
        naive_remaining = float(history["eier_nach_stichtag"].mean())

        rows.append(
            {
                "produktgruppe": produktgruppe,
                "saison": target["saison"],
                "stichtag_wochen_vor_ostern": cutoff_days // 7,
                "erwarteter_sichtbarer_anteil": expected_share,
                "eier_bis_stichtag": observed,
                "prognose_saisonmenge": estimated_total,
                "prognose_restmenge": estimated_remaining,
                "restmenge_naiv": naive_remaining,
                "tatsaechliche_restmenge": actual_remaining,
                "tatsaechliche_saisonmenge": float(target["eier_gesamt"]),
                "fehler_restmenge": estimated_remaining - actual_remaining,
                "fehler_naiv": naive_remaining - actual_remaining,
            }
        )

    return pd.DataFrame(rows)


CANDIDATE_WEIGHTS = tuple(np.round(np.arange(0.0, 1.01, 0.05), 2))


def _best_weight(history: pd.DataFrame) -> float:
    """Wählt das Mischungsgewicht, das auf den Vorsaisons am besten war."""
    actual = history["tatsaechliche_restmenge"]
    if actual.sum() <= 0:
        return 0.5
    errors = {
        weight: (
            (
                weight * history["prognose_restmenge"]
                + (1 - weight) * history["restmenge_naiv"]
                - actual
            )
            .abs()
            .sum()
        )
        for weight in CANDIDATE_WEIGHTS
    }
    return float(min(errors, key=errors.get))


def add_nested_blend(
    backtest: pd.DataFrame,
    min_history: int = 3,
    fallback_weight: float = 0.5,
) -> pd.DataFrame:
    """Mischt Hochrechnung und naiven Vergleich ohne optimistische Selbstauswahl.

    Das Mischungsgewicht wird für jede Zielsaison ausschließlich auf den davor
    liegenden Testsaisons bestimmt. Solange dafür zu wenig Saisons vorliegen,
    gilt ein fest gesetztes, nicht angepasstes Gewicht von 50 Prozent.
    """
    if backtest.empty:
        return backtest.assign(
            gewicht_hochrechnung=pd.Series(dtype=float),
            prognose_restmenge_kombiniert=pd.Series(dtype=float),
            fehler_kombiniert=pd.Series(dtype=float),
        )

    result = backtest.sort_values(
        "saison",
        key=lambda values: values.map(season_sort_key),
    ).reset_index(drop=True)

    weights: list[float] = []
    for position in range(len(result)):
        history = result.iloc[:position]
        if len(history) < min_history:
            weights.append(fallback_weight)
        else:
            weights.append(_best_weight(history))

    result["gewicht_hochrechnung"] = weights
    result["prognose_restmenge_kombiniert"] = (
        result["gewicht_hochrechnung"] * result["prognose_restmenge"]
        + (1 - result["gewicht_hochrechnung"]) * result["restmenge_naiv"]
    )
    result["fehler_kombiniert"] = (
        result["prognose_restmenge_kombiniert"] - result["tatsaechliche_restmenge"]
    )
    return result


def summarize_purchase_backtest(backtest: pd.DataFrame) -> dict[str, float | int]:
    """Fasst den Rücktest in wenigen, gut interpretierbaren Kennzahlen zusammen."""
    if backtest.empty:
        return {"testsaisons": 0}

    actual = backtest["tatsaechliche_restmenge"].sum()
    if not actual:
        return {"testsaisons": int(len(backtest))}

    summary = {
        "testsaisons": int(len(backtest)),
        "wape_restmenge_hochrechnung": float(
            backtest["fehler_restmenge"].abs().sum() / actual
        ),
        "wape_restmenge_naiv": float(backtest["fehler_naiv"].abs().sum() / actual),
        "bias_restmenge_hochrechnung": float(
            backtest["fehler_restmenge"].sum() / actual
        ),
        "mittlerer_sichtbarer_anteil": float(
            backtest["erwarteter_sichtbarer_anteil"].mean()
        ),
    }
    if "fehler_kombiniert" in backtest:
        summary["wape_restmenge_kombiniert"] = float(
            backtest["fehler_kombiniert"].abs().sum() / actual
        )
        summary["bias_restmenge_kombiniert"] = float(
            backtest["fehler_kombiniert"].sum() / actual
        )
        summary["zuletzt_gewaehltes_gewicht"] = float(
            backtest["gewicht_hochrechnung"].iat[-1]
        )
    return summary


def purchase_snapshot(
    egg_sales: pd.DataFrame,
    produktgruppe: str,
    season: str,
    cutoff_days: int = CUTOFF_DAYS,
    history_seasons: int = DEFAULT_HISTORY_SEASONS,
    blend_weight: float | None = None,
) -> dict[str, object]:
    """Erzeugt die Einkaufssicht für eine einzelne Saison zum Stichtag.

    ``blend_weight`` ist das im Rücktest zeitlich korrekt ermittelte Gewicht der
    Hochrechnung gegenüber dem Vorsaison-Durchschnitt. Ohne Angabe wird nur die
    reine Hochrechnung ausgewiesen.

    Ist die Saison noch nicht begonnen, liegt keine sichtbare Menge vor. Dann
    bleibt nur der Durchschnitt der Vorsaisons als grobe Orientierung.
    """
    totals = season_totals(egg_sales, produktgruppe, cutoff_days)
    known = totals.loc[
        totals["saison"].map(season_sort_key) < season_sort_key(season)
    ]
    history = known.tail(history_seasons)
    expected_share = _expected_share(history)

    easter_year = season_sort_key(season)
    easter_date = easter_sunday(easter_year)
    cutoff_date = easter_date - pd.Timedelta(days=cutoff_days)
    last_selling_day = easter_date - pd.Timedelta(days=LAST_SELLING_DAY_OFFSET)

    target = totals.loc[totals["saison"].eq(season)]
    observed = float(target["eier_bis_stichtag"].iat[0]) if not target.empty else 0.0

    if np.isfinite(expected_share) and expected_share > 0 and observed > 0:
        estimated_total = observed / expected_share
        grundlage = "Hochrechnung aus dem bisherigen Bestellstand"
    elif not history.empty:
        estimated_total = float(history["eier_gesamt"].mean())
        grundlage = "Durchschnitt der Vorsaisons, noch keine Bestellungen dieser Saison"
    else:
        estimated_total = float("nan")
        grundlage = "keine ausreichende Historie"

    # Ohne Bestellstand lässt sich nichts hochrechnen. Die Saisonmenge minus null
    # wäre die ganze Saison und nicht der zum Stichtag offene Rest.
    estimated_remaining = (
        max(estimated_total - observed, 0.0)
        if observed > 0 and np.isfinite(estimated_total)
        else float("nan")
    )
    naive_remaining = (
        float(history["eier_nach_stichtag"].mean())
        if not history.empty
        else float("nan")
    )
    if blend_weight is not None and np.isfinite(estimated_remaining) and np.isfinite(naive_remaining):
        combined_remaining = (
            blend_weight * estimated_remaining + (1 - blend_weight) * naive_remaining
        )
    elif observed > 0:
        combined_remaining = estimated_remaining
    else:
        combined_remaining = naive_remaining
    return {
        "produktgruppe": produktgruppe,
        "saison": season,
        "stichtag": cutoff_date,
        "stichtag_wochen_vor_ostern": cutoff_days // 7,
        "letzter_verkaufstag": last_selling_day,
        "tage_stichtag_bis_letzter_verkaufstag": int(
            (last_selling_day - cutoff_date).days
        ),
        "reifezeit_tage": RIPENING_DAYS,
        "faerbbar_ab": cutoff_date + pd.Timedelta(days=RIPENING_DAYS),
        "erwarteter_sichtbarer_anteil": expected_share,
        "eier_bis_stichtag": observed,
        "prognose_saisonmenge": estimated_total,
        "prognose_restmenge_hochrechnung": estimated_remaining,
        "restmenge_naiv": naive_remaining,
        "gewicht_hochrechnung": (
            float(blend_weight) if blend_weight is not None else float("nan")
        ),
        "prognose_restmenge": combined_remaining,
        "grundlage": grundlage,
        "verwendete_vorsaisons": int(len(history)),
    }


def _write_report(
    path: Path,
    snapshots: list[dict[str, object]],
    backtests: dict[str, pd.DataFrame],
    summaries: dict[str, dict[str, float | int]],
) -> None:
    lines = [
        "# Einkaufsentscheidung drei Wochen vor Ostern",
        "",
        (
            f"Stichtag ist {CUTOFF_WEEKS} Wochen vor Ostersonntag. Geschätzt "
            "wird die gesamte noch ausstehende Nachfrage der laufenden Saison "
            "bis zum Saisonende. Die Zahl beantwortet die Frage, wie viele Eier "
            "noch gefärbt werden müssen, nicht wie viele Rohware eingekauft "
            "werden soll: Nicht gefärbte Rohware lässt sich weiterverkaufen."
        ),
        "",
        "## Aktuelle Einschätzung",
        "",
        "| Produktgruppe | Saison | Stichtag | bereits berechnet | erwartete Restmenge | Grundlage |",
        "| --- | --- | --- | ---: | ---: | --- |",
    ]
    for snapshot in snapshots:
        remaining = snapshot["prognose_restmenge"]
        observed = snapshot["eier_bis_stichtag"]
        lines.append(
            "| {gruppe} | {saison} | {stichtag} | {observed:,.0f} | {remaining} | {grundlage} |".format(
                gruppe=snapshot["produktgruppe"],
                saison=snapshot["saison"],
                stichtag=pd.Timestamp(snapshot["stichtag"]).date(),
                observed=observed,
                remaining=(
                    f"{remaining:,.0f}" if np.isfinite(remaining) else "–"
                ),
                grundlage=snapshot["grundlage"],
            ).replace(",", ".")
        )

    lines += [
        "",
        "## Wie verlässlich ist diese Zahl?",
        "",
        (
            "Der Rücktest wiederholt die Schätzung für jede vergangene Saison "
            "und verwendet dabei ausschließlich Wissen, das zum jeweiligen "
            "Stichtag vorlag. Als Vergleich dient der Mittelwert der "
            "tatsächlichen Restmengen der drei Vorsaisons."
        ),
        "",
        (
            "Das Mischungsgewicht der Kombination wird für jede Zielsaison nur "
            "aus den davor liegenden Testsaisons bestimmt. Es ist damit kein "
            "nachträglich bestangepasster Wert."
        ),
        "",
        "| Produktgruppe | Testsaisons | WAPE Hochrechnung | WAPE Vorsaison-Mittel | WAPE Kombination | Verzerrung Kombination | mittlerer sichtbarer Anteil |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for group, summary in summaries.items():
        if summary.get("testsaisons", 0) == 0:
            lines.append(f"| {group} | 0 | – | – | – | – | – |")
            continue
        lines.append(
            (
                "| {gruppe} | {n} | {wape:.1%} | {naiv:.1%} | {kombi:.1%} "
                "| {bias:+.1%} | {anteil:.1%} |"
            ).format(
                gruppe=group,
                n=summary["testsaisons"],
                wape=summary["wape_restmenge_hochrechnung"],
                naiv=summary["wape_restmenge_naiv"],
                kombi=summary.get("wape_restmenge_kombiniert", float("nan")),
                bias=summary.get("bias_restmenge_kombiniert", float("nan")),
                anteil=summary["mittlerer_sichtbarer_anteil"],
            ).replace(".", ",")
        )

    lines += [
        "",
        "## Grenzen",
        "",
        (
            "- Die Schätzung unterstellt, dass sich der Bestellverlauf einer "
            "Saison ähnlich verteilt wie in den Vorsaisons. Ein außergewöhnlich "
            "früher oder später Ostertermin kann diese Annahme verletzen."
        ),
        (
            "- Bekannte Rahmenaufträge, Reservierungen und Einzelereignisse sind "
            "nicht enthalten."
        ),
        (
            "- Die Reifezeit von "
            f"{RIPENING_DAYS} Tagen ist in der Zahl nicht abgezogen. Sie "
            "begrenzt lediglich, ab wann die jetzt gekauften Eier färbbar sind."
        ),
        (
            "- Lohnfärben ist bewusst nicht enthalten: Dort bringt der Kunde "
            "seine eigenen Eier mit, ein Rohwareneinkauf ist dafür nicht nötig."
        ),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_purchase_forecast(
    egg_sales_path: str | Path = "data/processed/egg_sales.parquet",
    output_dir: str | Path = "data/processed",
    report_path: str | Path = "reports/purchase_decision_evaluation.md",
    produktgruppen: list[str] | None = None,
    history_seasons: int = DEFAULT_HISTORY_SEASONS,
    saison: str | None = None,
) -> list[dict[str, object]]:
    """Erzeugt Einkaufsprognose und Rücktest für die relevanten Produktgruppen.

    Ohne ``saison`` gilt die Saison des heutigen Tages. Liegt für sie noch kein
    Bestellstand vor, weist der Snapshot das über sein Feld ``grundlage`` aus.
    """
    egg_sales = pd.read_parquet(egg_sales_path)
    groups = produktgruppen or list(_RULES["purchase_relevant_product_groups"])
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    current_season = saison or season_for_date(pd.Timestamp.today())

    snapshots: list[dict[str, object]] = []
    backtests: dict[str, pd.DataFrame] = {}
    summaries: dict[str, dict[str, float | int]] = {}
    for group in groups:
        backtest = add_nested_blend(
            rolling_purchase_backtest(
                egg_sales,
                group,
                history_seasons=history_seasons,
            )
        )
        backtests[group] = backtest
        summaries[group] = summarize_purchase_backtest(backtest)
        # Für die laufende Saison gilt das Gewicht, das der Rücktest zuletzt
        # allein aus abgeschlossenen Saisons abgeleitet hat.
        blend_weight = (
            _best_weight(backtest) if len(backtest) >= 3 else None
        )
        snapshots.append(
            purchase_snapshot(
                egg_sales,
                group,
                current_season,
                history_seasons=history_seasons,
                blend_weight=blend_weight,
            )
        )

    combined = pd.concat(backtests.values(), ignore_index=True)
    combined.to_parquet(output / "purchase_decision_backtest.parquet", index=False)
    pd.DataFrame(snapshots).to_parquet(
        output / "purchase_decision_snapshot.parquet",
        index=False,
    )
    _write_report(Path(report_path), snapshots, backtests, summaries)
    return [
        {"produktgruppe": group, **summaries[group]}
        for group in groups
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Schätzt die noch ausstehende Saisonnachfrage zum Einkaufsstichtag."
        )
    )
    parser.add_argument("--egg-sales", default="data/processed/egg_sales.parquet")
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument(
        "--report",
        default="reports/purchase_decision_evaluation.md",
    )
    parser.add_argument("--produktgruppe", action="append")
    parser.add_argument(
        "--saison",
        help="Saison wie 2025/26; ohne Angabe die Saison des heutigen Tages.",
    )
    args = parser.parse_args()
    result = run_purchase_forecast(
        args.egg_sales,
        args.output_dir,
        args.report,
        produktgruppen=args.produktgruppe,
        saison=args.saison,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
