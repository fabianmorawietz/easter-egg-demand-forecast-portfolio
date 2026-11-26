"""Bewertet individuelle Topkunden-Prognosen fünf Wochen vor Ostern."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.business_rules import load_business_rules
from src.evaluation import rolling_nowcast_backtest
from src.models import baseline_quantity_predictions
from src.prediction import artifact_path


def _build_current_customer_backtest(
    customer_season: pd.DataFrame,
    current_forecast: pd.DataFrame,
    *,
    first_target_year: int = 2017,
) -> pd.DataFrame:
    customers = current_forecast["kundennummer"]
    target = customer_season.loc[
        customer_season["kundennummer"].isin(customers)
        & customer_season["target_observed"]
        & customer_season["osterjahr"].ge(first_target_year)
    ].copy()
    baseline = baseline_quantity_predictions(target)
    result = target[
        ["kundennummer", "saison", "active", "eier"]
    ].rename(
        columns={
            "saison": "target_saison",
            "active": "actual_active",
            "eier": "actual_eier",
        }
    )
    ranks = current_forecast.set_index("kundennummer")["prior_rank"]
    result["prior_rank"] = result["kundennummer"].map(ranks)
    result["forecast_segmentierte_regel"] = (
        baseline["segmentierte_regel"].to_numpy()
    )
    return result


def summarize_customer_reliability(
    detail: pd.DataFrame,
    current_forecast: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    active = detail.loc[detail["actual_eier"].gt(0)].copy()
    model_columns = {
        "preseason": "forecast_preseason",
        "allgemeine_kurve": "forecast_global_pace",
        "individuelle_kurve": "forecast_pace_only",
        "individueller_nowcast": "forecast_nowcast",
    }
    for name, column in model_columns.items():
        active[f"abs_error_{name}"] = (
            active[column] - active["actual_eier"]
        ).abs()
    active["sichtbarer_anteil"] = (
        active["observed_eier"] / active["actual_eier"]
    )

    rows: list[dict[str, object]] = []
    for customer, group in active.groupby("kundennummer"):
        denominator = float(group["actual_eier"].sum())
        row: dict[str, object] = {
            "kundennummer": customer,
            "historische_testfaelle": len(group),
            "typischer_anteil_bis_5_wochen": float(
                group["sichtbarer_anteil"].median()
            ),
            "in_saison_bereits_gestartet_quote": float(
                group["started"].mean()
            ),
        }
        for name in model_columns:
            row[f"wape_{name}"] = float(
                group[f"abs_error_{name}"].sum() / denominator
            )
        rows.append(row)

    reliability = current_forecast[
        [
            "kundennummer",
            "prior_rank",
            "kundensegment",
            "aktive_saisons_bisher",
            "forecast_eier",
        ]
    ].merge(pd.DataFrame(rows), on="kundennummer", how="left")
    reliability["individuelle_kurve_besser"] = (
        reliability["wape_individuelle_kurve"]
        < reliability["wape_allgemeine_kurve"]
    )
    reliability["empfohlene_verlaufskurve"] = "allgemeine_kurve"
    reliability.loc[
        reliability["individuelle_kurve_besser"],
        "empfohlene_verlaufskurve",
    ] = "individuelle_kurve"
    reliability["wape_empfohlene_kurve"] = reliability[
        "wape_allgemeine_kurve"
    ]
    individual_mask = reliability[
        "empfohlene_verlaufskurve"
    ].eq("individuelle_kurve")
    reliability.loc[
        individual_mask,
        "wape_empfohlene_kurve",
    ] = reliability.loc[individual_mask, "wape_individuelle_kurve"]

    reliability["aussagequalitaet"] = "nicht_belastbar"
    enough_history = reliability["historische_testfaelle"].ge(5)
    reliability.loc[
        enough_history & reliability["wape_empfohlene_kurve"].le(0.15),
        "aussagequalitaet",
    ] = "gut"
    reliability.loc[
        enough_history
        & reliability["wape_empfohlene_kurve"].gt(0.15)
        & reliability["wape_empfohlene_kurve"].le(0.25),
        "aussagequalitaet",
    ] = "mittel"
    reliability.loc[
        enough_history & reliability["wape_empfohlene_kurve"].gt(0.25),
        "aussagequalitaet",
    ] = "schwach"
    reliability["typischer_restanteil_ab_5_wochen"] = (
        1 - reliability["typischer_anteil_bis_5_wochen"]
    )
    reliability = reliability.sort_values("prior_rank").reset_index(
        drop=True
    )

    overall: dict[str, float | int] = {
        "historische_kundenfaelle": len(active),
        "preseason_wape": float(
            active["abs_error_preseason"].sum()
            / active["actual_eier"].sum()
        ),
        "global_curve_wape": float(
            active["abs_error_allgemeine_kurve"].sum()
            / active["actual_eier"].sum()
        ),
        "individual_curve_wape": float(
            active["abs_error_individuelle_kurve"].sum()
            / active["actual_eier"].sum()
        ),
        "kunden_mit_mindestens_5_tests": int(enough_history.sum()),
        "individuelle_kurve_besser_bei_ausreichender_historie": int(
            (
                enough_history
                & reliability["individuelle_kurve_besser"]
            ).sum()
        ),
        "qualitaet_gut": int(
            reliability["aussagequalitaet"].eq("gut").sum()
        ),
        "qualitaet_mittel": int(
            reliability["aussagequalitaet"].eq("mittel").sum()
        ),
        "qualitaet_schwach": int(
            reliability["aussagequalitaet"].eq("schwach").sum()
        ),
        "qualitaet_nicht_belastbar": int(
            reliability["aussagequalitaet"].eq(
                "nicht_belastbar"
            ).sum()
        ),
    }
    return reliability, overall


def _write_report(
    path: Path,
    reliability: pd.DataFrame,
    overall: dict[str, float | int],
) -> None:
    display = reliability[
        [
            "prior_rank",
            "kundennummer",
            "historische_testfaelle",
            "typischer_anteil_bis_5_wochen",
            "wape_allgemeine_kurve",
            "wape_individuelle_kurve",
            "empfohlene_verlaufskurve",
            "wape_empfohlene_kurve",
            "aussagequalitaet",
        ]
    ].copy()
    for column in [
        "typischer_anteil_bis_5_wochen",
        "wape_allgemeine_kurve",
        "wape_individuelle_kurve",
        "wape_empfohlene_kurve",
    ]:
        display[column] = display[column].mul(100)
    display = display.rename(
        columns={
            "prior_rank": "Rang_2025_26",
            "kundennummer": "Kundennummer",
            "historische_testfaelle": "Testsaisons",
            "typischer_anteil_bis_5_wochen": (
                "Typisch_bereits_bestellt_Prozent"
            ),
            "wape_allgemeine_kurve": "Fehler_allgemeine_Kurve_Prozent",
            "wape_individuelle_kurve": (
                "Fehler_individuelle_Kurve_Prozent"
            ),
            "empfohlene_verlaufskurve": "Empfohlene_Kurve",
            "wape_empfohlene_kurve": "Historischer_Fehler_Prozent",
            "aussagequalitaet": "Aussagequalitaet",
        }
    )
    lines = [
        "# Einzelkundenprognose fünf Wochen vor Ostern",
        "",
        "## Ergebnis",
        "",
        (
            f"Über {int(overall['historische_kundenfaelle'])} aktive "
            "Kunden-Saison-Fälle sinkt der Mengen-WAPE von "
            f"{overall['preseason_wape']:.1%} vor der Saison auf "
            f"{overall['global_curve_wape']:.1%} mit einer allgemeinen "
            "Bestellkurve und auf "
            f"{overall['individual_curve_wape']:.1%} mit individuellen "
            "Kundenkurven."
        ),
        (
            f"{int(overall['kunden_mit_mindestens_5_tests'])} der 25 Kunden "
            "haben mindestens fünf auswertbare Testsaisons. Bei "
            f"{int(overall['individuelle_kurve_besser_bei_ausreichender_historie'])} "
            "davon ist die individuelle Kurve genauer als die allgemeine."
        ),
        "",
        "## Kundenübersicht",
        "",
        display.to_markdown(index=False, floatfmt=".1f"),
        "",
        "## Bedeutung der Qualitätsstufen",
        "",
        (
            "- `gut`: mindestens fünf Testsaisons und historischer Fehler "
            "höchstens 15 %."
        ),
        (
            "- `mittel`: mindestens fünf Testsaisons und Fehler über 15 % "
            "bis 25 %."
        ),
        (
            "- `schwach`: mindestens fünf Testsaisons, aber Fehler über 25 %."
        ),
        (
            "- `nicht_belastbar`: weniger als fünf historische Testsaisons. "
            "Ein kleiner gemessener Fehler wäre hier nicht stabil genug."
        ),
        "",
        "## Anwendung im Kundengespräch",
        "",
        (
            "Wenn fünf Wochen vor Ostern bereits Bestellungen vorliegen, "
            "wird deren kumulierte Menge durch den historisch erwarteten "
            "bereits sichtbaren Anteil geteilt. Daraus ergibt sich eine "
            "Schätzung der gesamten Saisonmenge; abzüglich der bereits "
            "bestellten Eier ergibt sich die erwartete Restmenge."
        ),
        (
            "Die Empfehlung soll als Bereich mit dokumentiertem historischem "
            "Fehler ausgegeben werden, nicht als exakte Bestellvorgabe. Für "
            "Kunden mit `nicht_belastbar` oder `schwach` ist zusätzlich eine "
            "manuelle Einschätzung erforderlich."
        ),
        "",
        "## Einschränkung",
        "",
        (
            "Die Auswahl zwischen allgemeiner und individueller Kurve wurde "
            "auf denselben historischen Kundenfällen bewertet. Sie ist eine "
            "transparente Entscheidungsregel, aber noch kein vollständig "
            "verschachtelter Modellvergleich. Vor einer automatischen "
            "Kundenempfehlung sollten die Mengeneinheiten und Eierartikel "
            "fachlich bestätigt werden."
        ),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def run_customer_five_week_evaluation(
    *,
    produktgruppe: str = "bunte_eier_34_20",
    processed_dir: str | Path = "data/processed",
    report_dir: str | Path = "reports",
    customer_season_path: str | Path | None = None,
    customer_week_path: str | Path | None = None,
    current_forecast_path: str | Path | None = None,
    output_path: str | Path | None = None,
    detail_path: str | Path | None = None,
    report_path: str | Path | None = None,
) -> dict[str, float | int]:
    """Prüft je Produktgruppe, wie belastbar die Kundenkurven fünf Wochen vor
    Ostern sind. Die Pfade folgen der Namenskonvention der Prognosepipeline."""
    processed = Path(processed_dir)
    if customer_season_path is None:
        customer_season_path = artifact_path(
            processed, "customer_season_eggs", produktgruppe
        )
    if customer_week_path is None:
        customer_week_path = artifact_path(
            processed, "customer_week_eggs", produktgruppe
        )
    if current_forecast_path is None:
        matches = sorted(
            processed.glob(f"key_customer_forecast_*__{produktgruppe}.parquet")
        )
        if not matches:
            raise FileNotFoundError(
                "Keine Topkundenprognose für "
                f"{produktgruppe} gefunden. Bitte zuerst "
                "`python -B -m src.prediction` ausführen."
            )
        current_forecast_path = matches[-1]
    if output_path is None:
        output_path = artifact_path(
            processed, "key_customer_5week_reliability", produktgruppe
        )
    if detail_path is None:
        detail_path = artifact_path(
            processed, "key_customer_5week_backtest", produktgruppe
        )
    if report_path is None:
        report_path = (
            Path(report_dir)
            / f"key_customer_5week_evaluation__{produktgruppe}.md"
        )

    customer_season = pd.read_parquet(customer_season_path)
    customer_week = pd.read_parquet(customer_week_path)
    current_forecast = pd.read_parquet(current_forecast_path)
    backtest = _build_current_customer_backtest(
        customer_season,
        current_forecast,
    )
    detail, _ = rolling_nowcast_backtest(
        backtest,
        customer_week,
        cutoffs=(5,),
    )
    reliability, overall = summarize_customer_reliability(
        detail,
        current_forecast,
    )
    reliability.to_parquet(output_path, index=False)
    detail.to_parquet(detail_path, index=False)
    _write_report(Path(report_path), reliability, overall)
    return {"produktgruppe": produktgruppe, **overall}


def main() -> None:
    rules = load_business_rules()
    results = [
        run_customer_five_week_evaluation(produktgruppe=group)
        for group in rules["forecast_product_groups"]
    ]
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
