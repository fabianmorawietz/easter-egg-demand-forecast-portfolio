"""Erklärt Modellvergleich und Prognose in einem lokalen Markdown-Bericht.

Der Bericht richtet sich an Leser ohne Statistikkenntnisse. Jede Entscheidung
wird mit den Zahlen begründet, auf denen sie beruht. Er enthält
Kundennummern und bleibt deshalb lokal (siehe ``.gitignore``).
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from src.business_rules import load_business_rules
from src.feature_engineering import season_sort_key
from src.model_catalog import (
    QUANTITY_MODEL_INFO,
    RANKING_VARIANT_INFO,
    SHAPE_MODEL_INFO,
    UPDATE_METHOD_INFO,
    explanation,
    label,
)
from src.model_selection import seasonal_scores, wape
from src.season_update import PHASE_LABELS, PHASES, UPDATE_METHODS

if TYPE_CHECKING:
    from src.prediction import GroupAnalysis


def _pct(value: float, digits: int = 1) -> str:
    if value is None or not np.isfinite(value):
        return "–"
    return f"{value * 100:.{digits}f} %".replace(".", ",")


def _decimal(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def _eggs(value: float) -> str:
    if value is None or not np.isfinite(value):
        return "–"
    return f"{value:,.0f}".replace(",", ".")


def _table(headers: list[str], rows: list[list[str]], align: list[str] | None = None) -> list[str]:
    align = align or ["---"] * len(headers)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(align) + " |",
    ]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return lines


def _group_label(group: str) -> str:
    return load_business_rules()["product_group_labels"].get(group, group)


def _summary_section(analyses: list[GroupAnalysis]) -> list[str]:
    lines = [
        "## Das Wichtigste in Kürze",
        "",
    ]
    rows = []
    for analysis in analyses:
        summary = analysis.summary
        quantity = summary["menge"]
        timing = summary["zeitpunkt"]
        verdict = (
            "nicht belastbar"
            if quantity["nicht_belastbar"]
            else ("brauchbar" if quantity["wape_erwartet"] <= 0.35 else "grobe Orientierung")
        )
        rows.append(
            [
                _group_label(analysis.produktgruppe),
                label(QUANTITY_MODEL_INFO, quantity["modell"]),
                _pct(quantity["wape_erwartet"]),
                _pct(quantity["wape_summe_topk"]),
                label(SHAPE_MODEL_INFO, timing["modell"]),
                _pct(timing["wape_erwartet"]),
                verdict,
            ]
        )
    lines += _table(
        [
            "Produktgruppe",
            "Saisonmenge: Verfahren",
            "Fehler je Kunde",
            "Fehler Summe aller Topkunden",
            "Zeitpunkt: Verfahren",
            "Fehler Zeitpunkt (4 Wochen)",
            "Einschätzung",
        ],
        rows,
        ["---", "---", "---:", "---:", "---", "---:", "---"],
    )
    lines += [
        "",
        "So sind die Fehler zu lesen: 20 % heißt, dass die Prognosen bei 100.000 "
        "tatsächlich bestellten Eiern in Summe um 20.000 Eier daneben lagen. Der "
        "Fehler je Kunde ist der Wert, mit dem man auch künftig rechnen sollte "
        "(Erklärung unter „So wurde geprüft“). Über alle Topkunden zusammen "
        "gleichen sich einzelne Abweichungen teilweise aus; deshalb ist der "
        "Fehler der Summe kleiner.",
        "",
    ]
    for analysis in analyses:
        summary = analysis.summary
        update = summary["anpassung"]
        methods = "; ".join(
            f"{PHASE_LABELS[phase]} „{label(UPDATE_METHOD_INFO, update[phase]['verfahren'])}“"
            for phase in PHASES
        )
        lines.append(
            f"- **{_group_label(analysis.produktgruppe)}:** Anpassung während der "
            f"Saison: {methods}."
        )
        if summary["menge"]["nicht_belastbar"]:
            lines.append(
                "  **Achtung:** Kein Verfahren sagt die Einzelmengen dieser Gruppe "
                "besser voraus als die Annahme, dass gar nichts bestellt wird. Die "
                "Zahlen je Kunde sind keine Entscheidungsgrundlage."
            )
    lines.append("")
    return lines


def _method_section() -> list[str]:
    return [
        "## So wurde geprüft",
        "",
        (
            "**Rücktest:** Für jede vergangene Saison wird so getan, als stünde "
            "man kurz vor ihrem Beginn. Jedes Verfahren darf nur die Saisons davor "
            "kennen und muss die Zielsaison vorhersagen. Danach wird mit dem "
            "tatsächlichen Ergebnis verglichen. So entsteht ein ehrliches Bild, "
            "wie gut ein Verfahren in der Praxis gewesen wäre."
        ),
        "",
        (
            "**Fehlermaß (WAPE):** Summe aller Abweichungen in Eiern, geteilt "
            "durch die Summe der tatsächlich bestellten Eier. Große Kunden zählen "
            "dadurch stärker als kleine. 0 % wäre perfekt; 100 % erreicht schon "
            "die Nullprognose, die immer null vorhersagt."
        ),
        "",
        (
            "**Ehrliche Auswahl:** Wer nachträglich aus vielen Verfahren das beste "
            "aussucht, überschätzt dessen Genauigkeit, weil ein Teil des "
            "Vorsprungs Zufall ist. Deshalb wird die Auswahl selbst ebenfalls "
            "zeitkorrekt wiederholt: Für jede Saison zählt nur, welches Verfahren "
            "in den Saisons davor am besten war. Zwei feste Regeln halten das "
            "Ergebnis nachvollziehbar:"
        ),
        "",
        (
            "1. Ein neues Verfahren ersetzt das bisherige Standardverfahren nur, "
            "wenn diese zeitkorrekte Auswahl um mehr als einen Prozentpunkt "
            "genauer war als der Standard. Kleinere Vorsprünge sind nicht von "
            "Zufall zu unterscheiden."
        ),
        (
            "2. Liegen Verfahren weniger als einen Prozentpunkt auseinander, gewinnt "
            "das einfachere."
        ),
        "",
        (
            "**Welcher Fehler wird angegeben?** Bleibt es beim Standardverfahren, "
            "gilt dessen Fehler im Rücktest, denn es stand vorher fest. Wurde "
            "gewechselt, gilt der Fehler der zeitkorrekten Auswahl. Er ist meist "
            "etwas höher als der Wert des Siegers im Nachhinein, aber ehrlicher."
        ),
        "",
    ]


def _ranking_section(analyses: list[GroupAnalysis]) -> list[str]:
    k = analyses[0].k if analyses else 25
    lines = [
        "## Schritt 1: Wer sind die größten Kunden?",
        "",
        (
            f"Ausgewählt werden je Produktgruppe die {k} Kunden mit dem höchsten "
            "Umsatz in dieser Gruppe. Gemessen wird über die letzten drei Saisons, "
            "abhängig vom Kundentyp:"
        ),
        "",
        (
            "- **stabil**: mindestens zwei Saisons, in jeder gekauft, Schwankung "
            "höchstens 50 % um den Durchschnitt. Bewertet mit dem Durchschnitt."
        ),
        "- **neu**: erst eine Saison Kunde.",
        "- **schwankend**: Kauflücken oder starke Ausschläge.",
        "",
        (
            "Für neue und schwankende Kunden wurden mehrere Kennzahlen getestet. "
            "Maßstab ist, wie viel Umsatz der Folgesaison die ausgewählten Kunden "
            "tatsächlich gebracht haben (Abdeckung). Die bestmögliche Abdeckung "
            "hätten die tatsächlich größten Kunden der Folgesaison erreicht, die "
            "vorher niemand kennt."
        ),
        "",
    ]
    rows = []
    for analysis in analyses:
        ranking = analysis.summary["rangliste"]
        rows.append(
            [
                _group_label(analysis.produktgruppe),
                RANKING_VARIANT_INFO.get(ranking["neu"], ranking["neu"]),
                RANKING_VARIANT_INFO.get(ranking["schwankend"], ranking["schwankend"]),
                _pct(ranking["abdeckung"]),
                _pct(ranking["abdeckung_bestmoeglich"]),
                _pct(ranking["treffer_topk"]),
            ]
        )
    lines += _table(
        [
            "Produktgruppe",
            "Neue Kunden",
            "Schwankende Kunden",
            "Abdeckung",
            "bestmöglich",
            "Treffer der echten Top-k",
        ],
        rows,
        ["---", "---", "---", "---:", "---:", "---:"],
    )
    lines.append("")
    for analysis in analyses:
        lines.append(f"- **{_group_label(analysis.produktgruppe)}:** {analysis.summary['rangliste']['begruendung']}.")
    lines += ["", "Vergleich ausgewählter Ranglisten (Abdeckung des Folgeumsatzes):", ""]
    reference = {
        "neu_letzte_saison__schwankend_durchschnitt": "Standardregel (Durchschnitt, neue Kunden: letzte Saison)",
        "alle_letzte_saison": "Alle Kunden nur nach letzter Saison",
        "eier_letzte_saison": "Bisherige Auswahl: Eier der letzten Saison",
    }
    rows = []
    for name, description in reference.items():
        row = [description]
        for analysis in analyses:
            values = analysis.ranking_detail.loc[
                analysis.ranking_detail["methode"].eq(name), "abdeckung"
            ]
            row.append(_pct(values.mean()) if not values.empty else "–")
        rows.append(row)
    lines += _table(
        ["Rangliste", *[_group_label(analysis.produktgruppe) for analysis in analyses]],
        rows,
        ["---", *["---:"] * len(analyses)],
    )
    lines.append("")
    return lines


def _quantity_section(analyses: list[GroupAnalysis]) -> list[str]:
    from src.evaluation import QUANTITY_MODELS

    lines = [
        "## Schritt 2: Wie viel bestellt ein Kunde in der Saison?",
        "",
        "Getestet wurden diese Verfahren, sortiert von einfach nach aufwendig:",
        "",
    ]
    lines += _table(
        ["Verfahren", "Idee"],
        [
            [label(QUANTITY_MODEL_INFO, model), explanation(QUANTITY_MODEL_INFO, model)]
            for model in [*QUANTITY_MODELS, "nullprognose"]
        ],
    )
    lines += [
        "",
        "Fehler je Kunde im Rücktest (im Nachhinein gemessen; fett: gewählt):",
        "",
    ]
    rows = []
    for model in [*QUANTITY_MODELS, "nullprognose"]:
        row = [label(QUANTITY_MODEL_INFO, model)]
        for analysis in analyses:
            detail = analysis.quantity_detail
            value = _pct(wape(detail["actual_eier"], detail[f"forecast_{model}"]))
            if analysis.summary["menge"]["modell"] == model:
                value = f"**{value}**"
            row.append(value)
        rows.append(row)
    lines += _table(
        ["Verfahren", *[_group_label(analysis.produktgruppe) for analysis in analyses]],
        rows,
        ["---", *["---:"] * len(analyses)],
    )
    lines.append("")
    for analysis in analyses:
        quantity = analysis.summary["menge"]
        detail = analysis.quantity_detail
        lines += [
            f"### {_group_label(analysis.produktgruppe)}",
            "",
            f"- Entscheidung: {quantity['begruendung']}",
            (
                f"- Zu erwartender Fehler je Kunde: {_pct(quantity['wape_erwartet'])}. "
                f"Über alle Topkunden zusammen: {_pct(quantity['wape_summe_topk'])}."
            ),
            (
                f"- {_pct(quantity['anteil_kunden_ohne_kauf'], 0)} der ausgewählten Kunden "
                "haben in der jeweiligen Zielsaison gar nicht bestellt."
            ),
        ]
        weights = analysis.summary["gelernte_gewichte"]
        lines.append(
            "- Das Verfahren „Gelernte Gewichte“ hat aus der Vergangenheit "
            f"gelernt: letzte Saison {_decimal(weights['gewicht_letzte_saison'])}, "
            f"vorletzte {_decimal(weights['gewicht_vorletzte_saison'])}, "
            f"drittletzte {_decimal(weights['gewicht_drittletzte_saison'])}. Eine "
            "Summe unter 1 bedeutet, dass Kunden im Mittel schrumpfen oder "
            "abspringen."
        )
        chosen = f"forecast_{quantity['modell']}"
        per_season = seasonal_scores(
            detail,
            [chosen, "forecast_zeitkorrekt"],
            "actual_eier",
        )
        lines += ["", "Fehler je Testsaison:", ""]
        lines += _table(
            ["Saison", label(QUANTITY_MODEL_INFO, chosen), "zeitkorrekte Auswahl", "damals gewähltes Verfahren"],
            [
                [
                    season,
                    _pct(per_season.loc[season, chosen]),
                    _pct(per_season.loc[season, "forecast_zeitkorrekt"]),
                    label(
                        QUANTITY_MODEL_INFO,
                        str(
                            detail.loc[detail["target_saison"].eq(season), "modell_zeitkorrekt"].iat[0]
                        ),
                    ),
                ]
                for season in per_season.index
            ],
            ["---", "---:", "---:", "---"],
        )
        lines.append("")
    return lines


def _timing_section(analyses: list[GroupAnalysis]) -> list[str]:
    from src.order_timing import SHAPE_MODELS

    lines = [
        "## Schritt 3: Wann bestellt ein Kunde?",
        "",
        (
            "Eine Bestellkurve verteilt die Saisonmenge auf die Wochen vor Ostern. "
            "Um nur den Zeitpunkt zu prüfen, wird hier die tatsächliche Saisonmenge "
            "verteilt. Getestet wurden:"
        ),
        "",
    ]
    lines += _table(
        ["Bestellkurve", "Idee"],
        [[label(SHAPE_MODEL_INFO, model), explanation(SHAPE_MODEL_INFO, model)] for model in SHAPE_MODELS],
    )
    lines += ["", "Zeitpunktfehler in Vierwochenfenstern (fett: gewählt):", ""]
    rows = []
    for model in SHAPE_MODELS:
        row = [label(SHAPE_MODEL_INFO, model)]
        for analysis in analyses:
            errors = analysis.shape_errors
            value = errors.loc[
                errors["messung"].eq("nur_zeitpunkt")
                & errors["modell"].eq(model)
                & errors["aufloesung_wochen"].eq(4),
                "wape",
            ]
            text = _pct(float(value.iat[0])) if not value.empty else "–"
            if analysis.summary["zeitpunkt"]["modell"] == model:
                text = f"**{text}**"
            row.append(text)
        rows.append(row)
    lines += _table(
        ["Bestellkurve", *[_group_label(analysis.produktgruppe) for analysis in analyses]],
        rows,
        ["---", *["---:"] * len(analyses)],
    )
    lines += [
        "",
        "Wie genau ist der Zeitpunkt je nach Fensterbreite? (gewählte Kurve, im Nachhinein gemessen)",
        "",
    ]
    rows = []
    for analysis in analyses:
        timing = analysis.summary["zeitpunkt"]
        rows.append(
            [
                _group_label(analysis.produktgruppe),
                _pct(timing["wape_1_woche"]),
                _pct(timing["wape_2_wochen"]),
                _pct(timing["wape_4_wochen"]),
                _pct(timing["wape_menge_und_zeitpunkt_4_wochen"]),
            ]
        )
    lines += _table(
        [
            "Produktgruppe",
            "genaue Woche",
            "2-Wochen-Fenster",
            "4-Wochen-Fenster",
            "Menge und Zeitpunkt zusammen (4 Wochen)",
        ],
        rows,
        ["---", "---:", "---:", "---:", "---:"],
    )
    lines += [
        "",
        (
            "Die letzte Spalte prüft beides zugleich: die vorab geschätzte Menge, "
            "verteilt mit der Bestellkurve, gegen die tatsächlichen Bestellungen je "
            "Vierwochenfenster. Das ist die ehrlichste Antwort auf die Frage "
            "„Wer bestellt wann wie viel?“ vor Saisonbeginn."
        ),
        "",
    ]
    for analysis in analyses:
        lines.append(
            f"- **{_group_label(analysis.produktgruppe)}:** {analysis.summary['zeitpunkt']['begruendung']}"
        )
    lines.append("")
    return lines


def _update_section(analyses: list[GroupAnalysis]) -> list[str]:
    lines = [
        "## Schritt 4: Wie passt sich die Prognose während der Saison an?",
        "",
        (
            "Sobald Bestellungen eingehen, wird die Saisonmenge neu geschätzt. "
            "Dabei zählen die Vorabprognose, die bisher bestellte Menge und der "
            "Anteil, den der Kunde laut Bestellkurve üblicherweise schon bestellt "
            "hätte. Getestet wurden:"
        ),
        "",
    ]
    lines += _table(
        ["Verfahren", "Idee"],
        [[label(UPDATE_METHOD_INFO, method), explanation(UPDATE_METHOD_INFO, method)] for method in UPDATE_METHODS],
    )
    lines += [
        "",
        (
            "Jede Testsaison wurde Woche für Woche nachgespielt. Bewertet wird der "
            "Fehler der noch offenen Restmenge, denn die bereits bestellte Menge "
            "ist bekannt. Je Saisonphase wird ein Verfahren gewählt."
        ),
        "",
    ]
    for analysis in analyses:
        detail = analysis.update_detail
        lines += [f"### {_group_label(analysis.produktgruppe)}", ""]
        rows = []
        for method in UPDATE_METHODS:
            row = [label(UPDATE_METHOD_INFO, method)]
            for phase in PHASES:
                phase_rows = detail.loc[detail["phase"].eq(phase)]
                text = _pct(wape(phase_rows["actual_restmenge"], phase_rows[f"rest_{method}"]))
                if analysis.summary["anpassung"][phase]["verfahren"] == method:
                    text = f"**{text}**"
                row.append(text)
            rows.append(row)
        lines += _table(
            ["Fehler der Restmenge", *[PHASE_LABELS[phase] for phase in PHASES]],
            rows,
            ["---", *["---:"] * len(PHASES)],
        )
        lines.append("")
        for phase in PHASES:
            lines.append(f"- {PHASE_LABELS[phase]}: {analysis.summary['anpassung'][phase]['begruendung']}")
        lines += ["", "Verlauf über die Saison (Fehler der geschätzten Saisonmenge je Kunde):", ""]
        rows = []
        intervals = analysis.update_intervals.set_index("wochen_bis_ostern")
        for weeks in (24, 20, 16, 12, 8, 6, 4, 3, 2, 1):
            cutoff_rows = detail.loc[detail["wochen_bis_ostern"].eq(weeks)]
            if cutoff_rows.empty:
                continue
            total = cutoff_rows["actual_eier"].sum()
            rows.append(
                [
                    str(weeks),
                    _pct(cutoff_rows["bisher_bestellt"].sum() / total if total else np.nan, 0),
                    _pct(wape(cutoff_rows["actual_eier"], cutoff_rows["gesamt_vorabprognose"])),
                    _pct(wape(cutoff_rows["actual_eier"], cutoff_rows["gesamt_gewaehlt"])),
                    (
                        f"{_decimal(intervals.loc[weeks, 'untere_grenze'])} bis "
                        f"{_decimal(intervals.loc[weeks, 'obere_grenze'])}"
                        if weeks in intervals.index
                        else "–"
                    ),
                ]
            )
        lines += _table(
            [
                "Wochen vor Ostern",
                "bereits bestellt",
                "Fehler ohne Anpassung",
                "Fehler mit Anpassung",
                "Spanne (8 von 10 Fällen, Faktor)",
            ],
            rows,
            ["---:", "---:", "---:", "---:", "---"],
        )
        lines.append("")
    lines += [
        (
            "Die Spanne liest sich so: Ein Faktor von 0,80 bis 1,20 bedeutet, dass die "
            "tatsächliche Saisonmenge in acht von zehn vergangenen Fällen zwischen "
            "80 % und 120 % der Schätzung lag. Eine Untergrenze von 0 heißt, dass "
            "mehr als jeder zehnte Kunde am Ende gar nicht bestellt hat."
        ),
        "",
    ]
    return lines


def _forecast_section(analyses: list[GroupAnalysis]) -> list[str]:
    lines = []
    for analysis in analyses:
        forecast = analysis.forecast.sort_values("rang")
        windows = analysis.window_forecast
        summary = analysis.summary
        lines += [
            f"## Prognose {analysis.target_season}: {_group_label(analysis.produktgruppe)}",
            "",
            (
                f"Vorabprognose mit „{label(QUANTITY_MODEL_INFO, summary['menge']['modell'])}“, "
                f"Bestellzeitpunkte mit „{label(SHAPE_MODEL_INFO, summary['zeitpunkt']['modell'])}“. "
                f"Summe: {_eggs(summary['prognose']['summe_eier'])} Eier "
                f"(Spanne {_eggs(summary['prognose']['summe_untere_grenze'])} bis "
                f"{_eggs(summary['prognose']['summe_obere_grenze'])}, abgeleitet aus "
                "den Summenfehlern der Testsaisons; sie ist schmaler als die Summe "
                "der Einzelspannen, weil sich Abweichungen einzelner Kunden ausgleichen)."
            ),
            "",
        ]
        if summary["menge"]["nicht_belastbar"]:
            lines += [
                "**Achtung:** Für diese Gruppe sind die Einzelmengen nicht belastbar "
                "(siehe Schritt 2). Die Tabelle zeigt sie nur der Vollständigkeit halber.",
                "",
            ]
        rows = []
        for row in forecast.itertuples(index=False):
            customer_windows = windows.loc[
                windows["kundennummer"].astype(str).eq(str(row.kundennummer))
            ].nlargest(2, "forecast_eier")
            main_windows = "; ".join(
                f"{window.zeitfenster_von:%d.%m.}–{window.zeitfenster_bis:%d.%m.}: "
                f"{_eggs(window.forecast_eier)} "
                f"({window.saisons_mit_bestellung}/{window.saisons_betrachtet})"
                for window in customer_windows.itertuples(index=False)
                if window.forecast_eier > 0
            )
            rows.append(
                [
                    str(int(row.rang)),
                    str(row.kundennummer),
                    str(row.kundentyp),
                    _eggs(float(row.forecast_eier)),
                    f"{_eggs(float(row.forecast_untere_grenze))} bis {_eggs(float(row.forecast_obere_grenze))}",
                    main_windows or "–",
                ]
            )
        lines += _table(
            [
                "Rang",
                "Kunde",
                "Typ",
                "Vorabprognose Eier",
                "Spanne",
                "Hauptbestellfenster: erwartete Eier (bestellt in x von y Vorsaisons)",
            ],
            rows,
            ["---:", "---", "---", "---:", "---", "---"],
        )
        lines.append("")
    return lines


def _limits_section() -> list[str]:
    return [
        "## Grenzen",
        "",
        (
            "- Alle Verfahren schreiben die Vergangenheit fort. Neue Großaufträge, "
            "Kundenverluste oder Preisänderungen kennen sie nicht."
        ),
        (
            "- Genaue Bestellwochen sind kaum vorhersagbar. Verlässlich sind "
            "allenfalls Vierwochenfenster."
        ),
        (
            "- Die Spannen beruhen auf Abweichungen der Vergangenheit. Sie sind kein "
            "Versprechen, dass künftige Abweichungen nicht größer ausfallen."
        ),
        (
            "- Das Dashboard aktualisiert die Prognosen erst, wenn ein neuer Export "
            "mit Bestellungen der laufenden Saison eingespielt wurde."
        ),
        "",
        "## Begriffe",
        "",
        "- **Rücktest:** nachträgliche Prüfung eines Verfahrens an vergangenen Saisons, jeweils nur mit dem damaligen Wissen.",
        "- **WAPE:** Summe der Abweichungen geteilt durch die Summe der tatsächlichen Mengen.",
        "- **Zeitkorrekte Auswahl:** Auch die Wahl des Verfahrens wird für jede Saison nur mit dem damaligen Wissen getroffen.",
        "- **Vorabprognose:** Schätzung der Saisonmenge vor der ersten Bestellung.",
        "- **Restmenge:** was ein Kunde ab dem Stichtag bis Saisonende noch bestellt.",
        "",
    ]


def write_report(analyses: list[GroupAnalysis], path: Path) -> None:
    """Schreibt den vollständigen Bericht für alle Produktgruppen."""
    if not analyses:
        return
    first = analyses[0]
    test_seasons = sorted(
        {season for analysis in analyses for season in analysis.quantity_detail["target_saison"]},
        key=season_sort_key,
    )
    lines = [
        f"# Wer bestellt wann wie viel? Modellvergleich und Prognose {first.target_season}",
        "",
        (
            f"Erstellt am {date.today():%d.%m.%Y} · Datenbasis bis Saison "
            f"{first.source_season} · je Produktgruppe die {first.k} umsatzstärksten "
            f"Kunden · Testsaisons {test_seasons[0]} bis {test_seasons[-1]}"
        ),
        "",
        "Dieser Bericht enthält Kundennummern und bleibt lokal.",
        "",
    ]
    lines += _summary_section(analyses)
    lines += _method_section()
    lines += _ranking_section(analyses)
    lines += _quantity_section(analyses)
    lines += _timing_section(analyses)
    lines += _update_section(analyses)
    lines += _forecast_section(analyses)
    lines += _limits_section()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
