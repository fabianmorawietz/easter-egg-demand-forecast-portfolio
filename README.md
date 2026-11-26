# Bedarfsprognose für eine Ostereier-Färberei

Ein Projekt für einen echten Auftraggeber, einen mittelständischen Betrieb, der
Eier für die Ostersaison färbt. Die Fragen des Betriebs:

1. **Wer** von den wichtigen Kunden bestellt in der kommenden Saison,
   **wie viel** und **wann**?
2. **Wie viele Eier** müssen drei Wochen vor Ostern noch gefärbt werden? Zu
   diesem Zeitpunkt kauft der Betrieb zum letzten Mal Rohware nach.

> **Hinweis zu Daten und Anonymisierung:** Dieses Repository enthält nur Code,
> Tests und Dokumentation. Die Bestelldaten des Auftraggebers sind vertraulich
> und nicht enthalten. Diese Fassung ist anonymisiert: Firmenname, Standort,
> absolute Absatzmengen, Preise und Kundennummern wurden entfernt oder durch
> Platzhalter ersetzt. Fehlerquoten aus den Rücktests sind unverändert.

## Vorgehen

- **Fachregeln zuerst.** Mit dem Auftraggeber wurde geklärt, was als Verkauf
  zählt (Belegpräfixe), wie Produktgruppen über Artikelnummern abgegrenzt
  werden und wann eine Saison endet (1. September bis Ostersonntag,
  Gründonnerstag als letzter Verkaufstag). Alle Regeln stehen zentral in
  [`config/business_rules.json`](config/business_rules.json).
- **Datenaufbereitung.** Aus einem Excel-Export der Warenwirtschaft entsteht
  eine stornobereinigte Verkaufstabelle je Produktgruppe. Dazu gehören das
  Saldieren von Stornos, das Ausfiltern von Fremdpositionen auf
  Sammelartikeln und die Zuordnung zu wandernden Ostersaisons.
- **Vier getrennte Bausteine:** Kundenrangliste (wer?), Saisonmenge (wie
  viel?), Bestellverlauf (wann?) und Anpassung an eingehende Bestellungen
  während der Saison.
- **Zeitkorrekte Rücktests.** Jedes Verfahren wird in Rolling-Origin-Backtests
  geprüft (Testsaisons 2016/17 bis 2025/26). Jede Prognose kennt nur die Daten,
  die zu diesem Zeitpunkt wirklich vorlagen.
- **Ehrliche Modellauswahl.** Auch die Auswahl des Verfahrens wird zeitkorrekt
  wiederholt. Ein aufwendigeres Verfahren ersetzt ein einfacheres nur, wenn es
  um mehr als einen Prozentpunkt besser ist
  ([`src/model_selection.py`](src/model_selection.py)).

Verglichen wurden 13 Verfahren für die Saisonmenge: von „wie letzte Saison“
über gewichtete Mittel und eine segmentierte Regel bis zu Gradient Boosting
(`HistGradientBoostingRegressor`) in drei Varianten. Dazu kam die Nullprognose
als Maßstab.

## Wichtigste Ergebnisse

| Baustein (Hauptproduktgruppe) | Ergebnis |
| --- | --- |
| Saisonmenge je Kunde | 22 % Abweichung (WAPE) mit einer einfachen segmentierten Regel. Gradient Boosting lag rund zehn Punkte dahinter. |
| Summe der wichtigsten Kunden | rund 9 % Abweichung |
| Bestellzeitpunkt | Genaue Wochen sind kaum vorhersagbar (60–96 %), Vierwochenfenster mit rund 25 % brauchbar. |
| Einkaufsentscheidung 3 Wochen vor Ostern | 13 % Abweichung mit einer verschachtelt gewichteten Mischung (Hochrechnung 17 %, Vorsaison-Mittel 16 %) |

Weitere Erkenntnisse:

- **Einfach schlägt komplex**, wenn je Kunde nur rund zehn Saisons vorliegen.
  Die lernenden Modelle sahen im Nachhinein teils besser aus, zeitkorrekt
  ausgewählt aber nicht.
- **Eine Produktgruppe ist nicht belastbar prognostizierbar.** Einmalige
  Großaufträge prägen sie, und kein Verfahren schlägt dort die Nullprognose.
  Das Dashboard kennzeichnet sie deshalb ausdrücklich, statt eine
  Scheingenauigkeit zu zeigen.
- **Wetter hilft nicht.** Weder Wochenwetter noch Osterwetter verbesserten die
  Prognose im Rücktest
  ([`reports/weather_evaluation.md`](reports/weather_evaluation.md),
  [`reports/easter_weather_evaluation.md`](reports/easter_weather_evaluation.md)).

Alle Entscheidungen samt Begründung stehen im
[Entscheidungsprotokoll](docs/decisions.md), der Projektstand in
[`PROJECT_CONTEXT.md`](PROJECT_CONTEXT.md).

## Ergebnisse für den Auftraggeber

- **Lokales Streamlit-Dashboard** ([`dashboard/app.py`](dashboard/app.py)):
  Prognose je Kunde zu einem frei wählbaren Stichtag, mit Spanne,
  Aussagequalität und Rückblick.
- **Offline-Kundenversion** als einzelne HTML-Datei ohne Server
  ([`src/client_dashboard_export.py`](src/client_dashboard_export.py)), damit
  keine Kundendaten auf einen Server müssen.

## Struktur

```text
config/      fachliche Regeln (Produktgruppen, Belegpräfixe, Saison)
src/         Aufbereitung, Merkmale, Modelle, Rücktests, Modellauswahl, Berichte
dashboard/   Streamlit-Oberfläche
tests/       Unittests mit synthetischen Daten
docs/        Entscheidungsprotokoll
reports/     Wetter-Auswertungen (ohne Kundenbezug)
```

## Ausführen

Ohne die vertraulichen Originaldaten laufen nur die Tests:

```bash
python -m unittest discover -s tests -v
```

Mit eigenen Daten im gleichen Format:

```bash
python -m src.preprocessing "<Pfad zur Excel-Datei>"
python -m src.prediction
python -m src.purchase_forecast
./dashboard/start_dashboard.sh
```

Technik: Python, pandas, scikit-learn, Streamlit, Plotly.

Umgesetzt mit Unterstützung von KI-Coding-Assistenten. Die Arbeitsregeln, die
ich ihnen vorgegeben habe, stehen in [`AGENTS.md`](AGENTS.md).
