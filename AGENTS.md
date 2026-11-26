# Arbeitsregeln für Codex

Vor Änderungen zuerst `PROJECT_CONTEXT.md` und bei fachlichen Fragen
`docs/decisions.md` lesen. Anschließend den aktuellen Codezustand prüfen; die
Dokumentation ersetzt keine Verifikation.

## Kommunikation

- Standardmäßig auf Deutsch antworten.
- Probleme, Unsicherheiten und vorläufige Annahmen früh und klar benennen.
- Fachliche Ergebnisse für einen Laien verständlich erklären.
- Keine scheinpräzisen Prognosen oder Sicherheitsversprechen formulieren.

## Vertrauliche Daten

- Kunden- und Bestelldaten bleiben lokal.
- Dateien unter `data/raw`, `data/processed` und `data/external` niemals
  committen, pushen, hochladen oder in externe Dienste übertragen.
- Keine einzelnen Kundennummern, Bestellzeilen oder Kundenmengen in
  Repository-Dokumentation, Logs oder Beispiele übernehmen.
- Vor einer Veröffentlichung oder Bereitstellung des Dashboards ausdrücklich
  Freigabe, Datenschutzanforderungen und Zugriffsmodell klären.

## Fachliche Leitplanken

- Primäre Geschäftsperiode ist die Ostersaison vom 1. September bis
  einschließlich Ostersonntag, bezeichnet als `YYYY/YY`.
- Gründonnerstag ist der letzte Verkaufstag und der operative Zieltermin.
  Die Saisonabgrenzung endet trotzdem erst am Ostersonntag.
- Verkäufe nach Ostern bis 31. August bleiben außerhalb der Hauptsaison.
- Die Zuordnung zu einer Produktgruppe erfolgt über die Artikelnummer, nie über
  die Artikelbezeichnung. Prognostiziert wird getrennt nach Artikel 44,
  der Kombination 34+20 und Lohnfärben auf den Artikeln 50 und 43
  (Lohnfärben BIO).
- Rohware wird nicht prognostiziert.
- Eine Buchungseinheit entspricht immer 360 Eiern. Entscheidend ist die
  Buchungsmenge.
- Nur Belege mit Präfix `RE` oder `LI` sind Verkäufe. Eine präfixlose
  Belegnummer ist ein Einkauf, alles andere eine interne Buchung.
- Das Belegdatum ist das Rechnungsdatum und Grundlage jeder Zeitrechnung.
- Kundennummern unter `excluded_customers` in `config/business_rules.json`
  (derzeit die eigene Nummer der Färberei) sind keine Kunden und zählen in
  keiner Auswertung als Verkauf.
- Die Regeln in `config/business_rules.json` sind zentral. Änderungen an
  Produktgruppen, Belegpräfixen oder Eiern je Buchungseinheit erfordern eine
  neue Datenaufbereitung und Prognoseausführung.
- Wetter gehört nach aktuellem Backtest nicht in die operative Prognose.
- Das Dashboard ist ein lokales Entscheidungswerkzeug, keine automatische
  Produktionsfreigabe.

## Technische Arbeitsweise

- Bestehende, auch nicht committete Änderungen erhalten und nicht
  überschreiben.
- Für die Analysepipeline verwenden:

  ```bash
  python -B
  ```

- Vollständige Tests:

  ```bash
  python -B -m unittest discover -s tests -v
  ```

- Datenaufbereitung aus der Excel-Quelle:

  ```bash
  python -B -m src.preprocessing "<Pfad zur Excel-Datei>"
  ```

- Prognosepipeline für alle Produktgruppen. Sie testet alle Verfahren
  zeitkorrekt, wählt sie aus, prognostiziert die k umsatzstärksten Kunden
  (Standard aus `config/business_rules.json`, änderbar mit `--k`) und schreibt
  den Bericht `reports/key_customer_model_comparison.md`:

  ```bash
  python -B -m src.prediction
  ```

- Optional, ältere Einzelauswertung fünf Wochen vor Ostern. Der wochenweise
  Rücktest der Prognosepipeline deckt diesen Zeitpunkt inzwischen mit ab:

  ```bash
  python -B -m src.customer_five_week_evaluation
  ```

- Einkaufsentscheidung drei Wochen vor Ostern:

  ```bash
  python -B -m src.purchase_forecast
  ```

- Kundenversion des Dashboards als einzelne Offline-Datei erzeugen. Das Ergebnis
  unter `reports/kundenversion/` enthält Kundennummern und bleibt außerhalb von
  Git:

  ```bash
  python -B -m src.client_dashboard_export
  ```

- Dashboard lokal starten:

  ```bash
  ./dashboard/start_dashboard.sh
  ```

- Vor Abschluss einer fachlichen Änderung zeitkorrekte Rolling Backtests
  ausführen und einfache Baselines mitprüfen.
- Neue Verfahren in die von einfach nach aufwendig sortierten Listen
  eintragen (`QUANTITY_MODELS`, `SHAPE_MODELS`, `UPDATE_METHODS`) und in
  `src/model_catalog.py` verständlich erklären. Die Auswahl erfolgt nur über
  `src/model_selection.py`, nie über den besten Wert im Nachhinein.
- Bei Änderungen an langlebigen Projektentscheidungen `PROJECT_CONTEXT.md`
  beziehungsweise `docs/decisions.md` aktualisieren.

## Definition of Done

- Die Änderung ist im konkreten Repository umgesetzt.
- Relevante Tests und mindestens ein plausibler Daten- oder Dashboard-Smoke-Test
  sind erfolgreich.
- Es wurde geprüft, dass keine vertraulichen Daten neu von Git erfasst werden.
- Annahmen, Grenzen und betroffene Artefakte werden knapp dokumentiert.
