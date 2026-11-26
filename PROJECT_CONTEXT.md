# Projektkontext: Easter Egg Demand Forecast

Stand: 1. November 2026

## Ziel

Für eine Eierfärberei soll abgeschätzt werden, welcher wichtige Kunde in einer
laufenden Ostersaison wahrscheinlich wann wie viele gefärbte Eier noch bestellen
wird. Der operative Schwerpunkt liegt auf dem Restmengen- und Überbestandsrisiko
kurz vor Ostern. Hinzu kommt seit dem 6. September 2026 eine zweite, aggregierte
Frage: Wie viele Eier müssen drei Wochen vor Ostern noch gefärbt werden?

## Aktueller Produktstand

- Lokale Datenaufbereitung aus einer anonymisierten Excel-Historie.
- Stornobereinigte Verkaufstabelle `data/processed/egg_sales.parquet`, getrennt
  nach drei Produktgruppen.
- Je Produktgruppe die k umsatzstärksten Kunden (Standard 25).
- Vier zeitkorrekt geprüfte Bausteine: Rangliste, Saisonmenge,
  Bestellzeitpunkte, Anpassung während der Saison.
- Ehrliche, zeitkorrekte Modellauswahl mit Einfachheits- und Toleranzregel.
- Laienverständlicher Bericht `reports/key_customer_model_comparison.md`.
- Aggregierte Einkaufsprognose zum Stichtag drei Wochen vor Ostern.
- Lokaler Streamlit-MVP unter `dashboard/app.py` mit Umschalter für die
  Produktgruppe, Rückblick je Kunde und Begründung der Verfahren.
- Kundenversion des Dashboards als einzelne Offline-HTML-Datei
  (`src/client_dashboard_export.py`), erzeugt nach `reports/kundenversion/`.
- 83 Unittests sind erfolgreich.

## Fachliche Regeln nach Rücksprache vom 6. September 2026

### Produktgruppen

Die Zuordnung erfolgt ausschließlich über die Artikelnummer. Die
Artikelbezeichnung wird mitgeführt, aber nicht mehr ausgewertet.

| Gruppe | Artikelnummern | Rolle |
| --- | --- | --- |
| `bunte_eier_44` | 44 | eigenständig, laut Auftraggeber wichtig |
| `bunte_eier_34_20` | 34, 20 | gemeinsam, mengenmäßig dominant |
| `lohnfaerben` | 50, 43 | eigenständig, Kunde bringt eigene Eier mit; 43 ist Lohnfärben BIO |

Rohware wird nicht mehr prognostiziert und ist vollständig entfernt.

### Belege

- `RE` und `LI` sind Verkäufe.
- Eine präfixlose Zahl ist ein Einkauf der Färberei.
- Alle anderen Präfixe und Zeilen ohne Belegnummer sind interne Buchungen.
- Das Belegdatum ist das Rechnungsdatum und die Grundlage jeder Zeitrechnung.
- Die eigene Kundennummer der Färberei steht unter `excluded_customers` in
  `config/business_rules.json`. Sie ist kein Kunde und zählt nie als Rechnung
  oder Verkauf. Auf ihr liegen unter anderem alle großen Buchungen ohne
  Belegnummer auf den Produktgruppen; als Verkauf hat sie bisher nie gezählt.

### Mengen und Termine

- Eine Buchungseinheit entspricht immer 360 Eiern.
- Entscheidend ist die Buchungsmenge, nicht die Bezeichnung.
- Gründonnerstag ist der letzte Verkaufstag und operative Zieltermin.
- Die Saisonabgrenzung endet weiterhin am Ostersonntag, damit Buchungen an
  Karfreitag und Karsamstag nicht verloren gehen.
- Rohe Eier reifen 14 Tage vor dem Färben.

### Lohnfärben

Ein Kunde bringt eigene Eier, lässt sie färben und nimmt sie wieder mit. In den
Daten steht dann eine negative und eine positive Buchung derselben Menge auf
einem kundeneigenen Artikel sowie eine Position auf Artikel 50 oder 43. Bei
rund 97 bis 99 Prozent solcher Belege auf Artikel 50 und 43
stimmt die Lohnfärbemenge exakt mit der kundeneigenen Menge überein; eine
Einheit ist damit auch hier 360 Eier. Die Saldierung nach Kunde, Beleg, Datum
und Artikel hebt die Paare auf.

Artikel 43 („Lohnfärben BIO“) gehört seit dem 29. Oktober 2026 zur Gruppe. Er
hat einen eigenen, nennenswerten Kundenstamm. Mehrere Kunden
wechseln zwischen gefärbten Bio-Eiern auf Artikel 44 und Lohnfärben BIO; der
größte von ihnen ist über beide Artikel zusammen sehr stabil.

## Datenfluss

1. `src/preprocessing.py`
   - liest Bestellpositionen,
   - klassifiziert Belege nach Präfix,
   - ordnet Artikelnummern den Produktgruppen zu,
   - schließt artfremde Positionen in Sammelartikeln aus,
   - saldiert Stornos je Kunde, Beleg, Datum und Artikel,
   - ordnet Verkäufe Ostersaisons zu und berechnet Gründonnerstag.
2. `src/feature_engineering.py`
   - erzeugt Kunden-Saison- und Kunden-Wochen-Panels je Produktgruppe,
   - berechnet ausschließlich verzögerte historische Merkmale.
3. `src/prediction.py` steuert je Produktgruppe vier Bausteine:
   - `src/customer_ranking.py`: Wer? Rangliste der k umsatzstärksten Kunden,
   - `src/evaluation.py` mit `src/models.py`: Wie viel? Saisonmenge,
   - `src/order_timing.py`: Wann? Bestellkurven bis Ostern,
   - `src/season_update.py`: Anpassung an eingehende Bestellungen.
   `src/model_selection.py` wählt je Baustein zeitkorrekt das Verfahren,
   `src/forecast_report.py` schreibt den Bericht, `src/model_catalog.py`
   enthält Namen und Erklärungen aller Verfahren.
4. `src/purchase_forecast.py`
   - schätzt aggregiert die Restnachfrage zum Einkaufsstichtag.
5. `src/customer_dashboard.py`
   - berechnet den operativen Kunden-Snapshot für einen Stichtag mit den
     gespeicherten Verfahren, nur bis zum Datenstand.
6. `dashboard/app.py`
   - stellt die lokalen Ergebnisse interaktiv dar.

## Namenskonvention der Artefakte

Jede Produktgruppe schreibt einen eigenen Satz Dateien mit dem Suffix
`__<produktgruppe>`, zum Beispiel
`key_customer_forecast_2026_27__bunte_eier_34_20.parquet`.

## Aktuelle Ergebnisse

Alle Fehler sind erwartbare Fehler aus dem zeitkorrekten Rücktest (WAPE,
Testsaisons 2016/17 bis 2025/26). Herleitung und alle Kandidaten stehen in
`reports/key_customer_model_comparison.md`.

| Baustein | 34+20 | Lohnfärben | Artikel 44 |
| --- | --- | --- | --- |
| Rangliste: Abdeckung Folgeumsatz | 67,1 % | 65,0 % | 70,6 % |
| Saisonmenge: Verfahren | Segmentierte Regel | Segmentierte Regel | Segmentierte Regel |
| Saisonmenge: Fehler je Kunde | 22,4 % | 53,1 % | 117,5 % |
| Saisonmenge: Fehler Summe Topkunden | 8,6 % | 21,9 % | 56,2 % |
| Bestellkurve | Kunde, geglättet | Kunde, geglättet | Kunde, ungeglättet |
| Zeitpunktfehler je 4 Wochen | 25,2 % | 45,6 % | 46,2 % |
| Anpassung früh / mittel / spät | bisherige Regel / bisherige Regel / Vorab plus Rest | Vorab plus Rest durchgehend | bisherige Regel / Vorab plus Rest / Vorab plus Rest |

Wichtigste Befunde:

- Einfache Regeln schlagen lernende Modelle bei 34+20 deutlich. Beim
  Lohnfärben setzt rund jeder sechste Topkunde in einer Saison aus; die
  Wiederkaufquote wirkt im Nachhinein besser, ist zeitkorrekt aber nicht
  verlässlich überlegen.
- Ein Teil der Sprünge bei Artikel 44 ist ein Wechsel zum Lohnfärben BIO
  (Artikel 43), keine echte Nachfrageschwankung. Die Einmalaufträge der
  Saison 2022/23 erklärt das nicht.
- Kunden bestellen nach dem Ostertermin, nicht nach dem Kalender. Genaue
  Bestellwochen sind kaum vorhersagbar, Vierwochenfenster bei 34+20 brauchbar.
- „Vorab plus Rest“ ist in der späten Saison genauer als die reine
  Hochrechnung aus dem Bestelltempo.
- Artikel 44 ist nicht belastbar prognostizierbar: Kein Verfahren ist besser
  als die Nullprognose; seit 2021/22 prägen einmalige Großaufträge die Saisons.

### Gesamtbedarf aller Kunden

Für die Beschaffung zählt die Menge aller Kunden. Bei 34+20 liegt schon „wie
letzte Saison“ vor Saisonbeginn im Mittel 10 Prozent daneben (schlechtester Fall
29 Prozent, 2024/25 mit sprunghaftem Wachstum). Kurze Saisons wuchsen bisher
kaum; 2026/27 ist mit 208 Tagen die kürzeste im Datenbestand. Die Saisonlänge
als Faktor senkte den Fehler zeitkorrekt nur von 9,9 auf 8,8 Prozent und ist
bei zehn Saisons nicht belastbar. Artikel 44 bleibt auch als Gesamtmenge
unvorhersagbar.

Wechselkunden zwischen Artikel 44 und Lohnfärben BIO haben eine gleichmäßige
Gesamtnachfrage, aber eine unvorhersagbare Aufteilung. Eine Prognose über die
Gesamtmenge mal Anteil war für Artikel 44 schlechter als bisher.

### Einkaufsentscheidung drei Wochen vor Ostern

| Gruppe | Testsaisons | WAPE Hochrechnung | WAPE Vorsaison-Mittel | WAPE Kombination |
| --- | ---: | ---: | ---: | ---: |
| `bunte_eier_34_20` | 13 | 17,1 % | 15,9 % | 13,1 % |
| `bunte_eier_44` | 7 | 87,0 % | 132,3 % | 90,0 % |

Zum Stichtag sind historisch rund 60 Prozent der Saisonmenge bereits berechnet.

### Datenstand

Die Bestelldaten reichen bis Mai 2026. Für die laufende Saison 2026/27 zeigt das
Dashboard deshalb nur Vorabprognosen. Erst ein neuer Export mit anschließendem
Lauf von Aufbereitung und Pipeline macht die Anpassung an echte Bestellungen
sichtbar.

## Offene Fragen an den Auftraggeber

1. Bestätigung des Bezeichnungsfilters für Artikel 50. Er widerspricht formal
   der Vorgabe „Bezeichnung ist unerheblich“, folgt aber der Einschränkung, dass
   Verpackungen keine Eier sind.
2. Bestätigen, dass Lieferscheine (`LI`) eigenständige Verkäufe sind. Die
   Daten sprechen dafür: keine taggleichen Doppelungen mit Rechnungen und nur
   in wenigen Fällen Sammelrechnungen.
3. Wurde Artikel 20 durch Artikel 34 ersetzt? Artikel 20 bricht in der Saison
   2025/26 auf einen Bruchteil seiner früheren Menge ein, während 34 zulegt.
4. Wie viele Eier fasst eine Buchungseinheit bei Positionen, die in Schachteln
   statt in 360er-Einheiten gezählt werden?
5. Gibt es bekannte Vorbestellungen, Reservierungen oder Rahmenvereinbarungen?
6. Können Wechselkunden zwischen Artikel 44 und Lohnfärben BIO vor der Saison
   gefragt werden, ob sie kaufen oder eigene Eier färben lassen? Das lohnt sich
   vor allem beim größten von ihnen (rund 22 Prozent der Änderungen von Saison zu
   Saison). Die Hauptursache sind Einmalaufträge (rund 58 Prozent); sie klärt
   diese Nachfrage nicht.
7. Ist ein wöchentlicher Datenexport während der Saison möglich?
8. Für eine spätere Bestandsrisiko-Ansicht: aktueller Bestand, geplante
   Produktion, offene Aufträge, gewünschter Restbestand nach Ostern. Die
   Einkäufe in der Excel sind dafür unvollständig (2020 bis 2023 deutlich
   weniger Einkauf als Verkauf erfasst).

## Nächste fachliche Prüfungen

1. Artikelstammliste vom Auftraggeber einholen und den Bezeichnungsfilter durch
   eine belastbare Artikelnummernliste ersetzen.
2. Mit dem Auftraggeber klären, ob für Artikel 44 bekannte Großaufträge oder
   Rahmenvereinbarungen vorab gemeldet werden können; ohne solche Information
   bleibt die Gruppe nicht prognostizierbar.
3. Variationskoeffizienten-Schwelle 0,50 zeitkorrekt gegen Alternativen testen.
4. Nach dem ersten Export der Saison 2026/27 die Anpassung im Dashboard mit
   echten Bestellungen prüfen.
5. Erst danach Bestands- und Produktionsdaten integrieren.

## Wichtige Dateien

- `config/business_rules.json`: alle fachlichen Regeln an einer Stelle
- `src/preprocessing.py`: Belegklassifizierung, Produktgruppen, Saisonlogik
- `src/feature_engineering.py`: Kundenpanels und Features je Produktgruppe
- `src/customer_ranking.py`: Rangliste der umsatzstärksten Kunden
- `src/models.py`: Mengenmodelle von einfachen Regeln bis Gradient Boosting
- `src/evaluation.py`: Rolling Backtests der Saisonmenge
- `src/order_timing.py`: Bestellkurven und Zeitfenster
- `src/season_update.py`: Anpassung während der Saison
- `src/model_selection.py`: zeitkorrekte Modellauswahl
- `src/prediction.py`: Prognosepipeline je Produktgruppe
- `src/forecast_report.py`, `src/model_catalog.py`: Bericht und Erklärungen
- `src/purchase_forecast.py`: aggregierte Einkaufsentscheidung
- `src/customer_dashboard.py`: Dashboard-Berechnungslogik
- `dashboard/app.py`: Streamlit-Oberfläche
- `src/client_dashboard_export.py`, `src/client_dashboard_template.html`:
  Offline-Kundenversion des Dashboards
- `docs/decisions.md`: fachliche und technische Entscheidungen
- `reports/key_customer_model_comparison.md`: Modellvergleich und Prognose
  (lokal, enthält Kundennummern)

## Wiederaufnahme in einem neuen Task

1. `AGENTS.md` vollständig lesen.
2. `PROJECT_CONTEXT.md` und die relevanten Einträge in `docs/decisions.md`
   lesen.
3. Aktuellen Git-Status und betroffene Codepfade prüfen.
4. Bei Datenfragen die lokalen Parquet-Schemata verifizieren, aber keine
   Kundendaten ausgeben oder übertragen.
5. Vor Änderungen die relevante Testbasis ausführen.

Die Zusammenfassung ist ein Einstieg, nicht die alleinige Wahrheit. Code,
Konfiguration und aktuelle Artefakte haben Vorrang.
