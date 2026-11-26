# Entscheidungsprotokoll

Stand: 1. November 2026

## D-001: Ostersaison als primäre Zeitachse

**Entscheidung:** Die Hauptsaison läuft vom 1. September bis einschließlich
Ostersonntag und wird als `YYYY/YY` bezeichnet.

**Grund:** Kalenderjahre teilen eine zusammenhängende Verkaufs- und
Produktionssaison. Verkäufe nach Ostern bis Ende August bleiben außerhalb der
Hauptsaison.

## D-002: Belege zunächst gleich behandeln

**Entscheidung:** Rechnung, Lieferschein, unterschiedliche Präfixe und
Belegnummern ohne Präfix werden gleich behandelt.

**Grund:** Der Auftraggeber erklärte, dass Rechnung und Lieferschein beim
Abholen gemeinsam ausgegeben werden. Für weitere Präfixe liegt noch keine
abweichende Fachdefinition vor.

## D-003: Eierartikel und Mengeneinheit sind vorläufig

**Entscheidung:** Bezeichnungen, die nach Entfernen eines bedeutungslosen Firmenpräfixes mit
`Bunte Eier` oder `Rohware` beginnen, gelten vorläufig als Eierartikel. Eine
Buchungseinheit entspricht standardmäßig 360 Eiern; Artikelausnahmen können in
`config/business_rules.json` hinterlegt werden.

**Grund:** Dies entspricht dem bisher verfügbaren Kundenwissen, ist aber noch
nicht vollständig durch einen Artikelstamm bestätigt.

**Folge:** Keine produktive Mengenempfehlung vor fachlicher Bestätigung.

## D-004: Stornos innerhalb derselben Beleggruppe saldieren

**Entscheidung:** Positionen werden nach Kunde, Beleg, Datum, Artikel und
Bezeichnung saldiert. Nur positive, vollständige Nettomengen werden in
`egg_sales.parquet` übernommen. Abschlussbuchungen werden ausgeschlossen.

**Grund:** Fehlende Gesamtpreise treten häufig gemeinsam mit addierten und
subtrahierten Mengen auf und entsprechen wahrscheinlich Stornobewegungen.

## D-005: Top 25 als operativer MVP-Fokus

**Entscheidung:** Der erste operative Kundenfokus liegt auf den 25
mengenstärksten Kunden der bekannten Vorsaison.

**Grund:** Diese Kunden tragen den überwiegenden Teil der Menge und des
wirtschaftlichen Risikos. Die Auswahl erfolgt ausschließlich aus einer bereits
bekannten Saison, um Zukunftswissen zu vermeiden.

**Aktualisiert:** Ausgewählt wird seit D-022 nach Umsatz je Produktgruppe über
drei Saisons, nicht mehr nach Eiern der Vorsaison.

## D-006: Segmentierte Regel als Vorabmengenmodell

**Entscheidung:** Für die Vorabprognose wird derzeit die `segmentierte_regel`
verwendet:

- weniger als drei Werte: letzte Saison,
- Variationskoeffizient der letzten drei Werte über 0,50: Median,
- sonst: gewichteter Dreijahreswert 60/30/10.

**Grund:** Sie war im zeitkorrekten Rolling Backtest genauer als letzte Saison,
Median allein, Trendfortschreibung und das getestete gepoolte
Gradient-Boosting-Modell.

**Offen:** Schwellenwert 0,50 systematisch optimieren und Stabilität
kontrollieren.

## D-007: Gepooltes Gradient Boosting nicht operativ verwenden

**Entscheidung:** Der getestete `HistGradientBoostingRegressor` wird nicht als
operative Punktprognose verwendet.

**Grund:** Er hatte im Rolling Backtest einen höheren Mengenfehler und
unterschätzte besonders seltene Großkunden.

**Abgrenzung:** Das ist keine generelle Ablehnung von Machine Learning oder
XGBoost. Andere Zielgrößen, Segmente, Features und Modelle wurden noch nicht
abschließend geprüft.

## D-008: Keine frühe Abwanderungsstrafe

**Entscheidung:** Aus einer frühen Nichtbestellung wird keine
Abwanderungswahrscheinlichkeit von der Mengenprognose abgezogen.

**Grund:** Bereits gestartete Kunden bestellten historisch fast immer später
erneut. Eine frühe Nichtbestellung ist kein belastbarer Abwanderungsbeleg.

**Aktualisiert:** Wo „Vorab plus Rest“ gilt (D-026), sinkt die Schätzung eines
Kunden ohne Bestellung anteilig um den Teil der Saison, der schon vorbei ist.
Das ist keine pauschale Abwanderungsstrafe, sondern im Rücktest genauer.

## D-009: Saisonmenge und Bestellverlauf trennen

**Entscheidung:** Gesamtmenge und zeitlicher Verlauf werden separat modelliert.

**Grund:** Die Saisonmenge ist wesentlich stabiler als eine exakte
Wochenverteilung. Vierwochenfenster sind für Kapazitätsplanung geeigneter als
verbindliche Wochenprognosen.

## D-010: Dynamische Aktualisierung nach Saisonfortschritt

**Entscheidung:**

- vor erster Bestellung und ab zwölf Wochen: Vorabprognose,
- sechs bis elf Wochen: Mischung aus Vorabprognose und Tempohochrechnung,
- ab fünf Wochen: derzeit reine Tempohochrechnung,
- Begrenzung auf 25 bis 400 Prozent der Vorabprognose und mindestens die
  beobachtete Menge.

**Grund:** Der Bestellfortschritt verbesserte die Prognose näher an Ostern
deutlich.

**Offen:** Den abrupten Methodenwechsel durch eine kontinuierlich aus
Backtests gelernte Gewichtung ersetzen oder empirisch bestätigen.

**Aktualisiert:** Seit D-026 wird das Verfahren je Phase im Rücktest gewählt.
Die reine Tempohochrechnung der späten Phase ist dabei unterlegen.

## D-011: Verlaufskurve glätten

**Entscheidung:** Eine kundenspezifische Kurve wird mit der gemeinsamen
mengengewichteten Top-25-Kurve geglättet. Die historisch bessere Variante wird
je Kunde bevorzugt.

**Grund:** Reine Kundenkurven sind bei wenigen oder wechselhaften Saisons
rauschbehaftet.

**Einschränkung:** Die Kurvenauswahl wurde bisher nicht vollständig
verschachtelt evaluiert und kann daher optimistisch sein. Die gemeinsame Kurve
ist keine echte Ähnlichkeitsgruppe.

**Aktualisiert:** Seit D-025 gilt eine zeitkorrekt gewählte Kurve je
Produktgruppe. Die Wahl je Kunde wurde als eigenes Verfahren getestet und war
nicht besser.

## D-012: Wetter nicht in die operative Prognose aufnehmen

**Entscheidung:** Wetter wird aktuell nicht verwendet.

**Grund:** Weder breite wöchentliche Wettermerkmale noch tatsächliches
Osterwetter als optimistischer Ersatz für historische Wetterprognosen
verbesserten die relevanten Produktgruppen stabil.

## D-013: Dashboard lokal und erklärbar

**Entscheidung:** Der MVP läuft lokal als Streamlit-Anwendung und zeigt
Punktwert, Restmenge, Fehlerorientierung, Aussagequalität und Verlauf.

**Grund:** Kundendaten bleiben lokal; die Prognose soll im Kundengespräch
nachvollziehbar sein und keine Blackbox-Genauigkeit vortäuschen.

## D-014: Bestandsrisiko später ergänzen

**Entscheidung:** Die Bestandsrisiko-Ansicht wird erst nach Verfügbarkeit von
Bestand, Produktion, offenen Aufträgen und gewünschtem Restbestand umgesetzt.

**Grund:** Ohne diese Eingaben wäre eine Überbestandsanzeige nicht fachlich
belastbar.

## D-015: Vertrauliche Artefakte nicht versionieren

**Entscheidung:** Roh-, Zwischen-, Prognose- und Wetterdaten unter `data/`
bleiben lokal und werden von Git ignoriert.

**Grund:** Die Bestellungshistorie ist vertrauliches Kundenmaterial. Auch
pseudonymisierte Kundennummern und abgeleitete Prognosen werden nicht ohne
Freigabe veröffentlicht.

## D-016: Belegpräfix bestimmt die fachliche Bedeutung

**Entscheidung:** `D-002` ist aufgehoben. Als Verkauf gelten nur Belege mit den
Präfixen `RE` und `LI`. Eine präfixlose Belegnummer ist ein Einkauf der
Färberei. Alle übrigen Präfixe (Kasse, Inventur, Korrektur, Abschluss,
Jahresausgleich und weitere) sowie Zeilen ohne Belegnummer sind interne
Buchungen und zählen nicht als Verkauf.

**Grund:** Auskunft des Auftraggebers vom 6. September 2026. Die Datenlage
stützt sie: Die präfixlosen Positionen bestehen fast ausschließlich aus
Rohwareartikeln und berühren die gefärbten Eier praktisch nicht.

**Folge:** Die Prognosemengen sinken gegenüber dem bisherigen Stand, weil
insbesondere Positionen ohne Belegnummer mit sehr großen Mengen entfallen.
Die Verkaufspräfixe stehen als Liste in `config/business_rules.json`.

**Aktualisiert:** Diese Positionen gehören vollständig zur eigenen
Kundennummer der Färberei und sind interne Buchungen (D-029).

## D-017: Artikelnummer statt Bezeichnung, getrennt nach Produktgruppen

**Entscheidung:** `D-003` ist in Teilen aufgehoben. Die Zuordnung erfolgt allein
über die Artikelnummer. Prognostiziert wird getrennt nach drei Produktgruppen:
Artikel 44, die Kombination 34+20 und Lohnfärben auf Artikel 50. Rohware wird
nicht mehr prognostiziert und ist vollständig aus Aufbereitung, Modellen und
Dashboard entfernt. Eine Buchungseinheit entspricht immer 360 Eiern.

**Grund:** Auskunft des Auftraggebers vom 6. September 2026. Die Bezeichnungen
sind je Artikelnummer uneinheitlich; allein Artikel 20 und 34 tragen zusammen
mehrere hundert verschiedene Schreibweisen.

**Folge:** Bisherige Fehlzuordnungen entfallen, etwa eine als
„Bunte Eier Bodenhaltung“ bezeichnete Position auf dem Lohnfärbe-Artikel 50.

**Aktualisiert:** Das Lohnfärben umfasst seit D-030 auch Artikel 43.

## D-018: Artfremde Positionen in Sammelartikeln ausschließen

**Entscheidung:** Für Produktgruppen, deren Artikelnummer im Quellsystem als
Sammelnummer dient, verlangt `config/business_rules.json` zusätzlich ein
Bezeichnungsmuster. Für Artikel 50 muss die Bezeichnung `lohnf` enthalten.

**Grund:** Artikel 50 trägt neben Lohnfärben auch Speditionskosten, Etiketten,
Paletten, Zwischenlagen sowie Anlagegüter wie einen Hochhubwagen. Ohne diesen
Filter würde jede solche Zeile mit 360 Eiern je Einheit hochgerechnet. Allein
zwei gebrauchte Verpackungsposten hätten das Lohnfärben der Saison 2025/26 auf
mehr als das Zehnfache der tatsächlichen Menge aufgebläht.

**Folge:** Die betroffenen Positionen werden ausgeschlossen und
in `data_quality_summary.json` ausgewiesen. Der Auftraggeber muss die Regel
bestätigen, da sie seiner Vorgabe „Bezeichnung ist unerheblich“ formal
widerspricht. Sie folgt aber seiner eigenen Einschränkung, dass Verpackungen
keine Eier sind.

## D-019: Gründonnerstag als operativer Zieltermin

**Entscheidung:** Gründonnerstag ist der letzte Verkaufstag und wird als
Stichtag geführt. Die Saisonabgrenzung endet weiterhin am Ostersonntag.

**Grund:** Auskunft des Auftraggebers vom 6. September 2026. Die Saison bleibt
bis Ostersonntag offen, damit die Buchungen an Karfreitag und Karsamstag
nicht verloren gehen; sie machen weniger als ein Prozent der Saisonmenge aus und sind über
`nach_letztem_verkaufstag` erkennbar.

## D-020: Einkaufsentscheidung als eigene aggregierte Prognose

**Entscheidung:** Drei Wochen vor Ostern schätzt `src/purchase_forecast.py` die
gesamte noch ausstehende Saisonnachfrage über alle Kunden hinweg, getrennt je
Produktgruppe. Lohnfärben bleibt ausgenommen.

**Grund:** Der Auftraggeber kauft zu diesem Zeitpunkt Rohware nach. Zu viel
Rohware ist unkritisch, weil sie weiterverkauft werden kann. Entscheidend ist,
wie viele Eier gefärbt werden sollen. Beim Lohnfärben bringt der Kunde eigene
Eier mit, ein Rohwareneinkauf ist dafür nicht nötig; diese Abgrenzung ist in
`purchase_relevant_product_groups` konfigurierbar und noch zu bestätigen.

**Folge:** Die Reifezeit von 14 Tagen ist nicht von der Menge abgezogen. Sie
wird nur als Datum ausgewiesen, ab dem die eingekauften Eier färbbar sind.

**Aktualisiert:** Am 30. Oktober 2026 bestätigt: Lohnfärben läuft nebenbei und
hat keinen Engpass; es bleibt aus der Einkaufsprognose ausgenommen.

## D-021: Mischungsgewicht verschachtelt bestimmen

**Entscheidung:** Die Restmengenschätzung mischt die Hochrechnung aus dem
Bestellstand mit dem Mittelwert der tatsächlichen Restmengen der Vorsaisons.
Das Gewicht wird für jede Zielsaison ausschließlich aus den davor liegenden
Testsaisons bestimmt.

**Grund:** Eine einmalige Auswahl des besten Gewichts auf dem gesamten Testsatz
wäre optimistische Selbstauswahl. Der verschachtelte Rücktest erreicht für die
Gruppe 34+20 einen WAPE von 13,1 Prozent gegenüber 17,1 Prozent für die reine
Hochrechnung und 15,9 Prozent für den reinen Vorsaison-Mittelwert.

## D-022: Top k nach Umsatz je Produktgruppe

**Entscheidung:** Prognosen, Rücktests und Dashboard konzentrieren sich je
Produktgruppe auf die k umsatzstärksten Kunden dieser Gruppe
(`key_customer_count`, Standard 25, per `--k` änderbar). Gemessen wird über die
letzten drei Saisons vor der Zielsaison. Stabile Kunden (mindestens zwei
Saisons, in jeder gekauft, Variationskoeffizient höchstens 0,5) zählen mit
ihrem Durchschnitt, neue Kunden mit ihrer einzigen Saison, schwankende Kunden
mit dem Durchschnitt der vorhandenen Saisons.

**Grund:** Vorgabe des Auftraggebers vom 5. Oktober 2026. Eine gemeinsame
Liste über alle Gruppen hätte nur 17 Prozent des Umsatzes von Artikel 44 und
29 Prozent des Lohnfärbens abgedeckt. Für neue und schwankende Kunden wurden
15 Kennzahlkombinationen getestet. Keine deckte zeitkorrekt um mehr als einen
Prozentpunkt mehr Folgeumsatz ab als die Standardregel; schwankende Kunden nur
nach der letzten Saison zu bewerten, hätte bei Artikel 44 aber rund acht
Prozentpunkte gekostet.

## D-023: Zeitkorrekte Modellauswahl mit Toleranz

**Entscheidung:** Jede Auswahl eines Verfahrens wird im Rücktest zeitkorrekt
wiederholt (`src/model_selection.py`). Ein Verfahren ersetzt den bisherigen
Standard nur, wenn diese Auswahl um mehr als einen Prozentpunkt genauer war.
Liegen Verfahren innerhalb eines Prozentpunkts, gewinnt das einfachere.
Angegeben wird der erwartbare Fehler: beim Standard dessen Rücktestfehler,
nach einem Wechsel der Fehler der zeitkorrekten Auswahl.

**Grund:** Die bisherige Pipeline wählte das Modell auf demselben Rücktest,
dessen Fehler sie berichtete. Für Artikel 44 sah das wie 96 Prozent Fehler aus,
zeitkorrekt waren es über 130 Prozent. Die Toleranz verhindert Wechsel wegen
Zufallsvorsprüngen von wenigen Zehntelpunkten.

**Folge:** Ersetzt die Auswahl über `quantity_summary.iloc[0]`.

## D-024: Saisonmenge je Gruppe

**Entscheidung:** Getestet werden 13 Verfahren (9 Regeln, 4 lernende), dazu
die Nullprognose als Maßstab. Für 34+20 und Artikel 44 bleibt die segmentierte
Regel, für das Lohnfärben gilt „Wiederkaufquote × Gewichtet 60/30/10“.

**Grund:** Bei 34+20 lagen die besten Regeln innerhalb eines Prozentpunkts;
erwartbarer Fehler 22,4 Prozent je Kunde und 8,6 Prozent für die Summe der
Topkunden. Beim Lohnfärben senkte die Wiederkaufquote den Fehler zeitkorrekt
von 63,3 auf 58,5 Prozent; ein lernendes Boosting-Modell war im Nachhinein
nur 0,2 Punkte besser und unterliegt der Einfachheitsregel. Lernende Modelle
waren bei 34+20 rund zehn Punkte schlechter als einfache Regeln.

**Aktualisiert:** Seit Artikel 43 zum Lohnfärben gehört (D-030), bleibt dort
die segmentierte Regel; die Wiederkaufquote war zeitkorrekt nicht mehr um
mehr als einen Prozentpunkt besser.

## D-025: Bestellzeitpunkte nach Ostern ausrichten, Fenster statt Wochen

**Entscheidung:** Bestellkurven bleiben an den Wochen bis Ostern ausgerichtet.
Für 34+20 und das Lohnfärben gilt die geglättete Kundenkurve, für Artikel 44
die ungeglättete. Operativ werden Vierwochenfenster ausgewiesen.

**Grund:** Eine Ausrichtung nach Kalenderwochen war in keiner Gruppe besser:
Kunden bestellen nach dem wandernden Ostertermin. Die genaue Bestellwoche ist
mit 60 bis 96 Prozent Fehler kaum vorhersagbar, Vierwochenfenster mit 25
Prozent (34+20) brauchbar. Bei Artikel 44 hat jeder Kunde ein eigenes Muster;
dort war die ungeglättete Kurve zeitkorrekt deutlich besser.

## D-026: Anpassung während der Saison je Phase

**Entscheidung:** Je Saisonphase (ab 12 Wochen, 6 bis 11 Wochen, letzte 5
Wochen) wird aus acht Verfahren gewählt. „Vorab plus Rest“ (bisher bestellt
plus noch ausstehender Anteil der Vorabprognose) gilt beim Lohnfärben in allen
Phasen und bei 34+20 in den letzten fünf Wochen; sonst bleibt die bisherige
Regel.

**Grund:** Die reine Hochrechnung aus dem Bestelltempo der bisherigen Regel ist
in der späten Phase deutlich schlechter (34+20: 40,7 statt 37,6 Prozent
Fehler der Restmenge; Lohnfärben: 109 statt 96 Prozent). Die Spannen je
Stichtag stammen aus den Abweichungen des wochenweisen Rücktests.

## D-027: Artikel 44 als nicht belastbar kennzeichnen

**Entscheidung:** Ist der erwartbare Fehler einer Gruppe nicht besser als die
Nullprognose, wird sie in Bericht und Dashboard als nicht belastbar markiert.
Das betrifft derzeit Artikel 44.

**Grund:** Seit 2021/22 bestimmen einmalige Großaufträge die Saisons von
Artikel 44; die fünf größten Einzelfehler machen drei Viertel des
Gesamtfehlers aus. Bis 2020/21 lagen die Fehler bei 15 bis 35 Prozent.

## D-028: Anpassung nur bis zum Datenstand

**Entscheidung:** Das Dashboard rechnet Bestellungen nur bis zum letzten
eingespielten Bestelldatum ein. Liegt der Stichtag danach, gilt der Stand am
Datenstand, und das Dashboard weist darauf hin.

**Grund:** „Vorab plus Rest“ deutet ausbleibende Bestellungen als Rückstand.
Ohne diese Grenze würde ein fehlender Export die Prognose fälschlich senken,
etwa im Oktober 2026, solange keine Daten der Saison 2026/27 vorliegen.

## D-029: Eigene Kundennummer der Färberei ausschließen

**Entscheidung:** Kundennummern unter `excluded_customers` in
`config/business_rules.json` sind keine Kunden. Ihre Positionen bleiben in den
Positionsdaten erhalten und sind über `ausgeschlossener_kunde` erkennbar,
zählen aber nie als Rechnung oder Verkauf und erscheinen in keiner Rangliste,
Prognose oder Einkaufsschätzung. Eingetragen ist derzeit nur die eigene
Kundennummer der Färberei.

**Grund:** Auskunft des Auftraggebers vom 29. Oktober 2026. Die Daten bestätigen
sie: Alle Positionen ohne Belegnummer auf den Artikeln 20, 34, 44 und 50
liegen auf dieser Nummer, und keine ihrer Buchungen trägt ein Verkaufspräfix. Die bisherigen
Belegregeln haben sie deshalb schon vollständig herausgefiltert; die Prognosen
ändern sich durch den Ausschluss nicht. Er sichert ab, dass eine künftige
Rechnung auf diese Nummer nicht als Kundennachfrage zählt.

**Abgrenzung:** Eine weitere Nummer derselben Nummernreihe bucht überwiegend
Rohware, hat aber auch einzelne Rechnungen auf 34 und 44. Sie bleibt nach
Entscheidung des Auftraggebers ein Kunde.

## D-030: Artikel 43 (Lohnfärben BIO) gehört zum Lohnfärben

**Entscheidung:** Artikel 43 wird wie Artikel 50 behandelt und gehört zur
Produktgruppe `lohnfaerben`. Der Bezeichnungsfilter `lohnf` gilt für die ganze
Gruppe; alle Verkaufspositionen auf Artikel 43 erfüllen ihn.

**Grund:** Entscheidung vom 29. Oktober 2026. Artikel 43 fehlte bisher in allen
Auswertungen, obwohl er eine nennenswerte Menge je Saison umfasst. Aufgefallen ist das beim größten Kunden von Artikel 44: Seine
scheinbaren Einbrüche auf Artikel 44 waren Wechsel zum Lohnfärben BIO; über
beide Artikel zusammen kauft er sehr gleichmäßig. Mehr als die Hälfte der Kunden von
Artikel 43 kauft auch Artikel 44. Eine Buchungseinheit entspricht auch hier
360 Eiern: In rund 97 Prozent der Belege stimmt die Menge exakt mit den mitgebrachten
kundeneigenen Eiern überein.

**Folge:** Das Lohnfärben wird in allen Bausteinen genauer. Der erwartbare
Fehler je Kunde sinkt von 58,5 auf 53,1 Prozent, der Zeitpunktfehler je
Vierwochenfenster von 52,2 auf 45,6 Prozent, die Fehler der Restmenge je nach
Phase um 7 bis 12 Punkte. Die Prognosesumme der Topkunden für 2026/27 steigt
entsprechend deutlich. 34+20 und Artikel 44 bleiben unverändert.

**Offen:** Kunden, die zwischen Artikel 44 und 43 wechseln, erscheinen in zwei
Gruppen. Ihr Wechsel lässt Artikel 44 unruhiger wirken, als die Nachfrage ist.

## D-031: Kundenversion als Offline-Datei statt gehostetem Dashboard

**Entscheidung:** Der Auftraggeber erhält das Dashboard als einzelne HTML-Datei
ohne Server, Installation oder nachgeladene Inhalte, dazu einen schriftlichen
Bericht. Beide liegen unter `reports/kundenversion/` und sind von Git
ausgeschlossen.

**Grund:** Eine gehostete Version setzt die noch offene Klärung von Freigabe,
Datenschutz und Zugriffsmodell voraus. Die Datei ist eine Momentaufnahme und muss
nach jedem neuen Datenexport neu erzeugt werden.

**Folge:** Der Versand ist eine bewusste Handlung über einen sicheren Kanal, weil
beide Dateien Kundennummern und Kundenmengen enthalten.

## D-032: Offener Bedarf ohne Bestellungen ist der übliche Rest

**Entscheidung:** Liegen zum Einkaufsstichtag keine Bestellungen der Saison vor,
ist der offene Bedarf der Durchschnitt der Restmengen der Vorsaisons. Die
Hochrechnung aus dem sichtbaren Anteil entfällt in diesem Fall.

**Grund:** Ohne Bestellungen rechnete die Mischung die ganze Saison als noch offen
ein. Für 34+20 ergab das rund 60 Prozent zu viel, für Artikel 44 mehr als das
Doppelte.

## D-033: Nachfrageliste nach tatsächlichem Wechsel und Wirkung

**Entscheidung:** Als Wechselkunde gilt nur noch, wer mindestens viermal spürbare
Menge (je mindestens 5.000 Eier) gegenläufig zwischen Artikel 44 und Lohnfärben
verschoben hat. Der Nutzen einer Nachfrage wird über den Anteil an den Änderungen
von Saison zu Saison beschrieben, nicht über den Mengenanteil. Das ergibt drei
statt neun Kunden: einen empfohlenen und zwei optionale.

**Grund:** Bei der Durchsicht der Liste fiel auf, dass die alte Regel auch Kunden
mit kleinen Mengen oder einem einzigen Wechsel aufnahm. Die acht kleineren Kunden
der alten Liste standen zusammen nur für rund 8 Prozent der Änderungen. Der größte
steht für rund 22 Prozent, Einmalaufträge für rund 58 Prozent. Die frühere Aussage,
die Nachfrage sei der größte Hebel und kläre den Großteil der Unsicherheit, war
damit zu stark.

**Grenze:** Die Schwellen sind beschreibend und nach Blick auf die Daten gewählt.
Sie steuern nur diese Liste, nicht die Prognosen.
