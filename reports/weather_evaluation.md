# Wetter-Evaluation für den Bestellzeitpunkt

- Repräsentativer Standort: Region des Betriebs (in dieser Fassung nicht genannt)
- Wettertage: 5,574
- Zeitraum: 2011-01-01 bis 2026-04-05

## Fragestellung

Geprüft wird, ob das bereits bekannte Wetter der Vorwoche die Verteilung der Eierbestellungen auf die Wochen vor Ostern verbessert. Die gesamte Saisonmenge wird dabei bewusst nicht durch Wetter verändert.
Das Modell verwendet Temperatur, Niederschlag, Sonnenstunden, Regen- und Frosttage der jeweiligen Vorwoche. Für jede historische Testsaison durfte es ausschließlich frühere Saisons zum Lernen verwenden.

## Ergebnis

| Modell         |   Fenstergroesse_Wochen |   Verteilungsfehler_Prozent |   Bias_Prozent |   Testsaisons |
|:---------------|------------------------:|----------------------------:|---------------:|--------------:|
| customer_shape |                       1 |                       59.43 |          -0.61 |             8 |
| weather_shape  |                       1 |                       68.16 |          -0.61 |             8 |
| customer_shape |                       4 |                       36.68 |          -0.61 |             8 |
| weather_shape  |                       4 |                       40.46 |          -0.61 |             8 |

Bei Vierwochenfenstern verändert sich der Fehler von 36.7% auf 40.5%. Das Wettermodell verbessert die zeitliche Verteilung im Backtest nicht.

## Robustheitsprüfungen

| Pruefung                            |   Baselinefehler_Prozent |   Wetterfehler_Prozent |   Testsaisons |
|:------------------------------------|-------------------------:|-----------------------:|--------------:|
| Alle auswertbaren Saisons           |                    36.68 |                  40.46 |             8 |
| Letzte fünf Testsaisons             |                    42.56 |                  45.54 |             5 |
| Nur letzte acht Wochen              |                    42.11 |                  47.30 |             8 |
| Gleiches Wochenwetter, obere Grenze |                    37.29 |                  41.67 |             8 |

Auch wenn nur die letzten fünf Testsaisons oder nur die letzten acht Wochen vor Ostern betrachtet werden, liegt das Wettermodell hinter der bisherigen Kundenkurve.
Der Test `Gleiches Wochenwetter, obere Grenze` verwendet sogar das tatsächlich eingetretene Wetter der Bestellwoche. Dieses Wissen wäre bei einer echten Vorhersage noch nicht vollständig verfügbar und stellt deshalb eine optimistische Obergrenze dar. Auch sie verbessert die Prognose nicht.

### Empfindlichkeit gegenüber der Modellstärke

| Wetterzeitpunkt       |   Regularisierungsstaerke |   Baselinefehler_Prozent |   Wetterfehler_Prozent |
|:----------------------|--------------------------:|-------------------------:|-----------------------:|
| previous_week         |                      1.00 |                    36.68 |                  39.48 |
| previous_week         |                     10.00 |                    36.68 |                  40.46 |
| previous_week         |                    100.00 |                    36.68 |                  41.30 |
| previous_week         |                   1000.00 |                    36.68 |                  38.37 |
| previous_week         |                  10000.00 |                    36.68 |                  36.90 |
| same_week_upper_bound |                      1.00 |                    37.29 |                  44.19 |
| same_week_upper_bound |                     10.00 |                    37.29 |                  41.67 |
| same_week_upper_bound |                    100.00 |                    37.29 |                  39.52 |
| same_week_upper_bound |                   1000.00 |                    37.29 |                  38.25 |
| same_week_upper_bound |                  10000.00 |                    37.29 |                  37.44 |

Eine hohe Regularisierungsstärke zwingt die Wetterkorrektur nahe an null. Der Fehler nähert sich dann lediglich wieder der Baseline, unterschreitet sie aber nicht. Das negative Ergebnis ist daher nicht nur Folge einer einzelnen aggressiven Modelleinstellung.

## Einordnung

Dies ist ein Test für beobachtetes Vorwochenwetter, nicht für eine langfristige Wettervorhersage. Einen fairen Test echter historischer Wetterprognosen können wir wegen der kürzeren Verfügbarkeit solcher Archive erst für jüngere Saisons durchführen.
Wetter wird nur dann in die Hauptprognose übernommen, wenn es den zeitlich korrekten Backtest stabil verbessert. Andernfalls bleibt es eine erklärende Zusatzinformation.

### Einwochen-Details

| modell         |   aufloesung_wochen |   wape_shape |   bias_shape |   testsaisons |
|:---------------|--------------------:|-------------:|-------------:|--------------:|
| customer_shape |                   1 |       0.5943 |      -0.0061 |             8 |
| weather_shape  |                   1 |       0.6816 |      -0.0061 |             8 |