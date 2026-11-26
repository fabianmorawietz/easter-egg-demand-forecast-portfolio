# Fokussierte Evaluation des Osterwetters

## Geprüfte Hypothese

Geprüft wurde ausschließlich, ob gutes Wetter am Osterwochenende mit höheren Verkäufen in den letzten sieben beziehungsweise zehn Tagen vor Ostern zusammenhängt.
Als Osterwochenende gelten Karfreitag bis Ostersonntag. Gutes Wetter bedeutet relativ höhere Temperatur, mehr Sonnenstunden und weniger Niederschlag.

## Modellierung

Die Zielgröße ist der Anteil der jeweiligen Saisonmenge, der im letzten 7- oder 10-Tage-Fenster verkauft wurde. Dadurch wird verhindert, dass das allgemeine Wachstum des Unternehmens als Wettereinfluss erscheint.
Die Baseline ist der Median der Fensteranteile aus den drei vorherigen Saisons. Eine regularisierte lineare Regression versucht anschließend, den verbleibenden Fehler anhand des Osterwetters zu korrigieren. Jede Testsaison wird nur mit früheren Saisons trainiert.

## Ergebnis

| Produktgruppe   |   Verkaufsfenster_Tage |   Testsaisons |   Baseline_WAPE_Prozent |   Osterwetter_WAPE_Prozent |   Baseline_MAE_Anteilspunkte |   Osterwetter_MAE_Anteilspunkte |   Wetter_besser_in_Saisons |   Zusammenhang_gutes_Wetter |   p_Wert |
|:----------------|-----------------------:|--------------:|------------------------:|---------------------------:|-----------------------------:|--------------------------------:|---------------------------:|----------------------------:|---------:|
| alle_eier       |                      7 |             9 |                  50.153 |                     45.354 |                        1.875 |                           1.639 |                          4 |                      -0.396 |    0.203 |
| alle_eier       |                     10 |             9 |                  35.142 |                     44.872 |                        2.700 |                           3.408 |                          3 |                      -0.214 |    0.505 |
| bunte_eier      |                      7 |             9 |                  33.845 |                     48.065 |                        2.083 |                           3.220 |                          0 |                      -0.228 |    0.477 |
| bunte_eier      |                     10 |             9 |                  35.389 |                     44.992 |                        3.316 |                           5.223 |                          3 |                      -0.039 |    0.905 |
| rohware         |                      7 |             9 |                 106.753 |                    124.139 |                        1.676 |                           1.950 |                          2 |                      -0.224 |    0.484 |
| rohware         |                     10 |             9 |                  66.486 |                     94.903 |                        3.853 |                           5.954 |                          1 |                       0.102 |    0.753 |

Ein negativer Wert bei `Zusammenhang_gutes_Wetter` bedeutet: Bei besserem Osterwetter lag der kurzfristige Verkaufsanteil tendenziell niedriger. Ein p-Wert über 0,05 gilt hier nicht als statistisch belastbarer Nachweis.

## Interpretation für das Hauptprodukt

Bei bunten Eiern steigt der Fehler im 7-Tage-Fenster von 33.8% auf 48.1%. Die Wetterkorrektur war in 0 von 9 Testsaisons besser.
Im 10-Tage-Fenster steigt der Fehler von 35.4% auf 45.0%; eine Verbesserung trat nur in 3 von 9 Saisons auf.
Der kleine rechnerische Vorteil bei `alle_eier` im 7-Tage-Fenster ist nicht stabil interpretierbar: Sowohl bunte Eier als auch Rohware werden separat durch das Wettermodell schlechter. Der Vorteil entsteht damit aus der wechselnden Mischung der beiden Produktgruppen und ist kein belastbarer Nachweis eines Wettereinflusses.
Aus den vorhandenen Daten ergibt sich deshalb kein Grund, die Prognose für bunte Eier aufgrund einer guten Osterwetterprognose nach oben zu korrigieren.

## Zentrale Einschränkung

Verwendet wurde das tatsächlich eingetretene Osterwetter als optimistische Näherung. Die Hypothese des Kunden bezieht sich eigentlich auf die sieben Tage vorher veröffentlichte Wetterprognose. Für Temperatur existieren längere Archive, für eine vollständige Kombination aus Temperatur, Niederschlag und Sonne stehen jedoch nur sehr wenige Osterjahre zur Verfügung. Ein seriöser separater Prognoseeffekt lässt sich daraus derzeit nicht schätzen.