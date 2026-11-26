"""Verständliche Namen und Erklärungen für alle getesteten Verfahren.

Bericht und Dashboard greifen auf diesen Katalog zu, damit jedes Verfahren
überall gleich heißt und gleich erklärt wird. Das Modul hat keine Abhängigkeit
zu scikit-learn und ist deshalb auch im Dashboard verwendbar.
"""

from __future__ import annotations


QUANTITY_MODEL_INFO = {
    "letzte_saison": (
        "Letzte Saison",
        "Die Menge der Vorsaison wird unverändert übernommen.",
    ),
    "mittel_3": (
        "Durchschnitt 3 Saisons",
        "Einfacher Durchschnitt der letzten drei Saisons.",
    ),
    "median_3": (
        "Median 3 Saisons",
        "Der mittlere Wert der letzten drei Saisons; ein einzelner Ausreißer "
        "zählt nicht.",
    ),
    "gewichtete_3": (
        "Gewichtet 60/30/10",
        "Letzte Saison 60 %, vorletzte 30 %, drittletzte 10 %.",
    ),
    "kombination_regeln": (
        "Kombination einfacher Regeln",
        "Mittelwert aus „Letzte Saison“, „Gewichtet 60/30/10“ und "
        "„Median 3 Saisons“.",
    ),
    "gedaempfter_trend": (
        "Gedämpfter Trend",
        "Gewichteter Durchschnitt plus die Hälfte der letzten Veränderung.",
    ),
    "segmentierte_regel": (
        "Segmentierte Regel",
        "Kurze Historie: letzte Saison. Stark schwankend: Median. Sonst: "
        "Gewichtet 60/30/10. Bisheriges Standardverfahren.",
    ),
    "gewichtet_mit_marktwachstum": (
        "Gewichtet mit Marktwachstum",
        "Wie „Gewichtet 60/30/10“, aber ältere Saisons werden auf die heutige "
        "Gesamtmenge der Produktgruppe hochgerechnet.",
    ),
    "historisch_x_gewichtet": (
        "Wiederkaufquote × Gewichtet",
        "Anteil der Saisons, in denen der Kunde gekauft hat, mal "
        "„Gewichtet 60/30/10“. Berücksichtigt, dass Kunden auch einmal "
        "aussetzen.",
    ),
    "gelernte_gewichte": (
        "Gelernte Gewichte",
        "Wie „Gewichtet 60/30/10“, aber die Gewichte werden aus der "
        "Vergangenheit so bestimmt, dass der Fehler am kleinsten ist.",
    ),
    "pooled_aktiv": (
        "Maschinelles Lernen (Menge)",
        "Gradient Boosting über alle Kunden, trainiert auf logarithmierten "
        "Mengen aktiver Kunden.",
    ),
    "pooled_erwartungswert": (
        "Maschinelles Lernen × Kaufwahrscheinlichkeit",
        "Wie „Maschinelles Lernen (Menge)“, multipliziert mit einer gelernten "
        "Wahrscheinlichkeit, dass der Kunde überhaupt kauft.",
    ),
    "boosting_median": (
        "Maschinelles Lernen (absoluter Fehler)",
        "Gradient Boosting, das direkt den absoluten Fehler in Eiern "
        "minimiert, nach dem alle Verfahren bewertet werden.",
    ),
    "nullprognose": (
        "Nullprognose",
        "Vergleichsmaßstab: Es wird immer null vorhergesagt. Ein Verfahren, "
        "das nicht besser ist, hat keinen Nutzen.",
    ),
}

SHAPE_MODEL_INFO = {
    "allgemeine_kurve": (
        "Allgemeine Kurve",
        "Alle großen Kunden zusammen: Wie verteilen sie ihre Bestellungen "
        "typischerweise auf die Wochen vor Ostern?",
    ),
    "kundenkurve_stark_geglaettet": (
        "Kundenkurve, stark geglättet",
        "Eigene Kurve des Kunden, stark zur allgemeinen Kurve hingezogen.",
    ),
    "kundenkurve_geglaettet": (
        "Kundenkurve, geglättet",
        "Eigene Kurve des Kunden, je nach Zahl seiner Saisons mit der "
        "allgemeinen Kurve gemischt. Bisheriges Standardverfahren.",
    ),
    "kundenkurve_ungeglaettet": (
        "Kundenkurve, ungeglättet",
        "Allein die eigene Kurve des Kunden aus den letzten drei Saisons.",
    ),
    "kundenkurve_letzte_saison": (
        "Kundenkurve der letzten Saison",
        "Nur die letzte Saison des Kunden, zur Hälfte mit der allgemeinen "
        "Kurve gemischt.",
    ),
    "kundenkurve_kalender": (
        "Kundenkurve nach Kalender",
        "Wie die geglättete Kundenkurve, aber nach Kalenderwochen statt nach "
        "Wochen bis Ostern ausgerichtet. Prüft, ob Kunden nach Kalender oder "
        "nach dem wandernden Ostertermin bestellen.",
    ),
    "je_kunde_gewaehlt": (
        "Je Kunde gewählt",
        "Für jeden Kunden die Kurve (allgemein oder eigene), die bei ihm in "
        "früheren Saisons besser getroffen hat.",
    ),
}

UPDATE_METHOD_INFO = {
    "vorabprognose": (
        "Keine Anpassung",
        "Die Vorabprognose bleibt bestehen, bis die bestellte Menge sie "
        "übersteigt.",
    ),
    "hochrechnung": (
        "Hochrechnung",
        "Bisher bestellt geteilt durch den Anteil, der üblicherweise bis heute "
        "bestellt ist.",
    ),
    "vorab_plus_rest": (
        "Vorab plus Rest",
        "Bisher bestellt plus der Teil der Vorabprognose, der laut "
        "Bestellkurve noch aussteht.",
    ),
    "mischung_25": (
        "Mischung 25 % Hochrechnung",
        "Ein Viertel Hochrechnung, drei Viertel „Vorab plus Rest“.",
    ),
    "mischung_50": (
        "Mischung 50 % Hochrechnung",
        "Je zur Hälfte Hochrechnung und „Vorab plus Rest“.",
    ),
    "mischung_75": (
        "Mischung 75 % Hochrechnung",
        "Drei Viertel Hochrechnung, ein Viertel „Vorab plus Rest“.",
    ),
    "benktander": (
        "Benktander-Mischung",
        "Je weiter die Saison fortgeschritten ist, desto stärker zählt die "
        "Hochrechnung gegenüber „Vorab plus Rest“.",
    ),
    "bisherige_regel": (
        "Bisherige Regel",
        "Ab 12 Wochen Vorabprognose, in den letzten 5 Wochen Hochrechnung, "
        "dazwischen eine Mischung. Bisheriges Standardverfahren.",
    ),
}

RANKING_VARIANT_INFO = {
    "letzte_saison": "Umsatz der letzten Saison",
    "halbe_letzte_saison": "halber Umsatz der letzten Saison",
    "drittel_letzte_saison": "ein Drittel des Umsatzes der letzten Saison",
    "durchschnitt": "Durchschnittsumsatz der vorhandenen Saisons",
    "median": "Medianumsatz der vorhandenen Saisons",
    "gewichtet_60_30_10": "gewichteter Umsatz 60/30/10",
    "maximum": "höchster Umsatz der letzten drei Saisons",
}


def label(info: dict[str, tuple[str, str]], name: str) -> str:
    """Anzeigename eines Verfahrens; unbekannte Namen bleiben unverändert."""
    key = name.removeprefix("forecast_").removeprefix("rest_").removeprefix("anteil_")
    return info.get(key, (key, ""))[0]


def explanation(info: dict[str, tuple[str, str]], name: str) -> str:
    key = name.removeprefix("forecast_").removeprefix("rest_").removeprefix("anteil_")
    return info.get(key, (key, ""))[1]
