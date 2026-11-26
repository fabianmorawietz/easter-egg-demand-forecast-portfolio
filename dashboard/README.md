# Lokales Einzelkunden-Dashboard

Der MVP zeigt für die aktuell wichtigsten 25 Kunden:

- bisher bestellte Eier bis zu einem frei wählbaren Stichtag,
- historische Ausgangsprognose und laufend aktualisierte Saisonmenge,
- erwartete Restmenge und einen historischen Fehlerkorridor,
- Aussagequalität und Zahl der historischen Testsaisons,
- Saisonhistorie, typische Bestellkurve und grobe Vierwochenfenster.

Das Dashboard liest ausschließlich lokale Parquet-Dateien aus
`data/processed`. Es überträgt keine Kundendaten.

## Start

Vom Projektordner aus:

```bash
./dashboard/start_dashboard.sh
```

Falls Streamlit noch nicht installiert ist:

```bash
python -m venv .venv-dashboard
.venv-dashboard/bin/python -m pip install -r dashboard/requirements.txt
```

## Fachliche Annahmen

Die vorläufigen Regeln stehen zentral in `config/business_rules.json`.
Änderungen an Eierzahl je Einheit oder Artikelzuordnung erfordern anschließend
eine neue Ausführung der Datenaufbereitung und Prognosepipeline.
