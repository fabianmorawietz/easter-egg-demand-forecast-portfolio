from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DATA = PROJECT_ROOT / "data" / "processed"

egg_sales = pd.read_parquet(PROCESSED_DATA / "egg_sales.parquet")

summary = (
    egg_sales.groupby(["saison", "produktgruppe"], dropna=False)
    .agg(
        positionen=("anzahl_eier", "size"),
        kunden=("kundennummer", "nunique"),
        eier=("anzahl_eier", "sum"),
    )
    .reset_index()
    .sort_values(["saison", "produktgruppe"])
)

print(summary.to_string(index=False))
