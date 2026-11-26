"""Zentrale, austauschbare fachliche Annahmen des Projekts."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RULES_PATH = PROJECT_ROOT / "config" / "business_rules.json"


@lru_cache(maxsize=1)
def load_business_rules(path: str | Path = DEFAULT_RULES_PATH) -> dict[str, Any]:
    """Liest die fachlichen Regeln aus einer einzigen lokalen Konfiguration."""
    rules_path = Path(path)
    with rules_path.open(encoding="utf-8") as handle:
        rules = json.load(handle)

    required = {
        "default_eggs_per_unit",
        "eggs_per_unit_by_article_number",
        "season_start_month",
        "season_start_day",
        "last_selling_day_offset_days",
        "purchase_decision_weeks_before_easter",
        "ripening_days",
        "sales_document_prefixes",
        "product_groups",
        "product_group_description_filters",
        "product_group_labels",
        "forecast_product_groups",
        "purchase_relevant_product_groups",
        "key_customer_count",
        "excluded_customers",
    }
    missing = required.difference(rules)
    if missing:
        raise ValueError(
            "Fehlende Geschäftsregeln: " + ", ".join(sorted(missing))
        )
    if int(rules["default_eggs_per_unit"]) <= 0:
        raise ValueError("default_eggs_per_unit muss positiv sein.")
    if int(rules["key_customer_count"]) <= 0:
        raise ValueError("key_customer_count muss positiv sein.")
    # Jede ausgeschlossene Kundennummer braucht eine Begründung, damit später
    # nachvollziehbar bleibt, warum sie in keiner Auswertung auftaucht.
    excluded = rules["excluded_customers"]
    if not isinstance(excluded, dict) or not all(
        isinstance(reason, str) and reason.strip() for reason in excluded.values()
    ):
        raise ValueError(
            "excluded_customers muss jeder Kundennummer eine Begründung zuordnen."
        )

    groups: dict[str, list[str]] = rules["product_groups"]
    if not groups:
        raise ValueError("product_groups darf nicht leer sein.")

    # Eine Artikelnummer darf nur in einer Produktgruppe stehen, sonst wären
    # Mengen doppelt gezählt.
    seen: dict[str, str] = {}
    for group, articles in groups.items():
        if not articles:
            raise ValueError(f"Produktgruppe {group} enthält keine Artikelnummer.")
        for article in articles:
            article = str(article)
            if article in seen:
                raise ValueError(
                    f"Artikelnummer {article} steht in {seen[article]} und {group}."
                )
            seen[article] = group

    for key in (
        "forecast_product_groups",
        "purchase_relevant_product_groups",
        "product_group_description_filters",
    ):
        unknown = set(rules[key]).difference(groups)
        if unknown:
            raise ValueError(
                f"{key} nennt unbekannte Produktgruppen: {', '.join(sorted(unknown))}"
            )
    unlabelled = set(groups).difference(rules["product_group_labels"])
    if unlabelled:
        raise ValueError(
            "Fehlende Bezeichnung für Produktgruppen: "
            + ", ".join(sorted(unlabelled))
        )
    return rules


def article_to_product_group(rules: dict[str, Any] | None = None) -> dict[str, str]:
    """Bildet jede konfigurierte Artikelnummer auf ihre Produktgruppe ab."""
    rules = rules if rules is not None else load_business_rules()
    return {
        str(article): group
        for group, articles in rules["product_groups"].items()
        for article in articles
    }
