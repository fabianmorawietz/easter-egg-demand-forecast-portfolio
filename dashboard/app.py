"""Lokales Streamlit-Dashboard für die Einzelkundenprognose."""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.business_rules import load_business_rules
from src.customer_dashboard import (
    available_product_groups,
    cumulative_history,
    current_order_history,
    customer_replay,
    customer_season_history,
    customer_snapshot,
    future_four_week_windows,
    load_dashboard_data,
    season_bounds,
)
from src.model_catalog import (
    QUANTITY_MODEL_INFO,
    SHAPE_MODEL_INFO,
    UPDATE_METHOD_INFO,
    explanation,
    label,
)
from src.season_update import PHASE_LABELS


st.set_page_config(
    page_title="Eierbedarf · Kundenprognose",
    page_icon="🥚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      :root {
        --ink: #17211b;
        --muted: #607068;
        --cream: #f7f2e8;
        --green: #1f5b45;
        --green-soft: #e5efe9;
        --orange: #d9822b;
        --border: #dfe5df;
      }
      .stApp { background: #fbfaf7; color: var(--ink); }
      [data-testid="stSidebar"] { background: #f1eee6; }
      /* Deckend, damit gescrollter Inhalt nicht durch die Kopfleiste scheint. */
      [data-testid="stHeader"] {
        background: #fbfaf7; border-bottom: 1px solid var(--border);
      }
      [data-testid="stHeader"] button,
      [data-testid="stSidebar"] button { color: var(--ink); }
      /* Die Kopfleiste ist 60 px hoch; der Inhalt beginnt darunter. */
      .block-container { max-width: 1320px; padding-top: 5rem; }
      h1, h2, h3 { color: var(--ink); letter-spacing: -0.025em; }
      h1 { font-size: 2.15rem !important; }
      .eyebrow {
        color: var(--green); font-size: .78rem; font-weight: 750;
        letter-spacing: .12em; text-transform: uppercase; margin-bottom: .25rem;
      }
      .subtle { color: var(--muted); margin-top: -.5rem; }
      .forecast-card {
        background: linear-gradient(135deg, #173f32 0%, #1f5b45 100%);
        color: white; border-radius: 18px; padding: 1.35rem 1.55rem;
        min-height: 164px; box-shadow: 0 9px 24px rgba(31, 91, 69, .12);
      }
      .forecast-card .label {
        opacity: .76; font-size: .78rem; text-transform: uppercase;
        letter-spacing: .09em; font-weight: 700;
      }
      .forecast-card .value {
        font-size: 2.25rem; line-height: 1.15; font-weight: 760;
        letter-spacing: -.04em; margin: .35rem 0;
      }
      .forecast-card .detail { opacity: .88; font-size: .9rem; }
      .forecast-card .value { white-space: nowrap; }
      /* In schmalen Fenstern brechen Spalten um, statt Zahlen abzuschneiden. */
      [data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; }
      [data-testid="stColumn"] { min-width: 280px !important; }
      [data-testid="stColumn"] [data-testid="stColumn"] {
        min-width: 170px !important;
      }
      div[data-testid="stMetric"] {
        background: white; border: 1px solid var(--border);
        padding: 1rem 1.1rem; border-radius: 14px;
      }
      div[data-testid="stMetricLabel"] { color: var(--muted); }
      div[data-testid="stMetricLabel"] * { white-space: normal !important; }
      div[data-testid="stMetricValue"] { font-size: 1.75rem; }
      .quality {
        display: inline-block; border-radius: 999px; padding: .25rem .7rem;
        font-size: .78rem; font-weight: 750; margin-right: .35rem;
      }
      .quality-good { background: #dcefe4; color: #185a39; }
      .quality-medium { background: #fff0cf; color: #7a4b00; }
      .quality-weak { background: #f8dddd; color: #8a2929; }
      .note {
        background: white; border: 1px solid var(--border);
        border-left: 4px solid var(--orange); border-radius: 10px;
        padding: .9rem 1rem; color: #34423a;
      }
      .assumption {
        background: #fffaf0; border: 1px solid #ebdec4;
        border-radius: 10px; padding: .8rem .9rem; font-size: .86rem;
      }
      .stDataFrame { border: 1px solid var(--border); border-radius: 12px; }
    </style>
    """,
    unsafe_allow_html=True,
)


PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


@st.cache_data(show_spinner=False)
def get_data(produktgruppe: str):
    return load_dashboard_data(PROCESSED_DIR, produktgruppe)


@st.cache_data(show_spinner=False)
def get_product_groups() -> list[str]:
    return available_product_groups(PROCESSED_DIR)


@st.cache_data(show_spinner=False)
def get_purchase_snapshot() -> pd.DataFrame | None:
    """Lädt die Einkaufssicht, falls sie bereits erzeugt wurde."""
    path = PROCESSED_DIR / "purchase_decision_snapshot.parquet"
    if not path.exists():
        return None
    return pd.read_parquet(path)


def eggs(value: float) -> str:
    return f"{value:,.0f}".replace(",", ".")


def percent(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "–"
    return f"{value:.1%}".replace(".", ",")


def quality_class(quality: str) -> str:
    return {
        "gut": "quality-good",
        "mittel": "quality-medium",
    }.get(quality, "quality-weak")


rules = load_business_rules()
GROUP_LABELS = rules["product_group_labels"]

try:
    product_groups = get_product_groups()
    if not product_groups:
        raise FileNotFoundError(
            "Keine Prognoseartefakte gefunden. Bitte zuerst "
            "`python -B -m src.prediction` ausführen."
        )
    active_group = st.sidebar.selectbox(
        "Produktgruppe",
        product_groups,
        format_func=lambda group: GROUP_LABELS.get(group, group),
        help=(
            "Jede Produktgruppe wird eigenständig prognostiziert. Artikel 44, "
            "die Kombination 34+20 und das Lohnfärben sind fachlich "
            "verschiedene Geschäfte."
        ),
    )
    data = get_data(active_group)
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

forecast = data.forecast.sort_values("rang")
customer_options = forecast["kundennummer"].astype(str).tolist()
rank_by_customer = (
    forecast.assign(kundennummer=forecast["kundennummer"].astype(str))
    .set_index("kundennummer")["rang"]
    .astype(int)
    .to_dict()
)
type_by_customer = (
    forecast.assign(kundennummer=forecast["kundennummer"].astype(str))
    .set_index("kundennummer")["kundentyp"]
    .to_dict()
)

with st.sidebar:
    st.markdown("### Auswahl")
    selected_customer = st.selectbox(
        "Kundennummer",
        customer_options,
        format_func=lambda value: (
            f"{value} · Rang {rank_by_customer[value]} · {type_by_customer[value]}"
        ),
        help=(
            f"Die {len(customer_options)} umsatzstärksten Kunden dieser Gruppe "
            "aus den letzten drei Saisons. Stabile Kunden zählen mit ihrem "
            "Durchschnittsumsatz, neue mit ihrer ersten Saison."
        ),
    )
    selected_forecast = forecast.loc[
        forecast["kundennummer"].astype(str).eq(selected_customer)
    ].iloc[0]
    selected_season = str(selected_forecast["saison"])
    start_date, easter_date = season_bounds(selected_season)
    today = pd.Timestamp(date.today())
    default_date = min(max(today, start_date - pd.Timedelta(days=31)), easter_date)
    analysis_date = st.date_input(
        "Analyse-Stichtag",
        value=default_date.date(),
        min_value=(start_date - pd.Timedelta(days=31)).date(),
        max_value=easter_date.date(),
        help=(
            "Das Modell arbeitet intern mit abgeschlossenen Wochen vor Ostern. "
            "Der gewählte Tag wird dem passenden Wochenstand zugeordnet."
        ),
    )
    st.divider()
    st.markdown("### Geltende Regeln")
    articles = ", ".join(rules["product_groups"][active_group])
    prefixes = " und ".join(rules["sales_document_prefixes"])
    st.markdown(
        f"""
        <div class="assumption">
          <b>{int(rules["default_eggs_per_unit"])} Eier</b> je Buchungseinheit<br>
          Saison: 1. September bis Ostersonntag<br>
          Letzter Verkaufstag: Gründonnerstag<br>
          Artikelnummern dieser Gruppe: {articles}<br>
          Verkauf nur bei Belegpräfix {prefixes}<br>
          Präfixlose Belege sind Einkäufe<br>
          Top {len(customer_options)} nach Umsatz der Gruppe
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        "Diese Regeln stehen zentral in config/business_rules.json. Nach einer "
        "Änderung werden die lokalen Tabellen neu erzeugt."
    )
    st.divider()
    latest_date = pd.Timestamp(data.egg_sales["datum"].max())
    st.caption(f"Lokaler Datenstand: {latest_date:%d.%m.%Y}")
    st.caption("Keine Übertragung oder Cloud-Speicherung durch dieses Dashboard.")

snapshot = customer_snapshot(data, selected_customer, analysis_date)
history = customer_season_history(
    data,
    selected_customer,
    snapshot.season,
)
orders = current_order_history(
    data,
    selected_customer,
    snapshot.season,
    snapshot.as_of,
)
windows = future_four_week_windows(data, snapshot)

group_label = GROUP_LABELS.get(active_group, active_group)
st.markdown(
    f'<div class="eyebrow">Einzelkundenprognose · {group_label}</div>',
    unsafe_allow_html=True,
)
st.title(f"Kunde {selected_customer}")
st.markdown(
    f'<p class="subtle">Saison {snapshot.season} · Stichtag '
    f'{snapshot.as_of:%d.%m.%Y} · {snapshot.cutoff_weeks} Wochen vor Ostern · '
    f'letzter Verkaufstag {snapshot.last_selling_day:%d.%m.%Y} '
    f'({snapshot.days_to_last_selling_day} Tage)</p>',
    unsafe_allow_html=True,
)

if data.not_reliable:
    st.error(
        "Für diese Produktgruppe sagt kein getestetes Verfahren die Mengen "
        "einzelner Kunden besser voraus als die Annahme, dass gar nichts "
        "bestellt wird. Einmalige Großaufträge bestimmen hier die Saison. "
        "Die Zahlen sind nur eine grobe Orientierung, keine Planungsgrundlage."
    )

if snapshot.stage == "noch keine Daten":
    st.info(
        f"Für die Saison {snapshot.season} liegen noch keine Bestellungen vor "
        f"(Datenstand {snapshot.data_until:%d.%m.%Y}). Angezeigt wird die "
        "Vorabprognose. Sobald ein neuer Export eingespielt und die Pipeline "
        "neu gelaufen ist, passt sich die Zahl an die tatsächlichen "
        "Bestellungen an."
    )
elif snapshot.knowledge_date < snapshot.as_of:
    st.info(
        f"Bestellungen liegen nur bis {snapshot.data_until:%d.%m.%Y} vor. "
        "Die Anpassung rechnet mit diesem Stand."
    )

if snapshot.stage == "vor Saisonbeginn":
    st.info(
        "Die Saison beginnt am 1. September. Ohne laufende Bestellungen bleibt "
        "die Schätzung bei der historischen Ausgangsprognose."
    )
elif snapshot.stage == "noch keine Bestellung":
    st.warning(
        "Für diese Saison ist bis zum Stichtag noch keine Eierbestellung "
        "sichtbar. Der Wert ist deshalb nur eine unsichere Vorabprognose."
    )

# Ohne Bestellungen der laufenden Saison gibt es nichts anzupassen; dann ist
# die Vorabprognose selbst die Aussage.
card_method = (
    f"Vorabprognose · {label(QUANTITY_MODEL_INFO, snapshot.quantity_model)}"
    if snapshot.stage in ("vor Saisonbeginn", "noch keine Daten")
    else f"{snapshot.method} · {snapshot.phase}"
)
left, right = st.columns([1.15, 2.2], gap="large")
with left:
    st.markdown(
        f"""
        <div class="forecast-card">
          <div class="label">Erwartete Saisonmenge</div>
          <div class="value">{eggs(snapshot.estimated_total)}</div>
          <div class="detail">Orientierung: {eggs(snapshot.lower_total)} bis
          {eggs(snapshot.upper_total)} Eier</div>
          <div class="detail" style="margin-top:.45rem">{card_method}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with right:
    metric_1, metric_2, metric_3 = st.columns(3)
    metric_1.metric("Bisher bestellt", eggs(snapshot.observed_eggs))
    metric_2.metric("Noch erwartet", eggs(snapshot.estimated_remaining))
    metric_3.metric(
        "Typisch bereits sichtbar",
        percent(snapshot.expected_visible_share),
    )
    st.markdown("<div style='height:.6rem'></div>", unsafe_allow_html=True)
    quality_text = snapshot.quality[:1].upper() + snapshot.quality[1:]
    st.markdown(
        f'<span class="quality {quality_class(snapshot.quality)}">'
        f'Aussagequalität: {quality_text}</span>'
        f'<span class="quality quality-medium">{snapshot.curve}</span>',
        unsafe_allow_html=True,
    )
    error_text = (
        f"Fehler des Verfahrens bei diesem Kunden zum gleichen Zeitpunkt "
        f"früherer Saisons: **{percent(snapshot.historical_wape)}** über "
        f"**{snapshot.test_seasons} Testsaisons**."
        if snapshot.historical_wape is not None
        else "Für diesen Kunden liegen zu diesem Zeitpunkt zu wenige frühere Saisons vor."
    )
    st.markdown(error_text)

st.markdown("### Einordnung für das Kundengespräch")
if snapshot.observed_eggs > 0:
    message = (
        f"Bis zum {snapshot.as_of:%d.%m.%Y} wurden {eggs(snapshot.observed_eggs)} "
        f"Eier bestellt. Aus dem bisherigen Bestelltempo und der historischen "
        f"Kurve ergibt sich eine Saisonmenge von ungefähr "
        f"{eggs(snapshot.estimated_total)} Eiern. Damit wären noch etwa "
        f"{eggs(snapshot.estimated_remaining)} Eier zu erwarten."
    )
else:
    message = (
        f"Ohne aktuelle Saisonbestellung liegt die historische Ausgangsschätzung "
        f"bei ungefähr {eggs(snapshot.estimated_total)} Eiern. Dieser Wert sollte "
        f"noch nicht als Bestellvorgabe verwendet werden."
    )
st.markdown(f'<div class="note">{message}</div>', unsafe_allow_html=True)
st.caption(
    "Die Orientierung zeigt, wo die tatsächliche Menge in acht von zehn "
    "vergangenen Fällen zum gleichen Zeitpunkt lag. Sie ist kein Versprechen; "
    "Einzelereignisse und bekannte Aufträge kennt das Modell nicht."
)

chart_left, chart_right = st.columns([1.25, 1], gap="large")
with chart_left:
    st.markdown("### Saisonhistorie")
    if history.empty:
        st.info("Keine abgeschlossene Saisonhistorie vorhanden.")
    else:
        history_long = history.melt(
            id_vars="saison",
            value_vars=["eier", "eier_andere_gruppen"],
            var_name="Produkt",
            value_name="Eier",
        )
        history_long["Produkt"] = history_long["Produkt"].map(
            {
                "eier": GROUP_LABELS.get(active_group, active_group),
                "eier_andere_gruppen": "übrige Produktgruppen",
            }
        )
        fig_history = px.bar(
            history_long,
            x="saison",
            y="Eier",
            color="Produkt",
            color_discrete_map={
                GROUP_LABELS.get(active_group, active_group): "#d9822b",
                "übrige Produktgruppen": "#466b59",
            },
            barmode="stack",
        )
        fig_history.update_layout(
            height=360,
            margin=dict(l=0, r=10, t=15, b=0),
            legend_title_text="",
            xaxis_title="",
            yaxis_title="verkaufte Eier",
            yaxis_tickformat=",d",
            separators=",.",
            font=dict(color="#27352d", size=13),
            legend=dict(font=dict(color="#27352d")),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        fig_history.update_xaxes(
            tickfont=dict(color="#27352d"),
            linecolor="#9ca8a1",
        )
        fig_history.update_yaxes(
            tickfont=dict(color="#27352d"),
            title_font=dict(color="#27352d"),
            gridcolor="#d9dedb",
            zerolinecolor="#9ca8a1",
        )
        st.plotly_chart(fig_history, width="stretch")
with chart_right:
    st.markdown("### Historische Kennzahlen")
    if history.empty:
        st.info("Noch keine Kennzahlen verfügbar.")
    else:
        display_history = history.copy()
        display_history["Gesamt"] = display_history["eier"].map(eggs)
        display_history["Belege"] = display_history["belege"].astype(int)
        display_history["Aktive Tage"] = history["aktive_tage"].astype(int)
        st.dataframe(
            display_history[
                ["saison", "Gesamt", "Belege", "Aktive Tage"]
            ].rename(columns={"saison": "Saison"}),
            hide_index=True,
            width="stretch",
        )
        if len(history) >= 2 and history.iloc[-2]["eier"] > 0:
            growth = (
                history.iloc[-1]["eier"] / history.iloc[-2]["eier"] - 1
            )
            st.metric(
                "Veränderung letzte Saison",
                percent(growth),
                help="Vergleich der beiden letzten vollständig beobachteten Saisons.",
            )

st.markdown("### Wann bestellt dieser Kunde typischerweise?")
cumulative = cumulative_history(
    data,
    selected_customer,
    snapshot.season,
)
if cumulative.empty:
    st.info("Für eine Verlaufskurve fehlt noch Saisonhistorie.")
else:
    fig_curve = px.line(
        cumulative,
        x="wochen_bis_ostern",
        y="kumuliert_anteil",
        color="saison",
        markers=True,
        labels={
            "wochen_bis_ostern": "Wochen bis Ostern",
            "kumuliert_anteil": "Anteil der Saisonmenge",
            "saison": "Saison",
        },
        color_discrete_sequence=[
            "#a8b8af",
            "#829b8e",
            "#5f7d6d",
            "#37624e",
            "#d9822b",
        ],
    )
    fig_curve.update_layout(
        height=390,
        margin=dict(l=0, r=10, t=15, b=0),
        font=dict(color="#27352d", size=13),
        legend=dict(font=dict(color="#27352d")),
        yaxis_tickformat=".0%",
        xaxis_autorange="reversed",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
    )
    fig_curve.update_xaxes(
        tickfont=dict(color="#27352d"),
        title_font=dict(color="#27352d"),
        linecolor="#9ca8a1",
        gridcolor="#e3e7e4",
    )
    fig_curve.update_yaxes(
        tickfont=dict(color="#27352d"),
        title_font=dict(color="#27352d"),
        gridcolor="#d9dedb",
        zerolinecolor="#9ca8a1",
    )
    st.plotly_chart(fig_curve, width="stretch")
    st.caption(
        "Jede Linie zeigt, welcher Anteil der endgültigen Saisonmenge in einer "
        "früheren Saison zu diesem Zeitpunkt bereits bestellt war."
    )

st.markdown("### Grobe Mengenfenster bis Ostern")
if windows.empty:
    st.info("Nach dem gewählten Stichtag liegt kein weiteres Vierwochenfenster.")
else:
    window_labels = (
        windows["zeitfenster_von"].dt.strftime("%d.%m.")
        + "–"
        + windows["zeitfenster_bis"].dt.strftime("%d.%m.%Y")
    )
    window_text = [
        f"{eggs(value)}<br>{count}/{total} Saisons"
        for value, count, total in zip(
            windows["erwartete_eier"],
            windows["saisons_mit_bestellung"],
            windows["saisons_betrachtet"],
        )
    ]
    fig_windows = go.Figure(
        go.Bar(
            x=window_labels,
            y=windows["erwartete_eier"],
            marker_color="#1f5b45",
            text=window_text,
            textposition="outside",
            textfont=dict(color="#27352d"),
            hovertemplate="%{x}<br>%{y:,.0f} Eier<extra></extra>",
        )
    )
    fig_windows.update_layout(
        height=330,
        margin=dict(l=0, r=10, t=28, b=0),
        xaxis_title="",
        yaxis_title="erwartete Eier",
        yaxis_tickformat=",d",
        separators=",.",
        font=dict(color="#27352d", size=13),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    fig_windows.update_xaxes(
        tickfont=dict(color="#27352d"),
        linecolor="#9ca8a1",
    )
    fig_windows.update_yaxes(
        tickfont=dict(color="#27352d"),
        title_font=dict(color="#27352d"),
        gridcolor="#d9dedb",
        zerolinecolor="#9ca8a1",
    )
    st.plotly_chart(fig_windows, width="stretch")
    st.caption(
        "Unter jeder Menge steht, in wie vielen der letzten Saisons der Kunde in "
        "diesem Fenster bestellt hat. Die Fenster sind deutlich unsicherer als "
        "die Saisonmenge und dienen nur der groben Kapazitätsplanung, nicht als "
        "Wochenzusage."
    )

replay = customer_replay(data, selected_customer)
with st.expander("Rückblick: So hätte sich die Prognose in früheren Saisons entwickelt"):
    if replay.empty:
        st.write(
            "Dieser Kunde gehörte in früheren Saisons nicht zu den ausgewählten "
            "Topkunden; ein Rückblick ist deshalb nicht möglich."
        )
    else:
        palette = ["#a8b8af", "#5f7d6d", "#d9822b"]
        fig_replay = go.Figure()
        for color, (season, season_rows) in zip(
            palette, replay.groupby("target_saison", sort=True)
        ):
            fig_replay.add_trace(
                go.Scatter(
                    x=season_rows["wochen_bis_ostern"],
                    y=season_rows["gesamt_gewaehlt"],
                    mode="lines+markers",
                    name=f"{season} Prognose",
                    line=dict(color=color),
                    hovertemplate="%{x} Wochen vor Ostern<br>%{y:,.0f} Eier<extra></extra>",
                )
            )
            fig_replay.add_trace(
                go.Scatter(
                    x=season_rows["wochen_bis_ostern"],
                    y=season_rows["actual_eier"],
                    mode="lines",
                    name=f"{season} tatsächlich",
                    line=dict(color=color, dash="dash"),
                    hovertemplate="tatsächlich %{y:,.0f} Eier<extra></extra>",
                )
            )
        fig_replay.update_layout(
            height=360,
            margin=dict(l=0, r=10, t=15, b=0),
            xaxis_title="Wochen bis Ostern",
            yaxis_title="geschätzte Saisonmenge",
            yaxis_tickformat=",d",
            separators=",.",
            xaxis_autorange="reversed",
            font=dict(color="#27352d", size=13),
            legend=dict(font=dict(color="#27352d")),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        fig_replay.update_xaxes(
            tickfont=dict(color="#27352d"),
            title_font=dict(color="#27352d"),
            linecolor="#9ca8a1",
        )
        fig_replay.update_yaxes(
            tickfont=dict(color="#27352d"),
            title_font=dict(color="#27352d"),
            gridcolor="#d9dedb",
        )
        st.plotly_chart(fig_replay, width="stretch")
        st.caption(
            "Durchgezogen: was das heutige Verfahren Woche für Woche geschätzt "
            "hätte, jeweils nur mit den damals bekannten Bestellungen. "
            "Gestrichelt: die tatsächliche Saisonmenge."
        )

purchase = get_purchase_snapshot()
if purchase is not None and not purchase.empty:
    st.markdown("### Einkaufsentscheidung drei Wochen vor Ostern")
    st.caption(
        "Diese Sicht gilt für alle Kunden zusammen, nicht nur für die Topkunden. "
        "Sie beantwortet, wie viele Eier bis Saisonende noch gefärbt werden "
        "müssen. Rohe Eier sind unkritisch, weil sie weiterverkauft werden "
        "können."
    )
    purchase_columns = st.columns(len(purchase))
    for column, (_, row) in zip(purchase_columns, purchase.iterrows()):
        group_name = GROUP_LABELS.get(row["produktgruppe"], row["produktgruppe"])
        remaining = row["prognose_restmenge"]
        with column:
            st.markdown(
                f"""
                <div class="forecast-card">
                  <div class="label">{group_name}</div>
                  <div class="value">{eggs(remaining) if pd.notna(remaining) else "–"}</div>
                  <div class="detail">noch zu färben bis Saisonende</div>
                  <div class="detail" style="margin-top:.45rem">
                    Saison {row["saison"]} ·
                    Stichtag {pd.Timestamp(row["stichtag"]):%d.%m.%Y} ·
                    färbbar ab {pd.Timestamp(row["faerbbar_ab"]):%d.%m.%Y}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption(row["grundlage"])
    st.caption(
        "Lohnfärben ist hier bewusst nicht enthalten: Dort bringt der Kunde "
        "eigene Eier mit, ein Rohwareneinkauf ist dafür nicht nötig."
    )

with st.expander("Bestellungen der laufenden Saison"):
    if orders.empty:
        st.write("Bis zum Stichtag sind keine Eierbestellungen vorhanden.")
    else:
        order_display = orders.copy()
        order_display["datum"] = order_display["datum"].dt.strftime("%d.%m.%Y")
        order_display["produktgruppe"] = order_display["produktgruppe"].map(
            lambda group: GROUP_LABELS.get(group, group)
        )
        order_display["anzahl_eier"] = order_display["anzahl_eier"].map(eggs)
        order_display["umsatz_netto"] = order_display["umsatz_netto"].map(
            lambda value: f"{value:,.2f} €".replace(",", "X")
            .replace(".", ",")
            .replace("X", ".")
        )
        st.dataframe(
            order_display.rename(
                columns={
                    "datum": "Datum",
                    "belegnummer": "Beleg",
                    "produktgruppe": "Produktgruppe",
                    "anzahl_eier": "Eier",
                    "umsatz_netto": "Umsatz netto",
                }
            ),
            hide_index=True,
            width="stretch",
        )

with st.expander("Wie entsteht die Schätzung?"):
    st.markdown(
        f"""
        1. **Auswahl:** Der Kunde gehört zu den {len(customer_options)}
           umsatzstärksten Kunden dieser Gruppe (Typ: {snapshot.customer_segment}).
        2. **Vorabprognose:** {eggs(snapshot.prior_forecast)} Eier mit
           „{label(QUANTITY_MODEL_INFO, snapshot.quantity_model)}“.
           {explanation(QUANTITY_MODEL_INFO, snapshot.quantity_model)}
        3. **Bestellkurve:** „{snapshot.curve}“. Sie bestimmt, welcher Anteil
           der Saisonmenge zu einem Zeitpunkt üblicherweise schon bestellt ist.
        4. **Anpassung ({snapshot.phase}):** „{snapshot.method}“.
           {explanation(UPDATE_METHOD_INFO, snapshot.method_key)}
        5. **Untergrenze:** Keine Schätzung liegt unter der bereits bestellten
           Menge.
        """
    )

with st.expander("Welche Verfahren werden verwendet, und warum?"):
    evaluation = data.evaluation
    quantity = evaluation["menge"]
    timing = evaluation["zeitpunkt"]
    steps = [
        (
            "Wer? Rangliste",
            (
                "Standardregel"
                if evaluation["rangliste"]["ist_standardregel"]
                else evaluation["rangliste"]["beschreibung"]
            ),
            percent(evaluation["rangliste"]["abdeckung"]) + " des Folgeumsatzes abgedeckt",
            evaluation["rangliste"]["begruendung"],
        ),
        (
            "Wie viel? Saisonmenge",
            label(QUANTITY_MODEL_INFO, quantity["modell"]),
            percent(quantity["wape_erwartet"]) + " Fehler je Kunde",
            quantity["begruendung"],
        ),
        (
            "Wann? Bestellkurve",
            label(SHAPE_MODEL_INFO, timing["modell"]),
            percent(timing["wape_erwartet"]) + " Fehler je 4 Wochen",
            timing["begruendung"],
        ),
    ]
    for phase, values in evaluation["anpassung"].items():
        steps.append(
            (
                f"Anpassung {PHASE_LABELS[phase]}",
                label(UPDATE_METHOD_INFO, values["verfahren"]),
                percent(values["wape_restmenge_erwartet"]) + " Fehler der Restmenge",
                values["begruendung"],
            )
        )
    # Als statische Tabelle, damit die langen Begründungen umbrechen statt
    # abgeschnitten zu werden.
    st.table(
        pd.DataFrame(
            steps,
            columns=["Schritt", "Verfahren", "Genauigkeit im Rücktest", "Begründung"],
        ).set_index("Schritt")
    )
    st.caption(
        "Alle getesteten Verfahren, die Fehler je Saison und die vollständige "
        "Herleitung stehen im lokalen Bericht "
        "reports/key_customer_model_comparison.md."
    )
