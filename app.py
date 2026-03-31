import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover
    load_dotenv = None

if load_dotenv is not None:
    load_dotenv()

try:
    import yfinance as yf
except Exception:  # pragma: no cover
    yf = None

st.set_page_config(page_title="Macro Trading Dashboard", layout="wide")

FRED_SERIES = {
    "2Y Treasury": "DGS2",
    "10Y Treasury": "DGS10",
    "30Y Treasury": "DGS30",
    "2s10s Curve": "T10Y2Y",
    "Fed Funds": "DFF",
    "10Y Breakeven": "T10YIE",
    "CPI": "CPIAUCSL",
    "Core CPI": "CPILFESL",
    "PCE": "PCEPI",
    "Core PCE": "PCEPILFE",
    "Unemployment": "UNRATE",
    "Payrolls": "PAYEMS",
    "Initial Claims": "ICSA",
    "Retail Sales": "RSAFS",
    "Industrial Production": "INDPRO",
    "WTI Crude": "DCOILWTICO",
    "Trade-Weighted Dollar": "DTWEXBGS",
}

MARKET_TICKERS = {
    "SPY": "SPY",
    "QQQ": "QQQ",
    "IWM": "IWM",
    "DIA": "DIA",
    "XLE": "XLE",
    "XLP": "XLP",
    "XLV": "XLV",
    "XLK": "XLK",
    "XLF": "XLF",
    "VIX": "^VIX",
    "BTC": "BTC-USD",
    "DXY Proxy": "UUP",
    "Oil": "CL=F",
    "Gold": "GC=F",
}

DEFAULT_FEDWATCH_SAMPLE = "data/fedwatch_sample.csv"


@dataclass
class SeriesSnapshot:
    name: str
    value: Optional[float]
    date: Optional[pd.Timestamp]
    prev_value: Optional[float]

    @property
    def delta(self) -> Optional[float]:
        if self.value is None or self.prev_value is None:
            return None
        return self.value - self.prev_value



def get_secret_or_env(name: str, default: str = "") -> str:
    if name in st.secrets:
        return str(st.secrets[name])
    return os.getenv(name, default)


@st.cache_data(ttl=900, show_spinner=False)
def fred_get_series(series_id: str, api_key: str, observation_start: str = "2022-01-01") -> pd.DataFrame:
    if not api_key:
        return pd.DataFrame(columns=["date", "value"])

    url = "https://api.stlouisfed.org/fred/series/observations"
    params = {
        "series_id": series_id,
        "api_key": api_key,
        "file_type": "json",
        "observation_start": observation_start,
    }
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    payload = response.json()
    rows = payload.get("observations", [])
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(columns=["date", "value"])
    frame = frame[["date", "value"]].copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame = frame.dropna(subset=["value"]).sort_values("date")
    return frame


@st.cache_data(ttl=600, show_spinner=False)
def yf_snapshot(ticker_map: Dict[str, str]) -> pd.DataFrame:
    if yf is None:
        return pd.DataFrame(columns=["label", "ticker", "price", "prev_close", "pct_change"])

    raw = yf.download(
        tickers=list(ticker_map.values()),
        period="5d",
        interval="1d",
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    if raw.empty:
        return pd.DataFrame(columns=["label", "ticker", "price", "prev_close", "pct_change"])

    rows = []
    for label, ticker in ticker_map.items():
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                close = raw[("Close", ticker)].dropna()
            else:
                close = raw["Close"].dropna()
            if close.empty:
                continue
            price = float(close.iloc[-1])
            prev_close = float(close.iloc[-2]) if len(close) > 1 else math.nan
            pct_change = ((price / prev_close) - 1.0) * 100 if prev_close and not math.isnan(prev_close) else math.nan
            rows.append(
                {
                    "label": label,
                    "ticker": ticker,
                    "price": price,
                    "prev_close": prev_close,
                    "pct_change": pct_change,
                }
            )
        except Exception:
            continue
    return pd.DataFrame(rows)


@st.cache_data(ttl=600, show_spinner=False)
def yf_history(ticker: str, period: str = "6mo") -> pd.DataFrame:
    if yf is None:
        return pd.DataFrame(columns=["Date", "Close"])
    hist = yf.download(tickers=ticker, period=period, interval="1d", auto_adjust=False, progress=False, threads=False)
    if hist.empty:
        return pd.DataFrame(columns=["Date", "Close"])
    frame = hist.reset_index()[["Date", "Close"]].dropna()
    return frame


@st.cache_data(ttl=600, show_spinner=False)
def fetch_cme_fedwatch(cme_url: str, bearer_token: str = "") -> pd.DataFrame:
    if not cme_url:
        return pd.DataFrame()

    headers = {}
    if bearer_token:
        headers["Authorization"] = f"Bearer {bearer_token}"

    response = requests.get(cme_url, headers=headers, timeout=30)
    response.raise_for_status()
    payload = response.json()

    if isinstance(payload, dict):
        for key in ("data", "results", "items", "rows"):
            if isinstance(payload.get(key), list):
                frame = pd.DataFrame(payload[key])
                return normalize_fedwatch(frame)
    if isinstance(payload, list):
        return normalize_fedwatch(pd.DataFrame(payload))
    return pd.DataFrame()



def normalize_fedwatch(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame

    aliases = {
        "meeting_date": ["meeting_date", "meetingDate", "fomcMeetingDate", "meeting"],
        "target_range": ["target_range", "targetRange", "rateRange", "target"],
        "prob_current": ["prob_current", "probabilityCurrent", "current", "probability"],
        "prob_1d": ["prob_1d", "probability1d", "oneDayAgo", "probability_1d"],
        "prob_1w": ["prob_1w", "probability1w", "oneWeekAgo", "probability_1w"],
        "prob_1m": ["prob_1m", "probability1m", "oneMonthAgo", "probability_1m"],
        "as_of": ["as_of", "asOf", "timestamp", "snapshotTime"],
    }

    renamed = {}
    lower_map = {col.lower(): col for col in frame.columns}
    for canonical, options in aliases.items():
        for option in options:
            if option in frame.columns:
                renamed[option] = canonical
                break
            if option.lower() in lower_map:
                renamed[lower_map[option.lower()]] = canonical
                break

    frame = frame.rename(columns=renamed).copy()
    required = {"meeting_date", "target_range", "prob_current"}
    if not required.issubset(set(frame.columns)):
        return pd.DataFrame()

    for col in ("prob_current", "prob_1d", "prob_1w", "prob_1m"):
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        else:
            frame[col] = pd.NA

    frame["meeting_date"] = pd.to_datetime(frame["meeting_date"], errors="coerce")
    if "as_of" in frame.columns:
        frame["as_of"] = pd.to_datetime(frame["as_of"], errors="coerce")
    else:
        frame["as_of"] = pd.NaT
    frame = frame.dropna(subset=["meeting_date", "target_range", "prob_current"]).sort_values(["meeting_date", "target_range"])
    return frame


@st.cache_data(ttl=300, show_spinner=False)
def load_fedwatch(sample_path: str, cme_url: str = "", bearer_token: str = "") -> Tuple[pd.DataFrame, str]:
    if cme_url:
        live = fetch_cme_fedwatch(cme_url=cme_url, bearer_token=bearer_token)
        if not live.empty:
            return live, "CME FedWatch API"

    if os.path.exists(sample_path):
        sample = pd.read_csv(sample_path)
        sample = normalize_fedwatch(sample)
        if not sample.empty:
            return sample, "Local sample CSV"

    return pd.DataFrame(), "No FedWatch source"



def latest_snapshot(frame: pd.DataFrame, name: str) -> SeriesSnapshot:
    if frame.empty:
        return SeriesSnapshot(name=name, value=None, date=None, prev_value=None)
    latest_row = frame.iloc[-1]
    prev_row = frame.iloc[-2] if len(frame) > 1 else None
    return SeriesSnapshot(
        name=name,
        value=float(latest_row["value"]),
        date=pd.to_datetime(latest_row["date"]),
        prev_value=float(prev_row["value"]) if prev_row is not None else None,
    )



def annualized_3m_change(frame: pd.DataFrame) -> Optional[float]:
    if len(frame) < 4:
        return None
    recent = frame["value"].iloc[-1]
    prior = frame["value"].iloc[-4]
    if prior == 0:
        return None
    return ((recent / prior) ** 4 - 1) * 100



def yoy_change(frame: pd.DataFrame) -> Optional[float]:
    if len(frame) < 13:
        return None
    recent = frame["value"].iloc[-1]
    prior = frame["value"].iloc[-13]
    if prior == 0:
        return None
    return ((recent / prior) - 1) * 100



def simple_regime(scores: Dict[str, int]) -> str:
    risk = scores.get("risk", 50)
    inflation = scores.get("inflation", 50)
    growth = scores.get("growth", 50)

    if inflation >= 65 and growth <= 45:
        return "Stagflation risk"
    if risk >= 60 and growth >= 55 and inflation <= 60:
        return "Risk-on / disinflationary growth"
    if risk <= 40 and inflation >= 60:
        return "Risk-off / higher-for-longer"
    if risk <= 40 and growth <= 45:
        return "Growth scare / defensive"
    return "Mixed / crosscurrents"



def clamp_score(value: float) -> int:
    return int(max(0, min(100, round(value))))



def compute_scores(series_map: Dict[str, pd.DataFrame], market_df: pd.DataFrame) -> Dict[str, int]:
    cpi_3m = annualized_3m_change(series_map.get("CPI", pd.DataFrame()))
    core_pce_3m = annualized_3m_change(series_map.get("Core PCE", pd.DataFrame()))
    unemployment = latest_snapshot(series_map.get("Unemployment", pd.DataFrame()), "Unemployment").value
    claims = latest_snapshot(series_map.get("Initial Claims", pd.DataFrame()), "Initial Claims").value
    retail_yoy = yoy_change(series_map.get("Retail Sales", pd.DataFrame()))
    ip_yoy = yoy_change(series_map.get("Industrial Production", pd.DataFrame()))
    curve = latest_snapshot(series_map.get("2s10s Curve", pd.DataFrame()), "2s10s Curve").value

    vix_move = market_df.loc[market_df["label"] == "VIX", "pct_change"]
    qqq_move = market_df.loc[market_df["label"] == "QQQ", "pct_change"]
    xle_move = market_df.loc[market_df["label"] == "XLE", "pct_change"]
    xlk_move = market_df.loc[market_df["label"] == "XLK", "pct_change"]

    inflation_inputs = [x for x in [cpi_3m, core_pce_3m] if x is not None]
    inflation_score = 50 if not inflation_inputs else clamp_score(35 + sum(inflation_inputs) / len(inflation_inputs) * 10)

    growth_inputs = [x for x in [retail_yoy, ip_yoy] if x is not None]
    growth_score = 50 if not growth_inputs else clamp_score(45 + sum(growth_inputs) / len(growth_inputs) * 3)

    labor_score = 50
    if unemployment is not None:
        labor_score += (4.5 - unemployment) * 12
    if claims is not None:
        labor_score += (260000 - claims) / 12000
    labor_score = clamp_score(labor_score)

    risk_score = 50
    if not vix_move.empty and pd.notna(vix_move.iloc[0]):
        risk_score += -1.5 * float(vix_move.iloc[0])
    if not qqq_move.empty and pd.notna(qqq_move.iloc[0]):
        risk_score += float(qqq_move.iloc[0]) * 2.5
    if not xlk_move.empty and pd.notna(xlk_move.iloc[0]):
        risk_score += float(xlk_move.iloc[0]) * 1.5
    if not xle_move.empty and pd.notna(xle_move.iloc[0]):
        risk_score += -0.8 * max(0.0, float(xle_move.iloc[0]))
    risk_score = clamp_score(risk_score)

    policy_score = 50
    if curve is not None:
        policy_score += curve * 8
    policy_score = clamp_score(policy_score)

    return {
        "inflation": inflation_score,
        "growth": growth_score,
        "labor": labor_score,
        "risk": risk_score,
        "policy": policy_score,
    }



def color_for_score(score: int) -> str:
    if score >= 66:
        return "green"
    if score <= 34:
        return "red"
    return "orange"



def score_card(label: str, score: int, help_text: str = "") -> None:
    emoji = "🟢" if score >= 66 else "🟠" if score > 34 else "🔴"
    st.metric(label=label, value=f"{score}/100", help=help_text)
    st.caption(f"{emoji} {label} tone")



def plot_line(frame: pd.DataFrame, title: str, y_title: str = "Value") -> None:
    if frame.empty:
        st.info(f"No data available for {title}.")
        return
    fig = px.line(frame, x="date" if "date" in frame.columns else "Date", y="value" if "value" in frame.columns else "Close", title=title)
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=50, b=10), yaxis_title=y_title, xaxis_title="")
    st.plotly_chart(fig, use_container_width=True)



def fedwatch_panel(frame: pd.DataFrame, source_label: str) -> None:
    st.subheader("Fed rate probabilities")
    st.caption(f"Source active: {source_label}")

    if frame.empty:
        st.warning("No FedWatch data loaded. Add a CME API URL or keep the sample CSV in place.")
        return

    meetings = sorted(frame["meeting_date"].dropna().dt.strftime("%Y-%m-%d").unique().tolist())
    selected = st.selectbox("Meeting", meetings, index=0)
    meeting_date = pd.to_datetime(selected)
    current = frame.loc[frame["meeting_date"] == meeting_date].copy()
    current["Δ vs 1D"] = current["prob_current"] - current["prob_1d"].fillna(0)
    current["Δ vs 1W"] = current["prob_current"] - current["prob_1w"].fillna(0)
    current["Δ vs 1M"] = current["prob_current"] - current["prob_1m"].fillna(0)
    current = current.sort_values("prob_current", ascending=False)

    lead = current.iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Most likely range", str(lead["target_range"]))
    c2.metric("Current probability", f"{lead['prob_current']:.1f}%")
    c3.metric("Change vs 1 day", f"{lead['Δ vs 1D']:+.1f} pts")
    c4.metric("Change vs 1 week", f"{lead['Δ vs 1W']:+.1f} pts")

    st.dataframe(
        current[["target_range", "prob_current", "prob_1d", "prob_1w", "prob_1m", "Δ vs 1D", "Δ vs 1W", "Δ vs 1M"]]
        .rename(
            columns={
                "target_range": "Target range",
                "prob_current": "Current %",
                "prob_1d": "1D ago %",
                "prob_1w": "1W ago %",
                "prob_1m": "1M ago %",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    heat = frame.pivot_table(index="target_range", columns="meeting_date", values="prob_current", aggfunc="max")
    heat.columns = [pd.to_datetime(c).strftime("%Y-%m-%d") for c in heat.columns]
    fig = go.Figure(
        data=go.Heatmap(
            z=heat.fillna(0).values,
            x=list(heat.columns),
            y=list(heat.index),
            text=heat.round(1).fillna(0).astype(str).values,
            texttemplate="%{text}",
            hovertemplate="Meeting: %{x}<br>Range: %{y}<br>Prob: %{z:.1f}%<extra></extra>",
        )
    )
    fig.update_layout(height=420, title="Probability map by meeting")
    st.plotly_chart(fig, use_container_width=True)



def summary_text(scores: Dict[str, int], series_map: Dict[str, pd.DataFrame], market_df: pd.DataFrame) -> str:
    inflation = scores["inflation"]
    growth = scores["growth"]
    risk = scores["risk"]
    policy = scores["policy"]

    curve = latest_snapshot(series_map.get("2s10s Curve", pd.DataFrame()), "2s10s").value
    oil = market_df.loc[market_df["label"] == "Oil", "pct_change"]
    qqq = market_df.loc[market_df["label"] == "QQQ", "pct_change"]

    notes = []
    if inflation >= 65:
        notes.append("inflation pressure is still elevated")
    elif inflation <= 40:
        notes.append("inflation pressure is easing")
    else:
        notes.append("inflation signals are mixed")

    if growth >= 60:
        notes.append("growth data is holding up")
    elif growth <= 40:
        notes.append("growth is softening")
    else:
        notes.append("growth is steady but not decisive")

    if curve is not None:
        if curve < 0:
            notes.append("the yield curve remains inverted")
        else:
            notes.append("the curve is positively sloped")

    if not oil.empty and pd.notna(oil.iloc[0]) and float(oil.iloc[0]) > 1:
        notes.append("oil strength adds inflation risk for equities")

    if not qqq.empty and pd.notna(qqq.iloc[0]):
        if float(qqq.iloc[0]) < -1:
            notes.append("tech is under pressure on the day")
        elif float(qqq.iloc[0]) > 1:
            notes.append("tech is helping sentiment")

    if policy <= 40:
        notes.append("policy conditions still lean restrictive")
    elif policy >= 60:
        notes.append("policy conditions are loosening at the margin")

    if risk <= 40:
        notes.append("overall tape leans defensive")
    elif risk >= 60:
        notes.append("overall tape leans risk-on")

    return "; ".join(notes).capitalize() + "."


# ---------------------------- UI ----------------------------
st.title("Macro Trading Dashboard")
st.caption("Built for regime tracking, rates, inflation, growth, labor, and Fed repricing.")

with st.sidebar:
    st.header("Connections")
    fred_api_key = st.text_input("FRED API key", value=get_secret_or_env("FRED_API_KEY"), type="password")
    bea_api_key = st.text_input("BEA API key (optional)", value=get_secret_or_env("BEA_API_KEY"), type="password")
    cme_url = st.text_input("CME FedWatch JSON URL (optional)", value=get_secret_or_env("CME_FEDWATCH_JSON_URL"))
    cme_token = st.text_input("CME FedWatch bearer token (optional)", value=get_secret_or_env("CME_FEDWATCH_BEARER_TOKEN"), type="password")
    sample_path = st.text_input("FedWatch sample path", value=DEFAULT_FEDWATCH_SAMPLE)
    st.markdown("---")
    chart_period = st.selectbox("Market chart period", ["1mo", "3mo", "6mo", "1y"], index=2)
    st.info("Without a FRED API key, the economic time series will stay empty. Without CME credentials, the FedWatch panel falls back to the local sample CSV.")

series_map: Dict[str, pd.DataFrame] = {}
if fred_api_key:
    for name, series_id in FRED_SERIES.items():
        start = "2022-01-01"
        if name in {"CPI", "Core CPI", "PCE", "Core PCE", "Unemployment", "Payrolls", "Retail Sales", "Industrial Production"}:
            start = "2019-01-01"
        elif name == "Initial Claims":
            start = "2023-01-01"
        elif name == "WTI Crude":
            start = "2024-01-01"
        series_map[name] = fred_get_series(series_id=series_id, api_key=fred_api_key, observation_start=start)
else:
    for name in FRED_SERIES:
        series_map[name] = pd.DataFrame(columns=["date", "value"])

market_df = yf_snapshot(MARKET_TICKERS)
scores = compute_scores(series_map=series_map, market_df=market_df)
regime = simple_regime(scores)
summary = summary_text(scores, series_map, market_df)
fedwatch_df, fedwatch_source = load_fedwatch(sample_path=sample_path, cme_url=cme_url, bearer_token=cme_token)

r1, r2, r3, r4, r5 = st.columns(5)
with r1:
    st.metric("Regime", regime)
with r2:
    score_card("Inflation", scores["inflation"], "Higher score = more inflation pressure.")
with r3:
    score_card("Growth", scores["growth"], "Higher score = firmer activity data.")
with r4:
    score_card("Labor", scores["labor"], "Higher score = tighter labor backdrop.")
with r5:
    score_card("Risk", scores["risk"], "Higher score = stronger risk appetite.")

st.write(summary)

if not market_df.empty:
    st.subheader("Market pulse")
    pulse_cols = st.columns(min(len(market_df), 7))
    for idx, row in market_df.head(7).iterrows():
        col = pulse_cols[idx % len(pulse_cols)]
        col.metric(row["label"], f"{row['price']:.2f}", f"{row['pct_change']:+.2f}%")

main_tab, rates_tab, macro_tab, fed_tab, setup_tab = st.tabs([
    "Dashboard",
    "Rates & policy",
    "Inflation, growth, labor",
    "Fed probabilities",
    "Setup",
])

with main_tab:
    c1, c2 = st.columns([1.1, 0.9])
    with c1:
        st.subheader("Key rates")
        key_names = ["2Y Treasury", "10Y Treasury", "30Y Treasury", "2s10s Curve", "Fed Funds"]
        rows = []
        for name in key_names:
            snap = latest_snapshot(series_map.get(name, pd.DataFrame()), name)
            rows.append(
                {
                    "Series": name,
                    "Latest": snap.value,
                    "Prev": snap.prev_value,
                    "Delta": snap.delta,
                    "Date": snap.date.date().isoformat() if snap.date is not None else "",
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with c2:
        fedwatch_panel(fedwatch_df, fedwatch_source)

with rates_tab:
    left, right = st.columns(2)
    with left:
        plot_line(series_map.get("2Y Treasury", pd.DataFrame()), "2Y Treasury yield", "Yield")
        plot_line(series_map.get("10Y Treasury", pd.DataFrame()), "10Y Treasury yield", "Yield")
    with right:
        plot_line(series_map.get("30Y Treasury", pd.DataFrame()), "30Y Treasury yield", "Yield")
        plot_line(series_map.get("2s10s Curve", pd.DataFrame()), "2s10s curve", "Spread")

    st.subheader("Trading context")
    st.write(
        "Use this section to see whether the market is repricing duration risk, easing expectations, or curve stress. "
        "Rising front-end yields and a falling curve often create pressure on long-duration growth names."
    )

with macro_tab:
    l1, l2 = st.columns(2)
    with l1:
        plot_line(series_map.get("CPI", pd.DataFrame()), "CPI", "Index")
        plot_line(series_map.get("Core CPI", pd.DataFrame()), "Core CPI", "Index")
        plot_line(series_map.get("PCE", pd.DataFrame()), "PCE", "Index")
        plot_line(series_map.get("Core PCE", pd.DataFrame()), "Core PCE", "Index")
    with l2:
        plot_line(series_map.get("Retail Sales", pd.DataFrame()), "Retail sales", "Level")
        plot_line(series_map.get("Industrial Production", pd.DataFrame()), "Industrial production", "Index")
        plot_line(series_map.get("Unemployment", pd.DataFrame()), "Unemployment rate", "%")
        plot_line(series_map.get("Initial Claims", pd.DataFrame()), "Initial jobless claims", "Claims")

with fed_tab:
    fedwatch_panel(fedwatch_df, fedwatch_source)
    st.markdown("#### How to read this")
    st.write(
        "Focus on where the highest-probability target range is moving, then compare that change against 1 day, 1 week, and 1 month ago. "
        "That lets you catch the pace of policy repricing instead of only staring at the current level."
    )

with setup_tab:
    st.subheader("What is already wired")
    st.markdown(
        """
- FRED economic series pull through the official FRED API.
- Market pulse uses Yahoo Finance tickers for quick daily context.
- FedWatch supports an official CME JSON feed if you have credentials.
- Without CME credentials, the dashboard falls back to a local CSV so you can still test the layout and change-tracking logic.
        """
    )
    st.subheader("What to add next")
    st.markdown(
        """
1. Plug in your CME FedWatch URL and token.
2. Replace delayed market tickers with your preferred live market feed.
3. Add an economic release calendar panel.
4. Add alerting when probabilities shift more than a chosen threshold.
5. Add sector mapping so the dashboard explains which areas of the market should care most.
        """
    )
    st.subheader("Optional BEA extension")
    if bea_api_key:
        st.success("BEA key detected. The app is ready for a GDP and PCE extension in the next pass.")
    else:
        st.info("Add a BEA API key when you want to extend this into GDP, personal income, and detailed BEA tables.")
