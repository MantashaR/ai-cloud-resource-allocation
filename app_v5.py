"""
AI-Driven Intelligent Cloud Resource Allocation & Predictive Autoscaling - dashboard v5 (realistic, India)
v5 = v4 + real traffic (Hindi Wikipedia page views), Indian events (Diwali sale, IPL, results day),
real-world server size / start-up time, prices in Rs for Indian cloud regions.
Run:  streamlit run app_v5.py --server.port 8505
"""
import hashlib
from urllib.parse import urlencode
import re
import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from core.simulator import generate_workload, SCENARIOS, STEPS_PER_DAY, STEP_MIN, REQ_PER_VCPU
from core.pipeline import run_experiment, what_if, HYBRID
from core.extras import (REGIONS, TREE_KG_PER_YEAR, CAR_KG_PER_KM, PHONE_KWH, cloud_costs,
                         carbon_table, spot_split, build_pdf)
from core.prometheus import fetch_workload
from core.india import (CLOUDS_IN as CLOUDS, EVENTS, POD_CPU, POD_MEM, PRICE_HR_USD, BOOT_STEPS, INR_PER_USD,
                        inr, generate_india, load_wikipedia, fetch_wikipedia, WIKI_PROJECTS)

MIN_DAYS = 10   # the anomaly detector compares with last week, so it needs > 1 week of history

st.set_page_config(page_title="AI Cloud Resource Allocation", page_icon="☁️", layout="wide",
                   initial_sidebar_state="expanded")

STATIC, REACTIVE, PREDICT = "Static (peak provisioning)", "Reactive (HPA threshold)", "AI Predictive (ML forecast)"
ORDER = [STATIC, REACTIVE, PREDICT, HYBRID]
NAME = {STATIC: "Fixed servers", REACTIVE: "Normal autoscaling", PREDICT: "AI prediction only",
        HYBRID: "Our AI (prediction + learning)"}
ICON = {STATIC: "🧱", REACTIVE: "🐢", PREDICT: "🔮", HYBRID: "🚀"}
COLORS = {STATIC: "#9CA3AF", REACTIVE: "#F59E0B", PREDICT: "#3B82F6", HYBRID: "#10B981"}
GOOD, BAD, INK = "#10B981", "#EF4444", "#6B7280"
PLOT = dict(margin=dict(t=30, b=10, l=10, r=10), legend=dict(orientation="h", y=-0.15),
            hovermode="x unified", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")

SITUATIONS = {
    "🛒 Normal online shop": "E-commerce (daily + weekly pattern)",
    "⚡ Flash sale (sudden rush)": "Flash sale (sudden unseen surge)",
    "📈 App going viral (steady growth)": "Steady growth (startup going viral)",
}
PROBLEM_INFO = {
    "Traffic spike": ("🌊", "Visitors suddenly jumped, like a sale going viral."),
    "Traffic drop": ("📉", "Visitors suddenly dropped, which can mean something upstream is broken."),
    "Memory spike": ("🧠", "Memory kept growing without more visitors. Looks like a memory leak."),
    "Abnormal CPU": ("🔥", "CPU went up but visitors did not. Looks like a stuck or runaway process."),
}

st.markdown("""
<style>
.block-container {padding-top: 1.2rem; max-width: 1250px;}
.hero {background: linear-gradient(120deg,#4F46E5 0%,#0EA5E9 55%,#10B981 100%); color:white;
       padding:26px 32px; border-radius:20px; margin-bottom:18px; box-shadow:0 10px 30px rgba(79,70,229,.25);}
.hero h1 {color:white; margin:0; font-size:2.1rem; line-height:1.2;}
.hero p {margin:8px 0 0 0; opacity:.95; font-size:1.1rem;}
.stat {border-radius:18px; padding:20px 22px; min-height:150px; color:white; box-shadow:0 6px 18px rgba(0,0,0,.10);
       display:flex; flex-direction:column; justify-content:center;}
.stat .v {font-size:2.5rem; font-weight:800; line-height:1.1;}
.stat .l {font-size:1rem; opacity:.95; margin-top:4px;}
.card {border:1px solid rgba(128,128,128,.25); border-radius:16px; padding:18px 20px; height:100%;
       background:rgba(128,128,128,.04);}
.card h4 {margin:0 0 6px 0;}
.step {text-align:center; border-radius:16px; padding:18px 12px; min-height:215px;
       background:rgba(79,70,229,.07); border:1px solid rgba(79,70,229,.25);}
.step .i {font-size:2.4rem;}
.step .t {font-weight:700; font-size:1.1rem; margin:4px 0;}
.step .d {font-size:.92rem; opacity:.85;}
.arrow {text-align:center; font-size:2rem; padding-top:38px; opacity:.5;}
.note {border-left:5px solid #4F46E5; background:rgba(79,70,229,.07); border-radius:10px;
       padding:12px 16px; margin:6px 0 14px 0; font-size:1.02rem;}
.read {font-size:.9rem; opacity:.8; margin-top:-6px;}
.chip {display:inline-block; padding:2px 12px; border-radius:999px; font-size:.82rem; font-weight:700; color:white;}
.vmgrid {display:flex; flex-wrap:wrap; gap:4px; min-height:44px;}
.vm {width:16px; height:16px; border-radius:4px;}
.run {background:#10B981;} .boot {background:#F59E0B; animation:blink .8s infinite;}
.idle {background:rgba(156,163,175,.55);} .miss {background:transparent; border:2px dashed #EF4444; box-sizing:border-box;}
@keyframes blink {50% {opacity:.35;}}
.big {font-size:1.15rem; line-height:1.7;}
[data-testid="stToolbar"], [data-testid="stMainMenu"], [data-testid="stAppDeployButton"],
[data-testid="stDecoration"] {display:none !important;}
header[data-testid="stHeader"] {background:transparent; height:0;}
[data-testid="stSidebar"] {min-width:290px; max-width:290px;}
[data-testid="stSidebar"] .block-container, [data-testid="stSidebarUserContent"] {padding-top:1rem;}
[data-testid="stSidebarHeader"] {height:2.2rem; padding-top:.4rem; padding-bottom:0;}
.brand {background:linear-gradient(120deg,#4F46E5 0%,#0EA5E9 55%,#10B981 100%); color:white; border-radius:14px;
        padding:12px 14px; margin-bottom:6px; line-height:1.3;}
.brand b {font-size:1.12rem;} .brand span {font-size:.8rem; opacity:.9;}
.sbh {font-size:.78rem; font-weight:700; letter-spacing:.06em; text-transform:uppercase; opacity:.6; margin:10px 0 2px 0;}
.st-key-nav [role="radiogroup"] {gap:2px;}
.st-key-nav label {padding:6px 10px; border-radius:10px; width:100%;}
.st-key-nav label:has(input:checked) {background:rgba(79,70,229,.12); font-weight:700;}
.topbar {display:flex; align-items:center; gap:14px; flex-wrap:wrap; margin:0 0 10px 0;}
.topbar .t {font-size:1.55rem; font-weight:800; background:linear-gradient(90deg,#4F46E5,#0EA5E9,#10B981);
            -webkit-background-clip:text; background-clip:text; color:transparent;}
.topbar .s {font-size:.92rem; opacity:.75;}
.kpis {display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin:4px 0 16px 0;}
.kpi {border-radius:14px; padding:10px 14px; border:1px solid rgba(128,128,128,.22); background:rgba(128,128,128,.05);}
.kpi .k {font-size:.78rem; opacity:.7;} .kpi .v {font-size:1.35rem; font-weight:800; line-height:1.25;}
.kpi .d {font-size:.78rem; opacity:.75;}
@media (max-width: 900px) {.kpis {grid-template-columns:repeat(2,1fr);}}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="topbar hero-lite"><div class="t">☁️ AI Cloud Resource Allocation</div>
<div class="s">Predicts traffic, adds servers <b>before</b> the rush, removes them when it's quiet, and explains every
decision · India setting: 2 CPU / 4 GB servers that take 10 min to start, prices in ₹</div></div>
""", unsafe_allow_html=True)

# ---- sidebar: data, pages, dark mode, report ---------------------------------
sb = st.sidebar
sb.markdown('<div class="brand"><b>☁️ AI Cloud Allocator</b><br><span>Predictive autoscaling · India edition</span>'
            '</div>', unsafe_allow_html=True)
sb.markdown('<div class="sbh">📂 Data</div>', unsafe_allow_html=True)
SOURCES = ["🌐 Real traffic (Wikipedia)", "🪔 Indian events", "📄 Upload CSV", "📡 Live Prometheus"]
source = sb.radio("Where should the data come from?", SOURCES, label_visibility="collapsed")
event_slot = sb.container()
sb.markdown('<div class="sbh">🧭 Pages</div>', unsafe_allow_html=True)
nav_slot = sb.container()
sb.markdown('<div class="sbh">⚙️ Options</div>', unsafe_allow_html=True)
dark = sb.toggle("🌙 Dark mode", key="dark")
report_slot = sb.empty()
if dark:
    st.markdown("""
    <style>
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {background:#0F172A !important;}
    .stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp td, .stApp th,
    .stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stCaptionContainer"],
    .stApp [data-testid="stWidgetLabel"], .stApp [data-testid="stExpander"] summary,
    .stApp [data-testid="stSliderTickBar"], .stApp [data-testid="stSliderThumbValue"] {color:#E5E7EB !important;}
    .stApp .card, .stApp .step {background:rgba(255,255,255,.05); border-color:rgba(255,255,255,.15);}
    .stApp .note {background:rgba(129,140,248,.14);}
    .stApp [data-testid="stAlert"] > div {background:rgba(59,130,246,.18) !important;}
    .stApp [data-testid="stExpander"] details {background:rgba(255,255,255,.04); border-color:rgba(255,255,255,.15);}
    .stApp table {background:transparent !important;}
    .stApp th, .stApp td {border-color:rgba(255,255,255,.15) !important;}
    .stApp button[kind="secondary"] {
        background:#1E293B !important; color:#E5E7EB !important; border-color:#334155 !important;}
    [data-testid="stSidebar"] {background:#0B1222 !important; border-right:1px solid #1E293B;}
    [data-testid="stSidebar"] * {color:#E5E7EB;}
    .st-key-nav label:has(input:checked) {background:rgba(129,140,248,.22);}
    .stApp .kpi {background:rgba(255,255,255,.04); border-color:rgba(255,255,255,.14);}
    </style>""", unsafe_allow_html=True)
@st.cache_resource(show_spinner=False)
def result_store():
    """Trained results shared by all sessions, one per data set."""
    return {}


def train(key, make_wl):
    store = result_store()
    if key not in store:
        bar = st.progress(0.0, text="🤖 First run: training the AI ...")
        store[key] = run_experiment(
            make_wl(), pod_cpu=POD_CPU, pod_mem=POD_MEM, price_hr=PRICE_HR_USD, boot_steps=BOOT_STEPS,
            progress=lambda msg, frac: bar.progress(min(frac, 1.0), text=f"🤖 First run: training the AI. {msg}"))
        bar.empty()
    return store[key]


@st.cache_data(show_spinner=False, max_entries=40)
def cached_what_if(key, pct):
    res = what_if(result_store()[key], pct)
    return {k: (v[0], v[1]) for k, v in res.items()}


def to_workload(raw, has_time):
    """Turn real metrics into the AI's input. Only `cpu` is required."""
    cpu_u = pd.to_numeric(raw["cpu"], errors="coerce").ffill().bfill().clip(lower=0.1).to_numpy()
    def col(name, fallback):
        if name in raw and pd.to_numeric(raw[name], errors="coerce").notna().any():
            return pd.to_numeric(raw[name], errors="coerce").ffill().bfill().clip(lower=0).to_numpy()
        return fallback
    times = (pd.to_datetime(raw["time"]).reset_index(drop=True) if has_time
             else pd.date_range("2026-01-05", periods=len(raw), freq=f"{STEP_MIN}min"))
    return pd.DataFrame({
        "time": times, "cpu": cpu_u,
        "requests": col("requests", cpu_u * REQ_PER_VCPU),
        "memory": col("memory", 10 + 0.45 * cpu_u).clip(min=0.1),
        "injected": raw["injected"].fillna("").astype(str).to_numpy() if "injected" in raw else "",
    })


src_box = st.container()
if source == SOURCES[0]:
    wiki_site = event_slot.selectbox("Website", list(WIKI_PROJECTS), key="wiki_site")
    if event_slot.button("🔄 Fetch latest real data", width="stretch",
                         help="Downloads the last 28 days of real hourly visitors from the public Wikimedia API"):
        try:
            with st.spinner(f"Downloading real visitor numbers of {wiki_site} from Wikimedia ..."):
                st.session_state.wiki_live = (wiki_site, fetch_wikipedia(WIKI_PROJECTS[wiki_site]))
        except RuntimeError as exc:
            st.session_state.pop("wiki_live", None)
            event_slot.warning(f"⚠️ {exc}. Using the saved Hindi Wikipedia data instead.")
    live = st.session_state.get("wiki_live")
    if live and live[0] == wiki_site:
        wraw = live[1]
        a_, b_ = wraw["time_utc"].min(), wraw["time_utc"].max()
        event_slot.caption(f"🟢 **Live real data:** hourly page views of {wiki_site} by real users, "
                           f"{a_:%d %b} to {b_:%d %b %Y}, downloaded just now from the Wikimedia API. Shown in "
                           f"Indian time, spread over 5-minute steps. Busiest hour = 55 CPUs.")
        scenario_label = data_name = f"Real traffic (live): {wiki_site}"
        data_key = f"wiki-live-{WIKI_PROJECTS[wiki_site]}-{b_:%Y%m%d%H}"
        R = train(data_key, lambda: load_wikipedia(raw=wraw))
    else:
        if wiki_site != "Hindi Wikipedia":
            event_slot.info(f"Press **🔄 Fetch** to download {wiki_site}. Showing the saved Hindi data until then.")
        event_slot.caption("📊 **Real data (saved copy):** hourly page views of Hindi Wikipedia by real users, "
                           "9 Nov to 7 Dec 2026, from the public Wikimedia API. Shown in Indian time, spread over "
                           "5-minute steps. Busiest hour = 55 CPUs.")
        scenario_label = data_name = "Real traffic: Hindi Wikipedia"
        data_key = "wiki-hi"
        R = train(data_key, load_wikipedia)

elif source == SOURCES[1]:
    situation = event_slot.radio("Pick an Indian event:", list(EVENTS))
    scenario_label = data_name = situation
    data_key = "in-" + EVENTS[situation]
    R = train(data_key, lambda: generate_india(EVENTS[situation]))
    event_slot.caption({
        "diwali": "🛍️ An online shop. A Dussehra sale two weeks earlier, then a 3-day Diwali sale that opens at "
                  "midnight with a rush, and a quiet Diwali night when everyone is celebrating.",
        "ipl": "📺 A cricket streaming app. A match every evening at 7:30 PM, double-headers on weekends, a rush at "
               "the innings break, and the big IPL final.",
        "results": "🎓 A results website. Normal college-hours traffic, then results are announced at 11:00 AM "
                   "and lakhs of students arrive at once.",
    }[EVENTS[situation]])

elif source == SOURCES[2]:
    a, b = src_box.columns([3, 2])
    up = a.file_uploader(f"CSV with 5-minute rows. Needs a `cpu` column (CPUs used) and at least {MIN_DAYS} days "
                         f"({MIN_DAYS * STEPS_PER_DAY} rows). `requests`, `memory` and `time` are optional.",
                         type="csv")
    b.markdown("**No file handy?** Download a sample (4 weeks of an Indian online shop), then upload it.")
    b.download_button("⬇️ Sample CSV", generate_india("diwali", seed=7).drop(columns="injected")
                      .to_csv(index=False), "sample_workload.csv", "text/csv")
    if up is None:
        st.info("⬆️ Upload a CSV to let the AI learn from your own data.")
        st.stop()
    raw = pd.read_csv(up)
    if "cpu" not in raw.columns or len(raw) < MIN_DAYS * STEPS_PER_DAY:
        st.error(f"The CSV needs a numeric `cpu` column and at least {MIN_DAYS * STEPS_PER_DAY} rows "
                 f"({MIN_DAYS} days of 5-minute data). This file has {len(raw)} rows.")
        st.stop()
    has_time = "time" in raw.columns and pd.to_datetime(raw["time"], errors="coerce").notna().all()
    wl_up = to_workload(raw, has_time)
    scenario_label = data_name = f"Uploaded: {up.name}"
    data_key = "csv-" + hashlib.md5(up.getvalue()).hexdigest()
    R = train(data_key, lambda: wl_up)

else:
    a, b, c, d = src_box.columns([3, 2, 2, 1])
    p_url = a.text_input("Prometheus URL", "http://localhost:9090")
    p_ns = b.text_input("Kubernetes namespace", "default")
    p_sel = c.text_input("Pod selector (PromQL)", 'pod=~"web-.*"')
    p_days = d.number_input("Days", MIN_DAYS, 60, 28)
    with src_box.expander("🔑 Bearer token (only if your Prometheus needs a login)"):
        p_tok = st.text_input("Token", type="password")
    src_box.caption("Reads CPU (`container_cpu_usage_seconds_total`), memory (`container_memory_working_set_bytes`) "
                    "and, if your app exports it, `http_requests_total`, every 5 minutes.")
    if src_box.button("📡 Fetch live metrics and train the AI", type="primary"):
        try:
            with st.spinner("Reading metrics from Prometheus ..."):
                st.session_state.prom_wl = fetch_workload(p_url, p_ns, p_sel, int(p_days), p_tok or None)
                st.session_state.prom_name = f"Prometheus: {p_ns} / {p_sel}"
        except RuntimeError as exc:
            st.session_state.pop("prom_wl", None)
            st.error(f"❌ {exc}")
    if "prom_wl" not in st.session_state:
        st.info("📡 Enter your Prometheus details and press **Fetch**. No cluster today? Use "
                "**🌐 Real traffic** or **🪔 Indian events** for the demo.")
        st.stop()
    pw = st.session_state.prom_wl
    if len(pw) < MIN_DAYS * STEPS_PER_DAY:
        st.warning(f"Prometheus has only {len(pw) / STEPS_PER_DAY:.1f} days of data. The AI needs at least "
                   f"{MIN_DAYS} days of history to learn daily and weekly patterns.")
        st.stop()
    pw_ist = pw.assign(time=pd.to_datetime(pw["time"]) + pd.Timedelta(hours=5, minutes=30))  # Prometheus = UTC

    with st.expander("📡 What Prometheus sent us: easy view (last 2 days, Indian time)", expanded=True):
        st.markdown("These are the **same numbers you see on the Prometheus page**, drawn simply. Each wave is one "
                    "day: quiet at night, busy in the evening. The AI learns from all of it.")
        last = pw_ist[pw_ist["time"] >= pw_ist["time"].max() - pd.Timedelta(days=2)]
        easy = [("cpu", "⚙️ CPUs used by the website", "CPUs", "#3B82F6",
                 'sum(rate(container_cpu_usage_seconds_total{pod=~"web-.*"}[5m]))'),
                ("requests", "👥 Visitors per second", "visitors / sec", "#10B981",
                 'sum(rate(http_requests_total{pod=~"web-.*"}[5m]))'),
                ("memory", "🧠 Memory used", "GB", "#EC4899",
                 'sum(container_memory_working_set_bytes{pod=~"web-.*"}) / 1073741824')]
        for col, (key, title, unit, colr, query) in zip(st.columns(3), easy):
            if key not in last:
                col.info(f"{title}: not reported by this app")
                continue
            fig = go.Figure(go.Scatter(x=last["time"], y=last[key], fill="tozeroy", line=dict(color=colr, width=2),
                                       hovertemplate="%{x|%a %d %b, %I:%M %p}<br>%{y:.1f} " + unit + "<extra></extra>"))
            fig.update_layout(title=title, height=250, margin=dict(t=40, b=10, l=10, r=10), yaxis_title=unit,
                              xaxis=dict(tickformat="%I %p\n%a %d"), plot_bgcolor="rgba(0,0,0,0)",
                              paper_bgcolor="rgba(0,0,0,0)", showlegend=False)
            if dark:
                fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                                  plot_bgcolor="rgba(0,0,0,0)", font_color="#E5E7EB")
            col.plotly_chart(fig, width="stretch", theme=None if dark else "streamlit")
            col.caption(f"Now: **{last[key].iloc[-1]:.1f} {unit}** · peak: **{last[key].max():.1f}**  \n"
                        f"PromQL: `{query}`")
        _sel = p_sel or 'pod=~".*"'
        _panels = [(f'label_replace(sum(rate(container_cpu_usage_seconds_total{{{_sel}}}[5m])), "graph", '
                    f'"1. Total CPUs used by the website", "", "")', "lines"),
                   (f'sum by (pod) (rate(container_cpu_usage_seconds_total{{{_sel}}}[5m]))', "stacked"),
                   (f'label_replace(sum(rate(http_requests_total{{{_sel}}}[5m])), "graph", '
                    f'"3. Visitors (requests) per second", "", "")', "lines"),
                   (f'label_replace(sum(container_memory_working_set_bytes{{{_sel}}}) / 1073741824, "graph", '
                    f'"4. Memory used (GB)", "", "")', "lines")]
        _q = []
        for _i, (_e, _m) in enumerate(_panels):
            _q += [(f"g{_i}.expr", _e), (f"g{_i}.tab", "graph"), (f"g{_i}.range_input", "2d"),
                   (f"g{_i}.display_mode", _m), (f"g{_i}.show_tree", "0")]
        st.link_button("📊 Open the same data in Prometheus (4 clear graphs)",
                       p_url.rstrip("/") + "/query?" + urlencode(_q))
        st.caption("Tip: Prometheus shows UTC time. Click ⚙️ (top right) → tick **Use local time** to see Indian time.")

    pw = pw_ist
    wl_p = to_workload(pw, True)
    scenario_label = data_name = st.session_state.prom_name
    data_key = "prom-" + hashlib.md5(pd.util.hash_pandas_object(pw).values.tobytes()).hexdigest()
    R = train(data_key, lambda: wl_p)

C, runs, S = R["cfg"], R["runs"], R["summary"]
split, n, times = R["split"], R["n"], R["wl"]["time"]
tt = times.iloc[split:n].reset_index(drop=True)
days_lbl = list(dict.fromkeys(tt.dt.strftime("%a %d %b")))
default_day = days_lbl[min(3, len(days_lbl) - 1)]
H, N = runs[HYBRID], runs[REACTIVE]
cost = S["Monthly cost ($)"] * INR_PER_USD    # engine works in USD; everything is shown in Rs
breach = S["SLA breaches (%)"]
ae = R["anomaly_eval"]
found = int((ae["Detected"] == "Yes").sum()) if len(ae) else 0


def chart(fig, where=st, **kw):
    """Plotly chart that follows the dashboard's light/dark switch."""
    if dark:
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    where.plotly_chart(fig, width="stretch", theme=None if dark else "streamlit", **kw)


def stat(col, value, label, color):
    col.markdown(f'<div class="stat" style="background:{color}"><div class="v">{value}</div>'
                 f'<div class="l">{label}</div></div>', unsafe_allow_html=True)


def note(text):
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


def day_mask(day):
    return (tt.dt.strftime("%a %d %b") == day).to_numpy()


def usd_to_inr_text(text):
    """Engine explanations quote $ amounts; show them in Rs."""
    return re.sub(r"\$(\d+(?:\.\d+)?)", lambda m: inr(float(m.group(1)) * INR_PER_USD, 2), text)


def when(t):
    return times.iloc[int(t)].strftime("%a %d %b, %I:%M %p")


# ---------------------------------------------------------------------------
# Shared numbers for the new pages and the PDF report
# ---------------------------------------------------------------------------
NEXT_STEP = {
    "Traffic spike": "Tip: if this was not a planned sale, check for bots or a DDoS attack.",
    "Traffic drop": "Tip: check the load balancer, DNS and upstream services. Fewer visitors often means "
                    "something in front of the site is broken.",
    "Memory spike": "Tip: looks like a memory leak. Restart the pod or roll back the latest deployment.",
    "Abnormal CPU": "Tip: look for a stuck or runaway process (or unwanted crypto-mining).",
}


def alert_table():
    """Every alert with what the AI did about it and how the site coped."""
    A = R["anomalies"]
    out = []
    for _, e in A.iterrows():
        s, f = int(e["start_t"]), int(e["end_t"])
        win_h = H[(H["t"] >= s) & (H["t"] <= f)]
        win_n = N[(N["t"] >= s) & (N["t"] <= f)]
        before = H.loc[H["t"] == s - 1, "pods"]
        p0 = int(before.iloc[0]) if len(before) else int(win_h["pods"].iloc[0])
        p_hi, p_lo = int(win_h["pods"].max()), int(win_h["pods"].min())
        slow_ai, slow_n = 5 * int(win_h["sla_breach"].sum()), 5 * int(win_n["sla_breach"].sum())
        if p_hi > p0:
            act = f"Added {p_hi - p0} server{'s' if p_hi - p0 > 1 else ''} ({p0} to {p_hi})."
        elif p_lo < p0:
            act = f"Released {p0 - p_lo} idle server{'s' if p0 - p_lo > 1 else ''} ({p0} to {p_lo}) to save money."
        else:
            act = f"Kept {p0} servers; the spare capacity was enough."
        act += (f" Site slow for {slow_ai} min (normal autoscaling: {slow_n} min)." if slow_ai or slow_n
                else " The site stayed fast.")
        out.append({"t": s, "When": when(s), "Problem": e["type"], "Severity": e["severity"],
                    "Lasted (min)": int(e["duration_min"]), "AI action": act,
                    "Next step": NEXT_STEP.get(e["type"], "Tip: have an engineer take a look.")})
    return pd.DataFrame(out)


ALERTS = alert_table()
st.session_state.setdefault("region", list(REGIONS)[0])
st.session_state.setdefault("spot_base", 20)
for _c, _info in CLOUDS.items():
    st.session_state.setdefault(f"od_{_c}", _info["on_demand"])
    st.session_state.setdefault(f"sp_{_c}", _info["spot"])


def cloud_prices():
    return {c: dict(info, on_demand=float(st.session_state[f"od_{c}"]), spot=float(st.session_state[f"sp_{c}"]))
            for c, info in CLOUDS.items()}


def cloud_df():
    return cloud_costs(runs, ORDER, NAME, R["days"], cloud_prices(), st.session_state.spot_base, ai_key=HYBRID)


def carbon_df(region=None):
    return carbon_table(runs, ORDER, NAME, R["days"], C["pod_cpu"], C["pod_mem"],
                        REGIONS[region or st.session_state.region])


@st.cache_data(show_spinner=False, max_entries=20)
def report_pdf(key, settings, _name, _cloud, _carbon, _alerts):
    return build_pdf("Cloud Resource Allocation using AI - Results Report", _name, result_store()[key], ORDER,
                     NAME, _cloud, _carbon, settings[0], _alerts, rate=INR_PER_USD,
                     money=lambda v: "Rs " + inr(v)[1:], cloud_note=f"Approximate list prices for a 2 vCPU / 4 GB "
                     f"Linux VM in Indian regions (Rs {INR_PER_USD} = $1); real bills vary with discounts.")


_settings = (st.session_state.region, st.session_state.spot_base,
             tuple(st.session_state[f"{k}_{c}"] for c in CLOUDS for k in ("od", "sp")))
try:
    report_slot.download_button("📄 PDF report", report_pdf(data_key, _settings, data_name, cloud_df(),
                                                           carbon_df(), ALERTS),
                                f"AI_cloud_report_India_{time.strftime('%Y%m%d')}.pdf", "application/pdf",
                                type="primary", width="stretch")
except ImportError:
    report_slot.caption("Install `reportlab` for the PDF report.")


PAGES = ["🏠 Start here", "🔮 1. Predict", "⚖️ 2. Scale (live)", "🧠 3. Explain", "🚨 4. Alerts",
         "💰 5. Money saved", "☁️ 6. Best cloud", "🌱 7. Green AI", "🧪 8. Try it yourself", "🏗️ 9. Real-world setup"]
if st.session_state.get("nav") not in PAGES:
    st.session_state.nav = PAGES[0]
st.session_state.last_page = st.session_state.nav


def go_to(i):
    st.session_state.nav = st.session_state.last_page = PAGES[i]


with nav_slot.container(key="nav_box"):
    st.radio("Pages", PAGES, key="nav", label_visibility="collapsed")
page = st.session_state.nav

# ---- key numbers, visible on every page -----------------------------------------
_co2 = carbon_df()["CO2 (kg / month)"]
_saved = cost[REACTIVE] - cost[HYBRID]
_faster = breach[HYBRID] <= breach[REACTIVE]
st.markdown(f"""<div class="kpis">
  <div class="kpi"><div class="k">💰 Our AI's monthly bill</div><div class="v">{inr(cost[HYBRID])}</div>
    <div class="d">fixed servers: {inr(cost[STATIC])}</div></div>
  <div class="kpi"><div class="k">📉 Saved vs normal autoscaling</div>
    <div class="v" style="color:{GOOD if _saved >= 0 else BAD}">{inr(abs(_saved))}/mo</div>
    <div class="d">{abs(100 * _saved / cost[REACTIVE]):.0f}% {'cheaper' if _saved >= 0 else 'more expensive'} · {inr(abs(12 * _saved))} a year</div></div>
  <div class="kpi"><div class="k">⚡ Website slow</div>
    <div class="v" style="color:{GOOD if _faster else '#F59E0B'}">{breach[HYBRID]:.1f}% of time</div>
    <div class="d">normal autoscaling: {breach[REACTIVE]:.1f}%</div></div>
  <div class="kpi"><div class="k">🌱 CO₂ avoided vs fixed servers</div>
    <div class="v" style="color:{GOOD}">{12 * (_co2[STATIC] - _co2[HYBRID]):,.0f} kg/yr</div>
    <div class="d">{st.session_state.region}</div></div>
</div>
<div style="font-size:.85rem;opacity:.7;margin:-8px 0 12px 2px">📊 Data: <b>{data_name}</b> · results on
{R['days']:.0f} days the AI never saw during training</div>""", unsafe_allow_html=True)


def page_buttons(i):
    st.write("")
    st.divider()
    with st.container(key="nav_bottom"):
        b, _, f = st.columns([2, 3, 2])
        if i > 0:
            b.button(f"← {PAGES[i - 1]}", on_click=go_to, args=(i - 1,), width="stretch")
        if i < len(PAGES) - 1:
            f.button(f"Next: {PAGES[i + 1]} →", on_click=go_to, args=(i + 1,), type="primary", width="stretch")

# ===========================================================================
# START HERE
# ===========================================================================
if page == PAGES[0]:
    st.subheader("The problem in one picture 🍽️")
    l, m, r = st.columns(3)
    least_slow = min(breach)
    fixed_line = ("✅ Rarely slow" if breach[STATIC] <= least_slow + 0.5
                  else "⚠️ Still slow when traffic beats last month's peak")
    hpa_line = ("❌ <b>Customers wait during every rush</b>" if breach[REACTIVE] > breach[HYBRID]
                else "✅ <b>Copes well with calm, smooth traffic</b>")
    ai_cost_line = ("✅ Cheapest overall" if cost[HYBRID] <= cost.min() + 1
                    else "✅ Much cheaper than fixed servers")
    ai_slow_line = (f"✅ <b>{100 * (1 - breach[HYBRID] / breach[REACTIVE]):.0f}% fewer slow moments</b>"
                    if breach[REACTIVE] > 0 and breach[HYBRID] < breach[REACTIVE]
                    else "⚠️ <b>Slightly more slow moments on calm traffic</b>")
    l.markdown(f"""<div class="card"><h4>🧱 Fixed servers</h4>
    Like a restaurant that keeps <b>20 waiters every day</b>, even when only 3 tables are full.<br><br>
    {fixed_line}<br>❌ <b>Wastes a lot of money</b></div>""", unsafe_allow_html=True)
    m.markdown(f"""<div class="card"><h4>🐢 Normal autoscaling</h4>
    Calls extra waiters <b>only after the queue is already long</b>. They take 10 minutes to arrive.<br><br>
    ✅ Cheaper than fixed<br>{hpa_line}</div>""", unsafe_allow_html=True)
    r.markdown(f"""<div class="card" style="border:2px solid #10B981"><h4>🚀 Our AI</h4>
    Looks at past patterns, <b>predicts the rush</b> and calls waiters <b>before</b> it starts.<br><br>
    {ai_cost_line}<br>{ai_slow_line}</div>""", unsafe_allow_html=True)

    st.write("")
    st.subheader(f"Results: {data_name}")
    st.caption(f"Measured on {R['days']:.0f} days of data the AI had never seen.")
    c = st.columns(4)
    stat(c[0], f"{100 * (1 - cost[HYBRID] / cost[STATIC]):.0f}%", "cheaper than fixed servers",
         "linear-gradient(135deg,#10B981,#059669)")
    stat(c[1], f"{100 * (1 - cost[HYBRID] / cost[REACTIVE]):.0f}%", "cheaper than normal autoscaling",
         "linear-gradient(135deg,#3B82F6,#2563EB)")
    if breach[HYBRID] <= breach[REACTIVE]:
        stat(c[2], f"{100 * (1 - breach[HYBRID] / breach[REACTIVE]):.0f}%" if breach[REACTIVE] > 0 else "-",
             "fewer slow moments than normal autoscaling", "linear-gradient(135deg,#8B5CF6,#6D28D9)")
    else:
        stat(c[2], f"{breach[HYBRID]:.1f}%", f"of the time slow (normal autoscaling: {breach[REACTIVE]:.1f}%). "
             "On calm traffic the AI trades a little speed for a lower bill", "linear-gradient(135deg,#8B5CF6,#6D28D9)")
    stat(c[3], f"{found} / {len(ae)}" if len(ae) else f"{len(R['anomalies'])}",
         "hidden problems caught" if len(ae) else "unusual events spotted",
         "linear-gradient(135deg,#F59E0B,#D97706)")

    st.write("")
    st.subheader("How the AI works, in 4 steps")
    c = st.columns([4, 1, 4, 1, 4, 1, 4])
    for col, (i, t, d) in zip(c[::2], [
        ("👀", "Watch", "Reads CPU, memory and number of visitors every 5 minutes"),
        ("🔮", "Predict", f"Guesses how busy the site will be in the next {R['horizon'] * STEP_MIN} minutes"),
        ("🧠", "Decide", "A learning agent picks how much spare capacity is worth paying for"),
        ("⚙️", "Act & explain", "Adds or removes servers and writes down why"),
    ]):
        col.markdown(f'<div class="step"><div class="i">{i}</div><div class="t">{t}</div>'
                     f'<div class="d">{d}</div></div>', unsafe_allow_html=True)
    for col in c[1::2]:
        col.markdown('<div class="arrow">➜</div>', unsafe_allow_html=True)
    st.write("")
    st.info("👉 Click **Next** at the bottom, or a page in the left menu, to go through steps **1 → 9** in order.")
    page_buttons(0)

# ===========================================================================
# 1. PREDICT
# ===========================================================================
if page == PAGES[1]:
    note(f"🔮 <b>Step 1: predict the future.</b> The AI looks at the recent past, the same time yesterday and the "
         f"same time last week, then guesses how busy the website will be in the <b>next {R['horizon'] * STEP_MIN} "
         f"minutes</b>. That's how long a new server needs to start, so the guess has to come early.")
    what = st.radio("What to predict", ["👥 Visitors", "⚙️ CPU", "🧠 Memory"], horizontal=True)
    mkey = {"👥 Visitors": "requests", "⚙️ CPU": "cpu", "🧠 Memory": "memory"}[what]
    unit = {"requests": "visitors / sec", "cpu": "CPUs needed", "memory": "GB of memory"}[mkey]
    F = R["forecasts"][mkey]
    m = F["metrics"]
    c = st.columns(3)
    stat(c[0], f"{max(0, 100 - m['MAPE (%)']):.0f}%", "accuracy of the AI's guess",
         "linear-gradient(135deg,#3B82F6,#2563EB)")
    stat(c[1], f"{m['Coverage (%)']:.0f} / 100", "rush moments covered by the AI's safe estimate",
         "linear-gradient(135deg,#10B981,#059669)")
    stat(c[2], f"{R['horizon'] * STEP_MIN} min", "advance warning: enough time for a new server to start",
         "linear-gradient(135deg,#8B5CF6,#6D28D9)")
    st.write("")
    day = st.select_slider("Day to show", days_lbl, value=default_day, key=f"pred_day_{scenario_label}")
    h = R["horizon"]
    idx = np.arange(split, n - h)
    idx = idx[(times.iloc[idx].dt.strftime("%a %d %b") == day).to_numpy()]
    fig = go.Figure()
    fig.add_scatter(x=times.iloc[idx], y=F["upper"][idx], line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=times.iloc[idx], y=F["median"][idx], fill="tonexty", fillcolor="rgba(59,130,246,0.18)",
                    line=dict(color="#3B82F6", width=2.5), name="🔮 AI's prediction (made in advance)")
    fig.add_scatter(x=times.iloc[idx], y=F["actual"][idx], line=dict(color=INK, width=1.6),
                    name="✔️ What really happened")
    fig.update_layout(height=430, yaxis_title=unit, **PLOT)
    chart(fig)
    st.markdown('<div class="read">📖 <b>How to read:</b> grey line = what really happened · blue line = what the AI '
                'predicted beforehand · light-blue band = the AI\'s safety margin. The closer the lines, '
                'the better.</div>', unsafe_allow_html=True)
    page_buttons(1)

# ===========================================================================
# 2. SCALE
# ===========================================================================
if page == PAGES[2]:
    note("⚖️ <b>Step 2: add or remove servers.</b> The grey area is the work the website needs. Each line is "
         "how much capacity one method provided. If a line drops <b>below</b> the grey area, there weren't "
         "enough servers and the website was <b>slow</b> (marked ✖).")
    def bad(df, dm):
        return int(df["sla_breach"][dm].sum()) + int((df["cpu"][dm] > df["capacity"][dm]).sum())
    gap = {dl: bad(N, day_mask(dl)) - bad(H, day_mask(dl)) for dl in days_lbl}
    best_day = max(gap, key=gap.get)
    day = st.select_slider("Day to show", days_lbl, value=best_day, key=f"scale_day_{scenario_label}")
    st.caption(f"Starts on **{best_day}**, the day with the biggest difference. Slide to see any other day.")
    mk = day_mask(day)
    fig = go.Figure()
    fig.add_scatter(x=tt[mk], y=H["cpu"][mk], fill="tozeroy", fillcolor="rgba(107,114,128,.25)",
                    line=dict(color=INK, width=1), name="Work needed")
    for p in (REACTIVE, HYBRID):
        d = runs[p]
        fig.add_scatter(x=tt[mk], y=d["capacity"][mk], name=f"{ICON[p]} {NAME[p]}",
                        line=dict(color=COLORS[p], width=3, shape="hv"))
        miss = mk & d["sla_breach"].to_numpy()
        if miss.any():
            fig.add_scatter(x=tt[miss], y=d["cpu"][miss], mode="markers", name=f"✖ {NAME[p]}: website slow",
                            marker=dict(color=COLORS[p], size=10, symbol="x", line=dict(width=1.5, color=BAD)))
    fig.update_layout(height=430, yaxis_title="CPUs", **PLOT)
    chart(fig)

    c = st.columns(2)
    for col, p in zip(c, (REACTIVE, HYBRID)):
        d = runs[p][mk]
        slow = int(d["sla_breach"].sum())
        col.markdown(f"""<div class="card" style="border-top:6px solid {COLORS[p]}">
          <h4>{ICON[p]} {NAME[p]}, on {day}</h4>
          <div class="big">🖥️ Average servers running: <b>{d['pods'].mean():.1f}</b><br>
          💰 Cost for the day: <b>{inr(d['cost'].sum() * INR_PER_USD)}</b><br>
          {'🔴' if slow else '🟢'} Slow moments: <b>{slow}</b> × 5 min</div></div>""", unsafe_allow_html=True)

    st.divider()
    st.subheader("🎬 Live control room: 3 methods, same traffic")
    idx_day = np.where(mk)[0]
    st.markdown(f"Replays **{day}**, 5 minutes per frame. Each box is one server:  \n"
                "🟩 busy, doing work · ⬜ idle, **wasting money** · 🟥 missing, **website slow** · "
                "🟨 starting up (paid for, but can't help yet)")
    note("👀 <b>Watch for:</b> 🧱 fixed servers stay huge all day (lots of ⬜ idle = wasted money). "
         "🐢 normal autoscaling only adds servers after the rush starts (🟥 missing = slow site). "
         "🚀 our AI starts servers (🟨) <b>before</b> the rush, so it has fewer 🟥 and fewer ⬜.")
    pc1, pc2 = st.columns([1, 2])
    go_btn = pc1.button("▶️ Play the day", type="primary", width="stretch")
    speed = pc2.select_slider("Speed", ["🐢 Slow", "🚶 Normal", "🚀 Fast"], value="🚶 Normal",
                              label_visibility="collapsed")
    players = [STATIC, REACTIVE, HYBRID]
    holders = [col.empty() for col in st.columns(3)]
    score_ph = st.empty()
    chart_ph = st.empty()
    ymax = 1.12 * max(max(runs[p]["capacity"].iloc[idx_day].max() for p in players), H["cpu"].iloc[idx_day].max())

    def panel(df, p):
        row = df.iloc[-1]
        run_n, st_n = int(row["pods_running"]), int(row["pods_starting"])
        need = int(np.ceil(row["cpu"] / C["pod_cpu"]))
        busy, idle, missing = min(run_n, need), max(0, run_n - need), max(0, need - run_n)
        load = row["cpu"] / max(row["capacity"], 1)
        colr = BAD if load > 1 else ("#F59E0B" if load > C["max_util"] else GOOD)
        mood = "😫 Overloaded, website slow" if load > 1 else ("😐 Busy" if load > C["max_util"] else "😊 Running smoothly")
        boxes = ('<div class="vm run"></div>' * busy + '<div class="vm idle"></div>' * idle
                 + '<div class="vm miss"></div>' * missing + '<div class="vm boot"></div>' * st_n)
        return f"""<div class="card" style="border-top:6px solid {COLORS[p]}">
          <b style="font-size:1.1rem">{ICON[p]} {NAME[p]}</b>
          <span style="float:right;opacity:.75">{run_n} running · {st_n} starting</span>
          <div class="vmgrid" style="margin:10px 0">{boxes}</div>
          <div style="font-size:.9rem;opacity:.85">🟩 {busy} busy · ⬜ {idle} idle · 🟥 {missing} missing</div>
          <div style="font-size:.95rem">Load {100 * load:.0f}% · {mood}</div>
          <div style="background:rgba(128,128,128,.2);border-radius:6px;height:12px;margin-top:4px">
            <div style="width:{min(100, 100 * load):.0f}%;background:{colr};height:12px;border-radius:6px"></div></div>
          <div style="display:flex;justify-content:space-between;margin-top:10px">
            <span>💰 <b>{inr(df['cost'].sum() * INR_PER_USD)}</b> spent</span>
            <span>🔴 <b>{int(df['sla_breach'].sum())}</b> slow moments</span></div></div>"""

    def draw(k):
        sl = idx_day[: k + 1]
        for hd, p in zip(holders, players):
            hd.markdown(panel(runs[p].iloc[sl], p), unsafe_allow_html=True)
        n_df, a_df = N.iloc[sl], H.iloc[sl]
        saved = (n_df["cost"].sum() - a_df["cost"].sum()) * INR_PER_USD
        fewer = int(n_df["sla_breach"].sum()) - int(a_df["sla_breach"].sum())
        idle_n = (n_df["pods_running"] - np.ceil(n_df["cpu"] / C["pod_cpu"])).clip(lower=0).sum()
        idle_a = (a_df["pods_running"] - np.ceil(a_df["cpu"] / C["pod_cpu"])).clip(lower=0).sum()
        score_ph.markdown(f"""<div class="card" style="border:2px solid {GOOD};text-align:center;margin:6px 0">
          <span style="font-size:1.15rem">🏆 <b>Our AI vs normal autoscaling, so far today:</b>&nbsp;
          💰 <b>{inr(abs(saved))}</b> {'cheaper' if saved >= 0 else 'more expensive'} &nbsp;·&nbsp;
          🔴 <b>{abs(fewer)}</b> {'fewer' if fewer >= 0 else 'more'} slow moments &nbsp;·&nbsp;
          ⬜ <b>{(idle_n - idle_a) * STEP_MIN / 60:,.0f}</b> fewer idle server-hours</span></div>""",
                          unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_scatter(x=tt[sl], y=H["cpu"].iloc[sl], name="Work needed", fill="tozeroy",
                        fillcolor="rgba(107,114,128,.25)", line=dict(color=INK, width=1))
        for p in players:
            d = runs[p].iloc[sl]
            fig.add_scatter(x=tt[sl], y=d["capacity"], name=f"{ICON[p]} {NAME[p]}",
                            line=dict(color=COLORS[p], width=3, shape="hv"))
            slow = d["sla_breach"].to_numpy()
            if slow.any():
                fig.add_scatter(x=tt[sl][slow], y=d["cpu"][slow], mode="markers", name=f"✖ {NAME[p]}: slow",
                                marker=dict(color=COLORS[p], size=10, symbol="x", line=dict(width=1.5, color=BAD)))
        fig.update_layout(height=300, title=f"{tt[sl[-1]]:%a %d %b  %I:%M %p}", yaxis_title="CPUs",
                          xaxis_range=[tt[idx_day[0]], tt[idx_day[-1]]], yaxis_range=[0, ymax], **PLOT)
        chart(fig, where=chart_ph, key=f"live_{k}_{time.time()}")

    if go_btn:
        step, pause = {"🐢 Slow": (1, 0.12), "🚶 Normal": (2, 0.03), "🚀 Fast": (4, 0.0)}[speed]
        for k in range(0, len(idx_day), step):
            draw(k)
            time.sleep(pause)
    draw(len(idx_day) - 1)
    page_buttons(2)

# ===========================================================================
# 3. EXPLAIN
# ===========================================================================
if page == PAGES[3]:
    note("🧠 <b>Step 3: explain every decision.</b> Most AI systems are a black box. This one writes down "
         "<b>why</b> it added or removed servers, so an engineer can check it and trust it.")
    ev = R["decisions"].copy()
    ev["size"] = (ev["to"] - ev["from"]).abs()
    kind = st.radio("Show", ["Biggest decisions", "⬆️ Adding servers", "⬇️ Removing servers"], horizontal=True)
    if kind == "⬆️ Adding servers":
        ev = ev[ev["action"] == "Scale Up"]
    elif kind == "⬇️ Removing servers":
        ev = ev[ev["action"] == "Scale Down"]
    top = ev.sort_values("size", ascending=False).head(6)
    cap_per_pod = C["pod_cpu"]
    cols = st.columns(2)
    for i, (_, d) in enumerate(top.iterrows()):
        up = d["action"] == "Scale Up"
        col = GOOD if up else "#3B82F6"
        diff = abs(int(d["to"]) - int(d["from"]))
        need = d["pred_cpu"]
        have = d["from"] * cap_per_pod
        if up:
            why = [f"🔮 It predicted the website would need <b>{need:.0f} CPUs</b> in the next "
                   f"{R['horizon'] * STEP_MIN} min.",
                   f"🖥️ The {int(d['from'])} running servers only have <b>{have:.0f} CPUs</b>. Not enough.",
                   f"✅ So it added <b>{diff}</b> server{'s' if diff > 1 else ''} early, before visitors felt it."]
        else:
            why = [f"🔮 It predicted the work would drop to <b>{need:.0f} CPUs</b>.",
                   f"🖥️ {int(d['from'])} servers ({have:.0f} CPUs) would mostly sit idle.",
                   f"💰 So it removed <b>{diff}</b> server{'s' if diff > 1 else ''} to save "
                   f"<b>{inr(diff * C['price_hr'] * INR_PER_USD, 2)} every hour</b>."]
        why.append(f"🧠 The learning agent chose to keep servers about <b>{100 * d['target']:.0f}% busy</b> "
                   f"in this situation.")
        cols[i % 2].markdown(f"""<div class="card" style="border-left:7px solid {col};margin-bottom:14px">
          <div style="opacity:.7">{when(d['t'])}</div>
          <div style="font-size:1.45rem;font-weight:800;color:{col}">{'⬆️ Added' if up else '⬇️ Removed'} {diff} servers
          <span style="font-size:1rem;opacity:.75">({int(d['from'])} → {int(d['to'])})</span></div>
          <div style="margin-top:8px;line-height:1.75">{'<br>'.join(why)}</div></div>""", unsafe_allow_html=True)
    with st.expander("🔧 Technical details: the AI's raw reasons for these decisions"):
        for _, d in top.iterrows():
            st.markdown(f"**{when(d['t'])}: {d['action']} {d['from']} → {d['to']}**")
            for r in d["reasons"]:
                st.markdown(f"- {usd_to_inr_text(r)}")

    st.divider()
    st.subheader("🔍 What does the AI look at when it predicts?")
    st.markdown("We hide one clue at a time and measure how much worse the prediction gets. "
                "The bigger the bar, the more the AI depends on that clue (*permutation importance*).")
    GROUPS = {
        "Same time yesterday": "📅 Yesterday's pattern", "Yesterday, 15 min later": "📅 Yesterday's pattern",
        "Same time last week": "🗓️ Last week's pattern", "Last week, 15 min later": "🗓️ Last week's pattern",
        "Time of day (sin)": "🕒 Time of day & weekday", "Time of day (cos)": "🕒 Time of day & weekday",
        "Day of week": "🕒 Time of day & weekday", "Trend last 15 min": "📈 Recent trend & volatility",
        "Volatility last 1 h": "📈 Recent trend & volatility",
    }

    @st.cache_data(show_spinner=False, max_entries=20)
    def importance(key, metric):
        F = result_store()[key]["forecasts"][metric]
        return F["model"].feature_importance(result_store()[key]["split"], result_store()[key]["n"])

    imp_metric = st.radio("Prediction to explain", ["⚙️ CPU", "👥 Visitors", "🧠 Memory"], horizontal=True,
                          key="imp_metric")
    with st.spinner("Measuring which clues matter ..."):
        fi = importance(data_key, {"⚙️ CPU": "cpu", "👥 Visitors": "requests", "🧠 Memory": "memory"}[imp_metric])
    fi = fi.assign(group=fi["feature"].map(GROUPS).fillna("⏮️ Last few minutes / hours"),
                   importance=fi["importance"].clip(lower=0))
    grp = fi.groupby("group")["importance"].sum()
    grp = (100 * grp / max(grp.sum(), 1e-9)).sort_values()
    l, r = st.columns([1, 1])
    with l:
        fig = go.Figure(go.Bar(x=grp.values, y=grp.index, orientation="h", marker_color="#8B5CF6",
                               text=[f"{v:.0f}%" for v in grp.values], textposition="outside"))
        fig.update_layout(title="Share of the decision, by type of clue", height=330,
                          xaxis=dict(range=[0, 1.25 * grp.max()], showticklabels=False),
                          margin=dict(t=50, b=10, l=10, r=10),
                          plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        chart(fig)
    with r:
        top_f = fi.sort_values("importance", ascending=False).head(8).iloc[::-1]
        fig = go.Figure(go.Bar(x=top_f["importance"], y=top_f["feature"], orientation="h",
                               marker_color="#3B82F6"))
        fig.update_layout(title="Top 8 single clues", height=330, xaxis=dict(showticklabels=False),
                          margin=dict(t=50, b=10, l=10, r=10),
                          plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        chart(fig)
    st.markdown(f'<div class="read">📖 <b>In plain words:</b> for this data the AI relies most on '
                f'<b>{grp.index[-1]}</b> ({grp.iloc[-1]:.0f}%) and then <b>{grp.index[-2]}</b> '
                f'({grp.iloc[-2]:.0f}%). So it is not a fixed if-else rule: it learned which patterns '
                f'repeat in this traffic.</div>', unsafe_allow_html=True)
    page_buttons(3)

# ===========================================================================
# 4. PROBLEMS
# ===========================================================================
if page == PAGES[4]:
    note("🚨 <b>Step 4: spot problems and act.</b> The AI also learns what <i>normal</i> looks like. When visitors, "
         "CPU or memory behave strangely, it raises an alert, reacts on its own, and tells the engineer what to "
         "check. The coloured stripes on the chart are the problems it found.")
    A = R["anomalies"]
    if len(ae):
        c = st.columns(3)
        stat(c[0], f"{found} / {len(ae)}", "problems we hid in the data on purpose, and the AI found",
             "linear-gradient(135deg,#10B981,#059669)")
        stat(c[1], f"{len(A)}", "alerts raised in total", "linear-gradient(135deg,#F59E0B,#D97706)")
        stat(c[2], f"{int((A['severity'] == 'High').sum())}", "high-severity alerts",
             "linear-gradient(135deg,#EF4444,#DC2626)")
        st.write("")
    sev_col = {"High": BAD, "Medium": "#F97316", "Low": "#EAB308"}
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                        subplot_titles=("👥 Visitors per second", "⚙️ CPU used", "🧠 Memory used (GB)"))
    for i, (y, colr) in enumerate([(R["req"], "#6366F1"), (R["cpu"], INK), (R["mem"], "#EC4899")]):
        fig.add_scatter(x=tt, y=y[split:n], line=dict(color=colr, width=1.2), row=i + 1, col=1, showlegend=False)
    for _, e in A.iterrows():
        for row in (1, 2, 3):
            fig.add_vrect(x0=times.iloc[e["start_t"]] - pd.Timedelta(minutes=10),
                          x1=times.iloc[e["end_t"]] + pd.Timedelta(minutes=10),
                          fillcolor=sev_col[e["severity"]], opacity=0.3, line_width=0, row=row, col=1)
    fig.update_layout(height=520, margin=dict(t=40, b=10, l=10, r=10),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    chart(fig)

    if len(ALERTS):
        st.subheader("🚨 Alert feed")
        fl, fr = st.columns([3, 1])
        sev_pick = fl.multiselect("Severity", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
        fr.download_button("⬇️ Alerts as CSV", ALERTS.drop(columns="t").to_csv(index=False), "alerts.csv",
                           "text/csv", width="stretch")
        rank = {"High": 0, "Medium": 1, "Low": 2}
        show = (ALERTS[ALERTS["Severity"].isin(sev_pick)].assign(r=lambda d: d["Severity"].map(rank))
                .sort_values(["r", "t"]).head(10))
        cols = st.columns(2)
        for i, (_, e) in enumerate(show.iterrows()):
            icon, meaning = PROBLEM_INFO.get(e["Problem"], ("⚠️", "Unusual behaviour."))
            colr = sev_col[e["Severity"]]
            cols[i % 2].markdown(f"""<div class="card" style="margin-bottom:12px;border-left:7px solid {colr}">
              <span style="font-size:1.6rem">{icon}</span> <b style="font-size:1.1rem">{e['Problem']}</b>
              <span class="chip" style="background:{colr};float:right">{e['Severity']}</span>
              <div style="opacity:.7;font-size:.9rem">🕒 {e['When']} · lasted {e['Lasted (min)']} min</div>
              <div style="margin-top:6px">{meaning}</div>
              <div style="margin-top:8px">🤖 <b>What the AI did:</b> {e['AI action']}</div>
              <div style="margin-top:4px">👉 {e['Next step'].replace('Tip: ', '<b>Engineer:</b> ')}</div>
              </div>""", unsafe_allow_html=True)
    page_buttons(4)

# ===========================================================================
# 5. MONEY SAVED
# ===========================================================================
if page == PAGES[5]:
    yearly = 12 * (cost[REACTIVE] - cost[HYBRID])
    note(f"💰 <b>Step 5: the bottom line.</b> Our AI costs <b>{inr(cost[HYBRID])} a month</b>: "
         f"<b>{inr(cost[REACTIVE] - cost[HYBRID])} less</b> than normal autoscaling and "
         f"<b>{inr(cost[STATIC] - cost[HYBRID])} less</b> than fixed servers. Compared with normal "
         f"autoscaling, that's about <b>{inr(yearly)} saved per year</b> for this one website.")
    l, r = st.columns(2)
    labels = [f"{ICON[p]} {NAME[p]}" for p in ORDER]
    with l:
        fig = go.Figure(go.Bar(x=[cost[p] for p in ORDER], y=labels, orientation="h",
                               marker_color=[COLORS[p] for p in ORDER],
                               text=[inr(cost[p]) for p in ORDER], textposition="outside"))
        fig.update_layout(title="Monthly server bill (shorter = cheaper)", height=360,
                          xaxis=dict(range=[0, 1.2 * cost.max()], showticklabels=False),
                          yaxis=dict(autorange="reversed"), margin=dict(t=50, b=10, l=10, r=10),
                          plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        chart(fig)
    with r:
        fig = go.Figure(go.Bar(x=[breach[p] for p in ORDER], y=labels, orientation="h",
                               marker_color=[COLORS[p] for p in ORDER],
                               text=[f"{breach[p]:.1f}% of the time" for p in ORDER], textposition="outside"))
        fig.update_layout(title="How often the website was slow (shorter = better)", height=360,
                          xaxis=dict(range=[0, 1.35 * max(breach.max(), 0.1)], showticklabels=False),
                          yaxis=dict(autorange="reversed"), margin=dict(t=50, b=10, l=10, r=10),
                          plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        chart(fig)
    st.markdown('<div class="read">📖 <b>The trade-off:</b> fixed servers are almost never slow, but they cost the '
                'most because most servers sit idle. Normal autoscaling is cheaper but slow during every rush. '
                'Our AI gets <b>the lowest bill</b> while keeping the site fast most of the time.</div>',
                unsafe_allow_html=True)
    st.write("")
    table = pd.DataFrame({
        "Method": labels,
        "Monthly bill": [inr(cost[p]) for p in ORDER],
        "Website slow": [f"{breach[p]:.1f}% of the time" for p in ORDER],
        "Servers kept busy": [f"{S.loc[p, 'Avg CPU util (%)']:.0f}%" for p in ORDER],
        "Average servers": [f"{S.loc[p, 'Avg pods']:.1f}" for p in ORDER],
    })
    st.table(table.set_index("Method"))
    page_buttons(5)

# ===========================================================================
# 6. BEST CLOUD (multi-cloud + spot)
# ===========================================================================
if page == PAGES[6]:
    note("☁️ <b>Step 6: which cloud is cheapest?</b> The same servers cost different amounts on AWS, Azure and "
         "Google Cloud. We price every method on all three. Then the AI goes one step further: servers needed "
         "<b>all the time</b> stay on normal (on-demand) machines, and servers that only exist <b>during the "
         "predicted rush</b> run on <b>spot</b> machines, which are up to 80% cheaper.")
    with st.expander("⚙️ Prices used (₹ per hour for one 2 CPU / 4 GB server in an Indian region). Change them if you like."):
        pcols = st.columns(len(CLOUDS))
        for col, (c, info) in zip(pcols, CLOUDS.items()):
            col.markdown(f"**{c}** · `{info['vm']}`")
            col.number_input("On-demand ₹/hour", 0.5, 100.0, step=0.1, format="%.1f", key=f"od_{c}")
            col.number_input("Spot ₹/hour", 0.2, 100.0, step=0.1, format="%.1f", key=f"sp_{c}")
        st.slider("Servers kept on on-demand (percentile of the AI's server count)", 0, 60, key="spot_base")
        st.caption(f"Approximate public list prices for Indian regions, converted at ₹{INR_PER_USD} = $1. "
                   "Real bills depend on discounts and reserved-instance deals.")
    CD = cloud_df()
    best = CD.loc[CD["Monthly bill ($)"].idxmin()]
    worst = CD[CD["Method"] == NAME[STATIC]]["Monthly bill ($)"].max()
    ai_rows = CD[CD["Method"] == NAME[HYBRID]].set_index("Cloud")["Monthly bill ($)"]
    spot_rows = CD[CD["Method"] == NAME[HYBRID] + " + spot"].set_index("Cloud")["Monthly bill ($)"]
    c = st.columns(3)
    stat(c[0], f"{best['Cloud']}", f"cheapest cloud for this website ({best['Method']})",
         "linear-gradient(135deg,#10B981,#059669)")
    stat(c[1], inr(best['Monthly bill ($)']), f"per month, vs {inr(worst)} for fixed servers on the most "
         f"expensive cloud", "linear-gradient(135deg,#3B82F6,#2563EB)")
    stat(c[2], f"{100 * (1 - spot_rows[best['Cloud']] / ai_rows[best['Cloud']]):.0f}%",
         f"extra saving from spot machines on {best['Cloud']}", "linear-gradient(135deg,#8B5CF6,#6D28D9)")
    st.write("")
    methods = list(dict.fromkeys(CD["Method"]))
    fig = go.Figure()
    for cl, info in CLOUDS.items():
        sub = CD[CD["Cloud"] == cl].set_index("Method").loc[methods]
        fig.add_bar(name=f"{cl}", x=methods, y=sub["Monthly bill ($)"], marker_color=info["color"],
                    text=[inr(v) for v in sub["Monthly bill ($)"]], textposition="outside")
    fig.update_layout(barmode="group", height=430, yaxis_title="Monthly bill (₹)", title="Monthly bill on each cloud",
                      **PLOT)
    chart(fig)
    od, burst, base = spot_split(H, st.session_state.spot_base)
    st.markdown(f'<div class="read">📖 <b>How the spot plan works:</b> the AI always needs about <b>{base:.0f} '
                f'servers</b>, so those stay on reliable on-demand machines ({100 * od / (od + burst):.0f}% of '
                f'server-hours). The other {100 * burst / (od + burst):.0f}% only run during predicted rushes, '
                f'so they use cheap spot machines. If the cloud takes a spot machine back, the base servers keep '
                f'the site up while the AI starts a replacement.</div>', unsafe_allow_html=True)
    st.write("")
    piv = CD.pivot_table(index="Method", columns="Cloud", values="Monthly bill ($)", sort=False)
    st.table(piv.map(inr))
    page_buttons(6)

# ===========================================================================
# 7. GREEN AI (carbon footprint)
# ===========================================================================
if page == PAGES[7]:
    note("🌱 <b>Step 7: greener cloud.</b> Every running server uses electricity, and idle servers still use "
         "about a quarter of full power. Fewer wasted servers means <b>less CO₂</b>. Here we estimate the carbon "
         "footprint of each method.")
    st.radio("Data-centre location (the electricity mix changes the CO₂)", list(REGIONS), horizontal=True,
             key="region")
    CB = carbon_df()
    co2, kwh = CB["CO2 (kg / month)"], CB["Energy (kWh / month)"]
    saved_static = (co2[STATIC] - co2[HYBRID]) * 12
    saved_hpa = (co2[REACTIVE] - co2[HYBRID]) * 12
    c = st.columns(4)
    stat(c[0], f"{100 * (1 - co2[HYBRID] / co2[STATIC]):.0f}%", "less CO₂ than fixed servers",
         "linear-gradient(135deg,#10B981,#059669)")
    stat(c[1], f"{saved_static:,.0f} kg", "CO₂ avoided per year vs fixed servers",
         "linear-gradient(135deg,#059669,#047857)")
    stat(c[2], f"🌳 {saved_static / TREE_KG_PER_YEAR:,.0f}", "trees' worth of CO₂ absorption per year",
         "linear-gradient(135deg,#84CC16,#4D7C0F)")
    stat(c[3], f"🚗 {saved_static / CAR_KG_PER_KM:,.0f} km", "of car driving avoided per year",
         "linear-gradient(135deg,#0EA5E9,#0369A1)")
    st.write("")
    l, r = st.columns(2)
    labels = [f"{ICON[p]} {NAME[p]}" for p in ORDER]
    with l:
        fig = go.Figure(go.Bar(x=[co2[p] for p in ORDER], y=labels, orientation="h",
                               marker_color=[COLORS[p] for p in ORDER],
                               text=[f"{co2[p]:,.0f} kg" for p in ORDER], textposition="outside"))
        fig.update_layout(title=f"CO₂ per month in {st.session_state.region} (shorter = greener)", height=360,
                          xaxis=dict(range=[0, 1.25 * co2.max()], showticklabels=False),
                          yaxis=dict(autorange="reversed"), margin=dict(t=50, b=10, l=10, r=10),
                          plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        chart(fig)
    with r:
        reg = pd.Series({rg: carbon_df(rg).loc[HYBRID, "CO2 (kg / month)"] for rg in REGIONS})
        fig = go.Figure(go.Bar(x=reg.values, y=reg.index, orientation="h", marker_color="#10B981",
                               text=[f"{v:,.0f} kg" for v in reg.values], textposition="outside"))
        fig.update_layout(title="Same AI, different location: CO₂ per month", height=360,
                          xaxis=dict(range=[0, 1.3 * reg.max()], showticklabels=False),
                          yaxis=dict(autorange="reversed"), margin=dict(t=50, b=10, l=10, r=10),
                          plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        chart(fig)
    st.markdown(f'<div class="read">📖 <b>In plain words:</b> compared with normal autoscaling our AI saves '
                f'<b>{saved_hpa:,.0f} kg CO₂ a year</b>, and compared with fixed servers '
                f'<b>{saved_static:,.0f} kg</b>. That electricity would charge a phone about '
                f'<b>{(kwh[STATIC] - kwh[HYBRID]) * 12 / PHONE_KWH:,.0f} times</b>. Moving the same servers to a '
                f'cleaner-grid region cuts CO₂ even further.</div>', unsafe_allow_html=True)
    st.table(CB.set_index("Method").map(lambda v: f"{v:,.0f}"))
    st.caption("Method: Cloud Carbon Footprint coefficients. Each CPU uses 0.74 W when idle up to 3.5 W when "
               "busy, memory 0.392 W per GB, data-centre overhead (PUE) 1.135, times the region's grid "
               "carbon intensity. These are estimates for comparison.")
    page_buttons(7)

# ===========================================================================
# TRY IT YOURSELF
# ===========================================================================
if page == PAGES[8]:
    note("🧪 <b>Try it yourself.</b> What happens if the website gets more (or fewer) visitors? "
         "The AI re-plans in a safe simulation, without touching any real servers.")
    pct = st.slider("Change in visitors (%)", -50, 200, 30, 10)
    with st.spinner("Simulating ..."):
        W = cached_what_if(data_key, pct)
    (dfn, sn), (dfk, sk) = W["AI plan for new traffic"], W["Keep current plan"]
    dcost = sn["Monthly cost ($)"] * INR_PER_USD - cost[HYBRID]
    fast_ai = sn["p95 response (ms)"] <= C["max_rt"]
    fast_keep = sk["p95 response (ms)"] <= C["max_rt"]
    l, r = st.columns(2)
    l.markdown(f"""<div class="card" style="border-top:7px solid {GOOD}">
      <h4>🚀 With our AI (it re-plans)</h4>
      <div class="big">🖥️ Servers: <b>{S.loc[HYBRID, 'Avg pods']:.0f} → {sn['Avg pods']:.0f}</b> on average<br>
      ⚡ Website: <b>{'fast ✅' if fast_ai else 'slow ❌'}</b>, slow only {sn['SLA breaches (%)']:.1f}% of the time<br>
      💰 Bill: <b>{'+' if dcost >= 0 else '-'}{inr(abs(dcost))} per month</b></div></div>""",
               unsafe_allow_html=True)
    r.markdown(f"""<div class="card" style="border-top:7px solid {BAD}">
      <h4>🙈 If we change nothing</h4>
      <div class="big">🖥️ Servers: same as today<br>
      ⚡ Website: <b>{'fast ✅' if fast_keep else 'slow ❌'}</b>, slow {sk['SLA breaches (%)']:.1f}% of the time<br>
      💰 Bill: about the same, but {'customers suffer' if sk['SLA breaches (%)'] > sn['SLA breaches (%)'] + 1
                                     else 'servers sit idle' if pct < 0 else 'no big difference'}</div></div>""",
               unsafe_allow_html=True)
    st.write("")
    day = st.select_slider("Day to show", days_lbl, value=default_day, key=f"wi_day_{scenario_label}")
    mk = day_mask(day)
    fig = go.Figure()
    fig.add_scatter(x=tt[mk], y=dfn["cpu"][mk], fill="tozeroy", fillcolor="rgba(107,114,128,.25)",
                    line=dict(color=INK, width=1), name=f"Work needed ({pct:+d}% visitors)")
    fig.add_scatter(x=tt[mk], y=dfk["capacity"][mk], name="🙈 Capacity if we change nothing",
                    line=dict(color=BAD, width=2.5, shape="hv", dash="dot"))
    fig.add_scatter(x=tt[mk], y=dfn["capacity"][mk], name="🚀 Capacity with our AI",
                    line=dict(color=GOOD, width=3, shape="hv"))
    fig.update_layout(height=400, yaxis_title="CPUs", **PLOT)
    chart(fig)
    page_buttons(8)

# ===========================================================================
# REAL-WORLD SETUP
# ===========================================================================
if page == PAGES[9]:
    note("🏗️ <b>How this would run in a real company.</b> The traffic is real (Wikipedia) or modelled on real Indian "
         "events, and the cluster is a <b>simulator</b> so the demo is free and works offline. The same AI can also read <b>real metrics</b>: upload a CSV or connect "
         "to <b>Prometheus</b> with the data switch at the top. In production, each box below is a real cloud service.")
    c = st.columns([4, 1, 4, 1, 4, 1, 4, 1, 4])
    for col, (i, t, d) in zip(c[::2], [
        ("👥", "Users", "Visit the website"),
        ("☸️", "Kubernetes (AWS EKS, Mumbai)", "Runs the website on servers (pods)"),
        ("📊", "Prometheus", "Collects CPU, memory and visitors every 5 min"),
        ("🤖", "AI engine", "Predicts, spots problems, decides"),
        ("⚙️", "Autoscaler", "Adds or removes pods"),
    ]):
        col.markdown(f'<div class="step"><div class="i">{i}</div><div class="t">{t}</div>'
                     f'<div class="d">{d}</div></div>', unsafe_allow_html=True)
    for col in c[1::2]:
        col.markdown('<div class="arrow">➜</div>', unsafe_allow_html=True)
    st.caption("🔁 A feedback loop: after each change, the new metrics go back into the AI, so it keeps learning.")
    st.write("")
    st.markdown("""
| In this demo | In a real company |
|---|---|
| Real Hindi Wikipedia traffic, Indian events, or your CSV | Real users through a load balancer |
| Pods of 2 CPU / 4 GB that take 10 min to start | Same: a new node + image pull + app warm-up |
| Simulated Kubernetes cluster | Kubernetes / AWS EKS |
| 📡 Prometheus data source (built in) | Prometheus monitoring the cluster |
| Cost per server in ₹ (editable) | AWS Mumbai / Azure Pune / GCP Mumbai price lists, on-demand + spot |
| Metrics kept in memory | Prometheus + AWS CloudWatch |
| AI engine in Python | Same AI, running as a FastAPI service |
| Simulator adds/removes pods | `kubectl scale`, Kubernetes HPA, AWS Auto Scaling |
| This dashboard | Grafana or a React web app |
""")
    st.subheader("📚 Words used in this project")
    g = st.columns(3)
    for i, (w, m) in enumerate([
        ("Pod / server", "One copy of the website running on a machine. More pods = can handle more visitors."),
        ("Autoscaling", "Automatically adding or removing pods as traffic changes."),
        ("SLA", "The promise to users, e.g. every page loads in under 0.5 s. Breaking it = a 'slow moment'."),
        ("Forecasting", "Predicting future values from past data. Here: Gradient-Boosted Trees (ML)."),
        ("Reinforcement Learning", "The AI learns by trial and error which choice gives the lowest cost + fewest slow moments."),
        ("Anomaly detection", "Spotting behaviour that is far from normal (Robust Covariance model)."),
    ]):
        g[i % 3].markdown(f'<div class="card" style="margin-bottom:12px"><b>{w}</b><br>'
                          f'<span style="opacity:.85">{m}</span></div>', unsafe_allow_html=True)
    page_buttons(9)
