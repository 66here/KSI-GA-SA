"""
Dashboard hasil eksperimen: Hybrid GA-SA-SVM dengan Modified Fitness
untuk seleksi fitur (Breast Cancer Wisconsin & Ionosphere).

Jalankan lokal :  streamlit run app.py
(Butuh .streamlit/config.toml bertema terang agar tampilan sesuai desain.)
"""
import json
import math
from itertools import combinations
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="GA-SA-SVM Dashboard", page_icon="🧬", layout="wide",
                   initial_sidebar_state="expanded")

DATA_DIR = Path(__file__).parent / "data"

METHOD_NAMES = {"M1": "SVM (tanpa seleksi fitur)", "M2": "GA-SVM", "M3": "SA-SVM",
                "M4": "GA-SA-SVM", "M5": "GA-SA-SVM Modified"}
METHOD_LABEL = {"M1": "M1 · SVM", "M2": "M2 · GA-SVM", "M3": "M3 · SA-SVM",
                "M4": "M4 · GA-SA-SVM", "M5": "M5 · GA-SA-SVM Mod."}
METHOD_SHORT = {"M1": "SVM", "M2": "GA-SVM", "M3": "SA-SVM", "M4": "GA-SA-SVM", "M5": "GA-SA-SVM Modified"}
METHOD_COLOR = {"M1": "#94a3b8", "M2": "#5b8def", "M3": "#f59e42", "M4": "#22b8a8", "M5": "#7c4dff"}
LABEL_COLOR = {METHOD_LABEL[m]: c for m, c in METHOD_COLOR.items()}
METRIC_COLOR = {"Akurasi": "#26c6c0", "Presisi": "#6c5ce7", "Recall": "#6fb7ff", "F1-Score": "#f48fd0", "AUC-ROC": "#f59e42"}
GRADS = {"navy": ("#2b3a8f", "#5a6fe0"), "ocean": ("#1f8fd6", "#5ec2f2"), "purple": ("#6a4fe0", "#a77bf5"),
         "sunset": ("#e8664a", "#f4a261"), "mint": ("#12a8a0", "#44cdb8")}
ALL_METHODS = list(METHOD_NAMES.keys())
PARAM_LABEL = {"C": "C (SVM)", "gamma": "γ (SVM)", "pop": "Ukuran populasi", "pc": "Prob. crossover",
               "pm": "Prob. mutasi", "T0": "Suhu awal T₀", "beta": "Faktor pendinginan β",
               "N": "Iterasi per suhu N", "lam": "Bobot λ"}

# ---------------------------------------------------------------------
# Ilustrasi SVG (logo, heliks DNA, ikon KPI)
# ---------------------------------------------------------------------
def dna_svg(w=320, h=260, turns=2.0, gid="dna", rot=28, sw=4, rungs=True, c1="#4fd1c5", c2="#a78bfa"):
    n = 70
    amp = w * 0.30
    p1, p2, rg = [], [], []
    for i in range(n + 1):
        t = i / n
        y = t * h
        s = math.sin(2 * math.pi * turns * t)
        p1.append((w / 2 + amp * s, y))
        p2.append((w / 2 - amp * s, y))
        if rungs and i % 3 == 0:
            rg.append(f'<line x1="{p1[-1][0]:.1f}" y1="{y:.1f}" x2="{p2[-1][0]:.1f}" y2="{y:.1f}" '
                      f'stroke="url(#{gid})" stroke-width="{max(1, sw - 2)}" stroke-opacity=".55" stroke-linecap="round"/>')
    d1 = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in p1)
    d2 = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in p2)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
            f'<defs><linearGradient id="{gid}" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{c1}"/>'
            f'<stop offset="1" stop-color="{c2}"/></linearGradient></defs>'
            f'<g transform="rotate({rot} {w / 2} {h / 2})">{"".join(rg)}'
            f'<path d="{d1}" fill="none" stroke="url(#{gid})" stroke-width="{sw}" stroke-linecap="round"/>'
            f'<path d="{d2}" fill="none" stroke="url(#{gid})" stroke-width="{sw}" stroke-linecap="round" stroke-opacity=".8"/>'
            f'</g></svg>')


ICON_PATHS = {
    "target": '<circle cx="24" cy="26" r="16"/><circle cx="24" cy="26" r="9"/><circle cx="24" cy="26" r="2.5" fill="currentFill"/>'
              '<path d="M24 26 L41 9"/><path d="M33 8 L41 8 L41 16"/>',
    "layers": '<path d="M24 7 L43 17 L24 27 L5 17 Z"/><path d="M5 25 L24 35 L43 25"/><path d="M5 33 L24 43 L43 33"/>',
    "trend": '<path d="M5 37 L17 24 L26 31 L43 11"/><path d="M32 11 L43 11 L43 22"/>',
    "trend_down": '<path d="M5 11 L17 24 L26 17 L43 37"/><path d="M32 37 L43 37 L43 26"/>',
    "bolt": '<path d="M27 4 L9 28 L22 28 L18 44 L39 17 L25 17 Z"/>',
    "roc": '<path d="M6 42 L6 6"/><path d="M6 42 L42 42"/><path d="M6 42 C9 14 22 9 42 8"/>',
}


def icon_svg(kind, c1="#22c1c3", c2="#6c5ce7", size=52):
    gid = f"ic{kind}"
    body = ICON_PATHS[kind].replace("currentFill", f"url(#{gid})")
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 48 48" fill="none" stroke="url(#{gid})" stroke-width="3.4" '
            f'stroke-linecap="round" stroke-linejoin="round"><defs><linearGradient id="{gid}" x1="0" y1="0" x2="1" y2="1">'
            f'<stop offset="0" stop-color="{c1}"/><stop offset="1" stop-color="{c2}"/></linearGradient></defs>{body}</svg>')


WAVE = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 400 300' preserveAspectRatio='none'>"
        "<defs><linearGradient id='a' x1='0' y1='0' x2='1' y2='1'><stop offset='0' stop-color='#7b61ff' stop-opacity='0'/>"
        "<stop offset='1' stop-color='#b388ff' stop-opacity='.7'/></linearGradient></defs>"
        "<path d='M0 300 L0 170 C80 110 160 125 220 92 C300 50 360 42 400 8 L400 300 Z' fill='url(#a)'/>"
        "<path d='M0 300 L0 235 C100 195 200 205 400 118 L400 300 Z' fill='#22d3ee' fill-opacity='.22'/></svg>")
WAVE_URL = "data:image/svg+xml;utf8," + quote(WAVE)

CSS = """
<style>
[data-testid="stAppViewContainer"] {background: #f4f2fc;
    background-image: radial-gradient(circle at 100% 0%, rgba(124,77,255,.10), transparent 32%),
                      radial-gradient(circle at 0% 100%, rgba(34,184,168,.08), transparent 34%);}
[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 1.2rem; max-width: 1450px;}
html, body, [data-testid="stMarkdownContainer"], .stApp {font-family: "Inter","Segoe UI",system-ui,sans-serif;}
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li {color: #2b3158;}

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] > div:first-child {
    background: url("__WAVE__") bottom / 100% 36% no-repeat,
                linear-gradient(185deg, #1b2a6b 0%, #2f2f9a 45%, #5a3cc4 100%);}
section[data-testid="stSidebar"] * {color: #fff;}
section[data-testid="stSidebar"] hr {border-color: rgba(255,255,255,.18);}
.brand {display:flex; align-items:center; gap:10px; margin: 6px 0 14px 0;}
.brand .bt {font-weight: 800; font-size: 1.12rem; line-height: 1.15;}
section[data-testid="stSidebar"] button {justify-content: flex-start; border: none; border-radius: 14px;
    padding: .55rem .9rem; font-weight: 600;}
section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {background: transparent;}
section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover {background: rgba(255,255,255,.12);}
section[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {
    background: linear-gradient(90deg, rgba(255,255,255,.28), rgba(255,255,255,.12)); box-shadow: none;}
section[data-testid="stSidebar"] [data-baseweb="select"] {background: rgba(255,255,255,.18) !important; border-radius: 14px !important;}
section[data-testid="stSidebar"] [data-baseweb="select"] div {background: transparent !important; border-color: transparent !important;}
section[data-testid="stSidebar"] [data-baseweb="select"] * {color: #fff !important; -webkit-text-fill-color: #fff !important;}
section[data-testid="stSidebar"] [data-baseweb="select"] svg {fill: #fff !important;}
section[data-testid="stSidebar"] button > div {justify-content: flex-start !important; width: 100%;}
section[data-testid="stSidebar"] .react-aria-ComboBox [role="group"] {background: rgba(255,255,255,.18) !important;
    border: 1px solid rgba(255,255,255,.32) !important; border-radius: 14px !important;}
section[data-testid="stSidebar"] .react-aria-ComboBox input {color: #fff !important; -webkit-text-fill-color: #fff !important;
    background: transparent !important;}
section[data-testid="stSidebar"] .react-aria-ComboBox button {background: transparent !important;}
section[data-testid="stSidebar"] .react-aria-ComboBox svg {fill: #fff !important;}
section[data-testid="stSidebar"] button p {text-align: left !important;}
.sidelabel {font-weight: 700; font-size: .95rem; margin: 6px 0 4px 2px;}
.sidecap {font-size: .78rem; opacity: .8; margin-top: 8px; line-height: 1.5;}

/* ---------- Hero ---------- */
.hero {position: relative; overflow: hidden; background: linear-gradient(115deg,#1a2870 0%,#2f3fb5 45%,#6b46d8 100%);
       padding: 26px 34px; border-radius: 22px; margin-bottom: 16px; box-shadow: 0 10px 30px rgba(47,63,181,.30);}
.hero .t {color:#fff; font-size: 2.15rem; font-weight: 800; line-height: 1.15; position: relative; z-index: 2;}
.hero .s {color:#e7ebff; font-size: 1.05rem; margin-top: 6px; position: relative; z-index: 2;}
.hero .tags {position: relative; z-index: 2; margin-top: 14px;}
.hero .tag {display:inline-block; background: rgba(255,255,255,.16); color:#fff; border: 1px solid rgba(255,255,255,.18);
            border-radius: 999px; padding: 5px 14px; margin: 0 8px 0 0; font-size: .85rem; font-weight: 600;}
.hero .dna {position: absolute; right: 30px; top: -40px; opacity: .8; z-index: 1;}
.hero .glow {position: absolute; right: -60px; top: -60px; width: 340px; height: 340px; border-radius: 50%;
             background: radial-gradient(circle, rgba(167,139,250,.55), transparent 65%);}

/* ---------- Kartu ---------- */
[class*="st-key-card_"] {background: #fff; border: 1px solid rgba(120,100,200,.10) !important; border-radius: 22px;
    box-shadow: 0 8px 28px rgba(80,60,170,.09); padding: .7rem .9rem 1.5rem .9rem;}
.ct {font-size: 1.12rem; font-weight: 800; color: #1f2a5a; margin: 2px 0 6px 0;}
.csub {font-size: .85rem; color: #6b7194; margin: -2px 0 6px 0;}
.kcard {display:flex; align-items:center; gap: 14px; min-height: 118px; background: #fff; border-radius: 20px; padding: 16px 18px;
        box-shadow: 0 8px 26px rgba(80,60,170,.10); border: 1px solid rgba(120,100,200,.08); height: 100%;}
.kcard .kl {font-size: .9rem; color: #2b3158; font-weight: 600;}
.kcard .kv {font-size: 2.05rem; font-weight: 800; color: #1f2a5a; line-height: 1.15;}
.kcard .ks {font-size: .8rem; color: #6b7194;}
.gk {border-radius: 16px; padding: 14px 16px; height: 100%; color: #fff; box-shadow: 0 6px 18px rgba(60,50,150,.18);}
.gk .l {font-size: .74rem; opacity: .92; text-transform: uppercase; letter-spacing: .05em; color:#fff;}
.gk .v {font-size: 1.75rem; font-weight: 800; line-height: 1.25; color:#fff;}
.gk .s {font-size: .8rem; opacity: .93; color:#fff;}

/* ---------- Tab berbentuk pil ---------- */
[role="tablist"] {gap: 12px !important; padding: 2px 2px 12px 2px !important; background: transparent !important;}
:is(button[role="tab"],[data-testid="stTab"]) {flex: 1 1 0 !important; justify-content: center !important; height: 52px !important;
    background: #fff !important; border-radius: 16px !important; border: 1px solid rgba(120,100,200,.10) !important;
    box-shadow: 0 4px 16px rgba(90,70,170,.09) !important; margin: 0 !important;}
:is(button[role="tab"],[data-testid="stTab"]) p {color: #2b3158 !important; font-weight: 700 !important;}
:is(button[role="tab"],[data-testid="stTab"]):hover {background: #f0edff !important;}
:is(button[role="tab"],[data-testid="stTab"])[aria-selected="true"] {background: linear-gradient(90deg,#2d6cdf,#6a4fe0 60%,#8b5cf6) !important;
    box-shadow: 0 8px 20px rgba(90,70,220,.35) !important; border-color: transparent !important;}
:is(button[role="tab"],[data-testid="stTab"])[aria-selected="true"] p, :is(button[role="tab"],[data-testid="stTab"])[aria-selected="true"] span {color: #fff !important;}
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"], .react-aria-SelectionIndicator {display: none !important;}

/* ---------- Confusion matrix ---------- */
.cmcard {background: linear-gradient(180deg,#fbfaff,#f1eeff); border-radius: 20px; padding: 14px 14px 12px 14px;
         border: 1px solid rgba(120,100,200,.16); height: 100%;}
.cmcard.hl {border: 2px solid #7c4dff; box-shadow: 0 10px 26px rgba(124,77,255,.28);}
.cmh {display:flex; justify-content: space-between; align-items:center;}
.cmh .cmm {font-weight: 800; color: #1f2a5a; font-size: 1.05rem;}
.cmbadge {background: linear-gradient(90deg,#2d6cdf,#8b5cf6); color:#fff; border-radius: 999px; padding: 2px 10px;
          font-size: .78rem; font-weight: 700;}
.cmname {color: #6b7194; font-size: .78rem; margin: 0 0 10px 0;}
.cmgrid {display: grid; grid-template-columns: 54px 1fr 1fr; gap: 8px; align-items: center;}
.cmax {font-size: .66rem; text-align: center; color: #6b7194; font-weight: 700; line-height: 1.1;}
.cmay {font-size: .66rem; color: #6b7194; font-weight: 700; text-align: right; padding-right: 2px; line-height: 1.1;}
.cmt {border-radius: 14px; text-align: center; padding: 10px 2px; min-height: 92px; display: flex; flex-direction: column;
      justify-content: center; box-shadow: 0 4px 10px rgba(60,50,150,.12);}
.cmt .cmv {font-size: 1.85rem; font-weight: 800; line-height: 1.1;}
.cmt .cms {font-size: .66rem; opacity: .92; margin-top: 2px;}
.cmf {margin-top: 10px; font-size: .74rem; color: #6b7194; text-align: center;}

/* ---------- Tabel HTML ---------- */
.tbl {width: 100%; border-collapse: separate; border-spacing: 0; font-size: .84rem;}
.tbl th {background: #e9e7fb; color: #2b3158; padding: 8px 8px; text-align: left; font-weight: 700; white-space: nowrap;}
.tbl th:first-child {border-radius: 12px 0 0 12px;} .tbl th:last-child {border-radius: 0 12px 12px 0;}
.tbl td {padding: 9px 8px; color: #2b3158;}
.tbl tr:nth-child(even) td {background: #f7f6fd;}
.tbl tr.hl td {background: linear-gradient(90deg,#7c4dff,#a259ff); color: #fff; font-weight: 700;}
.tbl tr.hl td:first-child {border-radius: 12px 0 0 12px;} .tbl tr.hl td:last-child {border-radius: 0 12px 12px 0;}

/* ---------- Komponen lain ---------- */
.take {display:flex; gap: 12px; align-items:flex-start; margin: 12px 0; color: #2b3158; font-size: .95rem; line-height: 1.45;}
.take .ic {flex: 0 0 28px; width: 28px; height: 28px; border-radius: 50%; color:#fff; text-align:center; line-height: 28px; font-weight: 800;}
.ic-ok {background: linear-gradient(135deg,#22c58b,#16a085);} .ic-info {background: linear-gradient(135deg,#4f8cff,#6a4fe0);}
.ic-warn {background: linear-gradient(135deg,#f6b73c,#ef7d4a);}
.meaning {background: linear-gradient(135deg,#ebe7ff,#f4f1ff); border-radius: 16px; padding: 14px 16px; margin: 6px 0 10px 0; color:#2b3158; font-size: .9rem;}
.meaning b {color: #1f2a5a;}
.note {border-left: 5px solid #6a4fe0; background: linear-gradient(90deg, rgba(106,79,224,.12), rgba(106,79,224,.02));
       padding: 10px 14px; border-radius: 8px; margin: 8px 0 12px 0; font-size: .93rem; color:#2b3158;}
.warn {border-left-color: #ef9a3a; background: linear-gradient(90deg, rgba(239,154,58,.16), rgba(239,154,58,.03));}
.good {border-left-color: #22b8a8; background: linear-gradient(90deg, rgba(34,184,168,.16), rgba(34,184,168,.03));}
.chip {display:inline-block; padding: 3px 11px; margin: 3px; border-radius: 999px; background: #ece9ff; color:#3b3590; font-size: .82rem;}
.mtag {display:inline-block; padding: 2px 10px; border-radius: 8px; color:#fff; font-weight:700; font-size:.82rem;}
.bit {display:inline-block; width: 32px; height: 32px; line-height: 32px; text-align:center; border-radius: 9px;
      margin: 2px; font-weight: 800; color:#fff; font-family: monospace;}
.step {display:inline-block; width: 28px; height: 28px; line-height: 28px; text-align:center; border-radius: 50%;
       color:#fff; font-weight: 800; margin-right: 8px; background: linear-gradient(135deg,#2d6cdf,#8b5cf6);}
.sec {margin: 1rem 0 .1rem 0;}
.sec span {font-size: 1.35rem; font-weight: 800; background: linear-gradient(90deg,#2d6cdf,#8b5cf6);
    -webkit-background-clip: text; background-clip: text; color: transparent;}
.secsub {color: #6b7194; font-size: .9rem; margin-bottom: .4rem;}
.stDownloadButton button {border-radius: 12px; border: 1px solid #d9d4f5; background: #fff;}
</style>
""".replace("__WAVE__", WAVE_URL)
st.markdown(CSS, unsafe_allow_html=True)


# =====================================================================
# Helper tampilan
# =====================================================================
def show(fig, height=None, key=None):
    """Grafik Plotly dengan gaya seragam (kompatibel lintas versi Streamlit)."""
    if height:
        fig.update_layout(height=height)
    fig.update_layout(margin=dict(l=10, r=10, t=44, b=10), legend_title_text="", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#2b3158"))
    fig.update_xaxes(gridcolor="#ece9f8", zerolinecolor="#ece9f8", linecolor="#d9d5f0", automargin=True)
    fig.update_yaxes(gridcolor="#ece9f8", zerolinecolor="#ece9f8", linecolor="#d9d5f0", automargin=True)
    try:
        fig.update_traces(marker_cornerradius=6, selector=dict(type="bar"))
    except Exception:
        pass
    try:
        st.plotly_chart(fig, theme=None, width="stretch", key=key)
    except TypeError:
        st.plotly_chart(fig, theme=None, use_container_width=True, key=key)


def table(df, **kw):
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)


_card_n = [0]


def card():
    _card_n[0] += 1
    return st.container(border=True, key=f"card_{_card_n[0]}")


def ctitle(text, sub=""):
    st.markdown(f'<div class="ct">{text}</div>' + (f'<div class="csub">{sub}</div>' if sub else ""), unsafe_allow_html=True)


def kpi_icon(col, kind, label, value, sub, c1, c2, vcolor=None):
    vc = f' style="color:{vcolor}"' if vcolor else ""
    col.markdown(f'<div class="kcard"><div>{icon_svg(kind, c1, c2)}</div><div><div class="kl">{label}</div>'
                 f'<div class="kv"{vc}>{value}</div><div class="ks">{sub}</div></div></div>', unsafe_allow_html=True)


def kpi(col, label, value, sub="", grad="navy"):
    c1, c2 = GRADS[grad]
    col.markdown(f'<div class="gk" style="background:linear-gradient(135deg,{c1},{c2})">'
                 f'<div class="l">{label}</div><div class="v">{value}</div><div class="s">{sub}</div></div>',
                 unsafe_allow_html=True)


def section(title, sub=""):
    st.markdown(f'<div class="sec"><span>{title}</span></div>' + (f'<div class="secsub">{sub}</div>' if sub else ""),
                unsafe_allow_html=True)


def note(text, kind=""):
    st.markdown(f'<div class="note {kind}">{text}</div>', unsafe_allow_html=True)


def step(n, text):
    st.markdown(f'<span class="step">{n}</span><b>{text}</b>', unsafe_allow_html=True)


def take(kind, text):
    sym = {"ok": "✓", "info": "i", "warn": "!"}[kind]
    st.markdown(f'<div class="take"><div class="ic ic-{kind}">{sym}</div><div>{text}</div></div>', unsafe_allow_html=True)


def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


def lab(m):
    return METHOD_LABEL[m]


def bits(s, colors=None, ring=None):
    out = []
    for i, ch in enumerate(s):
        bg = colors[i] if colors else ("#22b8a8" if ch == "1" else "#b4bccb")
        ol = "outline:3px solid #ffd166;" if ring is not None and i == ring else ""
        out.append(f'<span class="bit" style="background:{bg};{ol}">{ch}</span>')
    return "".join(out)


def html_table(df, highlight=None):
    head = "".join(f"<th>{c}</th>" for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        cls = ' class="hl"' if highlight is not None and r.iloc[0] == highlight else ""
        rows.append(f"<tr{cls}>" + "".join(f"<td>{v}</td>" for v in r.values) + "</tr>")
    st.markdown(f'<div style="overflow-x:auto"><table class="tbl"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>',
                unsafe_allow_html=True)


def hero(title, subtitle, chips):
    tags = "".join(f'<span class="tag">{c}</span>' for c in chips)
    st.markdown(f'<div class="hero"><div class="glow"></div><div class="dna">{dna_svg(340, 270, 2.0, "hero", 28, 4)}</div>'
                f'<div class="t">{title}</div><div class="s">{subtitle}</div><div class="tags">{tags}</div></div>',
                unsafe_allow_html=True)


@st.cache_data
def load_all():
    d = {n: pd.read_csv(DATA_DIR / f"{n}.csv", dtype={"mask": str}) for n in
         ["summary_table", "final_runs", "pairwise_tests", "parameter_analysis", "convergence"]}
    d["info"] = json.load(open(DATA_DIR / "dataset_info.json"))
    d["best"] = json.load(open(DATA_DIR / "best_params.json"))
    d["config"] = json.load(open(DATA_DIR / "config.json"))
    return d


D = load_all()
SUMM, RUNS, PAIR, PARAM, CONV = (D["summary_table"], D["final_runs"], D["pairwise_tests"],
                                 D["parameter_analysis"], D["convergence"])
INFO, BEST, CFG = D["info"], D["best"], D["config"]
BUDGET, TMIN = CFG["final_evals"], CFG["sa_tmin"]
HAS_AUC = "test_auc_mean" in SUMM.columns
ROC = pd.read_csv(DATA_DIR / "roc_curve_best.csv") if (DATA_DIR / "roc_curve_best.csv").exists() else None
SLUG = lambda s: s.lower().replace(" ", "_")
MAIN_METRICS = [("test_acc", "Akurasi"), ("test_precision", "Presisi"), ("test_recall", "Recall"),
                ("test_f1", "F1-Score")] + ([("test_auc", "AUC-ROC")] if HAS_AUC else [])

# =====================================================================
# Sidebar: logo, navigasi, pilih dataset
# =====================================================================
PAGES = [("Beranda", ":material/home:"), ("Hasil Eksperimen", ":material/bar_chart:"),
         ("Analisis & Interpretasi", ":material/pie_chart:"), ("Parameter", ":material/tune:"),
         ("Tentang Metode", ":material/menu_book:")]
if "page" not in st.session_state:
    st.session_state.page = "Beranda"


def set_page(p):
    st.session_state.page = p


def navbtn(label, icon, page):
    kw = dict(key=f"nav_{page}", icon=icon, type="primary" if st.session_state.page == page else "secondary",
              on_click=set_page, args=(page,))
    try:
        st.button(label, width="stretch", **kw)
    except TypeError:
        st.button(label, use_container_width=True, **kw)


with st.sidebar:
    st.markdown(f'<div class="brand">{dna_svg(40, 52, 1.3, "logo", 20, 4, False)}'
                f'<div class="bt">GA-SA-SVM<br>Dashboard</div></div>', unsafe_allow_html=True)
    for label, ic in PAGES:
        navbtn(label, ic, label)
    st.divider()
    st.markdown('<div class="sidelabel">🗂️ Pilih Dataset</div>', unsafe_allow_html=True)
    ds = st.selectbox("Pilih Dataset", list(INFO.keys()), key="ds_sel", label_visibility="collapsed")
    info = INFO[ds]
    st.markdown(f'<div class="sidecap">{info["n_observations"]} data · {info["n_features"]} fitur<br>'
                f'Latih/uji {info["n_train"]}/{info["n_test"]} · {CFG["n_folds"]}-fold CV<br>'
                f'{CFG["n_seeds"]} seed · anggaran {BUDGET:,} evaluasi</div>', unsafe_allow_html=True)

dsum = SUMM[SUMM.dataset == ds].set_index("method")
druns = RUNS[RUNS.dataset == ds].copy()
druns["label"] = druns["method"].map(lab)
n_total, n_test = info["n_features"], info["n_test"]
rep = druns[druns.is_representative].set_index("method")


# =====================================================================
# Fungsi bantu hasil
# =====================================================================
def cm_html(m, r, cn):
    tn, fp, fn, tp = int(r.tn), int(r.fp), int(r.fn), int(r.tp)
    N, err = tn + fp + fn + tp, fp + fn

    def tile(v, ok, sub):
        if ok:
            bg, col = "linear-gradient(135deg,#4f46e5,#8b5cf6)", "#fff"
        elif v > 0:
            bg, col = "linear-gradient(135deg,#ee5d7a,#f5a05c)", "#fff"
        else:
            bg, col = "#eceef8", "#9aa0bd"
        return f'<div class="cmt" style="background:{bg};color:{col}"><div class="cmv">{v}</div><div class="cms">{sub}</div></div>'

    hl = " hl" if m == "M5" else ""
    return (f'<div class="cmcard{hl}"><div class="cmh"><span class="cmm">{m}</span>'
            f'<span class="cmbadge">acc {r.test_acc * 100:.1f}%</span></div><div class="cmname">{METHOD_SHORT[m]}</div>'
            f'<div class="cmgrid"><div></div><div class="cmax">Prediksi<br>{cn[0]}</div><div class="cmax">Prediksi<br>{cn[1]}</div>'
            f'<div class="cmay">Aktual<br>{cn[0]}</div>{tile(tn, True, "benar")}{tile(fp, False, "salah alarm")}'
            f'<div class="cmay">Aktual<br>{cn[1]}</div>{tile(fn, False, "terlewat")}{tile(tp, True, "benar")}</div>'
            f'<div class="cmf">{err} salah dari {N} data uji</div></div>')


def meaning_text(m):
    r = dsum.loc[m]
    base = dsum.loc["M1"]
    ratio = r.n_sel_mean / n_total
    if m == "M1":
        return (f"Baseline memakai <b>seluruh {n_total} fitur</b> dan mencapai akurasi uji {pct(r.test_acc_mean)}. "
                f"Metode lain dibandingkan terhadap angka ini.")
    d = (r.test_acc_mean - base.test_acc_mean) * 100
    smp = abs(d) / 100 * n_test
    if d >= 0:
        verdict = "tanpa penurunan akurasi dibanding baseline"
    elif smp <= 2.0:
        verdict = f"dengan akurasi sedikit di bawah baseline ({d:+.1f} poin, setara ≈ {smp:.1f} sampel uji)"
    else:
        verdict = f"dengan akurasi lebih rendah dari baseline ({d:+.1f} poin ≈ {smp:.1f} sampel uji)"
    return (f"<b>{METHOD_SHORT[m]}</b> hanya memakai rata-rata <b>{r.n_sel_mean:.1f} dari {n_total} fitur ({ratio * 100:.0f}%)</b>, "
            f"{verdict}. Manfaat utamanya adalah model yang lebih ringkas.")


# =====================================================================
# Halaman: Beranda
# =====================================================================
def tab_hasil_akhir():
    with card():
        ctitle("🏆 Hasil terbaik vs rata-rata seed",
               "Terbaik = run (seed) dengan akurasi CV training tertinggi (dipilih tanpa melihat data uji). Rata-rata = seluruh seed.")
        view = st.radio("Tampilan", ["Hasil terbaik", "Rata-rata seed"], horizontal=True, key="ha_view")
        rows = []
        for m in ALL_METHODS:
            if view == "Hasil terbaik":
                r = rep.loc[m]
                row = {"Metode": METHOD_SHORT[m], "Seed": int(r["seed"])}
                for k, n_ in MAIN_METRICS:
                    row[n_] = f"{r[k]:.4f}"
                row["Fitur"] = int(r["n_sel"])
            else:
                r = dsum.loc[m]
                row = {"Metode": METHOD_SHORT[m], "Run": int(r["n_runs"])}
                for k, n_ in MAIN_METRICS:
                    row[n_] = f"{r[k + '_mean']:.4f} ± {r[k + '_std']:.4f}"
                row["Fitur"] = f"{r['n_sel_mean']:.1f} ± {r['n_sel_std']:.1f}"
            rows.append(row)
        html_table(pd.DataFrame(rows), highlight=METHOD_SHORT["M5"])
        mk = st.selectbox("Bandingkan metrik", [k for k, _ in MAIN_METRICS], format_func=dict(MAIN_METRICS).get, key="ha_metric")
        cmp = pd.DataFrame([{"Metode": METHOD_SHORT[m], "Jenis": j, "Nilai": v} for m in ALL_METHODS
                            for j, v in [("Terbaik", rep.loc[m][mk]), ("Rata-rata seed", dsum.loc[m][mk + "_mean"])]])
        fig = px.bar(cmp, x="Metode", y="Nilai", color="Jenis", barmode="group", color_discrete_sequence=["#7c4dff", "#26c6c0"])
        fig.update_layout(xaxis_title="", yaxis=dict(title="", range=[max(0, cmp["Nilai"].min() - 0.05), 1.0]))
        show(fig, 340, key="ha_cmp")
        st.caption("Hasil terbaik berasal dari satu seed sehingga cenderung optimistis; rata-rata seed lebih mewakili kinerja "
                   "metode secara umum. Laporkan keduanya.")
    with card():
        ctitle("💾 Model tersimpan", "Satu model per metode (run terbaik): StandardScaler + SVM RBF dengan fitur terpilih.")
        pm = st.selectbox("Metode", ALL_METHODS, index=4, format_func=lab, key="ha_model")
        r = rep.loc[pm]
        fname = f"{SLUG(ds)}_{pm}_seed{int(r['seed'])}.joblib"
        st.markdown(f"**{lab(pm)}** · seed {int(r['seed'])} · C = {r['C']:g}, γ = {r['gamma']:g} · "
                    f"{int(r['n_sel'])} dari {n_total} fitur terpilih")
        st.markdown("".join(f'<span class="chip">{f}</span>' for f in str(r["selected_features"]).split("|")),
                    unsafe_allow_html=True)
        mp = DATA_DIR / "models" / fname
        if mp.exists():
            st.download_button("⬇️ Unduh model (.joblib)", data=mp.read_bytes(), file_name=fname,
                               mime="application/octet-stream", key="dl_model")
        else:
            note(f"File <b>{fname}</b> belum ada di <code>data/models/</code>. Salin folder <code>models</code> dari hasil notebook.", "warn")
        st.code('b = joblib.load("' + fname + '")\n'
                'y_pred = b["model"].predict(X_baru[:, b["feature_idx"]])      # X_baru = semua fitur asli, urutan kolom sama\n'
                'skor   = b["model"].decision_function(X_baru[:, b["feature_idx"]])', language="python")


def page_beranda():
    hero("Evaluasi Hybrid GA-SA-SVM", "Seleksi Fitur dengan Modified Fitness untuk Klasifikasi Data",
         ["📈 SVM", "🧬 Genetic Algorithm", "🌡️ Simulated Annealing", "🎯 Seleksi Fitur"])
    base, r5 = dsum.loc["M1"], dsum.loc["M5"]
    best_all = dsum["test_acc_mean"].idxmax()
    diff = r5.test_acc_mean - base.test_acc_mean
    c = st.columns(5 if HAS_AUC else 4)
    if HAS_AUC:
        b_auc = dsum["test_auc_mean"].idxmax()
        kpi_icon(c[4], "roc", "AUC-ROC Terbaik", f"{dsum.loc[b_auc, 'test_auc_mean']:.3f}", lab(b_auc), "#f59e42", "#ef7d4a")
    kpi_icon(c[0], "target", "Akurasi Terbaik", f"{dsum.loc[best_all, 'test_acc_mean'] * 100:.2f}%", lab(best_all), "#22c1c3", "#2d9cdb")
    kpi_icon(c[1], "layers", "Jumlah Fitur (M5)", f"{r5.n_sel_mean:.1f} / {n_total}", f"{r5.n_sel_mean / n_total * 100:.1f}% fitur dipakai", "#4f8cff", "#6a4fe0")
    kpi_icon(c[2], "trend" if diff >= 0 else "trend_down", "Selisih Akurasi M5", f"{diff * 100:+.2f}",
             "poin vs SVM tanpa seleksi (M1)", "#22c58b" if diff >= 0 else "#f6b73c", "#16a085" if diff >= 0 else "#ef7d4a",
             vcolor="#16a085" if diff >= 0 else "#d9822b")
    kpi_icon(c[3], "bolt", "Efisiensi Model", f"{r5.reduction_pct_mean:.1f}%", "Reduksi fitur (M5)", "#7c4dff", "#b06af0")
    st.markdown("")

    t = st.tabs(["📊 Perbandingan Metode", "🗂️ Kinerja Detail", "🧬 Seleksi Fitur", "🧪 Uji Statistik", "⚙️ Parameter",
                 "🏆 Hasil Akhir & Model"])
    with t[5]:
        tab_hasil_akhir()

    # ---------- Perbandingan Metode ----------
    with t[0]:
        a, b = st.columns([2.1, 1])
        with a:
            with card():
                ctitle("📊 Ringkasan Kinerja Setiap Metode")
                rows = []
                for m in ALL_METHODS:
                    for k, n_ in MAIN_METRICS:
                        rows.append({"Metode": METHOD_SHORT[m], "Metrik": n_, "Nilai": dsum.loc[m, f"{k}_mean"]})
                mdf = pd.DataFrame(rows)
                fig = px.bar(mdf, x="Metode", y="Nilai", color="Metrik", barmode="group", color_discrete_map=METRIC_COLOR,
                             category_orders={"Metode": [METHOD_SHORT[m] for m in ALL_METHODS], "Metrik": list(METRIC_COLOR)})
                fig.update_layout(legend=dict(orientation="h", y=1.12, x=0.5, xanchor="center"), xaxis_title="",
                                  yaxis=dict(title="", range=[max(0, mdf["Nilai"].min() - 0.05), 1.0]))
                show(fig, 390)
        with b:
            with card():
                ctitle("🏅 Apa yang dapat disimpulkan?")
                cand = dsum.loc[["M2", "M3", "M4", "M5"]]
                smp = abs(diff) * n_test
                take("ok" if best_all != "M1" else "info",
                     f"<b>{METHOD_SHORT[best_all]}</b> memberi akurasi uji tertinggi ({pct(dsum.loc[best_all, 'test_acc_mean'], 2)}).")
                take("ok" if diff >= 0 else "info",
                     f"M5 mencapai {pct(r5.test_acc_mean, 2)} vs {pct(base.test_acc_mean, 2)} pada SVM tanpa seleksi: "
                     f"selisih {diff * 100:+.2f} poin (≈ {smp:.1f} sampel uji).")
                take("ok", f"M5 memakai rata-rata <b>{r5.n_sel_mean:.1f} dari {n_total} fitur</b> (reduksi {r5.reduction_pct_mean:.0f}%).")
                if HAS_AUC:
                    take("info", f"AUC-ROC tertinggi: <b>{METHOD_SHORT[dsum['test_auc_mean'].idxmax()]}</b> "
                                 f"({dsum['test_auc_mean'].max():.3f}); makin dekat 1, makin baik model memisahkan dua kelas.")
                take("warn", f"Data uji hanya {n_test} sampel (1 sampel ≈ {100 / n_test:.1f} poin), jadi selisih kecil belum tentu "
                             f"bermakna. Lihat tab <b>Uji Statistik</b>.")

        a, b = st.columns([1.55, 1.45])
        with a:
            with card():
                ctitle("📋 Detail Metrik Kinerja")
                tb = pd.DataFrame([{"Metode": METHOD_SHORT[m], "Akurasi": f"{dsum.loc[m, 'test_acc_mean']:.4f}",
                                    "Presisi": f"{dsum.loc[m, 'test_precision_mean']:.4f}",
                                    "Recall": f"{dsum.loc[m, 'test_recall_mean']:.4f}",
                                    "F1-Score": f"{dsum.loc[m, 'test_f1_mean']:.4f}",
                                    **({"AUC-ROC": f"{dsum.loc[m, 'test_auc_mean']:.4f}"} if HAS_AUC else {}),
                                    "Fitur": f"{dsum.loc[m, 'n_sel_mean']:.1f}"} for m in ALL_METHODS])
                html_table(tb, highlight=METHOD_SHORT["M5"])
                st.caption("Rata-rata antar seed pada data uji. Baris ungu = metode usulan (M5).")
        with b:
            with card():
                ctitle("🧬 Seleksi Fitur")
                pm = st.selectbox("Metode", ALL_METHODS, index=4, format_func=lambda m: METHOD_SHORT[m], key="donut_m",
                                  label_visibility="collapsed")
                rr = dsum.loc[pm]
                n_sel = float(rr.n_sel_mean)
                d1, d2 = st.columns([1, 1.25])
                with d1:
                    fig = go.Figure(go.Pie(values=[n_sel, n_total - n_sel], hole=.72, sort=False, textinfo="none",
                                           marker=dict(colors=["#7c4dff", "#e4e0f7"]), hoverinfo="skip", direction="clockwise"))
                    fig.add_annotation(text=f"<b>{n_sel / n_total * 100:.1f}%</b><br>({n_sel:.1f} fitur)", showarrow=False,
                                       font=dict(size=15, color="#1f2a5a"))
                    fig.update_layout(showlegend=False)
                    show(fig, 240, key="donut")
                with d2:
                    st.markdown(f'<div style="margin:8px 0"><span class="mtag" style="background:#7c4dff">&nbsp;</span> '
                                f'Fitur terpilih ({n_sel:.1f})<br><span class="mtag" style="background:#e4e0f7">&nbsp;</span> '
                                f'Fitur dieliminasi ({n_total - n_sel:.1f})</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="meaning"><b>ℹ️ Makna Hasil</b><br>{meaning_text(pm)}</div>', unsafe_allow_html=True)

    # ---------- Kinerja Detail ----------
    with t[1]:
        with card():
            ctitle("🗂️ Confusion matrix", "Run representatif tiap metode (akurasi CV tertinggi di data latih). "
                                          "Ungu = prediksi benar, oranye-merah = salah, abu-abu = tidak ada kesalahan.")
            cn = info["class_names"]
            legend = (f'<div class="cmcard"><div class="cmh"><span class="cmm">Cara membaca</span></div>'
                      f'<div class="cmname">Kelas positif: {info["positive_class"]}</div>'
                      f'<div style="font-size:.84rem;color:#2b3158;line-height:1.7">'
                      f'<span class="mtag" style="background:linear-gradient(135deg,#4f46e5,#8b5cf6)">benar</span> prediksi sesuai kenyataan<br>'
                      f'<span class="mtag" style="background:linear-gradient(135deg,#ee5d7a,#f5a05c)">salah</span> prediksi keliru<br>'
                      f'<span class="mtag" style="background:#9aa0bd">0</span> tidak ada kesalahan jenis itu<br><br>'
                      f'<b>Kanan-atas</b> = salah alarm (FP).<br><b>Kiri-bawah</b> = kasus {info["positive_class"]} yang terlewat (FN).<br>'
                      f'Kartu ungu bergaris = metode usulan (M5).</div></div>')
            row1 = st.columns(3)
            st.markdown('<div style="height:10px"></div>', unsafe_allow_html=True)
            row2 = st.columns(3)
            for i, m in enumerate(ALL_METHODS):
                (row1 if i < 3 else row2)[i % 3].markdown(cm_html(m, rep.loc[m], cn), unsafe_allow_html=True)
            row2[2].markdown(legend, unsafe_allow_html=True)
        if HAS_AUC and ROC is not None:
            with card():
                ctitle("📈 Kurva ROC", "Run representatif tiap metode pada data uji; makin dekat sudut kiri-atas makin baik.")
                fig = go.Figure()
                for m in ALL_METHODS:
                    g = ROC[(ROC.dataset == ds) & (ROC.method == m)]
                    if len(g):
                        fig.add_trace(go.Scatter(x=g["fpr"], y=g["tpr"], mode="lines", line=dict(color=METHOD_COLOR[m], width=3),
                                                 name=f"{lab(m)} (AUC {rep.loc[m]['test_auc']:.3f})"))
                fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#9aa0bd", dash="dash"), name="Acak (0,5)"))
                fig.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
                show(fig, 420, key="roc")
        with card():
            ctitle("📋 Metrik lengkap (rata-rata ± simpangan baku antar seed)")
            rows = []
            for m in ALL_METHODS:
                r = dsum.loc[m]
                row = {"Metode": lab(m), "Run": int(r.n_runs)}
                for k, n_ in [("test_acc", "Accuracy"), ("test_precision", "Precision"), ("test_recall", "Recall"),
                              ("test_f1", "F1"), ("test_macro_f1", "Macro-F1"), ("test_bal_acc", "Balanced Acc")] + ([("test_auc", "AUC-ROC")] if HAS_AUC else []):
                    row[n_ + " (%)"] = f"{r[k + '_mean'] * 100:.1f} ± {r[k + '_std'] * 100:.1f}"
                row["Fitur"] = f"{r.n_sel_mean:.1f} ± {r.n_sel_std:.1f}"
                rows.append(row)
            table(pd.DataFrame(rows))

    # ---------- Seleksi Fitur / Modified fitness ----------
    with t[2]:
        lam5 = BEST[ds]["M5"]["lam"]
        r5_ = dsum.loc["M5"]
        ratio5 = r5_.n_sel_mean / n_total
        acc_term, pen_term = lam5 * r5_.acc_cv_mean, (1 - lam5) * ratio5
        a, b = st.columns([1, 1.15])
        with a:
            with card():
                ctitle("⚖️ Modified fitness (M5)", "Menimbang akurasi dan jumlah fitur sekaligus")
                st.latex(r"CF_\lambda(S)=\lambda\cdot Acc_{CV}(S)-(1-\lambda)\cdot\frac{|S|}{|F|}")
                k = st.columns(3)
                kpi(k[0], "Suku akurasi", f"{acc_term:.3f}", f"{lam5} × {r5_.acc_cv_mean:.3f}", "mint")
                kpi(k[1], "Penalti fitur", f"−{pen_term:.3f}", f"{1 - lam5:.1f} × {r5_.n_sel_mean:.1f}/{n_total}", "sunset")
                kpi(k[2], "Nilai CF M5", f"{acc_term - pen_term:.3f}", f"λ terpilih = {lam5}", "purple")
                st.markdown("")
                note("<b>λ besar</b> → mengutamakan akurasi. <b>λ kecil</b> → penalti fitur lebih berat, subset makin kecil. "
                     "Nilai CF pada λ berbeda <b>tidak bisa dibandingkan langsung</b>.")
                note(f"Random Search memilih λ = <b>{lam5}</b>. Pemilihan memakai skor tuning (akurasi CV dengan tie-break jumlah "
                     f"fitur), bukan nilai CF, dan skor itu bukan modified fitness.", "good")
        with b:
            with card():
                colname = f"cf_lam{lam5}"
                cf = druns.groupby("method")[colname].mean().reindex(ALL_METHODS).reset_index()
                cf["label"] = cf["method"].map(lab)
                fig = px.bar(cf, x="label", y=colname, color="label", color_discrete_map=LABEL_COLOR,
                             text=cf[colname].round(3), title=f"Nilai CF semua metode pada λ = {lam5}")
                fig.update_traces(textposition="outside")
                fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="",
                                  yaxis_range=[max(0, cf[colname].min() - 0.15), cf[colname].max() + 0.08])
                show(fig, 340, key="cfhome")
                st.caption("CF M1–M4 dihitung ulang dari akurasi CV dan jumlah fitur subset mereka agar sebanding dengan M5.")
        with card():
            ctitle("🎚️ Simulasi: nilai CF semua metode untuk λ pilihan Anda")
            lam = st.slider("λ", 0.50, 1.00, 0.70, 0.05)
            dd = druns.copy()
            dd["cf"] = lam * dd["acc_cv"] - (1 - lam) * dd["n_sel"] / dd["n_total"]
            g = dd.groupby("method").agg(cf=("cf", "mean"), acc=("acc_cv", "mean"), nsel=("n_sel", "mean")).reset_index()
            g["label"] = g["method"].map(lab)
            g = g.sort_values("cf", ascending=False)
            win = g.iloc[0]
            s1, s2 = st.columns([1.5, 1])
            with s1:
                fig = px.bar(g, x="label", y="cf", color="label", color_discrete_map=LABEL_COLOR, text=g["cf"].round(3),
                             title=f"CF pada λ = {lam:.2f}")
                fig.update_traces(textposition="outside")
                fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="CF",
                                  yaxis_range=[max(0, g["cf"].min() - 0.15), g["cf"].max() + 0.08])
                show(fig, 360, key="cfsim")
            with s2:
                st.markdown(f"**Pemenang pada λ = {lam:.2f}:** <span class='mtag' style='background:{METHOD_COLOR[win.method]}'>"
                            f"{lab(win.method)}</span>", unsafe_allow_html=True)
                tt = g[["label", "cf", "acc", "nsel"]].copy()
                tt.columns = ["Metode", "CF", "Akurasi CV (%)", "Fitur"]
                tt["CF"], tt["Akurasi CV (%)"], tt["Fitur"] = tt["CF"].round(3), (tt["Akurasi CV (%)"] * 100).round(1), tt["Fitur"].round(1)
                table(tt)
                st.caption("Geser λ ke kiri: metode dengan subset kecil makin diuntungkan. Ke kanan: akurasi makin menentukan.")

    # ---------- Uji statistik ----------
    with t[3]:
        with card():
            ctitle("🧪 Apakah perbedaannya signifikan?")
            note("Uji: <b>Mann–Whitney U</b> dengan <b>koreksi Holm</b> untuk perbandingan berganda. "
                 "M1 tidak diuji karena hanya 1 run (deterministik).")
            mt_ = st.radio("Yang dibandingkan", [m_ for m_ in ["test_acc", "test_auc", "n_sel"] if m_ in set(PAIR.metric)], horizontal=True,
                           format_func=lambda x: {"test_acc": "Akurasi uji", "test_auc": "AUC-ROC uji", "n_sel": "Jumlah fitur terpilih"}[x])
            pw = PAIR[(PAIR.dataset == ds) & (PAIR.metric == mt_)].copy()
            pw["Perbandingan"] = pw["method_a"].map(lab) + "  vs  " + pw["method_b"].map(lab)
            pw["Kesimpulan"] = pw["p_mannwhitney_holm"].map(lambda p: "✅ Berbeda signifikan" if p < 0.05 else "⚪ Tidak berbeda signifikan")
            sc = 1 if mt_ == "n_sel" else 100
            pw["Selisih rata-rata (A−B)"] = (pw["diff"] * sc).round(2)
            pw["p-value (Holm)"] = pw["p_mannwhitney_holm"].round(4)
            table(pw[["Perbandingan", "Selisih rata-rata (A−B)", "p-value (Holm)", "Kesimpulan"]])
            st.caption("Selisih akurasi dalam poin persen; selisih fitur dalam jumlah fitur. Signifikan bila p-value (Holm) < 0,05.")
            note(f"Dengan {CFG['n_seeds']} seed dan satu pembagian data, p-value hanya <b>indikatif</b>. Seed hanya memvariasikan "
                 f"proses optimasi, bukan data.", "warn")

    # ---------- Parameter ----------
    with t[4]:
        with card():
            ctitle("⚙️ Parameter terbaik hasil Random Search")
            pb = pd.DataFrame(BEST[ds]).T
            pb.index = [lab(m) for m in pb.index]
            pb = pb.rename(columns=PARAM_LABEL).reset_index().rename(columns={"index": "Metode"})
            pb = pb.apply(lambda col: col.map(lambda v: "–" if pd.isna(v) else (f"{v:g}" if isinstance(v, (int, float)) else v)))
            table(pb)
            st.caption(f"{CFG['tune_trials']} percobaan acak per metode · {CFG['tune_evals']:,} evaluasi per percobaan · "
                       f"seed tuning {CFG['tune_seed']}. Nilai yang dicoba ada di menu <b>Parameter</b>.")


# =====================================================================
# Halaman: Hasil Eksperimen
# =====================================================================
def page_hasil():
    hero("Hasil Eksperimen", "Efisiensi komputasi, konvergensi algoritma, dan data mentah",
         ["⏱️ Efisiensi", "📈 Konvergensi", "📁 Data"])
    t = st.tabs(["⏱️ Efisiensi & Konvergensi", "📁 Data"])
    with t[0]:
        with card():
            ctitle("⏱️ Efisiensi")
            note(f"Semua metode diberi batas <b>{BUDGET:,} evaluasi fitness</b>, tetapi pemakaian nyatanya berbeda: GA bisa berhenti "
                 "lebih awal, SA berhenti saat suhu habis, dan hibrida (M4/M5) memakai banyak evaluasi per generasi sehingga "
                 "generasinya sedikit.")
            es = dsum.reset_index()
            es = es[es.method != "M1"].copy()
            es["label"] = es["method"].map({"M2": "M2 GA", "M3": "M3 SA", "M4": "M4 GA-SA", "M5": "M5 Mod."})
            es_colors = {es.loc[i, "label"]: METHOD_COLOR[es.loc[i, "method"]] for i in es.index}
            specs = [("calls_mean", "Evaluasi fitness terpakai"), ("iters_mean", "Iterasi (generasi GA / langkah suhu SA)"),
                     ("time_s_mean", "Waktu komputasi (detik)")]
            cols = st.columns(3)
            for i, (mc, title) in enumerate(specs):
                fig = px.bar(es, x="label", y=mc, color="label", color_discrete_map=es_colors,
                             text=es[mc].round(0 if mc != "time_s_mean" else 1), title=title)
                fig.update_traces(textposition="outside", cliponaxis=False)
                fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="", title_font_size=14,
                                  yaxis_range=[0, float(es[mc].max()) * 1.2])
                with cols[i]:
                    show(fig, 330, key=f"eff{i}")
        with card():
            ctitle("📈 Kurva konvergensi", "Semakin cepat naik, semakin cepat subset bagus ditemukan")
            cv = CONV[(CONV.dataset == ds) & (CONV.method != "M1")]
            fig = go.Figure()
            for m in ["M2", "M3", "M4", "M5"]:
                g = cv[cv.method == m].groupby("evals")["best_acc_cv"].mean().reset_index()
                fig.add_trace(go.Scatter(x=g["evals"], y=g["best_acc_cv"] * 100, mode="lines", name=lab(m),
                                         line=dict(color=METHOD_COLOR[m], width=3)))
            fig.add_hline(y=dsum.loc["M1", "acc_cv_mean"] * 100, line_dash="dash", line_color=METHOD_COLOR["M1"],
                          annotation_text="M1 (semua fitur)", annotation_position="bottom right")
            fig.update_layout(xaxis_title="Jumlah evaluasi fitness", yaxis_title="Akurasi CV terbaik (%)")
            show(fig, 400, key="conv")
    with t[1]:
        with card():
            ctitle("📁 Unduh data hasil eksperimen")
            files = {"summary_table.csv": "Ringkasan per metode", "final_runs.csv": "Semua run final",
                     "tuning_trials.csv": "Percobaan tuning", "lambda_summary.csv": "Ringkasan sweep λ",
                     "lambda_runs.csv": "Run sweep λ", "pairwise_tests.csv": "Uji statistik",
                     "parameter_analysis.csv": "Analisis parameter", "feature_frequency.csv": "Frekuensi fitur",
                     "convergence.csv": "Kurva konvergensi", "hasil_terbaik.csv": "Hasil terbaik per metode",
                     "hasil_rata_rata_seed.csv": "Hasil rata-rata seed", "roc_curve_best.csv": "Titik kurva ROC (run terbaik)"}
            files = {f: d_ for f, d_ in files.items() if (DATA_DIR / f).exists()}
            cols = st.columns(3)
            for i, (f, desc) in enumerate(files.items()):
                with cols[i % 3]:
                    st.download_button(f"⬇️ {f}", data=(DATA_DIR / f).read_bytes(), file_name=f, mime="text/csv",
                                       help=desc, key=f"dl{i}")
                    st.caption(desc)
            pick = st.selectbox("Pratinjau tabel", list(files.keys()))
            table(pd.read_csv(DATA_DIR / pick, dtype={"mask": str}))


# =====================================================================
# Halaman: Analisis & Interpretasi
# =====================================================================
def page_analisis():
    hero("Analisis & Interpretasi", "Temuan utama, keterbatasan, dan uji sensitivitas hasil",
         ["💡 Interpretasi", "🔬 Sensitivitas"])
    t = st.tabs(["💡 Interpretasi", "🔬 Analisis Sensitivitas"])
    base, r2, r3, r4, r5 = (dsum.loc[m] for m in ["M1", "M2", "M3", "M4", "M5"])
    with t[0]:
        with card():
            ctitle("💡 Temuan utama pada dataset ini")
            best_all = dsum["test_acc_mean"].idxmax()
            diff = (r5.test_acc_mean - base.test_acc_mean)
            take("info" if best_all == "M1" else "ok",
                 f"Akurasi uji tertinggi: <b>{METHOD_SHORT[best_all]}</b> ({pct(dsum.loc[best_all, 'test_acc_mean'], 2)}). "
                 f"Baseline SVM tanpa seleksi fitur {pct(base.test_acc_mean, 2)}.")
            take("ok" if diff >= 0 else "info",
                 f"M5 vs baseline: {diff * 100:+.2f} poin akurasi (≈ {abs(diff) * n_test:.1f} sampel uji), dengan "
                 f"{r5.n_sel_mean:.1f} dari {n_total} fitur (reduksi {r5.reduction_pct_mean:.0f}%).")
            if HAS_AUC:
                take("info", f"AUC-ROC (kemampuan memisahkan kelas): M1 {base.test_auc_mean:.3f}, "
                             f"M4 {r4.test_auc_mean:.3f}, M5 {r5.test_auc_mean:.3f}.")
            take("info", f"Efek hibridisasi SA (M4 vs M2): akurasi {pct(r4.test_acc_mean)} vs {pct(r2.test_acc_mean)}; "
                         f"fitur {r4.n_sel_mean:.1f} vs {r2.n_sel_mean:.1f}.")
            take("info", f"Efek penalti fitur (M5 vs M4): akurasi {pct(r5.test_acc_mean)} vs {pct(r4.test_acc_mean)}; "
                         f"fitur {r5.n_sel_mean:.1f} vs {r4.n_sel_mean:.1f}.")
            take("info", f"Efisiensi: GA biasa (M2) menjalankan ≈ {r2.iters_mean:.0f} generasi, hibrida M4 ≈ {r4.iters_mean:.0f} dan "
                         f"M5 ≈ {r5.iters_mean:.0f} generasi pada anggaran evaluasi yang sama.")
        with card():
            ctitle("⚠️ Hal yang perlu diperhatikan saat menafsirkan")
            take("warn", f"Data uji kecil ({n_test} sampel): 1 sampel ≈ {100 / n_test:.1f} poin akurasi.")
            take("warn", "Hasil memakai <b>satu</b> pembagian latih/uji; seed hanya memvariasikan proses optimasi, bukan data.")
            take("warn", "Hibrida (M4/M5) mendapat jauh lebih sedikit generasi pada anggaran yang sama, sehingga perbandingan "
                         "dengan GA biasa mencampur efek algoritma dan efek anggaran.")
            take("warn", "Parameter dipilih dari sedikit percobaan Random Search (satu seed), sehingga bisa ikut menentukan hasil.")
            take("warn", "λ pada M5 dipilih lewat skor tuning, bukan lewat nilai CF; pilihan λ lain bisa memberi subset berbeda.")
    with t[1]:
        fm = ["M2", "M3", "M4", "M5"]
        a, b = st.columns(2)
        with a:
            with card():
                ctitle("1. Konsistensi akurasi antar seed")
                sd = druns[druns.method.isin(fm)].groupby("label")["test_acc"].std().reset_index()
                sd["Std (poin)"] = sd["test_acc"] * 100
                fig = px.bar(sd, x="label", y="Std (poin)", color="label", color_discrete_map=LABEL_COLOR, text=sd["Std (poin)"].round(2))
                fig.update_traces(textposition="outside")
                fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Simpangan baku akurasi uji (poin %)")
                show(fig, 340, key="sens1")
                st.caption("Semakin kecil = hasil makin konsisten walau seed berganti.")
        with b:
            with card():
                ctitle("2. Kesamaan subset fitur antar seed (Jaccard)")
                jr = []
                for m in fm:
                    masks = [np.array(list(map(int, s))) for s in druns[druns.method == m]["mask"]]
                    js = []
                    for x, y in combinations(masks, 2):
                        u = np.logical_or(x, y).sum()
                        js.append(np.logical_and(x, y).sum() / u if u else 1.0)
                    jr.append({"label": lab(m), "Jaccard": float(np.mean(js)) if js else np.nan})
                jd = pd.DataFrame(jr)
                fig = px.bar(jd, x="label", y="Jaccard", color="label", color_discrete_map=LABEL_COLOR, text=jd["Jaccard"].round(2))
                fig.update_traces(textposition="outside")
                fig.update_layout(showlegend=False, xaxis_title="", yaxis=dict(range=[0, 1.05], title="Rata-rata Jaccard"))
                show(fig, 340, key="sens2")
                st.caption("1 = semua seed memilih subset identik; mendekati 0 = berbeda-beda. Subset yang bervariasi tidak selalu "
                           "buruk karena beberapa fitur bisa saling menggantikan.")
        with card():
            ctitle("3. Apakah kesimpulan uji berubah jika memakai uji lain?",
                   "Pembanding: Wilcoxon signed-rank dengan pasangan berdasarkan urutan seed (pairing nominal, bukan uji utama).")
            pw2 = PAIR[PAIR.dataset == ds].copy()
            pw2["Perbandingan"] = pw2["method_a"].map(lab) + " vs " + pw2["method_b"].map(lab)
            pw2["Yang dibandingkan"] = pw2["metric"].map({"test_acc": "Akurasi uji", "test_auc": "AUC-ROC uji", "n_sel": "Jumlah fitur"})
            sig = lambda p: bool(p < 0.05)
            pw2["Konsisten?"] = pw2.apply(lambda r: "✅ Ya" if sig(r.p_mannwhitney_holm) == sig(r.p_wilcoxon_holm) else "⚠️ Berbeda", axis=1)
            pw2 = pw2.rename(columns={"p_mannwhitney_holm": "p Mann–Whitney (Holm)", "p_wilcoxon_holm": "p Wilcoxon (Holm)"})
            out = pw2[["Perbandingan", "Yang dibandingkan", "p Mann–Whitney (Holm)", "p Wilcoxon (Holm)", "Konsisten?"]].copy()
            out[["p Mann–Whitney (Holm)", "p Wilcoxon (Holm)"]] = out[["p Mann–Whitney (Holm)", "p Wilcoxon (Holm)"]].round(4)
            table(out)


# =====================================================================
# Halaman: Parameter
# =====================================================================
SPACE = [("C (SVM)", "0,1 · 1 · 10 · 100", "M1–M5"), ("γ (SVM)", "0,001 · 0,01 · 0,1 · 1", "M1–M5"),
         ("Ukuran populasi", "20 · 30 · 50", "M2, M4, M5"), ("Prob. crossover", "0,6 · 0,7 · 0,8", "M2, M4, M5"),
         ("Prob. mutasi", "0,1 · 0,2 · 0,3", "M2, M4, M5"), ("Suhu awal T₀", "10 · 50 · 100", "M3, M4, M5"),
         ("Faktor pendinginan β", "0,80 · 0,90 · 0,95", "M3, M4, M5"), ("Iterasi per suhu N", "10 · 20 · 30", "M3, M4, M5"),
         ("Bobot λ", "0,6 · 0,7 · 0,8 · 0,9", "M5")]


def page_parameter():
    hero("Parameter & Tuning", "Nilai parameter yang dicoba dan parameter terbaik",
         ["🎲 Random Search", "⚙️ Hyperparameter"])
    with card():
        ctitle("🎲 Nilai parameter yang dicoba",
               f"Random Search: {CFG['tune_trials']} percobaan per metode, {CFG['tune_evals']:,} evaluasi per percobaan, "
               f"validasi {CFG['n_folds']}-fold CV pada data latih.")
        table(pd.DataFrame(SPACE, columns=["Parameter", "Nilai kandidat", "Dipakai oleh"]))
    with card():
        ctitle(f"🏆 Parameter terbaik ({ds})", "Konfigurasi dengan skor tuning tertinggi untuk tiap metode; dipakai pada run final.")
        pb = pd.DataFrame(BEST[ds]).T
        pb.index = [lab(m) for m in pb.index]
        pb = pb.rename(columns=PARAM_LABEL).reset_index().rename(columns={"index": "Metode"})
        pb = pb.apply(lambda col: col.map(lambda v: "–" if pd.isna(v) else (f"{v:g}" if isinstance(v, (int, float)) else v)))
        table(pb)
        st.caption("Tanda – berarti parameter itu tidak dipakai oleh metode tersebut.")


# =====================================================================
# Halaman: Tentang Metode
# =====================================================================
def tab_dataset():
    with card():
        ctitle(f"📋 Dataset: {ds}")
        c = st.columns(4)
        kpi(c[0], "Jumlah data", f"{info['n_observations']}", f"{info['n_train']} latih · {info['n_test']} uji", "navy")
        kpi(c[1], "Jumlah fitur", f"{info['n_features']}", "fitur numerik", "ocean")
        kpi(c[2], "Kelas positif", info["positive_class"], f"kelas: {', '.join(info['class_names'])}", "purple")
        kpi(c[3], "Ruang kombinasi", f"2^{info['n_features']}", f"≈ {2 ** info['n_features']:.1e} subset fitur", "sunset")
        a, b = st.columns(2)
        with a:
            fig = go.Figure(go.Pie(labels=info["class_names"], values=info["class_counts"], hole=.6,
                                   marker=dict(colors=["#6a4fe0", "#f4a261"]), textinfo="label+percent"))
            fig.update_layout(title="Distribusi kelas (seluruh data)", showlegend=False)
            show(fig, 300, key="pie_cls")
        with b:
            dfc = pd.DataFrame({"Kelas": info["class_names"] * 2, "Himpunan": ["Latih"] * 2 + ["Uji"] * 2,
                                "Jumlah": info["train_class_counts"] + info["test_class_counts"]})
            fig = px.bar(dfc, x="Himpunan", y="Jumlah", color="Kelas", barmode="stack", text="Jumlah",
                         color_discrete_sequence=["#6a4fe0", "#f4a261"], title="Pembagian latih/uji (stratified 80:20)")
            show(fig, 300, key="bar_split")
        with st.expander(f"Daftar {n_total} fitur"):
            st.markdown("".join(f'<span class="chip">{f}</span>' for f in info["features"]), unsafe_allow_html=True)
    with card():
        ctitle("🧪 Lima metode yang dibandingkan")
        table(pd.DataFrame([
            ["M1", "SVM tanpa seleksi fitur", "Baseline: semua fitur dipakai", "—"],
            ["M2", "GA–SVM", "Genetic Algorithm mencari subset fitur", "Akurasi CV"],
            ["M3", "SA–SVM", "Simulated Annealing mencari subset fitur", "Akurasi CV"],
            ["M4", "GA–SA–SVM", "GA + SA memperhalus tiap anak (hibrida)", "Akurasi CV"],
            ["M5", "GA–SA–SVM Modified", "Hibrida dengan penalti jumlah fitur", "λ·Akurasi − (1−λ)·|S|/|F|"],
        ], columns=["Kode", "Metode", "Cara kerja", "Fitness"]))
    with card():
        ctitle("🧭 Alur eksperimen")
        st.markdown(f"""
1. **Split** data 80:20 (stratified); data uji tidak disentuh saat optimasi.
2. **Standardisasi** di-fit hanya pada data latih tiap fold, jadi tidak ada kebocoran data.
3. **Random Search** ({CFG['tune_trials']} percobaan × {CFG['tune_evals']:,} evaluasi) memilih parameter SVM, GA, SA (dan λ untuk M5) memakai {CFG['n_folds']}-fold CV pada data latih.
4. **Run final**: tiap metode dijalankan pada {CFG['n_seeds']} seed dengan anggaran sama ({BUDGET:,} evaluasi fitness).
5. **Evaluasi** subset terbaik pada data uji: Accuracy, Precision, Recall, F1, AUC-ROC, confusion matrix.
""")


def tab_ilustrasi():
    section("🧮 Ilustrasi perhitungan tiap metode",
            "Angka bertanda <i>(data)</i> diambil dari hasil eksperimen; contoh bit/fitness kecil adalah ilustrasi.")
    it = st.tabs(["M1 · SVM", "M2 · GA", "M3 · SA", "M4 · GA+SA", "M5 · Modified"])

    # ---------------- M1 ----------------
    with it[0]:
        bp = BEST[ds]["M1"]
        note(f"M1 memakai <b>semua {n_total} fitur</b> tanpa seleksi. Parameter terbaik <i>(data)</i>: "
             f"C = {bp['C']:g}, γ = {bp['gamma']:g}.")
        step(1, "Standardisasi fitur")
        st.latex(r"z=\frac{x-\mu}{\sigma}")
        st.caption("Contoh ilustrasi: x = 18, rata-rata μ = 14, simpangan baku σ = 3,5 → z = (18 − 14) / 3,5 = "
                   f"{(18 - 14) / 3.5:.2f}. μ dan σ dihitung hanya dari data latih.")
        step(2, "Kernel RBF mengukur kemiripan dua data")
        st.latex(r"K(x,x')=\exp\left(-\gamma\,\lVert x-x'\rVert^{2}\right)")
        g1, g2 = st.columns([1, 1.4])
        gam = g1.select_slider("γ", options=[0.001, 0.01, 0.1, 1.0], value=float(bp["gamma"]) if bp["gamma"] in (0.001, 0.01, 0.1, 1.0) else 0.01, key="m1g")
        dist = g1.slider("Jarak antar dua data ‖x − x′‖", 0.0, 10.0, 3.0, 0.1, key="m1d")
        kval = math.exp(-gam * dist ** 2)
        g1.markdown(f"**K = exp(−{gam:g} × {dist:.1f}²) = {kval:.4f}**")
        g1.caption("K mendekati 1 = sangat mirip, mendekati 0 = tidak mirip. γ besar → hanya data yang sangat dekat dianggap mirip.")
        xs = np.linspace(0, 10, 200)
        fig = go.Figure()
        for gv, colr in zip([0.001, 0.01, 0.1, 1.0], ["#4c78a8", "#2a9d8f", "#f58518", "#e63946"]):
            fig.add_trace(go.Scatter(x=xs, y=np.exp(-gv * xs ** 2), name=f"γ = {gv:g}", line=dict(color=colr, width=3 if gv == gam else 1.5),
                                     opacity=1 if gv == gam else .45))
        fig.add_trace(go.Scatter(x=[dist], y=[kval], mode="markers", marker=dict(size=13, color="#1d3557"), name="titik Anda"))
        fig.update_layout(xaxis_title="Jarak", yaxis_title="K (kemiripan)", title="Bentuk kernel RBF")
        with g2:
            show(fig, 300, key="m1k")
        st.caption(f"C mengatur toleransi kesalahan: C besar → margin ketat (ingin sedikit kesalahan latih), C kecil → margin longgar. "
                   f"Pada data: C = {bp['C']:g}.")
        step(3, "Evaluasi dari confusion matrix M1 (data)")
        r1 = rep.loc["M1"]
        tn, fp, fn, tp = int(r1.tn), int(r1.fp), int(r1.fn), int(r1.tp)
        N = tn + fp + fn + tp
        P = tp / (tp + fp) if tp + fp else 0
        R = tp / (tp + fn) if tp + fn else 0
        F1 = 2 * P * R / (P + R) if P + R else 0
        cc = st.columns(4)
        kpi(cc[0], "Accuracy", pct((tp + tn) / N), f"({tp}+{tn}) / {N}", "navy")
        kpi(cc[1], "Precision", pct(P), f"{tp} / ({tp}+{fp})", "ocean")
        kpi(cc[2], "Recall", pct(R), f"{tp} / ({tp}+{fn})", "purple")
        kpi(cc[3], "F1-score", pct(F1), f"2·P·R / (P+R)", "mint")
        st.caption(f"TP={tp} (positif terdeteksi), TN={tn}, FP={fp} (salah alarm), FN={fn} (positif terlewat). "
                   f"Kelas positif = {info['positive_class']}.")

    # ---------------- M2 ----------------
    with it[1]:
        bp = BEST[ds]["M2"]
        pop2 = int(bp["pop"])
        note(f"GA mencari subset fitur lewat populasi kromosom biner. Parameter terbaik <i>(data)</i>: populasi {pop2}, "
             f"crossover {bp['pc']}, mutasi {bp['pm']}.")
        step(1, "Kromosom = daftar fitur (1 = dipakai, 0 = tidak)")
        chrom = "1100101001"
        used = [i + 1 for i, ch in enumerate(chrom) if ch == "1"]
        st.markdown(bits(chrom), unsafe_allow_html=True)
        st.caption(f"Ilustrasi 10 fitur: fitur ke-{', '.join(map(str, used))} dipakai ({len(used)} fitur). "
                   f"Nilai fitness = akurasi CV SVM yang dilatih dengan fitur-fitur tersebut.")
        step(2, "Seleksi roulette wheel: fitness tinggi → peluang terpilih besar")
        fc = st.columns(4)
        fv = [fc[i].slider(f"Fitness individu {i + 1}", 0.85, 1.00, v, 0.01, key=f"rw{i}")
              for i, v in enumerate([0.96, 0.94, 0.97, 0.93])]
        fa = np.array(fv)
        w = fa - fa.min() + 1e-6
        pr = w / w.sum()
        st.latex(r"w_i=f_i-\min(f)+10^{-6},\qquad p_i=\frac{w_i}{\sum_j w_j}")
        rt = pd.DataFrame({"Individu": [1, 2, 3, 4], "Fitness": fa, "Bobot w": w.round(4), "Peluang p": (pr * 100).round(1)})
        t1, t2 = st.columns([1, 1.3])
        with t1:
            table(rt.rename(columns={"Peluang p": "Peluang (%)"}))
            st.caption("Fitness digeser agar yang terendah bernilai ≈ 0, sehingga perbedaan kecil tetap berpengaruh.")
        with t2:
            fig = px.bar(rt, x="Individu", y="Peluang p", text=rt["Peluang p"].map(lambda v: f"{v:.1f}%"),
                         color_discrete_sequence=["#4c78a8"])
            fig.update_traces(textposition="outside")
            fig.update_layout(yaxis_title="Peluang dipilih (%)", xaxis=dict(type="category"))
            show(fig, 260, key="rw")
        step(3, "One-point crossover: tukar ekor dua orang tua")
        pa_, pb_ = "1100101001", "0011110110"
        cut = st.slider("Titik potong", 1, 9, 4, key="cut")
        ch1, ch2 = pa_[:cut] + pb_[cut:], pb_[:cut] + pa_[cut:]
        cA, cB = "#4c78a8", "#f58518"
        o1 = [cA] * cut + [cB] * (10 - cut)
        o2 = [cB] * cut + [cA] * (10 - cut)
        x1, x2 = st.columns(2)
        x1.markdown("**Orang tua A** (biru) &nbsp; **Orang tua B** (oranye)")
        x1.markdown(bits(pa_, [cA] * 10) + "<br>" + bits(pb_, [cB] * 10), unsafe_allow_html=True)
        x2.markdown(f"**Anak 1** = A[1..{cut}] + B[{cut + 1}..10] &nbsp;|&nbsp; **Anak 2** = B[1..{cut}] + A[{cut + 1}..10]")
        x2.markdown(bits(ch1, o1) + "<br>" + bits(ch2, o2), unsafe_allow_html=True)
        st.caption(f"Crossover terjadi dengan peluang pc = {bp['pc']}; jika tidak, anak = salinan orang tua.")
        step(4, "Mutasi: balik satu bit acak")
        mpos = st.slider("Bit yang dimutasi", 1, 10, 3, key="mut")
        mut = list(ch1)
        mut[mpos - 1] = "0" if mut[mpos - 1] == "1" else "1"
        mut = "".join(mut)
        y1, y2 = st.columns(2)
        y1.markdown("Sebelum")
        y1.markdown(bits(ch1, ring=mpos - 1), unsafe_allow_html=True)
        y2.markdown("Sesudah")
        y2.markdown(bits(mut, ring=mpos - 1), unsafe_allow_html=True)
        st.caption(f"Peluang mutasi per individu = {bp['pm']}. Mutasi menjaga keragaman populasi.")
        step(5, "Penggantian & kapan berhenti")
        gens_budget = (BUDGET - pop2) // pop2
        s2 = dsum.loc["M2"]
        cc = st.columns(3)
        kpi(cc[0], "Evaluasi per generasi", f"{pop2}", f"1 evaluasi untuk tiap anak (populasi {pop2})", "navy")
        kpi(cc[1], "Batas generasi karena anggaran", f"{gens_budget}", f"({BUDGET:,} − {pop2}) / {pop2}; maksimal {CFG['ga_max_gen']}", "ocean")
        kpi(cc[2], "Kenyataan (data)", f"{s2.iters_mean:.0f} generasi", f"{s2.calls_mean:.0f} evaluasi terpakai", "sunset")
        st.caption(f"Populasi lama + anak digabung, duplikat dibuang, {pop2} terbaik lanjut. GA berhenti lebih awal bila "
                   f"tidak membaik {CFG['ga_patience']} generasi berturut-turut, karena itu evaluasi terpakai lebih sedikit dari anggaran.")

    # ---------------- M3 ----------------
    with it[2]:
        bp = BEST[ds]["M3"]
        T0, beta, Nn = float(bp["T0"]), float(bp["beta"]), int(bp["N"])
        note(f"SA berjalan dari satu solusi acak dan mengubah satu bit per langkah. Parameter terbaik <i>(data)</i>: "
             f"T₀ = {T0:g}, β = {beta:g}, N = {Nn} langkah per suhu.")
        step(1, "Kriteria Metropolis: kapan solusi lebih buruk tetap diterima?")
        st.latex(r"P(\text{terima})=\begin{cases}1 & \Delta\ge 0\\ \exp(\Delta/T) & \Delta<0\end{cases}"
                 r"\qquad \Delta=\text{(akurasi baru − akurasi lama)}\times 100")
        s1, s2_ = st.columns([1, 1.3])
        dlt = s1.slider("Perubahan akurasi Δ (poin %)", -10.0, 2.0, -1.0, 0.1, key="dl")
        Tsel = s1.select_slider("Suhu T", options=[0.01, 0.1, 1, 5, 10, 50, 100], value=10, key="tsel")
        pacc = 1.0 if dlt >= 0 else math.exp(dlt / Tsel)
        s1.markdown(f"**Peluang diterima = {pacc * 100:.1f}%**")
        s1.progress(min(max(pacc, 0.0), 1.0))
        s1.caption("Suhu tinggi → hampir semua perubahan diterima (menjelajah bebas). Suhu rendah → hanya yang lebih baik diterima.")
        Tg = np.logspace(-2, 2, 120)
        fig = go.Figure()
        for dv, colr in zip([-0.5, -1, -2, -5], ["#2a9d8f", "#4c78a8", "#f58518", "#e63946"]):
            fig.add_trace(go.Scatter(x=Tg, y=np.exp(dv / Tg), name=f"Δ = {dv}", line=dict(color=colr)))
        fig.add_trace(go.Scatter(x=[Tsel], y=[pacc if dlt < 0 else 1], mode="markers", marker=dict(size=13, color="#1d3557"), name="pilihan Anda"))
        fig.update_layout(xaxis=dict(type="log", title="Suhu T"), yaxis_title="Peluang diterima", title="Peluang penerimaan vs suhu")
        with s2_:
            show(fig, 300, key="m3p")
        step(2, "Pendinginan suhu: T ← β × T sampai T ≤ T_min")
        Ts, T = [], T0
        while T > TMIN:
            Ts.append(T)
            T *= beta
        steps = len(Ts)
        evals = 1 + steps * Nn
        cut_step = (BUDGET - 1) // Nn
        stop_budget = evals > BUDGET
        st.latex(rf"T_k={T0:g}\times{beta:g}^k,\qquad \text{{langkah suhu}}=\left\lceil\frac{{\ln(T_{{min}}/T_0)}}{{\ln\beta}}\right\rceil={steps}")
        fig = go.Figure(go.Scatter(x=list(range(steps)), y=Ts, mode="lines", line=dict(color="#f58518", width=3)))
        if stop_budget:
            fig.add_vline(x=cut_step, line_dash="dash", line_color="#e63946", annotation_text="anggaran habis")
        fig.update_layout(yaxis=dict(type="log", title="Suhu T"), xaxis_title="Langkah suhu ke-k", title="Jadwal pendinginan")
        show(fig, 280, key="m3c")
        s3 = dsum.loc["M3"]
        cc = st.columns(3)
        kpi(cc[0], "Evaluasi jika sampai dingin", f"{evals:,}", f"1 + {steps} langkah × {Nn} iterasi", "navy")
        kpi(cc[1], "Anggaran", f"{BUDGET:,}", "habis lebih dulu" if stop_budget else "cukup sampai suhu T_min", "ocean")
        kpi(cc[2], "Kenyataan (data)", f"{s3.calls_mean:.0f} evaluasi", f"{s3.iters_mean:.0f} langkah suhu", "sunset")
        st.caption("Hitungan teoretis di atas sama dengan evaluasi yang benar-benar terpakai pada data, jadi alasan SA berhenti "
                   + ("adalah anggaran habis sebelum suhu cukup dingin." if stop_budget else "adalah suhu sudah mencapai T_min."))

    # ---------------- M4 ----------------
    with it[3]:
        bp = BEST[ds]["M4"]
        pop4, N4, T04, b4 = int(bp["pop"]), int(bp["N"]), float(bp["T0"]), float(bp["beta"])
        note(f"M4 = GA + SA. Setiap anak hasil crossover/mutasi <b>diperhalus oleh SA</b> sebanyak N langkah sebelum masuk seleksi. "
             f"Parameter terbaik <i>(data)</i>: populasi {pop4}, T₀ = {T04:g}, β = {b4:g}, N = {N4}.")
        step(1, "Alur satu generasi")
        st.markdown("""
`Seleksi roulette` → `Crossover + Mutasi` → `Evaluasi anak` → **`SA N langkah pada tiap anak`** → `Gabung dengan populasi lama, ambil yang terbaik`
""")
        step(2, "SA dipakai dengan suhu yang turun tiap generasi")
        st.latex(rf"T_{{gen}}={T04:g}\times{b4:g}^{{gen}}")
        gens4 = (BUDGET - pop4) // (pop4 * (1 + N4))
        rows = []
        for g in range(0, min(gens4 + 1, 12)):
            rows.append({"Generasi": g + 1, "Suhu T": round(T04 * b4 ** g, 2),
                         "Evaluasi kumulatif": pop4 + (g + 1) * pop4 * (1 + N4)})
        table(pd.DataFrame(rows))
        step(3, "Contoh keputusan SA pada suhu awal")
        ex = pd.DataFrame({"Perubahan akurasi Δ (poin)": [0.5, -0.5, -1.0, -3.0]})
        ex["Keputusan"] = ex["Perubahan akurasi Δ (poin)"].map(lambda d_: "Selalu diterima (lebih baik)" if d_ >= 0 else "Diterima dengan peluang")
        ex["Peluang diterima"] = ex["Perubahan akurasi Δ (poin)"].map(lambda d_: "100%" if d_ >= 0 else f"{math.exp(d_ / T04) * 100:.1f}%")
        st.caption(f"Pada T = T₀ = {T04:g}:")
        table(ex)
        step(4, "Mengapa generasinya jauh lebih sedikit dari GA biasa?")
        st.latex(rf"\text{{evaluasi per generasi}}=\text{{pop}}\times(1+N)={pop4}\times(1+{N4})={pop4 * (1 + N4)}")
        st.latex(rf"\text{{generasi}}\approx\left\lfloor\frac{{{BUDGET}-{pop4}}}{{{pop4 * (1 + N4)}}}\right\rfloor={gens4}")
        cc = st.columns(3)
        kpi(cc[0], "GA biasa (M2)", f"{BEST[ds]['M2']['pop']} eval/gen", f"≈ {dsum.loc['M2', 'iters_mean']:.0f} generasi (data)", "navy")
        kpi(cc[1], "Hibrida M4", f"{pop4 * (1 + N4)} eval/gen", f"{gens4} generasi (hitungan)", "ocean")
        kpi(cc[2], "Kenyataan M4 (data)", f"{dsum.loc['M4', 'iters_mean']:.0f} generasi", f"{dsum.loc['M4', 'calls_mean']:.0f} evaluasi terpakai", "sunset")
        st.caption("Trade-off hibridisasi: tiap individu diperhalus lebih intensif, tetapi jumlah generasi yang sempat berjalan lebih sedikit pada anggaran yang sama.")

    # ---------------- M5 ----------------
    with it[4]:
        bp = BEST[ds]["M5"]
        lam_b = float(bp["lam"])
        r5 = rep.loc["M5"]
        r1 = rep.loc["M1"]
        note(f"M5 memakai alur yang <b>sama persis dengan M4</b>. Satu-satunya beda: fungsi fitness diganti dengan modified fitness. "
             f"Parameter λ terbaik <i>(data)</i> = {lam_b:g}.")
        step(1, "Hitung CF dari satu hasil nyata (run representatif M5, data)")
        a5, n5 = float(r5.acc_cv), int(r5.n_sel)
        st.latex(rf"CF={lam_b:g}\times{a5:.4f}-(1-{lam_b:g})\times\frac{{{n5}}}{{{n_total}}}"
                 rf"={lam_b * a5:.4f}-{(1 - lam_b) * n5 / n_total:.4f}={lam_b * a5 - (1 - lam_b) * n5 / n_total:.4f}")
        st.caption(f"Cocok dengan nilai fitness tercatat M5: {float(r5.fitness):.4f}.")
        step(2, "Mengapa subset kecil bisa menang? Bandingkan dua kandidat")
        aA, rA = float(r1.acc_cv), 1.0
        aB, rB = a5, n5 / n_total
        lam_s = st.slider("λ", 0.50, 1.00, lam_b, 0.05, key="m5lam")
        cfA = lam_s * aA - (1 - lam_s) * rA
        cfB = lam_s * aB - (1 - lam_s) * rB
        k1, k2 = st.columns(2)
        kpi(k1, f"Kandidat A: semua fitur ({n_total})", f"CF = {cfA:.3f}", f"akurasi CV {pct(aA)} · penalti {(1 - lam_s) * rA:.3f}",
            "navy" if cfA >= cfB else "ocean")
        kpi(k2, f"Kandidat B: subset M5 ({n5} fitur)", f"CF = {cfB:.3f}", f"akurasi CV {pct(aB)} · penalti {(1 - lam_s) * rB:.3f}",
            "sunset" if cfB > cfA else "purple")
        win_txt = "B (subset kecil)" if cfB > cfA else "A (semua fitur)"
        st.markdown(f"**Pada λ = {lam_s:.2f}, pemenang menurut modified fitness: {win_txt}.** "
                    f"Menurut fitness akurasi saja (M2–M4): {'A' if aA > aB else ('B' if aB > aA else 'sama')}.")
        if aA > aB:
            lam_star = (rA - rB) / ((aA - aB) + (rA - rB))
            st.caption(f"Titik impas λ ≈ {lam_star:.2f}: untuk λ di bawah nilai ini subset kecil (B) unggul; di atasnya, akurasi lebih menentukan (A).")
        else:
            st.caption("Subset B tidak kalah akurasinya dari A dan lebih kecil, sehingga B menang pada semua λ.")
        step(3, "Peran λ")
        st.markdown(f"""
- **λ → 1**: modified fitness hampir sama dengan akurasi (M4). Subset cenderung besar.
- **λ lebih kecil**: penalti fitur makin berat. Subset makin kecil, akurasi bisa sedikit turun.
- Nilai CF pada λ berbeda **tidak bisa dibandingkan langsung**, karena itu pemilihan λ pada tuning memakai skor lain (lihat tab Modified Fitness).
""")


def tab_istilah():
    with card():
        ctitle("📖 Kamus istilah")
        st.markdown("""
- **Seleksi fitur**: memilih sebagian fitur yang paling berguna.
- **GA** (Genetic Algorithm): mencari solusi dengan "evolusi" populasi.
- **SA** (Simulated Annealing): mencari dengan perubahan kecil; solusi lebih buruk kadang diterima agar tidak macet.
- **Fitness**: skor yang dioptimasi algoritma.
- **Modified fitness (M5)**: `λ·Akurasi − (1−λ)·(fitur terpilih / total fitur)`; mendorong subset kecil.
- **Reduksi fitur**: persentase fitur yang dibuang.
- **CV**: cross-validation pada data latih.
- **Seed**: angka awal acak; banyak seed = uji stabilitas.
- **Data uji**: 20% data yang tidak dipakai saat optimasi.
- **Jaccard**: ukuran kesamaan dua subset fitur (irisan / gabungan).
- **AUC-ROC**: luas di bawah kurva ROC; 1 = pemisahan kelas sempurna, 0,5 = sama dengan menebak.
- **Hasil terbaik**: run (seed) dengan akurasi CV training tertinggi. **Rata-rata seed**: rata-rata seluruh seed.
""")


def page_tentang():
    hero("Tentang Metode", "Dataset, lima metode yang dibandingkan, dan ilustrasi perhitungannya",
         ["📋 Dataset", "🧮 Ilustrasi", "📖 Istilah"])
    t = st.tabs(["📋 Dataset & Metode", "🧮 Ilustrasi Perhitungan", "📖 Istilah"])
    with t[0]:
        tab_dataset()
    with t[1]:
        with card():
            tab_ilustrasi()
    with t[2]:
        tab_istilah()


# =====================================================================
# Routing
# =====================================================================
{"Beranda": page_beranda, "Hasil Eksperimen": page_hasil, "Analisis & Interpretasi": page_analisis,
 "Parameter": page_parameter, "Tentang Metode": page_tentang}[st.session_state.page]()
