"""
Dashboard hasil eksperimen: Hybrid GA-SA-SVM dengan Modified Fitness
untuk seleksi fitur (Breast Cancer Wisconsin & Ionosphere).

Jalankan lokal :  streamlit run app.py
"""
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# =====================================================================
# Konfigurasi halaman & gaya
# =====================================================================
st.set_page_config(page_title="Dashboard Seleksi Fitur GA–SA–SVM", page_icon="🧬", layout="wide",
                   initial_sidebar_state="expanded")

DATA_DIR = Path(__file__).parent / "data"

METHOD_NAMES = {"M1": "SVM (tanpa seleksi fitur)", "M2": "GA-SVM", "M3": "SA-SVM",
                "M4": "GA-SA-SVM", "M5": "GA-SA-SVM Modified"}
METHOD_LABEL = {"M1": "M1 · SVM", "M2": "M2 · GA-SVM", "M3": "M3 · SA-SVM",
                "M4": "M4 · GA-SA-SVM", "M5": "M5 · GA-SA-SVM Mod."}
# Identitas warna metode memakai spektrum gradasi teal → biru → violet → magenta.
METHOD_COLOR = {"M1": "#718096", "M2": "#20b9b0", "M3": "#3986e8", "M4": "#7958d8", "M5": "#c45bd9"}
METHOD_GRAD = {"M1": ("#66758c", "#aab5c5"), "M2": ("#16b8a6", "#55d6c2"), "M3": ("#3478eb", "#69b7f5"),
               "M4": ("#6550d5", "#a18af4"), "M5": ("#b34ed1", "#ed8ad9")}
LABEL_COLOR = {METHOD_LABEL[m]: c for m, c in METHOD_COLOR.items()}
GRADS = {"navy": ("#1d3557", "#457b9d"), "ocean": ("#2193b0", "#4fc3dc"), "purple": ("#5f5fc4", "#9b5de5"),
         "sunset": ("#f2784b", "#e63946"), "mint": ("#0f9b8e", "#43c59e")}
ALL_METHODS = list(METHOD_NAMES.keys())
PARAM_LABEL = {"C": "C (SVM)", "gamma": "γ (SVM)", "pop": "Ukuran populasi", "pc": "Prob. crossover",
               "pm": "Prob. mutasi", "T0": "Suhu awal T₀", "beta": "Faktor pendinginan β",
               "N": "Iterasi per suhu N", "lam": "Bobot λ"}

st.markdown("""
<style>
:root {
    --ink: #172033;
    --muted: #667085;
    --line: #e7ebf2;
    --surface: #ffffff;
    --accent: #3867d6;
    --teal: #159a91;
}
.stApp {
    background: #f5f7fb;
    color: var(--ink);
}
.block-container {
    max-width: 1480px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}
section[data-testid="stSidebar"] > div:first-child {
    background: #111c32;
}
section[data-testid="stSidebar"] * {
    color: #edf2fb;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label {
    color: #edf2fb !important;
}
section[data-testid="stSidebar"] [data-testid="stExpander"] {
    border: 1px solid rgba(255,255,255,.16);
    border-radius: 12px;
}
.stTabs [data-baseweb="tab-list"] {
    gap: 5px;
    border-bottom: 1px solid var(--line);
    flex-wrap: wrap;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 9px 9px 0 0;
    padding: 10px 14px;
    color: #667085;
    font-weight: 600;
}
.stTabs [aria-selected="true"] {
    color: #234da8 !important;
    background: linear-gradient(100deg, rgba(32,185,176,.16), rgba(57,134,232,.14), rgba(121,88,216,.16));
}
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] {
    background: var(--accent);
}
.hero {
    background: linear-gradient(112deg, #302779 0%, #315c9b 42%, #159d9c 76%, #7958d8 100%);
    padding: 30px 34px;
    border-radius: 18px;
    margin-bottom: 22px;
    box-shadow: 0 10px 28px rgba(20,33,61,.13);
}
.hero .t {
    color: #fff;
    font-size: clamp(1.55rem, 2.8vw, 2.15rem);
    font-weight: 800;
    letter-spacing: -.035em;
    line-height: 1.2;
}
.hero .s {
    color: #dce7f7;
    font-size: 1rem;
    margin-top: 9px;
    max-width: 850px;
    line-height: 1.6;
}
.hero .tag {
    display: inline-block;
    background: rgba(255,255,255,.12);
    border: 1px solid rgba(255,255,255,.18);
    color: #f5f8ff;
    border-radius: 7px;
    padding: 5px 10px;
    margin: 14px 6px 0 0;
    font-size: .78rem;
}
.kpi, .mcard {
    background: #fff !important;
    color: var(--ink) !important;
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 17px 18px;
    height: 100%;
    box-shadow: 0 3px 12px rgba(16,24,40,.045);
}
.kpi {
    border-top: 3px solid var(--accent);
}
.kpi .l, .mcard .n {
    color: #667085;
    font-size: .74rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: .055em;
}
.kpi .v, .mcard .v {
    color: #172033;
    font-size: 1.8rem;
    font-weight: 800;
    line-height: 1.3;
    margin: 5px 0;
    overflow-wrap: anywhere;
}
.kpi .s, .mcard .s {
    color: #667085;
    font-size: .8rem;
    line-height: 1.45;
}
.mcard {
    border-left: 3px solid var(--accent);
    padding: 14px 15px;
}
.sec {
    margin: 1.5rem 0 .25rem 0;
}
.sec span {
    color: #172033;
    font-size: 1.25rem;
    font-weight: 750;
    letter-spacing: -.02em;
}
.secsub {
    color: #667085;
    font-size: .9rem;
    margin-bottom: .65rem;
    line-height: 1.5;
}
.note {
    border: 1px solid #dbe5f5;
    border-left: 4px solid #3867d6;
    background: #eef4ff;
    color: #26344d;
    padding: 12px 15px;
    border-radius: 10px;
    margin: 10px 0 14px 0;
    font-size: .91rem;
    line-height: 1.6;
}
.note.warn {
    border-color: #f0dfb7;
    border-left-color: #d99a24;
    background: #fff8e9;
    color: #59431d;
}
.note.good {
    border-color: #cce9e3;
    border-left-color: #159a91;
    background: #edfaf7;
    color: #174d48;
}
.chip {
    display: inline-block;
    padding: 5px 10px;
    margin: 3px;
    border-radius: 7px;
    background: #edf2fa;
    color: #344563;
    font-size: .8rem;
}
.mtag {
    display: inline-block;
    padding: 3px 9px;
    border-radius: 6px;
    color: #fff;
    font-weight: 700;
    font-size: .8rem;
}
.bit {
    display: inline-block;
    width: 30px;
    height: 30px;
    line-height: 30px;
    text-align: center;
    border-radius: 7px;
    margin: 2px;
    font-weight: 800;
    color: #fff;
    font-family: monospace;
}
.step {
    display: inline-flex;
    width: 26px;
    height: 26px;
    align-items: center;
    justify-content: center;
    border-radius: 8px;
    color: #fff;
    font-weight: 800;
    margin-right: 8px;
    background: #3867d6;
}
div[data-testid="stDataFrame"], div[data-testid="stPlotlyChart"] {
    border-radius: 12px;
}
div[data-testid="stDownloadButton"] button {
    border-radius: 9px;
}
hr {
    border-color: var(--line);
}
</style>
""", unsafe_allow_html=True)


# =====================================================================
# Helper
# =====================================================================
def show(fig, height=None, key=None):
    """Tampilkan grafik Plotly (kompatibel lintas versi Streamlit)."""
    if height:
        fig.update_layout(height=height)
    fig.update_layout(
        template="plotly_white",
        margin=dict(l=12, r=12, t=48, b=12),
        legend_title_text="",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#344054", size=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title_font=dict(size=15, color="#172033"),
        hoverlabel=dict(bgcolor="#172033", font_color="#ffffff"),
    )
    fig.update_xaxes(showgrid=False, linecolor="#e7ebf2", tickfont=dict(color="#667085"))
    fig.update_yaxes(gridcolor="#edf0f5", zerolinecolor="#e7ebf2", tickfont=dict(color="#667085"))
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key=key)


def table(df, **kw):
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)


def kpi(col, label, value, sub="", grad="navy"):
    # Kartu angka dibuat netral agar nilai utama lebih mudah dibaca.
    accents = {"navy": "#3867d6", "ocean": "#159a91", "purple": "#7656c9",
               "sunset": "#d97736", "mint": "#159a91"}
    accent = accents.get(grad, "#3867d6")
    col.markdown(f'<div class="kpi" style="border-top-color:{accent}">'
                 f'<div class="l">{label}</div><div class="v">{value}</div><div class="s">{sub}</div></div>',
                 unsafe_allow_html=True)


def mcard(col, m, value, sub):
    accent = METHOD_COLOR[m]
    col.markdown(f'<div class="mcard" style="border-left-color:{accent}">'
                 f'<div class="n">{METHOD_LABEL[m]}</div><div class="v">{value}</div><div class="s">{sub}</div></div>',
                 unsafe_allow_html=True)


def section(title, sub=""):
    st.markdown(f'<div class="sec"><span>{title}</span></div>'
                + (f'<div class="secsub">{sub}</div>' if sub else ""), unsafe_allow_html=True)


def note(text, kind=""):
    st.markdown(f'<div class="note {kind}">{text}</div>', unsafe_allow_html=True)


def step(n, text):
    st.markdown(f'<span class="step">{n}</span><b>{text}</b>', unsafe_allow_html=True)


def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


def lab(m):
    return METHOD_LABEL[m]


def bits(s, colors=None, ring=None):
    """Render kromosom biner sebagai kotak berwarna."""
    out = []
    for i, ch in enumerate(s):
        bg = colors[i] if colors else ("#2a9d8f" if ch == "1" else "#9aa5b1")
        ol = "outline:3px solid #ffd166;" if ring is not None and i == ring else ""
        out.append(f'<span class="bit" style="background:{bg};{ol}">{ch}</span>')
    return "".join(out)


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

# =====================================================================
# Sidebar
# =====================================================================
with st.sidebar:
    st.markdown("## 🧬 GA–SA–SVM")
    st.caption("Ringkasan hasil eksperimen dan evaluasi model")
    ds = st.radio("📂 Dataset", list(INFO.keys()), help="Mengatur dataset yang ditampilkan di semua tab.")
    st.divider()
    info = INFO[ds]
    st.markdown(f"**{ds}**")
    st.caption(f"{info['n_observations']} data · {info['n_features']} fitur · kelas positif: {info['positive_class']}")
    st.caption(f"Latih/uji: {info['n_train']}/{info['n_test']} · {CFG['n_folds']}-fold CV · "
               f"{CFG['n_seeds']} seed · anggaran {BUDGET:,} evaluasi")
    with st.expander("📖 Kamus istilah"):
        st.markdown("""
- **Fitur**: kolom/variabel yang dipakai model untuk membuat prediksi.
- **Seleksi fitur**: memilih fitur yang paling membantu, lalu mengabaikan fitur lainnya.
- **GA (Genetic Algorithm)**: algoritma pencarian yang mengembangkan kumpulan kandidat solusi.
- **SA (Simulated Annealing)**: algoritma pencarian yang mencoba perubahan bertahap; sesekali menerima solusi yang lebih buruk agar pencarian tidak mudah terjebak.
- **Fitness**: skor untuk menilai seberapa baik suatu kandidat solusi.
- **Modified fitness (M5)**: skor yang mempertimbangkan akurasi sekaligus memberi penalti jika terlalu banyak fitur dipakai.
- **Reduksi fitur**: persentase fitur awal yang berhasil dikurangi.
- **CV (cross-validation)**: cara menguji model pada beberapa pembagian data latih.
- **Seed**: pengatur proses acak. Beberapa seed membantu melihat apakah hasil pencarian konsisten.
- **Data uji**: bagian data yang disimpan untuk menilai hasil akhir, bukan untuk mencari parameter.
""")

dsum = SUMM[SUMM.dataset == ds].set_index("method")
druns = RUNS[RUNS.dataset == ds].copy()
druns["label"] = druns["method"].map(lab)
n_total, n_test = info["n_features"], info["n_test"]
rep = druns[druns.is_representative].set_index("method")      # run representatif tiap metode

# =====================================================================
# Hero
# =====================================================================
st.markdown(f"""
<div class="hero">
  <div class="t">Seleksi Fitur dengan GA–SA–SVM</div>
  <div class="s">Apakah model dapat menghasilkan prediksi yang baik dengan menggunakan lebih sedikit fitur? Dashboard ini membandingkan lima pendekatan untuk menjawab pertanyaan tersebut.</div>
  <span class="tag">Dataset aktif: {ds}</span><span class="tag">5 metode</span>
  <span class="tag">{CFG['n_seeds']} seed per metode</span><span class="tag">Modified fitness (λ)</span>
</div>
""", unsafe_allow_html=True)

st.markdown(
    "<div style='color:#667085;font-size:.9rem;margin:0 0 14px 2px;'>"
    "Mulai dari <b>Ikhtisar</b> untuk melihat hasil utama. Buka tab lain untuk memahami data, "
    "cara kerja algoritma, perbandingan model, dan pengujian statistik."
    "</div>",
    unsafe_allow_html=True,
)

tabs = st.tabs(["🏠 Ringkasan", "📋 Dataset & Metode", "🧮 Ilustrasi Perhitungan", "🏆 Perbandingan", "⏱️ Efisiensi",
                "⚖️ Modified Fitness", "🔧 Tuning & Parameter", "📐 Uji Statistik", "🔬 Analisis Sensitivitas",
                "📁 Data"])

# =====================================================================
# TAB 1 — Ringkasan
# =====================================================================
with tabs[0]:
    base = dsum.loc["M1"]
    cand = dsum.loc[["M2", "M3", "M4", "M5"]]
    best_m = cand["test_acc_mean"].idxmax()
    red_m = cand["reduction_pct_mean"].idxmax()

    c = st.columns(4)
    kpi(c[0], "Acuan M1 · semua fitur", pct(base.test_acc_mean), f"Akurasi data uji · {n_total} fitur", "navy")
    kpi(c[1], "Akurasi tertinggi · M2–M5", pct(cand.loc[best_m, "test_acc_mean"]), lab(best_m), "ocean")
    kpi(c[2], "Pengurangan fitur terbesar", f"{cand.loc[red_m, 'reduction_pct_mean']:.0f}%",
        f"{lab(red_m)} · rata-rata {cand.loc[red_m, 'n_sel_mean']:.1f} dari {n_total} fitur", "purple")
    kpi(c[3], "Akurasi pada fitur paling ringkas", pct(cand.loc[red_m, "test_acc_mean"]),
        f"selisih {(cand.loc[red_m, 'test_acc_mean'] - base.test_acc_mean) * 100:+.1f} poin vs M1", "sunset")

    section("Ringkasan kinerja setiap metode", "Bandingkan ketepatan prediksi dan banyaknya fitur yang digunakan.")
    cols = st.columns(5)
    for i, m in enumerate(ALL_METHODS):
        r = dsum.loc[m]
        mcard(cols[i], m, pct(r.test_acc_mean), f"{r.n_sel_mean:.1f} fitur · reduksi {r.reduction_pct_mean:.0f}%")

    left, right = st.columns(2)
    with left:
        d = dsum.reset_index()
        d["label"] = d["method"].map(lab)
        fig = px.bar(d, x="label", y=d["test_acc_mean"] * 100, color="label", color_discrete_map=LABEL_COLOR,
                     text=(d["test_acc_mean"] * 100).round(1), title="Ketepatan prediksi pada data uji (%)")
        fig.update_traces(textposition="outside", marker_line_width=0, opacity=0.94)
        fig.update_layout(showlegend=False, xaxis_title="", yaxis=dict(title="", range=[max(0, d["test_acc_mean"].min() * 100 - 8), 100]))
        show(fig, 360)
    with right:
        fig = px.bar(d, x="label", y="n_sel_mean", color="label", color_discrete_map=LABEL_COLOR,
                     text=d["n_sel_mean"].round(1), title=f"Banyak fitur yang digunakan (dari {n_total})")
        fig.update_traces(textposition="outside", marker_line_width=0, opacity=0.94)
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="")
        show(fig, 360)

    section("Sekilas tentang fitness modifikasi (M5)", "M5 mencari keseimbangan antara hasil prediksi yang baik dan jumlah fitur yang lebih sedikit.")
    lam5 = BEST[ds]["M5"]["lam"]
    r5 = dsum.loc["M5"]
    ratio5 = r5.n_sel_mean / n_total
    acc_term, pen_term = lam5 * r5.acc_cv_mean, (1 - lam5) * ratio5
    a, b = st.columns([1, 1.15])
    with a:
        st.latex(r"CF_\lambda(S)=\lambda\cdot Acc_{CV}-(1-\lambda)\cdot\frac{|S|}{|F|}")
        k = st.columns(3)
        kpi(k[0], "Suku akurasi", f"{acc_term:.3f}", f"λ × Acc = {lam5} × {r5.acc_cv_mean:.3f}", "mint")
        kpi(k[1], "Penalti fitur", f"−{pen_term:.3f}", f"(1−λ) × {r5.n_sel_mean:.1f}/{n_total} = {1 - lam5:.1f} × {ratio5:.2f}", "sunset")
        kpi(k[2], "Nilai CF M5", f"{acc_term - pen_term:.3f}", f"λ terpilih = {lam5}", "purple")
        st.markdown("")
        note("Semakin sedikit fitur yang digunakan, semakin kecil penalti jumlah fiturnya. M5 berusaha memperoleh nilai CF tertinggi dengan tetap menjaga akurasi, "
             "yaitu akurasi tetap baik <b>dan</b> fitur sedikit. Detail dan simulasi λ ada di tab <b>⚖️ Modified Fitness</b>.")
    with b:
        colname = f"cf_lam{lam5}"
        cf = druns.groupby("method")[colname].mean().reindex(ALL_METHODS).reset_index()
        cf["label"] = cf["method"].map(lab)
        fig = px.bar(cf, x="label", y=colname, color="label", color_discrete_map=LABEL_COLOR,
                     text=cf[colname].round(3), title=f"Nilai CF semua metode pada λ = {lam5}")
        fig.update_traces(textposition="outside", marker_line_width=0, opacity=0.94)
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="",
                          yaxis_range=[max(0, cf[colname].min() - 0.15), cf[colname].max() + 0.08])
        show(fig, 330)
        st.caption("Nilai CF untuk M1–M4 dihitung ulang menggunakan akurasi CV dan jumlah fitur masing-masing agar dapat dibandingkan dengan M5 pada nilai λ yang sama.")

    diff = cand.loc[best_m, "test_acc_mean"] - base.test_acc_mean
    note(f"<b>Catatan:</b> data uji hanya {n_test} sampel, jadi <b>1 sampel ≈ {100 / n_test:.1f} poin akurasi</b>. "
         f"Akurasi tertinggi M2–M5 ({lab(best_m)}) selisih {diff * 100:+.1f} poin ≈ {diff * n_test:+.1f} sampel dari baseline M1. "
         f"Selisih sekecil itu belum tentu berarti satu metode lebih baik.", "warn")

# =====================================================================
# TAB 2 — Dataset & Metode
# =====================================================================
with tabs[1]:
    section(f"Dataset: {ds}")
    c = st.columns(4)
    kpi(c[0], "Jumlah data", f"{info['n_observations']}", f"{info['n_train']} latih · {info['n_test']} uji", "navy")
    kpi(c[1], "Jumlah fitur", f"{info['n_features']}", "fitur numerik", "ocean")
    kpi(c[2], "Kelas positif", info["positive_class"], f"kelas: {', '.join(info['class_names'])}", "purple")
    kpi(c[3], "Ruang kombinasi", f"2^{info['n_features']}", f"≈ {2 ** info['n_features']:.1e} subset fitur", "sunset")
    a, b = st.columns(2)
    with a:
        fig = go.Figure(go.Pie(labels=info["class_names"], values=info["class_counts"], hole=.55,
                               marker=dict(colors=["#20b9b0", "#7958d8"], line=dict(color="#ffffff", width=3)), textinfo="label+percent"))
        fig.update_layout(title="Distribusi kelas (seluruh data)", showlegend=False)
        show(fig, 310)
    with b:
        dfc = pd.DataFrame({"Kelas": info["class_names"] * 2, "Himpunan": ["Latih"] * 2 + ["Uji"] * 2,
                            "Jumlah": info["train_class_counts"] + info["test_class_counts"]})
        fig = px.bar(dfc, x="Himpunan", y="Jumlah", color="Kelas", barmode="stack", text="Jumlah",
                     color_discrete_sequence=["#457b9d", "#e76f51"], title="Pembagian latih/uji (stratified 80:20)")
        show(fig, 310)
    with st.expander(f"Daftar {n_total} fitur"):
        st.markdown("".join(f'<span class="chip">{f}</span>' for f in info["features"]), unsafe_allow_html=True)

    section("Lima pendekatan yang diuji")
    table(pd.DataFrame([
        ["M1", "SVM tanpa seleksi fitur", "Acuan: seluruh fitur digunakan", "—"],
        ["M2", "GA–SVM", "Algoritma genetika memilih kombinasi fitur", "Akurasi CV"],
        ["M3", "SA–SVM", "Simulated Annealing mencari kombinasi fitur", "Akurasi CV"],
        ["M4", "GA–SA–SVM", "GA membentuk kandidat, lalu SA memperbaikinya", "Akurasi CV"],
        ["M5", "GA–SA–SVM Modified", "Hibrida yang juga memberi penalti pada jumlah fitur", "λ·Akurasi − (1−λ)·|S|/|F|"],
    ], columns=["Kode", "Metode", "Cara kerja", "Fitness"]))

    section("Alur eksperimen")
    st.markdown(f"""
1. **Split** data 80:20 (stratified); data uji tidak disentuh saat optimasi.
2. **Standardisasi** di-fit hanya pada data latih tiap fold, jadi tidak ada kebocoran data.
3. **Random Search** ({CFG['tune_trials']} percobaan × {CFG['tune_evals']:,} evaluasi) memilih parameter SVM, GA, SA (dan λ untuk M5) memakai {CFG['n_folds']}-fold CV pada data latih.
4. **Run final**: tiap metode dijalankan pada {CFG['n_seeds']} seed dengan anggaran sama ({BUDGET:,} evaluasi fitness).
5. **Evaluasi** subset terbaik pada data uji: Accuracy, Precision, Recall, F1, confusion matrix.
""")

# =====================================================================
# TAB 3 — Ilustrasi perhitungan
# =====================================================================
with tabs[2]:
    section("🧮 Memahami cara kerja setiap metode",
            "Pilih metode di bawah. Angka bertanda <i>(data)</i> diambil dari hasil eksperimen; contoh bit/fitness kecil adalah ilustrasi.")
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
        g1.caption("Nilai K mendekati 1 berarti dua data makin mirip; mendekati 0 berarti makin berbeda. γ yang lebih besar membuat penurunan kemiripan terjadi lebih cepat saat jarak bertambah.")
        xs = np.linspace(0, 10, 200)
        fig = go.Figure()
        for gv, colr in zip([0.001, 0.01, 0.1, 1.0], ["#4c78a8", "#2a9d8f", "#f58518", "#e63946"]):
            fig.add_trace(go.Scatter(x=xs, y=np.exp(-gv * xs ** 2), name=f"γ = {gv:g}", line=dict(color=colr, width=3 if gv == gam else 1.5),
                                     opacity=1 if gv == gam else .45))
        fig.add_trace(go.Scatter(x=[dist], y=[kval], mode="markers", marker=dict(size=13, color="#1d3557"), name="titik Anda"))
        fig.update_layout(xaxis_title="Jarak", yaxis_title="K (kemiripan)", title="Bentuk kernel RBF")
        with g2:
            show(fig, 300, key="m1k")
        st.caption(f"C mengatur seberapa besar model memberi penalti pada kesalahan data latih. C besar lebih ketat terhadap kesalahan, sedangkan C kecil memberi toleransi lebih besar. "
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
        fv = [fc[i].slider(f"Skor kandidat {i + 1}", 0.85, 1.00, v, 0.01, key=f"rw{i}")
              for i, v in enumerate([0.96, 0.94, 0.97, 0.93])]
        fa = np.array(fv)
        w = fa - fa.min() + 1e-6
        pr = w / w.sum()
        st.latex(r"w_i=f_i-\min(f)+10^{-6},\qquad p_i=\frac{w_i}{\sum_j w_j}")
        rt = pd.DataFrame({"Individu": [1, 2, 3, 4], "Fitness": fa, "Bobot w": w.round(4), "Peluang p": (pr * 100).round(1)})
        t1, t2 = st.columns([1, 1.3])
        with t1:
            table(rt.rename(columns={"Peluang p": "Peluang (%)"}))
            st.caption("Skor diubah menjadi bobot positif. Kandidat dengan skor lebih tinggi memperoleh peluang terpilih yang lebih besar.")
        with t2:
            fig = px.bar(rt, x="Individu", y="Peluang p", text=rt["Peluang p"].map(lambda v: f"{v:.1f}%"),
                         color_discrete_sequence=["#4c78a8"])
            fig.update_traces(textposition="outside", marker_line_width=0, opacity=0.94)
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
        s1.caption("Saat suhu tinggi, SA lebih mudah menerima perubahan meskipun hasilnya sedikit lebih buruk. Saat suhu turun, peluang menerima perubahan yang lebih buruk ikut mengecil.")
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

# =====================================================================
# TAB 4 — Perbandingan
# =====================================================================
with tabs[3]:
    section("🏆 Perbandingan hasil prediksi pada data uji")
    keys = ["test_acc", "test_precision", "test_recall", "test_f1"]
    names = ["Akurasi", "Presisi", "Recall", "F1-score"]
    metric_gradient = ["#20b9b0", "#3986e8", "#7958d8", "#d46bd3"]
    rows = [{"Metrik": n_, "Metode": lab(m), "Nilai": dsum.loc[m, f"{k}_mean"] * 100}
            for m in ALL_METHODS for k, n_ in zip(keys, names)]
    mdf = pd.DataFrame(rows)
    fig = px.bar(mdf, x="Metrik", y="Nilai", color="Metode", barmode="group", color_discrete_map=LABEL_COLOR,
                 text=mdf["Nilai"].round(1), title="Ukuran kinerja klasifikasi setiap metode (%)")
    fig.update_traces(marker_line_width=0, opacity=0.94)
    fig.update_traces(textposition="outside", textfont_size=10)
    fig.update_layout(xaxis_title="", yaxis=dict(title="", range=[max(0, mdf["Nilai"].min() - 8), 102]))
    show(fig, 420)

    tbl = []
    for m in ALL_METHODS:
        r = dsum.loc[m]
        tbl.append({"Metode": lab(m), "Accuracy (%)": round(r.test_acc_mean * 100, 1), "Precision (%)": round(r.test_precision_mean * 100, 1),
                    "Recall (%)": round(r.test_recall_mean * 100, 1), "F1 (%)": round(r.test_f1_mean * 100, 1),
                    "Fitur terpilih": round(r.n_sel_mean, 1), "Reduksi (%)": round(r.reduction_pct_mean, 1)})
    table(pd.DataFrame(tbl))
    best_acc_method = dsum["test_acc_mean"].idxmax()
    fewest_method = dsum.loc[dsum.index != "M1", "n_sel_mean"].idxmin()
    st.markdown(
        f"**Cara membaca hasil:** {lab(best_acc_method)} memiliki rata-rata akurasi uji tertinggi. "
        f"Sementara itu, {lab(fewest_method)} menggunakan fitur paling sedikit di antara metode seleksi. "
        "Keduanya belum tentu metode yang sama; pilihan terbaik bergantung pada apakah prioritas utama adalah ketepatan prediksi atau model yang lebih ringkas."
    )

    section("Matriks kebingungan (confusion matrix)", "Contoh hasil prediksi dari satu run representatif untuk setiap metode.")
    cn = info["class_names"]
    cols = st.columns(5)
    for i, m in enumerate(ALL_METHODS):
        r = rep.loc[m]
        tn, fp, fn, tp = int(r.tn), int(r.fp), int(r.fn), int(r.tp)
        mx = max(tn, tp, 1)
        mxe = max(fp, fn, 1)
        zc = lambda v: 0.35 + 0.65 * v / mx                      # sel benar: teal
        ze = lambda v: 0.0 if v == 0 else -(0.4 + 0.6 * v / mxe)   # sel salah: merah
        z = [[zc(tn), ze(fp)], [ze(fn), zc(tp)]]
        fig = go.Figure(go.Heatmap(z=z, x=cn, y=cn, zmin=-1, zmax=1, showscale=False, xgap=4, ygap=4, hoverinfo="skip",
                                   colorscale=[[0, "#e63946"], [0.5, "#eef2f6"], [1, "#1f8a7d"]]))
        for (yi, xi, v, zz) in [(0, 0, tn, z[0][0]), (0, 1, fp, z[0][1]), (1, 0, fn, z[1][0]), (1, 1, tp, z[1][1])]:
            fig.add_annotation(x=cn[xi], y=cn[yi], text=f"<b>{v}</b>", showarrow=False,
                               font=dict(size=24, color="#fff" if abs(zz) > 0.45 else "#1d3557"))
        fig.update_layout(title=dict(text=f"<b>{m}</b> · acc {r.test_acc * 100:.1f}%", x=0.5, font=dict(size=14)),
                          xaxis=dict(title="Prediksi", side="bottom", tickfont=dict(size=11)),
                          yaxis=dict(title="Aktual", autorange="reversed", tickfont=dict(size=11)),
                          margin=dict(l=10, r=10, t=50, b=10))
        with cols[i]:
            show(fig, 280, key=f"cm{i}")
    st.caption(f"Hijau kebiruan = prediksi benar, merah = prediksi salah. Kotak kiri bawah (FN) menunjukkan kasus {info['positive_class']} yang terlewat; "
               f"kanan-atas (FP) = salah alarm.")

# =====================================================================
# TAB 5 — Efisiensi
# =====================================================================
with tabs[4]:
    section("⏱️ Waktu komputasi dan proses pencarian")
    note(f"Semua metode diberi batas <b>{BUDGET:,} evaluasi fitness</b>, tetapi pemakaian nyatanya berbeda: GA bisa berhenti lebih awal, "
         "SA berhenti saat suhu habis, dan hibrida (M4/M5) memakai banyak evaluasi per generasi sehingga generasinya sedikit.")
    es = dsum.reset_index()
    es = es[es.method != "M1"].copy()
    es["label"] = es["method"].map(lab)
    specs = [("calls_mean", "Evaluasi fitness terpakai"), ("iters_mean", "Iterasi (generasi GA / langkah suhu SA)"),
             ("time_s_mean", "Waktu komputasi (detik)")]
    cols = st.columns(3)
    for i, (mc, title) in enumerate(specs):
        fig = px.bar(es, x="label", y=mc, color="label", color_discrete_map=LABEL_COLOR,
                     text=es[mc].round(0 if mc != "time_s_mean" else 1), title=title)
        fig.update_traces(textposition="outside", marker_line_width=0, opacity=0.94)
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="", title_font_size=14)
        with cols[i]:
            show(fig, 330, key=f"eff{i}")

    section("Kurva konvergensi", "Garis yang naik lebih cepat menunjukkan metode lebih cepat menemukan kombinasi fitur dengan akurasi CV yang tinggi.")
    cv = CONV[(CONV.dataset == ds) & (CONV.method != "M1")]
    fig = go.Figure()
    for m in ["M2", "M3", "M4", "M5"]:
        g = cv[cv.method == m].groupby("evals")["best_acc_cv"].mean().reset_index()
        # Garis tebal dengan warna spektrum membuat tiap metode mudah dibedakan.
        fig.add_trace(go.Scatter(x=g["evals"], y=g["best_acc_cv"] * 100, mode="lines", name=lab(m),
                                 line=dict(color=METHOD_COLOR[m], width=3.5),
                                 connectgaps=True))
    fig.add_hline(y=dsum.loc["M1", "acc_cv_mean"] * 100, line_dash="dash", line_color=METHOD_COLOR["M1"],
                  annotation_text="M1 (semua fitur)", annotation_position="bottom right")
    fig.update_layout(xaxis_title="Jumlah evaluasi fitness", yaxis_title="Akurasi CV terbaik (%)")
    show(fig, 400)

# =====================================================================
# TAB 6 — Modified fitness
# =====================================================================
with tabs[5]:
    section("⚖️ Fitness modifikasi: menyeimbangkan akurasi dan jumlah fitur")
    st.latex(r"CF_\lambda(S)=\lambda\cdot Acc_{CV}(S)-(1-\lambda)\cdot\frac{|S|}{|F|}")
    note("<b>λ besar</b> → mengutamakan akurasi. <b>λ kecil</b> → penalti jumlah fitur lebih berat, subset makin kecil. "
         "Nilai CF pada λ berbeda <b>tidak bisa dibandingkan langsung</b> (λ kecil otomatis menghasilkan angka lebih rendah).")

    section("🎚️ Simulasi: nilai CF semua metode untuk λ pilihan Anda")
    lam = st.slider("λ", 0.50, 1.00, 0.70, 0.05)
    dd = druns.copy()
    dd["cf"] = lam * dd["acc_cv"] - (1 - lam) * dd["n_sel"] / dd["n_total"]
    g = dd.groupby("method").agg(cf=("cf", "mean"), acc=("acc_cv", "mean"), nsel=("n_sel", "mean")).reset_index()
    g["label"] = g["method"].map(lab)
    g = g.sort_values("cf", ascending=False)
    win = g.iloc[0]
    a, b = st.columns([1.5, 1])
    with a:
        fig = px.bar(g, x="label", y="cf", color="label", color_discrete_map=LABEL_COLOR, text=g["cf"].round(3),
                     title=f"CF pada λ = {lam:.2f}")
        fig.update_traces(textposition="outside", marker_line_width=0, opacity=0.94)
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="CF",
                          yaxis_range=[max(0, g["cf"].min() - 0.15), g["cf"].max() + 0.08])
        show(fig, 370)
    with b:
        st.markdown(f"**Pemenang pada λ = {lam:.2f}:** <span class='mtag' style='background:{METHOD_COLOR[win.method]}'>"
                    f"{lab(win.method)}</span>", unsafe_allow_html=True)
        t = g[["label", "cf", "acc", "nsel"]].copy()
        t.columns = ["Metode", "CF", "Akurasi CV (%)", "Fitur"]
        t["CF"], t["Akurasi CV (%)"], t["Fitur"] = t["CF"].round(3), (t["Akurasi CV (%)"] * 100).round(1), t["Fitur"].round(1)
        table(t)
        st.caption("Geser λ ke kiri untuk memberi bobot lebih besar pada pengurangan fitur. Geser ke kanan untuk lebih mengutamakan akurasi.")
    note(f"Random Search memilih λ = <b>{BEST[ds]['M5']['lam']}</b> untuk M5 pada dataset ini. Pemilihan memakai skor tuning "
         f"<i>(akurasi CV dengan tie-break jumlah fitur)</i>, bukan nilai CF, karena CF tidak sebanding antar-λ. "
         f"Skor tuning ini bukan modified fitness.", "good")

# =====================================================================
# TAB 7 — Tuning & parameter
# =====================================================================
with tabs[6]:
    section("🔧 Pengaturan terbaik dari Random Search")
    pb = pd.DataFrame(BEST[ds]).T
    pb.index = [lab(m) for m in pb.index]
    pb = pb.rename(columns=PARAM_LABEL).reset_index().rename(columns={"index": "Metode"})
    pb = pb.apply(lambda col: col.map(lambda v: "–" if pd.isna(v) else (f"{v:g}" if isinstance(v, (int, float)) else v)))
    table(pb)
    st.caption(f"{CFG['tune_trials']} percobaan acak per metode · {CFG['tune_evals']:,} evaluasi per percobaan · seed tuning {CFG['tune_seed']}.")

    section("Bagaimana perubahan parameter berkaitan dengan hasil?")
    c = st.columns(3)
    pm_ = c[0].selectbox("Metode", ["M2", "M3", "M4", "M5"], format_func=lab)
    pa = PARAM[(PARAM.dataset == ds) & (PARAM.method == pm_)]
    plist = list(dict.fromkeys(pa["parameter"]))
    par = c[1].selectbox("Parameter", plist, format_func=lambda p: PARAM_LABEL.get(p, p))
    ycol = c[2].selectbox("Ditampilkan", ["tuning_score_mean", "acc_cv_mean", "n_sel_mean", "time_s_mean"],
                          format_func={"tuning_score_mean": "Skor tuning", "acc_cv_mean": "Akurasi CV",
                                       "n_sel_mean": "Jumlah fitur", "time_s_mean": "Waktu (detik)"}.get)
    pp = pa[pa.parameter == par].sort_values("value")
    fig = px.bar(pp, x=pp["value"].astype(str), y=ycol, text=pp["n_trials"].map(lambda n: f"n={n}"),
                 color_discrete_sequence=[METHOD_COLOR[pm_]])
    fig.update_traces(textposition="outside", marker_line_width=0, opacity=0.94)
    fig.update_layout(xaxis_title=PARAM_LABEL.get(par, par), yaxis_title="",
                      title=f"{lab(pm_)}: rata-rata per nilai {PARAM_LABEL.get(par, par)}")
    show(fig, 360)
    note("Jumlah percobaan Random Search terbatas dan beberapa parameter dapat berubah bersamaan. Karena itu, grafik ini menunjukkan "
         "<b>kecenderungan</b>, bukan efek sebab-akibat murni. <i>n</i> = banyak percobaan yang memakai nilai itu.", "warn")

# =====================================================================
# TAB 8 — Uji statistik
# =====================================================================
with tabs[7]:
    section("📐 Apakah perbedaan hasil cukup kuat secara statistik?")
    note("Uji yang dipakai: <b>Mann–Whitney U</b> dengan <b>koreksi Holm</b> untuk perbandingan berganda. "
         "M1 tidak diuji karena hanya 1 run (deterministik).")
    mt_ = st.radio("Yang dibandingkan", ["test_acc", "n_sel"], horizontal=True,
                   format_func=lambda x: "Akurasi uji" if x == "test_acc" else "Jumlah fitur terpilih")
    pw = PAIR[(PAIR.dataset == ds) & (PAIR.metric == mt_)].copy()
    pw["Perbandingan"] = pw["method_a"].map(lab) + "  vs  " + pw["method_b"].map(lab)

    def verdict(r):
        if r.p_mannwhitney_holm < 0.05:
            return "✅ Berbeda signifikan"
        return "⚪ Tidak berbeda signifikan"
    pw["Kesimpulan"] = pw.apply(verdict, axis=1)
    sc = 100 if mt_ == "test_acc" else 1
    pw["Selisih rata-rata (A−B)"] = (pw["diff"] * sc).round(2)
    pw["p-value (Holm)"] = pw["p_mannwhitney_holm"].round(4)
    table(pw[["Perbandingan", "Selisih rata-rata (A−B)", "p-value (Holm)", "Kesimpulan"]])
    st.caption("Selisih akurasi dalam poin persen; selisih fitur dalam jumlah fitur. Perbedaan dinyatakan signifikan secara statistik jika p-value setelah koreksi Holm < 0,05.")
    note(f"Karena pengujian menggunakan {CFG['n_seeds']} seed pada satu pembagian data, p-value perlu dibaca sebagai <b>indikasi awal</b>. Seed hanya mengubah proses pencarian, bukan pembagian data. "
         f"proses optimasi, bukan data.", "warn")

# =====================================================================
# TAB 9 — Analisis sensitivitas
# =====================================================================
with tabs[8]:
    section("🔬 Stabilitas hasil", "Apakah hasil tetap konsisten ketika seed atau metode uji berubah?")
    fm = ["M2", "M3", "M4", "M5"]
    a, b = st.columns(2)
    with a:
        section("1. Konsistensi akurasi antar-seed")
        sd = druns[druns.method.isin(fm)].groupby("label")["test_acc"].std().reset_index()
        sd["Std (poin)"] = sd["test_acc"] * 100
        fig = px.bar(sd, x="label", y="Std (poin)", color="label", color_discrete_map=LABEL_COLOR, text=sd["Std (poin)"].round(2))
        fig.update_traces(textposition="outside", marker_line_width=0, opacity=0.94)
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Simpangan baku akurasi uji (poin %)")
        show(fig, 340, key="sens1")
        st.caption("Nilai simpangan baku yang lebih kecil berarti akurasi lebih konsisten pada pengulangan dengan seed berbeda.")
    with b:
        section("2. Kesamaan fitur terpilih antar-seed (Jaccard)")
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
        fig.update_traces(textposition="outside", marker_line_width=0, opacity=0.94)
        fig.update_layout(showlegend=False, xaxis_title="", yaxis=dict(range=[0, 1.05], title="Rata-rata Jaccard"))
        show(fig, 340, key="sens2")
        st.caption("Nilai 1 berarti semua seed memilih fitur yang sama; nilai mendekati 0 berarti pilihan fiturnya makin berbeda. Variasi pilihan fitur tidak selalu buruk, "
                   "karena beberapa fitur bisa saling menggantikan.")

    section("3. Apakah hasilnya berubah jika memakai uji statistik lain?")
    st.caption("Pembanding: Wilcoxon signed-rank dengan pasangan berdasarkan urutan seed. Pairing ini hanya nominal, "
               "sehingga dipakai sebagai pengecekan sensitivitas, bukan uji utama.")
    pw2 = PAIR[PAIR.dataset == ds].copy()
    pw2["Perbandingan"] = pw2["method_a"].map(lab) + " vs " + pw2["method_b"].map(lab)
    pw2["Yang dibandingkan"] = pw2["metric"].map({"test_acc": "Akurasi uji", "n_sel": "Jumlah fitur"})
    sig = lambda p: bool(p < 0.05)
    pw2["Konsisten?"] = pw2.apply(lambda r: "✅ Ya" if sig(r.p_mannwhitney_holm) == sig(r.p_wilcoxon_holm) else "⚠️ Berbeda", axis=1)
    pw2 = pw2.rename(columns={"p_mannwhitney_holm": "p Mann–Whitney (Holm)", "p_wilcoxon_holm": "p Wilcoxon (Holm)"})
    out = pw2[["Perbandingan", "Yang dibandingkan", "p Mann–Whitney (Holm)", "p Wilcoxon (Holm)", "Konsisten?"]].copy()
    out[["p Mann–Whitney (Holm)", "p Wilcoxon (Holm)"]] = out[["p Mann–Whitney (Holm)", "p Wilcoxon (Holm)"]].round(4)
    table(out)

# =====================================================================
# TAB 10 — Data
# =====================================================================
with tabs[9]:
    section("📁 Unduh berkas hasil eksperimen")
    files = {"summary_table.csv": "Ringkasan per metode", "final_runs.csv": "Semua run final",
             "tuning_trials.csv": "Percobaan tuning", "lambda_summary.csv": "Ringkasan sweep λ",
             "lambda_runs.csv": "Run sweep λ", "pairwise_tests.csv": "Uji statistik",
             "parameter_analysis.csv": "Analisis parameter", "feature_frequency.csv": "Frekuensi fitur",
             "convergence.csv": "Kurva konvergensi"}
    cols = st.columns(3)
    for i, (f, desc) in enumerate(files.items()):
        with cols[i % 3]:
            st.download_button(f"⬇️ {f}", data=(DATA_DIR / f).read_bytes(), file_name=f, mime="text/csv",
                               help=desc, key=f"dl{i}")
            st.caption(desc)
    pick = st.selectbox("Pratinjau tabel", list(files.keys()))
    table(pd.read_csv(DATA_DIR / pick, dtype={"mask": str}))
