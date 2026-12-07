"""
Dashboard hasil eksperimen: Hybrid GA-SA-SVM dengan Modified Fitness
untuk seleksi fitur (Breast Cancer Wisconsin & Ionosphere).

Jalankan lokal :  streamlit run app.py
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# =====================================================================
# Konfigurasi halaman & gaya
# =====================================================================
st.set_page_config(page_title="GA-SA-SVM Dashboard", page_icon="🧬", layout="wide",
                   initial_sidebar_state="expanded")

DATA_DIR = Path(__file__).parent / "data"

METHOD_NAMES = {"M1": "SVM (tanpa seleksi fitur)", "M2": "GA-SVM", "M3": "SA-SVM",
                "M4": "GA-SA-SVM", "M5": "GA-SA-SVM Modified"}
METHOD_LABEL = {"M1": "M1 · SVM", "M2": "M2 · GA-SVM", "M3": "M3 · SA-SVM",
                "M4": "M4 · GA-SA-SVM", "M5": "M5 · GA-SA-SVM Mod."}
METHOD_COLOR = {"M1": "#8d99ae", "M2": "#4c78a8", "M3": "#f58518", "M4": "#2a9d8f", "M5": "#e63946"}
LABEL_COLOR = {METHOD_LABEL[m]: c for m, c in METHOD_COLOR.items()}
METRICS = {"test_acc": "Accuracy", "test_precision": "Precision", "test_recall": "Recall",
           "test_f1": "F1-score", "test_macro_f1": "Macro-F1", "test_bal_acc": "Balanced Accuracy"}
PARAM_LABEL = {"C": "C (SVM)", "gamma": "γ (SVM)", "pop": "Ukuran populasi", "pc": "Prob. crossover",
               "pm": "Prob. mutasi", "T0": "Suhu awal T₀", "beta": "Faktor pendinginan β",
               "N": "Iterasi per suhu N", "lam": "Bobot λ"}

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1400px;}
.hero {background: linear-gradient(120deg,#1d3557 0%,#457b9d 55%,#2a9d8f 100%);
       padding: 26px 32px; border-radius: 18px; margin-bottom: 18px;}
.hero .t {color:#fff; font-size: 2.0rem; font-weight: 800; line-height: 1.2;}
.hero .s {color:#e8f1f5; font-size: 1.02rem; margin-top: 6px;}
.hero .tag {display:inline-block; background: rgba(255,255,255,.18); color:#fff; border-radius: 999px;
            padding: 3px 12px; margin: 10px 6px 0 0; font-size: .8rem;}
.kpi {border: 1px solid rgba(128,128,128,.28); border-radius: 14px; padding: 14px 16px;
      background: rgba(128,128,128,.07); height: 100%;}
.kpi .l {font-size: .74rem; opacity: .72; text-transform: uppercase; letter-spacing: .05em;}
.kpi .v {font-size: 1.85rem; font-weight: 800; line-height: 1.25;}
.kpi .s {font-size: .82rem; opacity: .78;}
.note {border-left: 4px solid #457b9d; background: rgba(69,123,157,.11); padding: 10px 14px;
       border-radius: 6px; margin: 8px 0 12px 0; font-size: .93rem;}
.warn {border-left-color: #e9a820; background: rgba(233,168,32,.13);}
.good {border-left-color: #2a9d8f; background: rgba(42,157,143,.12);}
.chip {display:inline-block; padding: 3px 11px; margin: 3px; border-radius: 999px;
       background: rgba(42,157,143,.18); font-size: .82rem;}
.mtag {display:inline-block; padding: 1px 9px; border-radius: 6px; color:#fff; font-weight:700; font-size:.8rem;}
h2, h3 {margin-top: .6rem;}
</style>
""", unsafe_allow_html=True)


# =====================================================================
# Helper
# =====================================================================
def show(fig, height=None, key=None):
    """Tampilkan grafik Plotly (kompatibel lintas versi Streamlit)."""
    if height:
        fig.update_layout(height=height)
    fig.update_layout(margin=dict(l=10, r=10, t=50, b=10), legend_title_text="")
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key=key)


def table(df, **kw):
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)


def kpi(col, label, value, sub=""):
    col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div>'
                 f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


def note(text, kind=""):
    st.markdown(f'<div class="note {kind}">{text}</div>', unsafe_allow_html=True)


def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


def hex_rgba(h, a):
    h = h.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def lab(m):
    return METHOD_LABEL[m]


@st.cache_data
def load_all():
    d = {n: pd.read_csv(DATA_DIR / f"{n}.csv", dtype={"mask": str}) for n in
         ["summary_table", "final_runs", "tuning_trials", "lambda_summary", "lambda_runs",
          "pairwise_tests", "parameter_analysis", "feature_frequency", "convergence"]}
    d["info"] = json.load(open(DATA_DIR / "dataset_info.json"))
    d["best"] = json.load(open(DATA_DIR / "best_params.json"))
    d["config"] = json.load(open(DATA_DIR / "config.json"))
    return d


D = load_all()
SUMM, RUNS, TUNE, LSUM, LRUNS = D["summary_table"], D["final_runs"], D["tuning_trials"], D["lambda_summary"], D["lambda_runs"]
PAIR, PARAM, FREQ, CONV, INFO, BEST, CFG = (D["pairwise_tests"], D["parameter_analysis"], D["feature_frequency"],
                                             D["convergence"], D["info"], D["best"], D["config"])

# =====================================================================
# Sidebar
# =====================================================================
with st.sidebar:
    st.markdown("## 🧬 GA-SA-SVM")
    st.caption("Dashboard hasil eksperimen seleksi fitur")
    ds = st.radio("📂 Dataset", list(INFO.keys()), help="Mengatur dataset yang ditampilkan di semua tab.")
    all_methods = list(METHOD_NAMES.keys())
    sel_methods = st.multiselect("🧪 Metode yang ditampilkan", all_methods, default=all_methods,
                                 format_func=lambda m: f"{m} · {METHOD_NAMES[m]}")
    if not sel_methods:
        st.warning("Pilih minimal satu metode.")
        st.stop()
    st.divider()
    info = INFO[ds]
    st.markdown(f"**{ds}**")
    st.caption(f"{info['n_observations']} data · {info['n_features']} fitur · kelas positif: {info['positive_class']}")
    st.caption(f"Latih/uji: {info['n_train']}/{info['n_test']} · {CFG['n_folds']}-fold CV · "
               f"{CFG['n_seeds']} seed · anggaran {CFG['final_evals']:,} evaluasi")
    with st.expander("📖 Kamus istilah"):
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
""")

dsum = SUMM[SUMM.dataset == ds].set_index("method")
druns = RUNS[RUNS.dataset == ds].copy()
druns["label"] = druns["method"].map(lab)
n_total = info["n_features"]
n_test = info["n_test"]
methods_ordered = [m for m in all_methods if m in sel_methods]

# =====================================================================
# Hero
# =====================================================================
st.markdown(f"""
<div class="hero">
  <div class="t">Seleksi Fitur dengan Hybrid GA–SA–SVM</div>
  <div class="s">Membandingkan 5 metode pada dua dataset medis/sinyal: apakah memilih fitur membuat model lebih ringkas
  tanpa mengorbankan akurasi?</div>
  <span class="tag">Dataset aktif: {ds}</span><span class="tag">5 metode</span>
  <span class="tag">{CFG['n_seeds']} seed per metode</span><span class="tag">Random Search tuning</span>
</div>
""", unsafe_allow_html=True)

tabs = st.tabs(["🏠 Ringkasan", "📋 Dataset & Metode", "🏆 Perbandingan", "🧩 Fitur Terpilih",
                "⏱️ Efisiensi", "⚖️ Modified Fitness", "🔧 Tuning & Parameter", "📐 Uji Statistik", "📁 Data"])

# =====================================================================
# TAB 1 — Ringkasan
# =====================================================================
with tabs[0]:
    base = dsum.loc["M1"]
    cand = dsum.loc[[m for m in ["M2", "M3", "M4", "M5"]]]
    best_m = cand["test_acc_mean"].idxmax()
    red_m = cand["reduction_pct_mean"].idxmax()

    c = st.columns(4)
    kpi(c[0], "Baseline M1 (semua fitur)", pct(base.test_acc_mean), f"Akurasi data uji · {n_total} fitur")
    kpi(c[1], "Akurasi tertinggi (M2–M5)", pct(cand.loc[best_m, "test_acc_mean"]),
        f"{lab(best_m)} · ±{cand.loc[best_m, 'test_acc_std'] * 100:.1f} antar seed")
    kpi(c[2], "Reduksi fitur terbesar", f"{cand.loc[red_m, 'reduction_pct_mean']:.0f}%",
        f"{lab(red_m)} · rata-rata {cand.loc[red_m, 'n_sel_mean']:.1f} dari {n_total} fitur")
    kpi(c[3], "Akurasi pada reduksi terbesar", pct(cand.loc[red_m, "test_acc_mean"]),
        f"selisih {(cand.loc[red_m, 'test_acc_mean'] - base.test_acc_mean) * 100:+.1f} poin vs M1")

    st.markdown("### 💡 Temuan utama")
    diff = cand.loc[best_m, "test_acc_mean"] - base.test_acc_mean
    msgs = [
        f"Di antara metode seleksi fitur, akurasi uji tertinggi dicapai **{lab(best_m)}** "
        f"({pct(cand.loc[best_m, 'test_acc_mean'])}), dibanding baseline M1 {pct(base.test_acc_mean)}. "
        f"Selisihnya {diff * 100:+.1f} poin ≈ **{diff * n_test:+.1f} sampel** dari {n_test} data uji.",
        f"**{lab(red_m)}** membuang {cand.loc[red_m, 'reduction_pct_mean']:.0f}% fitur "
        f"(rata-rata {cand.loc[red_m, 'n_sel_mean']:.1f} dari {n_total}) dengan akurasi uji "
        f"{pct(cand.loc[red_m, 'test_acc_mean'])}.",
        f"Efek hibridisasi SA: M4 memilih rata-rata {dsum.loc['M4', 'n_sel_mean']:.1f} fitur "
        f"(M2: {dsum.loc['M2', 'n_sel_mean']:.1f}) dengan akurasi uji {pct(dsum.loc['M4', 'test_acc_mean'])} "
        f"(M2: {pct(dsum.loc['M2', 'test_acc_mean'])}).",
        f"Efek penalti fitur (M5 vs M4): fitur {dsum.loc['M5', 'n_sel_mean']:.1f} vs {dsum.loc['M4', 'n_sel_mean']:.1f}; "
        f"akurasi uji {pct(dsum.loc['M5', 'test_acc_mean'])} vs {pct(dsum.loc['M4', 'test_acc_mean'])}.",
    ]
    for m_ in msgs:
        st.markdown(f"- {m_}")
    note(f"<b>Cara membaca dengan hati-hati:</b> data uji hanya {n_test} sampel, sehingga <b>1 sampel ≈ "
         f"{100 / n_test:.1f} poin akurasi</b>. Selisih kecil antarmetode bisa berasal dari 1–2 sampel dan belum tentu "
         f"berarti metode yang satu lebih baik. Hasil memakai satu pembagian data latih/uji.", "warn")

    left, right = st.columns([1.15, 1])
    with left:
        st.markdown("#### Akurasi uji tiap metode")
        d = dsum.loc[methods_ordered].reset_index()
        d["label"] = d["method"].map(lab)
        fig = px.bar(d, x="label", y=d["test_acc_mean"] * 100, color="label", color_discrete_map=LABEL_COLOR,
                     error_y=d["test_acc_std"] * 100, text=(d["test_acc_mean"] * 100).round(1))
        fig.update_traces(textposition="outside")
        lo = max(0, d["test_acc_mean"].min() * 100 - 8)
        fig.update_layout(showlegend=False, yaxis=dict(title="Accuracy (%)", range=[lo, 100]), xaxis_title="")
        show(fig, 400)
        st.caption("Batang = rata-rata antar seed, garis = standar deviasi. M1 hanya 1 run (deterministik).")
    with right:
        st.markdown("#### Peta trade-off: jumlah fitur vs akurasi")
        fig = go.Figure()
        for m in methods_ordered:
            r = dsum.loc[m]
            fig.add_trace(go.Scatter(x=[r.n_sel_mean], y=[r.test_acc_mean * 100], mode="markers+text",
                                     text=[m], textposition="top center", name=lab(m),
                                     marker=dict(size=22, color=METHOD_COLOR[m], line=dict(width=1, color="white")),
                                     error_x=dict(type="data", array=[r.n_sel_std], color=METHOD_COLOR[m], thickness=1),
                                     error_y=dict(type="data", array=[r.test_acc_std * 100], color=METHOD_COLOR[m], thickness=1),
                                     hovertemplate=f"<b>{lab(m)}</b><br>Fitur: %{{x:.1f}}<br>Akurasi: %{{y:.1f}}%<extra></extra>"))
        fig.update_layout(xaxis_title="Rata-rata jumlah fitur terpilih (lebih kecil = lebih ringkas)",
                          yaxis_title="Accuracy uji (%)", showlegend=False)
        show(fig, 400)
        st.caption("Posisi ideal: kiri-atas (fitur sedikit, akurasi tinggi).")

    st.markdown("#### Ringkasan kedua dataset")
    both = SUMM.copy()
    both["Metode"] = both["method"].map(lab)
    both = both[["dataset", "Metode", "test_acc_mean", "test_acc_std", "n_sel_mean", "reduction_pct_mean"]]
    both.columns = ["Dataset", "Metode", "Accuracy uji (rata-rata)", "Std", "Fitur terpilih (rata-rata)", "Reduksi fitur (%)"]
    both["Accuracy uji (rata-rata)"] = (both["Accuracy uji (rata-rata)"] * 100).round(2)
    both["Std"] = (both["Std"] * 100).round(2)
    both = both.round({"Fitur terpilih (rata-rata)": 1, "Reduksi fitur (%)": 1})
    table(both)

# =====================================================================
# TAB 2 — Dataset & Metode
# =====================================================================
with tabs[1]:
    st.markdown(f"### Dataset: {ds}")
    c = st.columns(4)
    kpi(c[0], "Jumlah data", f"{info['n_observations']}", f"{info['n_train']} latih · {info['n_test']} uji")
    kpi(c[1], "Jumlah fitur", f"{info['n_features']}", "ruang pencarian 2^n kombinasi")
    kpi(c[2], "Kelas positif", info["positive_class"], f"kelas: {', '.join(info['class_names'])}")
    kpi(c[3], "Ruang kombinasi", f"2^{info['n_features']}", f"≈ {2 ** info['n_features']:.1e} subset")
    a, b = st.columns(2)
    with a:
        fig = go.Figure(go.Pie(labels=info["class_names"], values=info["class_counts"], hole=.55,
                               marker=dict(colors=["#457b9d", "#e76f51"]), textinfo="label+percent"))
        fig.update_layout(title="Distribusi kelas (seluruh data)", showlegend=False)
        show(fig, 320)
    with b:
        dfc = pd.DataFrame({"Kelas": info["class_names"] * 2,
                            "Himpunan": ["Latih"] * 2 + ["Uji"] * 2,
                            "Jumlah": info["train_class_counts"] + info["test_class_counts"]})
        fig = px.bar(dfc, x="Himpunan", y="Jumlah", color="Kelas", barmode="stack", text="Jumlah",
                     color_discrete_sequence=["#457b9d", "#e76f51"], title="Pembagian latih/uji (stratified 80:20)")
        show(fig, 320)
    with st.expander(f"Daftar {n_total} fitur"):
        st.markdown("".join(f'<span class="chip">{f}</span>' for f in info["features"]), unsafe_allow_html=True)

    st.markdown("### Lima metode yang dibandingkan")
    mt = pd.DataFrame([
        ["M1", "SVM tanpa seleksi fitur", "Baseline: semua fitur dipakai", "—"],
        ["M2", "GA–SVM", "Genetic Algorithm mencari subset fitur", "Akurasi CV"],
        ["M3", "SA–SVM", "Simulated Annealing mencari subset fitur", "Akurasi CV"],
        ["M4", "GA–SA–SVM", "GA + SA memperhalus tiap anak (hibrida)", "Akurasi CV"],
        ["M5", "GA–SA–SVM Modified", "Hibrida dengan penalti jumlah fitur", "λ·Akurasi − (1−λ)·|S|/|F|"],
    ], columns=["Kode", "Metode", "Cara kerja", "Fitness"])
    table(mt)

    st.markdown("### Alur eksperimen")
    st.markdown(f"""
1. **Split** data 80:20 (stratified); data uji tidak disentuh saat optimasi.
2. **Standardisasi** di-fit hanya pada data latih tiap fold → tanpa kebocoran data.
3. **Random Search** ({CFG['tune_trials']} percobaan × {CFG['tune_evals']:,} evaluasi) memilih parameter SVM, GA, SA (dan λ untuk M5) memakai {CFG['n_folds']}-fold CV pada data latih.
4. **Run final**: tiap metode dijalankan pada {CFG['n_seeds']} seed dengan anggaran sama ({CFG['final_evals']:,} evaluasi fitness).
5. **Evaluasi** subset terbaik pada data uji: Accuracy, Precision, Recall, F1, Macro-F1, Balanced Accuracy, confusion matrix.
""")
    note("Mengapa anggaran evaluasi disamakan? Agar perbedaan hasil tidak sekadar karena satu metode "
         "diberi lebih banyak percobaan. Namun GA bisa berhenti lebih awal dan hibrida memakai lebih banyak "
         "evaluasi per generasi, lihat tab <b>Efisiensi</b>.")

# =====================================================================
# TAB 3 — Perbandingan
# =====================================================================
with tabs[2]:
    st.markdown("### Perbandingan kinerja pada data uji")
    metric = st.radio("Metrik", list(METRICS.keys()), format_func=METRICS.get, horizontal=True)
    left, right = st.columns([1.2, 1])
    with left:
        d = druns[druns.method.isin(methods_ordered)]
        fig = px.box(d, x="label", y=d[metric] * 100, color="label", points="all", color_discrete_map=LABEL_COLOR,
                     category_orders={"label": [lab(m) for m in methods_ordered]})
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title=f"{METRICS[metric]} (%)",
                          title=f"Sebaran {METRICS[metric]} antar seed")
        show(fig, 430)
        st.caption("Setiap titik = satu seed. Kotak sempit = hasil stabil. M1 hanya satu titik.")
    with right:
        keys = ["test_acc", "test_precision", "test_recall", "test_f1", "test_bal_acc"]
        names = [METRICS[k] for k in keys]
        fig = go.Figure()
        vals_all = []
        for m in methods_ordered:
            v = [dsum.loc[m, f"{k}_mean"] * 100 for k in keys]
            vals_all += v
            fig.add_trace(go.Scatterpolar(r=v + [v[0]], theta=names + [names[0]], name=lab(m),
                                          line=dict(color=METHOD_COLOR[m]), fill="toself",
                                          fillcolor=hex_rgba(METHOD_COLOR[m], .08)))
        fig.update_layout(title="Profil metrik (rata-rata)",
                          polar=dict(radialaxis=dict(range=[max(0, min(vals_all) - 5), 100], ticksuffix="%")))
        show(fig, 430)

    st.markdown("#### Tabel ringkas (rata-rata ± std antar seed)")
    rows = []
    for m in methods_ordered:
        r = dsum.loc[m]
        row = {"Metode": lab(m), "Run": int(r.n_runs)}
        for k in ["test_acc", "test_precision", "test_recall", "test_f1", "test_bal_acc"]:
            row[METRICS[k] + " (%)"] = f"{r[k + '_mean'] * 100:.1f} ± {r[k + '_std'] * 100:.1f}"
        row["Fitur"] = f"{r.n_sel_mean:.1f} ± {r.n_sel_std:.1f}"
        row["Reduksi (%)"] = f"{r.reduction_pct_mean:.1f}"
        rows.append(row)
    table(pd.DataFrame(rows))

    st.markdown("#### Confusion matrix (run representatif)")
    st.caption("Run dengan akurasi CV tertinggi di data latih (dipilih tanpa melihat data uji).")
    rep = druns[(druns.is_representative) & (druns.method.isin(methods_ordered))].set_index("method")
    k = len(rep)
    cn = info["class_names"]
    fig = make_subplots(rows=1, cols=k, subplot_titles=[f"{lab(m)}<br>acc {rep.loc[m, 'test_acc'] * 100:.1f}%"
                                                        for m in rep.index])
    for i, m in enumerate(rep.index, start=1):
        r = rep.loc[m]
        z = [[int(r.tn), int(r.fp)], [int(r.fn), int(r.tp)]]
        fig.add_trace(go.Heatmap(z=z, x=[f"Pred {cn[0]}", f"Pred {cn[1]}"], y=[f"Aktual {cn[0]}", f"Aktual {cn[1]}"],
                                 text=z, texttemplate="<b>%{text}</b>", colorscale="Blues", showscale=False,
                                 hoverinfo="skip"), row=1, col=i)
    fig.update_yaxes(autorange="reversed")
    show(fig, 330)
    note(f"FN (positif yang terlewat) dan FP (salah alarm) punya biaya berbeda. Pada kelas positif "
         f"<b>{info['positive_class']}</b>, perhatikan Recall bila kasus positif tidak boleh terlewat.")

# =====================================================================
# TAB 4 — Fitur terpilih
# =====================================================================
with tabs[3]:
    st.markdown("### Fitur apa yang dipilih?")
    fm = [m for m in methods_ordered if m != "M1"]
    if not fm:
        st.info("M1 memakai semua fitur. Pilih metode M2–M5 di sidebar.")
    else:
        fdf = FREQ[(FREQ.dataset == ds) & (FREQ.method.isin(fm))]
        pv = fdf.pivot(index="feature", columns="method", values="selected_freq")
        pv = pv.loc[pv.mean(axis=1).sort_values(ascending=False).index]
        pv.columns = [lab(c) for c in pv.columns]
        fig = px.imshow(pv * 100, aspect="auto", color_continuous_scale="Teal", zmin=0, zmax=100,
                        labels=dict(color="% run"), title="Seberapa sering tiap fitur terpilih (% dari seed)")
        fig.update_xaxes(side="top")
        fig.update_layout(coloraxis_colorbar=dict(title="% run"))
        show(fig, max(420, 22 * len(pv) + 120))
        st.caption("Gelap = fitur hampir selalu dipilih (kuat/stabil). Terang = jarang dipilih. Diurutkan dari fitur paling sering terpilih.")

        a, b = st.columns(2)
        with a:
            top_m = st.selectbox("Metode untuk peringkat fitur", fm, format_func=lab, key="topm")
            t = fdf[fdf.method == top_m].sort_values("selected_freq", ascending=False).head(12)
            fig = px.bar(t.iloc[::-1], x=t.iloc[::-1]["selected_freq"] * 100, y="feature", orientation="h",
                         color_discrete_sequence=[METHOD_COLOR[top_m]], title=f"12 fitur terpopuler: {lab(top_m)}")
            fig.update_layout(xaxis_title="% run yang memilih", yaxis_title="", xaxis_range=[0, 100])
            show(fig, 420)
        with b:
            # stabilitas subset: rata-rata Jaccard antar pasang run
            st_rows = []
            for m in fm:
                masks = [np.array(list(map(int, s))) for s in druns[druns.method == m]["mask"]]
                js = []
                for x, y in combinations(masks, 2):
                    u = np.logical_or(x, y).sum()
                    js.append(np.logical_and(x, y).sum() / u if u else 1.0)
                st_rows.append({"label": lab(m), "Jaccard": float(np.mean(js)) if js else np.nan})
            sd = pd.DataFrame(st_rows)
            fig = px.bar(sd, x="label", y="Jaccard", color="label", color_discrete_map=LABEL_COLOR,
                         text=sd["Jaccard"].round(2), title="Stabilitas subset fitur antar seed")
            fig.update_traces(textposition="outside")
            fig.update_layout(showlegend=False, xaxis_title="", yaxis=dict(range=[0, 1.05], title="Rata-rata Jaccard"))
            show(fig, 420)
        st.caption("Jaccard 1 = semua seed memilih subset identik; mendekati 0 = subset berbeda-beda. "
                   "Subset yang tidak stabil bukan berarti buruk: beberapa fitur bisa saling menggantikan.")

        st.markdown("#### Jelajahi subset per run")
        c1, c2 = st.columns([1, 2])
        em = c1.selectbox("Metode", fm, format_func=lab, key="explm")
        er = druns[druns.method == em].sort_values("seed")
        seed_pick = c1.selectbox("Seed", er["seed"].tolist())
        rr = er[er.seed == seed_pick].iloc[0]
        c1.markdown(f"**{int(rr.n_sel)} dari {n_total} fitur** · reduksi {rr.reduction_pct:.0f}%<br>"
                    f"Akurasi CV {pct(rr.acc_cv)} · akurasi uji {pct(rr.test_acc)}", unsafe_allow_html=True)
        c2.markdown("".join(f'<span class="chip">{f}</span>' for f in str(rr.selected_features).split("|")),
                    unsafe_allow_html=True)
        mm = np.array([list(map(int, s)) for s in er["mask"]])
        fig = px.imshow(mm, x=info["features"], y=[f"seed {s}" for s in er["seed"]], aspect="auto",
                        color_continuous_scale=[[0, "rgba(128,128,128,.12)"], [1, METHOD_COLOR[em]]],
                        title=f"Subset terpilih per seed, {lab(em)} (berwarna = terpilih)")
        fig.update_layout(coloraxis_showscale=False)
        fig.update_xaxes(tickangle=-60)
        show(fig, 380)

# =====================================================================
# TAB 5 — Efisiensi
# =====================================================================
with tabs[4]:
    st.markdown("### Efisiensi & konvergensi")
    note("Semua metode diberi batas <b>%s evaluasi fitness</b>, tetapi pemakaian nyatanya berbeda: GA bisa berhenti "
         "lebih awal (tidak membaik 20 generasi), SA berhenti saat suhu habis, sedangkan hibrida (M4/M5) memakai banyak "
         "evaluasi per generasi karena SA dijalankan pada setiap anak, sehingga jumlah generasinya jauh lebih sedikit."
         % f"{CFG['final_evals']:,}")
    es = dsum.loc[methods_ordered].reset_index()
    es["label"] = es["method"].map(lab)
    es = es[es.method != "M1"]
    if es.empty:
        st.info("Pilih metode M2–M5 di sidebar.")
    else:
        specs = [("calls_mean", "calls_std", "Evaluasi fitness terpakai"),
                 ("iters_mean", "iters_std", "Iterasi (generasi GA / langkah suhu SA)"),
                 ("evals_to_best_mean", "evals_to_best_std", "Evaluasi ke-berapa solusi terbaik ditemukan"),
                 ("time_s_mean", "time_s_std", "Waktu komputasi (detik)")]
        c = st.columns(2)
        for i, (mc, sc, title) in enumerate(specs):
            fig = px.bar(es, x="label", y=mc, color="label", color_discrete_map=LABEL_COLOR, error_y=sc,
                         text=es[mc].round(0 if mc != "time_s_mean" else 1), title=title)
            fig.update_traces(textposition="outside")
            fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="")
            with c[i % 2]:
                show(fig, 330, key=f"eff{i}")
        st.caption("Catatan: 'iterasi' berbeda arti: M2/M4/M5 = generasi GA, M3 = jumlah langkah penurunan suhu SA.")

        st.markdown("#### Kurva konvergensi")
        cm = st.radio("Yang diplot", ["best_acc_cv", "best_fitness"], horizontal=True,
                      format_func=lambda x: "Akurasi CV terbaik (bisa dibandingkan semua metode)"
                      if x == "best_acc_cv" else "Fitness terbaik (sesuai fungsi tiap metode; M5 = modified fitness)")
        cv = CONV[(CONV.dataset == ds) & (CONV.method.isin([m for m in methods_ordered if m != "M1"]))]
        fig = go.Figure()
        for m in [m for m in methods_ordered if m != "M1"]:
            g = cv[cv.method == m].groupby("evals")[cm].agg(["mean", "std"]).reset_index().fillna(0)
            y, s = g["mean"] * (100 if cm == "best_acc_cv" else 1), g["std"] * (100 if cm == "best_acc_cv" else 1)
            fig.add_trace(go.Scatter(x=g["evals"], y=y + s, mode="lines", line=dict(width=0), showlegend=False,
                                     hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=g["evals"], y=y - s, mode="lines", line=dict(width=0), fill="tonexty",
                                     fillcolor=hex_rgba(METHOD_COLOR[m], .15), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=g["evals"], y=y, mode="lines", name=lab(m),
                                     line=dict(color=METHOD_COLOR[m], width=2.5)))
        if cm == "best_acc_cv" and "M1" in sel_methods:
            fig.add_hline(y=dsum.loc["M1", "acc_cv_mean"] * 100, line_dash="dash", line_color=METHOD_COLOR["M1"],
                          annotation_text="M1 (semua fitur)", annotation_position="bottom right")
        fig.update_layout(xaxis_title="Jumlah evaluasi fitness",
                          yaxis_title="Akurasi CV (%)" if cm == "best_acc_cv" else "Fitness")
        show(fig, 430)
        st.caption("Garis = rata-rata antar seed, area = ±1 std. Kurva yang cepat naik = lebih cepat menemukan subset bagus.")

# =====================================================================
# TAB 6 — Modified fitness
# =====================================================================
with tabs[5]:
    st.markdown("### Modified fitness: akurasi vs jumlah fitur")
    st.latex(r"CF_\lambda(S)=\lambda\cdot Acc_{CV}(S)-(1-\lambda)\cdot\frac{|S|}{|F|}")
    note("<b>λ besar</b> → mengutamakan akurasi. <b>λ kecil</b> → penalti jumlah fitur lebih berat, subset makin kecil. "
         "Nilai CF pada λ berbeda <b>tidak bisa dibandingkan langsung</b> (λ kecil otomatis menghasilkan angka lebih rendah).")

    st.markdown("#### 🎚️ Simulasi interaktif: nilai CF semua metode untuk λ pilihan Anda")
    lam = st.slider("λ", 0.50, 1.00, 0.70, 0.05)
    dd = druns[druns.method.isin(methods_ordered)].copy()
    dd["cf"] = lam * dd["acc_cv"] - (1 - lam) * dd["n_sel"] / dd["n_total"]
    g = dd.groupby("method").agg(cf=("cf", "mean"), cf_std=("cf", "std"), acc=("acc_cv", "mean"),
                                 nsel=("n_sel", "mean")).reset_index().fillna(0)
    g["label"] = g["method"].map(lab)
    g = g.sort_values("cf", ascending=False)
    win = g.iloc[0]
    fig = px.bar(g, x="label", y="cf", color="label", color_discrete_map=LABEL_COLOR, error_y="cf_std",
                 text=g["cf"].round(3), title=f"CF pada λ = {lam:.2f} (dihitung ulang dari akurasi CV & jumlah fitur tiap run)")
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="CF")
    a, b = st.columns([1.5, 1])
    with a:
        show(fig, 380)
    with b:
        st.markdown(f"**Pemenang pada λ = {lam:.2f}:** <span class='mtag' style='background:{METHOD_COLOR[win.method]}'>"
                    f"{lab(win.method)}</span>", unsafe_allow_html=True)
        t = g[["label", "cf", "acc", "nsel"]].copy()
        t.columns = ["Metode", "CF", "Akurasi CV", "Fitur"]
        t["CF"], t["Akurasi CV"], t["Fitur"] = t["CF"].round(3), (t["Akurasi CV"] * 100).round(1), t["Fitur"].round(1)
        table(t)
        st.caption("Geser λ: semakin kecil λ, metode dengan subset kecil (M5) makin diuntungkan; semakin besar, akurasi menentukan.")

    st.markdown("#### 🧪 Sweep λ pada M5 (parameter lain dikunci)")
    ls = LSUM[LSUM.dataset == ds].sort_values("lam")
    a, b = st.columns(2)
    with a:
        fig = go.Figure(go.Scatter(x=ls["n_sel"], y=ls["test_acc"] * 100, mode="lines+markers+text",
                                   text=[f"λ={x}" for x in ls["lam"]], textposition="top center",
                                   line=dict(color=METHOD_COLOR["M5"]), marker=dict(size=12),
                                   error_y=dict(type="data", array=ls["test_acc_std"] * 100, thickness=1)))
        fig.update_layout(title="Trade-off hasil sweep λ", xaxis_title="Rata-rata jumlah fitur",
                          yaxis_title="Accuracy uji (%)")
        show(fig, 380)
    with b:
        fig = go.Figure()
        fig.add_trace(go.Bar(x=ls["lam"].astype(str), y=ls["acc_term"], name="Suku akurasi (λ·Acc)",
                             marker_color="#2a9d8f"))
        fig.add_trace(go.Bar(x=ls["lam"].astype(str), y=-ls["penalty_term"], name="Penalti fitur −(1−λ)·|S|/|F|",
                             marker_color="#e76f51"))
        fig.add_trace(go.Scatter(x=ls["lam"].astype(str), y=ls["cf_fitness"], name="CF (total)", mode="lines+markers",
                                 line=dict(color="#1d3557", width=3)))
        fig.update_layout(barmode="relative", title="Dekomposisi nilai CF", xaxis_title="λ", yaxis_title="Nilai",
                          legend=dict(orientation="h", y=-0.2))
        show(fig, 380)
    lr = LRUNS[LRUNS.dataset == ds]
    fig = px.box(lr, x=lr["lam"].astype(str), y=lr["n_sel"], points="all", color_discrete_sequence=[METHOD_COLOR["M5"]],
                 title="Sebaran jumlah fitur terpilih per λ")
    fig.update_layout(xaxis_title="λ", yaxis_title="Jumlah fitur")
    show(fig, 330)
    chosen = BEST[ds]["M5"]["lam"]
    note(f"Random Search memilih λ = <b>{chosen}</b> untuk M5 pada dataset ini. Pemilihan memakai skor tuning "
         f"<i>(akurasi CV dengan tie-break fitur)</i>, bukan nilai CF itu sendiri, sehingga cenderung condong ke λ besar. "
         f"Sweep di atas adalah bukti terkontrol pengaruh λ.", "good")

# =====================================================================
# TAB 7 — Tuning & parameter
# =====================================================================
with tabs[6]:
    st.markdown("### Parameter terbaik hasil Random Search")
    pb = pd.DataFrame(BEST[ds]).T
    pb.index = [lab(m) for m in pb.index]
    pb = pb.rename(columns=PARAM_LABEL).reset_index().rename(columns={"index": "Metode"})
    pb = pb.apply(lambda col: col.map(lambda v: "–" if pd.isna(v) else (f"{v:g}" if isinstance(v, (int, float)) else v)))
    table(pb)
    st.caption(f"{CFG['tune_trials']} percobaan acak per metode · {CFG['tune_evals']:,} evaluasi per percobaan · seed tuning {CFG['tune_seed']}.")

    st.markdown("### Pengaruh nilai parameter")
    c = st.columns(3)
    pm_ = c[0].selectbox("Metode", [m for m in ["M2", "M3", "M4", "M5"] if m in sel_methods] or ["M2"], format_func=lab)
    pa = PARAM[(PARAM.dataset == ds) & (PARAM.method == pm_)]
    plist = list(dict.fromkeys(pa["parameter"]))
    par = c[1].selectbox("Parameter", plist, format_func=lambda p: PARAM_LABEL.get(p, p))
    ycol = c[2].selectbox("Ditampilkan", ["tuning_score_mean", "acc_cv_mean", "n_sel_mean", "time_s_mean"],
                          format_func={"tuning_score_mean": "Skor tuning", "acc_cv_mean": "Akurasi CV",
                                       "n_sel_mean": "Jumlah fitur", "time_s_mean": "Waktu (detik)"}.get)
    pp = pa[pa.parameter == par].sort_values("value")
    fig = px.bar(pp, x=pp["value"].astype(str), y=ycol, text=pp["n_trials"].map(lambda n: f"n={n}"),
                 color_discrete_sequence=[METHOD_COLOR[pm_]])
    fig.update_traces(textposition="outside")
    fig.update_layout(xaxis_title=PARAM_LABEL.get(par, par), yaxis_title="",
                      title=f"{lab(pm_)}: rata-rata per nilai {PARAM_LABEL.get(par, par)}")
    show(fig, 380)
    note("Jumlah percobaan Random Search sedikit dan parameter berubah bersamaan, sehingga grafik ini menunjukkan "
         "<b>kecenderungan</b>, bukan efek sebab-akibat murni. <i>n</i> = banyak percobaan yang memakai nilai itu.", "warn")

    st.markdown("### Seluruh percobaan tuning")
    tt = TUNE[(TUNE.dataset == ds) & (TUNE.method.isin(methods_ordered))].copy()
    tt["label"] = tt["method"].map(lab)
    fig = px.scatter(tt, x="time_s", y=tt["acc_cv"] * 100, color="label", size="n_sel", color_discrete_map=LABEL_COLOR,
                     hover_data=["C", "gamma", "n_sel"], size_max=22)
    fig.update_layout(xaxis_title="Waktu per percobaan (detik)", yaxis_title="Akurasi CV (%)",
                      title="Tiap titik = satu percobaan (ukuran = jumlah fitur)")
    show(fig, 400)

# =====================================================================
# TAB 8 — Uji statistik
# =====================================================================
with tabs[7]:
    st.markdown("### Apakah perbedaannya signifikan?")
    note("Uji utama: <b>Mann–Whitney U</b> (dua sisi). Run bersama seed yang sama dari algoritma berbeda tidak benar-benar "
         "berpasangan, sehingga <b>Wilcoxon (berpasangan seed)</b> hanya analisis sensitivitas. <b>Koreksi Holm</b> dipakai untuk "
         "perbandingan berganda. M1 tidak diuji karena hanya 1 run.")
    mt_ = st.radio("Metrik yang diuji", ["test_acc", "n_sel"], horizontal=True,
                   format_func=lambda x: "Akurasi uji" if x == "test_acc" else "Jumlah fitur terpilih")
    pw = PAIR[(PAIR.dataset == ds) & (PAIR.metric == mt_)].copy()
    pw["Perbandingan"] = pw["method_a"].map(lab) + "  vs  " + pw["method_b"].map(lab)

    def verdict(r):
        if r.p_mannwhitney_holm < 0.05:
            return "✅ Signifikan (Holm)"
        if r.p_mannwhitney < 0.05:
            return "🟡 Signifikan sebelum koreksi"
        return "⚪ Tidak signifikan"
    pw["Kesimpulan"] = pw.apply(verdict, axis=1)
    sc = 100 if mt_ == "test_acc" else 1
    pw["Selisih (A−B)"] = (pw["diff"] * sc).round(2)
    fig = px.bar(pw, y="Perbandingan", x="Selisih (A−B)", orientation="h", color="Kesimpulan",
                 color_discrete_map={"✅ Signifikan (Holm)": "#2a9d8f", "🟡 Signifikan sebelum koreksi": "#e9c46a",
                                     "⚪ Tidak signifikan": "#adb5bd"},
                 title="Selisih rata-rata (A − B)" + (" dalam poin akurasi" if mt_ == "test_acc" else " dalam jumlah fitur"))
    fig.add_vline(x=0, line_color="gray")
    fig.update_layout(yaxis_title="")
    show(fig, 360)
    t = pw[["Perbandingan", "Selisih (A−B)", "p_mannwhitney", "p_mannwhitney_holm", "p_wilcoxon_seedpaired",
            "Kesimpulan"]].copy()
    t.columns = ["Perbandingan", "Selisih (A−B)", "p Mann–Whitney", "p MW (Holm)", "p Wilcoxon (seed)", "Kesimpulan"]
    t[["p Mann–Whitney", "p MW (Holm)", "p Wilcoxon (seed)"]] = t[["p Mann–Whitney", "p MW (Holm)", "p Wilcoxon (seed)"]].round(4)
    table(t)
    note(f"Dengan {CFG['n_seeds']} seed dan satu pembagian data, p-value hanya <b>indikatif</b>. Seed hanya memvariasikan "
         f"proses optimasi, bukan data, jadi kesimpulan berlaku untuk pembagian data ini.", "warn")

# =====================================================================
# TAB 9 — Data
# =====================================================================
with tabs[8]:
    st.markdown("### Unduh data hasil eksperimen")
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
    table(pd.read_csv(DATA_DIR / pick))
    with st.expander("Konfigurasi eksperimen"):
        st.json(CFG)
