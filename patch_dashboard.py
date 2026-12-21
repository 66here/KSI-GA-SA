"""Patch app.py (dashboard GA-SA-SVM): tambah AUC-ROC, kurva ROC, hasil terbaik vs rata-rata seed, unduh model.

Pakai:  python patch_dashboard.py [app.py]
- Membuat cadangan app_backup.py, lalu menulis app.py baru.
- Semua-atau-tidak-sama-sekali: bila ada titik ubah yang tidak ditemukan persis satu kali, app.py TIDAK diubah.
- Kompatibel mundur: bila data lama (tanpa kolom test_auc) dipakai, fitur AUC otomatis disembunyikan.
"""
import shutil
import sys
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else "app.py")
src = path.read_text(encoding="utf-8")
edits, bad = [], []


def R(old, new):
    edits.append((old, new))


# 1) warna & ikon
R('"F1-Score": "#f48fd0"}', '"F1-Score": "#f48fd0", "AUC-ROC": "#f59e42"}')
R("""    "bolt": '<path d="M27 4 L9 28 L22 28 L18 44 L39 17 L25 17 Z"/>',""",
  """    "bolt": '<path d="M27 4 L9 28 L22 28 L18 44 L39 17 L25 17 Z"/>',
    "roc": '<path d="M6 42 L6 6"/><path d="M6 42 L42 42"/><path d="M6 42 C9 14 22 9 42 8"/>',""")

# 2) variabel global baru
R('BUDGET, TMIN = CFG["final_evals"], CFG["sa_tmin"]',
  '''BUDGET, TMIN = CFG["final_evals"], CFG["sa_tmin"]
HAS_AUC = "test_auc_mean" in SUMM.columns
ROC = pd.read_csv(DATA_DIR / "roc_curve_best.csv") if (DATA_DIR / "roc_curve_best.csv").exists() else None
SLUG = lambda s: s.lower().replace(" ", "_")
MAIN_METRICS = [("test_acc", "Akurasi"), ("test_precision", "Presisi"), ("test_recall", "Recall"),
                ("test_f1", "F1-Score")] + ([("test_auc", "AUC-ROC")] if HAS_AUC else [])''')

# 3) KPI AUC di Beranda
R('    c = st.columns(4)\n    kpi_icon(c[0], "target"',
  '''    c = st.columns(5 if HAS_AUC else 4)
    if HAS_AUC:
        b_auc = dsum["test_auc_mean"].idxmax()
        kpi_icon(c[4], "roc", "AUC-ROC Terbaik", f"{dsum.loc[b_auc, 'test_auc_mean']:.3f}", lab(b_auc), "#f59e42", "#ef7d4a")
    kpi_icon(c[0], "target"''')

# 4) grafik & tabel metrik di Beranda
R('for k, n_ in [("test_acc", "Akurasi"), ("test_precision", "Presisi"), ("test_recall", "Recall"), ("test_f1", "F1-Score")]:',
  "for k, n_ in MAIN_METRICS:")
R('''"Fitur": f"{dsum.loc[m, 'n_sel_mean']:.1f}"} for m in ALL_METHODS])''',
  '''**({"AUC-ROC": f"{dsum.loc[m, 'test_auc_mean']:.4f}"} if HAS_AUC else {}),
                                    "Fitur": f"{dsum.loc[m, 'n_sel_mean']:.1f}"} for m in ALL_METHODS])''')
R('take("warn", f"Data uji hanya {n_test} sampel (1 sampel',
  '''if HAS_AUC:
                    take("info", f"AUC-ROC tertinggi: <b>{METHOD_SHORT[dsum['test_auc_mean'].idxmax()]}</b> "
                                 f"({dsum['test_auc_mean'].max():.3f}); makin dekat 1, makin baik model memisahkan dua kelas.")
                take("warn", f"Data uji hanya {n_test} sampel (1 sampel''')

# 5) tab baru "Hasil Akhir & Model"
R('t = st.tabs(["📊 Perbandingan Metode", "🗂️ Kinerja Detail", "🧬 Seleksi Fitur", "🧪 Uji Statistik", "⚙️ Parameter"])',
  '''t = st.tabs(["📊 Perbandingan Metode", "🗂️ Kinerja Detail", "🧬 Seleksi Fitur", "🧪 Uji Statistik", "⚙️ Parameter",
                 "🏆 Hasil Akhir & Model"])
    with t[5]:
        tab_hasil_akhir()''')

R("def page_beranda():", '''def tab_hasil_akhir():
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
        st.code('b = joblib.load("' + fname + '")\\n'
                'y_pred = b["model"].predict(X_baru[:, b["feature_idx"]])      # X_baru = semua fitur asli, urutan kolom sama\\n'
                'skor   = b["model"].decision_function(X_baru[:, b["feature_idx"]])', language="python")


def page_beranda():''')

# 6) ROC + AUC di Kinerja Detail
R('for k, n_ in [("test_acc", "Accuracy"), ("test_precision", "Precision"), ("test_recall", "Recall"),\n'
  '                              ("test_f1", "F1"), ("test_macro_f1", "Macro-F1"), ("test_bal_acc", "Balanced Acc")]:',
  'for k, n_ in [("test_acc", "Accuracy"), ("test_precision", "Precision"), ("test_recall", "Recall"),\n'
  '                              ("test_f1", "F1"), ("test_macro_f1", "Macro-F1"), ("test_bal_acc", "Balanced Acc")] '
  '+ ([("test_auc", "AUC-ROC")] if HAS_AUC else []):')
R('        with card():\n            ctitle("📋 Metrik lengkap (rata-rata ± simpangan baku antar seed)")',
  '''        if HAS_AUC and ROC is not None:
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
            ctitle("📋 Metrik lengkap (rata-rata ± simpangan baku antar seed)")''')

# 7) uji statistik & sensitivitas
R('["test_acc", "n_sel"], horizontal=True,', '[m_ for m_ in ["test_acc", "test_auc", "n_sel"] if m_ in set(PAIR.metric)], horizontal=True,')
R('format_func=lambda x: "Akurasi uji" if x == "test_acc" else "Jumlah fitur terpilih")',
  'format_func=lambda x: {"test_acc": "Akurasi uji", "test_auc": "AUC-ROC uji", "n_sel": "Jumlah fitur terpilih"}[x])')
R('sc = 100 if mt_ == "test_acc" else 1', 'sc = 1 if mt_ == "n_sel" else 100')
R('pw2["metric"].map({"test_acc": "Akurasi uji", "n_sel": "Jumlah fitur"})',
  'pw2["metric"].map({"test_acc": "Akurasi uji", "test_auc": "AUC-ROC uji", "n_sel": "Jumlah fitur"})')

# 8) interpretasi, alur, kamus
R('take("info", f"Efek hibridisasi SA (M4 vs M2)',
  '''if HAS_AUC:
                take("info", f"AUC-ROC (kemampuan memisahkan kelas): M1 {base.test_auc_mean:.3f}, "
                             f"M4 {r4.test_auc_mean:.3f}, M5 {r5.test_auc_mean:.3f}.")
            take("info", f"Efek hibridisasi SA (M4 vs M2)''')
R("Accuracy, Precision, Recall, F1, confusion matrix.", "Accuracy, Precision, Recall, F1, AUC-ROC, confusion matrix.")
R("- **Jaccard**: ukuran kesamaan dua subset fitur (irisan / gabungan).",
  "- **Jaccard**: ukuran kesamaan dua subset fitur (irisan / gabungan).\n"
  "- **AUC-ROC**: luas di bawah kurva ROC; 1 = pemisahan kelas sempurna, 0,5 = sama dengan menebak.\n"
  "- **Hasil terbaik**: run (seed) dengan akurasi CV training tertinggi. **Rata-rata seed**: rata-rata seluruh seed.")

# 9) unduhan data tambahan
R('"convergence.csv": "Kurva konvergensi"}',
  '''"convergence.csv": "Kurva konvergensi", "hasil_terbaik.csv": "Hasil terbaik per metode",
                     "hasil_rata_rata_seed.csv": "Hasil rata-rata seed", "roc_curve_best.csv": "Titik kurva ROC (run terbaik)"}
            files = {f: d_ for f, d_ in files.items() if (DATA_DIR / f).exists()}''')

new = src
for old, rep_ in edits:
    n = new.count(old)
    if n != 1:
        bad.append((n, old[:70].replace("\n", "\\n")))
    else:
        new = new.replace(old, rep_)
if bad:
    print("GAGAL, app.py tidak diubah. Titik ubah yang tidak cocok (jumlah ditemukan, teks):")
    for b in bad:
        print("  ", b)
    sys.exit(1)
shutil.copy(path, path.with_name("app_backup.py"))
path.write_text(new, encoding="utf-8")
print(f"OK: {len(edits)} perubahan diterapkan. Cadangan: app_backup.py")
