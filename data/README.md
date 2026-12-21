# Data untuk Dashboard: Hybrid GA-SA-SVM

Metode: M1 SVM | M2 GA-SVM | M3 SA-SVM | M4 GA-SA-SVM | M5 GA-SA-SVM Modified. Dataset: Breast Cancer, Ionosphere.
Kelas positif = label 1 (Malignant / Good). Semua metrik test dihitung pada data testing (20%) yang tidak ikut optimasi.

## final_runs.csv  (1 baris = 1 run; M1 hanya 1 run per dataset)
dataset, method, tag, seed, parameter terpilih (C, gamma, pop, pc, pm, T0, beta, N, lam),
fitness (nilai fitness terbaik), acc_cv (akurasi CV 5-fold training dari subset terbaik),
n_sel (jumlah fitur terpilih), n_total (|F|), reduction_pct = (|F|-|S|)/|F|*100,
test_acc / test_precision / test_recall / test_f1 / test_macro_f1 / test_bal_acc / test_auc (AUC-ROC),
tn, fp, fn, tp (confusion matrix; baris=aktual, kelas 0 lalu 1),
calls (jumlah evaluasi fitness), unique_evals (evaluasi unik, bukan cache), iters (generasi GA / langkah temperatur SA), time_s,
mask (string bit '1010..'), selected_features (dipisah '|'), is_representative (True = run dipilih berdasarkan acc_cv training).

## summary_table.csv : <metrik>_mean dan <metrik>_std per (dataset, method); n_runs = jumlah run.
## tuning_trials.csv : semua percobaan Random Search (tuning_score = skor pemilihan parameter, BUKAN modified fitness).
## lambda_runs.csv / lambda_summary.csv : sweep lambda untuk M5 dengan parameter lain tetap (tag = M5_lam<nilai>).
## parameter_analysis.csv : untuk tiap dataset, method, parameter, value -> tuning_score_mean, acc_cv_mean, n_sel_mean, time_s_mean, n_trials.
## feature_frequency.csv : selected_freq = proporsi run (0-1) yang memilih fitur tsb.
## convergence.csv : best_fitness dan best_acc_cv vs evals (rata-rata antar seed dapat dihitung di dashboard).
## pairwise_tests.csv : uji Mann-Whitney U antar metode (metric: test_acc / n_sel).
## dataset_info.json, config.json, best_params.json : metadata dan konfigurasi.

Catatan: kolom fitness untuk M5 = CF_lam = lam*Acc - (1-lam)*|S|/|F| (modified fitness sebenarnya), sehingga tidak sebanding langsung dengan fitness M2-M4 (= acc_cv).
Untuk perbandingan seragam gunakan acc_cv atau kolom cf_lam0.6 ... cf_lam0.9 (CF dihitung ulang untuk SEMUA metode). tuning_score di tuning_trials.csv hanya skor pemilihan konfigurasi, bukan modified fitness.
evals_to_best = evaluasi ke-berapa solusi terbaik pertama kali ditemukan. lambda_summary.csv: cf_fitness, acc_term (lam*Acc), penalty_term ((1-lam)*|S|/|F|).
pairwise_tests.csv: p_mannwhitney (uji utama), p_wilcoxon_seedpaired (sensitivitas, pairing nominal), kolom *_holm = setelah koreksi Holm.

## Hasil akhir & model (bagian 15 notebook)
hasil_terbaik.csv : 1 baris per (dataset, method) = run dengan acc_cv training tertinggi (is_representative), lengkap dengan metrik test, test_auc, subset fitur, dan model_file.
hasil_rata_rata_seed.csv : <metrik>_mean dan <metrik>_std seluruh seed (test_auc = AUC-ROC pada data testing, kelas positif = label 1).
hasil_akhir.xlsx : gabungan Hasil_Terbaik, Rata2_Seed, Semua_Run.  roc_curve_best.csv/.png : kurva ROC run terbaik.
models/*.joblib : dict(model=Pipeline(StandardScaler+SVC), feature_idx, feature_names, params, ...). Pakai model.predict(X[:, feature_idx]).
