# Dashboard GA-SA-SVM (Streamlit)

## Struktur
```
dashboard_app/
├── app.py              # aplikasi utama
├── requirements.txt
├── .streamlit/config.toml
└── data/               # CSV/JSON hasil notebook
```

## Jalankan lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud
1. Upload isi folder ini ke repo GitHub (`app.py` dan folder `data/` harus ikut).
2. Buka https://share.streamlit.io -> New app -> pilih repo, branch, dan main file `app.py`.
3. Deploy. Tidak perlu secrets.

## Memperbarui hasil
Ganti file di `data/` dengan keluaran terbaru dari notebook (nama file sama), lalu commit/push.
