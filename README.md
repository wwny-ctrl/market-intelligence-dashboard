# ============================================================
# DSS INVESTASI SAHAM - PANDUAN MENJALANKAN
# ============================================================

## 📁 STRUKTUR FILE YANG DIBUTUHKAN

Pastikan semua file berada dalam satu folder yang sama:

    📂 folder_project/
    ├── app.py
    ├── requirements.txt
    ├── master_stock_data.csv
    └── historical_stock_data.csv

---

## 🚀 CARA MENJALANKAN DI WINDOWS POWERSHELL

### Langkah 1 — Buka PowerShell
Tekan `Win + X` → pilih "Windows PowerShell" atau "Terminal"

### Langkah 2 — Masuk ke folder project
```powershell
cd C:\path\ke\folder_project
```
Contoh:
```powershell
cd C:\Users\NamaKamu\Desktop\dss_saham
```

### Langkah 3 — Install dependencies (sekali saja)
```powershell
pip install -r requirements.txt
```

### Langkah 4 — Jalankan dashboard
```powershell
streamlit run app.py
```

Browser akan terbuka otomatis di: http://localhost:8501

---

## ⚙️ JIKA PYTHON/PIP BELUM TERINSTALL

Download Python dari: https://www.python.org/downloads/
Centang "Add Python to PATH" saat instalasi.

---

## 🔧 TROUBLESHOOTING

| Masalah | Solusi |
|--------|--------|
| `streamlit not found` | Jalankan: `pip install streamlit` |
| `ModuleNotFoundError` | Jalankan: `pip install -r requirements.txt` |
| File CSV tidak ditemukan | Pastikan CSV ada di folder yang sama dengan app.py |
| Port sudah dipakai | Jalankan: `streamlit run app.py --server.port 8502` |

---

## 📊 FITUR DASHBOARD

1. Executive Overview — KPI, scatter plot, market cap
2. Decision Under Certainty — Ranking return historis
3. Decision Under Risk (EV) — Expected Value per skenario
4. Decision Under Uncertainty — Maximax, Maximin, Minimax Regret
5. Probabilistic Modeling — Logistic Regression prediksi naik/turun
6. Utility & Risk Preference — Conservative / Moderate / Aggressive
7. Simulation & Monte Carlo — 500–5000 iterasi + sensitivity analysis
8. DSS Integration Score — Skor gabungan 6 metode
9. Final Recommendation — Rekomendasi saham terbaik

---

© 2025 DSS Analytics | IDX Equity Market
