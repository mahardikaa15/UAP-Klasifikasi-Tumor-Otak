# 🧠 Klasifikasi Tumor Otak dari Citra MRI

Proyek UAP Machine Learning 2026 — Laboratorium Informatika, Universitas Muhammadiyah Malang.
Aplikasi web berbasis **Streamlit** yang mengklasifikasikan citra MRI otak ke 4 kelas dan menjelaskan keputusan model dengan **Grad-CAM**.

> ⚠️ Hanya untuk pembelajaran. Bukan alat diagnosis medis.

**🔗 Live demo:** https://uap-klasifikasi-tumor-otak.streamlit.app/

## 1. Deskripsi proyek
- **Latar belakang:** tumor otak perlu dikenali sejak dini, dan interpretasi citra MRI membutuhkan tenaga ahli. Proyek ini mengeksplorasi apakah deep learning dengan transfer learning dapat membantu mengklasifikasikan jenis tumor, sekaligus transparan lewat XAI.
- **Tujuan:** (1) membandingkan dua arsitektur CNN, (2) menjelaskan prediksi dengan Grad-CAM, (3) mendeploy hasilnya sebagai aplikasi web publik.
- **Kelas:** glioma, meningioma, notumor, pituitary.

## 2. Dataset
[Brain Tumor MRI Dataset — Masoud Nickparvar (Kaggle)](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset), 7.200 citra, gabungan figshare, SARTAJ, dan Br35H.

| Tahap | Jumlah |
|---|---|
| Asli (Training / Testing) | `5.600` / `1.600` |
| Duplikat di Training dihapus | `171` |
| Duplikat di Testing dihapus | `16` |
| Kebocoran Training→Testing dihapus | `0` |
| Akhir (Training / Testing) | `5.429` / `1.584` |

Preprocessing: hapus duplikat (MD5), crop margin hitam, resize 224×224, augmentasi saat training (flip, rotasi, zoom, kontras), class weight.

## 3. Instalasi dan menjalankan lokal
Prasyarat: Python 3.11 atau lebih baru, [PDM](https://pdm-project.org), dan VS Code.
```bash
git clone <URL_REPO_INI>
cd <NAMA_REPO>
pdm install          # membuat .venv dan memasang dependensi dari pdm.lock
pdm run start        # sama dengan: streamlit run app.py
```
Buka http://localhost:8501 di browser.

**Di VS Code:** buka folder proyek (File → Open Folder), tekan `Ctrl+Shift+P` → *Python: Select Interpreter* → pilih `.venv` di folder proyek, lalu jalankan `pdm run start` di terminal bawaan VS Code (Terminal → New Terminal).

Tanpa PDM: `pip install -r requirements.txt` lalu `streamlit run app.py` (file ini juga dipakai Streamlit Community Cloud).

Pastikan folder `models/` berisi `MobileNetV2_final.keras`, `class_names.json`, `config.json` (dan opsional `ResNet50V2_final.keras`).
Model dihasilkan oleh notebook `notebooks/UAP_ML_Brain_Tumor_MRI.ipynb` (jalankan di Google Colab dengan GPU T4).

## 4. Deskripsi model
| | MobileNetV2 | ResNet50V2 |
|---|---|---|
| Jenis | CNN ringan (depthwise separable conv) | CNN residual dalam |
| Bobot awal | ImageNet | ImageNet |
| Head | GlobalAvgPool → Dropout(0.3) → Dense(4, softmax) | sama |
| Strategi | Fase 1: backbone beku. Fase 2: fine-tuning 30 layer terakhir | Fase 1: backbone beku. Fase 2: fine-tuning 40 layer terakhir |
| Optimizer | Adam (1e-3 lalu 1e-5) | sama |

Peningkatan akurasi: pembersihan data, crop margin, class weight, fine-tuning, dan ensemble rata-rata probabilitas.
XAI: Grad-CAM pada feature map konvolusi terakhir (tersedia di tab Prediksi).

## 5. Hasil dan analisis
Hasil pada data **Testing** bersih:

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|
| MobileNetV2 | `0,8845` | `0,8897` | `0,8830` | `0,8809` |
| ResNet50V2 | `0,9489` | `0,9496` | `0,9481` | `0,9478` |

![Perbandingan](assets/figures/05_model_comparison.png)
![Confusion matrix MobileNetV2](assets/figures/cm_MobileNetV2.png)
![Confusion matrix ResNet50V2](assets/figures/cm_ResNet50V2.png)

**Analisis:** `ISI — model terbaik, kelas tersulit, tanda overfitting, trade-off ukuran dan kecepatan, keterbatasan.`

## 6. Deploy ke Streamlit Community Cloud
1. Push repo ke GitHub (publik). `requirements.txt` harus ada di root repo.
2. Buka https://share.streamlit.io → **Create app** → pilih repo, branch `main`, file `app.py`.
3. **Advanced settings** → pilih versi Python yang sama dengan yang dipakai saat pengujian lokal.
4. Klik **Deploy**, lalu tempel link `*.streamlit.app` ke bagian *Live demo* di atas dan ke spreadsheet.

## 7. Struktur repo
```
app.py            # antarmuka Streamlit
utils.py          # preprocessing, prediksi, Grad-CAM
requirements.txt   # dipakai Streamlit Cloud
pyproject.toml    # konfigurasi PDM
pdm.lock
models/           # model .keras, class_names.json, config.json
assets/           # model_comparison.csv + figures/ untuk tab Performa
samples/          # (opsional) beberapa gambar contoh
notebooks/        # notebook training
```
