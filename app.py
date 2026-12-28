import base64
import html
import io
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

st.set_page_config(page_title="Klasifikasi tumor otak pada citra MRI", layout="wide",
                   initial_sidebar_state="expanded")

BASE = Path(__file__).parent
SAMPLES_DIR = BASE / "samples"
ASSETS_DIR = BASE / "assets"

# ───────────────────────── gaya ─────────────────────────
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Sans+Condensed:wght@500;600&display=swap');
:root{--bg:#E4EDF2;--ink:#16202A;--muted:#55636E;--line:#BFCDD6;--accent:#1A6FA0;--amber:#F2C94C;--ochre:#8A5A00;--band:#0F2F3D;}
html, body, .stApp, .stApp *:not([data-testid="stIconMaterial"]){font-family:'IBM Plex Sans',system-ui,-apple-system,'Segoe UI',sans-serif;}
.stApp{background:var(--bg);color:var(--ink);}
[data-testid="stAppViewContainer"]{background-color:var(--bg);background-image:linear-gradient(rgba(26,111,160,.08) 1px,transparent 1px),linear-gradient(90deg,rgba(26,111,160,.08) 1px,transparent 1px);background-size:32px 32px;}
[data-testid="stMain"], section.main{overflow-x:hidden;}
[data-testid="stHeader"]{background:var(--band);}
[data-testid="stHeader"] button, [data-testid="stHeader"] svg{color:#DCE4EA;}
:root{--pt:4.5rem;}
[data-testid="stAppDeployButton"]{display:none;}
footer{visibility:hidden;}
.block-container, [data-testid="stMainBlockContainer"]{padding-top:var(--pt);padding-bottom:3rem;max-width:1320px;}
[data-testid="stSidebar"]{background:#12394A;border-right:1px solid #0B2530;}

.stApp .st-key-masthead{box-sizing:border-box;width:calc(100% + 1998px) !important;max-width:none !important;position:relative;background:var(--band);margin:calc(-1 * var(--pt)) -999px .6rem;padding:calc(var(--pt) + .5rem) 999px 1.7rem;overflow:hidden;}
.st-key-masthead [data-testid="stMarkdownContainer"]{overflow:visible;}
.st-key-masthead::after{content:"";position:absolute;left:999px;right:999px;bottom:0;height:4px;background:linear-gradient(90deg,#C23B4E 0 25%,#2D6CB0 25% 50%,#2E9150 50% 75%,#0E9490 75% 100%);}
.top{position:relative;}
.top .art{position:absolute;right:0;top:50%;transform:translateY(-50%);height:300px;pointer-events:none;-webkit-mask-image:radial-gradient(closest-side,#000 60%,transparent 100%);mask-image:radial-gradient(closest-side,#000 60%,transparent 100%);}
.stApp .st-key-masthead .top h1{color:#F4F7F9;}
.st-key-masthead .top .lead{color:#AEBBC5;}
.st-key-masthead .notice{border-left-color:var(--amber);color:#DCE4EA;margin-bottom:0;}
.top h1{font-family:'IBM Plex Sans Condensed','IBM Plex Sans',sans-serif;font-weight:600;font-size:40px;line-height:1.1;letter-spacing:-.01em;margin:0 0 10px;padding:0;color:var(--ink);}
.top .lead{color:var(--muted);font-size:16px;line-height:1.55;max-width:68ch;margin:0 0 16px;}
.notice{border-left:3px solid var(--ochre);padding:2px 0 2px 12px;margin:0 0 18px;font-size:14px;color:var(--ink);max-width:80ch;}

button[data-baseweb="tab"]{font-size:15px;color:var(--muted);padding-left:0;padding-right:0;margin-right:26px;}
button[data-baseweb="tab"][aria-selected="true"]{color:var(--ink);font-weight:600;}
[data-baseweb="tab-highlight"]{background:var(--accent);height:2px;}
[data-baseweb="tab-border"]{background:var(--line);}

.viewer{position:relative;background:#000;border-radius:3px;height:min(540px,62vh);min-height:360px;display:flex;align-items:center;justify-content:center;overflow:hidden;}
.viewer img{max-width:100%;max-height:100%;object-fit:contain;display:block;}
.ov{position:absolute;color:var(--amber);font-size:13px;line-height:1.4;padding:12px 14px;text-shadow:0 1px 2px rgba(0,0,0,.95);font-variant-numeric:tabular-nums;max-width:48%;}
.ov b{font-weight:600;}
.ov.tl{top:0;left:0;}.ov.tr{top:0;right:0;text-align:right;}
.ov.bl{bottom:0;left:0;}.ov.br{bottom:0;right:0;text-align:right;}
.viewer .empty{color:#9AA7B0;font-size:15px;line-height:1.55;max-width:300px;text-align:center;padding:0 16px;}

.stApp .res .cls{font-family:'IBM Plex Sans Condensed','IBM Plex Sans',sans-serif;font-weight:600;font-size:46px;line-height:1.05;letter-spacing:-.01em;margin:0;}
.res .conf{font-size:16px;margin-top:8px;}
.res .conf .n{font-weight:600;font-variant-numeric:tabular-nums;}
.res .conf.low{color:var(--ochre);}
.res .conf.hi{color:#1E6B45;}
.res .desc{color:var(--muted);margin:14px 0 24px;max-width:46ch;line-height:1.55;font-size:15px;}
.res .sub{font-size:13px;color:var(--muted);margin:0 0 10px;}
.bars{display:grid;gap:11px;}
.bar{display:grid;grid-template-columns:140px 1fr 58px;align-items:center;gap:12px;font-size:14px;}
.bar .track{height:8px;background:#CFDBE3;border-radius:1px;overflow:hidden;}
.bar .fill{height:100%;}
.bar:not(.top) .fill{opacity:.5;}
.bar.top .name{font-weight:600;}
.bar .val{text-align:right;font-variant-numeric:tabular-nums;}
.res.empty-state{color:var(--muted);font-size:15px;line-height:1.6;max-width:44ch;padding-top:6px;}

table.perf{border-collapse:collapse;width:100%;font-size:14px;background:#fff;border:1px solid var(--line);}
table.perf th{background:#EEF4F7;font-weight:500;color:var(--muted);text-align:right;padding:10px 14px;border-bottom:1px solid var(--line);}
table.perf td{text-align:right;padding:10px 14px;border-bottom:1px solid #E3E8EB;font-variant-numeric:tabular-nums;}
table.perf th:first-child, table.perf td:first-child{text-align:left;font-weight:600;}
table.perf td.best{font-weight:600;color:#1E6B45;background:#E1F1E7;}
.table-wrap{overflow-x:auto;margin-bottom:8px;}
.note{color:var(--muted);font-size:13px;margin:4px 0 22px;}
.stApp .about h3{font-family:'IBM Plex Sans Condensed','IBM Plex Sans',sans-serif;font-weight:600;font-size:24px;margin:26px 0 8px;}
.about p, .about li{max-width:70ch;line-height:1.6;font-size:15px;}
.foot{color:var(--muted);font-size:13px;margin-top:40px;border-top:1px solid var(--line);padding-top:12px;}
@media (max-width:1100px){.top .art{display:none;}}
@media (max-width:900px){.viewer{height:380px;}.bar{grid-template-columns:110px 1fr 52px;}.st-key-masthead{box-sizing:border-box;width:calc(100% + 1998px) !important;max-width:none !important;background:#16202A;margin:calc(-1 * var(--pt)) -999px .6rem;padding:calc(var(--pt) + .5rem) 999px 1.7rem;overflow:hidden;}
.st-key-masthead [data-testid="stMarkdownContainer"]{overflow:visible;}
.top{position:relative;}
.top .art{position:absolute;right:0;top:50%;transform:translateY(-50%);height:300px;pointer-events:none;-webkit-mask-image:radial-gradient(closest-side,#000 60%,transparent 100%);mask-image:radial-gradient(closest-side,#000 60%,transparent 100%);}
.stApp .st-key-masthead .top h1{color:#F4F7F9;}
.st-key-masthead .top .lead{color:#AEBBC5;}
.st-key-masthead .notice{border-left-color:var(--amber);color:#DCE4EA;margin-bottom:0;}
.top h1{font-size:30px;}.res .cls{font-size:36px;}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

import math


def _lerp_color(t, stops=("#4F9BC4", "#35C2A3", "#F2C94C", "#F28B4B")):
    t = min(max(t, 0), 1) * (len(stops) - 1)
    i = min(int(t), len(stops) - 2)
    f = t - i
    a, b = stops[i], stops[i + 1]
    ch = [round(int(a[j:j + 2], 16) * (1 - f) + int(b[j:j + 2], 16) * f) for j in (1, 3, 5)]
    return "#%02x%02x%02x" % tuple(ch)


def _art_uri():
    """Ornamen header: garis kontur seperti peta intensitas citra, dengan penanda fokus berwarna amber."""
    cx, cy = 200, 205
    parts = []
    for k in range(1, 15):
        a, b = 14 * k + 14, (14 * k + 14) * 1.1
        pts = []
        for j in range(121):
            t = 2 * math.pi * j / 120
            r = 1 + 0.05 * math.sin(3 * t + k * 0.35) + 0.03 * math.sin(5 * t - k * 0.2)
            pts.append(f"{cx + a * r * math.cos(t) + k * 0.8:.1f},{cy + b * r * math.sin(t):.1f}")
        parts.append(f'<polygon points="{" ".join(pts)}" fill="none" stroke="{_lerp_color((14 - k) / 13)}" '
                     f'stroke-opacity="{0.9 - 0.045 * k:.2f}" stroke-width="1.2"/>')
    fx, fy = 244, 168
    parts.append(f'<circle cx="{fx}" cy="{fy}" r="7" fill="none" stroke="#F2C94C" stroke-width="1.5"/>')
    parts.append(f'<circle cx="{fx}" cy="{fy}" r="20" fill="none" stroke="#F2C94C" stroke-width="1" '
                 f'stroke-opacity=".7" stroke-dasharray="3 4"/>')
    for dx, dy in [(-34, 0), (26, 0), (0, -34), (0, 26)]:
        x1, y1 = fx + dx, fy + dy
        x2, y2 = (x1 + 8, y1) if dy == 0 else (x1, y1 + 8)
        parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#F2C94C" stroke-width="1.5"/>')
    for i in range(0, 380, 10):
        ln = 12 if i % 50 == 0 else 6
        parts.append(f'<line x1="0" y1="{10 + i}" x2="{ln}" y2="{10 + i}" stroke="#9DB7C8" stroke-opacity=".45"/>')
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 400" width="400" height="400">'
           + "".join(parts) + "</svg>")
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


# header tampil lebih dulu, sebelum TensorFlow dimuat
with st.container(key="masthead"):
    st.markdown(
        '<div class="top"><img class="art" alt="" aria-hidden="true" src="' + _art_uri() + '">'
        '<h1>Klasifikasi tumor otak pada citra MRI</h1>'
        '<p class="lead">Unggah satu citra MRI otak. Model mengelompokkannya ke glioma, meningioma, tumor pituitari, '
        'atau tanpa tumor, lalu memperlihatkan bagian citra yang paling memengaruhi keputusannya.</p></div>'
        '<p class="notice">Dibuat untuk pembelajaran. Hasil model bukan diagnosis medis dan tidak menggantikan '
        'penilaian dokter atau radiologi.</p>',
        unsafe_allow_html=True,
    )

with st.spinner("Memuat TensorFlow, harap tunggu sebentar..."):
    import utils

DISPLAY = {"glioma": "Glioma", "meningioma": "Meningioma",
           "notumor": "Tidak ada tumor", "pituitary": "Tumor pituitari"}
INFO = {
    "glioma": "Tumor yang berasal dari sel glia, yaitu sel penunjang saraf di otak.",
    "meningioma": "Tumor yang tumbuh dari meninges, selaput pelindung otak dan sumsum tulang belakang.",
    "notumor": "Model tidak menemukan pola yang menyerupai tumor pada citra ini.",
    "pituitary": "Tumor pada kelenjar hipofisis (pituitari) di dasar otak.",
}


CLS_COLOR = {"glioma": "#B5304A", "meningioma": "#2D6CB0", "notumor": "#277A43", "pituitary": "#0B7773"}


def color(c):
    return CLS_COLOR.get(c, "#55636E")


def label(c):
    return DISPLAY.get(c, c)


def pct(v, d=1):
    return f"{v * 100:.{d}f}".replace(".", ",") + "%"


def data_uri(arr, max_side=720):
    im = Image.fromarray(arr)
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def viewer_html(img=None, tl="", tr="", bl="", br="", accent="#000"):
    if img is None:
        return ('<div class="viewer"><div class="empty">Belum ada citra. Unggah MRI atau pilih gambar contoh '
                'di panel kiri.</div></div>')
    return (f'<div class="viewer" style="border-top:4px solid {accent}"><img src="{data_uri(img)}" alt="Citra MRI">'
            f'<div class="ov tl">{tl}</div><div class="ov tr">{tr}</div>'
            f'<div class="ov bl">{bl}</div><div class="ov br">{br}</div></div>')


@st.cache_resource(show_spinner="Memuat model...")
def get_model(name):
    return utils.load_model(name)


@st.cache_data
def get_meta():
    return utils.load_class_names(), utils.load_config()


models_available = utils.available_models()
if not models_available or not (utils.MODEL_DIR / "class_names.json").exists():
    st.error("File model belum ditemukan. Letakkan `MobileNetV2_final.keras` (dan/atau `ResNet50V2_final.keras`), "
             "`class_names.json`, serta `config.json` di folder `models/`.")
    st.stop()

class_names, config = get_meta()

# ───────────────────────── panel kiri (input) ─────────────────────────
with st.sidebar:
    st.markdown("### Citra masukan")
    uploaded = st.file_uploader("Unggah citra MRI (JPG atau PNG)", type=["jpg", "jpeg", "png"])
    sample_files = sorted(p for p in SAMPLES_DIR.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    sample_choice = None
    if sample_files:
        sample_choice = st.selectbox("Atau pilih gambar contoh", ["Pilih contoh"] + [p.name for p in sample_files])

    st.markdown("### Pengaturan")
    options = list(models_available)
    if len(models_available) > 1:
        options.append("Ensemble (rata-rata keduanya)")
    choice = st.selectbox("Model", options)
    use_crop = st.toggle("Crop margin otomatis", value=bool(config.get("use_crop", True)),
                         help="Memotong area hitam di sekitar otak, sama seperti saat training.")
    target_choice = st.selectbox("Kelas yang dijelaskan Grad-CAM",
                                 ["Sesuai prediksi"] + [label(c) for c in class_names])
    alpha = st.slider("Intensitas heatmap", 0.1, 0.9, 0.4, 0.05)
    threshold = st.slider("Batas keyakinan minimum", 0.3, 0.95, 0.6, 0.05,
                          help="Di bawah batas ini, hasil ditandai kurang yakin.")

pil_img, source_name = None, None
if uploaded is not None:
    pil_img, source_name = Image.open(uploaded), uploaded.name
elif sample_choice and sample_choice != "Pilih contoh":
    pil_img, source_name = Image.open(SAMPLES_DIR / sample_choice), sample_choice

tab_pred, tab_perf, tab_about = st.tabs(["Prediksi", "Performa model", "Tentang"])

# ───────────────────────── tab prediksi ─────────────────────────
with tab_pred:
    left, right = st.columns([1.25, 1], gap="large")

    if pil_img is None:
        with left:
            st.markdown(viewer_html(None), unsafe_allow_html=True)
        with right:
            st.markdown('<div class="res empty-state">Hasil prediksi, peluang tiap kelas, dan penjelasan Grad-CAM '
                        'akan tampil di sini setelah ada citra.</div>', unsafe_allow_html=True)
    else:
        rgb, arr = utils.prepare_image(pil_img, use_crop=use_crop)
        orig = np.array(pil_img.convert("RGB"))

        is_ens = choice.startswith("Ensemble")
        names = models_available if is_ens else [choice]
        loaded = {n: get_model(n) for n in names}
        with st.spinner("Menghitung prediksi..."):
            probs = utils.ensemble_probs(list(loaded.values()), arr) if is_ens \
                else utils.predict_probs(loaded[choice], arr)
        top = int(np.argmax(probs))
        conf = float(probs[top])

        target_idx = top if target_choice == "Sesuai prediksi" \
            else [label(c) for c in class_names].index(target_choice)

        cams = {}
        for n in names:
            cam, k, pr = utils.gradcam(loaded[n], arr, class_idx=target_idx)
            cams[n] = utils.overlay(rgb, cam, alpha=alpha)

        # opsi tampilan viewer
        views = {"Citra asli": orig}
        if use_crop:
            views["Setelah crop"] = rgb
        for n in names:
            views["Grad-CAM" if len(names) == 1 else f"Grad-CAM {n}"] = cams[n]
        view_names = list(views)
        default_view = next(v for v in view_names if v.startswith("Grad-CAM"))

        with left:
            viewer_slot = st.empty()
            view = st.segmented_control("Tampilan", view_names, default=default_view,
                                        label_visibility="collapsed") or default_view
            img = views[view]
            if view.startswith("Grad-CAM"):
                bl = f"Grad-CAM untuk kelas {html.escape(label(class_names[target_idx]))}"
                st.caption("Area kuning sampai merah paling memengaruhi keputusan model. "
                           "Ini bukan penanda lokasi tumor yang sudah diverifikasi.")
            else:
                bl = view
            h, w = img.shape[:2]
            viewer_slot.markdown(viewer_html(
                img,
                tl=f"<b>{html.escape(label(class_names[top]))}</b> {pct(conf)}<br>{html.escape(choice)}",
                tr=html.escape(source_name or ""),
                bl=bl,
                br=f"{w} × {h} px",
                accent=color(class_names[top]),
            ), unsafe_allow_html=True)

        # panel hasil
        hi = conf >= 0.9
        if hi:
            level, low = "tinggi", False
        elif conf >= threshold:
            level, low = "sedang", False
        else:
            level, low = f"rendah, di bawah batas {pct(threshold, 0)}", True

        bars = ""
        for i, c in enumerate(class_names):
            cls = "bar top" if i == top else "bar"
            bars += (f'<div class="{cls}"><span class="name">{html.escape(label(c))}</span>'
                     f'<span class="track"><span class="fill" style="width:{probs[i] * 100:.1f}%;display:block;background:{color(c)}"></span></span>'
                     f'<span class="val">{pct(float(probs[i]))}</span></div>')

        with right:
            st.markdown(
                f'<div class="res"><p class="cls" style="color:{color(class_names[top])}">{html.escape(label(class_names[top]))}</p>'
                f'<div class="conf{" low" if low else (" hi" if hi else "")}">Keyakinan <span class="n">{pct(conf)}</span>, {level}</div>'
                f'<p class="desc">{html.escape(INFO.get(class_names[top], ""))}</p>'
                f'<p class="sub">Peluang tiap kelas</p><div class="bars">{bars}</div></div>',
                unsafe_allow_html=True)
            if low:
                st.write("")
                st.caption("Keyakinan model rendah. Anggap hasil ini tidak pasti.")
            st.write("")
            report = pd.DataFrame({"kelas": class_names, "probabilitas": probs})
            st.download_button("Unduh probabilitas (CSV)", report.to_csv(index=False).encode(),
                               file_name=f"prediksi_{Path(source_name).stem}.csv", mime="text/csv")

# ───────────────────────── tab performa ─────────────────────────
HEAD = {"Accuracy": "Akurasi", "Precision (macro)": "Presisi (macro)", "Recall (macro)": "Recall (macro)",
        "F1 (macro)": "F1 (macro)", "F1 (weighted)": "F1 (weighted)", "Params (juta)": "Parameter (juta)",
        "Latensi (ms/gambar)": "Latensi (ms/gambar)", "Waktu training (menit)": "Waktu training (menit)"}
HIGHER = {"Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)", "F1 (weighted)"}
LOWER = {"Latensi (ms/gambar)", "Waktu training (menit)"}


def perf_table(df):
    cols = [c for c in df.columns if c in HEAD]
    best = {}
    for c in cols:
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().any() and c in HIGHER:
            best[c] = s.max()
        elif s.notna().any() and c in LOWER:
            best[c] = s.min()
    out = '<div class="table-wrap"><table class="perf"><thead><tr><th>Model</th>'
    out += "".join(f"<th>{HEAD[c]}</th>" for c in cols) + "</tr></thead><tbody>"
    for model, row in df.iterrows():
        out += f"<tr><td>{html.escape(str(model))}</td>"
        for c in cols:
            v = pd.to_numeric(row[c], errors="coerce")
            if pd.isna(v):
                out += "<td>-</td>"
                continue
            txt = f"{v:.4f}" if c in HIGHER else f"{v:.2f}"
            cls = ' class="best"' if c in best and abs(v - best[c]) < 1e-12 else ""
            out += f"<td{cls}>{txt.replace('.', ',')}</td>"
        out += "</tr>"
    return out + "</tbody></table></div>"


with tab_perf:
    csv_path = next((p for p in [ASSETS_DIR / "model_comparison_with_ensemble.csv",
                                 ASSETS_DIR / "model_comparison.csv"] if p.exists()), None)
    st.markdown("### Perbandingan model pada data Testing")
    if csv_path is None:
        st.info("Letakkan `model_comparison_with_ensemble.csv` dari notebook ke folder `assets/` "
                "untuk menampilkan tabel di sini.")
    else:
        st.markdown(perf_table(pd.read_csv(csv_path).set_index("Model")), unsafe_allow_html=True)
        st.markdown('<p class="note">Nilai tebal berlatar hijau adalah yang terbaik pada kolomnya. '
                    'Untuk latensi dan waktu training, yang terbaik adalah nilai terkecil.</p>',
                    unsafe_allow_html=True)

    figs = [
        ("05_model_comparison.png", "Perbandingan metrik"),
        ("06_gradcam_samples.png", "Contoh Grad-CAM pada data Testing"),
        ("hist_MobileNetV2.png", "Kurva training MobileNetV2"),
        ("hist_ResNet50V2.png", "Kurva training ResNet50V2"),
        ("cm_MobileNetV2.png", "Confusion matrix MobileNetV2"),
        ("cm_ResNet50V2.png", "Confusion matrix ResNet50V2"),
    ]
    shown = [(ASSETS_DIR / "figures" / f, c) for f, c in figs if (ASSETS_DIR / "figures" / f).exists()]
    for i in range(0, len(shown), 2):
        cols = st.columns(2, gap="large")
        for col, (path, cap) in zip(cols, shown[i:i + 2]):
            col.image(str(path), caption=cap, width="stretch")

# ───────────────────────── tab tentang ─────────────────────────
with tab_about:
    st.markdown("""
<div class="about">

### Dataset
Brain Tumor MRI Dataset (Masoud Nickparvar, Kaggle): 7.200 citra MRI otak dalam empat kelas, yaitu glioma,
meningioma, tidak ada tumor, dan tumor pituitari. Data ini gabungan dari figshare, SARTAJ, dan Br35H.
Sumber: https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset

### Cara kerja
1. Duplikat dan kebocoran data Training ke Testing dihapus dengan hash MD5, lalu margin hitam dipotong.
2. MobileNetV2 dan ResNet50V2 dilatih dengan transfer learning dua fase: kepala klasifikasi dulu, lalu
   fine-tuning sebagian layer terakhir.
3. Ketidakseimbangan kelas ditangani dengan class weight, dan augmentasi dilakukan saat training.
4. Grad-CAM dihitung dari feature map konvolusi terakhir untuk menunjukkan area yang memengaruhi keputusan.
5. Mode ensemble merata-ratakan probabilitas kedua model.

### Keterbatasan
- Model dilatih pada citra 2D dari tiga sumber berbeda. Performanya pada scanner atau protokol lain belum teruji.
- Heatmap Grad-CAM menunjukkan area yang memengaruhi model, bukan lokasi tumor yang terverifikasi.
- Aplikasi ini bukan perangkat medis dan tidak boleh dipakai untuk keputusan klinis.

</div>
""", unsafe_allow_html=True)

st.markdown('<p class="foot">Proyek UAP Machine Learning 2026, Laboratorium Informatika Universitas Muhammadiyah Malang.</p>',
            unsafe_allow_html=True)
