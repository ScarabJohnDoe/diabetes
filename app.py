"""
app.py — Alat Prediksi Risiko Diabetes (Dual Mode)
====================================================
Mode 1: Skrining Klinis  — model dari 100K + Pima Indians (sklearn)
Mode 2: Skrining Gejala  — model dari UCI 529 (sklearn)

Penggunaan: streamlit run app.py
"""

import os, json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Pastikan kelas sklearn tersedia untuk joblib.load()
import models_def  # noqa: F401

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ─────────────────────────────────────────────
# AUTO-TRAINING: jalankan train_model.py jika
# model belum ada (pertama kali dipakai)
# ─────────────────────────────────────────────
def models_exist():
    return (os.path.exists(os.path.join(BASE_DIR, "models", "model_klinis.pkl")) and
            os.path.exists(os.path.join(BASE_DIR, "models", "model_gejala.pkl")))

if not models_exist():
    import subprocess, sys
    st.set_page_config(page_title="Prediksi Risiko Diabetes", page_icon="🩺", layout="wide")
    st.markdown("## 🩺 Alat Prediksi Risiko Diabetes")
    st.info("⚙️ **Pertama kali dijalankan — melatih model secara otomatis...**\n\n"
            "Proses ini membutuhkan waktu 1–3 menit. Mohon tunggu.")
    bar = st.progress(0, text="Memulai pelatihan...")

    script = os.path.join(BASE_DIR, "train_model.py")
    proc   = subprocess.Popen(
        [sys.executable, script],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1, cwd=BASE_DIR
    )

    log_area = st.empty()
    logs = []
    pct  = 0
    keywords = {
        "LANGKAH 1": (10, "Memuat dataset..."),
        "LANGKAH 2": (20, "Membersihkan data..."),
        "LANGKAH 3": (30, "Eksplorasi data..."),
        "1c]":       (40, "Menggabungkan dataset (100K + Pima)..."),
        "1f]":       (55, "Melatih model klinis..."),
        "1g]":       (70, "Cross-validation model klinis..."),
        "BAGIAN 2":  (78, "Melatih model gejala (UCI 529)..."),
        "terpilih":  (90, "Memilih model terbaik..."),
        "disimpan":  (97, "Menyimpan model..."),
    }

    for line in proc.stdout:
        line = line.rstrip()
        logs.append(line)
        for kw, (p, msg) in keywords.items():
            if kw in line and p > pct:
                pct = p
                bar.progress(pct, text=msg)
        log_area.code("\n".join(logs[-12:]), language=None)

    proc.wait()
    if proc.returncode == 0 and models_exist():
        bar.progress(100, text="✅ Pelatihan selesai!")
        st.success("Model berhasil dilatih! Memuat aplikasi...")
        st.rerun()
    else:
        bar.progress(100, text="❌ Gagal")
        st.error("Pelatihan gagal. Cek log di atas untuk detail error.")
        st.stop()

# ─────────────────────────────────────────────
# KONFIGURASI HALAMAN
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Prediksi Risiko Diabetes",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
.main { background-color: #f8fafc; }
.header-box {
    background: linear-gradient(135deg,#1565C0,#0288D1);
    padding:1.8rem 2.5rem; border-radius:12px; color:white; margin-bottom:1.2rem;
}
.header-box h1 { color:white; margin:0; font-size:1.9rem; }
.header-box p  { color:#dbeaff; margin:.3rem 0 0; }
.result-high {
    background:linear-gradient(135deg,#b71c1c,#e53935);
    color:white; padding:1.4rem 2rem; border-radius:12px; text-align:center; margin:1rem 0;
}
.result-low {
    background:linear-gradient(135deg,#1b5e20,#43a047);
    color:white; padding:1.4rem 2rem; border-radius:12px; text-align:center; margin:1rem 0;
}
.result-high h2, .result-low h2 { color:white; margin:0; font-size:1.7rem; }
.result-high p,  .result-low p  { color:rgba(255,255,255,.85); margin:.3rem 0 0; }
.metric-card {
    background:white; border-radius:10px; padding:1rem 1.2rem;
    box-shadow:0 2px 8px rgba(0,0,0,.08); margin-bottom:.6rem;
}
.metric-card h4 { margin:0; color:#1565C0; font-size:.82rem; text-transform:uppercase; letter-spacing:.05em; }
.metric-card p  { margin:.2rem 0 0; font-size:1.4rem; font-weight:700; color:#263238; }
.section-title {
    font-size:1.05rem; font-weight:700; color:#1565C0;
    border-bottom:2px solid #BBDEFB; padding-bottom:.35rem; margin:1.1rem 0 .7rem;
}
.factor-pos { background:#fff3e0; border-left:4px solid #EF5350; border-radius:6px;
              padding:.55rem 1rem; margin:.35rem 0; font-size:.9rem; }
.factor-neg { background:#e8f5e9; border-left:4px solid #43a047; border-radius:6px;
              padding:.55rem 0.9rem; margin:.35rem 0; font-size:.9rem; }
.factor-pos span.icon { color:#EF5350; font-weight:bold; margin-right:5px; }
.factor-neg span.icon { color:#43a047; font-weight:bold; margin-right:5px; }
.disclaimer {
    background:#fff8e1; border:1px solid #FFD54F; border-radius:8px;
    padding:.9rem 1.2rem; margin-top:1rem; font-size:.86rem; color:#5D4037;
}
.mode-badge-klinis {
    background:#E3F2FD; color:#1565C0; padding:.25rem .7rem; border-radius:20px;
    font-size:.8rem; font-weight:600; display:inline-block; margin-bottom:.8rem;
}
.mode-badge-gejala {
    background:#E8F5E9; color:#2e7d32; padding:.25rem .7rem; border-radius:20px;
    font-size:.8rem; font-weight:600; display:inline-block; margin-bottom:.8rem;
}
.stButton > button {
    background:linear-gradient(135deg,#1565C0,#0288D1);
    color:white; border:none; border-radius:8px;
    padding:.7rem 2.5rem; font-size:1rem; font-weight:600; width:100%;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# MUAT MODEL
# ─────────────────────────────────────────────
@st.cache_resource
def load_models():
    models = {}
    meta   = {}
    for key, fname in [("klinis","model_klinis.pkl"), ("gejala","model_gejala.pkl")]:
        path = os.path.join(BASE_DIR, "models", fname)
        if os.path.exists(path):
            bundle       = joblib.load(path)
            models[key]  = bundle
    meta_path = os.path.join(BASE_DIR, "models", "metadata.json")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
    return models, meta

models, meta = load_models()

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🩺 Prediksi Risiko Diabetes")
    st.markdown('<div style="background:#E3F2FD;border-radius:8px;padding:.7rem 1rem;'
                'font-size:.84rem;color:#1A237E;margin-bottom:1rem">Alat skrining awal '
                'berbasis Machine Learning.<br><b>Bukan pengganti diagnosis klinis.</b></div>',
                unsafe_allow_html=True)

    st.markdown("### 🎛 Pilih Mode Skrining")
    mode = st.radio("", ["🏥 Mode Klinis (dengan data lab/klinis)",
                          "🩻 Mode Gejala (tanpa lab)"],
                    help="Pilih sesuai data yang tersedia")
    mode_key = "klinis" if "Klinis" in mode else "gejala"

    st.markdown("---")
    st.markdown("### 📊 Performa Model")
    if meta:
        mk = f"model_{mode_key}"
        if mk in meta:
            m = meta[mk]["metrics"]
            mn = meta[mk]["model_name"]
            ds = meta[mk]["dataset"]
            st.markdown(f"**Model:** {mn}")
            st.metric("Akurasi",      f"{m['Accuracy']:.1%}")
            st.metric("Sensitivitas", f"{m['Sensitivity']:.1%}")
            st.metric("Spesifisitas", f"{m['Specificity']:.1%}")
            st.metric("AUC-ROC",      f"{m['ROC-AUC']:.3f}")
            st.caption(f"Data: {ds.get('primary','')[:50]}...")

    st.markdown("---")
    st.markdown("### 🔄 Training Ulang")
    if st.button("⚙️ Latih Ulang Model", help="Gunakan jika dataset diperbarui"):
        import subprocess, sys
        for f in ["model_klinis.pkl","model_gejala.pkl","metadata.json"]:
            p = os.path.join(BASE_DIR,"models",f)
            if os.path.exists(p):
                os.remove(p)
        st.cache_resource.clear()
        st.rerun()

    st.markdown("---")
    st.markdown("### 📋 Cara Pakai")
    st.markdown("1. Pilih mode skrining\n2. Isi data pasien\n3. Klik Prediksi\n"
                "4. Baca hasil & rekomendasi")


# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="header-box">
  <h1>🩺 Alat Prediksi Risiko Diabetes</h1>
  <p>Sistem skrining berbasis Machine Learning — Dataset: 100K Clinical + Pima Indians + UCI 529</p>
</div>
""", unsafe_allow_html=True)

if not models:
    st.error("""
    ⚠️ **Model belum tersedia.** Jalankan terlebih dahulu:
    ```bash
    cd diabetes-predictor
    python train_model.py
    ```
    """)
    st.stop()

if mode_key not in models:
    st.warning(f"Model '{mode_key}' tidak ditemukan. Jalankan `python train_model.py`.")
    st.stop()

bundle = models[mode_key]


# ─────────────────────────────────────────────
# FORM — MODE KLINIS
# ─────────────────────────────────────────────
if mode_key == "klinis":
    st.markdown('<div class="mode-badge-klinis">🏥 Mode Klinis — menggunakan data medis/lab</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="section-title">📝 Data Klinis Pasien</div>', unsafe_allow_html=True)

    FEAT_INFO = {
        "gender":              ("Jenis Kelamin", None, "select", ["Perempuan","Laki-laki"]),
        "age":                 ("Usia (tahun)", "Usia pasien", "number", (1, 120, 45)),
        "hypertension":        ("Riwayat Hipertensi", "Tekanan darah ≥140/90 mmHg atau sudah didiagnosis", "radio", None),
        "heart_disease":       ("Riwayat Penyakit Jantung", "Pernah didiagnosis penyakit jantung koroner/gagal jantung", "radio", None),
        "smoking_history":     ("Riwayat Merokok", None, "select", ["Tidak Pernah","Mantan Perokok","Perokok Aktif"]),
        "bmi":                 ("BMI (kg/m²)", "Body Mass Index — BB(kg) / TB(m)²", "number_f", (10.0, 70.0, 25.0)),
        "HbA1c_level":         ("HbA1c (%)", "Normal <5.7% | Prediabetes 5.7-6.4% | Diabetes ≥6.5%", "number_f", (3.5, 15.0, 5.5)),
        "blood_glucose_level": ("Kadar Gula Darah (mg/dL)", "Gula darah sewaktu atau puasa", "number", (50, 500, 100)),
    }

    smoking_encode = {"Tidak Pernah": 0, "Mantan Perokok": 1, "Perokok Aktif": 2}
    input_vals = {}

    with st.form("form_klinis"):
        c1, c2 = st.columns(2)
        feat_list = list(FEAT_INFO.keys())

        for i, feat in enumerate(feat_list):
            col = c1 if i < 4 else c2
            lbl, hint, wtype, opts = FEAT_INFO[feat]

            with col:
                if wtype == "select":
                    sel = st.selectbox(lbl, opts, help=hint, key=feat)
                    if feat == "gender":
                        input_vals[feat] = 1 if sel == "Laki-laki" else 0
                    else:
                        input_vals[feat] = smoking_encode.get(sel, 0)
                elif wtype == "radio":
                    r = st.radio(lbl, ["Tidak","Ya"], horizontal=True, help=hint, key=feat)
                    input_vals[feat] = 1 if r == "Ya" else 0
                elif wtype == "number":
                    mn, mx, dv = opts
                    input_vals[feat] = st.number_input(lbl, min_value=mn, max_value=mx,
                                                        value=dv, step=1, help=hint, key=feat)
                elif wtype == "number_f":
                    mn, mx, dv = opts
                    input_vals[feat] = st.number_input(lbl, min_value=float(mn), max_value=float(mx),
                                                        value=float(dv), step=0.1, format="%.1f",
                                                        help=hint, key=feat)

        st.markdown("---")
        submitted = st.form_submit_button("🔍 Prediksi Risiko Diabetes", use_container_width=True)

    FEAT_LABELS_K = {
        "gender":              ("Jenis kelamin laki-laki terkait risiko metabolik lebih tinggi",
                                "Jenis kelamin perempuan"),
        "age":                 ("Usia ≥45 tahun — risiko diabetes tipe 2 meningkat signifikan",
                                "Usia muda — faktor risiko usia rendah"),
        "hypertension":        ("Hipertensi meningkatkan resistensi insulin dan risiko diabetes",
                                "Tidak ada riwayat hipertensi"),
        "heart_disease":       ("Penyakit jantung terkait sindrom metabolik dan resistensi insulin",
                                "Tidak ada riwayat penyakit jantung"),
        "smoking_history":     ("Merokok meningkatkan resistensi insulin dan risiko diabetes ~30-40%",
                                "Tidak merokok — faktor protektif"),
        "bmi":                 ("BMI ≥25 (overweight/obesitas) — faktor risiko utama diabetes tipe 2",
                                "BMI dalam batas normal — faktor protektif metabolik"),
        "HbA1c_level":         ("HbA1c ≥5.7% mengindikasikan gangguan metabolisme glukosa",
                                "HbA1c normal — kontrol gula darah jangka panjang baik"),
        "blood_glucose_level": ("Gula darah tinggi — tanda langsung hiperglikemia atau resistensi insulin",
                                "Gula darah dalam batas normal"),
    }

    RISK_THRESHOLD = {
        "age": 45, "bmi": 25.0, "HbA1c_level": 5.7, "blood_glucose_level": 100,
    }

    if submitted:
        feats = bundle["features"]
        X_in  = np.array([[input_vals[f] for f in feats]])
        mdl   = bundle["model"]

        pred  = mdl.predict(X_in)[0]
        probs = mdl.predict_proba(X_in)[0]
        risk  = float(probs[1]) * 100

        # ── Hasil ──
        st.markdown("---")
        st.markdown('<div class="section-title">📊 Hasil Prediksi</div>', unsafe_allow_html=True)

        if pred == 1:
            st.markdown(f'<div class="result-high"><h2>⚠️ BERISIKO DIABETES</h2>'
                        f'<p>Temuan klinis menunjukkan risiko diabetes yang signifikan.</p></div>',
                        unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="result-low"><h2>✅ RISIKO RENDAH</h2>'
                        f'<p>Temuan klinis saat ini tidak menunjukkan risiko diabetes tinggi.</p></div>',
                        unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        warna = "#b71c1c" if risk >= 70 else ("#E65100" if risk >= 40 else "#1b5e20")
        tkt   = "Tinggi" if risk >= 70 else ("Sedang" if risk >= 40 else "Rendah")
        c1.markdown(f'<div class="metric-card"><h4>Probabilitas Berisiko</h4>'
                    f'<p style="color:{warna}">{risk:.1f}%</p></div>', unsafe_allow_html=True)
        c2.markdown(f'<div class="metric-card"><h4>Probabilitas Aman</h4>'
                    f'<p style="color:#1b5e20">{100-risk:.1f}%</p></div>', unsafe_allow_html=True)
        c3.markdown(f'<div class="metric-card"><h4>Tingkat Risiko</h4>'
                    f'<p style="color:{warna}">{tkt}</p></div>', unsafe_allow_html=True)
        st.progress(int(risk))

        # ── Faktor Risiko ──
        st.markdown('<div class="section-title">🔍 Analisis Faktor Risiko</div>', unsafe_allow_html=True)
        fi = bundle.get("feature_importance", {})
        cp, cn = st.columns(2)
        pos_factors, neg_factors = [], []

        for feat in feats:
            val  = input_vals[feat]
            w    = fi.get(feat, 0)
            thr  = RISK_THRESHOLD.get(feat, None)
            pe, ne = FEAT_LABELS_K.get(feat, ("", ""))
            lbl  = FEAT_INFO[feat][0]
            is_risk = (
                (thr is not None and val >= thr) or
                (thr is None and val == 1 and feat in ["hypertension","heart_disease"]) or
                (feat == "smoking_history" and val > 0) or
                (feat == "gender" and val == 1)
            )
            if is_risk:
                pos_factors.append((lbl, pe, w))
            else:
                neg_factors.append((lbl, ne, w))

        pos_factors.sort(key=lambda x: x[2], reverse=True)
        neg_factors.sort(key=lambda x: x[2], reverse=True)

        with cp:
            st.markdown("**⚠️ Faktor yang Meningkatkan Risiko**")
            for lbl, exp, _ in (pos_factors[:6] or [("—","Tidak ada faktor risiko dominan",0)]):
                st.markdown(f'<div class="factor-pos"><span class="icon">▲</span>'
                            f'<b>{lbl}</b><br><small>{exp}</small></div>', unsafe_allow_html=True)
        with cn:
            st.markdown("**✅ Faktor Protektif**")
            for lbl, exp, _ in (neg_factors[:6] or [("—","Tidak ada faktor protektif dominan",0)]):
                st.markdown(f'<div class="factor-neg"><span class="icon">▼</span>'
                            f'<b>{lbl}</b><br><small>{exp}</small></div>', unsafe_allow_html=True)

        # ── Rekomendasi ──
        st.markdown('<div class="section-title">📋 Rekomendasi Tindak Lanjut</div>', unsafe_allow_html=True)
        hba1c = input_vals.get("HbA1c_level", 0)
        gluc  = input_vals.get("blood_glucose_level", 0)

        if pred == 1 or risk >= 40:
            st.markdown(f"""
| Pemeriksaan | Target | Keterangan |
|---|---|---|
| **GDP (Gula Darah Puasa)** | <100 mg/dL normal | Puasa 8-12 jam |
| **GD 2 jam PP** | <140 mg/dL normal | Setelah 75g glukosa oral |
| **HbA1c** | <5.7% normal; 5.7-6.4% prediabetes; ≥6.5% diabetes | Konfirmasi kontrol glikemik |
| **Profil lipid + TD** | LDL <100; TD <130/80 | Evaluasi risiko kardiovaskular |
| **Konsultasi Dokter** | Segera | Evaluasi klinis menyeluruh |

> 💡 **Catatan nilai saat ini:** HbA1c={hba1c:.1f}% | GD={gluc} mg/dL
{"⚠️ **HbA1c ≥6.5%** — konsisten dengan kriteria diagnosis diabetes. Konfirmasi dengan pemeriksaan ulang." if hba1c >= 6.5 else ""}
{"⚠️ **GD ≥200 mg/dL** — perlu evaluasi lebih lanjut." if gluc >= 200 else ""}
            """)
        else:
            st.success("✅ Risiko rendah. Anjurkan pemeriksaan gula darah rutin 1x/tahun "
                       "dan pertahankan gaya hidup sehat.")


# ─────────────────────────────────────────────
# FORM — MODE GEJALA
# ─────────────────────────────────────────────
else:
    st.markdown('<div class="mode-badge-gejala">🩻 Mode Gejala — tanpa data laboratorium</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="section-title">📝 Data Gejala Pasien</div>', unsafe_allow_html=True)

    FEAT_LABELS_U = {
        "age":                 "Usia (tahun)",
        "gender":              "Jenis Kelamin",
        "polyuria":            "Sering BAK berlebihan (Poliuria)",
        "polydipsia":          "Sering haus berlebihan (Polidipsia)",
        "sudden_weight_loss":  "Penurunan berat badan mendadak",
        "weakness":            "Kelemahan/mudah lelah",
        "polyphagia":          "Sering lapar berlebihan (Polifagia)",
        "genital_thrush":      "Infeksi jamur kelamin berulang",
        "visual_blurring":     "Pandangan kabur",
        "itching":             "Gatal-gatal",
        "irritability":        "Mudah marah / irritabilitas",
        "delayed_healing":     "Penyembuhan luka lambat",
        "partial_paresis":     "Kelemahan otot sebagian",
        "muscle_stiffness":    "Kekakuan otot",
        "alopecia":            "Kerontokan rambut (Alopecia)",
        "obesity":             "Obesitas (BMI ≥30)",
    }
    FEAT_HINTS_U = {
        "polyuria":           "BAK ≥8×/hari atau volume >2.5L/hari",
        "polydipsia":         "Konsumsi air >3L/hari",
        "sudden_weight_loss": "BB turun >5% dalam 1 bulan tanpa diet",
        "weakness":           "Kelelahan tidak biasa tanpa aktivitas berat",
        "polyphagia":         "Lapar berlebihan meski sudah makan",
        "genital_thrush":     "Infeksi Candida rekuren",
        "visual_blurring":    "Pandangan buram intermiten",
        "delayed_healing":    "Luka sembuh >2 minggu",
        "partial_paresis":    "Kelemahan satu sisi anggota gerak",
        "obesity":            "BMI ≥30 kg/m²",
    }
    FEAT_RISK_U = {
        "age":                ("Usia ≥45 tahun meningkatkan risiko diabetes",
                               "Usia muda, risiko lebih rendah"),
        "gender":             ("Laki-laki cenderung lebih berisiko pada dataset ini",
                               "Perempuan"),
        "polyuria":           ("Poliuria — gejala klasik hiperglikemia",
                               "Tidak ada poliuria"),
        "polydipsia":         ("Polidipsia — tanda hiperosmolalitas akibat gula darah tinggi",
                               "Tidak ada polidipsia"),
        "sudden_weight_loss": ("Penurunan BB mendadak — katabolisme akibat defisiensi insulin",
                               "Berat badan stabil"),
        "weakness":           ("Kelemahan berkaitan gangguan metabolisme glukosa",
                               "Tidak ada kelemahan abnormal"),
        "polyphagia":         ("Lapar berlebihan — sel tidak mendapat glukosa cukup",
                               "Nafsu makan normal"),
        "genital_thrush":     ("Infeksi jamur rekuren — glukosuria memicu pertumbuhan Candida",
                               "Tidak ada infeksi jamur rekuren"),
        "visual_blurring":    ("Pandangan kabur — edema lensa akibat hiperglikemia",
                               "Penglihatan normal"),
        "itching":            ("Pruritus — terkait neuropati perifer atau xerosis",
                               "Tidak ada gatal berlebihan"),
        "irritability":       ("Perubahan mood — fluktuasi gula darah",
                               "Mood stabil"),
        "delayed_healing":    ("Luka lambat sembuh — gangguan neutrofil & vaskular",
                               "Penyembuhan luka normal"),
        "partial_paresis":    ("Paresis parsial — tanda neuropati diabetes dini",
                               "Tidak ada kelemahan motorik fokal"),
        "muscle_stiffness":   ("Kekakuan otot — komplikasi muskuloskeletal diabetes",
                               "Tidak ada kekakuan otot"),
        "alopecia":           ("Rambut rontok — gangguan hormonal dan vaskular",
                               "Tidak ada kerontokan rambut abnormal"),
        "obesity":            ("Obesitas (BMI ≥30) — faktor risiko utama diabetes tipe 2",
                               "Tidak obesitas — faktor metabolik protektif"),
    }

    feats_u = bundle["features"]
    input_vals = {}

    with st.form("form_gejala"):
        c1, c2 = st.columns(2)
        left_feats  = feats_u[:len(feats_u)//2 + 1]
        right_feats = feats_u[len(feats_u)//2 + 1:]

        for feat in left_feats:
            lbl  = FEAT_LABELS_U.get(feat, feat)
            hint = FEAT_HINTS_U.get(feat, "")
            with c1:
                if feat == "age":
                    input_vals[feat] = st.number_input(lbl, 1, 120, 45, step=1, key=feat)
                elif feat == "gender":
                    g = st.selectbox(lbl, ["Perempuan","Laki-laki"], key=feat)
                    input_vals[feat] = 1 if g == "Laki-laki" else 0
                else:
                    r = st.radio(lbl, ["Tidak","Ya"], horizontal=True, help=hint, key=feat)
                    input_vals[feat] = 1 if r == "Ya" else 0

        for feat in right_feats:
            lbl  = FEAT_LABELS_U.get(feat, feat)
            hint = FEAT_HINTS_U.get(feat, "")
            with c2:
                r = st.radio(lbl, ["Tidak","Ya"], horizontal=True, help=hint, key=feat)
                input_vals[feat] = 1 if r == "Ya" else 0

        st.markdown("---")
        submitted = st.form_submit_button("🔍 Prediksi Risiko Diabetes", use_container_width=True)

    if submitted:
        X_in  = np.array([[input_vals[f] for f in feats_u]])
        mdl   = bundle["model"]
        pred  = mdl.predict(X_in)[0]
        probs = mdl.predict_proba(X_in)[0]
        risk  = float(probs[1]) * 100

        st.markdown("---")
        st.markdown('<div class="section-title">📊 Hasil Prediksi</div>', unsafe_allow_html=True)

        if pred == 1:
            st.markdown('<div class="result-high"><h2>⚠️ BERISIKO DIABETES</h2>'
                        '<p>Gejala yang dilaporkan konsisten dengan risiko diabetes tinggi.</p></div>',
                        unsafe_allow_html=True)
        else:
            st.markdown('<div class="result-low"><h2>✅ RISIKO RENDAH</h2>'
                        '<p>Tidak ditemukan pola gejala khas diabetes yang dominan.</p></div>',
                        unsafe_allow_html=True)

        warna = "#b71c1c" if risk >= 70 else ("#E65100" if risk >= 40 else "#1b5e20")
        tkt   = "Tinggi" if risk >= 70 else ("Sedang" if risk >= 40 else "Rendah")
        c1, c2, c3 = st.columns(3)
        c1.markdown(f'<div class="metric-card"><h4>Probabilitas Berisiko</h4>'
                    f'<p style="color:{warna}">{risk:.1f}%</p></div>', unsafe_allow_html=True)
        c2.markdown(f'<div class="metric-card"><h4>Probabilitas Aman</h4>'
                    f'<p style="color:#1b5e20">{100-risk:.1f}%</p></div>', unsafe_allow_html=True)
        c3.markdown(f'<div class="metric-card"><h4>Tingkat Risiko</h4>'
                    f'<p style="color:{warna}">{tkt}</p></div>', unsafe_allow_html=True)
        st.progress(int(risk))

        # Faktor risiko
        fi_u = bundle.get("feature_importance", {})
        st.markdown('<div class="section-title">🔍 Analisis Faktor Risiko</div>', unsafe_allow_html=True)
        cp2, cn2 = st.columns(2)
        pos_f, neg_f = [], []

        for feat in feats_u:
            val = input_vals[feat]
            w   = fi_u.get(feat, 0)
            lbl = FEAT_LABELS_U.get(feat, feat)
            pe, ne = FEAT_RISK_U.get(feat, ("",""))
            is_risk = (feat == "age" and val >= 45) or (feat == "gender" and val == 1) or \
                      (feat not in ["age","gender"] and val == 1)
            if is_risk:
                pos_f.append((lbl, pe, w))
            else:
                neg_f.append((lbl, ne, w))

        pos_f.sort(key=lambda x: x[2], reverse=True)
        neg_f.sort(key=lambda x: x[2], reverse=True)

        with cp2:
            st.markdown("**⚠️ Faktor yang Meningkatkan Risiko**")
            for lbl, exp, _ in (pos_f[:7] or [("—","Tidak ada faktor risiko dominan",0)]):
                st.markdown(f'<div class="factor-pos"><span class="icon">▲</span>'
                            f'<b>{lbl}</b><br><small>{exp}</small></div>', unsafe_allow_html=True)
        with cn2:
            st.markdown("**✅ Faktor Protektif**")
            for lbl, exp, _ in (neg_f[:7] or [("—","Tidak ada faktor protektif dominan",0)]):
                st.markdown(f'<div class="factor-neg"><span class="icon">▼</span>'
                            f'<b>{lbl}</b><br><small>{exp}</small></div>', unsafe_allow_html=True)

        st.markdown('<div class="section-title">📋 Rekomendasi Tindak Lanjut</div>', unsafe_allow_html=True)
        if pred == 1 or risk >= 40:
            st.markdown("""
| Pemeriksaan | Target | Keterangan |
|---|---|---|
| **Gula Darah Puasa (GDP)** | <100 mg/dL | Puasa 8–12 jam |
| **HbA1c** | <5.7% | Rata-rata 3 bulan terakhir |
| **Tes Toleransi Glukosa (TTGO)** | <140 mg/dL | Jika GDP borderline |
| **Tekanan Darah & BMI** | TD <130/80; BMI <25 | Faktor risiko metabolik |
| **Konsultasi Dokter** | Segera | Evaluasi klinis lengkap |
            """)
        else:
            st.success("✅ Risiko rendah. Tetap anjurkan pemeriksaan gula darah rutin 1x/tahun.")


# ─────────────────────────────────────────────
# EXPANDER: DATASET & REFERENSI
# ─────────────────────────────────────────────
st.markdown("---")
with st.expander("📚 Dataset, Metode, dan Referensi Ilmiah", expanded=False):
    st.markdown("""
### Dataset yang Digunakan

| Dataset | Sumber | Jumlah Sampel | Variabel Kunci |
|---|---|---|---|
| **Diabetes Prediction (100K)** | Kaggle / Uçar, 2023 | 100.000 | age, gender, HTN, HbA1c, blood glucose, BMI, smoking |
| **Pima Indians Diabetes** | UCI / NIDDK, Smith et al. 1988 | 768 | Glucose, Insulin, BMI, DPF, Age |
| **Early Stage Diabetes Risk** | UCI ID 529, Islam et al. 2020 | 520 | 14 gejala klinis |

### Keterbatasan
- Dataset 100K dikumpulkan di populasi Western — prevalensi mungkin berbeda di Indonesia
- HbA1c dan gula darah adalah kriteria diagnostik — penggunaannya dalam skrining perlu interpretasi hati-hati
- Pima Indians hanya mencakup perempuan keturunan Pima — generalisasi terbatas

### Referensi Ilmiah
    """)
    if meta and "references" in meta:
        for ref in meta["references"]:
            st.markdown(f"- {ref}")

with st.expander("⚙️ Detail Performa Semua Model", expanded=False):
    if meta:
        for mk, label in [("model_klinis","Mode Klinis"), ("model_gejala","Mode Gejala")]:
            if mk in meta:
                st.markdown(f"**{label} — {meta[mk]['model_name']}**")
                df_res = pd.DataFrame(meta[mk]["all_results"]).T.round(4)
                st.dataframe(df_res.style.highlight_max(color="#BBDEFB", axis=0),
                             use_container_width=True)
                st.caption(f"Cross-val AUC: {meta[mk]['cv_auc_mean']:.3f} ± {meta[mk]['cv_auc_std']:.3f}")
                st.markdown("---")

st.markdown("---")
st.caption("🩺 Prediksi Risiko Diabetes v2.0 | Multi-dataset: 100K + Pima + UCI 529 | "
           "**Hanya untuk skrining awal — bukan diagnosis medis**")
