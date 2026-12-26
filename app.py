import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
from PIL import Image
import os

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="MeriaVision | Deteksi Kematangan Buah Meria",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS UNTUK TAMPILAN PROFESIONAL
# ==========================================
st.markdown("""
<style>
    /* Import Font Inter */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"]  {
        font-family: 'Inter', sans-serif;
    }

    /* Hero Banner */
    .hero-box {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A5F 100%);
        padding: 2rem 2.2rem;
        border-radius: 16px;
        color: #FFFFFF;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 25px rgba(15, 23, 42, 0.15);
        border-bottom: 4px solid #D4AF37;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(212, 175, 55, 0.2);
        color: #F3D98B;
        border: 1px solid #D4AF37;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        margin-bottom: 0.8rem;
        text-transform: uppercase;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 700;
        margin: 0 0 0.4rem 0;
        line-height: 1.25;
        color: #FFFFFF;
    }
    .hero-subtitle {
        font-size: 1rem;
        color: #CBD5E1;
        margin: 0;
        line-height: 1.5;
    }

    /* Card Style */
    .result-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.4rem 1.6rem;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
        margin-bottom: 1rem;
    }
    .status-label {
        font-size: 0.85rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.6px;
        margin-bottom: 0.2rem;
    }
    .status-value {
        font-size: 1.8rem;
        font-weight: 700;
        margin: 0 0 0.4rem 0;
    }
    .status-mentah { color: #16A34A; }
    .status-mengkal { color: #D97706; }
    .status-matang { color: #059669; }
    .status-busuk { color: #DC2626; }
    .status-unknown { color: #B45309; }

    .rekomendasi-box {
        background: #F8FAFC;
        border-left: 4px solid #1E3A5F;
        padding: 0.9rem 1.1rem;
        border-radius: 8px;
        color: #334155;
        font-size: 0.95rem;
        line-height: 1.5;
        margin-top: 0.8rem;
    }

    /* Metric Box di Tab Evaluasi */
    .metric-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 3px solid #1E3A5F;
        border-radius: 12px;
        padding: 1.1rem;
        text-align: center;
        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.03);
    }
    .metric-title {
        font-size: 0.85rem;
        color: #64748B;
        font-weight: 500;
        margin-bottom: 0.3rem;
    }
    .metric-value {
        font-size: 1.7rem;
        font-weight: 700;
        color: #0F172A;
    }

    /* Footer */
    .footer-text {
        text-align: center;
        color: #94A3B8;
        font-size: 0.82rem;
        margin-top: 2.5rem;
        padding-top: 1rem;
        border-top: 1px solid #E2E8F0;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# KONFIGURASI MODEL & DATA
# ==========================================
CLASS_NAMES = ['busuk', 'matang', 'mengkal', 'mentah']
MODEL_PATH = 'model_meria.h5'
CSV_PATH = 'training_log.csv'
CM_PATH = 'confusion_matrix.png'
GRAFIK_PATH = 'grafik_training.png'
CONFIDENCE_THRESHOLD = 70.0

REKOMENDASI = {
    'mentah': "Buah meria masih <b>mentah</b> (hijau). Belum siap panen atau dikonsumsi langsung. Simpan beberapa hari atau gunakan untuk olahan khusus yang membutuhkan buah muda.",
    'mengkal': "Buah meria <b>mengkal / setengah matang</b>. Sebaiknya peram (diamkan) selama 1–3 hari di suhu ruang agar matang sempurna.",
    'matang': "Buah meria sudah <b>matang sempurna</b>. Siap dikonsumsi langsung, dijual, atau diolah menjadi hidangan.",
    'busuk': "Buah meria terindikasi <b>busuk</b>. Segera pisahkan dari buah yang masih bagus agar tidak menular, dan buang atau manfaatkan untuk kompos."
}

EMOJI_KELAS = {
    'mentah': '🟢',
    'mengkal': '🟡',
    'matang': '✅',
    'busuk': '🔴'
}

@st.cache_resource
def load_meria_model():
    if os.path.exists(MODEL_PATH):
        return tf.keras.models.load_model(MODEL_PATH)
    return None

def preprocess_image(image):
    # Konversi otomatis ke RGB agar file .png transparan atau .webp dari Google tidak error
    image = image.convert("RGB")
    image = image.resize((224, 224))
    img_array = np.array(image, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# ==========================================
# SIDEBAR INFORMASI PROYEK
# ==========================================
with st.sidebar:
    st.markdown("### 🌿 MeriaVision AI")
    st.caption("Sistem Klasifikasi Kematangan Buah Meria Berbasis Deep Learning")
    st.divider()

    st.markdown("**👨‍🎓 Tim Pengembang**")
    st.markdown(
        "- **Muhammad Abduh** (`23105111020`)\n"
        "- **T. Haiqal Rahmatullah** (`23105111021`)"
    )
    st.markdown("**🏫 Institusi**\nProgram Studi Teknik Informatika\nUniversitas Jabal Ghafur, Aceh")
    st.divider()

    st.markdown("**⚙️ Spesifikasi Model**")
    st.markdown(
        "- **Arsitektur:** CNN MobileNetV2\n"
        "- **Metode:** Transfer Learning & Fine-Tuning\n"
        "- **Input Citra:** `224 × 224` px (RGB)\n"
        "- **Kelas:** Mentah, Mengkal, Matang, Busuk\n"
        f"- **Batas Keyakinan:** `{CONFIDENCE_THRESHOLD:.0f}%`"
    )
    st.divider()

    st.markdown("**📖 Cara Penggunaan**")
    st.markdown(
        "1. Buka tab **Deteksi Gambar**.\n"
        "2. Unggah foto buah meria (`.jpg`, `.jpeg`, `.png`, `.webp`).\n"
        "3. Sistem menampilkan status kematangan, tingkat keyakinan, dan rekomendasi."
    )

# ==========================================
# HERO BANNER UTAMA
# ==========================================
st.markdown("""
<div class="hero-box">
    <div class="hero-badge">Tugas Besar Pengolahan Citra • 2026</div>
    <h1 class="hero-title">Deteksi Tingkat Kematangan Buah Meria</h1>
    <p class="hero-subtitle">
        Identifikasi otomatis kondisi <b>Mentah</b>, <b>Mengkal</b>, <b>Matang</b>, hingga <b>Busuk</b> 
        menggunakan arsitektur <b>CNN MobileNetV2</b> dengan fitur konversi RGB otomatis dan batas keyakinan cerdas.
    </p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# TAB UTAMA
# ==========================================
tab1, tab2 = st.tabs(["🔍 Deteksi Gambar", "📊 Evaluasi & Kinerja Model"])

# ---------------- TAB 1: DETEKSI ----------------
with tab1:
    model = load_meria_model()
    if model is None:
        st.error(f"File model `{MODEL_PATH}` tidak ditemukan! Pastikan sudah di-upload ke GitHub bersama `app.py`.")
    else:
        uploaded_file = st.file_uploader(
            "Unggah foto buah meria dari kamera HP atau unduhan Google (JPG, JPEG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"]
        )

        if uploaded_file is not None:
            image = Image.open(uploaded_file)

            col_img, col_res = st.columns([1, 1.2], gap="large")

            with col_img:
                st.markdown("#### 📷 Citra Input")
                st.image(image, caption=f"File: {uploaded_file.name}", use_container_width=True)

            with col_res:
                st.markdown("#### 🧠 Hasil Analisis Model")
                with st.spinner("Menganalisis fitur visual buah meria..."):
                    processed_img = preprocess_image(image)
                    preds = model.predict(processed_img)[0]
                    predicted_idx = int(np.argmax(preds))
                    predicted_class = CLASS_NAMES[predicted_idx]
                    confidence = float(preds[predicted_idx]) * 100

                if confidence < CONFIDENCE_THRESHOLD:
                    st.markdown(f"""
                    <div class="result-card">
                        <div class="status-label">Status Deteksi</div>
                        <div class="status-value status-unknown">⚠️ Tidak Teridentifikasi</div>
                        <p style="margin:0; color:#475569;">
                            Tingkat keyakinan hanya <b>{confidence:.2f}%</b> (di bawah batas minimal <b>{CONFIDENCE_THRESHOLD:.0f}%</b>).
                        </p>
                        <div class="rekomendasi-box" style="border-left-color:#D97706;">
                            Gambar kurang jelas, terlalu jauh, atau kemungkinan bukan buah meria. 
                            Silakan unggah foto lain yang lebih fokus dan terang.
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    css_class = f"status-{predicted_class}"
                    emoji = EMOJI_KELAS[predicted_class]
                    st.markdown(f"""
                    <div class="result-card">
                        <div class="status-label">Status Kematangan</div>
                        <div class="status-value {css_class}">{emoji} {predicted_class.upper()}</div>
                        <p style="margin:0; color:#475569;">
                            Tingkat Keyakinan Model: <b>{confidence:.2f}%</b>
                        </p>
                        <div class="rekomendasi-box">
                            <b>Rekomendasi Tindakan:</b><br>
                            {REKOMENDASI[predicted_class]}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                # Progress Bar Probabilitas per Kelas
                st.markdown("**Rincian Probabilitas per Kelas:**")
                prob_list = sorted(
                    [(CLASS_NAMES[i], float(preds[i]) * 100) for i in range(len(CLASS_NAMES))],
                    key=lambda x: x[1],
                    reverse=True
                )
                for cls_name, prob_val in prob_list:
                    c_label, c_bar, c_pct = st.columns([1.2, 3, 1])
                    with c_label:
                        st.markdown(f"**{cls_name.capitalize()}**")
                    with c_bar:
                        st.progress(min(max(prob_val / 100.0, 0.0), 1.0))
                    with c_pct:
                        st.markdown(f"`{prob_val:.1f}%`")
        else:
            st.info("Silakan unggah foto buah meria pada kotak di atas untuk memulai deteksi.")

# ---------------- TAB 2: EVALUASI ----------------
with tab2:
    st.markdown("#### Ringkasan Metrik Pelatihan (Fine-Tuning)")

    if os.path.exists(CSV_PATH):
        df_log = pd.read_csv(CSV_PATH)
        avg_train = df_log['accuracy'].mean() * 100
        avg_val = df_log['val_accuracy'].mean() * 100
        max_val = df_log['val_accuracy'].max() * 100

        m1, m2, m3 = st.columns(3, gap="medium")
        with m1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Rata-rata Training Accuracy</div>
                <div class="metric-value">{avg_train:.2f}%</div>
            </div>
            """, unsafe_allow_html=True)
        with m2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Rata-rata Validation Accuracy</div>
                <div class="metric-value">{avg_val:.2f}%</div>
            </div>
            """, unsafe_allow_html=True)
        with m3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Validation Accuracy Tertinggi</div>
                <div class="metric-value">{max_val:.2f}%</div>
            </div>
            """, unsafe_allow_html=True)
        st.write("")
    else:
        st.info(f"File `{CSV_PATH}` belum ditemukan di repository.")

    col_cm, col_gr = st.columns(2, gap="large")
    with col_cm:
        if os.path.exists(CM_PATH):
            st.markdown("#### Confusion Matrix")
            st.image(CM_PATH, use_container_width=True)
    with col_gr:
        if os.path.exists(GRAFIK_PATH):
            st.markdown("#### Grafik Akurasi & Loss Fine-Tuning")
            st.image(GRAFIK_PATH, use_container_width=True)

# ==========================================
# FOOTER
# ==========================================
st.markdown("""
<div class="footer-text">
    © 2026 MeriaVision • Tugas Besar Mata Kuliah Pengolahan Citra — Universitas Jabal Ghafur
</div>
""", unsafe_allow_html=True)
