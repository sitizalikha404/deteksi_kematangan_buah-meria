import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
from PIL import Image
import os

# Konfigurasi Halaman
st.set_page_config(
    page_title="Deteksi Kematangan Buah Meria",
    page_icon="🥭",
    layout="centered"
)

# Urutan kelas HARUS sesuai abjad (sesuai flow_from_directory di Colab)
CLASS_NAMES = ['busuk', 'matang', 'mengkal', 'mentah']
MODEL_PATH = 'model_meria.h5'
CSV_PATH = 'training_log.csv'
CM_PATH = 'confusion_matrix.png'
GRAFIK_PATH = 'grafik_training.png'
CONFIDENCE_THRESHOLD = 70.0  # Batas minimal keyakinan (%)

# Rekomendasi tindakan untuk tiap kelas
REKOMENDASI = {
    'mentah': "Buah meria masih **mentah** (hijau). Belum siap panen atau dikonsumsi langsung. Simpan beberapa hari atau gunakan untuk olahan khusus yang membutuhkan buah muda.",
    'mengkal': "Buah meria **mengkal / setengah matang**. Sebaiknya peram (diamkan) selama 1–3 hari di suhu ruang agar matang sempurna dan rasanya manis.",
    'matang': "Buah meria sudah **matang sempurna**. Siap dikonsumsi langsung, dijual, atau diolah menjadi hidangan.",
    'busuk': "Buah meria terindikasi **busuk**. Segera pisahkan dari buah yang masih bagus agar tidak menular, dan buang atau manfaatkan untuk kompos."
}

@st.cache_resource
def load_meria_model():
    if os.path.exists(MODEL_PATH):
        return tf.keras.models.load_model(MODEL_PATH)
    return None

def preprocess_image(image):
    # Wajib konversi ke RGB agar foto Google (.png transparan / .webp) tidak error
    image = image.convert("RGB")
    image = image.resize((224, 224))
    img_array = np.array(image, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# Judul Utama
st.title("Deteksi Tingkat Kematangan Buah Meria")
st.write("Unggah foto buah meria (dari kamera HP maupun unduhan Google) untuk mendeteksi tingkat kematangan hingga pembusukan secara otomatis.")

# Buat 2 Tab: Prediksi & Evaluasi
tab1, tab2 = st.tabs(["Deteksi Gambar", "Evaluasi Model"])

with tab1:
    model = load_meria_model()
    if model is None:
        st.error(f"File model `{MODEL_PATH}` tidak ditemukan! Pastikan sudah di-upload ke GitHub bersama `app.py`.")
    else:
        uploaded_file = st.file_uploader(
            "Pilih foto buah meria (JPG, JPEG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"]
        )

        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="Foto yang diunggah", use_container_width=True)

            with st.spinner("Menganalisis tingkat kematangan buah..."):
                processed_img = preprocess_image(image)
                preds = model.predict(processed_img)[0]
                predicted_idx = int(np.argmax(preds))
                predicted_class = CLASS_NAMES[predicted_idx]
                confidence = float(preds[predicted_idx]) * 100

            st.subheader("Hasil Deteksi:")

            if confidence < CONFIDENCE_THRESHOLD:
                st.warning(
                    f"⚠️ **Gambar kurang jelas atau kemungkinan bukan buah meria.**\n\n"
                    f"Tingkat keyakinan model hanya **{confidence:.2f}%** (di bawah batas minimal {CONFIDENCE_THRESHOLD:.0f}%). "
                    f"Silakan unggah foto buah meria yang lebih jelas dan fokus."
                )
            else:
                if predicted_class == 'matang':
                    st.success(f"**Status: {predicted_class.upper()}** (Keyakinan: **{confidence:.2f}%**)")
                elif predicted_class == 'busuk':
                    st.error(f"**Status: {predicted_class.upper()}** (Keyakinan: **{confidence:.2f}%**)")
                else:
                    st.info(f"**Status: {predicted_class.upper()}** (Keyakinan: **{confidence:.2f}%**)")

                st.write("**Rekomendasi:** " + REKOMENDASI[predicted_class])

            # Tampilkan rincian probabilitas semua kelas
            st.write("---")
            st.write("**Rincian Probabilitas per Kelas:**")
            prob_df = pd.DataFrame({
                "Kelas": [c.capitalize() for c in CLASS_NAMES],
                "Probabilitas (%)": [round(float(p) * 100, 2) for p in preds]
            }).sort_values(by="Probabilitas (%)", ascending=False)
            st.dataframe(prob_df, hide_index=True, use_container_width=True)

with tab2:
    st.subheader("Ringkasan Kinerja Model")
    
    if os.path.exists(CSV_PATH):
        df_log = pd.read_csv(CSV_PATH)
        col1, col2, col3 = st.columns(3)
        col1.metric("Rata-rata Train Acc", f"{df_log['accuracy'].mean() * 100:.2f}%")
        col2.metric("Rata-rata Val Acc", f"{df_log['val_accuracy'].mean() * 100:.2f}%")
        col3.metric("Val Acc Tertinggi", f"{df_log['val_accuracy'].max() * 100:.2f}%")
    else:
        st.info(f"File `{CSV_PATH}` belum ditemukan di repository.")

    if os.path.exists(CM_PATH):
        st.write("**Confusion Matrix:**")
        st.image(CM_PATH, use_container_width=True)

    if os.path.exists(GRAFIK_PATH):
        st.write("**Grafik Akurasi & Loss Training:**")
        st.image(GRAFIK_PATH, use_container_width=True)