import streamlit as st
import pandas as pd
import numpy as np
import pickle

# --- Konfigurasi Halaman ---
st.set_page_config(
    page_title="DSS Prediksi Status Akademik",
    layout="centered",
    initial_sidebar_state="auto"
)

# --- Load Model dan Data ---
@st.cache_resource
def load_assets():
    """Memuat model pipeline dan nama fitur yang telah disimpan."""
    try:
        with open('knn_pipeline.pkl', 'rb') as file:
            pipeline = pickle.load(file)
        with open('feature_names.pkl', 'rb') as file:
            feature_names = pickle.load(file)
        return pipeline, feature_names
    except FileNotFoundError:
        st.error("File model 'knn_pipeline.pkl' atau 'feature_names.pkl' tidak ditemukan. Pastikan Anda telah menjalankan 'model_training.py' terlebih dahulu.")
        st.stop()
    except Exception as e:
        st.error(f"Gagal memuat model: {e}")
        st.stop()

pipeline, feature_names = load_assets()

# --- Judul Aplikasi ---
st.title("🎓 Sistem Pendukung Keputusan (DSS) Klasifikasi Mahasiswa")
st.markdown("Aplikasi untuk memprediksi **Status Akademik** ('Lulus' atau 'Tidak Lulus') seorang mahasiswa menggunakan model **K-Nearest Neighbors (KNN)**.")

st.sidebar.header("Input Data Mahasiswa")

# --- Formulir Input Pengguna ---
with st.sidebar.form("input_form"):
    st.subheader("Informasi Demografi")
    gender = st.selectbox("Jenis Kelamin", ('Laki-laki', 'Perempuan'))
    marital_status = st.selectbox("Status Menikah", ('Menikah', 'Belum Menikah'))
    umur = st.slider("Umur (tahun)", min_value=18, max_value=40, value=22)

    st.subheader("Data Akademik dan Aktivitas")
    kehadiran = st.slider("Kehadiran (%)", min_value=0, max_value=100, value=80)
    diskusi = st.slider("Partisipasi Diskusi (skor)", min_value=0, max_value=100, value=75)
    tugas = st.slider("Nilai Tugas (rata-rata)", min_value=0, max_value=100, value=85)
    elearning = st.slider("Aktivitas E-Learning (skor)", min_value=0, max_value=100, value=90)
    ipk = st.number_input("IPK", min_value=0.00, max_value=4.00, value=3.50, step=0.01, format="%.2f")

    submit_button = st.form_submit_button("Prediksi Status Akademik")

# --- Logika Prediksi ---
if submit_button:
    # 1. Kumpulkan Input
    data_input = {
        'Umur': umur,
        'Kehadiran (%)': kehadiran,
        'Partisipasi Diskusi (skor)': diskusi,
        'Nilai Tugas (rata-rata)': tugas,
        'Aktivitas E-Learning (skor)': elearning,
        'IPK': ipk,
        'Jenis Kelamin': gender,
        'Status Menikah': marital_status
    }
    
    # Buat DataFrame dari input
    input_df = pd.DataFrame([data_input])
    
    try:
        # 2. Prediksi menggunakan Pipeline (Preprocessor + Model)
        # Pipeline secara otomatis akan melakukan scaling dan one-hot encoding
        prediction = pipeline.predict(input_df)[0]
        prediction_proba = pipeline.predict_proba(input_df)[0]
        
        # 3. Interpretasi Hasil
        status = "LULUS" if prediction == 1 else "TIDAK LULUS"
        prob_lulus = prediction_proba[1] * 100
        prob_tidaklulus = prediction_proba[0] * 100
        
        # 4. Tampilkan Hasil
        st.header("✅ Hasil Prediksi")
        
        if status == "LULUS":
            st.success(f"**Prediksi Status Akademik: {status}**")
            st.balloons()
        else:
            st.error(f"**Prediksi Status Akademik: {status}**")
            
        st.markdown(f"**Probabilitas Kelulusan (Lulus):** `{prob_lulus:.2f}%`")
        st.markdown(f"**Probabilitas Ketidaklulusan (Tidak Lulus):** `{prob_tidaklulus:.2f}%`")
        
        # Tampilan Data Input (untuk referensi)
        st.subheader("Data yang Diinput")
        st.dataframe(input_df, hide_index=True)
        
    except Exception as e:
        st.error(f"Terjadi kesalahan saat memproses prediksi: {e}")

# --- Penjelasan Model ---
st.markdown("---")
st.markdown("""
### 💡 Informasi Sistem Pendukung Keputusan
Sistem ini menggunakan metode **Klasifikasi** dengan model **K-Nearest Neighbors (KNN)**.
Model ini telah dilatih pada data historis mahasiswa untuk mengidentifikasi pola-pola yang membedakan mahasiswa yang Lulus dan yang Tidak Lulus.
""")