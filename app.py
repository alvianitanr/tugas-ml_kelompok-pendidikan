import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


DATASET_PATH = "StudentPerformanceFactors.csv"
MODEL_PATH = "model_nilai.pkl"
META_PATH = "model_meta.json"
FEATURE_COLUMNS = [
    "Hours_Studied",
    "Attendance",
    "Sleep_Hours",
    "Previous_Scores",
    "Tutoring_Sessions",
    "Motivation_Level",
    "Internet_Access",
]
DATASET_URL = "https://www.kaggle.com/datasets/lainguyn123/student-performance-factors"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_meta() -> dict:
    meta_path = Path(META_PATH)
    if not meta_path.exists():
        return {}
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_dataset() -> pd.DataFrame:
    return pd.read_csv(DATASET_PATH)


def inject_css() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(180deg, #FFF8EF 0%, #EAF6FF 100%);
            color: #24445E;
        }
        .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
        .hero {
            background: linear-gradient(135deg, #D9F0FF 0%, #FFF6E8 100%);
            border: 1px solid #CFE8F7;
            padding: 1.6rem 2rem;
            border-radius: 22px;
            box-shadow: 0 10px 30px rgba(74, 144, 184, 0.08);
            margin-bottom: 1rem;
        }
        .badge {
            display: inline-block;
            background: rgba(255,255,255,0.75);
            color: #3B7CA3;
            border: 1px solid #CFE8F7;
            padding: 0.3rem 0.7rem;
            border-radius: 999px;
            font-size: 0.82rem;
            margin-bottom: 0.6rem;
            font-weight: 600;
        }
        .hero h1 { margin: 0; color: #24597A; font-size: 2rem; }
        .hero p { margin: 0.5rem 0 0 0; color: #4F6F86; }
        div[data-testid="stMetric"] {
            background: linear-gradient(135deg, #EAF6FF 0%, #FFF8EF 100%);
            border: 1px solid #D6EBF7;
            padding: 0.8rem 1rem;
            border-radius: 14px;
        }
        div[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #FDF7F0 0%, #EDF7FD 100%);
            border-right: 1px solid #DCEFF9;
        }
        .stButton > button {
            background: linear-gradient(90deg, #7EC8E3, #5BAFD1);
            color: white; border: none; border-radius: 12px;
            padding: 0.6rem 1.2rem; font-weight: 600; width: 100%;
        }
        .stButton > button:hover {
            background: linear-gradient(90deg, #6BBBD9, #4EA4C8);
            color: white; border: none;
        }
        .small-note { color: #5F7F95; font-size: 0.9rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(meta: dict) -> None:
    st.sidebar.header("Ringkasan Dataset")
    if meta:
        st.sidebar.metric("Total Baris (Mentah)", f"{meta.get('total_rows_raw', '-'):,}".replace(",", "."))
        st.sidebar.metric("Baris Bersih (Training)", f"{meta.get('total_rows_clean', '-'):,}".replace(",", "."))
        st.sidebar.metric("Jumlah Fitur Model", "7 fitur")
        st.sidebar.metric("Rata-Rata Skor Dataset", f"{meta.get('mean_exam_score', 0):.2f}")
    else:
        st.sidebar.info("Metadata belum tersedia. Jalankan `python train_model.py`.")

    st.sidebar.markdown("---")
    st.sidebar.caption("Sumber dataset publik Kaggle:")
    st.sidebar.markdown("[Student Performance Factors - lainguyn123](%s)" % DATASET_URL)


def prediction_tab(model, meta: dict) -> None:
    mean_score = float(meta.get("mean_exam_score", 0))
    with st.container(border=True):
        st.subheader("Form Input Prediksi")
        col1, col2 = st.columns(2)
        with col1:
            hours_studied = st.number_input("Jam Belajar per Minggu", 0, 60, 20, 1)
            attendance = st.slider("Persentase Kehadiran (%)", 0, 100, 80)
            sleep_hours = st.number_input("Durasi Tidur per Malam (jam)", 0, 24, 7, 1)
            previous_scores = st.number_input("Nilai Ujian Sebelumnya", 0, 100, 75, 1)
        with col2:
            tutoring_sessions = st.number_input("Jumlah Sesi Les/Bimbingan", 0, 20, 1, 1)
            motivation_label = st.selectbox("Tingkat Motivasi", ["Rendah", "Sedang", "Tinggi"], index=1)
            internet_label = st.selectbox("Akses Internet", ["Ya", "Tidak"], index=0)
        submitted = st.button("Prediksi Skor Ujian", type="primary")

    if not submitted:
        st.info("Isi form lalu klik **Prediksi Skor Ujian** untuk melihat estimasi.")
        return

    motivation_map = {"Rendah": "Low", "Sedang": "Medium", "Tinggi": "High"}
    internet_map = {"Ya": "Yes", "Tidak": "No"}
    input_data = pd.DataFrame(
        [{
            "Hours_Studied": hours_studied,
            "Attendance": attendance,
            "Sleep_Hours": sleep_hours,
            "Previous_Scores": previous_scores,
            "Tutoring_Sessions": tutoring_sessions,
            "Motivation_Level": motivation_map[motivation_label],
            "Internet_Access": internet_map[internet_label],
        }],
        columns=FEATURE_COLUMNS,
    )

    prediction = float(model.predict(input_data)[0])
    prediction = min(100.0, max(0.0, round(prediction, 2)))
    delta = prediction - mean_score
    delta_str = f"{delta:+.2f} poin"

    with st.container(border=True):
        st.subheader("Hasil Prediksi")
        m1, m2 = st.columns(2)
        m1.metric("Estimasi Skor Ujian Akhir", f"{prediction:.2f}")
        m2.metric("Selisih terhadap Rata-Rata Dataset", delta_str, delta=f"{delta:+.2f}")

        if prediction >= 80:
            st.success("Kategori: **Sangat Baik**. Performa diprediksi sangat baik.")
        elif prediction >= 70:
            st.info("Kategori: **Lulus/Baik**. Performa diprediksi baik dan berpotensi lulus.")
        else:
            st.warning("Kategori: **Perlu Perhatian**. Performa diprediksi perlu ditingkatkan.")

        suggestions = []
        if hours_studied < 10:
            suggestions.append("Tingkatkan jam belajar mingguan agar pemahaman materi lebih kuat.")
        if attendance < 75:
            suggestions.append("Perbaiki kehadiran, karena absensi tinggi dapat menurunkan performa.")
        if sleep_hours < 6:
            suggestions.append("Tambahkan waktu tidur agar fokus saat belajar lebih optimal.")
        if tutoring_sessions == 0 and prediction < 75:
            suggestions.append("Pertimbangkan sesi les/bimbingan untuk dukungan belajar tambahan.")
        if not suggestions:
            suggestions.append("Pertahankan kebiasaan belajar yang sudah baik dan konsisten.")
        st.markdown("**Saran:** " + " ".join(suggestions))


def exploration_tab() -> None:
    try:
        df = load_dataset()
    except Exception:
        st.error("Dataset `StudentPerformanceFactors.csv` tidak ditemukan.")
        return

    st.subheader("Ringkasan Statistik Exam Score")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Nilai Tertinggi", f"{df['Exam_Score'].max():.2f}")
    c2.metric("Nilai Terendah", f"{df['Exam_Score'].min():.2f}")
    c3.metric("Rata-Rata", f"{df['Exam_Score'].mean():.2f}")
    c4.metric("Median", f"{df['Exam_Score'].median():.2f}")

    left, right = st.columns(2)
    with left:
        st.markdown("**Rata-Rata Skor berdasarkan Tingkat Motivasi**")
        mot = df.groupby("Motivation_Level", as_index=False)["Exam_Score"].mean().set_index("Motivation_Level")
        st.bar_chart(mot)
    with right:
        st.markdown("**Hubungan Jam Belajar vs Skor Ujian**")
        scatter_df = df[["Hours_Studied", "Exam_Score"]].dropna()
        st.scatter_chart(scatter_df, x="Hours_Studied", y="Exam_Score")

    st.markdown("**Cuplikan 10 Baris Pertama Dataset**")
    st.dataframe(df.head(10), use_container_width=True)


def model_info_tab(meta: dict) -> None:
    st.subheader("Performa Model")
    c1, c2 = st.columns(2)
    c1.metric("MAE", f"{meta.get('mae', 0):.2f}" if meta else "-")
    c2.metric("R2 Score", f"{meta.get('r2', 0):.2f}" if meta else "-")

    with st.container(border=True):
        st.markdown("**Fitur yang Digunakan (7 fitur):**")
        st.markdown(
            """
            - `Hours_Studied`: jam belajar per minggu.
            - `Attendance`: persentase kehadiran (0-100).
            - `Sleep_Hours`: durasi tidur per malam.
            - `Previous_Scores`: nilai ujian sebelumnya.
            - `Tutoring_Sessions`: jumlah sesi les/bimbingan.
            - `Motivation_Level`: tingkat motivasi (Low/Medium/High).
            - `Internet_Access`: akses internet (Yes/No).
            """
        )
        st.markdown(f"**Sumber Dataset:** [Student Performance Factors - Kaggle]({DATASET_URL})")
        st.caption("Model: RandomForestRegressor dalam Pipeline dengan OneHotEncoder untuk fitur kategorikal.")


def main() -> None:
    st.set_page_config(page_title="Prediksi Skor Ujian Siswa", page_icon="🎓", layout="wide")
    inject_css()

    st.markdown(
        """
        <div class="hero">
            <div class="badge">Machine Learning • Streamlit • Tugas Kuliah</div>
            <h1>Prediksi Skor Ujian Siswa</h1>
            <p>Aplikasi prediktif interaktif berbasis dataset publik Kaggle "Student Performance Factors" untuk estimasi Exam Score.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    meta = load_meta()
    render_sidebar(meta)

    try:
        model = load_model()
    except Exception:
        with st.spinner("Model belum ditemukan. Sedang melatih model otomatis..."):
            try:
                import train_model

                train_model.main()
                load_model.clear()
                load_meta.clear()
            except Exception as e:
                st.error(f"Gagal melatih model otomatis: {e}")
                st.stop()
        try:
            model = load_model()
            meta = load_meta()
        except Exception:
            st.error("Model belum tersedia. Pastikan `StudentPerformanceFactors.csv` ada lalu jalankan `python train_model.py`.")
            st.stop()

    tab1, tab2, tab3 = st.tabs(["Prediksi Nilai", "Eksplorasi Dataset", "Info Model & Dataset"])
    with tab1:
        prediction_tab(model, meta)
    with tab2:
        exploration_tab()
    with tab3:
        model_info_tab(meta)


if __name__ == "__main__":
    main()
