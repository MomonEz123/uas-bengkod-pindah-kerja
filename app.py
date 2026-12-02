import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Prediksi Keinginan Pindah Kerja", page_icon="💼", layout="wide")


@st.cache_resource
def load_artifact():
    return joblib.load("model_pindah_kerja.joblib")


art = load_artifact()
model = art["model"]
opts = art["cat_options"]
stats = art["num_stats"]

FEATURE_INFO = {
    "indeks_pembangunan_kota": "Indeks pembangunan kota tempat tinggal (0–1).",
    "jenis_kelamin": "Jenis kelamin peserta.",
    "pengalaman_relevan": "Apakah peserta punya pengalaman kerja relevan di bidang data.",
    "status_kuliah": "Status perkuliahan saat ini.",
    "pendidikan": "Jenjang pendidikan terakhir.",
    "jurusan": "Bidang jurusan pendidikan.",
    "lama_pengalaman_thn": "Total pengalaman kerja (tahun). 0 = kurang dari 1 tahun, 21 = lebih dari 20 tahun.",
    "ukuran_perusahaan": "Jumlah karyawan di perusahaan saat ini.",
    "tipe_perusahaan": "Jenis perusahaan tempat bekerja saat ini.",
    "jeda_pindah_kerja_thn": "Selisih tahun pekerjaan sebelumnya & sekarang. 0 = belum pernah pindah, 5 = lebih dari 4 tahun.",
    "jam_pelatihan": "Jumlah jam pelatihan yang diselesaikan.",
    "sumber_info": "Dari mana peserta mengetahui program.",
    "skor_tes_awal": "Skor tes awal (0–100).",
    "jumlah_modul_selesai": "Jumlah modul pelatihan yang sudah selesai.",
    "skor_kepuasan_kerja": "Skor kepuasan kerja (semakin tinggi semakin puas).",
    "persentase_kenaikan_gaji": "Persentase kenaikan gaji terakhir.",
    "jarak_rumah_ke_kantor_km": "Jarak rumah ke kantor (km).",
    "kegiatan_ekstrakurikuler": "Kegiatan ekstrakurikuler peserta.",
    "estimasi_gaji_bulanan_juta": "Estimasi gaji bulanan (juta Rupiah).",
    "sertifikasi_it": "Sertifikasi IT yang dimiliki.",
}
INT_FEATURES = {"lama_pengalaman_thn", "jeda_pindah_kerja_thn", "jumlah_modul_selesai", "jam_pelatihan"}

# ---------------- Sidebar
st.sidebar.title("ℹ️ Tentang Model")
st.sidebar.write(f"**Model:** {art['model_name']}")
st.sidebar.write(f"**scikit-learn:** {art['sklearn_version']}")
st.sidebar.subheader("Performa (data uji)")
for k, v in art["metrics"].items():
    st.sidebar.metric(k, f"{v:.3f}")

st.title("💼 Prediksi Keinginan Pindah Kerja Peserta Pelatihan")
st.caption("UAS Bengkel Koding Data Science — prediksi apakah peserta pelatihan sedang mencari pekerjaan baru.")

tab_pred, tab_eval, tab_info = st.tabs(["🔮 Prediksi", "📊 Evaluasi Model", "📖 Penjelasan Fitur"])

# ---------------- Tab Prediksi
with tab_pred:
    with st.form("form_prediksi"):
        st.subheader("Data Peserta")
        values = {}
        c1, c2, c3 = st.columns(3)
        cols = [c1, c2, c3]
        order = art["num_features"] + art["cat_features"]
        for i, feat in enumerate(order):
            col = cols[i % 3]
            label = feat.replace("_", " ").capitalize()
            if feat in opts:
                choices = opts[feat]
                values[feat] = col.selectbox(label, choices, help=FEATURE_INFO.get(feat))
            else:
                s = stats[feat]
                lo, hi, med = float(s["min"]), float(s["max"]), float(s["median"])
                if feat in INT_FEATURES:
                    values[feat] = col.number_input(label, int(lo), int(hi), int(round(med)), step=1,
                                                    help=FEATURE_INFO.get(feat))
                else:
                    step = 0.001 if hi <= 1 else 0.1
                    values[feat] = col.number_input(label, lo, hi, med, step=step, help=FEATURE_INFO.get(feat))
        submitted = st.form_submit_button("Prediksi", type="primary", use_container_width=True)

    if submitted:
        X_new = pd.DataFrame([values])[order]
        X_new[art["num_features"]] = X_new[art["num_features"]].astype(float)
        pred = int(model.predict(X_new)[0])
        proba = float(model.predict_proba(X_new)[0, 1])

        st.divider()
        r1, r2 = st.columns([1, 2])
        with r1:
            if pred == 1:
                st.error("### ⚠️ Berpotensi INGIN PINDAH KERJA")
            else:
                st.success("### ✅ Cenderung TIDAK ingin pindah kerja")
            st.metric("Probabilitas ingin pindah", f"{proba*100:.1f}%")
            st.progress(proba)
        with r2:
            fig, ax = plt.subplots(figsize=(6, 1.6))
            ax.barh(["Tidak pindah", "Ingin pindah"], [1 - proba, proba], color=["#4C72B0", "#DD8452"])
            ax.set_xlim(0, 1)
            for y, v in enumerate([1 - proba, proba]):
                ax.text(v + 0.01, y, f"{v*100:.1f}%", va="center")
            ax.spines[["top", "right"]].set_visible(False)
            st.pyplot(fig)
        with st.expander("Lihat data yang dikirim ke model"):
            st.dataframe(X_new.T.rename(columns={0: "nilai"}))

# ---------------- Tab Evaluasi
with tab_eval:
    st.subheader("Perbandingan 9 Model (3 kategori × 3 skenario)")
    res = pd.DataFrame(art["results_table"])
    st.dataframe(res, use_container_width=True, hide_index=True)
    pivot = res.pivot(index="Model", columns="Skenario", values="F1-score")
    st.bar_chart(pivot)
    st.caption("Skenario Direct memakai kolom yang bocor (leakage) sehingga skornya terlalu optimis; "
               "model terbaik dipilih dari skenario tanpa leakage.")

    st.subheader("Faktor paling berpengaruh (permutation importance)")
    fi = pd.Series(art["feature_importance"]).sort_values()
    fig, ax = plt.subplots(figsize=(7, 5))
    fi.plot(kind="barh", ax=ax, color="#55A868")
    ax.set_xlabel("Penurunan F1 jika fitur diacak")
    st.pyplot(fig)

# ---------------- Tab Info
with tab_info:
    st.subheader("Penjelasan Fitur Input")
    st.table(pd.DataFrame({"Fitur": list(FEATURE_INFO), "Keterangan": list(FEATURE_INFO.values())}))
    st.info("Kolom `id_peserta`, `kode_kota`, `kode_departemen_asal`, `tanggal_daftar` tidak dipakai (tidak relevan), "
            "sedangkan `sudah_ajukan_resign` dan `akses_lamaran_linkedin` dihapus karena berisiko data leakage.")
