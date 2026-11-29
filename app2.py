
import streamlit as st
import pandas as pd
import numpy as np
from urllib.parse import quote_plus
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


st.set_page_config(
    page_title="BookMatch | Rekomendasi Buku",
    page_icon="📚",
    layout="wide"
)


# ---------- Tampilan ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: linear-gradient(135deg,#f7f5ef 0%,#f2f5f1 100%);
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

.hero {
    background: linear-gradient(115deg,#173f35,#286653);
    padding: 30px 34px;
    border-radius: 22px;
    color: white;
    margin-bottom: 22px;
    box-shadow: 0 12px 30px rgba(23,63,53,.13);
}

.hero h1 {
    font-family:'Playfair Display',serif;
    font-size: 2.6rem;
    margin: 0 0 5px 0;
    color: #fff;
}

.hero p {
    color:#e3eee8;
    margin:0;
    font-size:1rem;
}

.eyebrow {
    text-transform:uppercase;
    letter-spacing:2px;
    font-size:.72rem;
    color:#d2e7d9;
    font-weight:700;
}

.book-card {
    background:#fff;
    border:1px solid #e6e9e2;
    border-radius:16px;
    padding:17px;
    min-height:190px;
    box-shadow:0 5px 18px rgba(31,54,43,.05);
}

.book-card h3 {
    color:#173f35;
    font-family:'Playfair Display',serif;
    font-size:1.15rem;
    margin:7px 0 5px;
}

.book-card p {
    color:#68766e;
    font-size:.88rem;
    margin:4px 0;
}

.tag {
    display:inline-block;
    padding:4px 9px;
    background:#eaf3ed;
    color:#286653;
    border-radius:30px;
    font-size:.72rem;
    font-weight:700;
}

.score {
    color:#286653;
    font-weight:700;
    font-size:.84rem;
}

.metric {
    background:#fff;
    border:1px solid #e7eae4;
    padding:14px 16px;
    border-radius:14px;
}

div[data-testid="stMetricValue"] {
    color:#173f35;
}

h2, h3 {
    color:#173f35;
}

.stButton>button {
    border-radius:10px;
    font-weight:600;
}

.small-note {
    color:#78847c;
    font-size:.8rem;
}
</style>
""", unsafe_allow_html=True)


# ---------- Membaca Dataset ----------
@st.cache_data
def load_data():
    return pd.read_csv("dataset_buku.csv")


# ---------- Fungsi Link Buku Digital ----------
def digital_book_links(judul, penulis):
    pencarian = f"{judul} {penulis}"
    query = quote_plus(pencarian)

    google_books = f"https://books.google.com/books?q={query}"
    internet_archive = f"https://archive.org/search?query={query}"

    return google_books, internet_archive


# ---------- Memproses Data Buku ----------
df = load_data()

df["teks_fitur"] = (
    df["judul"].fillna("") + " " +
    df["penulis"].fillna("") + " " +
    df["kategori"].fillna("") + " " +
    df["subkategori"].fillna("") + " " +
    df["deskripsi"].fillna("") + " " +
    df["kata_kunci"].fillna("")
)

vectorizer = TfidfVectorizer(
    stop_words=None,
    ngram_range=(1,2)
)

tfidf_matrix = vectorizer.fit_transform(df["teks_fitur"])

similarity = cosine_similarity(
    tfidf_matrix,
    tfidf_matrix
)


# ---------- Header Aplikasi ----------
st.markdown("""
<div class="hero">
  <div class="eyebrow">Temukan bacaan berikutnya</div>
  <h1>BookMatch 📚</h1>
  <p>Rekomendasi buku yang lebih dekat dengan minat dan kebutuhan bacamu.</p>
</div>
""", unsafe_allow_html=True)


# ---------- Statistik ----------
m1, m2, m3 = st.columns(3)

m1.metric("Koleksi buku", f"{len(df)} judul")
m2.metric("Kategori", f"{df['kategori'].nunique()} kategori")
m3.metric("Metode AI", "Cosine Similarity")


# ---------- Menu Utama ----------
tab1, tab2, tab3 = st.tabs([
    "✨ Rekomendasi",
    "🔎 Jelajahi Buku",
    "ℹ️ Tentang Sistem"
])


# ==================================================
# TAB 1: REKOMENDASI BUKU
# ==================================================

with tab1:

    left, right = st.columns([1, 1.5], gap="large")

    with left:

        st.subheader("Sesuaikan rekomendasimu")

        mode = st.radio(
            "Cara mencari rekomendasi",
            [
                "Berdasarkan buku pilihan",
                "Berdasarkan kategori"
            ],
            index=0
        )

        if mode == "Berdasarkan buku pilihan":

            selected_title = st.selectbox(
                "Pilih buku yang kamu sukai",
                df["judul"].tolist()
            )

            selected_idx = int(
                df.index[df["judul"] == selected_title][0]
            )

            top_n = st.slider(
                "Jumlah rekomendasi",
                3, 8, 5
            )

            st.caption(
                "Sistem akan mencari buku dengan karakteristik paling mirip."
            )

            if st.button(
                "Cari rekomendasi",
                type="primary",
                use_container_width=True
            ):

                scores = list(
                    enumerate(similarity[selected_idx])
                )

                scores = sorted(
                    scores,
                    key=lambda x: x[1],
                    reverse=True
                )

                results = [
                    (i, s)
                    for i, s in scores
                    if i != selected_idx
                ][:top_n]

                st.session_state["recommendations"] = [
                    (i, s) for i, s in results
                ]

                st.session_state["source_title"] = selected_title

        else:

            categories = sorted(df["kategori"].unique())

            selected_cat = st.selectbox(
                "Pilih kategori favorit",
                categories
            )

            top_n = st.slider(
                "Jumlah rekomendasi ",
                3, 8, 5
            )

            st.caption(
                "Sistem akan memilih buku dari kategori pilihan dengan skor kemiripan tertinggi."
            )

            if st.button(
                "Cari buku kategori",
                type="primary",
                use_container_width=True
            ):

                candidates = df.index[
                    df["kategori"] == selected_cat
                ].tolist()

                profile = np.asarray(
                    tfidf_matrix[candidates].mean(axis=0)
                )

                category_scores = cosine_similarity(
                    profile,
                    tfidf_matrix
                ).ravel()

                ranked = sorted(
                    [
                        (i, category_scores[i])
                        for i in candidates
                    ],
                    key=lambda x: x[1],
                    reverse=True
                )[:top_n]

                st.session_state["recommendations"] = ranked

                st.session_state["source_title"] = (
                    f"Kategori: {selected_cat}"
                )


    # ---------- Hasil Rekomendasi ----------
    with right:

        st.subheader("Hasil rekomendasi")

        if "recommendations" in st.session_state:

            st.caption(
                f"Hasil untuk **{st.session_state['source_title']}**"
            )

            for rank, (i, score) in enumerate(
                st.session_state["recommendations"],
                start=1
            ):

                r = df.iloc[i]

                st.markdown(f"""
                <div class="book-card">
                  <span class="tag">{r['kategori']}</span>
                  <h3>{rank}. {r['judul']}</h3>
                  <p>✍️ {r['penulis']} &nbsp; · &nbsp; 📅 {int(r['tahun'])} &nbsp; · &nbsp; ⭐ {r['rating']}</p>
                  <p>{r['deskripsi']}</p>
                  <div class="score">
                    Tingkat kemiripan: {score*100:.1f}%
                  </div>
                </div><br>
                """, unsafe_allow_html=True)

                # Link buku digital
                google_url, archive_url = digital_book_links(
                    r["judul"],
                    r["penulis"]
                )

                col1, col2 = st.columns(2)

                with col1:
                    st.link_button(
                        "📖 Google Books",
                        google_url,
                        use_container_width=True
                    )

                with col2:
                    st.link_button(
                        "🔎 Internet Archive",
                        archive_url,
                        use_container_width=True
                    )

        else:

            st.info(
                "Pilih buku atau kategori di sebelah kiri, lalu tekan tombol rekomendasi."
            )

            st.markdown(
                "**Cara kerja singkat:** sistem mengubah informasi buku menjadi vektor TF-IDF, lalu menghitung kemiripan antarvektor menggunakan Cosine Similarity."
            )


# ==================================================
# TAB 2: KATALOG BUKU
# ==================================================

with tab2:

    st.subheader("Katalog buku")

    c1, c2 = st.columns([1, 1])

    with c1:

        query = st.text_input(
            "Cari judul, penulis, atau kata kunci",
            placeholder="Contoh: pemrograman, sejarah, belajar..."
        )

    with c2:

        cat_filter = st.selectbox(
            "Filter kategori",
            ["Semua kategori"] + sorted(df["kategori"].unique())
        )

    view = df.copy()

    if query:

        mask = view[
            [
                "judul",
                "penulis",
                "kategori",
                "deskripsi",
                "kata_kunci"
            ]
        ].astype(str).apply(
            lambda col: col.str.contains(
                query,
                case=False,
                na=False
            )
        ).any(axis=1)

        view = view[mask]

    if cat_filter != "Semua kategori":

        view = view[
            view["kategori"] == cat_filter
        ]

    st.caption(
        f"Menampilkan {len(view)} dari {len(df)} buku"
    )

    for start in range(0, len(view), 3):

        cols = st.columns(3)

        for col, (_, r) in zip(
            cols,
            view.iloc[start:start+3].iterrows()
        ):

            with col:

                st.markdown(f"""
                <div class="book-card">
                  <span class="tag">{r['kategori']}</span>
                  <h3>{r['judul']}</h3>
                  <p>✍️ {r['penulis']} · ⭐ {r['rating']}</p>
                  <p>{r['deskripsi']}</p>
                </div>
                """, unsafe_allow_html=True)

                # Link buku digital
                google_url, archive_url = digital_book_links(
                    r["judul"],
                    r["penulis"]
                )

                col1, col2 = st.columns(2)

                with col1:
                    st.link_button(
                        "📖 Google Books",
                        google_url,
                        use_container_width=True
                    )

                with col2:
                    st.link_button(
                        "🔎 Internet Archive",
                        archive_url,
                        use_container_width=True
                    )

                st.write("")


# ==================================================
# TAB 3: TENTANG SISTEM
# ==================================================

with tab3:

    st.subheader("Tentang BookMatch")

    st.write(
        "BookMatch merupakan prototipe sistem rekomendasi buku berbasis content-based filtering. Sistem membandingkan informasi buku, seperti judul, penulis, kategori, subkategori, deskripsi, dan kata kunci."
    )

    st.markdown("**Tahapan proses AI**")

    st.markdown("""
    1. **Input:** pengguna memilih salah satu buku atau kategori yang diminati.
    2. **Preprocessing:** informasi buku digabung menjadi teks fitur.
    3. **Pembobotan:** TF-IDF mengubah teks menjadi representasi numerik.
    4. **Perhitungan:** Cosine Similarity menghitung kedekatan vektor.
    5. **Output:** buku diurutkan berdasarkan skor kemiripan tertinggi.
    """)

    st.info(
        "Catatan dataset: file CSV bawaan berisi 100+ data contoh untuk demonstrasi dan pengujian awal. Untuk laporan akhir, dataset dapat diganti atau dilengkapi dengan data buku nyata yang sumbernya dicantumkan."
    )

    st.markdown("**Rumus Cosine Similarity**")

    st.latex(
        r"\text{cosine}(A,B)=\frac{A\cdot B}{\|A\|\|B\|}"
    )

    st.caption(
        "Nilai yang semakin mendekati 1 menunjukkan dua representasi buku semakin mirip."
    )