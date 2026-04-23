# app.py
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ─── Page Config ───────────────────────────────────────────
st.set_page_config(
    page_title="📚 Book Recommender",
    page_icon="📚",
    layout="centered"
)

# ─── Load & Cache Data ─────────────────────────────────────
@st.cache_data  # Caches data so it doesn't reload on every click
def load_data():
    url = "https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/books.csv"
    books = pd.read_csv(url)
    books = books[['book_id','title','authors','average_rating','image_url']].dropna()
    books = books[books['title'].str.len() > 2]
    return books

@st.cache_data
def build_similarity_matrix(books):
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(books['title'])
    return cosine_similarity(tfidf_matrix, tfidf_matrix)

def get_recommendations(book_title, books, cosine_sim, n=5):
    indices = pd.Series(books.index, index=books['title']).drop_duplicates()
    if book_title not in indices:
        return None
    idx = indices[book_title]
    sim_scores = sorted(list(enumerate(cosine_sim[idx])), key=lambda x: x[1], reverse=True)[1:n+1]
    return books.iloc[[i[0] for i in sim_scores]]

# ─── App UI ────────────────────────────────────────────────
st.title("📚 Book Recommendation System")
st.markdown("Select a book you've read and discover similar books you might love!")
st.divider()

# Load data
with st.spinner("Loading books..."):
    books = load_data()
    cosine_sim = build_similarity_matrix(books)

# Dropdown to select a book
book_list = sorted(books['title'].unique().tolist())
selected_book = st.selectbox("🔍 Choose a book:", book_list)

# Button
if st.button("Get Recommendations 🚀"):
    results = get_recommendations(selected_book, books, cosine_sim)
    
    if results is None:
        st.error("Book not found. Try another one!")
    else:
        st.subheader(f"Books similar to **{selected_book}**:")
        st.divider()
        
        # Display results in columns
        cols = st.columns(5)
        for i, (_, row) in enumerate(results.iterrows()):
            with cols[i]:
                if pd.notna(row['image_url']) and row['image_url'] != '':
                    st.image(row['image_url'], width=120)
                st.markdown(f"**{row['title'][:40]}**")
                st.caption(f"✍️ {row['authors']}")
                st.caption(f"⭐ {row['average_rating']}")

st.divider()
st.caption("Built with ❤️ using Python & Streamlit")