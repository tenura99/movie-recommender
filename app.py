
import streamlit as st
from pathlib import Path
from content_based import ContentRecommender

DATA_DIR = Path("data/ml-latest-small")
MOVIES_CSV = DATA_DIR / "movies.csv"

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="centered")
st.title("🎬 Movie Recommender — Content-Based")

if not MOVIES_CSV.exists():
    st.error("`movies.csv` not found. Please download MovieLens dataset into data/ml-latest-small/.")
    st.stop()

@st.cache_resource
def load_recommender():
    return ContentRecommender(str(MOVIES_CSV))

rec = load_recommender()

movie = st.selectbox("🎥 Pick a movie:", rec.titles())
k = st.slider("How many recommendations?", 5, 20, 10)

if st.button("Recommend"):
    recs = rec.recommend(movie, top_k=int(k))
    st.subheader("Because it shares similar genres/tags:")
    for r in recs:
        st.write("•", r)

