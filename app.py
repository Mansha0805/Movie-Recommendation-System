"""
Movie Recommender System — Streamlit Web Application

A content-based movie recommendation engine that suggests similar movies
based on metadata (overview, genres, keywords, cast, crew) using cosine
similarity over bag-of-words vectors.

Usage:
    export TMDB_API_KEY="your_api_key_here"
    streamlit run app.py
"""

import os
import pickle

import pandas as pd
import requests
import streamlit as st

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
TMDB_API_KEY = os.getenv("TMDB_API_KEY")
POSTER_BASE_URL = "https://image.tmdb.org/t/p/w500"
NUM_RECOMMENDATIONS = 5

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Movie Recommender System",
    page_icon="🎬",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Data loading (cached so it only runs once)
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    """Load the pre-processed movie DataFrame and similarity matrix."""
    base = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base, "models")

    dict_path = os.path.join(models_dir, "movie_dict.pkl")
    sim_path = os.path.join(models_dir, "similarity.pkl")

    if not os.path.exists(dict_path):
        st.error("❌ `models/movie_dict.pkl` not found. Run the training pipeline first.")
        st.stop()
    if not os.path.exists(sim_path):
        st.error(
            "❌ `models/similarity.pkl` not found. "
            "Run `python scripts/generate_similarity.py` to generate it."
        )
        st.stop()

    with open(dict_path, "rb") as f:
        movies_dict = pickle.load(f)
    with open(sim_path, "rb") as f:
        similarity = pickle.load(f)

    return pd.DataFrame(movies_dict), similarity


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def fetch_poster(movie_id: int) -> str | None:
    """Fetch a movie poster URL from the TMDB API. Returns None on failure."""
    if not TMDB_API_KEY:
        return None
    try:
        url = f"https://api.themoviedb.org/3/movie/{movie_id}"
        resp = requests.get(url, params={"api_key": TMDB_API_KEY}, timeout=5)
        resp.raise_for_status()
        data = resp.json()
        poster_path = data.get("poster_path")
        if poster_path:
            return f"{POSTER_BASE_URL}{poster_path}"
    except (requests.RequestException, KeyError):
        pass
    return None


def recommend(movie: str, movies_df: pd.DataFrame, similarity_matrix):
    """Return lists of recommended movie names and poster URLs."""
    idx = movies_df[movies_df["title"] == movie].index[0]
    distances = similarity_matrix[idx]
    ranked = sorted(
        list(enumerate(distances)), reverse=True, key=lambda x: x[1]
    )[1 : NUM_RECOMMENDATIONS + 1]

    names, posters = [], []
    for i, _score in ranked:
        names.append(movies_df.iloc[i].title)
        posters.append(fetch_poster(movies_df.iloc[i].movie_id))

    return names, posters


# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------
def main():
    movies, similarity = load_data()

    # --- Header ---
    st.title("🎬 Movie Recommender System")
    st.markdown(
        "Select a movie you like, and we'll suggest similar ones based on "
        "genres, keywords, cast, crew, and plot overview."
    )

    if not TMDB_API_KEY:
        st.warning(
            "⚠️ `TMDB_API_KEY` environment variable not set — "
            "posters will not be displayed. "
            "Get a free key at https://www.themoviedb.org/settings/api"
        )

    # --- Movie selection ---
    selected = st.selectbox("Pick a movie:", movies["title"].values)

    if st.button("🎯 Recommend"):
        with st.spinner("Finding similar movies …"):
            names, posters = recommend(selected, movies, similarity)

        cols = st.columns(NUM_RECOMMENDATIONS)
        for col, name, poster in zip(cols, names, posters):
            with col:
                st.markdown(f"**{name}**")
                if poster:
                    st.image(poster, width="stretch")
                else:
                    st.info("Poster not available")

    # --- Sidebar ---
    with st.sidebar:
        st.header("About")
        st.markdown(
            "This app uses **content-based filtering** to recommend movies. "
            "Movie metadata (overview, genres, keywords, cast, and crew) is "
            "combined into a single text feature, vectorised with a "
            "bag-of-words model, and compared via **cosine similarity**."
        )
        st.markdown("---")
        st.markdown(
            "**Tech stack:** Python · Streamlit · scikit-learn · TMDB API"
        )
        st.markdown(
            f"**Movies in database:** {len(movies):,}"
        )


if __name__ == "__main__":
    main()
