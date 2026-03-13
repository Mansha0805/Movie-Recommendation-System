"""
Movie Data Preprocessing & Model Training Pipeline

Processes raw TMDB 5000 movie/credit CSV data into the artefacts used by the
Streamlit recommender app:

    movie_dict.pkl  — serialised dict of {movie_id, title, tags}
    similarity.pkl  — cosine-similarity matrix (N × N, float64)

Source data (not included in the repo):
    • tmdb_5000_movies.csv
    • tmdb_5000_credits.csv
    Download from: https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata

Usage:
    python train_model.py                           # uses default CSV paths
    python train_model.py --movies m.csv --credits c.csv  # custom paths
"""

import argparse
import ast
import os
import pickle

import numpy as np
import pandas as pd
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ps = PorterStemmer()


# ── Helper functions ─────────────────────────────────────────────────────────

def extract_names(json_str: str) -> list[str]:
    """Extract all 'name' values from a JSON-encoded list of dicts."""
    return [item["name"] for item in ast.literal_eval(json_str)]


def extract_top3_cast(json_str: str) -> list[str]:
    """Return the top-3 cast member names."""
    return [
        item["name"]
        for i, item in enumerate(ast.literal_eval(json_str))
        if i < 3
    ]


def extract_director(json_str: str) -> list[str]:
    """Return a list containing only the director's name."""
    return [
        item["name"]
        for item in ast.literal_eval(json_str)
        if item["job"] == "Director"
    ]


def stem_text(text: str) -> str:
    """Apply Porter stemming to every word in *text*."""
    return " ".join(ps.stem(word) for word in text.split())


# ── Main pipeline ────────────────────────────────────────────────────────────

def build_model(movies_csv: str, credits_csv: str, output_dir: str) -> None:
    """Run the full preprocessing → vectorisation → similarity pipeline."""

    # 1. Load & merge -------------------------------------------------------
    print("Loading CSVs …")
    movies = pd.read_csv(movies_csv)
    credits = pd.read_csv(credits_csv)
    movies = movies.merge(credits, on="title")
    print(f"  → Merged dataset: {movies.shape[0]} rows, {movies.shape[1]} cols")

    # 2. Select relevant columns -------------------------------------------
    movies = movies[["movie_id", "title", "overview", "genres",
                      "keywords", "cast", "crew"]]
    movies.dropna(inplace=True)

    # 3. Feature extraction -------------------------------------------------
    print("Extracting features …")
    movies["genres"]   = movies["genres"].apply(extract_names)
    movies["keywords"] = movies["keywords"].apply(extract_names)
    movies["cast"]     = movies["cast"].apply(extract_top3_cast)
    movies["crew"]     = movies["crew"].apply(extract_director)
    movies["overview"] = movies["overview"].apply(str.split)

    # Remove spaces within multi-word names (e.g. "Sam Worthington" → "SamWorthington")
    for col in ("overview", "genres", "keywords", "cast", "crew"):
        movies[col] = movies[col].apply(
            lambda items: [w.replace(" ", "") for w in items]
        )

    # 4. Combine into a single *tags* column --------------------------------
    movies["tags"] = (
        movies["overview"]
        + movies["genres"]
        + movies["keywords"]
        + movies["cast"]
        + movies["crew"]
    )
    df = movies[["movie_id", "title", "tags"]].copy()
    df["tags"] = df["tags"].apply(lambda x: " ".join(x).lower())

    # 5. Stemming -----------------------------------------------------------
    print("Stemming tags …")
    df["tags"] = df["tags"].apply(stem_text)

    # 6. Vectorisation & similarity -----------------------------------------
    print("Vectorising & computing cosine similarity …")
    cv = CountVectorizer(max_features=5000, stop_words="english")
    vectors = cv.fit_transform(df["tags"]).toarray()
    similarity = cosine_similarity(vectors)
    print(f"  → Vectors: {vectors.shape}  |  Similarity: {similarity.shape}")

    # 7. Save artefacts -----------------------------------------------------
    dict_path = os.path.join(output_dir, "movie_dict.pkl")
    sim_path  = os.path.join(output_dir, "similarity.pkl")

    with open(dict_path, "wb") as f:
        pickle.dump(df.to_dict(), f)
    with open(sim_path, "wb") as f:
        pickle.dump(similarity, f)

    print(f"  → Saved {dict_path}  ({os.path.getsize(dict_path) / 1e6:.1f} MB)")
    print(f"  → Saved {sim_path}  ({os.path.getsize(sim_path) / 1e6:.1f} MB)")
    print("Done ✓")


# ── CLI entry point ──────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the movie recommender model from TMDB CSV data."
    )
    parser.add_argument(
        "--movies", default="tmdb_5000_movies.csv",
        help="Path to tmdb_5000_movies.csv  (default: %(default)s)",
    )
    parser.add_argument(
        "--credits", default="tmdb_5000_credits.csv",
        help="Path to tmdb_5000_credits.csv  (default: %(default)s)",
    )
    parser.add_argument(
        "--output-dir", default="models",
        help="Directory to write pickle artefacts  (default: %(default)s)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_model(args.movies, args.credits, args.output_dir)
