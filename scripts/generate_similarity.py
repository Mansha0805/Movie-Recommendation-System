"""
Generate the cosine similarity matrix from the pre-processed movie data.

This script reads movie_dict.pkl (which contains movie_id, title, and
pre-processed tags for ~4800 movies), vectorises the tags using a
bag-of-words model, computes pairwise cosine similarity, and saves the
result as similarity.pkl.

Usage:
    python generate_similarity.py
"""

import os
import pickle

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def main():
    # Resolve paths: scripts/ → project root → models/
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(base_dir, "models")
    dict_path = os.path.join(models_dir, "movie_dict.pkl")

    # ------------------------------------------------------------------
    # 1.  Load the pre-processed movie data
    # ------------------------------------------------------------------
    print(f"Loading movie data from {dict_path} ...")
    with open(dict_path, "rb") as f:
        movies_dict = pickle.load(f)
    movies = pd.DataFrame(movies_dict)
    print(f"  → {len(movies)} movies loaded  (columns: {list(movies.columns)})")

    # ------------------------------------------------------------------
    # 2.  Vectorise tags (bag-of-words, top 5 000 features)
    # ------------------------------------------------------------------
    print("Vectorising tags with CountVectorizer …")
    cv = CountVectorizer(max_features=5000, stop_words="english")
    vectors = cv.fit_transform(movies["tags"]).toarray()
    print(f"  → Feature matrix shape: {vectors.shape}")

    # ------------------------------------------------------------------
    # 3.  Compute cosine similarity
    # ------------------------------------------------------------------
    print("Computing cosine similarity matrix …")
    similarity = cosine_similarity(vectors)
    print(f"  → Similarity matrix shape: {similarity.shape}")

    # ------------------------------------------------------------------
    # 4.  Save to disk
    # ------------------------------------------------------------------
    out_path = os.path.join(models_dir, "similarity.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(similarity, f)
    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"  → Saved to {out_path}  ({size_mb:.1f} MB)")
    print("Done ✓")


if __name__ == "__main__":
    main()
