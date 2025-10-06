# content_based.py
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class ContentRecommender:
    def __init__(self, movies_csv_path: str, max_features: int = 5000):
        self.movies = pd.read_csv(movies_csv_path)
        self.movies["genres_text"] = (
            self.movies["genres"].fillna("").str.replace("|", " ", regex=False)
        )
        self.max_features = max_features
        self._fit()

    def _fit(self):
        # Keep a sparse TF-IDF matrix (small RAM). Do NOT make a full similarity matrix.
        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=self.max_features)
        self.X = self.vectorizer.fit_transform(self.movies["genres_text"])  # sparse
        self.title_to_idx = {t: i for i, t in enumerate(self.movies["title"])}

    def titles(self):
        return self.movies["title"].tolist()

    def recommend(self, title: str, top_k: int = 10):
        idx = self.title_to_idx.get(title)
        if idx is None:
            return []
        # Compute similarity ONLY for the selected movie (1 x N), not all pairs.
        sims = cosine_similarity(self.X[idx], self.X).ravel()
        sims[idx] = -1.0  # exclude the movie itself

        # Fast top-k
        if top_k >= len(sims):
            top_idx = np.argsort(-sims)
        else:
            part = np.argpartition(-sims, top_k)[:top_k]
            top_idx = part[np.argsort(-sims[part])]

        return self.movies.iloc[top_idx]["title"].tolist()
