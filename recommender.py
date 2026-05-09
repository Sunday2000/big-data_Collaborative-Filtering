"""
recommender.py
--------------
Item-Item Collaborative Filtering for movie recommendations.

CONCEPT IN ONE PARAGRAPH:
We build a matrix where rows = users, columns = movies, cells = ratings.
For each pair of movies, we compute how "similar" they are based on how
users rated them (cosine similarity on the rating vectors). Then, for a
target user, we predict their score for an unseen movie as a weighted
average of their ratings on similar movies. We return the top-N predictions.
"""

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


class ItemItemRecommender:
    """Item-Item Collaborative Filtering recommender (Top-N)."""

    def __init__(self, ratings_df: pd.DataFrame, movies_df: pd.DataFrame):
        """
        Parameters
        ----------
        ratings_df : DataFrame with columns ['user_id', 'movie_id', 'rating']
        movies_df  : DataFrame with columns ['movie_id', 'title', 'genre']
        """
        self.ratings_df = ratings_df.copy()
        self.movies_df = movies_df.copy()

        # Will be filled by fit()
        self.user_item_matrix = None      # rows=users, cols=movies
        self.item_similarity = None       # square matrix of movie-movie similarities
        self.item_similarity_df = None    # same as above, with movie_id labels

        self.fit()

    # ------------------------------------------------------------------
    # STEP 1 — Build the user-item matrix
    # ------------------------------------------------------------------
    def _build_user_item_matrix(self) -> pd.DataFrame:
        """
        Pivot the long-format ratings table into a wide matrix.
        Missing ratings become 0 (the user hasn't rated this movie).

        Why fill with 0? For cosine similarity, a 0 means "no contribution"
        for that user when comparing two items. It's the simplest convention
        and works well for explicit-rating systems like ours.
        """
        matrix = self.ratings_df.pivot_table(
            index="user_id",
            columns="movie_id",
            values="rating",
            fill_value=0,
        )
        return matrix

    # ------------------------------------------------------------------
    # STEP 2 — Compute item-item similarities
    # ------------------------------------------------------------------
    def _compute_item_similarity(self) -> np.ndarray:
        """
        Cosine similarity between every pair of movies.

        We transpose the user-item matrix so that ROWS become movies.
        Then sklearn's cosine_similarity gives us a (n_movies x n_movies) matrix
        where cell [i, j] = similarity between movie i and movie j.
        Values range from 0 (totally different) to 1 (identical rating pattern).
        """
        item_user_matrix = self.user_item_matrix.T.values  # transpose: items as rows
        similarity = cosine_similarity(item_user_matrix)
        return similarity

    def fit(self):
        """Run the full training pipeline."""
        self.user_item_matrix = self._build_user_item_matrix()
        self.item_similarity = self._compute_item_similarity()

        # Wrap in a DataFrame for easy lookup by movie_id
        movie_ids = self.user_item_matrix.columns
        self.item_similarity_df = pd.DataFrame(
            self.item_similarity,
            index=movie_ids,
            columns=movie_ids,
        )

    # ------------------------------------------------------------------
    # STEP 3 — Predict & recommend
    # ------------------------------------------------------------------
    def predict_score(self, user_id: str, movie_id: str, k: int = 5) -> float:
        """
        Predict how much `user_id` would rate `movie_id`.

        Algorithm (weighted average of similar items):
          1. Get all movies the user has rated.
          2. Find the top-k most similar movies (to `movie_id`) among those rated.
          3. Predicted score = sum(similarity * user_rating) / sum(similarity)

        Intuition: if the user rated several movies very similar to the target,
        and rated them highly, our prediction will be high.
        """
        if user_id not in self.user_item_matrix.index:
            return 0.0
        if movie_id not in self.item_similarity_df.index:
            return 0.0

        # Movies the user has actually rated (rating > 0)
        user_ratings = self.user_item_matrix.loc[user_id]
        rated_movies = user_ratings[user_ratings > 0]

        if rated_movies.empty:
            return 0.0

        # Similarities between the target movie and movies the user rated
        sims = self.item_similarity_df.loc[movie_id, rated_movies.index]

        # Keep only the top-k most similar
        top_k = sims.nlargest(k)

        # Avoid division by zero
        if top_k.sum() == 0:
            return 0.0

        # Weighted average
        weighted_sum = (top_k * rated_movies.loc[top_k.index]).sum()
        prediction = weighted_sum / top_k.sum()
        return float(prediction)

    def recommend_for_user(self, user_id: str, n: int = 5, k: int = 5) -> pd.DataFrame:
        """
        Top-N recommendations for an existing user.

        We score every movie the user has NOT yet rated, then return the top N.
        """
        if user_id not in self.user_item_matrix.index:
            raise ValueError(f"Unknown user_id: {user_id}")

        user_ratings = self.user_item_matrix.loc[user_id]
        unrated = user_ratings[user_ratings == 0].index

        scores = {
            mid: self.predict_score(user_id, mid, k=k)
            for mid in unrated
        }

        # Build a tidy result DataFrame
        result = (
            pd.DataFrame(scores.items(), columns=["movie_id", "predicted_score"])
            .merge(self.movies_df, on="movie_id")
            .sort_values("predicted_score", ascending=False)
            .head(n)
            .reset_index(drop=True)
        )
        return result

    def recommend_similar_items(self, movie_id: str, n: int = 5) -> pd.DataFrame:
        """
        Given a movie, return the N most similar movies.

        Use case: "Because you liked The Matrix, you might also like..."
        This works even for new users who haven't rated anything yet —
        a nice property of item-item CF.
        """
        if movie_id not in self.item_similarity_df.index:
            raise ValueError(f"Unknown movie_id: {movie_id}")

        sims = self.item_similarity_df[movie_id].drop(movie_id)  # exclude itself
        top = sims.nlargest(n)

        result = (
            top.reset_index()
            .rename(columns={movie_id: "similarity"})
            .merge(self.movies_df, on="movie_id")
            .sort_values("similarity", ascending=False)
            .reset_index(drop=True)
        )
        return result

    def recommend_for_new_user(
        self, liked_movie_ids: list, n: int = 5
    ) -> pd.DataFrame:
        """
        Cold-start case: a new user who hasn't rated anything yet picks
        a few movies they like, and we recommend based on that.

        We average the similarity vectors of the liked movies and return
        the top-N most similar movies that aren't in their "liked" list.
        """
        if not liked_movie_ids:
            return pd.DataFrame(columns=["movie_id", "title", "genre", "score"])

        valid = [m for m in liked_movie_ids if m in self.item_similarity_df.index]
        if not valid:
            return pd.DataFrame(columns=["movie_id", "title", "genre", "score"])

        # Mean similarity vector across all liked movies
        combined = self.item_similarity_df.loc[valid].mean(axis=0)
        # Exclude the movies already liked
        combined = combined.drop(labels=valid)

        top = combined.nlargest(n)
        result = (
            top.reset_index()
            .rename(columns={0: "score"})
            .merge(self.movies_df, on="movie_id")
            .sort_values("score", ascending=False)
            .reset_index(drop=True)
        )
        # Tidy column names (the rename above depends on pandas version)
        result.columns = ["movie_id", "score", "title", "genre"]
        return result[["movie_id", "title", "genre", "score"]]
