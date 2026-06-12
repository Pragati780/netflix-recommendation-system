"""
item_cf.py
----------
Item-Based Collaborative Filtering using cosine similarity on the user-item matrix.

Algorithm Overview
------------------
1. Build a user-item rating matrix (users x movies).
2. Compute item-item cosine similarity from the matrix.
3. For rating prediction: find the top-N similar items the user has rated,
   then compute a weighted average of those ratings.
4. For recommendation: predict ratings for all unseen items, rank by predicted score.

Advantages
----------
- Item similarities are more stable than user similarities (items don't change behavior).
- Scales better to large user bases than user-based CF.
- Produces interpretable recommendations ("because you liked X...").

Limitations
-----------
- Cold-start problem: cannot recommend for new users/items without prior ratings.
- High memory for large item catalogues (O(I²) similarity matrix).
- Ignores latent structure in the data (cf. Matrix Factorization).
"""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, Optional, Tuple

from src.utils.logger import get_logger
from src.utils.helpers import timer

logger = get_logger(__name__)


class ItemBasedCF:
    """
    Item-Based Collaborative Filtering Recommender.

    Parameters
    ----------
    top_n_similar : int
        Number of most-similar items to consider for prediction.
    min_common_users : int
        Minimum number of users who rated both items for the similarity to be valid.
    """

    def __init__(self, top_n_similar: int = 50, min_common_users: int = 5):
        self.top_n_similar = top_n_similar
        self.min_common_users = min_common_users

        # Will be set during fit()
        self.user_item_matrix: Optional[pd.DataFrame] = None  # shape: (users, items)
        self.item_similarity: Optional[np.ndarray] = None
        self.movie_ids: Optional[np.ndarray] = None
        self.user_ids: Optional[np.ndarray] = None
        self.movie_index: Optional[Dict[int, int]] = None   # movie_id -> col index
        self.user_index: Optional[Dict[int, int]] = None    # user_id  -> row index
        self._is_fitted: bool = False

    @timer
    def fit(self, train_df: pd.DataFrame) -> "ItemBasedCF":
        """
        Build the user-item matrix and compute item-item cosine similarity.

        Parameters
        ----------
        train_df : pd.DataFrame
            Must contain columns: user_id, movie_id, rating.

        Returns
        -------
        self
        """
        logger.info("Building user-item matrix...")

        # Build dense pivot table (fill missing with 0 for sparse computation)
        pivot = train_df.pivot_table(
            index="user_id", columns="movie_id", values="rating", fill_value=0
        )

        self.user_item_matrix = pivot
        self.movie_ids = pivot.columns.values
        self.user_ids = pivot.index.values
        self.movie_index = {m: i for i, m in enumerate(self.movie_ids)}
        self.user_index = {u: i for i, u in enumerate(self.user_ids)}

        matrix_shape = pivot.shape
        logger.info(f"User-item matrix shape: {matrix_shape[0]:,} users x {matrix_shape[1]:,} movies")

        # Convert to sparse matrix for efficient similarity computation
        logger.info("Computing item-item cosine similarity...")
        sparse_matrix = csr_matrix(pivot.values)

        # Transpose: items x users, then compute cosine similarity
        item_matrix = sparse_matrix.T  # shape: (n_movies, n_users)
        self.item_similarity = cosine_similarity(item_matrix, dense_output=True)

        logger.info(f"Item similarity matrix shape: {self.item_similarity.shape}")
        self._is_fitted = True
        return self

    def _predict_single(self, user_id: int, movie_id: int) -> float:
        """
        Predict rating for a single (user, movie) pair.

        Uses weighted average of ratings the user gave to similar items.
        """
        if movie_id not in self.movie_index:
            return self.user_item_matrix.values.mean()  # global fallback

        if user_id not in self.user_index:
            return self.user_item_matrix.values.mean()

        item_idx = self.movie_index[movie_id]
        user_idx = self.user_index[user_id]

        # Similarity vector for target item
        sim_scores = self.item_similarity[item_idx]  # shape: (n_movies,)

        # User's rating vector
        user_ratings = self.user_item_matrix.values[user_idx]  # shape: (n_movies,)

        # Only consider items the user has actually rated (non-zero)
        rated_mask = user_ratings > 0
        sim_rated = sim_scores[rated_mask]
        ratings_rated = user_ratings[rated_mask]

        if len(sim_rated) == 0:
            return self.user_item_matrix.values.mean()

        # Take top-N similar items
        top_n = min(self.top_n_similar, len(sim_rated))
        top_indices = np.argsort(sim_rated)[::-1][:top_n]

        top_sims = sim_rated[top_indices]
        top_ratings = ratings_rated[top_indices]

        # Filter by minimum common user constraint (approximated by positive similarity)
        valid_mask = top_sims > 0
        if valid_mask.sum() == 0:
            return self.user_item_matrix.values.mean()

        top_sims = top_sims[valid_mask]
        top_ratings = top_ratings[valid_mask]

        # Weighted average prediction
        denom = np.sum(np.abs(top_sims))
        if denom == 0:
            return self.user_item_matrix.values.mean()

        prediction = np.dot(top_sims, top_ratings) / denom

        # Clip to valid rating range
        return float(np.clip(prediction, 1.0, 5.0))

    def predict(self, user_ids: List[int], movie_ids: List[int]) -> np.ndarray:
        """
        Predict ratings for a list of (user_id, movie_id) pairs.

        Parameters
        ----------
        user_ids : List[int]
        movie_ids : List[int]

        Returns
        -------
        np.ndarray
            Predicted ratings.
        """
        if not self._is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")

        predictions = np.array(
            [self._predict_single(u, m) for u, m in zip(user_ids, movie_ids)],
            dtype=float,
        )
        return predictions

    @timer
    def recommend(
        self,
        user_id: int,
        top_k: int = 10,
        exclude_rated: bool = True,
    ) -> List[Tuple[int, float]]:
        """
        Generate Top-K movie recommendations for a user.

        Parameters
        ----------
        user_id : int
        top_k : int
        exclude_rated : bool
            If True, exclude movies the user has already rated.

        Returns
        -------
        List[Tuple[int, float]]
            List of (movie_id, predicted_rating) sorted descending by predicted rating.
        """
        if not self._is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")

        if user_id not in self.user_index:
            logger.warning(f"User {user_id} not found in training data.")
            return []

        user_idx = self.user_index[user_id]
        user_ratings = self.user_item_matrix.values[user_idx]

        # Identify unseen movies
        if exclude_rated:
            candidate_mask = user_ratings == 0
        else:
            candidate_mask = np.ones(len(self.movie_ids), dtype=bool)

        candidate_movie_indices = np.where(candidate_mask)[0]

        if len(candidate_movie_indices) == 0:
            return []

        # Predict ratings for all candidates
        candidate_movies = self.movie_ids[candidate_movie_indices]
        predicted_ratings = [
            self._predict_single(user_id, m) for m in candidate_movies
        ]

        # Sort by predicted rating descending
        ranked = sorted(
            zip(candidate_movies, predicted_ratings),
            key=lambda x: x[1],
            reverse=True,
        )

        return ranked[:top_k]

    def recommend_batch(
        self,
        user_ids: List[int],
        top_k: int = 10,
        exclude_rated: bool = True,
    ) -> Dict[int, List[Tuple[int, float]]]:
        """
        Generate recommendations for multiple users.

        Parameters
        ----------
        user_ids : List[int]
        top_k : int
        exclude_rated : bool

        Returns
        -------
        Dict[int, List[Tuple[int, float]]]
            {user_id: [(movie_id, predicted_rating), ...]}
        """
        results = {}
        for user_id in user_ids:
            results[user_id] = self.recommend(user_id, top_k=top_k, exclude_rated=exclude_rated)
        return results

    def get_similar_movies(
        self, movie_id: int, top_k: int = 10
    ) -> List[Tuple[int, float]]:
        """
        Return the top-K most similar movies to a given movie.

        Parameters
        ----------
        movie_id : int
        top_k : int

        Returns
        -------
        List[Tuple[int, float]]
            [(similar_movie_id, similarity_score), ...]
        """
        if not self._is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")

        if movie_id not in self.movie_index:
            logger.warning(f"Movie {movie_id} not found.")
            return []

        item_idx = self.movie_index[movie_id]
        sim_scores = self.item_similarity[item_idx]

        # Exclude the movie itself
        sorted_indices = np.argsort(sim_scores)[::-1]
        results = []
        for idx in sorted_indices:
            m_id = self.movie_ids[idx]
            if m_id == movie_id:
                continue
            results.append((int(m_id), float(sim_scores[idx])))
            if len(results) >= top_k:
                break

        return results