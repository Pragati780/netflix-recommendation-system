"""
svd_model.py
------------
Matrix Factorization via SVD using the Surprise library.

Algorithm Overview
------------------
SVD decomposes the user-item rating matrix R into:
    R ≈ U · Σ · Vᵀ

Where:
- U  : user latent factor matrix (n_users × n_factors)
- Σ  : diagonal matrix of singular values
- Vᵀ : item latent factor matrix transposed (n_factors × n_items)

In Surprise's implementation, biases are also learned:
    r̂_ui = μ + b_u + b_i + qᵢᵀ · pᵤ

Where:
- μ    : global mean
- b_u  : user bias
- b_i  : item bias
- qᵢ   : item latent vector
- pᵤ   : user latent vector

Advantages
----------
- Captures latent structure that CF misses.
- Handles sparsity well through regularization.
- Generally superior RMSE vs. Collaborative Filtering.

Limitations
-----------
- Less interpretable than CF.
- Cold-start problem remains.
- Hyperparameter tuning required.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional

from surprise import SVD, Dataset, Reader, accuracy
from surprise.model_selection import cross_validate, GridSearchCV, train_test_split

from src.utils.logger import get_logger
from src.utils.helpers import timer

logger = get_logger(__name__)


class SVDRecommender:
    """
    SVD-based Matrix Factorization Recommender using Surprise.

    Parameters
    ----------
    n_factors : int
        Number of latent factors.
    n_epochs : int
        Number of SGD iterations.
    lr_all : float
        Learning rate for all parameters.
    reg_all : float
        Regularization for all parameters.
    random_state : int
    """

    def __init__(
        self,
        n_factors: int = 100,
        n_epochs: int = 20,
        lr_all: float = 0.005,
        reg_all: float = 0.02,
        random_state: int = 42,
    ):
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr_all = lr_all
        self.reg_all = reg_all
        self.random_state = random_state

        self.model: Optional[SVD] = None
        self.trainset = None
        self._train_df: Optional[pd.DataFrame] = None
        self._is_fitted: bool = False

    def _df_to_surprise_dataset(self, df: pd.DataFrame) -> Dataset:
        """Convert a pandas DataFrame to a Surprise Dataset."""
        reader = Reader(rating_scale=(1, 5))
        data = Dataset.load_from_df(df[["user_id", "movie_id", "rating"]], reader)
        return data

    @timer
    def fit(self, train_df: pd.DataFrame) -> "SVDRecommender":
        """
        Train the SVD model on the training data.

        Parameters
        ----------
        train_df : pd.DataFrame
            Must contain: user_id, movie_id, rating

        Returns
        -------
        self
        """
        logger.info(
            f"Training SVD: n_factors={self.n_factors}, n_epochs={self.n_epochs}, "
            f"lr_all={self.lr_all}, reg_all={self.reg_all}"
        )

        self._train_df = train_df.copy()
        data = self._df_to_surprise_dataset(train_df)

        self.model = SVD(
            n_factors=self.n_factors,
            n_epochs=self.n_epochs,
            lr_all=self.lr_all,
            reg_all=self.reg_all,
            random_state=self.random_state,
        )

        self.trainset = data.build_full_trainset()
        self.model.fit(self.trainset)

        self._is_fitted = True
        logger.info("SVD training complete.")
        return self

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
            raise RuntimeError("Model not fitted. Call fit() first.")

        predictions = [
            self.model.predict(str(u), str(m)).est
            for u, m in zip(user_ids, movie_ids)
        ]
        return np.array(predictions, dtype=float)

    @timer
    def cross_validate(self, train_df: pd.DataFrame, cv: int = 5) -> dict:
        """
        Run k-fold cross-validation and return mean metrics.

        Parameters
        ----------
        train_df : pd.DataFrame
        cv : int

        Returns
        -------
        dict
            {'RMSE': float, 'MAE': float}
        """
        logger.info(f"Running {cv}-fold cross-validation...")
        data = self._df_to_surprise_dataset(train_df)

        model = SVD(
            n_factors=self.n_factors,
            n_epochs=self.n_epochs,
            lr_all=self.lr_all,
            reg_all=self.reg_all,
            random_state=self.random_state,
        )

        results = cross_validate(
            model, data, measures=["RMSE", "MAE"], cv=cv, verbose=False
        )

        mean_rmse = results["test_rmse"].mean()
        mean_mae = results["test_mae"].mean()

        logger.info(f"CV Results — RMSE: {mean_rmse:.4f} | MAE: {mean_mae:.4f}")
        return {"RMSE": mean_rmse, "MAE": mean_mae}

    @timer
    def tune_hyperparameters(self, train_df: pd.DataFrame, param_grid: dict, cv: int = 3) -> dict:
        """
        Grid search over hyperparameters using cross-validation.

        Parameters
        ----------
        train_df : pd.DataFrame
        param_grid : dict
            Example: {'n_factors': [50, 100], 'n_epochs': [20, 30]}
        cv : int

        Returns
        -------
        dict
            Best parameters found.
        """
        logger.info("Starting hyperparameter grid search...")
        data = self._df_to_surprise_dataset(train_df)

        gs = GridSearchCV(SVD, param_grid, measures=["rmse", "mae"], cv=cv)
        gs.fit(data)

        best_params = gs.best_params["rmse"]
        best_rmse = gs.best_score["rmse"]
        logger.info(f"Best params (RMSE={best_rmse:.4f}): {best_params}")

        # Update model parameters
        self.n_factors = best_params.get("n_factors", self.n_factors)
        self.n_epochs = best_params.get("n_epochs", self.n_epochs)
        self.lr_all = best_params.get("lr_all", self.lr_all)
        self.reg_all = best_params.get("reg_all", self.reg_all)

        return best_params

    def recommend(
        self,
        user_id: int,
        all_movie_ids: List[int],
        rated_movie_ids: Optional[List[int]] = None,
        top_k: int = 10,
    ) -> List[Tuple[int, float]]:
        """
        Generate Top-K recommendations for a user.

        Parameters
        ----------
        user_id : int
        all_movie_ids : List[int]
            Full list of candidate movie IDs.
        rated_movie_ids : List[int], optional
            Movies to exclude (already rated by the user).
        top_k : int

        Returns
        -------
        List[Tuple[int, float]]
            [(movie_id, predicted_rating), ...] sorted descending.
        """
        if not self._is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        if rated_movie_ids is not None:
            rated_set = set(rated_movie_ids)
            candidates = [m for m in all_movie_ids if m not in rated_set]
        else:
            candidates = list(all_movie_ids)

        predictions = [
            (m, self.model.predict(str(user_id), str(m)).est)
            for m in candidates
        ]

        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:top_k]

    def recommend_batch(
        self,
        user_ids: List[int],
        train_df: pd.DataFrame,
        all_movie_ids: List[int],
        top_k: int = 10,
    ) -> Dict[int, List[Tuple[int, float]]]:
        """
        Generate recommendations for multiple users.

        Parameters
        ----------
        user_ids : List[int]
        train_df : pd.DataFrame
            Used to determine rated movies per user.
        all_movie_ids : List[int]
        top_k : int

        Returns
        -------
        Dict[int, List[Tuple[int, float]]]
        """
        user_rated = train_df.groupby("user_id")["movie_id"].apply(list).to_dict()
        results = {}
        for uid in user_ids:
            rated = user_rated.get(uid, [])
            results[uid] = self.recommend(uid, all_movie_ids, rated_movie_ids=rated, top_k=top_k)
        return results