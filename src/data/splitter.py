"""
splitter.py
-----------
Train/test splitting strategies for recommendation system evaluation.
"""

import pandas as pd
import numpy as np
from typing import Tuple

from src.utils.logger import get_logger

logger = get_logger(__name__)


def random_split(
    ratings: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Random train/test split.

    Each rating is independently assigned to train or test.

    Parameters
    ----------
    ratings : pd.DataFrame
    test_size : float
        Fraction of data for test set.
    random_state : int

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        (train_df, test_df)
    """
    rng = np.random.default_rng(random_state)
    n = len(ratings)
    test_idx = rng.choice(n, size=int(n * test_size), replace=False)
    test_mask = np.zeros(n, dtype=bool)
    test_mask[test_idx] = True

    train = ratings[~test_mask].reset_index(drop=True)
    test = ratings[test_mask].reset_index(drop=True)

    logger.info(
        f"Random split: train={len(train):,} | test={len(test):,} | "
        f"test_ratio={len(test)/n:.2%}"
    )
    return train, test


def temporal_split(
    ratings: pd.DataFrame,
    test_size: float = 0.2,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Temporal train/test split — earlier ratings train, recent ratings test.

    This simulates the real-world scenario where a model is trained on historical
    data and evaluated on future interactions.

    Parameters
    ----------
    ratings : pd.DataFrame
        Must contain a 'date' column.
    test_size : float

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        (train_df, test_df)
    """
    if "date" not in ratings.columns:
        raise ValueError("temporal_split requires a 'date' column.")

    sorted_df = ratings.sort_values("date").reset_index(drop=True)
    cutoff_idx = int(len(sorted_df) * (1 - test_size))
    cutoff_date = sorted_df.iloc[cutoff_idx]["date"]

    train = sorted_df[sorted_df["date"] < cutoff_date].reset_index(drop=True)
    test = sorted_df[sorted_df["date"] >= cutoff_date].reset_index(drop=True)

    logger.info(
        f"Temporal split: cutoff={cutoff_date.date()} | "
        f"train={len(train):,} | test={len(test):,}"
    )
    return train, test


def get_split(
    ratings: pd.DataFrame,
    config: dict,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Select and apply the configured splitting strategy.

    Parameters
    ----------
    ratings : pd.DataFrame
    config : dict

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        (train_df, test_df)
    """
    split_cfg = config.get("split", {})
    strategy = split_cfg.get("strategy", "random")
    test_size = split_cfg.get("test_size", 0.2)
    random_state = split_cfg.get("random_state", 42)

    if strategy == "temporal":
        return temporal_split(ratings, test_size=test_size)
    else:
        return random_split(ratings, test_size=test_size, random_state=random_state)


def filter_cold_start(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> pd.DataFrame:
    """
    Remove test ratings for users or items not seen in training.

    This avoids cold-start issues when evaluating collaborative filtering models.

    Parameters
    ----------
    train : pd.DataFrame
    test : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        Filtered test set.
    """
    train_users = set(train["user_id"].unique())
    train_movies = set(train["movie_id"].unique())

    before = len(test)
    test_filtered = test[
        test["user_id"].isin(train_users) & test["movie_id"].isin(train_movies)
    ].reset_index(drop=True)

    removed = before - len(test_filtered)
    if removed > 0:
        logger.info(f"Removed {removed:,} cold-start test entries.")

    return test_filtered