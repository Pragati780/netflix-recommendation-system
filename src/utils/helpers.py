"""
helpers.py
----------
General-purpose utility functions used across the project.
"""

import time
import functools
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any, Optional

from src.utils.logger import get_logger

logger = get_logger(__name__)


def timer(func):
    """Decorator that logs the execution time of a function."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        logger.info(f"{func.__name__} completed in {elapsed:.2f}s")
        return result
    return wrapper


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    logger.info(f"Random seed set to {seed}")


def ensure_dir(path: str) -> Path:
    """Create directory if it doesn't exist. Returns Path object."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def sparsity(n_ratings: int, n_users: int, n_items: int) -> float:
    """
    Calculate sparsity of the user-item matrix.

    Sparsity = 1 - (observed / possible)
    """
    possible = n_users * n_items
    if possible == 0:
        return 0.0
    return 1.0 - (n_ratings / possible)


def density(n_ratings: int, n_users: int, n_items: int) -> float:
    """Calculate density of the user-item matrix."""
    return 1.0 - sparsity(n_ratings, n_users, n_items)


def get_movie_title(movie_id: int, movies_df: pd.DataFrame) -> str:
    """Return movie title given movie_id. Returns 'Unknown' if not found."""
    row = movies_df[movies_df["movie_id"] == movie_id]
    if row.empty:
        return "Unknown"
    return row.iloc[0]["title"]


def build_movie_lookup(movies_df: pd.DataFrame) -> Dict[int, str]:
    """Build a dictionary mapping movie_id -> title."""
    return dict(zip(movies_df["movie_id"], movies_df["title"]))


def sample_users(
    ratings_df: pd.DataFrame,
    n_users: int,
    min_ratings: int = 20,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Sample a subset of users with at least min_ratings each.

    Parameters
    ----------
    ratings_df : pd.DataFrame
    n_users : int
        Number of users to sample.
    min_ratings : int
        Minimum number of ratings per user.
    random_state : int

    Returns
    -------
    pd.DataFrame
        Filtered ratings for sampled users.
    """
    user_counts = ratings_df["user_id"].value_counts()
    eligible = user_counts[user_counts >= min_ratings].index.tolist()

    if len(eligible) < n_users:
        logger.warning(
            f"Only {len(eligible)} users meet min_ratings={min_ratings}. "
            f"Requested {n_users}."
        )
        sampled = eligible
    else:
        rng = np.random.default_rng(random_state)
        sampled = rng.choice(eligible, size=n_users, replace=False).tolist()

    return ratings_df[ratings_df["user_id"].isin(sampled)].reset_index(drop=True)


def print_section(title: str, width: int = 60):
    """Print a formatted section header to stdout."""
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)