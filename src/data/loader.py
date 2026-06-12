"""
loader.py
---------
Handles loading, validation, and preprocessing of the Netflix Prize processed datasets.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional

from src.utils.logger import get_logger
from src.utils.helpers import sparsity, sample_users

logger = get_logger(__name__)


def load_ratings(filepath: str) -> pd.DataFrame:
    """
    Load ratings.csv and perform basic validation.

    Expected columns: user_id, movie_id, rating, date

    Parameters
    ----------
    filepath : str
        Path to ratings.csv

    Returns
    -------
    pd.DataFrame
    """
    logger.info(f"Loading ratings from: {filepath}")
    df = pd.read_csv(filepath)

    required_cols = {"user_id", "movie_id", "rating", "date"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"ratings.csv missing columns: {missing}")

    df["user_id"] = df["user_id"].astype(int)
    df["movie_id"] = df["movie_id"].astype(int)
    df["rating"] = df["rating"].astype(float)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # Drop rows with null ratings
    before = len(df)
    df = df.dropna(subset=["rating"])
    if len(df) < before:
        logger.warning(f"Dropped {before - len(df)} rows with null ratings.")

    logger.info(
        f"Ratings loaded: {len(df):,} rows | "
        f"{df['user_id'].nunique():,} users | "
        f"{df['movie_id'].nunique():,} movies"
    )
    return df


def load_movies(filepath: str) -> pd.DataFrame:
    """
    Load movies.csv and perform basic validation.

    Expected columns: movie_id, year, title

    Parameters
    ----------
    filepath : str
        Path to movies.csv

    Returns
    -------
    pd.DataFrame
    """
    logger.info(f"Loading movies from: {filepath}")
    df = pd.read_csv(filepath)

    required_cols = {"movie_id", "year", "title"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"movies.csv missing columns: {missing}")

    df["movie_id"] = df["movie_id"].astype(int)
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["title"] = df["title"].astype(str).str.strip()

    logger.info(f"Movies loaded: {len(df):,} movies")
    return df


def load_data(config: dict) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load both ratings and movies using paths from config.

    Parameters
    ----------
    config : dict

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        (ratings_df, movies_df)
    """
    root = Path(__file__).resolve().parents[2]
    ratings_path = root / config["data"]["ratings_file"]
    movies_path = root / config["data"]["movies_file"]

    ratings = load_ratings(str(ratings_path))
    movies = load_movies(str(movies_path))
    return ratings, movies


def apply_sampling(ratings: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Apply sampling configuration to reduce dataset size for development.

    Parameters
    ----------
    ratings : pd.DataFrame
    config : dict

    Returns
    -------
    pd.DataFrame
    """
    sampling_cfg = config.get("sampling", {})

    if not sampling_cfg.get("use_sample", False):
        logger.info("Sampling disabled. Using full dataset.")
        return ratings

    n_users = sampling_cfg.get("sample_users", 10000)
    min_ratings = sampling_cfg.get("min_ratings_per_user", 20)
    min_movie_ratings = sampling_cfg.get("min_ratings_per_movie", 50)
    seed = sampling_cfg.get("random_seed", 42)

    logger.info(f"Sampling {n_users:,} users with >= {min_ratings} ratings each...")
    sampled = sample_users(ratings, n_users=n_users, min_ratings=min_ratings, random_state=seed)

    # Filter low-frequency movies
    movie_counts = sampled["movie_id"].value_counts()
    valid_movies = movie_counts[movie_counts >= min_movie_ratings].index
    sampled = sampled[sampled["movie_id"].isin(valid_movies)].reset_index(drop=True)

    logger.info(
        f"After sampling: {len(sampled):,} ratings | "
        f"{sampled['user_id'].nunique():,} users | "
        f"{sampled['movie_id'].nunique():,} movies"
    )
    return sampled


def compute_sparsity_stats(ratings: pd.DataFrame) -> dict:
    """
    Compute and return sparsity statistics for the dataset.

    Parameters
    ----------
    ratings : pd.DataFrame

    Returns
    -------
    dict
    """
    n_users = ratings["user_id"].nunique()
    n_movies = ratings["movie_id"].nunique()
    n_ratings = len(ratings)
    spar = sparsity(n_ratings, n_users, n_movies)

    stats = {
        "n_ratings": n_ratings,
        "n_users": n_users,
        "n_movies": n_movies,
        "possible_interactions": n_users * n_movies,
        "sparsity": spar,
        "density": 1 - spar,
        "avg_ratings_per_user": n_ratings / n_users,
        "avg_ratings_per_movie": n_ratings / n_movies,
    }

    logger.info(
        f"Sparsity: {spar:.4%} | "
        f"Avg ratings/user: {stats['avg_ratings_per_user']:.1f} | "
        f"Avg ratings/movie: {stats['avg_ratings_per_movie']:.1f}"
    )
    return stats