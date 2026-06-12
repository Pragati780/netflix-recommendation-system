"""
generate_recommendations.py
----------------------------
Load a trained model and generate Top-K recommendations for sample users.
Displays formatted recommendation outputs with movie titles.

Usage:
    python scripts/generate_recommendations.py
    python scripts/generate_recommendations.py --model svd --top_k 10 --n_users 5
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import numpy as np
import joblib

from src.utils.config_loader import load_config
from src.utils.logger import get_logger
from src.utils.helpers import print_section, build_movie_lookup
from src.data.loader import load_data, apply_sampling
from src.data.splitter import get_split, filter_cold_start
from src.models.item_cf import ItemBasedCF
from src.models.svd_model import SVDRecommender

logger = get_logger(__name__)


def display_recommendations(
    user_id: int,
    recommendations: list,
    movie_lookup: dict,
    user_history: list,
    top_k: int = 10,
):
    """Pretty-print recommendations for a user."""
    print(f"\n{'─'*60}")
    print(f"  User ID: {user_id}")
    print(f"  Previously Rated Movies (last 5 shown):")
    for mid in user_history[-5:]:
        title = movie_lookup.get(mid, f"Movie {mid}")
        print(f"    • {title}")
    print(f"\n  Top-{top_k} Recommended Movies:")
    for rank, (movie_id, score) in enumerate(recommendations[:top_k], 1):
        title = movie_lookup.get(movie_id, f"Movie {movie_id}")
        bar = "█" * int(score * 4)
        print(f"    {rank:2d}. [{score:.2f}] {bar:<20} {title}")
    print(f"{'─'*60}")


def main():
    parser = argparse.ArgumentParser(description="Generate movie recommendations")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--model", default="svd", choices=["svd", "item_cf"])
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--n_users", type=int, default=5)
    args = parser.parse_args()

    config = load_config(args.config)

    print_section("LOADING DATA")
    ratings, movies = load_data(config)
    ratings = apply_sampling(ratings, config)
    train_df, test_df = get_split(ratings, config)
    test_df = filter_cold_start(train_df, test_df)

    movie_lookup = build_movie_lookup(movies)
    all_movie_ids = ratings["movie_id"].unique().tolist()

    print_section(f"LOADING {args.model.upper()} MODEL")

    # Sample users who appear in test set
    test_users = test_df["user_id"].value_counts().head(args.n_users).index.tolist()
    user_rated_map = train_df.groupby("user_id")["movie_id"].apply(list).to_dict()

    if args.model == "item_cf":
        try:
            model = joblib.load("models/item_cf_model.pkl")
            logger.info("Loaded Item-CF model from disk.")
        except FileNotFoundError:
            logger.info("Model not found. Training Item-CF from scratch...")
            from src.models.item_cf import ItemBasedCF
            model = ItemBasedCF(
                top_n_similar=config["item_cf"]["top_n_similar"],
                min_common_users=config["item_cf"]["min_common_users"],
            )
            model.fit(train_df)

        print_section("TOP-K RECOMMENDATIONS — ITEM-BASED CF")
        for uid in test_users:
            recs = model.recommend(uid, top_k=args.top_k)
            history = user_rated_map.get(uid, [])
            display_recommendations(uid, recs, movie_lookup, history, args.top_k)

        # Similar movies example
        print_section("SIMILAR MOVIES EXAMPLE")
        sample_movie = train_df["movie_id"].value_counts().index[0]
        similar = model.get_similar_movies(sample_movie, top_k=5)
        print(f"\nMovies similar to: {movie_lookup.get(sample_movie, str(sample_movie))}")
        for mid, sim in similar:
            print(f"  [{sim:.3f}] {movie_lookup.get(mid, str(mid))}")

    else:  # SVD
        try:
            surprise_model = joblib.load("models/svd_model.pkl")
            model = SVDRecommender(
                n_factors=config["svd"]["n_factors"],
                n_epochs=config["svd"]["n_epochs"],
            )
            model.model = surprise_model
            model._train_df = train_df
            model._is_fitted = True
            logger.info("Loaded SVD model from disk.")
        except FileNotFoundError:
            logger.info("Model not found. Training SVD from scratch...")
            model = SVDRecommender(
                n_factors=config["svd"]["n_factors"],
                n_epochs=config["svd"]["n_epochs"],
                lr_all=config["svd"]["lr_all"],
                reg_all=config["svd"]["reg_all"],
                random_state=config["project"]["random_seed"],
            )
            model.fit(train_df)

        print_section("TOP-K RECOMMENDATIONS — SVD")
        for uid in test_users:
            rated = user_rated_map.get(uid, [])
            recs = model.recommend(uid, all_movie_ids, rated_movie_ids=rated, top_k=args.top_k)
            display_recommendations(uid, recs, movie_lookup, rated, args.top_k)

    print_section("DONE")


if __name__ == "__main__":
    main()