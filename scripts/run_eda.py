"""
run_eda.py
----------
Standalone script to run the complete Exploratory Data Analysis pipeline.

Usage:
    python scripts/run_eda.py
    python scripts/run_eda.py --config configs/config.yaml
"""

import sys
import argparse
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import numpy as np

from src.utils.config_loader import load_config
from src.utils.logger import get_logger
from src.utils.helpers import print_section, ensure_dir
from src.data.loader import load_data, apply_sampling, compute_sparsity_stats
from src.visualization.eda_plots import (
    plot_rating_distribution,
    plot_user_activity,
    plot_movie_popularity,
    plot_temporal_trend,
    plot_sparsity_sample,
    plot_avg_rating_distribution,
)

logger = get_logger(__name__, log_file="logs/eda.log")


def run_eda(config: dict):
    fig_dir = config["visualization"]["figure_dir"]
    ensure_dir(fig_dir)
    ensure_dir("logs")

    # ── Load Data ─────────────────────────────────────────────
    print_section("1. LOADING DATA")
    ratings, movies = load_data(config)
    ratings = apply_sampling(ratings, config)

    # ── Basic Stats ───────────────────────────────────────────
    print_section("2. DATASET OVERVIEW")
    stats = compute_sparsity_stats(ratings)

    print(f"\n{'Metric':<35} {'Value':>15}")
    print("-" * 52)
    print(f"{'Total Ratings':<35} {stats['n_ratings']:>15,}")
    print(f"{'Unique Users':<35} {stats['n_users']:>15,}")
    print(f"{'Unique Movies':<35} {stats['n_movies']:>15,}")
    print(f"{'Possible Interactions':<35} {stats['possible_interactions']:>15,}")
    print(f"{'Sparsity':<35} {stats['sparsity']:>14.4%}")
    print(f"{'Density':<35} {stats['density']:>14.6%}")
    print(f"{'Avg Ratings per User':<35} {stats['avg_ratings_per_user']:>15.1f}")
    print(f"{'Avg Ratings per Movie':<35} {stats['avg_ratings_per_movie']:>15.1f}")

    # ── Rating Stats ──────────────────────────────────────────
    print_section("3. RATING STATISTICS")
    desc = ratings["rating"].describe()
    print(desc.to_string())

    pct_relevant = (ratings["rating"] >= 3.5).mean()
    print(f"\nRatings >= 3.5 (relevant): {pct_relevant:.2%}")
    print(f"Ratings < 3.5 (irrelevant): {1 - pct_relevant:.2%}")

    # ── User Activity ─────────────────────────────────────────
    print_section("4. USER ACTIVITY")
    user_counts = ratings.groupby("user_id").size()
    print(f"Min ratings per user:    {user_counts.min()}")
    print(f"Median ratings per user: {user_counts.median():.0f}")
    print(f"Mean ratings per user:   {user_counts.mean():.1f}")
    print(f"Max ratings per user:    {user_counts.max():,}")

    top_decile = user_counts.quantile(0.9)
    pct_top = (user_counts >= top_decile).mean()
    share_top = ratings[ratings["user_id"].isin(
        user_counts[user_counts >= top_decile].index
    )].shape[0] / len(ratings)
    print(f"\nTop 10% of users (>={top_decile:.0f} ratings) "
          f"account for {share_top:.1%} of all ratings.")

    # ── Movie Popularity ──────────────────────────────────────
    print_section("5. MOVIE POPULARITY")
    movie_counts = ratings.groupby("movie_id").size()
    print(f"Min ratings per movie:    {movie_counts.min()}")
    print(f"Median ratings per movie: {movie_counts.median():.0f}")
    print(f"Mean ratings per movie:   {movie_counts.mean():.1f}")
    print(f"Max ratings per movie:    {movie_counts.max():,}")

    # Long-tail analysis
    top_1pct = int(len(movie_counts) * 0.01)
    top_movies = movie_counts.nlargest(top_1pct)
    share = top_movies.sum() / movie_counts.sum()
    print(f"\nTop 1% of movies ({top_1pct} movies) account for {share:.1%} of all ratings.")

    # ── Temporal Analysis ─────────────────────────────────────
    if ratings["date"].notna().any():
        print_section("6. TEMPORAL ANALYSIS")
        print(f"Earliest rating date: {ratings['date'].min().date()}")
        print(f"Latest rating date:   {ratings['date'].max().date()}")
        print(f"Date range:           {(ratings['date'].max() - ratings['date'].min()).days} days")
    
    # ── Movie Metadata ────────────────────────────────────────
    print_section("7. MOVIE METADATA")
    print(f"Movies with year info: {movies['year'].notna().sum():,} / {len(movies):,}")
    if movies["year"].notna().any():
        print(f"Earliest movie year: {int(movies['year'].min())}")
        print(f"Latest movie year:   {int(movies['year'].max())}")

    # ── Plots ─────────────────────────────────────────────────
    print_section("8. GENERATING VISUALIZATIONS")

    plot_rating_distribution(ratings, f"{fig_dir}/rating_distribution.png")
    plot_user_activity(ratings, f"{fig_dir}/user_activity.png")
    plot_movie_popularity(ratings, movies, f"{fig_dir}/movie_popularity.png")
    plot_sparsity_sample(ratings, f"{fig_dir}/sparsity_heatmap.png")
    plot_avg_rating_distribution(ratings, movies, f"{fig_dir}/avg_rating_distribution.png")

    if ratings["date"].notna().any():
        plot_temporal_trend(ratings, f"{fig_dir}/temporal_trend.png")

    print_section("EDA COMPLETE")
    print(f"All figures saved to: {fig_dir}/")


def main():
    parser = argparse.ArgumentParser(description="Run EDA pipeline")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config file")
    args = parser.parse_args()

    config = load_config(args.config)
    run_eda(config)


if __name__ == "__main__":
    main()