"""
eda_plots.py
------------
All Exploratory Data Analysis visualizations.

Each function saves a figure to the reports/figures/ directory
and also returns the matplotlib Figure object.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path
from typing import Optional

from src.utils.logger import get_logger
from src.utils.helpers import ensure_dir

logger = get_logger(__name__)

# ── Global style ──────────────────────────────────────────────
PALETTE = "viridis"
STYLE   = "seaborn-v0_8-whitegrid"
DPI     = 150


def _save(fig: plt.Figure, path: str, dpi: int = DPI):
    ensure_dir(str(Path(path).parent))
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    logger.info(f"Saved figure: {path}")


# =============================================================
# 1. Rating Distribution
# =============================================================
def plot_rating_distribution(
    ratings: pd.DataFrame,
    output_path: str,
) -> plt.Figure:
    """Bar chart of rating value frequencies (1–5 stars)."""
    with plt.style.context(STYLE):
        fig, ax = plt.subplots(figsize=(8, 5))

        counts = ratings["rating"].value_counts().sort_index()
        bars = ax.bar(
            counts.index.astype(str),
            counts.values,
            color=sns.color_palette(PALETTE, len(counts)),
            edgecolor="white",
            linewidth=0.5,
        )

        for bar, val in zip(bars, counts.values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + counts.max() * 0.01,
                f"{val:,}\n({val/len(ratings)*100:.1f}%)",
                ha="center", va="bottom", fontsize=9,
            )

        ax.set_title("Rating Distribution (1–5 Stars)", fontsize=14, fontweight="bold")
        ax.set_xlabel("Rating", fontsize=12)
        ax.set_ylabel("Number of Ratings", fontsize=12)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
        ax.set_ylim(0, counts.max() * 1.18)
        plt.tight_layout()

    _save(fig, output_path)
    return fig


# =============================================================
# 2. Ratings per User Distribution
# =============================================================
def plot_user_activity(
    ratings: pd.DataFrame,
    output_path: str,
    bins: int = 50,
) -> plt.Figure:
    """Log-scale histogram of ratings per user."""
    with plt.style.context(STYLE):
        user_counts = ratings.groupby("user_id").size()

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Left: raw histogram
        axes[0].hist(user_counts, bins=bins, color="#4C72B0", edgecolor="white", linewidth=0.3)
        axes[0].set_title("Ratings per User", fontsize=13, fontweight="bold")
        axes[0].set_xlabel("Number of Ratings", fontsize=11)
        axes[0].set_ylabel("Number of Users", fontsize=11)
        axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))

        # Right: log-log scale to show long tail
        axes[1].hist(user_counts, bins=bins, color="#DD8452", edgecolor="white", linewidth=0.3,
                     log=True)
        axes[1].set_xscale("log")
        axes[1].set_title("Ratings per User (Log-Log Scale)", fontsize=13, fontweight="bold")
        axes[1].set_xlabel("Number of Ratings (log)", fontsize=11)
        axes[1].set_ylabel("Number of Users (log)", fontsize=11)

        fig.suptitle(
            f"User Activity — median={user_counts.median():.0f}, "
            f"mean={user_counts.mean():.0f}, max={user_counts.max():,}",
            fontsize=11, y=1.01,
        )
        plt.tight_layout()

    _save(fig, output_path)
    return fig


# =============================================================
# 3. Movie Popularity Distribution
# =============================================================
def plot_movie_popularity(
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    output_path: str,
    top_n: int = 20,
) -> plt.Figure:
    """Bar chart of top-N most-rated movies + long-tail distribution."""
    with plt.style.context(STYLE):
        movie_counts = ratings.groupby("movie_id").size().reset_index(name="count")
        movie_counts = movie_counts.merge(movies[["movie_id", "title"]], on="movie_id", how="left")
        movie_counts = movie_counts.sort_values("count", ascending=False)

        top = movie_counts.head(top_n)

        fig, axes = plt.subplots(1, 2, figsize=(18, 6))

        # Top-N bar chart
        colors = sns.color_palette(PALETTE, top_n)
        axes[0].barh(
            top["title"].str[:35].tolist()[::-1],
            top["count"].tolist()[::-1],
            color=colors[::-1],
        )
        axes[0].set_title(f"Top {top_n} Most-Rated Movies", fontsize=13, fontweight="bold")
        axes[0].set_xlabel("Number of Ratings", fontsize=11)
        axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))

        # Long-tail distribution
        axes[1].plot(
            range(1, len(movie_counts) + 1),
            movie_counts["count"].values,
            color="#2196F3", linewidth=1.2,
        )
        axes[1].fill_between(
            range(1, len(movie_counts) + 1),
            movie_counts["count"].values,
            alpha=0.2, color="#2196F3",
        )
        axes[1].set_xscale("log")
        axes[1].set_yscale("log")
        axes[1].set_title("Movie Popularity Long-Tail (Log-Log)", fontsize=13, fontweight="bold")
        axes[1].set_xlabel("Movie Rank (log)", fontsize=11)
        axes[1].set_ylabel("Number of Ratings (log)", fontsize=11)

        plt.tight_layout()

    _save(fig, output_path)
    return fig


# =============================================================
# 4. Temporal Trend
# =============================================================
def plot_temporal_trend(
    ratings: pd.DataFrame,
    output_path: str,
) -> plt.Figure:
    """Monthly rating volume and average rating over time."""
    with plt.style.context(STYLE):
        df = ratings.copy()
        df["month"] = df["date"].dt.to_period("M")
        monthly = df.groupby("month").agg(
            count=("rating", "count"),
            avg_rating=("rating", "mean"),
        ).reset_index()
        monthly["month_dt"] = monthly["month"].dt.to_timestamp()

        fig, ax1 = plt.subplots(figsize=(13, 5))
        ax2 = ax1.twinx()

        ax1.bar(monthly["month_dt"], monthly["count"], width=20,
                color="#4C72B0", alpha=0.7, label="Rating Volume")
        ax2.plot(monthly["month_dt"], monthly["avg_rating"],
                 color="#DD8452", linewidth=2, label="Avg Rating", marker="o", markersize=3)

        ax1.set_title("Monthly Rating Volume & Average Rating Over Time",
                      fontsize=13, fontweight="bold")
        ax1.set_xlabel("Month", fontsize=11)
        ax1.set_ylabel("Number of Ratings", fontsize=11, color="#4C72B0")
        ax2.set_ylabel("Average Rating", fontsize=11, color="#DD8452")
        ax2.set_ylim(1, 5)

        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=10)

        plt.tight_layout()

    _save(fig, output_path)
    return fig


# =============================================================
# 5. Sparsity Heatmap (sample)
# =============================================================
def plot_sparsity_sample(
    ratings: pd.DataFrame,
    output_path: str,
    n_users: int = 100,
    n_movies: int = 100,
    seed: int = 42,
) -> plt.Figure:
    """
    Heatmap of a random subsample of the user-item matrix to visualize sparsity.
    """
    with plt.style.context(STYLE):
        rng = np.random.default_rng(seed)

        top_users = (
            ratings["user_id"].value_counts().head(n_users).index.tolist()
        )
        top_movies = (
            ratings["movie_id"].value_counts().head(n_movies).index.tolist()
        )

        sub = ratings[
            ratings["user_id"].isin(top_users) & ratings["movie_id"].isin(top_movies)
        ]
        pivot = sub.pivot_table(
            index="user_id", columns="movie_id", values="rating", fill_value=0
        )
        pivot = pivot.reindex(index=top_users[:n_users], columns=top_movies[:n_movies], fill_value=0)

        fig, ax = plt.subplots(figsize=(12, 8))
        binary = (pivot.values > 0).astype(float)
        ax.imshow(binary, aspect="auto", cmap="Blues", interpolation="nearest")

        sparsity_val = 1 - (binary.sum() / binary.size)
        ax.set_title(
            f"User-Item Matrix Sparsity Visualization\n"
            f"Sample: {n_users} users × {n_movies} movies | "
            f"Sparsity = {sparsity_val:.1%}",
            fontsize=12, fontweight="bold",
        )
        ax.set_xlabel("Movies (ranked by popularity)", fontsize=11)
        ax.set_ylabel("Users (ranked by activity)", fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])

        plt.tight_layout()

    _save(fig, output_path)
    return fig


# =============================================================
# 6. Average Rating per Movie (top/bottom)
# =============================================================
def plot_avg_rating_distribution(
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    output_path: str,
) -> plt.Figure:
    """Distribution of average ratings across movies."""
    with plt.style.context(STYLE):
        movie_stats = (
            ratings.groupby("movie_id")["rating"]
            .agg(["mean", "count"])
            .reset_index()
        )
        movie_stats.columns = ["movie_id", "avg_rating", "n_ratings"]

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Distribution of avg ratings
        axes[0].hist(
            movie_stats["avg_rating"], bins=40,
            color="#4CAF50", edgecolor="white", linewidth=0.3,
        )
        axes[0].axvline(3.5, color="red", linestyle="--", linewidth=1.5, label="Relevance threshold (3.5)")
        axes[0].set_title("Distribution of Average Movie Ratings", fontsize=13, fontweight="bold")
        axes[0].set_xlabel("Average Rating", fontsize=11)
        axes[0].set_ylabel("Number of Movies", fontsize=11)
        axes[0].legend(fontsize=10)

        # Avg rating vs number of ratings scatter
        axes[1].scatter(
            movie_stats["n_ratings"],
            movie_stats["avg_rating"],
            alpha=0.3, s=10, color="#9C27B0",
        )
        axes[1].set_xscale("log")
        axes[1].axhline(3.5, color="red", linestyle="--", linewidth=1.2, alpha=0.7)
        axes[1].set_title("Avg Rating vs. Number of Ratings", fontsize=13, fontweight="bold")
        axes[1].set_xlabel("Number of Ratings (log)", fontsize=11)
        axes[1].set_ylabel("Average Rating", fontsize=11)
        axes[1].set_ylim(1, 5)

        plt.tight_layout()

    _save(fig, output_path)
    return fig


# =============================================================
# 7. Model Comparison Bar Chart
# =============================================================
def plot_model_comparison(
    comparison_df: pd.DataFrame,
    output_path: str,
) -> plt.Figure:
    """Grouped bar chart comparing models across metrics."""
    with plt.style.context(STYLE):
        metrics = comparison_df.columns.tolist()
        models = comparison_df.index.tolist()
        n_metrics = len(metrics)
        n_models = len(models)

        x = np.arange(n_metrics)
        width = 0.35
        colors = sns.color_palette(PALETTE, n_models)

        fig, ax = plt.subplots(figsize=(14, 6))

        for i, (model, color) in enumerate(zip(models, colors)):
            offset = (i - n_models / 2 + 0.5) * width
            values = comparison_df.loc[model].values.tolist()
            bars = ax.bar(x + offset, values, width=width, label=model,
                          color=color, edgecolor="white")
            for bar, val in zip(bars, values):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.003,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8,
                )

        ax.set_xticks(x)
        ax.set_xticklabels(metrics, rotation=20, ha="right", fontsize=10)
        ax.set_ylabel("Metric Value", fontsize=12)
        ax.set_title("Model Comparison — All Metrics", fontsize=14, fontweight="bold")
        ax.legend(fontsize=11)
        ax.set_ylim(0, comparison_df.values.max() * 1.25)
        plt.tight_layout()

    _save(fig, output_path)
    return fig