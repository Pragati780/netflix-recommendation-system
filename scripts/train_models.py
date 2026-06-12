"""
train_models.py
---------------
Trains Item-Based CF and SVD models, evaluates them, compares results,
and saves all outputs to disk.

Usage:
    python scripts/train_models.py
    python scripts/train_models.py --config configs/config.yaml --tune
"""

import sys
import argparse
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import numpy as np
import joblib

from src.utils.config_loader import load_config
from src.utils.logger import get_logger
from src.utils.helpers import print_section, ensure_dir, set_seed
from src.data.loader import load_data, apply_sampling
from src.data.splitter import get_split, filter_cold_start
from src.models.item_cf import ItemBasedCF
from src.models.svd_model import SVDRecommender
from src.evaluation.evaluator import ModelEvaluator
from src.visualization.eda_plots import plot_model_comparison

logger = get_logger(__name__, log_file="logs/training.log")


def train_item_cf(train_df: pd.DataFrame, config: dict) -> ItemBasedCF:
    cf_cfg = config["item_cf"]
    model = ItemBasedCF(
        top_n_similar=cf_cfg["top_n_similar"],
        min_common_users=cf_cfg["min_common_users"],
    )
    model.fit(train_df)
    return model


def train_svd(
    train_df: pd.DataFrame,
    config: dict,
    tune: bool = False,
) -> SVDRecommender:
    svd_cfg = config["svd"]
    model = SVDRecommender(
        n_factors=svd_cfg["n_factors"],
        n_epochs=svd_cfg["n_epochs"],
        lr_all=svd_cfg["lr_all"],
        reg_all=svd_cfg["reg_all"],
        random_state=config["project"]["random_seed"],
    )

    if tune:
        print_section("SVD Hyperparameter Tuning")
        param_grid = config["svd_tuning"]["param_grid"]
        cv_folds = config["svd_tuning"]["cv_folds"]
        best_params = model.tune_hyperparameters(train_df, param_grid, cv=cv_folds)
        logger.info(f"Best SVD params: {best_params}")

    # Cross-validate
    cv_results = model.cross_validate(train_df, cv=config["svd"]["cv_folds"])
    logger.info(f"SVD Cross-Validation — RMSE: {cv_results['RMSE']:.4f} | MAE: {cv_results['MAE']:.4f}")

    # Final fit on full training data
    model.fit(train_df)
    return model


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate recommendation models")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--tune", action="store_true", help="Run SVD hyperparameter tuning")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config["project"]["random_seed"])

    ensure_dir("logs")
    ensure_dir("models")
    ensure_dir(config["visualization"]["figure_dir"])

    # ── Load & Prepare Data ───────────────────────────────────
    print_section("1. LOADING DATA")
    ratings, movies = load_data(config)
    ratings = apply_sampling(ratings, config)

    print_section("2. TRAIN / TEST SPLIT")
    train_df, test_df = get_split(ratings, config)
    test_df = filter_cold_start(train_df, test_df)

    all_movie_ids = ratings["movie_id"].unique().tolist()

    print(f"Train size: {len(train_df):,} | Test size: {len(test_df):,}")
    print(f"Test users: {test_df['user_id'].nunique():,}")

    evaluator = ModelEvaluator(config)

    # ── Item-Based CF ─────────────────────────────────────────
    print_section("3. ITEM-BASED COLLABORATIVE FILTERING")
    cf_model = train_item_cf(train_df, config)

    print_section("4. EVALUATING ITEM-BASED CF")
    cf_results = evaluator.evaluate_item_cf(cf_model, test_df, train_df)

    # ── SVD ───────────────────────────────────────────────────
    print_section("5. SVD MATRIX FACTORIZATION")
    svd_model = train_svd(train_df, config, tune=args.tune)

    print_section("6. EVALUATING SVD")
    svd_results = evaluator.evaluate_svd(svd_model, test_df, train_df, all_movie_ids)

    # ── Model Comparison ──────────────────────────────────────
    print_section("7. MODEL COMPARISON")
    comparison_df = evaluator.compare_models([cf_results, svd_results])
    print("\n" + comparison_df.to_string())

    fig_dir = config["visualization"]["figure_dir"]
    plot_model_comparison(
        comparison_df.drop(columns=["RMSE", "MAE"], errors="ignore"),
        output_path=f"{fig_dir}/model_comparison_ranking.png",
    )
    plot_model_comparison(
        comparison_df[["RMSE", "MAE"]],
        output_path=f"{fig_dir}/model_comparison_rmse.png",
    )

    # ── Save Models ───────────────────────────────────────────
    print_section("8. SAVING MODELS")
    joblib.dump(cf_model, "models/item_cf_model.pkl")
    joblib.dump(svd_model.model, "models/svd_model.pkl")
    comparison_df.to_csv("reports/model_comparison.csv")

    # Save results (without raw recommendations — too large)
    clean_cf = {k: v for k, v in cf_results.items() if k != "raw_recommendations"}
    clean_svd = {k: v for k, v in svd_results.items() if k != "raw_recommendations"}
    with open("reports/evaluation_results.json", "w") as f:
        json.dump({"item_cf": clean_cf, "svd": clean_svd}, f, indent=2)

    print_section("TRAINING COMPLETE")
    print("Saved models to: models/")
    print("Saved results to: reports/")


if __name__ == "__main__":
    main()