"""
evaluator.py
------------
Orchestrates the full evaluation pipeline for a given model.

Responsibilities:
- Generate predictions on the test set
- Generate Top-K recommendations for test users
- Compute all metrics
- Return a structured results dictionary
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any

from src.evaluation.metrics import (
    evaluate_all,
    build_ground_truth,
    extract_ranked_recommendations,
)
from src.utils.logger import get_logger
from src.utils.helpers import timer

logger = get_logger(__name__)


class ModelEvaluator:
    """
    Unified evaluation pipeline for any recommendation model.

    Supports:
    - ItemBasedCF
    - SVDRecommender
    """

    def __init__(self, config: dict):
        self.config = config
        eval_cfg = config.get("evaluation", {})
        self.relevance_threshold = eval_cfg.get("relevance_threshold", 3.5)
        self.top_k = eval_cfg.get("top_k", 10)

    @timer
    def evaluate_item_cf(
        self,
        model,
        test_df: pd.DataFrame,
        train_df: pd.DataFrame,
    ) -> Dict[str, Any]:
        """
        Evaluate ItemBasedCF model.

        Parameters
        ----------
        model : ItemBasedCF
        test_df : pd.DataFrame
        train_df : pd.DataFrame

        Returns
        -------
        dict
        """
        logger.info("Evaluating Item-Based CF...")

        # Rating predictions
        y_true = test_df["rating"].values
        y_pred = model.predict(
            test_df["user_id"].tolist(),
            test_df["movie_id"].tolist(),
        )

        # Recommendations for test users
        test_users = test_df["user_id"].unique().tolist()
        logger.info(f"Generating Top-{self.top_k} recommendations for {len(test_users):,} users...")

        raw_recs = model.recommend_batch(test_users, top_k=self.top_k)
        ranked_recs = extract_ranked_recommendations(raw_recs)

        # Ground truth
        ground_truth = build_ground_truth(test_df, self.relevance_threshold)

        # Metrics
        results = evaluate_all(y_true, y_pred, ranked_recs, ground_truth, self.top_k)
        results["model"] = "Item-Based CF"
        results["raw_recommendations"] = raw_recs

        return results

    @timer
    def evaluate_svd(
        self,
        model,
        test_df: pd.DataFrame,
        train_df: pd.DataFrame,
        all_movie_ids: List[int],
    ) -> Dict[str, Any]:
        """
        Evaluate SVDRecommender model.

        Parameters
        ----------
        model : SVDRecommender
        test_df : pd.DataFrame
        train_df : pd.DataFrame
        all_movie_ids : List[int]

        Returns
        -------
        dict
        """
        logger.info("Evaluating SVD Model...")

        # Rating predictions
        y_true = test_df["rating"].values
        y_pred = model.predict(
            test_df["user_id"].tolist(),
            test_df["movie_id"].tolist(),
        )

        # Recommendations for test users
        test_users = test_df["user_id"].unique().tolist()
        logger.info(f"Generating Top-{self.top_k} recommendations for {len(test_users):,} users...")

        raw_recs = model.recommend_batch(
            test_users,
            train_df=train_df,
            all_movie_ids=all_movie_ids,
            top_k=self.top_k,
        )
        ranked_recs = extract_ranked_recommendations(raw_recs)

        # Ground truth
        ground_truth = build_ground_truth(test_df, self.relevance_threshold)

        # Metrics
        results = evaluate_all(y_true, y_pred, ranked_recs, ground_truth, self.top_k)
        results["model"] = "SVD"
        results["raw_recommendations"] = raw_recs

        return results

    def compare_models(
        self,
        results_list: List[Dict[str, Any]],
    ) -> pd.DataFrame:
        """
        Compare multiple model evaluation results into a DataFrame.

        Parameters
        ----------
        results_list : List[dict]

        Returns
        -------
        pd.DataFrame
        """
        metric_keys = ["RMSE", "MAE", f"MAP@{self.top_k}",
                       f"Precision@{self.top_k}", f"Recall@{self.top_k}",
                       f"NDCG@{self.top_k}", f"HitRate@{self.top_k}"]

        rows = []
        for r in results_list:
            row = {"Model": r.get("model", "Unknown")}
            for key in metric_keys:
                row[key] = round(r.get(key, float("nan")), 4)
            rows.append(row)

        df = pd.DataFrame(rows).set_index("Model")
        return df