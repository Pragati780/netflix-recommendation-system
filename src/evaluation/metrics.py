"""
metrics.py
----------
Evaluation metrics for the recommendation system.

Implements:
- RMSE  : Rating prediction accuracy
- MAE   : Rating prediction accuracy (supplementary)
- MAP@K : Mean Average Precision at K (ranking quality)
- Precision@K
- Recall@K
- NDCG@K
- Hit Rate@K
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional

from src.utils.logger import get_logger

logger = get_logger(__name__)


# =============================================================
# Rating Prediction Metrics
# =============================================================

def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Root Mean Squared Error.

    RMSE = sqrt(mean((y_true - y_pred)²))

    Lower is better.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Mean Absolute Error.

    MAE = mean(|y_true - y_pred|)

    Lower is better.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


# =============================================================
# Ranking Metrics
# =============================================================

def _average_precision_at_k(
    recommended: List[int],
    relevant: set,
    k: int,
) -> float:
    """
    Compute Average Precision@K for a single user.

    AP@K = (1/|relevant|) * Σ [P@i * rel(i)]  for i = 1..K

    Parameters
    ----------
    recommended : List[int]
        Ordered list of recommended item IDs (top-K).
    relevant : set
        Set of item IDs the user found relevant.
    k : int

    Returns
    -------
    float
    """
    if not relevant:
        return 0.0

    hits = 0
    sum_precision = 0.0
    for i, item in enumerate(recommended[:k], start=1):
        if item in relevant:
            hits += 1
            sum_precision += hits / i

    return sum_precision / min(len(relevant), k)


def map_at_k(
    recommendations: Dict[int, List[int]],
    ground_truth: Dict[int, set],
    k: int = 10,
) -> float:
    """
    Mean Average Precision @ K.

    MAP@K = mean(AP@K) over all users who have at least one relevant item.

    Parameters
    ----------
    recommendations : Dict[int, List[int]]
        {user_id: [recommended_movie_id, ...]} — ordered by predicted score.
    ground_truth : Dict[int, set]
        {user_id: {relevant_movie_id, ...}}
    k : int

    Returns
    -------
    float
    """
    ap_scores = []
    for user_id, rec_items in recommendations.items():
        relevant = ground_truth.get(user_id, set())
        if not relevant:
            continue
        ap = _average_precision_at_k(rec_items, relevant, k)
        ap_scores.append(ap)

    if not ap_scores:
        return 0.0
    return float(np.mean(ap_scores))


def precision_at_k(
    recommendations: Dict[int, List[int]],
    ground_truth: Dict[int, set],
    k: int = 10,
) -> float:
    """
    Mean Precision @ K across all users.

    Precision@K = |relevant ∩ recommended@K| / K

    Parameters
    ----------
    recommendations : Dict[int, List[int]]
    ground_truth : Dict[int, set]
    k : int

    Returns
    -------
    float
    """
    scores = []
    for user_id, rec_items in recommendations.items():
        relevant = ground_truth.get(user_id, set())
        if not relevant:
            continue
        top_k = rec_items[:k]
        hits = len(set(top_k) & relevant)
        scores.append(hits / k)

    return float(np.mean(scores)) if scores else 0.0


def recall_at_k(
    recommendations: Dict[int, List[int]],
    ground_truth: Dict[int, set],
    k: int = 10,
) -> float:
    """
    Mean Recall @ K across all users.

    Recall@K = |relevant ∩ recommended@K| / |relevant|

    Parameters
    ----------
    recommendations : Dict[int, List[int]]
    ground_truth : Dict[int, set]
    k : int

    Returns
    -------
    float
    """
    scores = []
    for user_id, rec_items in recommendations.items():
        relevant = ground_truth.get(user_id, set())
        if not relevant:
            continue
        top_k = rec_items[:k]
        hits = len(set(top_k) & relevant)
        scores.append(hits / len(relevant))

    return float(np.mean(scores)) if scores else 0.0


def ndcg_at_k(
    recommendations: Dict[int, List[int]],
    ground_truth: Dict[int, set],
    k: int = 10,
) -> float:
    """
    Normalized Discounted Cumulative Gain @ K.

    NDCG@K = DCG@K / IDCG@K

    Parameters
    ----------
    recommendations : Dict[int, List[int]]
    ground_truth : Dict[int, set]
    k : int

    Returns
    -------
    float
    """
    def dcg(hits_list: List[int]) -> float:
        return sum(h / np.log2(i + 2) for i, h in enumerate(hits_list[:k]))

    scores = []
    for user_id, rec_items in recommendations.items():
        relevant = ground_truth.get(user_id, set())
        if not relevant:
            continue

        hits = [1 if item in relevant else 0 for item in rec_items[:k]]
        actual_dcg = dcg(hits)

        ideal_hits = [1] * min(len(relevant), k)
        ideal_dcg = dcg(ideal_hits)

        if ideal_dcg == 0:
            scores.append(0.0)
        else:
            scores.append(actual_dcg / ideal_dcg)

    return float(np.mean(scores)) if scores else 0.0


def hit_rate_at_k(
    recommendations: Dict[int, List[int]],
    ground_truth: Dict[int, set],
    k: int = 10,
) -> float:
    """
    Hit Rate @ K.

    Hit Rate = fraction of users for whom at least one relevant item appears in Top-K.

    Parameters
    ----------
    recommendations : Dict[int, List[int]]
    ground_truth : Dict[int, set]
    k : int

    Returns
    -------
    float
    """
    hits = 0
    total = 0
    for user_id, rec_items in recommendations.items():
        relevant = ground_truth.get(user_id, set())
        if not relevant:
            continue
        total += 1
        if set(rec_items[:k]) & relevant:
            hits += 1

    return hits / total if total > 0 else 0.0


# =============================================================
# Ground Truth Builder
# =============================================================

def build_ground_truth(
    test_df: pd.DataFrame,
    relevance_threshold: float = 3.5,
) -> Dict[int, set]:
    """
    Build ground-truth relevance sets from the test DataFrame.

    A movie is considered relevant for a user if rating >= relevance_threshold.

    Parameters
    ----------
    test_df : pd.DataFrame
        Must contain: user_id, movie_id, rating
    relevance_threshold : float

    Returns
    -------
    Dict[int, set]
        {user_id: {relevant_movie_id, ...}}
    """
    relevant_df = test_df[test_df["rating"] >= relevance_threshold]
    ground_truth = (
        relevant_df.groupby("user_id")["movie_id"]
        .apply(set)
        .to_dict()
    )
    n_users_with_relevant = len(ground_truth)
    logger.info(
        f"Ground truth built: {n_users_with_relevant:,} users have ≥1 relevant item "
        f"(threshold={relevance_threshold})"
    )
    return ground_truth


def extract_ranked_recommendations(
    recommendations: Dict[int, List[Tuple[int, float]]]
) -> Dict[int, List[int]]:
    """
    Convert (movie_id, score) tuples to ordered movie_id lists for metric computation.

    Parameters
    ----------
    recommendations : Dict[int, List[Tuple[int, float]]]

    Returns
    -------
    Dict[int, List[int]]
    """
    return {uid: [m for m, _ in recs] for uid, recs in recommendations.items()}


# =============================================================
# Unified Evaluation Runner
# =============================================================

def evaluate_all(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    recommendations: Dict[int, List[int]],
    ground_truth: Dict[int, set],
    k: int = 10,
) -> Dict[str, float]:
    """
    Compute all evaluation metrics and return as a dictionary.

    Parameters
    ----------
    y_true : np.ndarray
        Actual ratings from test set.
    y_pred : np.ndarray
        Predicted ratings.
    recommendations : Dict[int, List[int]]
        {user_id: [movie_id, ...]} ordered by score.
    ground_truth : Dict[int, set]
    k : int

    Returns
    -------
    dict
    """
    results = {
        "RMSE": rmse(y_true, y_pred),
        "MAE": mae(y_true, y_pred),
        f"MAP@{k}": map_at_k(recommendations, ground_truth, k),
        f"Precision@{k}": precision_at_k(recommendations, ground_truth, k),
        f"Recall@{k}": recall_at_k(recommendations, ground_truth, k),
        f"NDCG@{k}": ndcg_at_k(recommendations, ground_truth, k),
        f"HitRate@{k}": hit_rate_at_k(recommendations, ground_truth, k),
    }

    logger.info("=" * 45)
    logger.info("Evaluation Results:")
    for metric, value in results.items():
        logger.info(f"  {metric:<20} {value:.4f}")
    logger.info("=" * 45)

    return results