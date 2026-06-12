"""
test_metrics.py
---------------
Unit tests for all evaluation metrics.
"""

import pytest
import numpy as np
from src.evaluation.metrics import (
    rmse, mae, map_at_k, precision_at_k, recall_at_k,
    ndcg_at_k, hit_rate_at_k, build_ground_truth,
)
import pandas as pd


class TestRMSE:
    def test_perfect_predictions(self):
        y = np.array([3.0, 4.0, 5.0])
        assert rmse(y, y) == pytest.approx(0.0)

    def test_known_value(self):
        y_true = np.array([3.0, 4.0])
        y_pred = np.array([2.0, 5.0])
        expected = np.sqrt(((1.0**2 + 1.0**2) / 2))
        assert rmse(y_true, y_pred) == pytest.approx(expected)

    def test_output_type(self):
        assert isinstance(rmse(np.array([1.0]), np.array([2.0])), float)


class TestMAE:
    def test_perfect(self):
        y = np.array([1.0, 2.0, 3.0])
        assert mae(y, y) == pytest.approx(0.0)

    def test_known_value(self):
        y_true = np.array([3.0, 4.0])
        y_pred = np.array([1.0, 6.0])
        assert mae(y_true, y_pred) == pytest.approx(2.0)


class TestMapAtK:
    def test_perfect_recommendations(self):
        recs = {1: [10, 20, 30]}
        gt   = {1: {10, 20, 30}}
        assert map_at_k(recs, gt, k=3) == pytest.approx(1.0)

    def test_no_relevant(self):
        recs = {1: [10, 20, 30]}
        gt   = {1: set()}
        assert map_at_k(recs, gt, k=3) == pytest.approx(0.0)

    def test_partial_overlap(self):
        recs = {1: [10, 99, 20]}
        gt   = {1: {10, 20}}
        # hits at positions 1 and 3 → AP = (1/1 + 2/3) / 2 = 0.833..
        result = map_at_k(recs, gt, k=3)
        assert result == pytest.approx(5/6, rel=1e-3)

    def test_empty_recommendations(self):
        assert map_at_k({}, {1: {10}}, k=10) == pytest.approx(0.0)


class TestPrecisionAtK:
    def test_all_relevant(self):
        recs = {1: [1, 2, 3]}
        gt   = {1: {1, 2, 3, 4}}
        assert precision_at_k(recs, gt, k=3) == pytest.approx(1.0)

    def test_none_relevant(self):
        recs = {1: [1, 2, 3]}
        gt   = {1: {4, 5}}
        assert precision_at_k(recs, gt, k=3) == pytest.approx(0.0)


class TestRecallAtK:
    def test_full_recall(self):
        recs = {1: [1, 2, 3]}
        gt   = {1: {1, 2, 3}}
        assert recall_at_k(recs, gt, k=3) == pytest.approx(1.0)

    def test_partial_recall(self):
        recs = {1: [1, 99, 99]}
        gt   = {1: {1, 2}}
        assert recall_at_k(recs, gt, k=3) == pytest.approx(0.5)


class TestNDCGAtK:
    def test_perfect(self):
        recs = {1: [1, 2, 3]}
        gt   = {1: {1, 2, 3}}
        assert ndcg_at_k(recs, gt, k=3) == pytest.approx(1.0)

    def test_zero(self):
        recs = {1: [99, 98, 97]}
        gt   = {1: {1, 2, 3}}
        assert ndcg_at_k(recs, gt, k=3) == pytest.approx(0.0)


class TestHitRateAtK:
    def test_full_hit(self):
        recs = {1: [1, 2], 2: [3, 4]}
        gt   = {1: {1}, 2: {3}}
        assert hit_rate_at_k(recs, gt, k=2) == pytest.approx(1.0)

    def test_no_hit(self):
        recs = {1: [99]}
        gt   = {1: {1}}
        assert hit_rate_at_k(recs, gt, k=1) == pytest.approx(0.0)


class TestBuildGroundTruth:
    def test_threshold(self):
        df = pd.DataFrame({
            "user_id":  [1, 1, 2, 2],
            "movie_id": [10, 20, 30, 40],
            "rating":   [4.0, 3.0, 3.5, 2.0],
        })
        gt = build_ground_truth(df, relevance_threshold=3.5)
        assert 10 in gt[1]
        assert 20 not in gt[1]
        assert 30 in gt[2]
        assert 40 not in gt.get(2, set()) or 40 not in gt[2]