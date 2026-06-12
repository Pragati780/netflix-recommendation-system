"""
test_data.py
------------
Unit tests for data loading and splitting utilities.
"""

import pytest
import pandas as pd
import numpy as np
from src.data.splitter import random_split, temporal_split, filter_cold_start
from src.utils.helpers import sparsity, density


@pytest.fixture
def sample_ratings():
    n = 200
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "user_id":  rng.integers(1, 20, size=n),
        "movie_id": rng.integers(100, 120, size=n),
        "rating":   rng.uniform(1, 5, size=n).round(1),
        "date":     pd.date_range("2020-01-01", periods=n, freq="D"),
    })


class TestRandomSplit:
    def test_sizes(self, sample_ratings):
        train, test = random_split(sample_ratings, test_size=0.2)
        total = len(train) + len(test)
        assert total == len(sample_ratings)
        assert abs(len(test) / len(sample_ratings) - 0.2) < 0.05

    def test_no_overlap(self, sample_ratings):
        train, test = random_split(sample_ratings, test_size=0.2)
        train_idx = set(train.index)
        test_idx = set(test.index)
        assert train_idx.isdisjoint(test_idx)


class TestTemporalSplit:
    def test_temporal_ordering(self, sample_ratings):
        train, test = temporal_split(sample_ratings, test_size=0.2)
        assert train["date"].max() <= test["date"].min()

    def test_sizes(self, sample_ratings):
        train, test = temporal_split(sample_ratings, test_size=0.2)
        assert len(train) + len(test) == len(sample_ratings)


class TestFilterColdStart:
    def test_removes_unknown_users(self):
        train = pd.DataFrame({
            "user_id": [1, 2], "movie_id": [10, 20], "rating": [4.0, 3.0]
        })
        test = pd.DataFrame({
            "user_id": [1, 99], "movie_id": [10, 10], "rating": [4.0, 3.0]
        })
        filtered = filter_cold_start(train, test)
        assert 99 not in filtered["user_id"].values
        assert len(filtered) == 1


class TestHelpers:
    def test_sparsity_full(self):
        assert sparsity(100, 10, 10) == pytest.approx(0.0)

    def test_sparsity_empty(self):
        assert sparsity(0, 10, 10) == pytest.approx(1.0)

    def test_sparsity_partial(self):
        # 50 ratings out of 100 possible
        assert sparsity(50, 10, 10) == pytest.approx(0.5)

    def test_density_complement(self):
        s = sparsity(30, 10, 10)
        d = density(30, 10, 10)
        assert s + d == pytest.approx(1.0)