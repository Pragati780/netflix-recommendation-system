"""
test_models.py
--------------
Unit tests for Item-Based CF and SVD models.
"""

import pytest
import pandas as pd
import numpy as np
from src.models.item_cf import ItemBasedCF


@pytest.fixture
def small_ratings():
    """Minimal synthetic ratings dataframe for testing."""
    return pd.DataFrame({
        "user_id":  [1, 1, 1, 2, 2, 2, 3, 3, 3],
        "movie_id": [10, 20, 30, 10, 20, 40, 20, 30, 40],
        "rating":   [5.0, 4.0, 3.0, 4.0, 5.0, 2.0, 3.0, 4.0, 5.0],
        "date":     pd.to_datetime(["2020-01-01"] * 9),
    })


class TestItemBasedCF:
    def test_fit(self, small_ratings):
        model = ItemBasedCF()
        model.fit(small_ratings)
        assert model._is_fitted

    def test_predict_shape(self, small_ratings):
        model = ItemBasedCF()
        model.fit(small_ratings)
        preds = model.predict([1, 2], [10, 20])
        assert len(preds) == 2

    def test_predict_range(self, small_ratings):
        model = ItemBasedCF()
        model.fit(small_ratings)
        preds = model.predict([1, 2, 3], [10, 20, 30])
        assert all(1.0 <= p <= 5.0 for p in preds)

    def test_recommend_returns_top_k(self, small_ratings):
        model = ItemBasedCF()
        model.fit(small_ratings)
        recs = model.recommend(1, top_k=2)
        assert len(recs) <= 2

    def test_recommend_excludes_rated(self, small_ratings):
        model = ItemBasedCF()
        model.fit(small_ratings)
        user1_rated = {10, 20, 30}
        recs = model.recommend(1, top_k=10, exclude_rated=True)
        rec_ids = {r[0] for r in recs}
        assert rec_ids.isdisjoint(user1_rated)

    def test_recommend_unknown_user(self, small_ratings):
        model = ItemBasedCF()
        model.fit(small_ratings)
        recs = model.recommend(9999, top_k=5)
        assert recs == []

    def test_get_similar_movies(self, small_ratings):
        model = ItemBasedCF()
        model.fit(small_ratings)
        similar = model.get_similar_movies(10, top_k=3)
        # Should not include self
        assert 10 not in [m for m, _ in similar]

    def test_not_fitted_raises(self):
        model = ItemBasedCF()
        with pytest.raises(RuntimeError):
            model.predict([1], [10])

    def test_recommend_batch(self, small_ratings):
        model = ItemBasedCF()
        model.fit(small_ratings)
        results = model.recommend_batch([1, 2], top_k=3)
        assert 1 in results
        assert 2 in results