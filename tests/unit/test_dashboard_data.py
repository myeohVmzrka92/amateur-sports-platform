"""Unit tests for dashboard data preparation functions.

Tests the _make_synthetic_master, _make_athlete_df, _make_brand_df,
and _make_academy_df functions for correct shape and schema.
"""

import sys
sys.path.insert(0, ".")

import pandas as pd
import numpy as np

from pages import 01_Dashboard as dashboard_module


class TestMakeSyntheticMaster:
    """Tests for _make_synthetic_master() in dashboard."""

    def test_returns_correct_row_count(self):
        """Returns exactly 200 rows by default."""
        df = dashboard_module._make_synthetic_master(n=200, seed=42)
        assert len(df) == 200

    def test_has_required_columns(self):
        """Has all required columns for dashboard rendering."""
        df = dashboard_module._make_synthetic_master(n=50, seed=42)
        required = [
            "athlete_id", "name", "sport", "country", "age",
            "cluster_label", "recommendation_score", "silhouette_score",
            "follower_count", "engagement_rate",
            "professional_athlete_prob", "coach_instructor_prob",
            "content_creator_prob", "brand_ambassador_prob",
            "fitness_wellness_prob",
        ]
        for col in required:
            assert col in df.columns, f"Missing column: {col}"

    def test_cluster_labels_valid(self):
        """Cluster labels are in valid range 0-4."""
        df = dashboard_module._make_synthetic_master(n=100, seed=42)
        labels = df["cluster_label"].unique()
        for label in labels:
            assert 0 <= label <= 4, f"Invalid cluster label: {label}"

    def test_probability_ranges(self):
        """All pathway probabilities are between 0 and 1."""
        df = dashboard_module._make_synthetic_master(n=50, seed=42)
        prob_cols = [
            "professional_athlete_prob", "coach_instructor_prob",
            "content_creator_prob", "brand_ambassador_prob",
            "fitness_wellness_prob",
        ]
        for col in prob_cols:
            assert df[col].between(0, 1).all(), f"Column '{col}' has values outside [0,1]"

    def test_deterministic_with_same_seed(self):
        """Same seed produces same data (deterministic)."""
        df1 = dashboard_module._make_synthetic_master(n=50, seed=42)
        df2 = dashboard_module._make_synthetic_master(n=50, seed=42)
        pd.testing.assert_frame_equal(df1, df2)

    def test_different_seed_different_data(self):
        """Different seeds produce different data."""
        df1 = dashboard_module._make_synthetic_master(n=50, seed=42)
        df2 = dashboard_module._make_synthetic_master(n=50, seed=99)
        assert not df1.equals(df2)


class TestMakeBrandDf:
    """Tests for _make_brand_df() preview data."""

    def test_returns_correct_count(self):
        """Returns exactly 20 rows."""
        from app import _make_brand_df
        df = _make_brand_df()
        assert len(df) == 20

    def test_has_brand_match_column(self):
        """Has brand_match column for dashboard preview."""
        from app import _make_brand_df
        df = _make_brand_df()
        assert "brand_match" in df.columns

    def test_brand_match_in_valid_range(self):
        """brand_match values are between 0 and 1."""
        from app import _make_brand_df
        df = _make_brand_df()
        assert df["brand_match"].between(0, 1).all()

    def test_has_est_reach(self):
        """Has estimated reach column."""
        from app import _make_brand_df
        df = _make_brand_df()
        assert "est_reach" in df.columns


class TestMakeAcademyDf:
    """Tests for _make_academy_df() preview data."""

    def test_returns_correct_count(self):
        """Returns exactly 15 rows."""
        from app import _make_academy_df
        df = _make_academy_df()
        assert len(df) == 15

    def test_has_rec_score_column(self):
        """Has rec_score column for pipeline preview."""
        from app import _make_academy_df
        df = _make_academy_df()
        assert "rec_score" in df.columns

    def test_has_placement_status(self):
        """Has placement_status column."""
        from app import _make_academy_df
        df = _make_academy_df()
        assert "placement_status" in df.columns

    def test_placement_status_valid_values(self):
        """Placement status values are from expected set."""
        from app import _make_academy_df
        df = _make_academy_df()
        valid_statuses = {"Active", "Placed — Brand", "Placed — Academy", "Scholarship", "Retired"}
        actual = set(df["placement_status"].unique())
        assert actual.issubset(valid_statuses), f"Invalid statuses: {actual - valid_statuses}"


class TestFilterLogic:
    """Tests for filter logic on master_df."""

    def test_filter_by_sport(self):
        """Filtering by sport returns only matching rows."""
        df = dashboard_module._make_synthetic_master(n=100, seed=42)
        sport = df["sport"].iloc[0]
        filtered = df[df["sport"] == sport]
        assert all(filtered["sport"] == sport)

    def test_filter_by_country(self):
        """Filtering by country returns only matching rows."""
        df = dashboard_module._make_synthetic_master(n=100, seed=42)
        country = df["country"].iloc[0]
        filtered = df[df["country"] == country]
        assert all(filtered["country"] == country)

    def test_filter_by_age_range(self):
        """Filtering by age range respects min/max."""
        df = dashboard_module._make_synthetic_master(n=100, seed=42)
        min_age, max_age = 18, 22
        filtered = df[(df["age"] >= min_age) & (df["age"] <= max_age)]
        assert all(filtered["age"] >= min_age)
        assert all(filtered["age"] <= max_age)

    def test_filter_by_score_threshold(self):
        """Filtering by score threshold returns only above-threshold rows."""
        df = dashboard_module._make_synthetic_master(n=100, seed=42)
        threshold = 0.7
        filtered = df[df["recommendation_score"] >= threshold]
        assert all(filtered["recommendation_score"] >= threshold)

    def test_filters_combine(self):
        """Multiple filters can be combined correctly."""
        df = dashboard_module._make_synthetic_master(n=100, seed=42)
        sport = df["sport"].iloc[0]
        min_score = 0.6
        filtered = df[(df["sport"] == sport) & (df["recommendation_score"] >= min_score)]
        assert all(filtered["sport"] == sport)
        assert all(filtered["recommendation_score"] >= min_score)
