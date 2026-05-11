"""Unit tests for the extracted ML pipeline (src/dashboard/ml_pipeline.py).

Tests the run_ml_pipeline() function directly — no Streamlit required.
"""

import sys
sys.path.insert(0, ".")

from src.dashboard.ml_pipeline import run_ml_pipeline


class TestRunMlPipeline:
    """Tests for run_ml_pipeline() function."""

    def test_returns_master_df_with_required_columns(self):
        """run_ml_pipeline returns a master_df with all required columns."""
        result = run_ml_pipeline(n=50, seed=42)
        assert "master_df" in result, "Result must contain 'master_df' key"
        assert "trained_models" in result, "Result must contain 'trained_models' key"

        master = result["master_df"]
        required_cols = [
            "athlete_id",
            "cluster_id",
            "cluster_label",
            "silhouette_score",
            "professional_athlete_prob",
            "coach_instructor_prob",
            "content_creator_prob",
            "brand_ambassador_prob",
            "fitness_wellness_prob",
            "confidence_tier",
        ]
        for col in required_cols:
            assert col in master.columns, f"master_df must contain column '{col}'"

    def test_trained_models_has_all_pathways(self):
        """Trained models dict contains all 5 career pathway classifiers."""
        result = run_ml_pipeline(n=50, seed=42)
        expected = {
            "professional_athlete",
            "coach_instructor",
            "content_creator",
            "brand_ambassador",
            "fitness_wellness",
        }
        assert set(result["trained_models"].keys()) == expected, (
            f"trained_models keys must be {expected}, got {set(result['trained_models'].keys())}"
        )

    def test_completes_in_under_10_seconds(self):
        """run_ml_pipeline(n=200) completes in under 10 seconds."""
        import time
        start = time.time()
        result = run_ml_pipeline(n=200, seed=42)
        elapsed = time.time() - start
        assert elapsed < 10, f"ML pipeline took {elapsed:.1f}s, expected <10s"
        assert "master_df" in result
        assert len(result["master_df"]) == 200

    def test_master_df_row_count_matches_n(self):
        """master_df has exactly n rows."""
        for n, seed in [(50, 42), (100, 123), (200, 42)]:
            result = run_ml_pipeline(n=n, seed=seed)
            assert len(result["master_df"]) == n

    def test_cluster_labels_are_valid(self):
        """Cluster labels are within valid range."""
        result = run_ml_pipeline(n=50, seed=42)
        master = result["master_df"]
        # cluster_id is integer 0-4, cluster_label is human-readable string
        cluster_ids = master["cluster_id"].unique()
        for cid in cluster_ids:
            assert 0 <= cid <= 4, f"Invalid cluster_id: {cid}"
        # cluster_label should be non-empty strings
        for label in master["cluster_label"].unique():
            assert isinstance(label, str) and len(label) > 0, f"Invalid cluster_label: {label}"

    def test_pathway_probabilities_in_valid_range(self):
        """All pathway probabilities are between 0 and 1."""
        result = run_ml_pipeline(n=50, seed=42)
        master = result["master_df"]
        prob_cols = [
            "professional_athlete_prob",
            "coach_instructor_prob",
            "content_creator_prob",
            "brand_ambassador_prob",
            "fitness_wellness_prob",
        ]
        for col in prob_cols:
            assert master[col].between(0, 1).all(), f"Column '{col}' has values outside [0,1]"
