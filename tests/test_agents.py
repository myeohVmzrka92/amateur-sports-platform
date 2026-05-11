"""Tests for all 4 ML agents + evaluation metrics."""

import numpy as np
import pandas as pd
import pytest

from src.data.synthetic_data import generate_athletes
from src.agents.feature_engineering import compute_features, FEATURE_COLUMNS, LABEL_COLUMNS
from src.agents.clustering import cluster_athletes, get_clustering_metrics, find_optimal_k
from src.agents.recommendation import recommend
from src.agents.classification import train_classifiers, predict_pathways, get_model_metrics
from src.agents.evaluation import evaluate_features, evaluate_clustering, evaluate_recommendation, evaluate_classification


@pytest.fixture(scope="module")
def raw_df():
    return generate_athletes(n=200, seed=42)


@pytest.fixture(scope="module")
def features_df(raw_df):
    return compute_features(raw_df)


@pytest.fixture(scope="module")
def clustered_df(features_df):
    return cluster_athletes(features_df)


@pytest.fixture(scope="module")
def trained_models(features_df):
    return train_classifiers(features_df)


@pytest.fixture(scope="module")
def predictions_df(features_df, trained_models):
    return predict_pathways(features_df, trained_models)


# ---- Synthetic Data ----

class TestSyntheticData:
    def test_generates_correct_count(self, raw_df):
        assert len(raw_df) == 200

    def test_required_columns(self, raw_df):
        required = ["athlete_id", "name", "sport", "country", "age",
                     "follower_count", "engagement_rate", "posting_frequency",
                     "competition_tier", "brand_mention_freq", "coaching_keyword_density"]
        for col in required:
            assert col in raw_df.columns, f"Missing column: {col}"

    def test_labels_exist(self, raw_df):
        for col in LABEL_COLUMNS:
            assert col in raw_df.columns, f"Missing label column: {col}"

    def test_sport_distribution(self, raw_df):
        sports = raw_df["sport"].unique()
        assert len(sports) >= 5

    def test_asean_countries(self, raw_df):
        countries = raw_df["country"].unique()
        assert len(countries) >= 5

    def test_engagement_rate_range(self, raw_df):
        assert raw_df["engagement_rate"].min() >= 0
        assert raw_df["engagement_rate"].max() <= 0.30


# ---- Feature Engineering ----

class TestFeatureEngineering:
    def test_feature_count(self, features_df):
        for col in FEATURE_COLUMNS:
            assert col in features_df.columns, f"Missing feature: {col}"

    def test_feature_completeness(self, features_df):
        null_count = features_df[FEATURE_COLUMNS].isnull().sum().sum()
        total = len(features_df) * len(FEATURE_COLUMNS)
        completeness = 1.0 - null_count / max(total, 1)
        assert completeness >= 0.90

    def test_composite_features_in_range(self, features_df):
        composites = ["influencer_potential_index", "coaching_signal_composite",
                       "brand_readiness_score", "competitive_seriousness"]
        for col in composites:
            vals = features_df[col].dropna()
            assert vals.min() >= -0.5, f"{col} has unexpected low values"
            assert vals.max() <= 1.5, f"{col} has unexpected high values"

    def test_sport_normalization(self, features_df):
        # Percentile ranks should be between 0 and 1
        assert features_df["follower_count_pct"].min() >= 0
        assert features_df["follower_count_pct"].max() <= 1


# ---- Clustering ----

class TestClustering:
    def test_cluster_count(self, clustered_df):
        assert clustered_df["cluster_id"].nunique() == 5

    def test_silhouette_score(self, clustered_df):
        metrics = get_clustering_metrics(clustered_df)
        assert metrics["mean_silhouette"] >= 0.25

    def test_cluster_labels_assigned(self, clustered_df):
        expected_labels = {"Competitive Athletes", "Social Media Active",
                           "Coaching-Focused", "Brand-Ready", "Emerging Talent"}
        actual_labels = set(clustered_df["cluster_label"].unique())
        assert actual_labels == expected_labels

    def test_all_athletes_assigned(self, clustered_df):
        assert clustered_df["cluster_id"].isna().sum() == 0

    def test_find_optimal_k(self, features_df):
        X = features_df[FEATURE_COLUMNS].values.astype(np.float64)
        X = np.nan_to_num(X, nan=0.0)
        from sklearn.preprocessing import StandardScaler
        from sklearn.decomposition import PCA
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        pca = PCA(n_components=3, random_state=42)
        X_pca = pca.fit_transform(X_scaled)
        results = find_optimal_k(X_pca, range(2, 6))
        assert len(results) >= 4
        for k, data in results.items():
            assert "silhouette" in data
            assert "inertia" in data
            assert data["silhouette"] > 0


# ---- Recommendation ----

class TestRecommendation:
    def test_returns_results(self, features_df):
        recs = recommend(features_df, client_type="academy", top_k=10)
        assert len(recs) > 0

    def test_sorted_by_score(self, features_df):
        recs = recommend(features_df, client_type="academy", top_k=20)
        scores = recs["recommendation_score"].tolist()
        assert scores == sorted(scores, reverse=True)

    def test_sport_filter(self, features_df):
        recs = recommend(features_df, sport_filter="basketball", top_k=50)
        if len(recs) > 0:
            assert all(recs["sport"] == "basketball")

    def test_why_recommended_populated(self, features_df):
        recs = recommend(features_df, client_type="academy", top_k=5)
        assert all(recs["why_recommended"].notna())
        assert all(recs["why_recommended"].str.len() > 0)

    def test_score_threshold(self, features_df):
        recs = recommend(features_df, client_type="academy", score_threshold=0.8, top_k=100)
        if len(recs) > 0:
            assert recs["recommendation_score"].min() >= 0.8


# ---- Classification ----

class TestClassification:
    def test_all_pathways_trained(self, trained_models):
        expected = {"professional_athlete", "coach_instructor", "content_creator",
                     "brand_ambassador", "fitness_wellness"}
        assert set(trained_models.keys()) == expected

    def test_cv_metrics_exist(self, trained_models):
        for col, data in trained_models.items():
            assert "cv_metrics" in data
            assert len(data["cv_metrics"]) == 5
            assert data["mean_f1"] > 0

    def test_predictions_shape(self, predictions_df, raw_df):
        assert len(predictions_df) == len(raw_df)
        prob_cols = [c for c in predictions_df.columns if c.endswith("_prob")]
        assert len(prob_cols) == 5

    def test_probability_range(self, predictions_df):
        prob_cols = [c for c in predictions_df.columns if c.endswith("_prob")]
        for col in prob_cols:
            assert predictions_df[col].min() >= 0
            assert predictions_df[col].max() <= 1

    def test_confidence_tiers(self, predictions_df):
        valid_tiers = {"Strong Signal", "Developing", "Emerging", "Early Stage"}
        assert set(predictions_df["confidence_tier"].unique()).issubset(valid_tiers)

    def test_f1_above_threshold(self, trained_models):
        for col, data in trained_models.items():
            assert data["mean_f1"] >= 0.45, f"{data['display_name']} F1 too low: {data['mean_f1']}"


# ---- Evaluation Metrics ----

class TestEvaluation:
    def test_feature_evaluation(self, features_df):
        result = evaluate_features(features_df)
        assert result["completeness"] >= 0.90
        assert result["n_features"] >= 19
        assert result["pca_variance_5"] > 0

    def test_clustering_evaluation(self, clustered_df, features_df):
        result = evaluate_clustering(clustered_df, features_df)
        assert result["mean_silhouette"] > 0
        assert result["n_clusters"] == 5
        assert "k_search" in result

    def test_recommendation_evaluation(self, features_df):
        result = evaluate_recommendation(features_df, n_clients=5)
        assert result["precision_at_5"] >= 0
        assert result["ndcg_at_5"] >= 0
        assert 0 < result["coverage"] <= 1

    def test_classification_evaluation(self, features_df, trained_models):
        result = evaluate_classification(features_df, trained_models)
        assert result["macro_f1"] > 0
        assert len(result["pathways"]) == 5
        for col, data in result["pathways"].items():
            assert "mean_f1" in data
            assert "mean_auc" in data
            assert "mean_brier" in data
