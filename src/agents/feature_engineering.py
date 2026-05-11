"""Feature Engineering Agent — computes ~30 features from raw athlete data.

Agent 1 in the ML pipeline. Produces normalized feature vectors stored in a
shared feature store for consumption by Agents 2-4.
"""

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "engagement_rate_norm", "comment_to_like_ratio", "save_rate", "share_rate",
    "follower_count_pct", "growth_rate", "growth_acceleration",
    "video_to_image_ratio", "posting_frequency", "production_quality",
    "brand_mention_freq", "coaching_keyword_density", "collaboration_tags",
    "influencer_potential_index", "coaching_signal_composite",
    "brand_readiness_score", "competitive_seriousness",
    "competition_tier", "performance_percentile",
]

LABEL_COLUMNS = [
    "professional_athlete", "coach_instructor", "content_creator",
    "brand_ambassador", "fitness_wellness",
]


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute all engineered features from raw athlete data.

    Returns a DataFrame with athlete_id + FEATURE_COLUMNS + LABEL_COLUMNS.
    """
    result = df[["athlete_id", "name", "sport", "country", "age",
                  "latitude", "longitude"]].copy()

    # Per-sport z-score normalization for engagement rate
    sport_stats = df.groupby("sport")["engagement_rate"].agg(["mean", "std"])
    sport_stats["std"] = sport_stats["std"].replace(0, 1)
    eng_merged = df[["athlete_id", "sport", "engagement_rate"]].merge(
        sport_stats, left_on="sport", right_index=True, how="left"
    )
    result["engagement_rate_norm"] = (
        (eng_merged["engagement_rate"] - eng_merged["mean"]) / eng_merged["std"]
    ).round(4)

    # Per-sport percentile rank for follower count
    result["follower_count_pct"] = df.groupby("sport")["follower_count"].rank(pct=True).round(4)

    # Direct features (already computed in synthetic data)
    result["comment_to_like_ratio"] = df["comment_to_like_ratio"]
    result["save_rate"] = df["save_rate"]
    result["share_rate"] = df["share_rate"]
    result["growth_rate"] = df["growth_rate"]
    result["growth_acceleration"] = df["growth_acceleration"]
    result["video_to_image_ratio"] = df["video_to_image_ratio"]
    result["posting_frequency"] = df["posting_frequency"]
    result["production_quality"] = df["production_quality"]
    result["brand_mention_freq"] = df["brand_mention_freq"]
    result["coaching_keyword_density"] = df["coaching_keyword_density"]
    result["collaboration_tags"] = df["collaboration_tags"]
    result["competition_tier"] = df["competition_tier"]
    result["performance_percentile"] = df["performance_percentile"].fillna(0)

    # Composite features
    result["influencer_potential_index"] = _influencer_potential(df).round(4)
    result["coaching_signal_composite"] = _coaching_signal(df).round(4)
    result["brand_readiness_score"] = _brand_readiness(df).round(4)
    result["competitive_seriousness"] = _competitive_seriousness(df).round(4)

    # Carry labels through
    for col in LABEL_COLUMNS:
        result[col] = df[col]

    return result


def _influencer_potential(df: pd.DataFrame) -> pd.Series:
    """Composite: weighted blend of follower count, engagement, growth, content quality."""
    follower_rank = df.groupby("sport")["follower_count"].rank(pct=True)
    return (
        follower_rank * 0.30
        + df["engagement_rate"] * 5 * 0.25
        + np.clip(df["growth_rate"] * 10, 0, 1) * 0.20
        + df["production_quality"] * 0.15
        + np.clip(df["collaboration_tags"] / 10, 0, 1) * 0.10
    )


def _coaching_signal(df: pd.DataFrame) -> pd.Series:
    """Composite: coaching keywords, age maturity, lower competition tier signal."""
    return (
        np.clip(df["coaching_keyword_density"] * 8, 0, 1) * 0.40
        + np.clip((df["age"] - 16) / 16, 0, 1) * 0.25
        + np.clip(1 - df["competition_tier"] / 5, 0, 1) * 0.20
        + df["posting_frequency"] / 10 * 0.15
    )


def _brand_readiness(df: pd.DataFrame) -> pd.Series:
    """Composite: brand mentions, follower count, engagement, collaboration."""
    follower_rank = df.groupby("sport")["follower_count"].rank(pct=True)
    return (
        np.clip(df["brand_mention_freq"] * 6, 0, 1) * 0.30
        + follower_rank * 0.25
        + df["engagement_rate"] * 5 * 0.25
        + np.clip(df["collaboration_tags"] / 8, 0, 1) * 0.20
    )


def _competitive_seriousness(df: pd.DataFrame) -> pd.Series:
    """Composite: competition tier, performance percentile, growth trajectory."""
    perf = df["performance_percentile"].fillna(0) / 100
    return (
        df["competition_tier"] / 5 * 0.40
        + perf * 0.35
        + np.clip(df["growth_rate"] * 10, 0, 1) * 0.15
        + np.clip(df["posting_frequency"] / 8, 0, 1) * 0.10
    )


def get_feature_matrix(features_df: pd.DataFrame) -> np.ndarray:
    """Extract numeric feature matrix for ML agents."""
    return features_df[FEATURE_COLUMNS].values.astype(np.float32)


def get_feature_df_for_display(features_df: pd.DataFrame) -> pd.DataFrame:
    """Get features formatted for dashboard display."""
    return features_df[["athlete_id", "name", "sport", "country", "age",
                         "latitude", "longitude"] + FEATURE_COLUMNS].copy()
