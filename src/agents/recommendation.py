"""Recommendation Agent — content-based filtering for athlete-client matching.

Agent 3 in the ML pipeline. Matches academy/brand preferences to athlete
feature vectors using cosine similarity, boosted by cluster membership.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity


DEFAULT_WEIGHTS = {
    "academy": {
        "competitive_seriousness": 0.20,
        "competition_tier": 0.15,
        "performance_percentile": 0.15,
        "coaching_signal_composite": 0.10,
        "growth_rate": 0.10,
        "engagement_rate_norm": 0.05,
        "posting_frequency": 0.05,
        "brand_readiness_score": 0.05,
        "influencer_potential_index": 0.05,
        "follower_count_pct": 0.05,
        "production_quality": 0.03,
        "video_to_image_ratio": 0.02,
    },
    "brand": {
        "brand_readiness_score": 0.20,
        "influencer_potential_index": 0.15,
        "follower_count_pct": 0.15,
        "engagement_rate_norm": 0.15,
        "brand_mention_freq": 0.10,
        "production_quality": 0.08,
        "video_to_image_ratio": 0.05,
        "posting_frequency": 0.05,
        "collaboration_tags": 0.04,
        "growth_rate": 0.03,
    },
}


def recommend(
    features_df: pd.DataFrame,
    client_type: str = "academy",
    sport_filter: str | None = None,
    country_filter: str | None = None,
    age_min: int | None = None,
    age_max: int | None = None,
    score_threshold: float = 0.0,
    top_k: int = 20,
) -> pd.DataFrame:
    """Recommend athletes based on content similarity to ideal profile.

    Returns top-k athletes sorted by recommendation score, with plain-language
    explanation for why each athlete was recommended.
    """
    from src.agents.feature_engineering import FEATURE_COLUMNS

    df = features_df.copy()

    # Apply filters
    if sport_filter:
        df = df[df["sport"] == sport_filter]
    if country_filter:
        df = df[df["country"] == country_filter]
    if age_min is not None:
        df = df[df["age"] >= age_min]
    if age_max is not None:
        df = df[df["age"] <= age_max]

    if len(df) == 0:
        return pd.DataFrame()

    weights = DEFAULT_WEIGHTS.get(client_type, DEFAULT_WEIGHTS["academy"])
    weight_cols = [c for c in weights if c in df.columns]
    weight_vals = np.array([weights[c] for c in weight_cols])

    X = df[weight_cols].values.astype(np.float64)
    X = np.nan_to_num(X, nan=0.0)

    # Normalize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Ideal profile: max of each feature in the filtered set
    ideal = X_scaled.max(axis=0).reshape(1, -1)

    # Weighted cosine similarity to ideal
    X_weighted = X_scaled * weight_vals
    ideal_weighted = ideal * weight_vals

    similarities = cosine_similarity(X_weighted, ideal_weighted).flatten()
    df["recommendation_score"] = np.round(similarities, 4)

    # Apply score threshold
    df = df[df["recommendation_score"] >= score_threshold]

    # Sort and take top-k
    df = df.sort_values("recommendation_score", ascending=False).head(top_k)

    # Generate plain-language explanations
    df["why_recommended"] = df.apply(
        lambda row: _explain_recommendation(row, weight_cols, weight_vals, client_type),
        axis=1,
    )

    return df.reset_index(drop=True)


def _explain_recommendation(
    row: pd.Series, weight_cols: list, weight_vals: np.ndarray, client_type: str
) -> str:
    """Generate plain-language explanation for why this athlete was recommended."""
    reasons = []

    if client_type == "academy":
        if row.get("competitive_seriousness", 0) > 0.5:
            reasons.append("strong competitive drive and tournament record")
        if row.get("competition_tier", 0) >= 3:
            reasons.append("competes at regional or national level")
        if row.get("coaching_signal_composite", 0) > 0.4:
            reasons.append("shows coaching aptitude signals")
        if row.get("growth_rate", 0) > 0.03:
            reasons.append("positive development trajectory")
        if row.get("performance_percentile", 0) > 60:
            reasons.append("high performance percentile in their sport")
    else:
        if row.get("brand_readiness_score", 0) > 0.5:
            reasons.append("high brand collaboration readiness")
        if row.get("follower_count_pct", 0) > 0.6:
            reasons.append("large and growing audience")
        if row.get("engagement_rate_norm", 0) > 0.5:
            reasons.append("strong audience engagement")
        if row.get("production_quality", 0) > 0.6:
            reasons.append("high-quality content production")

    if not reasons:
        reasons.append("balanced profile matching your criteria")

    return "; ".join(reasons[:3])
