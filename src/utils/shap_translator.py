"""SHAP Translator — converts raw feature names to plain language for dashboard display."""

FEATURE_TRANSLATIONS = {
    "engagement_rate_norm": "audience engagement level",
    "comment_to_like_ratio": "community interaction depth",
    "save_rate": "content save rate",
    "share_rate": "content share rate",
    "follower_count_pct": "relative audience size",
    "growth_rate": "follower growth trajectory",
    "growth_acceleration": "growth momentum",
    "video_to_image_ratio": "video content focus",
    "posting_frequency": "posting consistency",
    "production_quality": "content production quality",
    "brand_mention_freq": "brand collaboration frequency",
    "coaching_keyword_density": "coaching-related content",
    "collaboration_tags": "creator collaborations",
    "influencer_potential_index": "influencer potential",
    "coaching_signal_composite": "coaching aptitude signals",
    "brand_readiness_score": "brand partnership readiness",
    "competitive_seriousness": "competitive drive",
    "competition_tier": "competition level",
    "performance_percentile": "performance ranking",
}

PATHWAY_TRANSLATIONS = {
    "professional_athlete": "Professional Athlete",
    "coach_instructor": "Coach / Instructor",
    "content_creator": "Content Creator",
    "brand_ambassador": "Brand Ambassador",
    "fitness_wellness": "Fitness / Wellness Entrepreneur",
}

DIRECTION_WORDS = {
    "positive": "Strong",
    "negative": "Lower",
}


def translate_feature(raw_name: str) -> str:
    return FEATURE_TRANSLATIONS.get(raw_name, raw_name.replace("_", " "))


def translate_pathway(raw_name: str) -> str:
    return PATHWAY_TRANSLATIONS.get(raw_name, raw_name)


def translate_shap_value(value: float) -> str:
    direction = "Strong" if value > 0 else "Lower"
    magnitude = "high " if abs(value) > 0.1 else ""
    return f"{direction} {magnitude}contribution"


def explain_top_features(
    feature_names: list[str],
    shap_values: list[float],
    pathway: str,
    top_n: int = 3,
) -> list[dict]:
    """Return top-N SHAP features for a pathway, translated to plain language."""
    paired = list(zip(feature_names, shap_values))
    paired.sort(key=lambda x: abs(x[1]), reverse=True)

    results = []
    for fname, sval in paired[:top_n]:
        results.append({
            "feature": translate_feature(fname),
            "direction": "positive" if sval > 0 else "negative",
            "impact": round(abs(sval), 4),
            "plain_english": _build_explanation(fname, sval, pathway),
        })
    return results


def _build_explanation(feature: str, shap_val: float, pathway: str) -> str:
    """Build a natural-language explanation sentence."""
    translated = translate_feature(feature)
    pathway_name = translate_pathway(pathway)

    if shap_val > 0.1:
        return f"High {translated} strongly indicates {pathway_name} potential"
    elif shap_val > 0:
        return f"Above-average {translated} supports {pathway_name} potential"
    elif shap_val > -0.1:
        return f"Moderate {translated} slightly reduces {pathway_name} likelihood"
    else:
        return f"Lower {translated} suggests less alignment with {pathway_name} path"


def get_shap_explanations(
    X: list,
    feature_names: list[str],
    trained_models: dict,
) -> list[dict]:
    """Compute SHAP explanations for all athletes across all pathways."""
    import shap
    import numpy as np

    X_arr = np.array(X, dtype=np.float32)
    explanations = []

    pathway_explanations = {}
    for col, display_name in [
        ("professional_athlete", "Professional Athlete"),
        ("coach_instructor", "Coach / Instructor"),
        ("content_creator", "Content Creator"),
        ("brand_ambassador", "Brand Ambassador"),
        ("fitness_wellness", "Fitness / Wellness Entrepreneur"),
    ]:
        model = trained_models[col]["model"]
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_arr)

        # shap_vals shape: (n_samples, n_features) for binary classification
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]  # positive class
        if shap_vals.ndim == 1:
            shap_vals = shap_vals.reshape(1, -1)

        pathway_explanations[col] = shap_vals

    for i in range(len(X_arr)):
        athlete_exp = {}
        for col, display_name in [
            ("professional_athlete", "Professional Athlete"),
            ("coach_instructor", "Coach / Instructor"),
            ("content_creator", "Content Creator"),
            ("brand_ambassador", "Brand Ambassador"),
            ("fitness_wellness", "Fitness / Wellness Entrepreneur"),
        ]:
            sv = pathway_explanations[col][i]
            top_feats = explain_top_features(feature_names, sv.tolist(), col, top_n=3)
            athlete_exp[display_name] = top_feats
        explanations.append(athlete_exp)

    return explanations
