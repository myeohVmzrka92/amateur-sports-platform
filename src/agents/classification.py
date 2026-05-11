"""Career Pathway Classification Agent — XGBoost Binary Relevance.

Agent 4 in the ML pipeline. Predicts 5 career pathway probabilities per athlete
using independent XGBoost classifiers with SHAP explainability.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, precision_score, recall_score
import xgboost as xgb

from src.agents.feature_engineering import FEATURE_COLUMNS, LABEL_COLUMNS

PATHWAYS = [
    ("professional_athlete", "Professional Athlete"),
    ("coach_instructor", "Coach / Instructor"),
    ("content_creator", "Content Creator"),
    ("brand_ambassador", "Brand Ambassador"),
    ("fitness_wellness", "Fitness / Wellness Entrepreneur"),
]

CONFIDENCE_TIERS = [
    (0.80, "Strong Signal"),
    (0.50, "Developing"),
    (0.30, "Emerging"),
    (0.0, "Early Stage"),
]


def train_classifiers(
    features_df: pd.DataFrame,
    n_folds: int = 3,
) -> dict:
    """Train 5 independent XGBoost binary classifiers (Binary Relevance).

    Returns dict with trained models, CV metrics, and SHAP explainers.
    Fast mode: 50 estimators × 3 folds × 5 pathways = fast startup.
    """
    X = features_df[FEATURE_COLUMNS].values.astype(np.float32)
    X = np.nan_to_num(X, nan=0.0)
    results = {}

    # Fast hyperparameters — sufficient for demo quality, ~5-8s total
    base_params = dict(
        n_estimators=50,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        gamma=1,
        min_child_weight=3,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        eval_metric="logloss",
        verbosity=0,
        n_jobs=1,
    )

    for col, display_name in PATHWAYS:
        y = (features_df[col] >= 0.5).astype(int).values

        # Cross-validation metrics — train fold models only, discard after
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        fold_metrics = []
        for train_idx, val_idx in skf.split(X, y):
            X_tr, X_val = X[train_idx], X[val_idx]
            y_tr, y_val = y[train_idx], y[val_idx]
            model_fold = xgb.XGBClassifier(**base_params)
            model_fold.fit(X_tr, y_tr)
            y_pred = model_fold.predict(X_val)
            fold_metrics.append({
                "f1": round(f1_score(y_val, y_pred, zero_division=0), 4),
                "precision": round(precision_score(y_val, y_pred, zero_division=0), 4),
                "recall": round(recall_score(y_val, y_pred, zero_division=0), 4),
            })

        # Train final model on full data — ONE model per pathway
        model = xgb.XGBClassifier(**base_params)
        model.fit(X, y)

        results[col] = {
            "display_name": display_name,
            "model": model,
            "cv_metrics": fold_metrics,
            "mean_f1": round(np.mean([m["f1"] for m in fold_metrics]), 4),
        }

    return results


def predict_pathways(
    features_df: pd.DataFrame,
    trained_models: dict,
) -> pd.DataFrame:
    """Predict career pathway probabilities for all athletes.

    Returns DataFrame with probability scores and confidence tiers.
    """
    from src.utils.shap_translator import get_shap_explanations

    X = features_df[FEATURE_COLUMNS].values.astype(np.float32)
    X = np.nan_to_num(X, nan=0.0)

    result = features_df[["athlete_id"]].copy()

    for col, display_name in PATHWAYS:
        model = trained_models[col]["model"]
        probs = model.predict_proba(X)
        # Handle case where model only saw one class
        if probs.shape[1] == 1:
            probs = np.column_stack([1 - probs[:, 0], probs[:, 0]])
        result[f"{col}_prob"] = np.round(probs[:, 1], 4)

    # Confidence tier per athlete (based on max probability)
    max_probs = result[[f"{col}_prob" for col, _ in PATHWAYS]].max(axis=1)
    result["confidence_tier"] = max_probs.apply(_get_confidence_tier)

    # SHAP explanations — only for top 20 athletes (fast, ~2s vs 10s for all 500)
    top_indices = max_probs.nlargest(20).index.tolist()
    shap_exps_full = [None] * len(result)
    top_shap = get_shap_explanations(X[top_indices], FEATURE_COLUMNS, trained_models)
    for new_idx, orig_idx in enumerate(top_indices):
        shap_exps_full[orig_idx] = top_shap[new_idx]
    result["shap_explanations"] = shap_exps_full

    return result


def _get_confidence_tier(max_prob: float) -> str:
    """Map max probability to confidence tier."""
    for threshold, label in CONFIDENCE_TIERS:
        if max_prob >= threshold:
            return label
    return "Early Stage"


def get_model_metrics(trained_models: dict) -> dict:
    """Return aggregated model metrics for dashboard display."""
    metrics = {}
    for col, data in trained_models.items():
        metrics[data["display_name"]] = {
            "mean_f1": data["mean_f1"],
            "cv_folds": len(data["cv_metrics"]),
        }
    return metrics
