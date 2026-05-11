"""ML Pipeline extraction for TalentVault dashboard.

This module provides a synchronous, testable ML pipeline function.
The dashboard's _run_ml_background() calls this function and updates
session_state with the results.

Pure function — no Streamlit dependencies, fully testable with pytest.
"""

from typing import Dict, Any

import pandas as pd

from src.data.synthetic_data import generate_athletes
from src.agents.feature_engineering import compute_features
from src.agents.clustering import cluster_athletes
from src.agents.classification import train_classifiers, predict_pathways


def run_ml_pipeline(n: int = 200, seed: int = 42) -> Dict[str, Any]:
    """Run the full ML pipeline synchronously.

    Args:
        n: Number of synthetic athletes to generate
        seed: Random seed for reproducibility

    Returns:
        dict with keys:
            - master_df: DataFrame with athlete data, cluster labels, pathway predictions
            - trained_models: dict of trained XGBoost classifiers per pathway
    """
    # Step 1: Generate synthetic athlete data
    raw = generate_athletes(n=n, seed=seed)

    # Step 2: Feature engineering
    features = compute_features(raw)

    # Step 3: Clustering (K-means + PCA)
    clustered = cluster_athletes(features)

    # Step 4: Train classifiers
    trained_models = train_classifiers(features)

    # Step 5: Generate pathway predictions
    predictions = predict_pathways(features, trained_models)

    # Merge predictions into master dataframe
    master = clustered.copy()
    pred_cols = [c for c in predictions.columns if c != "athlete_id"]
    for c in pred_cols:
        master[c] = predictions[c].values

    return {
        "master_df": master,
        "trained_models": trained_models,
    }
