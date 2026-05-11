"""Evaluation metrics computation for all 4 ML agents.

Computes metrics required by MGMT655 rubric: feature quality, clustering
quality, recommendation quality, and classification performance.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    f1_score, precision_score, recall_score, roc_auc_score,
    average_precision_score, brier_score_loss,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity

from src.agents.feature_engineering import FEATURE_COLUMNS, LABEL_COLUMNS


def evaluate_features(features_df: pd.DataFrame) -> dict:
    """Agent 1: Feature engineering quality metrics."""
    feat_cols = [c for c in FEATURE_COLUMNS if c in features_df.columns]
    null_counts = features_df[feat_cols].isnull().sum()
    total_cells = len(features_df) * len(feat_cols)
    completeness = 1.0 - null_counts.sum() / max(total_cells, 1)

    X = features_df[feat_cols].values.astype(np.float64)
    X = np.nan_to_num(X, nan=0.0)
    corr_matrix = np.corrcoef(X, rowvar=False)

    n = corr_matrix.shape[0]
    high_corr_pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            if abs(corr_matrix[i, j]) > 0.9:
                high_corr_pairs += 1

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    pca = PCA(random_state=42)
    pca.fit(X_scaled)
    cumvar_5 = np.cumsum(pca.explained_variance_ratio_[:5])[-1] if len(pca.explained_variance_ratio_) >= 5 else np.cumsum(pca.explained_variance_ratio_)[-1]

    return {
        "completeness": round(float(completeness), 4),
        "n_features": len(feat_cols),
        "high_corr_pairs": high_corr_pairs,
        "pca_variance_5": round(float(cumvar_5), 4),
        "explained_variance": pca.explained_variance_ratio_.tolist(),
        "corr_matrix": corr_matrix,
        "feature_names": feat_cols,
    }


def evaluate_clustering(clustered_df: pd.DataFrame, features_df: pd.DataFrame) -> dict:
    """Agent 2: Clustering quality metrics."""
    from src.agents.clustering import find_optimal_k

    X = features_df[FEATURE_COLUMNS].values.astype(np.float64)
    X = np.nan_to_num(X, nan=0.0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    pca = PCA(n_components=3, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    k_results = find_optimal_k(X_pca, range(2, 9))

    mean_sil = float(clustered_df["silhouette_score"].mean())
    sizes = clustered_df["cluster_label"].value_counts()
    balance = float(sizes.max() / max(sizes.min(), 1))

    return {
        "mean_silhouette": round(mean_sil, 4),
        "cluster_balance": round(balance, 2),
        "n_clusters": int(clustered_df["cluster_id"].nunique()),
        "cluster_sizes": sizes.to_dict(),
        "k_search": {k: {"silhouette": v["silhouette"], "inertia": v["inertia"],
                          "davies_bouldin": v["davies_bouldin"],
                          "calinski_harabasz": v["calinski_harabasz"]}
                     for k, v in k_results.items()},
        "pca_variance": pca.explained_variance_ratio_.tolist(),
    }


def evaluate_recommendation(features_df: pd.DataFrame, n_clients: int = 10) -> dict:
    """Agent 3: Recommendation quality metrics."""
    from src.agents.recommendation import recommend, DEFAULT_WEIGHTS

    df = features_df.copy()
    sports = df["sport"].unique().tolist()
    countries = df["country"].unique().tolist()

    rng = np.random.default_rng(42)
    precisions = []
    ndcgs = []

    for _ in range(n_clients):
        sport = rng.choice(sports)
        recs = recommend(df, client_type="academy", sport_filter=sport, top_k=10)
        if len(recs) == 0:
            continue

        relevant = recs["recommendation_score"] > recs["recommendation_score"].median()
        prec_at_5 = relevant.head(5).mean() if len(relevant) >= 5 else relevant.mean()
        precisions.append(float(prec_at_5))

        dcg = sum(1.0 / np.log2(i + 2) for i, rel in enumerate(relevant.head(10)) if rel)
        idcg = sum(1.0 / np.log2(i + 2) for i in range(min(10, relevant.sum())))
        ndcg = dcg / max(idcg, 1.0)
        ndcgs.append(ndcg)

    total_athletes = len(features_df)
    recs_all = recommend(df, client_type="academy", top_k=total_athletes)
    coverage = len(recs_all["athlete_id"].unique()) / max(total_athletes, 1)

    return {
        "precision_at_5": round(float(np.mean(precisions)), 4) if precisions else 0.0,
        "ndcg_at_5": round(float(np.mean(ndcgs)), 4) if ndcgs else 0.0,
        "coverage": round(float(coverage), 4),
        "n_simulated_clients": n_clients,
    }


def evaluate_classification(features_df: pd.DataFrame, trained_models: dict) -> dict:
    """Agent 4: Classification performance metrics with cross-validation."""
    from src.agents.classification import PATHWAYS

    X = features_df[FEATURE_COLUMNS].values.astype(np.float32)
    X = np.nan_to_num(X, nan=0.0)

    pathway_metrics = {}
    for col, display_name in PATHWAYS:
        y = (features_df[col] >= 0.5).astype(int).values

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        fold_results = []

        for train_idx, val_idx in skf.split(X, y):
            X_tr, X_val = X[train_idx], X[val_idx]
            y_tr, y_val = y[train_idx], y[val_idx]

            import xgboost as xgb
            model = xgb.XGBClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, gamma=1,
                min_child_weight=3, reg_alpha=0.1, reg_lambda=1.0,
                random_state=42, eval_metric="logloss", verbosity=0,
            )
            model.fit(X_tr, y_tr)
            y_pred = model.predict(X_val)
            y_prob = model.predict_proba(X_val)
            if y_prob.shape[1] == 1:
                y_prob = np.column_stack([1 - y_prob[:, 0], y_prob[:, 0]])

            f1 = f1_score(y_val, y_pred, zero_division=0)
            prec = precision_score(y_val, y_pred, zero_division=0)
            rec = recall_score(y_val, y_pred, zero_division=0)
            auc = roc_auc_score(y_val, y_prob[:, 1]) if len(np.unique(y_val)) > 1 else 0.0
            ap = average_precision_score(y_val, y_prob[:, 1]) if len(np.unique(y_val)) > 1 else 0.0
            brier = brier_score_loss(y_val, y_prob[:, 1])

            fold_results.append({
                "f1": round(f1, 4), "precision": round(prec, 4),
                "recall": round(rec, 4), "auc_roc": round(auc, 4),
                "avg_precision": round(ap, 4), "brier": round(brier, 4),
            })

        pathway_metrics[col] = {
            "display_name": display_name,
            "folds": fold_results,
            "mean_f1": round(np.mean([f["f1"] for f in fold_results]), 4),
            "mean_precision": round(np.mean([f["precision"] for f in fold_results]), 4),
            "mean_recall": round(np.mean([f["recall"] for f in fold_results]), 4),
            "mean_auc": round(np.mean([f["auc_roc"] for f in fold_results]), 4),
            "mean_ap": round(np.mean([f["avg_precision"] for f in fold_results]), 4),
            "mean_brier": round(np.mean([f["brier"] for f in fold_results]), 4),
            "std_f1": round(np.std([f["f1"] for f in fold_results]), 4),
        }

    f1s = [m["mean_f1"] for m in pathway_metrics.values()]
    macro_f1 = round(np.mean(f1s), 4)

    return {
        "pathways": pathway_metrics,
        "macro_f1": macro_f1,
        "n_folds": 5,
    }
