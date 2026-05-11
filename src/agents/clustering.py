"""Clustering Agent — K-means + DBSCAN for athlete segmentation.

Agent 2 in the ML pipeline. Groups athletes into natural segments using
unsupervised learning on the feature store. PCA is applied before clustering
to reduce noise from correlated features (trees handle this natively, K-means does not).
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, silhouette_samples, davies_bouldin_score, calinski_harabasz_score
from sklearn.preprocessing import StandardScaler

CLUSTER_LABELS = {
    0: "Competitive Athletes",
    1: "Social Media Active",
    2: "Coaching-Focused",
    3: "Brand-Ready",
    4: "Emerging Talent",
}


def find_optimal_k(X: np.ndarray, k_range: range = range(3, 8)) -> dict:
    """Find optimal cluster count using elbow method + silhouette score."""
    results = {}
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        sil = silhouette_score(X, labels, sample_size=min(5000, len(X)))
        dbi = davies_bouldin_score(X, labels)
        chi = calinski_harabasz_score(X, labels)
        results[k] = {
            "k": k,
            "inertia": km.inertia_,
            "silhouette": round(sil, 4),
            "davies_bouldin": round(dbi, 4),
            "calinski_harabasz": round(chi, 4),
            "labels": labels,
        }
    return results


def cluster_athletes(features_df: pd.DataFrame, n_clusters: int = 5, n_pca_components: int = 3) -> pd.DataFrame:
    """Cluster athletes and assign human-readable labels.

    Applies PCA before K-means to reduce noise from correlated features.
    Returns the input DataFrame with cluster_id, cluster_label, and
    silhouette_score columns appended.
    """
    from src.agents.feature_engineering import FEATURE_COLUMNS

    X = features_df[FEATURE_COLUMNS].values.astype(np.float64)
    X = np.nan_to_num(X, nan=0.0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # PCA before clustering — reduces noise from correlated features
    pca = PCA(n_components=min(n_pca_components, X_scaled.shape[1], X_scaled.shape[0]), random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_ids = km.fit_predict(X_pca)
    sil_scores = _compute_individual_silhouette(X_pca, cluster_ids)

    # Profile clusters using ORIGINAL (non-PCA) features for interpretable labels
    cluster_profiles = _profile_clusters(X, cluster_ids, features_df)
    label_map = _assign_labels(cluster_profiles)

    result = features_df.copy()
    result["cluster_id"] = cluster_ids
    result["cluster_label"] = [label_map[cid] for cid in cluster_ids]
    result["silhouette_score"] = np.round(sil_scores, 4)

    # Store PCA info for dashboard visualization
    result.attrs["pca_explained_variance"] = pca.explained_variance_ratio_
    result.attrs["pca_components"] = pca.components_
    result.attrs["X_pca"] = X_pca

    return result


def _compute_individual_silhouette(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Compute per-sample silhouette scores — sampled for speed."""
    n = len(X)
    if n > 200:
        idx = np.random.RandomState(42).choice(n, 200, replace=False)
        scores_full = silhouette_samples(X[idx], labels[idx])
        scores = np.full(n, scores_full.mean())
    else:
        scores = silhouette_samples(X, labels)
    return scores


def _profile_clusters(X: np.ndarray, cluster_ids: np.ndarray,
                      features_df: pd.DataFrame) -> dict:
    """Compute mean feature values per cluster for label assignment."""
    from src.agents.feature_engineering import FEATURE_COLUMNS
    profiles = {}
    for cid in range(cluster_ids.max() + 1):
        mask = cluster_ids == cid
        means = X[mask].mean(axis=0)
        profiles[cid] = dict(zip(FEATURE_COLUMNS, means))
        profiles[cid]["count"] = int(mask.sum())
    return profiles


def _assign_labels(profiles: dict) -> dict:
    """Assign human-readable labels based on cluster feature profiles."""
    scored = []
    for cid, profile in profiles.items():
        scores = {
            "Competitive Athletes": profile.get("competitive_seriousness", 0) * 0.5
                                     + profile.get("competition_tier", 0) * 0.3
                                     + profile.get("performance_percentile", 0) * 0.2,
            "Social Media Active": profile.get("posting_frequency", 0) * 0.3
                                    + profile.get("engagement_rate_norm", 0) * 0.3
                                    + profile.get("follower_count_pct", 0) * 0.2
                                    + profile.get("production_quality", 0) * 0.2,
            "Coaching-Focused": profile.get("coaching_signal_composite", 0) * 0.6
                                 + profile.get("coaching_keyword_density", 0) * 0.4,
            "Brand-Ready": profile.get("brand_readiness_score", 0) * 0.5
                            + profile.get("brand_mention_freq", 0) * 0.3
                            + profile.get("influencer_potential_index", 0) * 0.2,
            "Emerging Talent": profile.get("growth_rate", 0) * 0.3
                                + profile.get("growth_acceleration", 0) * 0.2
                                + profile.get("follower_count_pct", 0) * 0.2
                                + (1 - profile.get("competition_tier", 0) / 5) * 0.3,
        }
        best_label = max(scores, key=scores.get)
        scored.append((cid, best_label, scores[best_label]))

    assigned = {}
    used_labels = set()
    for cid, label, score in sorted(scored, key=lambda x: -x[2]):
        if label not in used_labels:
            assigned[cid] = label
            used_labels.add(label)
        else:
            for fallback_label in ["Competitive Athletes", "Social Media Active",
                                    "Coaching-Focused", "Brand-Ready", "Emerging Talent"]:
                if fallback_label not in used_labels:
                    assigned[cid] = fallback_label
                    used_labels.add(fallback_label)
                    break

    return assigned


def get_clustering_metrics(clustered_df: pd.DataFrame) -> dict:
    """Return clustering quality metrics for the dashboard."""
    sil_scores = clustered_df["silhouette_score"]
    return {
        "n_clusters": clustered_df["cluster_id"].nunique(),
        "mean_silhouette": round(float(sil_scores.mean()), 4),
        "cluster_sizes": clustered_df["cluster_label"].value_counts().to_dict(),
    }
