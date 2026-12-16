"""Часть 4: кластеризация."""

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.features import CATEGORICAL, META

SEED = 42


def prepare_matrix(features: pd.DataFrame, sample_size: int = 30_000):
    """Выборка и стандартизованные числовые признаки (цель не входит)."""
    sample = features.sample(min(sample_size, len(features)), random_state=SEED).reset_index(drop=True)
    cols = [c for c in features.columns if c not in META + CATEGORICAL]
    matrix = StandardScaler().fit_transform(sample[cols].astype("float64"))
    return sample, cols, matrix


def kmeans_search(matrix, ks=range(2, 11)) -> pd.DataFrame:
    rows = []
    for k in ks:
        model = KMeans(n_clusters=k, n_init=10, random_state=SEED)
        labels = model.fit_predict(matrix)
        score = silhouette_score(matrix, labels, sample_size=min(10_000, len(matrix)), random_state=SEED)
        rows.append((k, model.inertia_, score))
    return pd.DataFrame(rows, columns=["k", "inertia", "silhouette"])


def dbscan_search(matrix, eps_values=(1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8), sample_size: int = 10_000):
    """Наименьший eps из списка, при котором доля шума не выше 20 %."""
    rng = np.random.default_rng(SEED)
    part = matrix[rng.choice(len(matrix), size=min(sample_size, len(matrix)), replace=False)]
    for eps in eps_values:
        labels = DBSCAN(eps=eps, min_samples=10, n_jobs=1).fit_predict(part)
        noise = float((labels == -1).mean())
        if noise <= 0.20:
            break
    mask = labels != -1
    n_clusters = len(set(labels[mask]))
    score = (
        silhouette_score(part[mask], labels[mask], random_state=SEED)
        if n_clusters > 1
        else np.nan
    )
    return {"eps": eps, "n_clusters": n_clusters, "noise": noise, "silhouette": score}


def fit_kmeans(matrix, k: int):
    model = KMeans(n_clusters=k, n_init=10, random_state=SEED)
    return model, model.fit_predict(matrix)


def cluster_passport(sample, cols, matrix, model, labels, top: int = 4) -> pd.DataFrame:
    """Размер, отличительные признаки (в стандартных отклонениях), медиана цели."""
    rows = []
    for k in range(model.n_clusters):
        mask = labels == k
        means = pd.Series(matrix[mask].mean(axis=0), index=cols)
        strong = means.reindex(means.abs().sort_values(ascending=False).index)[:top]
        text = "; ".join(f"{n} {'выше' if v > 0 else 'ниже'} среднего ({v:+.2f})" for n, v in strong.items())
        rows.append((k, mask.mean() * 100, text, sample.loc[mask, "fare_amount"].median()))
    return pd.DataFrame(rows, columns=["Кластер", "Размер, %", "Отличительные признаки", "Медиана цели"])


def nearest_records(sample, matrix, model, labels, n: int = 3) -> pd.DataFrame:
    distance = np.linalg.norm(matrix - model.cluster_centers_[labels], axis=1)
    order = pd.DataFrame({"cluster": labels, "distance": distance}).sort_values("distance")
    index = order.groupby("cluster").head(n).sort_values(["cluster", "distance"])
    result = sample.loc[index.index, ["fare_amount", "trip_distance", "passenger_count", "text"]]
    return result.assign(cluster=index["cluster"])


def pca_projection(matrix):
    pca = PCA(n_components=2, random_state=SEED)
    return pca.fit_transform(matrix), pca.explained_variance_ratio_
