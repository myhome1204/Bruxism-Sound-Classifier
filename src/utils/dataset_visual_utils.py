import numpy as np
from sklearn.cluster import KMeans
import os, pickle, re
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
import umap
import hdbscan
from sklearn.metrics import pairwise_distances
from typing import Dict, List, Optional
import seaborn as sns

def load_features_from_pickle(pkl_path, use='embedding'):
    """
    use: 'embedding' or 'logmel'
    반환: X (N, D), filenames (N,)
    """
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)

    X = []
    filenames = []
    for rel_path, feats in data.items():
        if use == 'embedding':
            x = np.asarray(feats['embedding']).reshape(-1)       # (1024,)
        elif use == 'logmel':
            x = np.asarray(feats['log_mel']).reshape(-1)         # (96*64,)
        else:
            raise ValueError("use must be 'embedding' or 'logmel'")
        X.append(x)
        filenames.append(rel_path)
    X = np.stack(X, axis=0)
    return X, np.array(filenames)



def visualize_kmeans_clusters(input_dir,n_clusters = 2):
    X,filenames =  load_features_from_pickle(pkl_path = input_dir)
    kmeans_cluster = KMeans(n_clusters=n_clusters,random_state=42)
    labels = kmeans_cluster.fit_predict(X)
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    color_dict = {0: 'red', 1: 'blue', 2: 'green', 3: 'orange', 4: 'purple'}
    plt.figure(figsize=(8, 6))
    for cluster in range(n_clusters):
        cluster_points = X_pca[labels == cluster]
        plt.scatter(cluster_points[:, 0], cluster_points[:, 1],
                    c=color_dict[cluster], label=f'Cluster {cluster}', alpha=0.7)

    plt.title("KMeans Clustering on YAMNet Embeddings (PCA Reduced)")
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    unique, counts = np.unique(labels, return_counts=True)
    
    for u, c in zip(unique, counts):
        print(f"Label {u}: {c}개")
    return filenames,labels



def standardize_for_viz(X):
    sc = StandardScaler()
    return sc.fit_transform(X)



def run_hdbscan_on_pickle(
    pkl_path: str,
    use: str = 'embedding',             # 'embedding' or 'logmel'
    min_cluster_size: int = 30,
    min_samples: int | None = None,
    n_components_pca: int = 50,
    metric: str | None = None,          # None이면 use에 맞춰 자동 선택               
):
    """
    반환 딕셔너리 키:
      - X: (N, D) 원본 피처 (flatten)
      - filenames: (N,) 파일명 배열
      - Xs: 표준화된 피처
      - Z: PCA 저차원 좌표 (시각화/클러스터링 입력)
      - labels: HDBSCAN 라벨 (-1=노이즈)
      - probs: HDBSCAN cluster membership strength (0~1)
      - core_idx: 라벨!=-1인 인덱스
      - noise_idx: 라벨==-1인 인덱스
      - model: fitted HDBSCAN 객체 (추가 속성 접근용)
      - scaler, pca: 전처리 객체 (재사용/재현성)
    """

    # assert loader_fn is not None, "loader_fn에 load_features_from_pickle 함수를 전달하세요."

    # 1) 데이터 로드
    X, filenames = load_features_from_pickle(pkl_path, use=use)
    
    # 2) 표준화 , 정규화
    Xs = standardize_for_viz(X)

    # 3) PCA로 안정화(차원 축소)
    n_components_pca = min(n_components_pca, Xs.shape[1])
    pca = PCA(n_components=n_components_pca, random_state=42).fit(Xs)
    Z_all = pca.transform(Xs)

    #시각화용 
    Z2 = PCA(n_components=2, random_state=42).fit_transform(Xs)

    # metric 자동 선택
    if metric is None:
        metric = 'cosine' if use == 'embedding' else 'euclidean'


    # cosine은 버전/백엔드에 따라 직접 거리행렬을 만들어 precomputed로 넣는 게 안전
    if metric == 'cosine':
        D = pairwise_distances(Z_all, metric='cosine').astype(np.float64)
        np.fill_diagonal(D, 0.0)
        # NaN/Inf 방어
        if not np.isfinite(D).all():
            # 비유한 값 치환(아주 드물지만 보호)
            D[~np.isfinite(D)] = np.nanmax(D[np.isfinite(D)])
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric='precomputed'
        ).fit(D)
    else:
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric=metric
        ).fit(Z_all)

    labels = clusterer.labels_                # -1 = noise
    probs  = clusterer.probabilities_         # 0~1, 군집 소속 확신도
    core_idx  = np.where(labels != -1)[0]
    noise_idx = np.where(labels == -1)[0]

    return {
        "X": X,
        "filenames": filenames,
        "Xs": Xs,
        "Z": Z2,
        "labels": labels,
        "probs": probs,
        "core_idx": core_idx,
        "noise_idx": noise_idx,
        "model": clusterer,
        "pca": pca,
    }

def select_high_confidence_core(labels, probs, threshold: float = 0.7):
    """
    -1(노이즈)가 아니면서, probabilities_가 threshold 이상인 인덱스만 남깁니다.
    """
    labels = np.asarray(labels)
    probs  = np.asarray(probs)
    keep = (labels != -1) & (probs >= threshold)
    return np.where(keep)[0]


def plot_pca_core_vs_noise_from_arrays(Z, labels, probs=None, prob_threshold=0.7, title="HDBSCAN on PCA(2D)"):
    """
    Z: (N, 2) 또는 (N, K) 저차원 좌표(보통 PCA 2D)
    labels: (N,) HDBSCAN 라벨 (-1=noise)
    probs: (N,) HDBSCAN probabilities_ (0~1). 없으면 None
    prob_threshold: 확신도 임계값(색 강조용)
    """
    Z = np.asarray(Z)
    labels = np.asarray(labels)
    is_core = labels != -1

    plt.figure(figsize=(7, 6))
    # noise
    plt.scatter(Z[~is_core, 0], Z[~is_core, 1], c='lightgray', s=8, label='noise (-1)', alpha=0.5)
    # core
    plt.scatter(Z[is_core, 0], Z[is_core, 1], c='tab:blue', s=10, label='core', alpha=0.7)

    if probs is not None:
        probs = np.asarray(probs)
        hc = (labels != -1) & (probs >= prob_threshold)
        if hc.any():
            plt.scatter(Z[hc, 0], Z[hc, 1], c='crimson', s=14,
                        label=f'high-conf core (p ≥ {prob_threshold})', alpha=0.9)

    plt.legend()
    plt.title(title)
    plt.tight_layout()
    plt.show()


def plot_clusters_2d(
    Z: np.ndarray,
    labels: np.ndarray,
    title: str = "Clusters (noise excluded)",
    show_noise: bool = False,
    pca_if_needed: bool = True,
    random_state: int = 42,
) -> Dict[str, object]:
    """
    HDBSCAN 결과(labels)에서 noise(-1)를 제외하고 군집별로 색상 분리해 시각화.
    - Z: (N,2) 혹은 (N,D) 좌표. 2D가 아니면 PCA로 2D로 축소(pca_if_needed=True일 때).
    - labels: (N,) 정수 라벨 배열. -1은 noise.
    - show_noise: True면 회색으로 noise도 함께 표시.
    반환: {
        'n_clusters': int,                  # noise 제외한 군집 개수
        'cluster_sizes': Dict[int, int],    # 각 라벨의 샘플 수
        'cluster_indices': Dict[int, np.ndarray],  # 각 라벨의 인덱스들
    }
    """
    Z = np.asarray(Z)
    labels = np.asarray(labels)

    # Z가 2차원이 아니면 PCA로 2D로 축소
    if Z.ndim != 2 or Z.shape[1] != 2:
        if not pca_if_needed:
            raise ValueError("Z must be (N,2) when pca_if_needed=False.")
        if PCA is None:
            raise ImportError("sklearn이 필요합니다. `pip install scikit-learn`")
        pca = PCA(n_components=2, random_state=random_state)
        Z = pca.fit_transform(Z)

    # 군집 통계
    uniq = np.unique(labels)
    uniq_wo_noise = [c for c in uniq if c != -1]
    cluster_sizes = {c: int(np.sum(labels == c)) for c in uniq_wo_noise}
    cluster_indices = {c: np.where(labels == c)[0] for c in uniq_wo_noise}
    n_clusters = len(uniq_wo_noise)

    print(f"[군집 개수] (noise 제외): {n_clusters}")
    if n_clusters == 0:
        print("→ 유효한 군집이 없습니다. 파라미터(min_cluster_size, min_samples) 조정이 필요합니다.")
    else:
        print("[군집별 샘플 수]:", dict(sorted(cluster_sizes.items(), key=lambda x: x[0])))

    # 팔레트 (필요 시 반복)
    cmap = plt.get_cmap("tab20")
    colors = [cmap(i % 20) for i in range(max(1, n_clusters))]

    plt.figure(figsize=(7, 6))

    # noise 표시 (원하면)
    if show_noise and (-1 in uniq):
        nz = Z[labels == -1]
        if len(nz) > 0:
            plt.scatter(nz[:, 0], nz[:, 1], c="lightgray", s=10, label="noise (-1)", alpha=0.5)

    # 군집별 산점도
    for i, c in enumerate(sorted(uniq_wo_noise)):
        idx = cluster_indices[c]
        plt.scatter(Z[idx, 0], Z[idx, 1], s=14, alpha=0.85, label=f"cluster {c} (n={len(idx)})", color=colors[i])

    plt.title(title)
    plt.xlabel("PC 1 / dim 1")
    plt.ylabel("PC 2 / dim 2")
    if n_clusters > 0 or show_noise:
        plt.legend(loc="best", fontsize=9, frameon=True)
    plt.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.show()

    return {
        "n_clusters": n_clusters,
        "cluster_sizes": cluster_sizes,
        "cluster_indices": cluster_indices,
    }


def plot_hdbscan_clusters(Z, labels, probs, plot_kwds=None, title="HDBSCAN Clusters"):
    """
    Z: (N,2) 좌표 (예: PCA나 UMAP 2D 결과)
    labels: (N,) HDBSCAN cluster labels (-1 = noise)
    probs: (N,) HDBSCAN membership probabilities (0~1)
    plot_kwds: plt.scatter 옵션 dict (e.g. {'s':5, 'alpha':0.8})
    """
    Z = np.asarray(Z)
    labels = np.asarray(labels)
    probs = np.asarray(probs)

    # 클러스터 개수
    n_clusters = labels[labels >= 0].max() + 1 if np.any(labels >= 0) else 0
    palette = sns.color_palette("tab20", n_clusters)

    # 점별 색상 (prob 확신도 = 채도)
    cluster_colors = [
        sns.desaturate(palette[l], p) if l >= 0 else (0.5, 0.5, 0.5)
        for l, p in zip(labels, probs)
    ]

    if plot_kwds is None:
        plot_kwds = {'s': 8, 'alpha': 0.8}

    plt.figure(figsize=(7,6))
    plt.scatter(Z[:,0], Z[:,1], c=cluster_colors, **plot_kwds)

    # --- 범례 추가 ---
    from collections import Counter
    counts = Counter(labels)

    handles = []
    for lab, count in sorted(counts.items()):
        if lab == -1:
            color = (0.5,0.5,0.5)
            label_txt = f"Noise (-1): {count}"
        else:
            color = palette[lab % len(palette)]
            label_txt = f"Cluster {lab}: {count}"
        handles.append(plt.Line2D([0],[0], marker='o', color='w',
                                  markerfacecolor=color, markersize=8, label=label_txt))

    plt.legend(handles=handles, loc='upper right', frameon=True)
    # -----------------

    plt.title(title)
    plt.tight_layout()
    plt.show()