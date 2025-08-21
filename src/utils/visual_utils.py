import os
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Dict, Optional

def _compute_f1_at_threshold(errors_b, errors_n, thr, positive='bruxism') -> Tuple[float, float, float, Dict[str,int]]:
    """
    positive이 'bruxism'이면 pred = (error <= thr) 가 양성.
    positive이 'non_bruxism'이면 pred = (error >  thr) 가 양성.
    """
    b = np.asarray(errors_b).ravel()
    n = np.asarray(errors_n).ravel()

    y_true = np.concatenate([np.ones_like(b), np.zeros_like(n)])  # 1=bruxism, 0=non
    errs   = np.concatenate([b, n])

    if positive == 'bruxism':
        y_pred = (errs <= thr).astype(int)
    else:  # positive == 'non_bruxism'
        y_pred = (errs > thr).astype(int)

    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 0.0 if (precision + recall) == 0 else (2 * precision * recall) / (precision + recall)

    return f1, precision, recall, {"tp": tp, "fp": fp, "tn": tn, "fn": fn}

def _best_threshold_by_f1(errors_b, errors_n, positive='bruxism') -> Tuple[float, Dict[str, float]]:
    """모든 후보(인접 값 중간점)를 훑어 최대 F1을 주는 threshold 반환."""
    b = np.asarray(errors_b).ravel()
    n = np.asarray(errors_n).ravel()
    errs = np.sort(np.unique(np.concatenate([b, n])))

    # 후보: 인접값 중간점 + 양 끝 약간 확장
    if len(errs) == 1:
        cand = [errs[0]]
    else:
        mids = (errs[:-1] + errs[1:]) * 0.5
        pad_lo = errs[0] - 1e-8
        pad_hi = errs[-1] + 1e-8
        cand = np.concatenate([[pad_lo], mids, [pad_hi]])

    best = {"thr": None, "f1": -1, "precision": 0.0, "recall": 0.0}
    for t in cand:
        f1, p, r, _ = _compute_f1_at_threshold(b, n, t, positive=positive)
        if f1 > best["f1"]:
            best.update({"thr": float(t), "f1": float(f1), "precision": float(p), "recall": float(r)})
    return best["thr"], best

def plot_recon_error_summary(
    bruxism_errors,
    non_bruxism_errors,
    threshold: Optional[float] = None,
    bins: int = 40,
    save_path: Optional[str] = None,
    model_name: Optional[str] = None,
    positive: str = 'bruxism',
    log_x: bool = False,
) -> Dict[str, float]:
    """
    - 두 분포 히스토그램(비율) 중첩
    - threshold가 없으면 F1 최대가 되는 임계값을 자동 탐색해서 표시
    - F1/Precision/Recall을 텍스트로 주석
    - 반환: 사용 임계값과 지표들
    """
    save_path = os.path.join(save_path,"recon_error_dist.png")
    b = np.asarray(bruxism_errors).ravel()
    n = np.asarray(non_bruxism_errors).ravel()

    # 음수 에러 보호(있다면 0으로 클리핑)
    b = np.clip(b, 0, None)
    n = np.clip(n, 0, None)

    # 자동 threshold 산출
    auto_thr, best = _best_threshold_by_f1(b, n, positive=positive)
    use_thr = float(auto_thr if threshold is None else threshold)
    f1, precision, recall, counts = _compute_f1_at_threshold(b, n, use_thr, positive=positive)

    # 공통 bin
    xmin, xmax = float(min(b.min(), n.min())), float(max(b.max(), n.max()))
    if xmin == xmax:
        xmax = xmin + 1e-6
    bin_edges = np.linspace(xmin, xmax, bins + 1)

    plt.figure(figsize=(12, 5))
    # 비율 히스토그램
    plt.hist(b, bins=bin_edges, weights=np.ones_like(b)/len(b),
             alpha=0.6, label=f"Bruxism (n={len(b)})", edgecolor="none")
    plt.hist(n, bins=bin_edges, weights=np.ones_like(n)/len(n),
             alpha=0.6, label=f"Non-bruxism (n={len(n)})", edgecolor="none")

    # 임계선
    plt.axvline(use_thr, ls="--", lw=2, label=f"Threshold = {use_thr:.4f}")

    # 제목/라벨
    title = f"{model_name or ''} Reconstruction Error Distribution".strip()
    plt.title(title)
    plt.xlabel("Reconstruction Error" + (" (log scale)" if log_x else ""))
    plt.ylabel("Fraction of samples")
    plt.legend(loc="best")
    plt.tight_layout()

    if log_x:
        plt.xscale("log")

    # 결과 텍스트 박스
    txt = (f"positive = {positive}\n"
           f"F1 = {f1:.3f} (at thr={use_thr:.4f})\n"
           f"Precision = {precision:.3f}, Recall = {recall:.3f}\n"
           f"TP={counts['tp']}, FP={counts['fp']}, TN={counts['tn']}, FN={counts['fn']}")
    # plt.gca().text(0.99, 0.95, txt, ha="right", va="top", transform=plt.gca().transAxes,
    #                bbox=dict(boxstyle="round", facecolor="white", alpha=0.7))
    # 결과 텍스트 박스 (오른쪽 아래)
    plt.text(
        0.98, 0.02,
        f"F1: {f1:.3f}\nPrecision: {precision:.3f}\nRecall: {recall:.3f}",
        transform=plt.gca().transAxes,  # 축 좌표계 사용 (0~1)
        ha='right', va='bottom',
        fontsize=10,
        bbox=dict(facecolor='white', alpha=0.7, edgecolor='none')
    )

    # 저장
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.close()

    return {
        "threshold_used": use_thr,
        "auto_threshold_max_f1": float(auto_thr),
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        **counts
    }
