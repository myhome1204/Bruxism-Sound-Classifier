import numpy as np
from typing import Optional, Dict, Any, Tuple
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, confusion_matrix,
    roc_curve, precision_recall_curve
)
import os, pickle
import numpy as np
from typing import List, Optional, Tuple
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
from src.utils.path_utils import path 
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf 
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.base import clone


def _load_array_from_pkls(pkl_paths: List[str], key_name: str) -> np.ndarray:
    arr = []
    for p in pkl_paths:
        p = path(p)
        with open(p, "rb") as f:
            obj = pickle.load(f)
        # obj: {id: {"embedding":..., "log_mel":...}, ...} 가정
        for _, feat in obj.items():
            if key_name in feat:
                arr.append(feat[key_name])
    return np.asarray(arr)



# ---- 비이갈이 분할(양성 테스트 비율에 맞추기) ----
def split_neg_to_match_pos_ratio(
    X_pos_tr: np.ndarray,
    X_pos_te: np.ndarray,
    X_neg_all: np.ndarray,
    seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    test_ratio = len(X_pos_te) / (len(X_pos_tr) + len(X_pos_te))
    X_neg_tr, X_neg_te = train_test_split(
        X_neg_all, test_size=test_ratio, shuffle=True, random_state=seed
    )
    return X_neg_tr, X_neg_te

# ---- 최종: X_train/test, y_train/test 만들기 ----
def build_train_test_for_baseline(
    pos_train_pkls: List[str],
    pos_test_pkls:  List[str],
    neg_all_pkls:   List[str],
    feature_type:   str = "embedding",  # "embedding" or "logmel"
    seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    key = "log_mel" if feature_type.lower() == "logmel" else "embedding"

    X_pos_tr = _load_array_from_pkls(pos_train_pkls, key)
    X_pos_te = _load_array_from_pkls(pos_test_pkls,  key)
    X_neg_all = _load_array_from_pkls(neg_all_pkls,  key)

    
    print(f"X_pos_tr : {len(X_pos_tr)}")
    print(f"X_pos_te : {len(X_pos_te)}")   
    print(f"X_neg_all : {len(X_neg_all)}")


    X_neg_tr, X_neg_te = split_neg_to_match_pos_ratio(X_pos_tr, X_pos_te, X_neg_all, seed)

    y_pos_tr = np.ones(len(X_pos_tr), dtype=int)
    y_pos_te = np.ones(len(X_pos_te), dtype=int)
    y_neg_tr = np.zeros(len(X_neg_tr), dtype=int)
    y_neg_te = np.zeros(len(X_neg_te), dtype=int)

    X_train = np.vstack([X_pos_tr, X_neg_tr])
    y_train = np.concatenate([y_pos_tr, y_neg_tr])
    X_test  = np.vstack([X_pos_te, X_neg_te])
    y_test  = np.concatenate([y_pos_te, y_neg_te])

    X_train, y_train = shuffle(X_train, y_train, random_state=seed)
    X_test,  y_test  = shuffle(X_test,  y_test,  random_state=seed)
    return X_train, X_test, y_train, y_test



def fit_eval(model, X_tr, y_tr, X_te, y_te, name = 'model',
             return_cm=False,plot= False) -> Dict[str, Any]:
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)

    # 확률/점수
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_te)[:, 1]
    elif hasattr(model, "decision_function"):
        y_score = model.decision_function(X_te)
    else:
        y_score = None

    acc = accuracy_score(y_te, y_pred)
    f1  = f1_score(y_te, y_pred)
    res = {"name": name, "acc": acc, "f1": f1}

    if y_score is not None and len(np.unique(y_te)) == 2:
        auc = roc_auc_score(y_te, y_score)
        res["auc"] = auc

    if return_cm:
        cm = confusion_matrix(y_te, y_pred)
        res["cm"] = cm
    if plot:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))

        # Confusion Matrix
        sns.heatmap(confusion_matrix(y_te, y_pred), annot=True, fmt="d", cmap="Blues", ax=axes[0])
        axes[0].set_title(f"{name} - Confusion Matrix")
        axes[0].set_xlabel("Predicted")
        axes[0].set_ylabel("True")

        # ROC Curve
        if y_score is not None:
            fpr, tpr, _ = roc_curve(y_te, y_score)
            axes[1].plot(fpr, tpr, label=f"AUC={res.get('auc',0):.3f}")
            axes[1].plot([0,1], [0,1], linestyle="--", color="gray")
            axes[1].set_title("ROC Curve")
            axes[1].set_xlabel("False Positive Rate")
            axes[1].set_ylabel("True Positive Rate")
            axes[1].legend()

            # Precision-Recall Curve
            prec, rec, _ = precision_recall_curve(y_te, y_score)
            axes[2].plot(rec, prec)
            axes[2].set_title("Precision-Recall Curve")
            axes[2].set_xlabel("Recall")
            axes[2].set_ylabel("Precision")

        plt.tight_layout()
        plt.show()
    return res





def flatten_2d(X):
    X = np.asarray(X)
    return X.reshape(X.shape[0], -1)



def train_eval_cnn_tf(
    model,
    X_train, y_train,
    X_test,  y_test,
    epochs=20, batch_size=32, val_split=0.2,
    class_weight=None,  # 예: {0:1.0, 1:1.5}
    early_stop_patience=5,
    lr_reduce_patience=3,
    verbose=1,
    name = 'cnn',
    plot = True
):
    """
    X_*: (N, T, F) 또는 (N, T, F, 1)  -> 자동으로 채널축 추가
    y_*: (N,) 0/1 또는 (N,1) 0/1. (one-hot 아님)
    model: sigmoid(1) 또는 softmax(2) 출력 모두 지원
    """

    # 채널 축 맞추기
    if X_train.ndim == 3:
        X_train = X_train[..., None]
    if X_test.ndim == 3:
        X_test = X_test[..., None]

    # 콜백
    cbs = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_auc", mode="max",
            patience=early_stop_patience, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_auc", mode="max",
            factor=0.5, patience=lr_reduce_patience, min_lr=1e-6, verbose=verbose
        )
    ]

    # 학습
    hist = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=val_split,
        class_weight=class_weight,
        callbacks=cbs,
        verbose=verbose
    )

    # 예측 점수/라벨
    y_prob = model.predict(X_test, batch_size=batch_size, verbose=0)
    # 출력 형태 처리: (N,1) sigmoid 또는 (N,2) softmax
    if y_prob.ndim == 2 and y_prob.shape[1] == 2:      # softmax
        y_score = y_prob[:, 1]
        y_pred  = (y_score >= 0.5).astype(int)
    else:                                              # sigmoid
        y_score = y_prob.reshape(-1)
        y_pred  = (y_score >= 0.5).astype(int)

    # 지표
    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred)
    res = {"acc": acc, "f1": f1}

    # AUC는 양측 클래스 모두 존재할 때만
    if len(np.unique(y_test)) == 2:
        try:
            auc = roc_auc_score(y_test, y_score)
            res["auc"] = auc
        except Exception:
            pass

    # 혼동행렬
    res["cm"] = confusion_matrix(y_test, y_pred)

    # 학습 로그도 필요하면 반환
    res["history"] = hist.history

    cm = confusion_matrix(y_test, y_pred)
    res["cm"] = cm

    if plot:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))

        # Confusion Matrix
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0])
        axes[0].set_title(f"{name} - Confusion Matrix")
        axes[0].set_xlabel("Predicted")
        axes[0].set_ylabel("True")

        # ROC Curve
        if y_score is not None and len(np.unique(y_test)) == 2:
            fpr, tpr, _ = roc_curve(y_test, y_score)
            axes[1].plot(fpr, tpr, label=f"AUC={res.get('auc', 0):.3f}")
            axes[1].plot([0, 1], [0, 1], linestyle="--", color="gray")
            axes[1].set_title("ROC Curve")
            axes[1].set_xlabel("False Positive Rate")
            axes[1].set_ylabel("True Positive Rate")
            axes[1].legend()

            # Precision-Recall Curve
            prec, rec, _ = precision_recall_curve(y_test, y_score)
            axes[2].plot(rec, prec)
            axes[2].set_title("Precision-Recall Curve")
            axes[2].set_xlabel("Recall")
            axes[2].set_ylabel("Precision")

        plt.tight_layout()
        plt.show()

    return res



def cross_validate_model(model, X, y, n_splits=5, groups=None, random_state=42, return_per_fold=False):
    """
    model: sklearn 분류기(가능하면 Pipeline 포함: scaler/pca/clf)
    X, y: numpy arrays
    groups: 화자/세션 등 그룹 분할이 필요하면 전달 (None이면 StratifiedKFold)
    """
    if groups is None:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        split_iter = splitter.split(X, y)
    else:
        splitter = GroupKFold(n_splits=n_splits)
        split_iter = splitter.split(X, y, groups=groups)

    accs, f1s, aucs = [], [], []
    per_fold = []

    for tr_idx, te_idx in split_iter:
        X_tr, X_te = X[tr_idx], X[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]

        clf = clone(model)            # ← 매 fold마다 새 모델
        clf.fit(X_tr, y_tr)

        y_pred = clf.predict(X_te)

        # 점수 추출
        y_score = None
        if hasattr(clf, "predict_proba"):
            try:
                y_score = clf.predict_proba(X_te)[:, 1]
            except Exception:
                y_score = None
        if y_score is None and hasattr(clf, "decision_function"):
            try:
                y_score = clf.decision_function(X_te)
            except Exception:
                y_score = None

        # 지표
        acc = accuracy_score(y_te, y_pred)
        f1  = f1_score(y_te, y_pred)
        accs.append(acc); f1s.append(f1)

        if y_score is not None and len(np.unique(y_te)) == 2:
            try:
                auc = roc_auc_score(y_te, y_score)
                aucs.append(auc)
            except Exception:
                pass

        if return_per_fold:
            per_fold.append({"acc": acc, "f1": f1, "auc": auc if 'auc' in locals() else None})

    summary = {
        "acc_mean": np.mean(accs), "acc_std": np.std(accs),
        "f1_mean":  np.mean(f1s),  "f1_std":  np.std(f1s),
    }
    if aucs:
        summary.update({"auc_mean": np.mean(aucs), "auc_std": np.std(aucs)})
    if return_per_fold:
        summary["per_fold"] = per_fold
    return summary