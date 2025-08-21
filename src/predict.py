import numpy as np
import logging
logger = logging.getLogger(__name__)




# def get_predictions(model, test_dataset):
#     inputs = []
#     preds = []

#     for x, _ in test_dataset:  # 입력만 가져옴
#         y_pred = model.predict(x)
#         inputs.append(x)
#         preds.append(y_pred)

#     inputs = np.concatenate(inputs, axis=0)
#     preds = np.concatenate(preds, axis=0)
#     return inputs, preds


# def evaluate_reconstruction_error(model, test_dataset, model_type):
#     x, preds = get_predictions(model, test_dataset)
#     errors = []
#     if model_type == 'embed':
#         errors = np.mean((x - preds) ** 2, axis=1)  # shape: (num_samples,)
#     elif model_type == 'logmel':
#         errors = np.mean((x - preds) ** 2, axis=(1, 2))  # shape: (num_samples,)
#     else:
#         logger.error(f"Unknown model type: {model_type}")
#         raise ValueError(f"Unknown model type: {model_type}")

#     return np.mean(errors), np.std(errors), errors



# def f1_score(errors, labels, threshold):
#     return 


def _to_numpy(x):
    return x.numpy() if hasattr(x, "numpy") else x

def _match_channel_dim(x, preds):
    """
    x, preds의 마지막 채널축(=1)을 서로 맞춘다.
    예) (B,96,64,1) vs (B,96,64) -> preds에 채널축 추가
        (B,1024,1)   vs (B,1024)  -> preds에 채널축 추가
    """
    x = _to_numpy(x)
    preds = _to_numpy(preds)

    # (B,H,W) <-> (B,H,W,1)
    if x.ndim == 4 and preds.ndim == 3:
        preds = np.expand_dims(preds, axis=-1)
    elif x.ndim == 3 and preds.ndim == 4 and preds.shape[-1] == 1:
        preds = np.squeeze(preds, axis=-1)

    # (B,L,1) <-> (B,L)
    if x.ndim == 3 and x.shape[-1] == 1 and preds.ndim == 2:
        preds = np.expand_dims(preds, axis=-1)
    elif x.ndim == 2 and preds.ndim == 3 and preds.shape[-1] == 1:
        preds = np.squeeze(preds, axis=-1)

    return x, preds

def _per_sample_mse(x, y):
    """배치축(0)을 제외한 모든 축 평균 MSE -> (B,)"""
    if x.shape != y.shape:
        raise ValueError(f"shape mismatch: x={x.shape}, y={y.shape}")
    axes = tuple(range(1, x.ndim))  # (1,2,3) 또는 (1,2) 또는 (1,)
    return np.mean((x - y) ** 2, axis=axes)

def get_predictions(model, test_dataset):
    """
    test_dataset가 x만 내거나 (x, y)를 내는 상황 모두 대응.
    """
    inputs, preds = [], []
    for batch in test_dataset:
        x = batch[0] if isinstance(batch, (list, tuple)) else batch
        y_pred = model.predict(x, verbose=0)
        inputs.append(_to_numpy(x))
        preds.append(_to_numpy(y_pred))
    inputs = np.concatenate(inputs, axis=0)
    preds  = np.concatenate(preds,  axis=0)
    return inputs, preds

def evaluate_reconstruction_error(model, test_dataset, model_name):
    """
    model_name 예: 'mlp_embed', 'conv2d_logmel' 등.
    입력/출력 모양이 (B,1024)/(B,1024,1) 또는 (B,96,64)/(B,96,64,1)이어도
    채널축을 맞춘 뒤 배치당 MSE를 공통 방식으로 계산한다.
    """
    # 1) 예측
    x, preds = get_predictions(model, test_dataset)

    # 2) 채널축 정렬
    x, preds = _match_channel_dim(x, preds)

    # 3) 안전 체크 (embed/logmel 타입 확인만; 계산은 공통)
    model_type = model_name.split('_')[1] if '_' in model_name else ''
    if model_type not in ('embed', 'logmel'):
        logger.warning(f"Unknown model type token in '{model_name}', proceeding with generic MSE.")

    # 4) 배치별 MSE
    errors = _per_sample_mse(x, preds)   # shape: (B,)

    # 5) 요약 통계 반환
    return float(errors.mean()), float(errors.std()), errors
def f1_score(errors, labels, threshold):
    """
    errors: (N,) 재구성 에러
    labels: (N,) 0/1 정답 (1=양성/이갈이 등)
    threshold: 에러 임계값. errors > threshold 를 1로 예측
    """
    errors = _to_numpy(errors).reshape(-1)
    labels = _to_numpy(labels).astype(int).reshape(-1)

    y_pred = (errors > threshold).astype(int)

    tp = int(np.sum((y_pred == 1) & (labels == 1)))
    fp = int(np.sum((y_pred == 1) & (labels == 0)))
    tn = int(np.sum((y_pred == 0) & (labels == 0)))
    fn = int(np.sum((y_pred == 0) & (labels == 1)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    if (precision + recall) == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return f1, precision, recall, tp, fp, tn, fn
