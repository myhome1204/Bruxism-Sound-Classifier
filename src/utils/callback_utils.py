from keras.callbacks import EarlyStopping,ModelCheckpoint , ReduceLROnPlateau , CSVLogger
import logging
import tensorflow as tf
import mlflow
from keras import backend as K
import numpy as np
from keras.optimizers.schedules import LearningRateSchedule

def get_callbacks(monitor = 'val_loss',mode ='auto' ,verbose = 0 ,
                  early_stop_min_delta = 0.0,learning_rate_min_delta=0.0001,
                  early_stop_patience = 5,learning_rate_patience = 4,
                check_file_path  = None ,csv_file_path = None):
    logger = logging.getLogger(__name__)

    if not check_file_path or not csv_file_path:
        logger.error("check_file_path,csv_file_path 경로를 확인해주세요.")
        raise ValueError("ModelCheckpoint 경로(check_file_path)는 필수입니다.")
    early_stop_callback = EarlyStopping(
    monitor=monitor, min_delta=early_stop_min_delta, patience=early_stop_patience, verbose=verbose, mode=mode,
    baseline=None, restore_best_weights=True
    )

    model_checkpoint_callback = ModelCheckpoint(
    check_file_path, monitor=monitor, verbose=verbose, save_best_only=True,
    save_weights_only=False, mode=mode, save_freq='epoch', options=None
    )

    learning_rate_callback = ReduceLROnPlateau(
    monitor=monitor, factor=0.1, patience=learning_rate_patience, verbose=verbose, mode=mode,
    min_delta=learning_rate_min_delta, cooldown=0, min_lr=0
    )
    csv_logger_callback = CSVLogger(csv_file_path,append = True)

    mlflow_metric_logger_callback  = MlflowMetricLogger()
    return [early_stop_callback,model_checkpoint_callback,learning_rate_callback,csv_logger_callback,mlflow_metric_logger_callback]
 

# mlflow로 모델의 epoch가 끝날때 마다 train_loss ,val_loss ,trian_acc, train_loss 를 보려고함 
# class MlflowMetricLogger(tf.keras.callbacks.Callback):
#     def on_epoch_end(self, epoch, logs=None):
#         if logs is None:
#             return
#         lr = float(K.get_value(self.model.optimizer.lr))
#         if lr !=None:
#           mlflow.log_metric("learning_rate", lr, step=epoch)

#         mlflow.log_metric("train_loss", logs.get("loss"), step=epoch)

#         mlflow.log_metric("val_loss", logs.get("val_loss"), step=epoch)

#         mlflow.log_metric("train_accuracy", logs.get("accuracy"), step=epoch)

#         mlflow.log_metric("val_accuracy", logs.get("val_accuracy"), step=epoch)




class MlflowMetricLogger(tf.keras.callbacks.Callback):

    def _safe_float(self, v):
        try:
            if v is None:
                return None
            v = float(v)
            if not np.isfinite(v):
                return None
            return v
        except Exception:
            return None

    def _current_lr(self):
        opt = self.model.optimizer
        # TF 버전에 따라 lr 또는 learning_rate가 있을 수 있음
        lr_obj = getattr(opt, "learning_rate", None)
        if lr_obj is None:
            lr_obj = getattr(opt, "lr", None)
        if lr_obj is None:
            return None

        # 스케줄이면 현재 step으로 평가
        if isinstance(lr_obj, LearningRateSchedule):
            step = int(K.get_value(opt.iterations))
            return self._safe_float(lr_obj(step).numpy())
        # 변수/상수면 값 추출
        try:
            return self._safe_float(K.get_value(lr_obj))
        except Exception:
            return self._safe_float(lr_obj)

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        lr = self._current_lr()
        if lr is not None:
            mlflow.log_metric("learning_rate", lr, step=epoch)

        mapping = {
            "loss":        "train_loss",
            "mse":         "train_mse",
            "mae":         "train_mae",
            "accuracy":    "train_accuracy",   # 분류일 때만 존재
        }
        for k_src, k_dst in mapping.items():
            v = self._safe_float(logs.get(k_src))
            if v is not None:
                mlflow.log_metric(k_dst, v, step=epoch)

        # 3) 검증 지표
        val_mapping = {
            "val_loss":     "val_loss",
            "val_mse":      "val_mse",
            "val_mae":      "val_mae",
            "val_accuracy": "val_accuracy",    # 분류일 때만 존재
        }
        
        for k_src, k_dst in val_mapping.items():
            v = self._safe_float(logs.get(k_src))
            if v is not None:
                mlflow.log_metric(k_dst, v, step=epoch)