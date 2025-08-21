import tensorflow as tf
# from keras.layers import TFSMLayer
from src.models.cnn1d_ae_embedding import Conv1DAutoEncoder
from src.models.cnn2d_ae_spectrogram import Conv2DAutoEncoder
from src.models.mlp_ae_embedding import EmbeddingMLPAutoEncoder
from src.models.mlp_ae_spectrogram import LogmelMLPAutoEncoder
import logging

MODEL_NAME = {
    'conv1d_embed' :Conv1DAutoEncoder() ,
    'conv2d_logmel' : Conv2DAutoEncoder(),
    'mlp_logmel' : LogmelMLPAutoEncoder(),
    'mlp_embed' : EmbeddingMLPAutoEncoder()
}

def train(model_name,
          train_data,
          val_data,
          callbacks,
          loss_fn='mse',
          optimizer='adam',
          metrics=['accuracy'],
          epochs=100,
          batch_size=16,
          verbose=1):
    
    logger = logging.getLogger(__name__)

    model_name = model_name.strip()
    if model_name not in MODEL_NAME:
        logger.error(f"[ERROR] '{model_name}'은 지원하지 않는 모델입니다.")
        raise ValueError(f"지원하지 않는 모델 이름입니다: {model_name}. "
                         f"가능한 옵션: {list(MODEL_NAME.keys())}")
    
    # yamnet_model = tf.saved_model.load('models/yamnet-tensorflow2-yamnet-v1')

    autoencoder_model = MODEL_NAME[model_name]


    logger.info("Train 시작....")

    autoencoder_model.compile(
        optimizer=optimizer,
        loss=loss_fn,
        metrics=metrics
    )

    history = autoencoder_model.fit(
        train_data,
        validation_data=val_data,
        epochs=epochs,
        callbacks=callbacks,
        batch_size=batch_size,
        verbose=verbose
    )
    return autoencoder_model , history