import tensorflow as tf
from keras.layers import Input,Dense,BatchNormalization,Dropout,Flatten,Reshape,GaussianNoise
from tensorflow.keras import Model, regularizers
# from .regularizers import KLDivergenceRegularizer

# class LogmelMLPAutoEncoder(tf.keras.Model):
#     def __init__(self, latent_dim=32):
#         super(LogmelMLPAutoEncoder, self).__init__()
#         self.kldivergenceRegularizer = KLDivergenceRegularizer(weight=0.01)
#         # Encoder
#         self.encoder = tf.keras.Sequential([
#             Input(shape=(96, 64)),             # Input shape → Flatten: 6144
#             Flatten(),                         # 6144
#             Dense(128, activation='relu'),     # (6144+1) * 128 = 786,560
#             BatchNormalization(),              # 2 * 128 = 256
#             Dropout(0.3),
#             Dense(64, activation='relu'),      # (128+1) * 64 = 8256
#             BatchNormalization(),              # 2 * 64 = 128
#             Dropout(0.3,seed=42),
#             Dense(latent_dim, activation='relu',activity_regularizer=self.kldivergenceRegularizer)  # (64+1) * 32 = 2080
#         ])
#         # Decoder
#         self.decoder = tf.keras.Sequential([
#             Dense(64, activation='relu'),      # (32+1) * 64 = 2112
#             BatchNormalization(),              # 2 * 64 = 128
#             Dropout(0.3,seed=42),
#             Dense(128, activation='relu'),     # (64+1) * 128 = 8320
#             BatchNormalization(),              # 2 * 128 = 256
#             Dropout(0.3,seed=42),
#             Dense(6144, activation='sigmoid'), # (128+1) * 6144 = 791,424
#             Reshape((96, 64))
#         ])

        
#     def call(self, x):
#         z = self.encoder(x)
#         x_hat = self.decoder(z)
#         return x_hat
    

class LogmelMLPAutoEncoder(Model):
    """
    입력: (96, 64)  [log-mel, 0~1 스케일 아님]
    - latent_dim: 병목 크기(권장 4~16; 기본 8)
    - noise_std : 입력 디노이징 노이즈 표준편차
    - l2w      : 가중치 L2
    - l1z      : 잠재 활성 L1 (sparsity)
    - use_batchnorm: BN 사용 여부
    """
    def __init__(self, latent_dim=4, noise_std=0.05,
                 l2w=1e-4, l1z=5e-4, use_batchnorm=True):
        super().__init__()
        reg_w = regularizers.l2(l2w)
        reg_z = regularizers.l1(l1z)
        BN = (lambda: BatchNormalization()) if use_batchnorm else (lambda: tf.identity)

        # ----- Encoder -----
        inp = Input(shape=(96, 64), name="input")
        x = Flatten()(inp)                         # 6144
        x = GaussianNoise(noise_std, name="gn")(x)

        x = Dense(256, activation='relu', kernel_regularizer=reg_w)(x)
        if use_batchnorm: x = BN()(x)
        x = Dropout(0.2)(x)

        x = Dense(64, activation='relu', kernel_regularizer=reg_w)(x)
        if use_batchnorm: x = BN()(x)
        x = Dropout(0.2)(x)

        # 강한 병목
        z = Dense(latent_dim, activation='relu',
                  activity_regularizer=reg_z, name="z")(x)

        # ----- Decoder (인코더보다 약하게) -----
        x = Dense(64, activation='relu', kernel_regularizer=reg_w)(z)
        if use_batchnorm: x = BN()(x)
        x = Dropout(0.2)(x)

        x = Dense(256, activation='relu', kernel_regularizer=reg_w)(x)
        if use_batchnorm: x = BN()(x)
        x = Dropout(0.2)(x)

        # log-mel이 0~1이 아니므로 선형 출력(activation=None)
        x = Dense(6144, activation=None, name="recon")(x)
        out = Reshape((96, 64))(x)

        super().__init__(inputs=inp, outputs=out, name=f"mlp_ae_logmel_ld{latent_dim}")
    def call(self, x, training=False):
        return super().call(x, training=training)