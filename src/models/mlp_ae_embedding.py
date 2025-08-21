# from .regularizers import KLDivergenceRegularizer
import tensorflow as tf
from keras.layers import Input,Dense,BatchNormalization,Dropout,Reshape,Flatten,GaussianNoise
from keras import Model, regularizers

# class EmbeddingMLPAutoEncoder(tf.keras.Model):
#     def __init__(self, latent_dim=32):
#         super(EmbeddingMLPAutoEncoder, self).__init__()
#         self.kldivergenceRegularizer = KLDivergenceRegularizer(weight=0.01)
#         # Encoder
#         self.encoder = tf.keras.Sequential([
#             Input(shape=(1024,)),              # Input: (1024, 1)
#             Flatten(),                           # → 1024
#             Dense(256, activation='relu'),       # (1024+1)*256 = 262,400
#             BatchNormalization(),                # 2*256 = 512
#             Dropout(0.3,seed=42),
#             Dense(64, activation='relu'),        # (256+1)*64 = 16,448
#             BatchNormalization(),                # 2*64 = 128
#             Dropout(0.3,seed=42),
#             Dense(latent_dim, activation='relu',activity_regularizer=self.kldivergenceRegularizer) # (64+1)*32 = 2080
#         ])

#         # Decoder
#         self.decoder = tf.keras.Sequential([
#             Dense(64, activation='relu'),        # (32+1)*64 = 2112
#             BatchNormalization(),                # 2*64 = 128
#             Dropout(0.3,seed=42),
#             Dense(256, activation='relu'),       # (64+1)*256 = 16,640
#             BatchNormalization(),                # 2*256 = 512
#             Dropout(0.3,seed=42),
#             Dense(1024, activation=None),   # (256+1)*1024 = 262,144
#             Reshape((1024, 1))
#         ])

#     def call(self, x):
#         z = self.encoder(x)
#         x_hat = self.decoder(z)
#         return x_hat

# class EmbeddingMLPAutoEncoder(tf.keras.Model):
#     def __init__(self, latent_dim=32):
#         super().__init__()
#         self.kld = KLDivergenceRegularizer(weight=0.01)
#         self.encoder = tf.keras.Sequential([
#             Input(shape=(1024,)),                 # (1024,)
#             Dense(256, activation='relu'),
#             BatchNormalization(),
#             Dropout(0.3, seed=42),
#             Dense(64, activation='relu'),
#             BatchNormalization(),
#             Dropout(0.3, seed=42),
#             Dense(latent_dim, activation='relu', activity_regularizer=self.kld),
#         ])
#         self.decoder = tf.keras.Sequential([
#             Dense(64, activation='relu'),
#             BatchNormalization(),
#             Dropout(0.3, seed=42),
#             Dense(256, activation='relu'),
#             BatchNormalization(),
#             Dropout(0.3, seed=42),
#             Dense(1024, activation=None),    
#         ])

#     def call(self, x, training=False):
#         z = self.encoder(x, training=training)
#         x_hat = self.decoder(z, training=training)
#         return x_hat
class EmbeddingMLPAutoEncoder(Model):
    """
    입력/출력: (batch, 1024)  ← 임베딩 벡터
    - latent_dim: 병목 크기 (권장 8~32)
    - noise_std:  디노이징용 입력 노이즈 (0이면 비활성)
    """
    def __init__(self, latent_dim=16, noise_std=0.05,
                 l2w=1e-4, l1z=1e-4, use_batchnorm=True):
        super().__init__()

        reg_w = regularizers.l2(l2w)                   # 가중치 L2
        reg_z = regularizers.l1(l1z)                   # 잠재 L1 (sparse)
        BN = (lambda: BatchNormalization()) if use_batchnorm else (lambda: tf.identity)

        # ----- Encoder -----
        inp = Input(shape=(1024,), name="input")
        x = inp
        if noise_std and noise_std > 0:
            x = GaussianNoise(noise_std, name="gn")(x)  # 디노이징 AE

        x = Dense(256, activation='relu', kernel_regularizer=reg_w)(x)
        if use_batchnorm: x = BN()(x)
        x = Dropout(0.2)(x)

        x = Dense(64, activation='relu', kernel_regularizer=reg_w)(x)
        if use_batchnorm: x = BN()(x)
        x = Dropout(0.2)(x)

        z = Dense(latent_dim, activation='relu',
                  activity_regularizer=reg_z, name="z")(x)   # 병목

        # ----- Decoder -----
        x = Dense(64, activation='relu', kernel_regularizer=reg_w)(z)
        if use_batchnorm: x = BN()(x)
        x = Dropout(0.2)(x)

        x = Dense(256, activation='relu', kernel_regularizer=reg_w)(x)
        if use_batchnorm: x = BN()(x)
        x = Dropout(0.2)(x)

        out = Dense(1024, activation=None, name="recon")(x)  # 임베딩은 sigmoid 불필요

        super().__init__(inputs=inp, outputs=out, name=f"mlp_ae_embed_ld{latent_dim}")

    def call(self, x, training=False):
        # Keras Functional로 구성했으니 별도 구현 없이 부모 call 사용 가능
        return super().call(x, training=training)