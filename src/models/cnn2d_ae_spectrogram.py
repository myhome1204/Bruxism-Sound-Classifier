import tensorflow as tf
from keras.layers import Input,Conv2D,BatchNormalization,Dropout,MaxPooling2D,Conv2DTranspose,GaussianNoise
# from .regularizers import KLDivergenceRegularizer
from keras import Model, regularizers

# YAMNet 모델 로드
# yamnet_model_handle = "https://tfhub.dev/google/yamnet/1"
# yamnet_model = hub.load(yamnet_model_handle)

# class Conv2DAutoEncoder(tf.keras.Model):
#     def __init__(self):  # 47889
#         super(Conv2DAutoEncoder, self).__init__()
#         self.kldivergenceRegularizer = KLDivergenceRegularizer(weight=0.01)
#         # Encoder 23856
#         self.encoder = tf.keras.Sequential([
#             Input(shape=(96, 64, 1)),

#             # Conv2D(3x3x1x64 + 64) = 640
#             Conv2D(64, 3, padding='same', activation='relu'),
#             BatchNormalization(),  # 64 + 64 = 128
#             Dropout(0.3,seed=42),
#             MaxPooling2D(),  # (48, 32, 32)

#             # Conv2D(3x3x64x32 + 32) = 18432 + 32 = 18464
#             Conv2D(32, 3, padding='same', activation='relu'),
#             BatchNormalization(),  # 32 + 32 = 64
#             Dropout(0.3,seed=42),
#             MaxPooling2D(),  # (24, 16, 64)

#             # Conv2D(3x3x64xlatent + latent)
#             # → (3×3×32)×16 + 16 = 4624
#             Conv2D(16, 3, padding='same', activation='relu',activity_regularizer=self.kldivergenceRegularizer)
            
#         ])

#         # Decoder 24033
#         self.decoder = tf.keras.Sequential([
#             # Conv2DTranspose(latent→64): (3×3×16)×32 + 32 = 4640
#             Conv2DTranspose(32, 3, padding='same', activation='relu'),
#             BatchNormalization(),# 32 + 32 = 64
#             Dropout(0.3,seed=42),

#             # Conv2DTranspose(64→32): (3×3×32)×64 + 64 = 18496
#             Conv2DTranspose(64, 3,  padding='same', activation='relu'),
#             BatchNormalization(),#  128 + 128 = 256
#             Dropout(0.3,seed=42),

#             # 3 x 3 x 64 x 1 + 1 = 577
#             Conv2DTranspose(1, 3, padding='same', activation='sigmoid')
#         ])

#     def call(self, x):
#         z = self.encoder(x)
#         x_hat = self.decoder(z)
#         return x_hat


# class Conv2DAutoEncoder(tf.keras.Model):
#     def __init__(self):
#         super().__init__()
#         self.kldivergenceRegularizer = KLDivergenceRegularizer(weight=0.01)

#         # Encoder: 96x64 -> 48x32 -> 24x16
#         self.encoder = tf.keras.Sequential([
#             tf.keras.Input(shape=(96, 64, 1)),
#             Conv2D(64, 3, padding='same', activation='relu'),
#             BatchNormalization(),
#             Dropout(0.3, seed=42),
#             MaxPooling2D(pool_size=(2,2), padding='same'),   # 48x32

#             Conv2D(32, 3, padding='same', activation='relu'),
#             BatchNormalization(),
#             Dropout(0.3, seed=42),
#             MaxPooling2D(pool_size=(2,2), padding='same'),   # 24x16

#             Conv2D(16, 3, padding='same', activation='relu',
#                    activity_regularizer=self.kldivergenceRegularizer)  # 24x16x16
#         ])

#         # Decoder: 24x16 -> 48x32 -> 96x64
#         self.decoder = tf.keras.Sequential([
#             Conv2DTranspose(32, 3, strides=(2,2), padding='same', activation='relu'),  # 48x32
#             BatchNormalization(),
#             Dropout(0.3, seed=42),

#             Conv2DTranspose(64, 3, strides=(2,2), padding='same', activation='relu'),  # 96x64
#             BatchNormalization(),
#             Dropout(0.3, seed=42),

#             Conv2DTranspose(1, 3, padding='same', activation='sigmoid')  # 96x64x1
#         ])

#     def call(self, x, training=False):
#         z = self.encoder(x, training=training)
#         x_hat = self.decoder(z, training=training)
#         return x_hat




class Conv2DAutoEncoder(Model):
    """
    Log-Mel 입력: (96, 64, 1)
    - latent_ch: 병목 채널 수(권장 4~16)
    - noise_std: 디노이징용 입력 노이즈(0이면 비활성)
    - use_sigmoid: 입력이 0~1 스케일이면 True, 표준화면 False
    """
    def __init__(self, latent_ch=2, noise_std=0.03, l2w=1e-4, l1z=1e-4, use_sigmoid=False):
        super().__init__()
        reg_w = regularizers.l2(l2w)

        # -------- Encoder: 96x64 -> 48x32 -> 24x16 -> 12x8 --------
        inp = Input(shape=(96, 64, 1))
        x = inp
        if noise_std and noise_std > 0:
            x = GaussianNoise(noise_std, name="gn")(x)

        # stage1: 96x64 -> 48x32
        x = Conv2D(32, 3, strides=(2, 2), padding='same',
                   activation='relu', kernel_regularizer=reg_w)(x)
        x = BatchNormalization()(x)
        x = Dropout(0.2)(x)

        # stage2: 48x32 -> 24x16
        x = Conv2D(16, 3, strides=(2, 2), padding='same',
                   activation='relu', kernel_regularizer=reg_w)(x)
        # BN은 과도한 평탄화 방지 위해 여기선 생략 가능
        x = Dropout(0.2)(x)

        # stage3: 24x16 -> 12x8 (강한 병목 전 단계)
        x = Conv2D(8, 3, strides=(2, 2), padding='same',
                   activation='relu', kernel_regularizer=reg_w)(x)

        # latent: 12x8xlatent_ch  (활성 L1로 스파스 유도)
        z = Conv2D(latent_ch, 3, padding='same', activation='relu',
                   activity_regularizer=regularizers.l1(l1z), name="z")(x)

        # -------- Decoder: 12x8 -> 24x16 -> 48x32 -> 96x64 --------
        x = Conv2DTranspose(8, 3, strides=(2, 2), padding='same',
                            activation='relu')(z)          # 24x16
        x = Dropout(0.2)(x)

        x = Conv2DTranspose(16, 3, strides=(2, 2), padding='same',
                            activation='relu')(x)          # 48x32
        x = BatchNormalization()(x)

        x = Conv2DTranspose(32, 3, strides=(2, 2), padding='same',
                            activation='relu')(x)          # 96x64

        # 최종 출력
        out_act = 'sigmoid' if use_sigmoid else None
        out = Conv2DTranspose(1, 3, padding='same', activation=out_act, name="recon")(x)

        super().__init__(inputs=inp, outputs=out, name=f"conv2d_ae_logmel_ld{latent_ch}")

    def call(self, x, training=False):
        return super().call(x, training=training)