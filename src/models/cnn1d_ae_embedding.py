# from .regularizers import KLDivergenceRegularizer
from keras.layers import Input,Dropout,Conv1D,MaxPooling1D,UpSampling1D,GaussianNoise
import tensorflow as tf
from keras import regularizers

# class Conv1DAutoEncoder(tf.keras.Model):
#     # AutoEncoder 총 파라미터 수 : 47,249
#     def __init__(self):
#         super(Conv1DAutoEncoder, self).__init__()
#         self.kldivergenceRegularizer = KLDivergenceRegularizer(weight=0.01)
#         # 23,824
#         self.encoder = tf.keras.Sequential([
#             Input(shape=(1024, 1)),  # (time_steps, features)
#             # Conv1D: 3x1x1x64 + 64  =  256
#             Conv1D(64, 3, padding='same', activation='relu'),
#             # BatchNorm: 128 x 2 = 256
#             BatchNormalization(), # 1024 → 512
#             MaxPooling1D(2),  

#             # Conv1D: (3 × 1 x 64 ) x 64 + 64 = 16448
#             Conv1D(64, 3, padding='same', activation='relu'),
#             # BatchNorm: 64×2 = 128
#             BatchNormalization(), # 512 → 256
#             MaxPooling1D(2), 

#             # Conv1D: (3 × 1 x 64 ) x 32 + 32 = 6176
#             Conv1D(32, 3, padding='same', activation='relu'),
#             # BatchNorm: 32 x 2 = 64
#             BatchNormalization(), # 256 → 128
#             MaxPooling1D(2),  

#             # Conv1D: (3 × 1 x 32 ) x 32 + 32 = 3104
#             Conv1D(32, 3, padding='same', activation='relu'),
#             # BatchNorm: 32 x 2 = 64
#             BatchNormalization(),
#             MaxPooling1D(2),  # 128 → 64

#             Dropout(0.3),
#             # Conv1D: (3 × 1 x 32 ) x 16 + 16 = 1552 
#             Conv1D(16,3,padding='same', activation='relu',activity_regularizer=self.kldivergenceRegularizer), # 64,16
#         ])
#         # 23,425
#         self.decoder = tf.keras.Sequential([
#             # Conv1D : (16×3×32) + 32 = 1,536 + 32 = 1,568
#             Conv1D(32, 3, padding='same', activation='relu'), 
#             Dropout(0.3),
#             UpSampling1D(2),  # 64 → 128
#             # Conv1D: (32×3×32) + 32 = 3,072 + 32 = 3,104
#             Conv1D(32, 3, padding='same', activation='relu'),
#             Dropout(0.3),
#             UpSampling1D(2), # 128 → 256
#             # Conv1D: (32×3×64) + 64 = 6,144 + 64 = 6,208
#             Conv1D(64, 3, padding='same', activation='relu'),
#             Dropout(0.3),
#             UpSampling1D(2), # 256 → 512
#             # Conv1D: (64×3×64) + 64 = 12,288 + 64 = 12,352
#             Conv1D(64, 3, padding='same', activation='relu'),
#             UpSampling1D(2),  # 512 → 1024
#             # Conv1D: (64×3×1) + 1 = 192 + 1 = 193
#             Conv1D(1, 3, padding='same', activation=None)  # 채널 수 1로 복원. 1024,1 
#         ])

#     def call(self, x):
#         z = self.encoder(x)

#         self.add_loss(self.kldivergenceRegularizer(z))

#         x_hat = self.decoder(z)

#         return x_hat


class Conv1DAutoEncoder(tf.keras.Model):
    def __init__(self, latent_channels=2, noise_std=0.05, l2w=1e-4, l1z=1e-4):
        super().__init__()
        reg_w = regularizers.l2(l2w)

        # Encoder: 1024 -> 512 -> 256 -> 128 (강병목)
        self.encoder = tf.keras.Sequential([
            Input(shape=(1024, 1)),
            GaussianNoise(noise_std),

            Conv1D(32, 1, padding='same', activation='relu', kernel_regularizer=reg_w),
            MaxPooling1D(2),  # 512

            Conv1D(16, 1, padding='same', activation='relu', kernel_regularizer=reg_w),
            MaxPooling1D(2),  # 256

            Conv1D(latent_channels, 1, padding='same', activation='relu',
                   activity_regularizer=regularizers.l1(l1z)),
            MaxPooling1D(2),  # 128
            Dropout(0.2),
        ])

        # Decoder: 128 -> 256 -> 512 -> 1024
        self.decoder = tf.keras.Sequential([
            Conv1D(latent_channels, 1, padding='same', activation='relu'),
            UpSampling1D(2),  # 256

            Conv1D(16, 1, padding='same', activation='relu'),
            UpSampling1D(2),  # 512

            Conv1D(32, 1, padding='same', activation='relu'),
            UpSampling1D(2),  # 1024

            Conv1D(1, 1, padding='same', activation=None),  
        ])

        

    def call(self, x, training=False):
        z = self.encoder(x, training=training)
        x_hat = self.decoder(z, training=training)
        return x_hat