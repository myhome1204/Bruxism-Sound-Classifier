import keras
from keras import backend as K
from keras.losses import KLDivergence


class KLDivergenceRegularizer(keras.regularizers.Regularizer):
    def __init__(self, weight, target=0.1):
        self.weight = weight
        self.target = target
        self.kl = KLDivergence()  

    def __call__(self, inputs):
        mean_activities = K.mean(inputs, axis=0)
        return self.weight * (
            self.kl(self.target, mean_activities) +
            self.kl(1.0 - self.target, 1.0 - mean_activities)
        )

