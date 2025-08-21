from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
import numpy as np
import tensorflow as tf
from keras import layers, models

def _common_steps(pca_dim=0, with_mean=False, with_std=True, seed=42):
    steps = [("scaler", StandardScaler(with_mean=with_mean, with_std=with_std))]
    if pca_dim and pca_dim > 0:
        steps.append(("pca", PCA(n_components=pca_dim, random_state=seed)))
    return steps

def make_logreg(pca_dim=50, C=1.0, balanced=True, seed=42,
                with_mean=False, with_std=True):
    steps = _common_steps(pca_dim, with_mean=with_mean, with_std=with_std, seed=seed)
    steps.append(("clf", LogisticRegression(
        max_iter=2000,
        class_weight="balanced" if balanced else None,
        C=C, n_jobs=-1
    )))
    return Pipeline(steps)

def make_knn(pca_dim=50, k=5, metric="euclidean",
             with_mean=False, with_std=True, seed=42):
    steps = _common_steps(pca_dim, with_mean=with_mean, with_std=with_std, seed=seed)
    steps.append(("clf", KNeighborsClassifier(n_neighbors=k, metric=metric)))
    return Pipeline(steps)

def make_svm_linear(pca_dim=0, C=1.0, balanced=False, seed=42,
                    with_mean=False, with_std=True, probability=True):
    steps = _common_steps(pca_dim, with_mean=with_mean, with_std=with_std, seed=seed)
    steps.append(("clf", SVC(
        kernel="linear", C=C, probability=probability,
        class_weight="balanced" if balanced else None, random_state=seed
    )))
    return Pipeline(steps)

def make_svm_rbf(pca_dim=50, C=1.0, gamma="scale", balanced=False, seed=42,
                 with_mean=False, with_std=True, probability=True):
    steps = _common_steps(pca_dim, with_mean=with_mean, with_std=with_std, seed=seed)
    steps.append(("clf", SVC(
        kernel="rbf", C=C, gamma=gamma, probability=probability,
        class_weight="balanced" if balanced else None, random_state=seed
    )))
    return Pipeline(steps)





def build_small_cnn(input_shape, dropout=0.3, lr=1e-3):
    """
    input_shape: (T, F, 1)  예) (96, 64, 1)
    반환: compiled tf.keras.Model (binary classification)
    """
    inputs = layers.Input(shape=input_shape)
    x = inputs
    # Block 1
    x = layers.Conv2D(32, (3,3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPool2D((2,2))(x)
    x = layers.Dropout(dropout)(x)
    # Block 2
    x = layers.Conv2D(64, (3,3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPool2D((2,2))(x)
    x = layers.Dropout(dropout)(x)
    # Head
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = models.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss="binary_crossentropy",
                  metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])
    return model