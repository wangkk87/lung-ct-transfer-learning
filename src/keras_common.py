import os; os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np, tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
def class_weights(y, K=3):
    w = len(y) / (K * np.bincount(y, minlength=K)); return {k: float(w[k]) for k in range(K)}
def augmenter():
    return keras.Sequential([layers.RandomFlip("horizontal"), layers.RandomRotation(0.04),
                             layers.RandomTranslation(0.05, 0.05), layers.RandomZoom(0.1)], name="augment")
