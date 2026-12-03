"""Small CNN trained from random initialization (no pretraining); isolates the value of transfer.
Design notes from tuning on one random-split fold:
 * geometric augmentation (rotation/shift/zoom) kept training accuracy near 0.7, so none is used;
 * without BatchNorm the network learned too slowly; with BatchNorm and a constant LR the test
   predictions swung strongly between epochs, so BN momentum is 0.9 and the LR follows a cosine
   decay to zero, which lets weights and BN running statistics settle before evaluation."""
from keras_common import keras, layers
def build(mean, var, steps, size=128, K=3):
    inp = keras.Input((size, size, 1)); x = layers.Normalization(mean=mean, variance=var)(inp)
    for f in [16, 32, 64, 128]:
        x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization(momentum=0.9)(x); x = layers.ReLU()(x); x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x); x = layers.Dropout(0.3)(x)
    m = keras.Model(inp, layers.Dense(K, activation="softmax")(x))
    lr = keras.optimizers.schedules.CosineDecay(1e-3, decay_steps=steps)
    m.compile(keras.optimizers.Adam(lr), "sparse_categorical_crossentropy", metrics=["accuracy"]); return m
