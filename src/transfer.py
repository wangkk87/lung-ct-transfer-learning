"""Transfer learning with ImageNet-pretrained backbones (Keras applications).

Stage 1 (frozen features): global-average-pooled backbone features feed a softmax classifier
(the from-scratch NumPy implementation in softmax_numpy.py).
Stage 2 (partial fine-tuning): the backbone is split at CUT. The bottom part stays frozen, so its
output is computed once and cached; the top blocks plus a new head are then trained on the cached
tensors. This is equivalent to fine-tuning only the top blocks, at a fraction of the CPU cost.
BatchNorm layers stay frozen (inference mode), the usual practice for small datasets."""
from keras_common import keras, layers, tf
import numpy as np
BACKBONES = {
    "efficientnetb0": dict(fn=keras.applications.EfficientNetB0, prep=lambda x: x,  # rescales internally
                           weights="efficientnetb0_notop.h5", cut="block6a_expand_conv",
                           last_conv="top_activation"),
    "resnet50": dict(fn=keras.applications.ResNet50, prep=keras.applications.resnet50.preprocess_input,
                     weights="resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5", cut="conv5_block1_1_conv",
                     last_conv="conv5_block3_out"),
}
def load_backbone(name, weights_dir, size=224):
    b = BACKBONES[name]; m = b["fn"](include_top=False, weights=None, input_shape=(size, size, 3))
    m.load_weights(f"{weights_dir}/{b['weights']}"); return m
def to_rgb(Xgray, name):
    return BACKBONES[name]["prep"](np.repeat(Xgray[..., None].astype(np.float32), 3, axis=-1))
def split(base, name):
    mid = base.get_layer(BACKBONES[name]["cut"]).input
    return keras.Model(base.input, mid), keras.Model(mid, base.output)   # bottom, top (shared weights)
def batched(f, X, name, bs=16, chunk=128, flip=False, dtype=np.float16):
    """Run model f over X in chunks (graph-mode predict), storing results in a preallocated array."""
    out = None
    for i in range(0, len(X), chunk):
        xb = X[i:i+chunk][:, :, ::-1] if flip else X[i:i+chunk]
        r = f.predict(to_rgb(xb, name), batch_size=bs, verbose=0).astype(dtype)
        if out is None: out = np.empty((len(X),) + r.shape[1:], dtype)
        out[i:i+len(r)] = r
    return out
def finetune_model(top, K=3, dropout=0.3):
    """Fresh copy of the top blocks (pretrained weights) + new head."""
    t = keras.models.clone_model(top); t.set_weights(top.get_weights())
    inp = keras.Input(t.input_shape[1:]); x = t(inp, training=False)   # BN in inference mode
    x = layers.GlobalAveragePooling2D()(x); x = layers.Dropout(dropout)(x)
    return keras.Model(inp, layers.Dense(K, activation="softmax")(x)), t
class Batches(keras.utils.PyDataset):
    """Feeds shuffled float32 batches from a (possibly float16) array without copying it whole."""
    def __init__(self, M, y, cw, bs=32, seed=0):
        super().__init__(); self.M, self.y, self.bs = M, y, bs
        self.w = np.array([cw[k] for k in range(len(cw))], np.float32)[y]
        self.rng = np.random.default_rng(seed); self.order = self.rng.permutation(len(y))
    def __len__(self): return int(np.ceil(len(self.y) / self.bs))
    def __getitem__(self, i):
        j = np.sort(self.order[i*self.bs:(i+1)*self.bs])
        return self.M[j].astype(np.float32), self.y[j], self.w[j]
    def on_epoch_end(self): self.order = self.rng.permutation(len(self.y))
def fit_two_stage(model, t, Mtr, Ftr, ytr, cw, head_epochs=30, ft_epochs=6, lr_head=1e-3, lr_ft=1e-4):
    """Stage A: train the new head with the backbone frozen. Since the frozen top's pooled output is
    fixed, this is done directly on the cached pooled features Ftr (identical result, far cheaper).
    Stage B: unfreeze the top blocks (BatchNorm stays frozen) and train end-to-end with a 10x smaller LR."""
    dense = model.layers[-1]
    h = keras.Sequential([keras.Input(Ftr.shape[1:]), layers.Dropout(0.3), layers.Dense(dense.units, activation="softmax")])
    h.compile(keras.optimizers.Adam(lr_head), "sparse_categorical_crossentropy")
    h1 = h.fit(Ftr, ytr, epochs=head_epochs, batch_size=32, class_weight=cw, verbose=0, shuffle=True)
    dense.set_weights(h.layers[-1].get_weights())
    t.trainable = True
    for l in t.layers:
        if isinstance(l, layers.BatchNormalization): l.trainable = False
    model.compile(keras.optimizers.Adam(lr_ft), "sparse_categorical_crossentropy")
    h2 = model.fit(Batches(Mtr, ytr, cw), epochs=ft_epochs, verbose=0)   # class weights as sample weights
    return dict(head=h1.history["loss"], finetune=h2.history["loss"])
def gradcam(model, t, name, M, cls):
    """Grad-CAM on the last conv feature map of the fine-tuned top blocks."""
    conv = t.get_layer(BACKBONES[name]["last_conv"]).output
    inner = keras.Model(t.input, [conv, t.output])
    head = model.layers[2:]                                   # GAP -> Dropout -> Dense
    with tf.GradientTape() as tape:
        A, out = inner(M, training=False); tape.watch(A)
        x = out
        for l in head: x = l(x, training=False)
        score = tf.gather(x, cls, axis=1, batch_dims=0) if np.ndim(cls) == 0 else tf.reduce_sum(x * tf.one_hot(cls, x.shape[-1]), 1)
    G = tape.gradient(score, A); w = tf.reduce_mean(G, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(w * A, -1)).numpy()
    return cam / (cam.max(axis=(1, 2), keepdims=True) + 1e-8), x.numpy()
