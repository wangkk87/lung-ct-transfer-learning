import sys, json, numpy as np; sys.path.insert(0, sys.argv[1])
import tensorflow as tf; tf.config.threading.set_intra_op_parallelism_threads(2); tf.keras.utils.set_random_seed(42)
from PIL import Image
from cnn_small import build; from keras_common import class_weights
from splits import make_folds; from metrics import compute
d = np.load(sys.argv[2]); y = d["y"]; g = np.load(sys.argv[3]); EPOCHS = 20
X = np.array([np.asarray(Image.fromarray(x).resize((128, 128)), dtype=np.float32) for x in d["X"]])[..., None]
out = {}
for prot in ["random", "grouped"]:
    res = []; oof = np.zeros((len(y), 3)); hist = []
    for i, (tr, te) in enumerate(make_folds(y, g, prot)):
        tf.keras.utils.set_random_seed(42 + i); m = build(X[tr].mean(), X[tr].var(), steps=EPOCHS * int(np.ceil(len(tr) / 32)))
        h = m.fit(X[tr], y[tr], epochs=EPOCHS, batch_size=32, class_weight=class_weights(y[tr]), verbose=0)
        P = m.predict(X[te], verbose=0); oof[te] = P; res.append(compute(y[te], P)); hist.append(h.history["loss"])
        print(prot, i, f"acc={res[-1]['acc']:.3f} f1={res[-1]['macro_f1']:.3f}", flush=True)
    out[prot] = dict(folds=res, oof=oof.tolist(), loss=hist)
    json.dump(out, open(sys.argv[4], "w"))
