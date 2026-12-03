"""Grad-CAM on held-out slices (grouped protocol, fold 0) for the fine-tuned EfficientNet-B0.
Usage: python fig_gradcam.py SRC CACHE FIGURES"""
import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
src, cache, figs = sys.argv[1:4]; sys.path.insert(0, src)
from keras_common import keras, tf
from transfer import gradcam
from PIL import Image
plt.rcParams.update({"font.family": "serif", "font.size": 7})
name = "efficientnetb0"; d = np.load(f"{cache}/data224.npz"); X, y = d["X"], d["y"]
M = np.load(f"{cache}/{name}_mid.npz")["M"]; te = np.load(f"{cache}/test_idx_grouped_fold0.npy")
model = keras.models.load_model(f"{cache}/{name}_ft_grouped_fold0.keras"); t = model.layers[1]
P = model.predict(M[te].astype(np.float32), verbose=0); pred = P.argmax(1)
names = ["Normal", "Benign", "Malignant"]; short = ["Norm.", "Ben.", "Mal."]; rng = np.random.default_rng(0); sel = []
for k in [2, 2, 1, 0]:                      # two correct malignant, one benign, one normal (correct if possible)
    ok = [i for i in np.flatnonzero((y[te] == k) & (pred == k)) if i not in sel]
    pool = ok if ok else [i for i in np.flatnonzero(y[te] == k) if i not in sel]
    sel.append(pool[len(pool) // (3 if k == 2 and len(sel) == 0 else 2)])
err = np.flatnonzero(pred != y[te])
if len(err): sel.append(err[0])
idx = te[sel]; cam, _ = gradcam(model, t, name, M[idx].astype(np.float32), y[idx])
fig, ax = plt.subplots(2, len(sel), figsize=(3.4, 1.6))
for j, (i, c) in enumerate(zip(idx, cam)):
    up = np.asarray(Image.fromarray((c * 255).astype(np.uint8)).resize((224, 224), Image.BILINEAR)) / 255.
    ax[0, j].imshow(X[i], cmap="gray"); ax[1, j].imshow(X[i], cmap="gray"); ax[1, j].imshow(up, cmap="jet", alpha=0.45)
    ax[0, j].set_title(f"True: {short[y[i]]}\nPred: {short[pred[sel[j]]]}", fontsize=5.5, linespacing=1.1)
    for a in ax[:, j]: a.set_xticks([]); a.set_yticks([]); [s.set_visible(False) for s in a.spines.values()]
plt.subplots_adjust(wspace=0.03, hspace=0.03, left=0, right=1, bottom=0, top=0.84)
fig.savefig(f"{figs}/fig_gradcam.pdf", bbox_inches="tight"); fig.savefig(f"{figs}/fig_gradcam.png", dpi=220, bbox_inches="tight")
print("selected", idx.tolist(), "true", y[idx].tolist(), "pred", pred[sel].tolist())
