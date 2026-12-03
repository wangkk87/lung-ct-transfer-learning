"""Usage: python run_transfer.py SRC DATA.npz GROUPS.npy WEIGHTS_DIR BACKBONE OUT.json CACHE_DIR [--no-finetune]"""
import sys, os, json, time, gc, numpy as np; sys.path.insert(0, sys.argv[1])
import tensorflow as tf; tf.keras.utils.set_random_seed(42)
from transfer import load_backbone, split, batched, finetune_model, fit_two_stage
from softmax_numpy import SoftmaxRegression
from keras_common import class_weights
from splits import make_folds; from metrics import compute
_, src, data, gpath, wdir, name, outp, cache = sys.argv[:8]; do_ft = "--no-finetune" not in sys.argv
d = np.load(data); X, y = d["X"], d["y"]; g = np.load(gpath); N = len(y)
base = load_backbone(name, wdir); bottom, top = split(base, name)
cf = f"{cache}/{name}_mid.npz"
if os.path.exists(cf): c = np.load(cf); M, Mf = c["M"], c["Mf"]
else:
    t0 = time.time(); M = batched(bottom, X, name); Mf = batched(bottom, X, name, flip=True)
    np.savez(cf, M=M, Mf=Mf); print(f"cached bottom features {M.shape} in {time.time()-t0:.0f}s", flush=True)
from keras_common import keras, layers
pooled = keras.Model(top.input, layers.GlobalAveragePooling2D()(top.output))
gap = lambda Z: np.concatenate([pooled.predict(Z[i:i+128].astype(np.float32), batch_size=16, verbose=0) for i in range(0, len(Z), 128)])
F, Ff = gap(M), gap(Mf)
out = json.load(open(outp)) if os.path.exists(outp) else {}   # resume support
for prot in ["random", "grouped"]:
    folds = make_folds(y, g, prot); R = {"frozen": [], "finetuned": []}; O = {"frozen": np.zeros((N, 3)), "finetuned": np.zeros((N, 3))}; L = []
    if prot in out:                                  # restore finished folds
        for k in R:
            if k in out[prot]: R[k] = out[prot][k]["folds"]; O[k] = np.array(out[prot][k]["oof"])
        L = out[prot].get("ft_loss", [])
    for i, (tr, te) in enumerate(folds):
        if i < len(R["frozen"]) and (not do_ft or i < len(R["finetuned"])): continue
        # Stage 1: frozen features + NumPy softmax head (train on original + flipped)
        Ftr = np.concatenate([F[tr], Ff[tr]]); ytr2 = np.concatenate([y[tr], y[tr]])
        mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
        P = SoftmaxRegression(lr=0.1, epochs=800, lam=1e-2).fit((Ftr-mu)/sd, ytr2).predict_proba((F[te]-mu)/sd)
        O["frozen"][te] = P; R["frozen"].append(compute(y[te], P))
        msg = f"{prot} fold{i} frozen acc={R['frozen'][-1]['acc']:.3f} f1={R['frozen'][-1]['macro_f1']:.3f}"
        if do_ft:
            tf.keras.utils.set_random_seed(100 + i); t0 = time.time()
            model, t = finetune_model(top)
            L.append(fit_two_stage(model, t, np.concatenate([M[tr], Mf[tr]]), Ftr, ytr2, class_weights(y[tr])))
            P = model.predict(M[te].astype(np.float32), verbose=0, batch_size=16)
            O["finetuned"][te] = P; R["finetuned"].append(compute(y[te], P))
            msg += f" | finetuned acc={R['finetuned'][-1]['acc']:.3f} f1={R['finetuned'][-1]['macro_f1']:.3f} ({time.time()-t0:.0f}s)"
            if prot == "grouped" and i == 0: model.save(f"{cache}/{name}_ft_grouped_fold0.keras"); np.save(f"{cache}/test_idx_grouped_fold0.npy", te)
        print(msg, flush=True)
        if do_ft: del model, t
        keras.backend.clear_session(); gc.collect()
        out[prot] = {k: dict(folds=R[k], oof=O[k].tolist()) for k in R if R[k]}; out[prot]["ft_loss"] = L
        json.dump(out, open(outp, "w"))                # checkpoint after every fold
    out[prot] = {k: dict(folds=R[k], oof=O[k].tolist()) for k in R if R[k]}; out[prot]["ft_loss"] = L
    json.dump(out, open(outp, "w"))
