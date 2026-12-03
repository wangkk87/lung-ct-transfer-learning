import sys, json, numpy as np; sys.path.insert(0, sys.argv[1])
from PIL import Image
from sklearn.decomposition import PCA
from softmax_numpy import SoftmaxRegression
from splits import make_folds; from metrics import compute
d = np.load(sys.argv[2]); y = d["y"]; g = np.load(sys.argv[3])
X = np.array([np.asarray(Image.fromarray(x).resize((64, 64)), dtype=np.float32).ravel()/255. for x in d["X"]])
out = {}
for prot in ["random", "grouped"]:
    folds = make_folds(y, g, prot); res = []; oof = np.zeros((len(y), 3))
    for tr, te in folds:
        pca = PCA(100, random_state=42).fit(X[tr]); Ztr, Zte = pca.transform(X[tr]), pca.transform(X[te])
        mu, sd = Ztr.mean(0), Ztr.std(0); Ztr = (Ztr-mu)/sd; Zte = (Zte-mu)/sd
        m = SoftmaxRegression().fit(Ztr, y[tr]); P = m.predict_proba(Zte); oof[te] = P; res.append(compute(y[te], P))
    out[prot] = dict(folds=res, oof=oof.tolist())
    print(prot, {k: f"{np.mean([r[k] for r in res]):.3f}±{np.std([r[k] for r in res]):.3f}" for k in ["acc","macro_f1","rec_benign","rec_malignant","auc"]})
json.dump(out, open(sys.argv[4], "w"))
