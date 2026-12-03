"""Figures describing the data: example slices and slice-similarity evidence for leakage."""
import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, sys.argv[1]); from groups import slice_vectors
BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
d = np.load(sys.argv[2]); X, y = d["X"], d["y"]; out = sys.argv[3]
names = ["Normal", "Benign", "Malignant"]; rng = np.random.default_rng(3)
fig, ax = plt.subplots(3, 4, figsize=(3.4, 2.75))
for k in range(3):
    ii = np.flatnonzero(y == k); pick = [ii[10], ii[11], ii[len(ii)//2], ii[-5]]
    for j, p in enumerate(pick):
        a = ax[k, j]; a.imshow(X[p], cmap="gray"); a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values(): s.set_visible(False)
        if j == 0: a.set_ylabel(names[k], fontsize=8)
plt.subplots_adjust(wspace=0.04, hspace=0.04, left=0.08, right=1, top=1, bottom=0)
fig.savefig(f"{out}/fig_examples.pdf", bbox_inches="tight"); fig.savefig(f"{out}/fig_examples.png", dpi=200, bbox_inches="tight")
S = slice_vectors(X); cons, rnd = [], []
for k in range(3):
    ii = np.flatnonzero(y == k); cons += list(np.sum(S[ii[:-1]] * S[ii[1:]], 1))
    for _ in range(1000): a, b = rng.choice(ii, 2, replace=False); rnd.append(S[a] @ S[b])
fig, ax = plt.subplots(figsize=(3.4, 1.8)); bins = np.linspace(0, 1, 41)
ax.hist(rnd, bins, color=ORANGE, alpha=0.85, label="Random pairs, same class", edgecolor="white", linewidth=0.5)
ax.hist(cons, bins, color=BLUE, alpha=0.85, label="Consecutively numbered files", edgecolor="white", linewidth=0.5)
ax.set_xlabel("Pearson correlation between two slices (64x64)"); ax.set_ylabel("Number of pairs")
ax.legend(frameon=False, loc="upper left"); ax.grid(axis="y", color="#e8e7e2", linewidth=0.5); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(f"{out}/fig_similarity.pdf"); fig.savefig(f"{out}/fig_similarity.png", dpi=200)
print("consecutive median", np.median(cons), "random median", np.median(rnd))
