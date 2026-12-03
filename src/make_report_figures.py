"""Results table (LaTeX), model-comparison chart, confusion matrices and Grad-CAM figure.
Usage: python make_report_figures.py SRC CACHE RESULTS FIGURES"""
import sys, os, json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
src, cache, res, figs = sys.argv[1:5]; sys.path.insert(0, src)
from sklearn.metrics import confusion_matrix
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e8e7e2"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
d = np.load(f"{cache}/data224.npz"); y = d["y"]
rows = [("softmax_numpy", None, "NumPy softmax (scratch)"), ("cnn_small", None, "Small CNN (scratch)"),
        ("resnet50", "frozen", "ResNet50, frozen"), ("resnet50", "finetuned", "ResNet50, fine-tuned"),
        ("efficientnetb0", "frozen", "EfficientNet-B0, frozen"), ("efficientnetb0", "finetuned", "EfficientNet-B0, fine-tuned")]
R = {}
for f, regime, label in rows:
    p = f"{res}/{f}.json"
    if not os.path.exists(p): continue
    j = json.load(open(p))
    for prot in ["random", "grouped"]:
        if prot not in j: continue
        e = j[prot] if regime is None else j[prot].get(regime)
        if e: R[(label, prot)] = e
labels = [r[2] for r in rows if (r[2], "grouped") in R]
ms = lambda e, k: (np.mean([x[k] for x in e["folds"]]), np.std([x[k] for x in e["folds"]]))
# LaTeX table
L = []
for lab in labels:
    for prot in ["random", "grouped"]:
        e = R[(lab, prot)]; c = [ms(e, k) for k in ["acc", "macro_f1", "rec_benign", "rec_malignant", "auc"]]
        L.append((lab if prot == "random" else "", prot.capitalize(), " & ".join(f"{m:.3f}$\\pm${s:.3f}" for m, s in c)))
with open(f"{res}/table.tex", "w") as fh:
    for lab, prot, vals in L: fh.write(f"{lab} & {prot} & {vals} \\\\\n")
print(open(f"{res}/table.tex").read())
# grouped vs random macro-F1 chart (horizontal bars, dumbbell style)
fig, ax = plt.subplots(figsize=(3.4, 0.36 * len(labels) + 0.6)); yy = np.arange(len(labels))[::-1]
for i, lab in enumerate(labels):
    (mr, sr), (mg, sg) = ms(R[(lab, "random")], "macro_f1"), ms(R[(lab, "grouped")], "macro_f1")
    ax.plot([mg, mr], [yy[i]] * 2, color="#c3c2b7", linewidth=2, zorder=1)
    ax.errorbar(mr, yy[i], xerr=sr, fmt="o", color=BLUE, ms=6, capsize=2, elinewidth=1, zorder=3, mec="white", mew=1.5, label="Random (image-level) CV" if i == 0 else None)
    ax.errorbar(mg, yy[i], xerr=sg, fmt="s", color=ORANGE, ms=6, capsize=2, elinewidth=1, zorder=3, mec="white", mew=1.5, label="Grouped (patient-level) CV" if i == 0 else None)
    ax.text(mg - 0.03, yy[i] + 0.22, f"{mg:.2f}", ha="center", fontsize=7, color=INK)
ax.set_yticks(yy); ax.set_yticklabels(labels); ax.set_xlim(0.3, 1.02); ax.set_xlabel("Macro F1 (mean over 5 folds; bars: 1 s.d.)")
ax.grid(axis="x", color=GRID, linewidth=0.5); ax.set_axisbelow(True)
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, fontsize=6.5, handletextpad=0.2, columnspacing=0.8)
fig.tight_layout(); fig.savefig(f"{figs}/fig_f1.pdf", bbox_inches="tight"); fig.savefig(f"{figs}/fig_f1.png", dpi=200, bbox_inches="tight")
# confusion matrices (out-of-fold, grouped) for best scratch and best transfer model
best = max([l for l in labels if "fine-tuned" in l or "frozen" in l] or labels, key=lambda l: ms(R[(l, "grouped")], "macro_f1")[0])
pick = ["Small CNN (scratch)", best]; names = ["Norm.", "Ben.", "Mal."]
fig, axs = plt.subplots(1, 2, figsize=(3.4, 1.75))
for a, lab in zip(axs, pick):
    P = np.array(R[(lab, "grouped")]["oof"]); C = confusion_matrix(y, P.argmax(1)); Cn = C / C.sum(1, keepdims=True)
    a.imshow(Cn, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3): a.text(j, i, f"{C[i, j]}", ha="center", va="center", fontsize=7, color="white" if Cn[i, j] > 0.55 else INK)
    a.set_xticks(range(3)); a.set_xticklabels(names, fontsize=6.5); a.set_yticks(range(3)); a.set_yticklabels(names, fontsize=6.5)
    a.set_title(lab.replace(" (scratch)", ""), fontsize=7.5); a.set_xlabel("Predicted", fontsize=7)
    for s in a.spines.values(): s.set_visible(False)
axs[0].set_ylabel("True", fontsize=7); fig.tight_layout()
fig.savefig(f"{figs}/fig_cm.pdf", bbox_inches="tight"); fig.savefig(f"{figs}/fig_cm.png", dpi=200, bbox_inches="tight")
json.dump({"best_transfer": best}, open(f"{res}/best.json", "w")); print("best:", best)
