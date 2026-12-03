[README.md](https://github.com/user-attachments/files/35779111/README.md)
# Lung Cancer Classification from CT Slices: Transfer Learning Under Patient-Level Evaluation

Final project for DS 312 (Machine Learning), Keke Wang, Embry-Riddle Aeronautical University.

I classify chest CT slices from the IQ-OTH/NCCD dataset as **normal**, **benign** or **malignant**.
The models range from a softmax regression I wrote from scratch in NumPy, through a small CNN trained
from scratch, to ImageNet-pretrained EfficientNet-B0 and ResNet50 (used both as frozen feature
extractors and with partial fine-tuning).

The twist is in the evaluation. Each patient in this dataset contributes many slices that look
almost the same, so a random split by image puts the same patient in both training and test.
I run every model with two 5-fold cross-validation setups:

* **random**: folds are made over images (this is what most papers on this dataset do);
* **grouped**: folds are made over patient groups, so the test folds only contain patients the model has never seen.

There are no patient IDs in the dataset, so `src/groups.py` rebuilds approximate patient groups
from the file order and how similar the slices are. Comparing the two setups shows how much a
random image split inflates the scores.

## Repository layout

```
run_all.sh                  runs the whole pipeline end to end
requirements.txt
src/
  download_data.py          unzips (or downloads) the dataset into data/
  download_weights.py       downloads the ImageNet weights into weights/
  load.py, cache_data.py    loads every slice, converts to grayscale, resizes to 224x224
  groups.py, make_groups.py recovers approximate patient groups
  splits.py                 random vs grouped stratified 5-fold CV
  metrics.py                accuracy, macro F1, per-class recall, ROC-AUC, confusion matrix
  softmax_numpy.py          softmax regression implemented from scratch (NumPy, gradient descent)
  run_baseline.py           NumPy softmax regression on PCA features
  cnn_small.py, run_cnn_small.py   small CNN trained from scratch (Keras)
  transfer.py, run_transfer.py     EfficientNet-B0 / ResNet50: frozen features + partial fine-tuning
  fig_data.py, fig_gradcam.py, make_report_figures.py   figures and the results table
results_reference/          per-fold JSON results used in the report (a fresh run writes to results/)
figures/                    figures used in the report
```

## How to run

You need Python 3.10 or newer and the packages in `requirements.txt`. No GPU is needed. On my
2-core CPU with 8 GB of RAM the whole pipeline took about 2.5 hours. If `run_transfer.py` gets
interrupted, just run it again: it saves its results after every fold and picks up where it stopped.

The dataset is shared through my ERAU OneDrive:
[The IQ-OTHNCCD lung cancer dataset.zip](https://myerauedu-my.sharepoint.com/:u:/g/personal/wangk5_erau_edu/IQClMKEQRDhrTaZ9lhUyciJlAYyvvBcc8bpZ1FwFAUJVX2Q?e=9Kk3NR).
To run everything:

1. Download the dataset zip from the link above.
2. In the repository folder, create a folder called `data` and save the zip there as `data/IQ-OTHNCCD.zip`.
   (The original Mendeley download works too; the script unpacks the zip-inside-a-zip on its own.)
3. Run:

```bash
pip install -r requirements.txt
bash run_all.sh
```

`run_all.sh` runs these steps in order:
1. unzips `data/IQ-OTHNCCD.zip` into `data/` (if you have a direct download URL instead, `bash run_all.sh <URL>` downloads it first);
2. downloads the EfficientNet-B0 and ResNet50 ImageNet weights into `weights/`;
3. caches all slices as 224x224 grayscale arrays and recovers the patient groups;
4. runs the NumPy softmax regression, the small CNN and both transfer-learning backbones under both CV protocols;
5. writes the results to `results/` and the figures to `figures/`.

You can also run any step on its own. The exact command for each one is in `run_all.sh`.

## Main results (5-fold CV, macro F1, mean over folds)

| Model | Random (image-level) | Grouped (patient-level) |
|---|---|---|
| NumPy softmax regression (scratch) | 0.973 | 0.497 |
| Small CNN (scratch) | 0.959 | 0.720 |
| ResNet50, frozen features | 0.953 | 0.653 |
| ResNet50, fine-tuned | 0.936 | 0.653 |
| EfficientNet-B0, frozen features | 0.959 | 0.699 |
| EfficientNet-B0, fine-tuned | 0.950 | 0.650 |

With random image folds every model looks great, and the from-scratch linear model even comes out on top.
On unseen patients the scores drop by 0.24 to 0.48. The per-fold numbers behind the report (accuracy,
per-class recall, ROC-AUC) are in `results_reference/`.

## Dataset

H. Alyasriy and M. AL-Huseiny, "The IQ-OTH/NCCD lung cancer dataset," Mendeley Data, V4, 2023,
doi: 10.17632/bhmdr45bh2.4. 1097 JPEG slices (416 normal, 120 benign, 561 malignant) from 110 cases.
The dataset is not included in this repository. A copy is shared on my ERAU OneDrive: [download link](https://myerauedu-my.sharepoint.com/:u:/g/personal/wangk5_erau_edu/IQClMKEQRDhrTaZ9lhUyciJlAYyvvBcc8bpZ1FwFAUJVX2Q?e=9Kk3NR). See "How to run" for where to put it.
