#!/usr/bin/env bash
# Reproduces every number and figure in the report. CPU-only is fine (about 2.5 hours in total; peak memory about 4 GB).
set -e
# run_transfer.py checkpoints each fold; the retry loops below resume it if it is killed (e.g. out of memory)
DATA="data/The IQ-OTHNCCD lung cancer dataset"
mkdir -p cache results figures
python src/download_data.py "${1:-}"
python src/download_weights.py
python src/cache_data.py "$DATA" src cache/data224.npz          # load + resize all images
python src/make_groups.py src cache/data224.npz cache/groups.npy  # approximate patient groups
python src/fig_data.py src cache/data224.npz figures
python src/run_baseline.py src cache/data224.npz cache/groups.npy results/softmax_numpy.json
python src/run_cnn_small.py src cache/data224.npz cache/groups.npy results/cnn_small.json
for try in 1 2 3 4; do python src/run_transfer.py src cache/data224.npz cache/groups.npy weights efficientnetb0 results/efficientnetb0.json cache && break; done   # resumes after a crash
for try in 1 2 3 4; do python src/run_transfer.py src cache/data224.npz cache/groups.npy weights resnet50 results/resnet50.json cache && break; done   # resumes after a crash
python src/make_report_figures.py src cache results figures
python src/fig_gradcam.py src cache figures
