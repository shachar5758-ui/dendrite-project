# Dendrite Segmentation — Deep Learning vs Classical CV

Morphological segmentation of lithium dendrites from SEM (scanning electron microscope) images, comparing a trained **YOLOv8n-seg** model against a hand-built **classical computer-vision pipeline**.

**Key result:** across the evaluated images, YOLO segmentation roughly **doubled** the classical pipeline's accuracy (IoU ≈ 0.8 vs ≈ 0.4, Dice ≈ 0.9 vs ≈ 0.55; full per-image table in `results/metrics/metrics_table.csv`). The classical pipeline stays competitive on high-contrast images and needs no training data, which is exactly the trade-off this project measures.

**▶ [Watch the demo video](https://raw.githubusercontent.com/shachar5758-ui/dendrite-project/main/dendrite_demo.mp4)** — a walkthrough of the project and results.

**Stack:** Python, Ultralytics YOLOv8, OpenCV, Roboflow (annotation), Google Colab (training).

**What this shows:** end-to-end ML work — data annotation, training, inference, quantitative evaluation (IoU/Dice) and an honest baseline comparison instead of a model in isolation.

---


## Project structure

```
final_project/
├── data/
│   ├── Easy/                  10 easy SEM images (.tif)
│   └── Hard/                  10 hard SEM images (.tif)
├── classical_pipeline/
│   ├── main.py                entry point
│   ├── preprocessing.py
│   ├── segmentation.py
│   ├── postprocessing.py
│   ├── skeleton.py
│   └── visualization.py
├── deep_learning/
│   ├── train_yolo.py          local training script
│   ├── predict_yolo.py        inference on all images
│   ├── evaluate_metrics.py    IoU / Dice evaluation
│   ├── dendrite_colab.ipynb   Colab training notebook
│   ├── dendrite_best.pt       trained model weights
│   └── annotated_data/        Roboflow-annotated training set
│       ├── data.yaml
│       ├── train/
│       └── valid/
├── results/
│   ├── figures/               4-panel submission figures (all 20 images)
│   └── metrics/               metrics_comparison.png, metrics_table.csv
├── make_submission_figures.py
├── requirements.txt
└── README.md
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Running the classical pipeline

Processes all images in `data/Easy/` and `data/Hard/`.
Results are saved under `classical_pipeline/results/`.

```bash
cd final_project/classical_pipeline
python main.py
```

Single image:
```bash
python main.py --image ../data/Easy/Ag_1e-8_001.tif
```

---

## Running YOLO inference

Requires `deep_learning/dendrite_best.pt` to be present.

```bash
cd final_project
python deep_learning/predict_yolo.py
```

Results saved under `deep_learning/yolo_output/<image_stem>/`:
- `yolo_mask.png` — binary segmentation mask
- `yolo_overlay.png` — original image with mask overlaid
- `yolo_comparison.png` — original | classic mask | YOLO mask

---

## Running evaluation (IoU / Dice)

Requires both pipelines to have been run first.

```bash
python deep_learning/evaluate_metrics.py
```

Outputs saved to `results/metrics/`.

---

## Generating submission figures

Requires both pipelines to have been run first.

```bash
python make_submission_figures.py
```

Saves 4-panel figures (Original | Classic mask | YOLO mask | Skeleton) to `results/figures/`.

---

## Training (Colab)

1. Run `deep_learning/prepare_colab_zip.py` to create `dendrite_colab.zip`
2. Upload the zip to Google Drive root
3. Open `deep_learning/dendrite_colab.ipynb` in Google Colab
4. Enable T4 GPU (Runtime → Change runtime type)
5. Run all cells in order
6. Download `dendrite_best.pt` from Google Drive to `deep_learning/`

**Note:** `data.yaml` contains absolute paths for this machine. If training locally on a different machine, update the `train` and `val` paths in `deep_learning/annotated_data/data.yaml`.
