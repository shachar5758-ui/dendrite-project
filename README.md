# Dendrite Segmentation — Final Project

Morphological segmentation of lithium dendrites from SEM images.
Two approaches are implemented and compared:
- **Approach A:** YOLOv8n-seg (deep learning)
- **Approach B:** Classical CV pipeline (top-hat → CLAHE → bilateral filter → brightness + Sobel segmentation → morphological reconstruction → watershed)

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
