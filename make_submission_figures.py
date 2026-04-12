"""
make_submission_figures.py
--------------------------
Generates the 4-panel submission figures required by the project spec:

    Original SEM | Classic mask | YOLO mask | Skeleton

One figure per image, saved to:
    final_project/results/figures/<image_stem>.png

Requires both pipelines to have already been run:
    - classical_pipeline/results/<stem>/final_mask.png
    - classical_pipeline/results/<stem>/skeleton.png
    - deep_learning/yolo_output/<stem>/yolo_mask.png
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_DIR  = Path(__file__).resolve().parent
DATA_DIR     = PROJECT_DIR / "data"
CLASSIC_DIR  = PROJECT_DIR / "classical_pipeline" / "results"
YOLO_DIR     = PROJECT_DIR / "deep_learning" / "yolo_output"
OUT_DIR      = PROJECT_DIR / "results" / "figures"
OUT_DIR.mkdir(exist_ok=True)


def load_gray(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def make_figure(stem: str):
    # Locate original .tif
    tif = None
    for folder in ["Easy", "Hard"]:
        candidate = DATA_DIR / folder / (stem + ".tif")
        if candidate.exists():
            tif = candidate
            break
    if tif is None:
        print(f"  [SKIP] no .tif found for {stem}")
        return

    original     = load_gray(tif)
    classic_mask = load_gray(CLASSIC_DIR / stem / "final_mask.png")
    yolo_mask    = load_gray(YOLO_DIR    / stem / "yolo_mask.png")
    skeleton     = load_gray(CLASSIC_DIR / stem / "skeleton.png")

    if any(x is None for x in [original, classic_mask, yolo_mask, skeleton]):
        missing = [name for name, x in zip(
            ["original", "classic_mask", "yolo_mask", "skeleton"],
            [original, classic_mask, yolo_mask, skeleton]) if x is None]
        print(f"  [SKIP] {stem} — missing: {missing}")
        return

    # Resize masks to match original if bar-stripping changed height
    h, w = original.shape[:2]
    def fit(m):
        if m.shape != (h, w):
            return cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        return m
    classic_mask = fit(classic_mask)
    yolo_mask    = fit(yolo_mask)
    skeleton     = fit(skeleton)

    panels = [
        (original,     "Original SEM"),
        (classic_mask, "Classic pipeline mask"),
        (yolo_mask,    "YOLOv8-seg mask"),
        (skeleton,     "Skeleton (centerline)"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(22, 5))
    fig.suptitle(stem, fontsize=13, y=1.01)
    for ax, (img, label) in zip(axes, panels):
        ax.imshow(img, cmap="gray")
        ax.set_title(label, fontsize=11)
        ax.axis("off")

    plt.tight_layout()
    out_path = OUT_DIR / f"{stem}.png"
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path.name}")


def main():
    # Collect all stems that have classic results
    stems = sorted(p.name for p in CLASSIC_DIR.iterdir() if p.is_dir())
    print(f"Generating submission figures for {len(stems)} images ...\n")
    for stem in stems:
        make_figure(stem)
    print(f"\nDone. Figures saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
