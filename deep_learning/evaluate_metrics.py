"""
evaluate_metrics.py
-------------------
Compute IoU and Dice scores for both the Classical pipeline and YOLOv8-seg
against human-annotated ground-truth masks.

Ground truth source
-------------------
The Roboflow-annotated polygon labels (.txt files, YOLO format) are rendered
into binary masks at 640×640 and used as the reference for both pipelines.

Evaluation set
--------------
All 60 annotated images (train + val).  Results are reported separately for
the 12 validation images (never seen by YOLO during training) so you can
make a fair DL vs. Classic comparison.

Output
------
  - Prints a per-image table and mean scores to the console.
  - Saves results/metrics_comparison.png  (bar chart)
  - Saves results/metrics_table.csv
"""

import sys
import csv
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DL_DIR       = Path(__file__).resolve().parent
PROJECT_DIR  = DL_DIR.parent
IP_DIR       = PROJECT_DIR / "classical_pipeline"

# Add classical_pipeline folder to path so we can import its modules
sys.path.insert(0, str(IP_DIR))
from preprocessing  import preprocess
from segmentation   import segment
from postprocessing import postprocess

WEIGHTS      = DL_DIR / "dendrite_best.pt"
TAGGED_DIR   = DL_DIR / "annotated_data"
OUT_DIR      = PROJECT_DIR / "results" / "metrics"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Val-set stems (decided by the random split in prepare step)
VAL_STEMS = {
    "1e-8_60s_003_png.rf.1532b2ce5a283257162dfe70026e79bb",
    "Ag_1e-8_002_png.rf.2d52ab78419779664b723dbfc2aca765",
    "Ag_1e-8_002_png.rf.480a1d4bf47e01df11c6bd05b5e251a9",
    "Ag_1e-8_002_png.rf.aaa757838744ba8a047cf37ef713b6dc",
    "Ag_1e-8_004_png.rf.f05a47f3af66bfecafd0a7fe879ec8e9",
    "Ag_1e-8_005_png.rf.739a200f76f8ba04b04a7808b31977de",
    "Ag_1e-8_005_png.rf.f91b713fdd7003e4bae545f41be6ba65",
    "Ag_40nm_pitch_012_png.rf.74281f2a49efe5eb0662333d25488020",
    "Ag_40nm_pitch_013_png.rf.ac45e2ebdc4ed7b7c19f6dfe868bf3c8",
    "Ag_40nm_pitch_014_png.rf.feb8568da1a290acbd5018fb508c02fc",
    "Ag_40nm_pitch_016_png.rf.60949775b0e0b87e3a285205b5587568",
    "Ag_40nm_pitch_017_png.rf.e95dbb75f91cf516d3766899b4074526",
}

# Classical pipeline parameters (must match classical_pipeline/main.py)
PARAMS = {
    "clahe_clip":         2.0,
    "clahe_grid":         (8, 8),
    "bilateral_d":        9,
    "bilateral_sigma":    75,
    "tophat_kernel":      0,
    "strip_bar":          True,
    "brightness_pct":     85,
    "sobel_thresh":       30,
    "use_reconstruction": True,
    "recon_kernel":       0,
    "recon_iters":        0,
    "use_watershed":      True,
    "watershed_min_dist": 15,
    "min_area":           30,
    "opening_kernel":     3,
    "substrate_ratio":    0.85,
    "substrate_search_start_ratio": 0.6,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def render_gt_mask(label_path: Path, size: int = 640) -> np.ndarray:
    """
    Convert a YOLO-format polygon label file into a binary uint8 mask.

    Each line: class_id  x1 y1 x2 y2 ... (normalised coordinates)
    All polygons are filled and merged into a single mask.
    """
    mask = np.zeros((size, size), dtype=np.uint8)
    lines = label_path.read_text().strip().splitlines()
    for line in lines:
        vals = list(map(float, line.split()))
        # Skip class id; remaining values are x,y pairs
        coords = np.array(vals[1:]).reshape(-1, 2)
        coords[:, 0] *= size   # x → pixel
        coords[:, 1] *= size   # y → pixel
        pts = coords.astype(np.int32)
        cv2.fillPoly(mask, [pts], 255)
    return mask


def run_classic(bgr_img: np.ndarray) -> np.ndarray:
    """Run the full classical pipeline on a BGR uint8 image, return binary mask."""
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    p = PARAMS
    pre  = preprocess(gray,
                      clahe_clip=p["clahe_clip"], clahe_grid=p["clahe_grid"],
                      bilateral_d=p["bilateral_d"], bilateral_sigma=p["bilateral_sigma"],
                      tophat_kernel=p["tophat_kernel"], strip_bar=p["strip_bar"])
    seg  = segment(pre["denoised"],
                   brightness_percentile=p["brightness_pct"],
                   sobel_threshold=p["sobel_thresh"])
    post = postprocess(seg["combined_mask"],
                       use_reconstruction=p["use_reconstruction"],
                       recon_kernel=p["recon_kernel"], recon_iters=p["recon_iters"],
                       use_watershed=p["use_watershed"],
                       watershed_min_dist=p["watershed_min_dist"],
                       min_area=p["min_area"], opening_kernel=p["opening_kernel"],
                       substrate_ratio=p["substrate_ratio"],
                       substrate_search_start_ratio=p["substrate_search_start_ratio"])
    mask = post["final_mask"]
    # Resize back to original image size if bar was stripped
    if mask.shape != bgr_img.shape[:2]:
        mask = cv2.resize(mask, (bgr_img.shape[1], bgr_img.shape[0]),
                          interpolation=cv2.INTER_NEAREST)
    return mask


def run_yolo(model, bgr_img: np.ndarray) -> np.ndarray:
    """Run YOLO inference, return binary mask at input image resolution."""
    h, w = bgr_img.shape[:2]
    results = model.predict(source=bgr_img, conf=0.25, verbose=False)
    mask = np.zeros((h, w), dtype=np.uint8)
    if results[0].masks is not None:
        for m in results[0].masks.data:
            m_np = m.cpu().numpy()
            m_resized = cv2.resize(m_np, (w, h), interpolation=cv2.INTER_LINEAR)
            mask[m_resized > 0.5] = 255
    return mask


def iou(pred: np.ndarray, gt: np.ndarray) -> float:
    p = pred > 0
    g = gt > 0
    intersection = float(np.logical_and(p, g).sum())
    union        = float(np.logical_or(p, g).sum())
    return intersection / union if union > 0 else 0.0


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    p = pred > 0
    g = gt > 0
    intersection = float(np.logical_and(p, g).sum())
    denom        = float(p.sum() + g.sum())
    return 2 * intersection / denom if denom > 0 else 0.0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    from ultralytics import YOLO
    model = YOLO(str(WEIGHTS))

    # Gather all labelled images from train/ only (val images are copies of
    # a subset of train, so iterating both folders would double-count them).
    all_pairs = []
    img_dir = TAGGED_DIR / "train" / "images"
    lbl_dir = TAGGED_DIR / "train" / "labels"
    for img_path in sorted(img_dir.glob("*.jpg")):
        lbl_path = lbl_dir / (img_path.stem + ".txt")
        if lbl_path.exists():
            all_pairs.append((img_path, lbl_path))

    print(f"Evaluating on {len(all_pairs)} labelled images ({len(VAL_STEMS)} val, {len(all_pairs)-len(VAL_STEMS)} train) ...\n")

    rows = []   # (stem, is_val, iou_c, dice_c, iou_y, dice_y)

    for img_path, lbl_path in all_pairs:
        is_val = img_path.stem in VAL_STEMS
        bgr    = cv2.imread(str(img_path))
        gt     = render_gt_mask(lbl_path, size=bgr.shape[0])

        classic_mask = run_classic(bgr)
        yolo_mask    = run_yolo(model, bgr)

        iou_c  = iou(classic_mask, gt)
        dice_c = dice(classic_mask, gt)
        iou_y  = iou(yolo_mask, gt)
        dice_y = dice(yolo_mask, gt)

        split_tag = "[VAL]" if is_val else "     "
        print(f"{split_tag} {img_path.stem[:45]:<45} "
              f"Classic IoU={iou_c:.3f} Dice={dice_c:.3f}  |  "
              f"YOLO IoU={iou_y:.3f} Dice={dice_y:.3f}")

        rows.append((img_path.stem, is_val, iou_c, dice_c, iou_y, dice_y))

    # ---------------------------------------------------------------------------
    # Summary statistics
    # ---------------------------------------------------------------------------
    def mean(lst): return sum(lst) / len(lst) if lst else 0.0

    all_iou_c  = [r[2] for r in rows]
    all_dice_c = [r[3] for r in rows]
    all_iou_y  = [r[4] for r in rows]
    all_dice_y = [r[5] for r in rows]

    val_iou_c  = [r[2] for r in rows if r[1]]
    val_dice_c = [r[3] for r in rows if r[1]]
    val_iou_y  = [r[4] for r in rows if r[1]]
    val_dice_y = [r[5] for r in rows if r[1]]

    print(f"\n{'='*75}")
    print(f"  {'':45} {'Classic':^20}  {'YOLO':^20}")
    print(f"  {'':45} {'IoU':>8} {'Dice':>8}    {'IoU':>8} {'Dice':>8}")
    print(f"  {'-'*75}")
    print(f"  {'All images (n=' + str(len(rows)) + ')':45} "
          f"{mean(all_iou_c):>8.3f} {mean(all_dice_c):>8.3f}    "
          f"{mean(all_iou_y):>8.3f} {mean(all_dice_y):>8.3f}")
    print(f"  {'Val only  (n=' + str(len(val_iou_c)) + ')':45} "
          f"{mean(val_iou_c):>8.3f} {mean(val_dice_c):>8.3f}    "
          f"{mean(val_iou_y):>8.3f} {mean(val_dice_y):>8.3f}")
    print(f"{'='*75}")

    # ---------------------------------------------------------------------------
    # Save CSV
    # ---------------------------------------------------------------------------
    csv_path = OUT_DIR / "metrics_table.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "split", "classic_iou", "classic_dice",
                         "yolo_iou", "yolo_dice"])
        for stem, is_val, ic, dc, iy, dy in rows:
            writer.writerow([stem, "val" if is_val else "train",
                             round(ic, 4), round(dc, 4),
                             round(iy, 4), round(dy, 4)])
    print(f"\nCSV saved: {csv_path}")

    # ---------------------------------------------------------------------------
    # Bar chart — val set
    # ---------------------------------------------------------------------------
    metrics = {
        "Classic IoU":  mean(val_iou_c),
        "Classic Dice": mean(val_dice_c),
        "YOLO IoU":     mean(val_iou_y),
        "YOLO Dice":    mean(val_dice_y),
    }
    colors = ["#4c72b0", "#4c72b0", "#dd8452", "#dd8452"]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(metrics.keys(), metrics.values(), color=colors,
                  edgecolor="white", width=0.5)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Classic Pipeline vs YOLOv8-seg\n(validation set, n=12)")
    for bar, val in zip(bars, metrics.values()):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.02,
                f"{val:.3f}", ha="center", va="bottom", fontsize=11)
    import matplotlib.patches as mpatches
    ax.legend(handles=[
        mpatches.Patch(color="#4c72b0", label="Classic pipeline"),
        mpatches.Patch(color="#dd8452", label="YOLOv8-seg"),
    ])
    plt.tight_layout()
    chart_path = OUT_DIR / "metrics_comparison.png"
    fig.savefig(str(chart_path), dpi=150)
    plt.close(fig)
    print(f"Chart saved: {chart_path}")


if __name__ == "__main__":
    main()
