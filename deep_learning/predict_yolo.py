"""
predict_yolo.py
---------------
Run YOLOv8-seg inference on all SEM dendrite images and produce:
  - yolo_mask.png        binary segmentation mask  (0/255)
  - yolo_overlay.png     original image with mask (green) overlaid
  - yolo_comparison.png  side-by-side: original | classic mask | YOLO mask

Results are saved under:
  final_project/deep_learning/yolo_output/<image_stem>/
"""

import sys
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DL_DIR      = Path(__file__).resolve().parent          # .../Deep learning/
PROJECT_DIR = DL_DIR.parent                            # .../final_project/
WEIGHTS     = DL_DIR / "dendrite_best.pt"
DATA_DIR    = PROJECT_DIR / "data"
CLASSIC_DIR = PROJECT_DIR / "classical_pipeline" / "results"
OUT_ROOT    = DL_DIR / "yolo_output"

CONF_THRESHOLD = 0.25   # minimum confidence to accept a prediction


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_grayscale(path: Path) -> np.ndarray | None:
    """Load any image as uint8 grayscale."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if len(img.shape) == 3:
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        elif img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # else: already single-channel with a size-1 third dimension — squeeze it
        else:
            img = img[:, :, 0]
    # img is now 2-D (grayscale), possibly uint16 — normalise to uint8
    return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def masks_to_binary(result, original_shape: tuple) -> np.ndarray:
    """
    Merge all predicted instance masks into one binary mask at the
    original image resolution.

    YOLO returns masks at 640×640 (model input size); we resize each
    one back to the original image dimensions before merging.
    """
    h, w = original_shape[:2]
    combined = np.zeros((h, w), dtype=np.uint8)

    if result.masks is None:
        return combined

    for mask_tensor in result.masks.data:
        # mask_tensor is a float32 tensor on GPU/CPU, shape (H_mask, W_mask)
        mask_np = mask_tensor.cpu().numpy()
        mask_resized = cv2.resize(mask_np, (w, h), interpolation=cv2.INTER_LINEAR)
        combined[mask_resized > 0.5] = 255

    return combined


def save_overlay(original: np.ndarray,
                 mask: np.ndarray,
                 path: Path):
    """Save original with dendrite mask overlaid in green."""
    rgb = cv2.cvtColor(original, cv2.COLOR_GRAY2RGB).astype(np.float32)
    m = mask > 0
    rgb[m, 0] *= 0.5
    rgb[m, 1] = np.clip(rgb[m, 1] * 0.5 + 127, 0, 255)
    rgb[m, 2] *= 0.5
    cv2.imwrite(str(path), rgb.astype(np.uint8)[:, :, ::-1])


def save_comparison(original: np.ndarray,
                    classic_mask: np.ndarray | None,
                    yolo_mask: np.ndarray,
                    title: str,
                    path: Path):
    """
    Three-panel figure:  Original | Classic mask | YOLO mask
    If no classic mask exists for this image, show a blank panel.
    """
    panels = [
        (original,      "Original SEM"),
        (classic_mask if classic_mask is not None
         else np.zeros_like(original), "Classic pipeline mask"),
        (yolo_mask,     "YOLOv8-seg mask"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(title, fontsize=14)
    for ax, (img, label) in zip(axes, panels):
        ax.imshow(img, cmap="gray")
        ax.set_title(label, fontsize=11)
        ax.axis("off")
    plt.tight_layout()
    fig.savefig(str(path), dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    from ultralytics import YOLO

    if not WEIGHTS.exists():
        print(f"ERROR: weights not found at {WEIGHTS}")
        sys.exit(1)

    model = YOLO(str(WEIGHTS))
    OUT_ROOT.mkdir(exist_ok=True)

    # Collect all .tif images
    image_paths = sorted(DATA_DIR.rglob("*.tif"))
    print(f"\nFound {len(image_paths)} image(s).")

    summary = []

    for img_path in image_paths:
        print(f"\n{'='*55}")
        print(f"  {img_path.name}")
        print(f"{'='*55}")

        original = load_grayscale(img_path)
        if original is None:
            print("  [SKIP] could not load image")
            continue

        out_dir = OUT_ROOT / img_path.stem
        out_dir.mkdir(exist_ok=True)

        # --- YOLO inference ---
        # Convert grayscale to 3-channel BGR for YOLO (expects RGB/BGR input)
        bgr = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)
        results = model.predict(
            source=bgr,
            conf=CONF_THRESHOLD,
            verbose=False,
        )

        yolo_mask = masks_to_binary(results[0], original.shape)

        n_instances = len(results[0].boxes) if results[0].boxes is not None else 0
        mask_coverage = 100.0 * np.sum(yolo_mask > 0) / yolo_mask.size
        print(f"  Instances detected : {n_instances}")
        print(f"  Mask coverage      : {mask_coverage:.1f}%")

        # --- Save outputs ---
        cv2.imwrite(str(out_dir / "yolo_mask.png"), yolo_mask)
        save_overlay(original, yolo_mask, out_dir / "yolo_overlay.png")

        # Load matching classic mask if it exists
        classic_mask_path = CLASSIC_DIR / img_path.stem / "final_mask.png"
        classic_mask = (cv2.imread(str(classic_mask_path), cv2.IMREAD_GRAYSCALE)
                        if classic_mask_path.exists() else None)

        # Resize classic mask to match original if shapes differ (bar was cropped)
        if classic_mask is not None and classic_mask.shape != original.shape:
            classic_mask = cv2.resize(classic_mask, (original.shape[1], original.shape[0]),
                                      interpolation=cv2.INTER_NEAREST)

        save_comparison(original, classic_mask, yolo_mask,
                        title=f"{img_path.stem} — Classic vs YOLO",
                        path=out_dir / "yolo_comparison.png")

        print(f"  Saved to: {out_dir}")
        summary.append({
            "image":     img_path.name,
            "instances": n_instances,
            "coverage":  round(mask_coverage, 1),
        })

    # --- Summary table ---
    print(f"\n{'='*55}")
    print("  SUMMARY")
    print(f"{'='*55}")
    print(f"  {'Image':<35} {'Instances':>10} {'Coverage%':>10}")
    print(f"  {'-'*57}")
    for s in summary:
        print(f"  {s['image']:<35} {s['instances']:>10} {s['coverage']:>10}")


if __name__ == "__main__":
    main()
