import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless-safe backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _save_and_show(fig: plt.Figure, output_path: str | None, show: bool):
    plt.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# 1. Pre-processing steps
# ---------------------------------------------------------------------------

def show_preprocessing(pre: dict,
                        title_prefix: str = "Image",
                        output_path: str | None = None,
                        show: bool = False):
    """
    Display original → 8-bit → top-hat → CLAHE → bilateral denoised.
    """
    stages = [
        ("original",   "Original"),
        ("image_8bit", "8-bit normalized"),
        ("tophat",     "Top-hat (bg removed)"),
        ("clahe",      "CLAHE"),
        ("denoised",   "Bilateral denoised"),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(25, 5))
    fig.suptitle(f"{title_prefix} – Pre-processing", fontsize=14)
    for ax, (key, label) in zip(axes, stages):
        ax.imshow(pre[key], cmap="gray")
        ax.set_title(label)
        ax.axis("off")
    _save_and_show(fig, output_path, show)


# ---------------------------------------------------------------------------
# 2. Segmentation steps
# ---------------------------------------------------------------------------

def show_segmentation(denoised: np.ndarray,
                      seg: dict,
                      title_prefix: str = "Image",
                      output_path: str | None = None,
                      show: bool = False):
    """
    Display input → brightness mask → Sobel mask → combined mask.
    """
    stages = [
        (denoised,               "Bilateral denoised"),
        (seg["bright_mask"],     "Brightness mask"),
        (seg["sobel_mask"],      "Sobel edge mask"),
        (seg["combined_mask"],   "Combined mask"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.suptitle(f"{title_prefix} – Segmentation", fontsize=14)
    for ax, (img, label) in zip(axes, stages):
        ax.imshow(img, cmap="gray")
        ax.set_title(label)
        ax.axis("off")
    _save_and_show(fig, output_path, show)


# ---------------------------------------------------------------------------
# 3. Post-processing steps
# ---------------------------------------------------------------------------

def show_postprocessing(post: dict,
                        combined_mask: np.ndarray,
                        title_prefix: str = "Image",
                        output_path: str | None = None,
                        show: bool = False):
    """
    Display key post-processing stages: raw → reconstruction → watershed → final.
    """
    stages = [
        (combined_mask,                "Raw combined mask"),
        (post["after_reconstruction"], "After reconstruction"),
        (post["after_watershed"],      "After watershed"),
        (post["final_mask"],           "Final mask"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.suptitle(f"{title_prefix} – Post-processing", fontsize=14)
    for ax, (img, label) in zip(axes, stages):
        ax.imshow(img, cmap="gray")
        ax.set_title(label)
        ax.axis("off")
    _save_and_show(fig, output_path, show)


# ---------------------------------------------------------------------------
# 4. Final result: original + mask + skeleton
# ---------------------------------------------------------------------------

def show_final_result(original: np.ndarray,
                      final_mask: np.ndarray,
                      skeleton: np.ndarray,
                      title_prefix: str = "Image",
                      output_path: str | None = None,
                      show: bool = False):
    """
    Display the original image, final binary mask, and skeleton side-by-side.
    Required by submission guidelines (>= 5 visual examples).
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"{title_prefix} – Final Result", fontsize=14)

    axes[0].imshow(original, cmap="gray")
    axes[0].set_title("Original SEM image")
    axes[0].axis("off")

    axes[1].imshow(final_mask, cmap="gray")
    axes[1].set_title("Segmentation mask (Classic)")
    axes[1].axis("off")

    axes[2].imshow(skeleton, cmap="gray")
    axes[2].set_title("Skeleton (centerline)")
    axes[2].axis("off")

    _save_and_show(fig, output_path, show)


# ---------------------------------------------------------------------------
# 5. Overlay: skeleton on top of original image (coloured)
# ---------------------------------------------------------------------------

def show_overlay(original: np.ndarray,
                 final_mask: np.ndarray,
                 skeleton: np.ndarray,
                 title_prefix: str = "Image",
                 output_path: str | None = None,
                 show: bool = False):
    """
    Overlay mask (green, semi-transparent) and skeleton (red) on the original.
    """
    # Convert grayscale to RGB for colour overlay
    if len(original.shape) == 2:
        rgb = cv2.cvtColor(original, cv2.COLOR_GRAY2RGB)
    else:
        rgb = original.copy()

    overlay = rgb.copy().astype(np.float32)

    # Green overlay for mask
    mask_bool = final_mask > 0
    overlay[mask_bool, 0] = overlay[mask_bool, 0] * 0.5
    overlay[mask_bool, 1] = np.clip(overlay[mask_bool, 1] * 0.5 + 127, 0, 255)
    overlay[mask_bool, 2] = overlay[mask_bool, 2] * 0.5

    # Red pixels for skeleton
    skel_bool = skeleton > 0
    overlay[skel_bool, 0] = 255
    overlay[skel_bool, 1] = 0
    overlay[skel_bool, 2] = 0

    overlay = overlay.astype(np.uint8)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f"{title_prefix} – Overlay", fontsize=14)

    axes[0].imshow(rgb)
    axes[0].set_title("Original")
    axes[0].axis("off")

    axes[1].imshow(overlay)
    axes[1].set_title("Mask (green) + Skeleton (red)")
    axes[1].axis("off")

    green_patch = mpatches.Patch(color="lime",  label="Dendrite mask")
    red_patch   = mpatches.Patch(color="red",   label="Skeleton")
    axes[1].legend(handles=[green_patch, red_patch], loc="lower right",
                   fontsize=8)

    _save_and_show(fig, output_path, show)


# ---------------------------------------------------------------------------
# 6. Full summary panel (submission figure)
# ---------------------------------------------------------------------------

def show_full_summary(pre: dict,
                      seg: dict,
                      post: dict,
                      skeleton: np.ndarray,
                      title_prefix: str = "Image",
                      output_path: str | None = None,
                      show: bool = False):
    """
    Single 2x4 figure: original, CLAHE, denoised, bright mask,
    sobel mask, combined, final mask, skeleton.
    Satisfies the 'source -> classic mask -> skeleton' submission requirement.
    """
    panels = [
        (pre["original"],          "Original"),
        (pre["tophat"],            "Top-hat (bg removed)"),
        (pre["denoised"],          "Bilateral denoised"),
        (seg["bright_mask"],       "Brightness mask"),
        (seg["sobel_mask"],        "Sobel edge mask"),
        (seg["combined_mask"],     "Combined mask"),
        (post["final_mask"],       "Final mask (Classic)"),
        (skeleton,                 "Skeleton"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(22, 11))
    fig.suptitle(f"{title_prefix} – Complete Pipeline", fontsize=16)
    for ax, (img, label) in zip(axes.flat, panels):
        ax.imshow(img, cmap="gray")
        ax.set_title(label, fontsize=10)
        ax.axis("off")
    _save_and_show(fig, output_path, show)
