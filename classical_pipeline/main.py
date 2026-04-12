import argparse
import cv2
import numpy as np
from pathlib import Path

from preprocessing  import preprocess
from segmentation   import segment
from postprocessing import postprocess
from skeleton       import skeletonize, compute_skeleton_stats
from visualization  import (show_preprocessing, show_segmentation,
                             show_postprocessing, show_final_result,
                             show_overlay, show_full_summary)


# ---------------------------------------------------------------------------
# Pipeline parameters — single unified set for all images
# ---------------------------------------------------------------------------

PARAMS = {
    # Pre-processing
    "clahe_clip":         2.0, # Responsible for limiting local contrast enhancement
    "clahe_grid":         (8, 8),  # The size of the image division into blocks
    "bilateral_d":        9,
    "bilateral_sigma":    75,
    "tophat_kernel":      0,      # auto kernel size
    "strip_bar":          True,   # remove bottom SEM strip

    # Segmentation
    "brightness_pct":     85,
    "sobel_thresh":       30,

    # Post-processing
    "use_reconstruction": True,
    "recon_kernel":       0,      # auto kernel size
    "recon_iters":        0,
    "use_watershed":      True,
    "watershed_min_dist": 15,
    "min_area":           30,
    "opening_kernel":     3,
    "substrate_ratio":    0.85,
    "substrate_search_start_ratio": 0.6,
}

#Load a .tif image as grayscale.
def load_image(image_path: Path) -> np.ndarray | None:

    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)

    # Return None if loading failed
    if image is None:
        print(f"  [WARNING] Could not load: {image_path.name}")
        return None

    # Convert color image to grayscale
    if len(image.shape) == 3:
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


#Run the full classical pipeline on a single image.
def process_image(image_path: Path,
                  results_root: Path,
                  show: bool = False) -> dict | None:

    print(f"\n{'='*60}")
    print(f"  Processing: {image_path.name}")
    print(f"{'='*60}")

    # --- Load ---
    image = load_image(image_path)
    if image is None:
        return None

    p = PARAMS

    # Create output folder for this image
    out_dir = results_root / image_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Stage 1: Pre-processing ---
    pre = preprocess(
        image,
        clahe_clip      = p["clahe_clip"],
        clahe_grid      = p["clahe_grid"],
        bilateral_d     = p["bilateral_d"],
        bilateral_sigma = p["bilateral_sigma"],
        tophat_kernel   = p["tophat_kernel"],
        strip_bar       = p["strip_bar"],
    )

    # Save preprocessing visualization
    show_preprocessing(pre, title_prefix=image_path.stem,
                       output_path=str(out_dir / "01_preprocessing.png"),
                       show=show)
    print(f"  Pre-processing done.  Bar crop row: {pre['crop_row']}")

    # --- Stage 2: Segmentation ---
    seg = segment(
        pre["denoised"],
        brightness_percentile = p["brightness_pct"],
        sobel_threshold       = p["sobel_thresh"],
    )

    # Save segmentation visualization
    show_segmentation(pre["denoised"], seg,
                      title_prefix=image_path.stem,
                      output_path=str(out_dir / "02_segmentation.png"),
                      show=show)
    print(f"  Segmentation done.  Threshold: {seg['threshold_val']:.1f}")

    # --- Stage 3: Post-processing ---
    post = postprocess(
        seg["combined_mask"],
        use_reconstruction=p["use_reconstruction"],
        recon_kernel=p["recon_kernel"],
        recon_iters=p["recon_iters"],
        use_watershed=p["use_watershed"],
        watershed_min_dist=p["watershed_min_dist"],
        min_area=p["min_area"],
        opening_kernel=p["opening_kernel"],
        substrate_ratio=p["substrate_ratio"],
        substrate_search_start_ratio=p["substrate_search_start_ratio"],
    )

    # Save postprocessing visualization
    show_postprocessing(post, seg["combined_mask"],
                        title_prefix=image_path.stem,
                        output_path=str(out_dir / "03_postprocessing.png"),
                        show=show)
    print(f"  Post-processing done.  Substrate cutoff row: {post['cutoff_row']}")

    # --- Stage 4: Skeletonization ---
    skeleton = skeletonize(post["final_mask"])
    stats    = compute_skeleton_stats(skeleton)
    print(f"  Skeleton stats: {stats}")

    # --- Visualizations ---
    show_final_result(pre["original"], post["final_mask"], skeleton,
                      title_prefix=image_path.stem,
                      output_path=str(out_dir / "04_final.png"),
                      show=show)

    show_overlay(pre["image_8bit"], post["final_mask"], skeleton,
                 title_prefix=image_path.stem,
                 output_path=str(out_dir / "05_overlay.png"),
                 show=show)

    show_full_summary(pre, seg, post, skeleton,
                      title_prefix=image_path.stem,
                      output_path=str(out_dir / "06_summary.png"),
                      show=show)

    # Save raw result images
    cv2.imwrite(str(out_dir / "final_mask.png"), post["final_mask"])
    cv2.imwrite(str(out_dir / "skeleton.png"),   skeleton)

    print(f"  Saved results to: {out_dir}")

    # Return image name and skeleton statistics
    return {"image": image_path.name, **stats}


def main():
    # Create command line parser
    parser = argparse.ArgumentParser(
        description="Classical SEM Dendrite Segmentation Pipeline"
    )

    # Optional flag to show figures
    parser.add_argument("--show",  action="store_true",
                        help="Display figures interactively")

    # Optional path for a single image
    parser.add_argument("--image", type=str, default=None,
                        help="Path to a single image (overrides folder scan)")

    args = parser.parse_args()

    # Get project paths
    src_dir = Path(__file__).resolve().parent
    project_root = src_dir.parent
    results_root = src_dir / "results"
    results_root.mkdir(exist_ok=True)

    # Process one image or scan both folders
    if args.image:
        image_paths = [Path(args.image)]
    else:
        easy_folder = project_root / "data" / "Easy"
        hard_folder = project_root / "data" / "Hard"
        image_paths = (sorted(easy_folder.glob("*.tif")) +
                       sorted(hard_folder.glob("*.tif")))

    print(f"\nFound {len(image_paths)} image(s) to process.")

    # Run pipeline on all images
    all_stats = []
    for path in image_paths:
        stats = process_image(path, results_root, show=args.show)
        if stats:
            all_stats.append(stats)

    # Print summary table
    print(f"\n{'='*60}")
    print("  SUMMARY")
    print(f"{'='*60}")
    print(f"  {'Image':<30} {'Length(px)':>12} {'Branches':>10} {'MeanLen':>10}")
    print(f"  {'-'*65}")

    for s in all_stats:
        print(f"  {s['image']:<30} {s['total_length_px']:>12} "
              f"{s['branch_count']:>10} {s['mean_branch_len']:>10}")

    print(f"\nAll results saved under: {results_root}")


if __name__ == "__main__":
    main()