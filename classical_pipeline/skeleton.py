

import numpy as np
import cv2
import matplotlib.pyplot as plt
from skimage.morphology import skeletonize as sk_skeletonize


def skeletonize(binary_image: np.ndarray) -> np.ndarray:
    binary_bool = binary_image > 0
    skeleton_bool = sk_skeletonize(binary_bool)
    return (skeleton_bool.astype(np.uint8)) * 255


def compute_skeleton_stats(skeleton: np.ndarray) -> dict:
    skeleton_bin = (skeleton > 0).astype(np.uint8)
    total_length = int(np.sum(skeleton_bin))

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
        skeleton_bin, connectivity=8
    )
    branch_count = num_labels - 1   # subtract background
    mean_len = total_length / max(branch_count, 1)

    return {
        "total_length_px": total_length,
        "branch_count":    branch_count,
        "mean_branch_len": round(mean_len, 1),
    }
