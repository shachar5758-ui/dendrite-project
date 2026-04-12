import cv2
import numpy as np

from skimage.feature import peak_local_max
from skimage.segmentation import watershed
from scipy.ndimage import label as ndi_label


# ---------------------------------------------------------------------------
# 1. Morphological Reconstruction (Geodesic Dilation) — adaptive kernel
# ---------------------------------------------------------------------------

def _auto_erosion_kernel(mask: np.ndarray) -> tuple:

    binary = (mask > 0).astype(np.uint8)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    if num_labels <= 1:  # empty mask
        return 3, 1

    areas = stats[1:, cv2.CC_STAT_AREA]  # skip background
    median_area = float(np.median(areas))

    # Approximate radius from area (assume circular blobs)
    median_radius = np.sqrt(median_area / np.pi)

    # Choose kernel so erosion removes at most ~40% of the radius
    safe_kernel = max(3, min(5, int(median_radius * 0.4) * 2 + 1))

    # Ensure odd
    if safe_kernel % 2 == 0:
        safe_kernel += 1

    # Only 1 iteration if branches are thin
    iters = 1 if median_radius < 8 else 2

    return safe_kernel, iters


def morphological_reconstruction(mask: np.ndarray,
                                 erosion_kernel_size: int = 0,
                                 erosion_iterations: int = 0) -> np.ndarray:

    mask = (mask > 0).astype(np.uint8) * 255

    # Auto-select kernel if not provided
    if erosion_kernel_size == 0:
        erosion_kernel_size, erosion_iterations = _auto_erosion_kernel(mask)

    k = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (erosion_kernel_size, erosion_kernel_size)
    )
    marker = cv2.erode(mask, k, iterations=erosion_iterations)

    # If erosion was too aggressive and wiped everything, fall back to mask
    if np.sum(marker) == 0:
        return mask.copy()

    # Geodesic dilation until convergence
    kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    prev = None

    while True:
        dilated = cv2.dilate(marker, kernel_small, iterations=1)
        marker = cv2.bitwise_and(dilated, mask)

        if prev is not None and np.array_equal(marker, prev):
            break

        prev = marker.copy()

    return marker


# ---------------------------------------------------------------------------
# 2. Watershed separation (Distance Transform + Watershed)
# ---------------------------------------------------------------------------

def watershed_separation(binary_mask: np.ndarray,
                          min_distance: int = 15) -> np.ndarray:

    binary = (binary_mask > 0).astype(np.uint8)

    if binary.sum() == 0:
        return binary_mask.copy()

    # Distance transform
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)

    # Local maxima with minimum separation
    coords = peak_local_max(dist, min_distance=min_distance,
                            labels=binary.astype(bool))

    if len(coords) == 0:
        return binary_mask.copy()

    peak_mask = np.zeros(dist.shape, dtype=bool)
    peak_mask[tuple(coords.T)] = True
    markers, _ = ndi_label(peak_mask)

    # Watershed on negative distance (valleys = boundaries between branches)
    labels = watershed(-dist, markers, mask=binary.astype(bool))

    result = (labels > 0).astype(np.uint8) * 255
    return result


# ---------------------------------------------------------------------------
# 4. Remove small connected components
# ---------------------------------------------------------------------------

def remove_small_components(binary_image: np.ndarray,
                            min_area: int = 50) -> np.ndarray:
    """
    Drop connected foreground components smaller than min_area pixels.
    """
    if len(binary_image.shape) == 3:
        if binary_image.shape[2] == 3:
            binary_image = cv2.cvtColor(binary_image, cv2.COLOR_BGR2GRAY)
        elif binary_image.shape[2] == 4:
            binary_image = cv2.cvtColor(binary_image, cv2.COLOR_BGRA2GRAY)

    binary_image = (binary_image > 0).astype(np.uint8) * 255

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary_image, connectivity=8
    )

    cleaned = np.zeros_like(binary_image)

    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == i] = 255

    return cleaned


# ---------------------------------------------------------------------------
# 5. Light morphological opening
# ---------------------------------------------------------------------------

def light_opening(binary_image: np.ndarray,
                  kernel_size: int = 3,
                  iterations: int = 1) -> np.ndarray:
    """
    Light morphological opening to remove tiny noisy bridges and speckles.
    """
    if len(binary_image.shape) == 3:
        if binary_image.shape[2] == 3:
            binary_image = cv2.cvtColor(binary_image, cv2.COLOR_BGR2GRAY)
        elif binary_image.shape[2] == 4:
            binary_image = cv2.cvtColor(binary_image, cv2.COLOR_BGRA2GRAY)

    binary_image = (binary_image > 0).astype(np.uint8) * 255
    kernel = np.ones((kernel_size, kernel_size), np.uint8)

    return cv2.morphologyEx(
        binary_image,
        cv2.MORPH_OPEN,
        kernel,
        iterations=iterations
    )


# ---------------------------------------------------------------------------
# 6. Substrate / electrode band removal — search only in lower image region
# ---------------------------------------------------------------------------

def remove_substrate_by_rows(binary_image: np.ndarray,
                             row_threshold_ratio: float = 0.85,
                             search_start_ratio: float = 0.6) -> tuple:

    # Ensure single-channel image
    if len(binary_image.shape) == 3:
        if binary_image.shape[2] == 3:
            binary_image = cv2.cvtColor(binary_image, cv2.COLOR_BGR2GRAY)
        elif binary_image.shape[2] == 4:
            binary_image = cv2.cvtColor(binary_image, cv2.COLOR_BGRA2GRAY)

    binary_image = (binary_image > 0).astype(np.uint8) * 255

    h, w = binary_image.shape
    search_start_row = int(h * search_start_ratio)

    # Count white pixels in each row
    row_sum = np.sum(binary_image > 0, axis=1).astype(float)
    max_sum = row_sum.max()

    if max_sum == 0:
        return binary_image.copy(), None

    threshold = row_threshold_ratio * max_sum

    # Search only in lower part of image
    lower_row_sum = row_sum[search_start_row:]
    dense_rows_local = np.where(lower_row_sum > threshold)[0]

    if len(dense_rows_local) == 0:
        return binary_image.copy(), None

    # Convert local indices back to full-image row indices
    dense_rows = dense_rows_local + search_start_row

    # Find runs of consecutive dense rows
    MIN_BAND_LEN = 5
    band_start = None
    band_end = None
    run_start = None

    for idx, row in enumerate(dense_rows):
        if run_start is None:
            run_start = row

        is_last = (idx == len(dense_rows) - 1)
        next_is_not_consecutive = (
            not is_last and dense_rows[idx + 1] != row + 1
        )

        if is_last or next_is_not_consecutive:
            run_end = row + 1
            run_len = run_end - run_start

            if run_len >= MIN_BAND_LEN:
                band_start = run_start
                band_end = run_end
                break

            run_start = None

    if band_start is None:
        return binary_image.copy(), None

    cleaned = binary_image.copy()

    # Remove the detected band
    cleaned[band_start:band_end, :] = 0

    # Remove everything below the band
    cleaned[band_end:, :] = 0

    return cleaned, band_start


# ---------------------------------------------------------------------------
# Full post-processing pipeline
# ---------------------------------------------------------------------------

def postprocess(combined_mask: np.ndarray,
                use_reconstruction: bool = True,
                recon_kernel: int = 0,
                recon_iters: int = 0,
                use_watershed: bool = True,
                watershed_min_dist: int = 15,
                min_area: int = 50,
                opening_kernel: int = 3,
                substrate_ratio: float = 0.85,
                substrate_search_start_ratio: float = 0.6) -> dict:

    # Stage 1: Morphological reconstruction
    if use_reconstruction:
        recon = morphological_reconstruction(
            combined_mask,
            erosion_kernel_size=recon_kernel,
            erosion_iterations=recon_iters
        )
    else:
        recon = (combined_mask > 0).astype(np.uint8) * 255

    # Stage 2: Watershed branch separation
    if use_watershed:
        after_ws = watershed_separation(recon, min_distance=watershed_min_dist)
    else:
        after_ws = recon.copy()

    # Stage 3: Remove small components
    after_small = remove_small_components(after_ws, min_area=min_area)

    # Stage 4: Light opening
    after_open = light_opening(after_small, kernel_size=opening_kernel)

    # Stage 5: Substrate/electrode band removal
    final_mask, cutoff_row = remove_substrate_by_rows(
        after_open,
        row_threshold_ratio=substrate_ratio,
        search_start_ratio=substrate_search_start_ratio
    )

    return {
        "after_reconstruction": recon,
        "after_watershed":      after_ws,
        "after_small_removal":  after_small,
        "after_opening":        after_open,
        "final_mask":           final_mask,
        "cutoff_row":           cutoff_row,
    }