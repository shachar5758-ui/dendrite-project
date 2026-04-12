import cv2
import numpy as np


def convert_to_8bit(image: np.ndarray) -> np.ndarray:
    image_8bit = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
    return image_8bit.astype(np.uint8)


def strip_sem_bar(image: np.ndarray,
                  search_fraction: float = 0.15,
                  min_drop: float = 25.0) -> tuple:
    h = image.shape[0]
    search_start = int(h * (1 - search_fraction))

    row_means = np.mean(image[search_start:].astype(np.float64), axis=1)
    diff = np.diff(row_means)

    min_idx = int(np.argmin(diff))
    if diff[min_idx] > -min_drop:
        return image, h

    crop_row = search_start + min_idx + 1
    return image[:crop_row, :], crop_row


def apply_tophat(image: np.ndarray, kernel_size: int = 0) -> np.ndarray:

    if kernel_size == 0:
        min_dim = min(image.shape[:2])
        kernel_size = max(51, min_dim // 4)
    if kernel_size % 2 == 0:
        kernel_size += 1

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
    )
    tophat = cv2.morphologyEx(image, cv2.MORPH_TOPHAT, kernel)
    tophat_norm = cv2.normalize(tophat, None, 0, 255, cv2.NORM_MINMAX)
    return tophat_norm.astype(np.uint8)


def apply_clahe(image_8bit: np.ndarray,
                clip_limit: float = 2.0,
                tile_grid_size: tuple = (8, 8)) -> np.ndarray:

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(image_8bit)


def apply_bilateral_filter(image: np.ndarray,
                           d: int = 9,
                           sigma_color: float = 75,
                           sigma_space: float = 75) -> np.ndarray:

    return cv2.bilateralFilter(image, d, sigma_color, sigma_space)


def preprocess(image: np.ndarray,
               clahe_clip: float = 2.0,
               clahe_grid: tuple = (8, 8),
               bilateral_d: int = 9,
               bilateral_sigma: float = 75,
               tophat_kernel: int = 0,
               strip_bar: bool = True) -> dict:

    if len(image.shape) == 3:
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Step 1: normalise to 8-bit on the full original (for correct range)
    image_8bit = convert_to_8bit(image)

    # Step 2: strip SEM metadata bar
    if strip_bar:
        image_8bit, crop_row = strip_sem_bar(image_8bit)
        original = convert_to_8bit(image[:crop_row, :])  # keep original aligned
    else:
        crop_row = image.shape[0]
        original = image_8bit.copy()

    # Step 3: top-hat background removal
    # A light Gaussian blur before top-hat suppresses shot noise so the large
    # structuring element doesn't amplify it during background subtraction.
    pre_smooth = cv2.GaussianBlur(image_8bit, (5, 5), 1.5)
    tophat_img = apply_tophat(pre_smooth, kernel_size=tophat_kernel)

    # Step 4: CLAHE on top-hat output
    clahe_img  = apply_clahe(tophat_img, clip_limit=clahe_clip,
                             tile_grid_size=clahe_grid)

    # Step 5: bilateral denoising
    denoised   = apply_bilateral_filter(clahe_img,
                                        d=bilateral_d,
                                        sigma_color=bilateral_sigma,
                                        sigma_space=bilateral_sigma)

    return {
        "original":   original,
        "image_8bit": image_8bit,
        "tophat":     tophat_img,
        "clahe":      clahe_img,
        "denoised":   denoised,
        "crop_row":   crop_row,
    }
