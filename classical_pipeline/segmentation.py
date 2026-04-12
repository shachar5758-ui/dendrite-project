import cv2
import numpy as np


def percentile_threshold(image: np.ndarray,
                         percentile: float = 90) -> tuple:

    threshold_value = np.percentile(image, percentile)
    binary_mask = np.zeros_like(image, dtype=np.uint8)
    binary_mask[image >= threshold_value] = 255
    return binary_mask, threshold_value


def compute_sobel_magnitude(image: np.ndarray) -> np.ndarray:

    img = image.astype(np.float32)
    grad_x = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(grad_x, grad_y)
    magnitude = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
    return magnitude.astype(np.uint8)


def threshold_sobel(sobel_image: np.ndarray,
                    threshold_value: float = 25) -> np.ndarray:

    binary_mask = np.zeros_like(sobel_image, dtype=np.uint8)
    binary_mask[sobel_image >= threshold_value] = 255
    return binary_mask


def combine_masks(bright_mask: np.ndarray,
                  sobel_mask: np.ndarray) -> np.ndarray:

    return cv2.bitwise_or(bright_mask, sobel_mask)


def segment(denoised: np.ndarray,
            brightness_percentile: float = 90,
            sobel_threshold: float = 25) -> dict:

    bright_mask, thresh_val = percentile_threshold(denoised, brightness_percentile)
    sobel      = compute_sobel_magnitude(denoised)
    sobel_mask = threshold_sobel(sobel, sobel_threshold)
    combined   = combine_masks(bright_mask, sobel_mask)

    return {
        "bright_mask":   bright_mask,
        "threshold_val": thresh_val,
        "sobel":         sobel,
        "sobel_mask":    sobel_mask,
        "combined_mask": combined,
    }
