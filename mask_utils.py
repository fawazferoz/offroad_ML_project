"""
Mask Utilities — Production Safe + High Performance Version
Converts raw segmentation mask pixel values → continuous class indices
Optimized for training + IoU debugging
"""

import numpy as np
from PIL import Image
from class_map import CLASS_MAP, NUM_CLASSES


# =========================================================
# CONFIG
# =========================================================

STRICT_MODE = True     # If True → raises error for unknown pixel values
IGNORE_UNKNOWN = False # If True → unknown pixels mapped to 0


# =========================================================
# PRECOMPUTED LOOKUP TABLE (Ultra Fast)
# =========================================================

_MAX_RAW_VALUE = max(CLASS_MAP.keys())

# Fill with -1 to detect unknown values
_LOOKUP = np.full(_MAX_RAW_VALUE + 1, -1, dtype=np.int16)

for raw_val, class_id in CLASS_MAP.items():
    _LOOKUP[raw_val] = class_id


# =========================================================
# MAIN CONVERSION FUNCTION
# =========================================================

def convert_mask(mask_pil: Image.Image) -> np.ndarray:
    """
    Convert raw mask pixel values to continuous class indices.

    Input:
        mask_pil → PIL grayscale segmentation mask

    Output:
        numpy array (H, W)
        dtype uint8
        values in range [0, NUM_CLASSES-1]
    """

    arr = np.asarray(mask_pil, dtype=np.int32)

    if arr.max() > _MAX_RAW_VALUE:
        if STRICT_MODE:
            raise ValueError(
                f"[MASK ERROR] Raw pixel value {arr.max()} not defined in CLASS_MAP"
            )
        else:
            arr = np.clip(arr, 0, _MAX_RAW_VALUE)

    converted = _LOOKUP[arr]

    # Detect unknown values
    if (converted == -1).any():
        if STRICT_MODE:
            unknown_vals = np.unique(arr[converted == -1])
            raise ValueError(
                f"[MASK ERROR] Unknown raw pixel values found: {unknown_vals}"
            )
        elif IGNORE_UNKNOWN:
            converted[converted == -1] = 0  # map to background
        else:
            converted[converted == -1] = 0  # safe fallback

    return converted.astype(np.uint8)


# =========================================================
# DEBUG UTILITIES (Very Useful for IoU Investigation)
# =========================================================

def debug_raw_values(mask_pil: Image.Image):
    """
    Print unique raw pixel values inside mask
    """
    arr = np.asarray(mask_pil)
    print("Unique RAW mask values:", np.unique(arr))


def debug_converted_values(mask_pil: Image.Image):
    """
    Print unique class indices after conversion
    """
    converted = convert_mask(mask_pil)
    print("Unique CONVERTED class IDs:", np.unique(converted))


def debug_class_pixel_distribution(mask_pil: Image.Image):
    """
    Print pixel count per class in a mask
    """
    converted = convert_mask(mask_pil)
    counts = [(cls, np.sum(converted == cls)) for cls in range(NUM_CLASSES)]
    print("Class Pixel Distribution:", counts)


def visualize_converted_mask(mask_pil: Image.Image):
    """
    Display converted mask using matplotlib
    """
    import matplotlib.pyplot as plt

    converted = convert_mask(mask_pil)

    plt.figure(figsize=(8, 5))
    plt.imshow(converted)
    plt.title("Converted Class Mask")
    plt.colorbar()
    plt.tight_layout()
    plt.show()