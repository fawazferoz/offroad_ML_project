"""
Class Map — Segmentation Labels
Robust + Training Ready Version
Raw pixel values → Continuous class IDs
"""

# =========================================================
# RAW PIXEL VALUE → CLASS ID
# =========================================================

CLASS_MAP = {
    0: 0,        # Background
    100: 1,      # Trees
    200: 2,      # Lush Bushes
    300: 3,      # Dry Grass
    500: 4,      # Dry Bushes
    550: 5,      # Ground Clutter
    700: 6,      # Logs
    800: 7,      # Rocks
    7100: 8,     # Landscape
    10000: 9     # Sky
}

NUM_CLASSES = len(set(CLASS_MAP.values()))

# Optional: if you ever want to ignore a class
IGNORE_INDEX = None   # set to 255 if needed


# =========================================================
# VALIDATION CHECK
# =========================================================

assert max(CLASS_MAP.values()) == NUM_CLASSES - 1, \
    "Class IDs must be continuous from 0 to NUM_CLASSES-1"

assert min(CLASS_MAP.values()) == 0, \
    "Class IDs must start from 0"


# =========================================================
# CLASS NAMES
# =========================================================

CLASS_NAMES = {
    0: "Background",
    1: "Trees",
    2: "Lush Bushes",
    3: "Dry Grass",
    4: "Dry Bushes",
    5: "Ground Clutter",
    6: "Logs",
    7: "Rocks",
    8: "Landscape",
    9: "Sky"
}


# =========================================================
# CLASS COLORS (Visualization Only)
# =========================================================

CLASS_COLORS = {
    0: (0, 0, 0),          # Background - Black
    1: (34, 139, 34),      # Trees - Forest Green
    2: (0, 255, 0),        # Lush Bushes - Bright Green
    3: (189, 183, 107),    # Dry Grass - Khaki
    4: (160, 82, 45),      # Dry Bushes - Brown
    5: (205, 133, 63),     # Ground Clutter - Peru
    6: (139, 69, 19),      # Logs - SaddleBrown
    7: (128, 128, 128),    # Rocks - Gray
    8: (70, 130, 180),     # Landscape - SteelBlue
    9: (135, 206, 235)     # Sky - LightSkyBlue
}


# =========================================================
# SAFE MASK CONVERSION FUNCTION
# =========================================================

def convert_mask(mask_array):
    """
    Convert raw pixel mask to continuous class IDs.
    Ensures unknown labels are mapped to background.
    """
    import numpy as np

    mask_array = np.array(mask_array).astype(np.int32)
    new_mask = np.zeros_like(mask_array, dtype=np.uint8)

    for raw_value, class_id in CLASS_MAP.items():
        new_mask[mask_array == raw_value] = class_id

    return new_mask


# =========================================================
# CLASS WEIGHT GENERATOR (FOR TRAINING)
# =========================================================

def generate_inverse_frequency_weights(class_pixel_counts):
    """
    Generate inverse-frequency class weights.
    Use after computing pixel distribution per class.
    """
    import numpy as np

    counts = np.array(class_pixel_counts, dtype=np.float32)

    # Avoid division by zero
    counts[counts == 0] = 1.0

    weights = 1.0 / counts
    weights = weights / weights.sum() * len(counts)

    return weights.tolist()


# =========================================================
# OPTIONAL: COMPUTE CLASS DISTRIBUTION FROM MASKS
# =========================================================

def compute_class_distribution(mask_folder):
    """
    Scan all masks in a folder and compute pixel counts per class.
    Useful for better class weighting.
    """
    import os
    import numpy as np
    from PIL import Image

    counts = np.zeros(NUM_CLASSES, dtype=np.int64)

    for file in os.listdir(mask_folder):
        mask = Image.open(os.path.join(mask_folder, file))
        mask = convert_mask(mask)
        for cls in range(NUM_CLASSES):
            counts[cls] += np.sum(mask == cls)

    return counts.tolist()