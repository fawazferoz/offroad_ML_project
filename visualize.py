import cv2
import numpy as np
import os
from pathlib import Path

from mask_utils import convert_mask
from class_map import CLASS_COLORS, CLASS_MAP

# ======================
# SET MASK FOLDER HERE
# ======================

input_folder = r"train/Segmentation"
output_folder = os.path.join(input_folder, "colorized")
os.makedirs(output_folder, exist_ok=True)

# ======================
# COLLECT IMAGE FILES
# ======================

image_extensions = ['.png', '.jpg', '.jpeg', '.tiff', '.tif', '.bmp']
image_files = [
    f for f in Path(input_folder).iterdir()
    if f.is_file() and f.suffix.lower() in image_extensions
]

print(f"Found {len(image_files)} mask files")

# ======================
# PROCESS EACH MASK
# ======================

for image_file in image_files:

    # Read mask in original bit depth
    im = cv2.imread(str(image_file), cv2.IMREAD_UNCHANGED)

    if im is None:
        print(f"Skipping unreadable file: {image_file.name}")
        continue

    # Ensure single channel
    if len(im.shape) == 3:
        im = im[:, :, 0]

    # Convert raw mask to class-index mask
    try:
        from PIL import Image
        mask_pil = Image.fromarray(im)
        class_mask = convert_mask(mask_pil)
    except Exception as e:
        print(f"❌ Error in {image_file.name}: {e}")
        continue

    # Create color mask
    h, w = class_mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)

    for class_id, color in CLASS_COLORS.items():
        color_mask[class_mask == class_id] = color

    # Save
    out_path = os.path.join(output_folder, image_file.stem + ".png")
    cv2.imwrite(out_path, color_mask)

    print(f"Saved: {image_file.name}")

print("✅ Done — colorized masks saved properly")