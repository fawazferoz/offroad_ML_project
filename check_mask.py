from PIL import Image
import numpy as np
from mask_utils import convert_mask
from class_map import CLASS_MAP, NUM_CLASSES

# 🔹 Change this path
mask_path = "path_to_one_mask.png"

mask = Image.open(mask_path).convert("L")

# ================= RAW VALUES =================
raw = np.array(mask)
raw_unique = np.unique(raw)

print("Raw unique values:", raw_unique)
print("Raw max value:", raw.max())
print("Raw min value:", raw.min())

# Check for unexpected raw values
unexpected = [v for v in raw_unique if v not in CLASS_MAP.keys()]
if unexpected:
    print("❌ Unexpected raw values found:", unexpected)
else:
    print("✅ All raw values exist in CLASS_MAP")

# ================= CONVERTED VALUES =================
converted = convert_mask(mask)
converted_unique = np.unique(converted)

print("\nConverted unique class IDs:", converted_unique)
print("Converted max class ID:", converted.max())
print("Converted min class ID:", converted.min())

# Check if class IDs are valid
if converted.max() >= NUM_CLASSES:
    print("❌ Converted mask has invalid class ID")
else:
    print("✅ Converted mask class IDs valid")

# ================= OPTIONAL VISUAL =================
import matplotlib.pyplot as plt

plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.title("Raw Mask")
plt.imshow(raw)
plt.colorbar()

plt.subplot(1,2,2)
plt.title("Converted Mask")
plt.imshow(converted)
plt.colorbar()

plt.tight_layout()
plt.show()