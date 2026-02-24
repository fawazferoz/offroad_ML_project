# 🌲 AI Landscape Segmentation (Offroad Terrain Understanding)

Deep Learning based semantic segmentation system for off-road terrain classification using **DINOv2 Vision Transformer**.

---

## 🚀 Project Overview

This project performs **semantic segmentation** on off-road landscape images to classify terrain elements such as:

- 🌳 Trees
- 🌿 Bushes (Lush & Dry)
- 🌾 Grass
- 🪵 Logs
- 🪨 Rocks
- 🌄 Landscape
- ☁️ Sky
- Background

The system is built using:

- PyTorch
- DINOv2 (Vision Transformer backbone)
- Custom Segmentation Head
- Albumentations
- Streamlit Dashboard

---

## 🧠 Model Architecture

- **Backbone:** DINOv2 ViT-S/14
- **Decoder:** Lightweight CNN Segmentation Head
- **Input Resolution:** 350 × 700
- **Classes:** 10

---

## 📊 Performance

| Metric | Value |
|--------|--------|
| Best Validation IoU | ~0.53 |
| Final Accuracy | ~0.82 |
| Loss | ~0.80 |

---

## 🗂 Project Structure
