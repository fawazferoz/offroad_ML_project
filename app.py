# ===============================================
# SEGMENTATION DASHBOARD — FINAL PROFESSIONAL VERSION
# ===============================================

import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
import os
import cv2
import json
import time
import albumentations as A
from albumentations.pytorch import ToTensorV2

from class_map import CLASS_COLORS, NUM_CLASSES


# ===============================================
# GLOBAL STYLE
# ===============================================

st.set_page_config(layout="wide")

st.markdown("""
<style>
html, body, [class*="css"]  {
    font-family: 'Segoe UI', sans-serif;
}

.notice-box {
    background-color: #1f2937;
    padding: 18px;
    border-radius: 10px;
    border-left: 6px solid #22c55e;
    font-size: 15px;
    line-height: 1.6;
}

.legend-box {
    padding: 6px 10px;
    border-radius: 6px;
    font-size: 13px;
    margin-bottom: 5px;
    text-align: center;
    color: white;
}
</style>
""", unsafe_allow_html=True)

st.title("🌲 AI Landscape Segmentation Dashboard")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

H, W = 504, 896


# ===============================================
# MODEL
# ===============================================

class SegHead(nn.Module):
    def __init__(self, in_ch, out_ch, tokenW, tokenH):
        super().__init__()
        self.H, self.W = tokenH, tokenW

        self.decoder = nn.Sequential(
            nn.Conv2d(in_ch, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.GELU(),
            nn.Conv2d(512, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(128, out_ch, 1)
        )

    def forward(self, x):
        B, N, C = x.shape
        x = x.reshape(B, self.H, self.W, C).permute(0, 3, 1, 2)
        return self.decoder(x)


@st.cache_resource
def load_model():
    backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
    backbone.to(device)
    backbone.eval()

    dummy = torch.randn(1, 3, H, W).to(device)
    tokens = backbone.forward_features(dummy)["x_norm_patchtokens"]
    emb_dim = tokens.shape[2]

    head = SegHead(emb_dim, NUM_CLASSES, W//14, H//14)
    head.load_state_dict(torch.load("runs/best.pth", map_location=device))
    head.to(device)
    head.eval()

    return backbone, head


backbone, head = load_model()


# ===============================================
# TRANSFORM + PREDICT
# ===============================================

transform = A.Compose([
    A.Resize(H, W),
    A.Normalize((0.485,0.456,0.406),
                (0.229,0.224,0.225)),
    ToTensorV2()
])


def predict(image):
    img_np = np.array(image)
    data = transform(image=img_np)
    tensor = data["image"].unsqueeze(0).to(device)

    start = time.time()

    with torch.no_grad():
        tokens = backbone.forward_features(tensor)["x_norm_patchtokens"]
        logits = head(tokens)
        logits = F.interpolate(
            logits,
            tensor.shape[2:],
            mode="bilinear",
            align_corners=False
        )
        pred = torch.argmax(logits, dim=1).squeeze().cpu().numpy()

    inference_time = (time.time() - start) * 1000
    return pred, inference_time


def colorize_mask(mask):
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)

    for class_id, color in CLASS_COLORS.items():
        color_mask[mask == class_id] = color

    return color_mask


# ===============================================
# MAIN TOP LAYOUT
# ===============================================

left_col, right_col = st.columns([1, 1.2])


# ===============================================
# LEFT — INFERENCE
# ===============================================

with left_col:

    st.header("🔍 Live Inference")

    uploaded_file = st.file_uploader(
        "Upload landscape image",
        type=["jpg","png","jpeg"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")
        mask, inf_time = predict(image)

        st.image(image, caption="Original Image", use_container_width=True)

        color_mask = colorize_mask(mask)
        resized_original = np.array(image.resize((W, H)))
        overlay = cv2.addWeighted(resized_original, 0.6, color_mask, 0.4, 0)

        st.image(overlay,
                 caption="Segmentation Overlay",
                 use_container_width=True)

        st.success(f"Inference Time: {inf_time:.2f} ms")

        # Legend
        st.markdown("### 🧾 Class Legend")
        legend_cols = st.columns(5)

        for i, (class_id, color) in enumerate(CLASS_COLORS.items()):
            rgb = f"rgb({color[0]},{color[1]},{color[2]})"
            legend_cols[i % 5].markdown(
                f"<div class='legend-box' style='background:{rgb}'>"
                f"{class_id}</div>",
                unsafe_allow_html=True
            )


# ===============================================
# RIGHT — TRAINING KPIs + CURVE
# ===============================================

with right_col:

    st.header("📊 Training Overview")

    if os.path.exists("runs/metrics.csv"):

        metrics_df = pd.read_csv("runs/metrics.csv")

        colA, colB, colC = st.columns(3)

        colA.metric("Best IoU",
                    f"{metrics_df['val_iou'].max():.4f}")

        colB.metric("Final IoU",
                    f"{metrics_df['val_iou'].iloc[-1]:.4f}")

        if os.path.exists("analytics/dataset_stats.json"):
            with open("analytics/dataset_stats.json") as f:
                stats = json.load(f)
            colC.metric("Avg Inference (ms)",
                        f"{stats['mean_inference_time_ms']:.2f}")

        st.markdown("### 📈 Training Curve")

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=metrics_df["epoch"],
            y=metrics_df["train_loss"],
            mode='lines+markers',
            name='Train Loss',
            line=dict(color='#f97316', width=3)
        ))

        fig.add_trace(go.Scatter(
            x=metrics_df["epoch"],
            y=metrics_df["val_iou"],
            mode='lines+markers',
            name='Validation IoU',
            line=dict(color='#22c55e', width=3)
        ))

        fig.update_layout(
            height=420,
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)


# ===============================================
# PER CLASS IOU
# ===============================================

if os.path.exists("analytics/per_class.csv"):

    st.markdown("---")
    st.header("🏷 Per Class Performance")

    per_class = pd.read_csv("analytics/per_class.csv")
    per_class = per_class.sort_values("iou", ascending=False)

    fig2 = px.bar(
        per_class,
        x="class_name",
        y="iou",
        color="iou",
        color_continuous_scale="viridis",
        height=450
    )

    fig2.update_layout(
        template="plotly_dark",
        xaxis_title="Class Category",
        yaxis_title="IoU Score"
    )

    st.plotly_chart(fig2, use_container_width=True)


# ===============================================
# CONFUSION MATRIX
# ===============================================

if os.path.exists("analytics/confusion.csv"):

    st.markdown("---")
    st.header("🔥 Confusion Matrix")

    st.markdown("""
    <div class="notice-box">
    <b>How to Read This Matrix:</b><br><br>
    • Rows → Actual Class (Ground Truth)<br>
    • Columns → Predicted Class<br>
    • Bright diagonal → Correct predictions<br>
    • Off-diagonal values → Misclassifications
    </div>
    """, unsafe_allow_html=True)

    conf = np.loadtxt("analytics/confusion.csv", delimiter=",")

    if os.path.exists("analytics/per_class.csv"):
        class_df = pd.read_csv("analytics/per_class.csv")
        class_labels = class_df["class_name"].tolist()
    else:
        class_labels = [f"Class {i}" for i in range(NUM_CLASSES)]

    fig3 = px.imshow(
        conf,
        x=class_labels,
        y=class_labels,
        color_continuous_scale="plasma",
        aspect="auto",
        labels=dict(
            x="Predicted Class",
            y="Actual Class",
            color="Pixel Count"
        )
    )

    fig3.update_layout(
        height=550,
        template="plotly_dark"
    )

    fig3.update_xaxes(tickangle=45)

    st.plotly_chart(fig3, use_container_width=True)