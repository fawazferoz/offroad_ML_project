"""
Segmentation Training Script — FINAL ANALYTICS VERSION
Fully Stable + Dashboard Ready
"""

import random
import numpy as np
import torch
import os
import cv2
import json
import csv
import time
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from torch import nn
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2


# ======================
# FIX RANDOM SEED
# ======================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

set_seed(42)


# ================= Mask Mapping =================

value_map = {
    0: 0, 100: 1, 200: 2, 300: 3, 500: 4,
    550: 5, 700: 6, 800: 7, 7100: 8, 10000: 9
}

class_names = [
    "Background","Grass","Sand","Rock","Water",
    "Tree","Bush","Mud","Gravel","Obstacle"
]

n_classes = len(value_map)


def convert_mask(mask):
    arr = np.array(mask).astype(np.int32)
    new_arr = np.zeros_like(arr, dtype=np.uint8)
    for raw, new in value_map.items():
        new_arr[arr == raw] = new
    return new_arr


# ================= Dataset =================

class MaskDataset(Dataset):
    def __init__(self, data_dir, aug):
        self.image_dir = os.path.join(data_dir, 'Color_Images')
        self.mask_dir = os.path.join(data_dir, 'Segmentation')
        self.ids = sorted(os.listdir(self.image_dir))
        self.aug = aug

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        name = self.ids[idx]
        img = np.array(Image.open(os.path.join(self.image_dir, name)).convert("RGB"))
        mask = convert_mask(Image.open(os.path.join(self.mask_dir, name)))
        data = self.aug(image=img, mask=mask)
        return data["image"], data["mask"].long()


# ================= Decoder =================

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


# ================= MAIN =================

def main():

    base = os.path.dirname(__file__)
    os.makedirs(os.path.join(base, "runs"), exist_ok=True)
    os.makedirs(os.path.join(base, "analytics"), exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    batch_size = 4
    w, h = 896, 504
    epochs = 1

    train_aug = A.Compose([
        A.Resize(h, w),
        A.HorizontalFlip(p=0.5),
        A.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225)),
        ToTensorV2()
    ])

    val_aug = A.Compose([
        A.Resize(h, w),
        A.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225)),
        ToTensorV2()
    ])

    train_ds = MaskDataset(os.path.join(base,"train"), train_aug)
    val_ds = MaskDataset(os.path.join(base,"val"), val_aug)

    train_loader = DataLoader(train_ds, batch_size, True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size, False, num_workers=2)

    backbone = torch.hub.load("facebookresearch/dinov2","dinov2_vits14").to(device)

    for p in backbone.parameters():
        p.requires_grad = False

    sample,_ = next(iter(train_loader))
    emb = backbone.forward_features(sample.to(device))["x_norm_patchtokens"]
    emb_dim = emb.shape[2]

    head = SegHead(emb_dim, n_classes, w//14, h//14).to(device)

    ce_loss = nn.CrossEntropyLoss()
    opt = optim.AdamW(head.parameters(), lr=1e-4)

    best_iou = 0
    metrics_log = []

    # ================= TRAIN LOOP =================

    for epoch in range(epochs):

        head.train()
        train_losses = []

        for imgs, masks in tqdm(train_loader, desc=f"Epoch {epoch+1}"):

            imgs, masks = imgs.to(device), masks.to(device)

            tok = backbone.forward_features(imgs)["x_norm_patchtokens"]
            logits = head(tok)
            logits = F.interpolate(logits, imgs.shape[2:], mode="bilinear", align_corners=False)

            loss = ce_loss(logits, masks)

            opt.zero_grad()
            loss.backward()
            opt.step()

            train_losses.append(loss.item())

        # ================= VALIDATION =================

        head.eval()

        conf_matrix = np.zeros((n_classes, n_classes))
        val_losses = []
        inference_times = []

        with torch.no_grad():
            for imgs, masks in val_loader:

                start = time.time()

                imgs, masks = imgs.to(device), masks.to(device)

                tok = backbone.forward_features(imgs)["x_norm_patchtokens"]
                logits = head(tok)
                logits = F.interpolate(logits, imgs.shape[2:], mode="bilinear", align_corners=False)

                inference_times.append((time.time() - start) / imgs.shape[0])

                val_losses.append(ce_loss(logits, masks).item())

                preds = torch.argmax(logits, dim=1).cpu().numpy()
                targets = masks.cpu().numpy()

                for p, t in zip(preds, targets):
                    for gt, pr in zip(t.flatten(), p.flatten()):
                        conf_matrix[gt, pr] += 1

        # ================= Compute Mean IoU =================

        ious = []
        for i in range(n_classes):
            TP = conf_matrix[i,i]
            FP = conf_matrix[:,i].sum() - TP
            FN = conf_matrix[i,:].sum() - TP
            iou = TP / (TP + FP + FN + 1e-6)
            ious.append(iou)

        mean_iou = np.mean(ious)

        metrics_log.append([
            epoch+1,
            np.mean(train_losses),
            np.mean(val_losses),
            mean_iou
        ])

        print(f"Epoch {epoch+1} | IoU {mean_iou:.4f}")

        if mean_iou > best_iou:
            best_iou = mean_iou
            torch.save(head.state_dict(), os.path.join(base,"runs","best.pth"))

    # ================= SAVE METRICS =================

    with open(os.path.join(base,"runs","metrics.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch","train_loss","val_loss","val_iou"])
        writer.writerows(metrics_log)

    # ================= SAVE PER CLASS =================

    per_class_rows = []
    for i in range(n_classes):
        TP = conf_matrix[i,i]
        FP = conf_matrix[:,i].sum() - TP
        FN = conf_matrix[i,:].sum() - TP
        support = conf_matrix[i,:].sum()

        iou = TP / (TP + FP + FN + 1e-6)
        precision = TP / (TP + FP + 1e-6)
        recall = TP / (TP + FN + 1e-6)

        per_class_rows.append([i, class_names[i], iou, precision, recall, support])

    with open(os.path.join(base,"analytics","per_class.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class_id","class_name","iou","precision","recall","support"])
        writer.writerows(per_class_rows)

    # ================= SAVE CONFUSION =================

    np.savetxt(os.path.join(base,"analytics","confusion.csv"),
               conf_matrix, delimiter=",")

    # ================= SAVE DATASET STATS =================

    stats = {
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "num_classes": n_classes,
        "mean_inference_time_ms": float(np.mean(inference_times)*1000)
    }

    with open(os.path.join(base,"analytics","dataset_stats.json"), "w") as f:
        json.dump(stats, f, indent=4)

    print("✅ Analytics files saved successfully.")
    print("Best IoU:", best_iou)


if __name__ == "__main__":
    main()