import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import cv2
import numpy as np
import os

# ==========================================
# 0. Methodology Config (Section 0)
# ==========================================
class Config:
    # Paths remain consistent with your E: drive setup
    RAW_CROP_DIRS = [r"E:\PythonProject10\crop_output1", r"E:\PythonProject10\crop_output2"]
    ANN_PATH = r"E:\PythonProject10\annotation_output\merged_annotation.txt"
    MODEL_SAVE_PATH = "student_model_v4.pth"

    # Vocabulary Alignment (70 classes)
    CHARS = ["皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑", "苏", "浙", "京", "闽", "赣", "鲁",
             "豫", "鄂", "湘", "粤", "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁", "新",
             "警", "学", "O"] + [chr(ord('A') + i) for i in range(26)] + [str(i) for i in range(10)]
    CHAR_DICT = {char: i for i, char in enumerate(CHARS)}
    NUM_CLASSES = len(CHARS)  # 70 [cite: 112]
    NUM_POS = 7


# ==========================================
# 1. Student Network with Spatial Slicing
# ==========================================
class StudentNetV4(nn.Module):
    def __init__(self, num_classes=70, num_pos=7):
        super(StudentNetV4, self).__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.sfem = nn.LSTM(128, 128, bidirectional=True, batch_first=True)  # [cite: 51-52]
        self.self_attn = nn.MultiheadAttention(256, num_heads=4)  #
        self.heads = nn.ModuleList([nn.Linear(256, num_classes) for _ in range(num_pos)])

    def forward(self, x):
        feat = self.backbone(x)
        b, c, h, w = feat.shape
        x = feat.permute(0, 2, 3, 1).reshape(b, h * w, c)
        x, _ = self.sfem(x)
        x = x.permute(1, 0, 2)
        attn_out, _ = self.self_attn(x, x, x)
        x = attn_out.permute(1, 0, 2)

        # Spatial Feature Slicing to focus on individual plate regions
        seq_len = x.size(1)
        logits_list = []
        for i in range(len(self.heads)):
            start = int(i * (seq_len / len(self.heads)))
            end = int((i + 1) * (seq_len / len(self.heads)))
            pos_feat = x[:, start:end, :].mean(dim=1)
            logits_list.append(self.heads[i](pos_feat))
        return logits_list, feat


# ==========================================
# 2. Dataset Implementation
# ==========================================
class LPRDataset(Dataset):
    def __init__(self, ann_path, crop_dirs):
        self.samples = []
        if not os.path.exists(ann_path):
            print(f"❌ Error: Annotation not found at {ann_path}")
            return
        with open(ann_path, 'r', encoding='utf-8-sig') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) < 2 or len(parts[1]) < 7: continue
                fname, label = parts[0], parts[1][:7]
                for d in crop_dirs:
                    if os.path.exists(os.path.join(d, fname)):
                        self.samples.append((os.path.join(d, fname), label))
                        break

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label_str = self.samples[idx]
        img = cv2.resize(cv2.imread(path), (100, 32))
        raw_t = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0
        label_idx = torch.tensor([Config.CHAR_DICT.get(c, 0) for c in label_str])
        return raw_t, label_idx


# ==========================================
# 3. Training Execution with Positional Weighting
# ==========================================
def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Initializing Training V4 on {device}...")

    dataset = LPRDataset(Config.ANN_PATH, Config.RAW_CROP_DIRS)
    if len(dataset) == 0:
        print("❌ Dataset empty. Check paths!")
        return

    # FIX: Correctly defining the loader variable
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    # Apply higher weights to trailing positions to fix the "vertical line" bias [cite: 203-204]
    pos_weights = torch.tensor([1.0, 1.2, 1.2, 1.5, 1.8, 2.0, 3.0]).to(device)

    model = StudentNetV4(Config.NUM_CLASSES, Config.NUM_POS).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    for epoch in range(25):  # Increased epochs for alphanumeric convergence [cite: 214]
        model.train()
        epoch_loss = 0
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            logits_list, _ = model(imgs)

            # Sum weighted loss across all 7 positions [cite: 108-109]
            loss = sum(pos_weights[i] * F.cross_entropy(logits_list[i], labels[:, i])
                       for i in range(Config.NUM_POS))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        print(f"Epoch {epoch + 1}/25 | Avg Loss: {epoch_loss / len(loader):.4f}")

    torch.save(model.state_dict(), Config.MODEL_SAVE_PATH)
    print(f"✅ V4 Weights Saved: {Config.MODEL_SAVE_PATH}")


if __name__ == "__main__":
    train()