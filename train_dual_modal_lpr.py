import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import cv2
import numpy as np
import os


# ==========================================
# 0. 配置与 70 类字符集 (与 PaddleOCR 对齐)
# ==========================================
class Config:
    RAW_CROP_DIRS = [
        r"E:\PythonProject10\crop_output1",
        r"E:\PythonProject10\crop_output2"
    ]
    ANN_PATH = r"E:\PythonProject10\annotation_output\merged_annotation.txt"
    MODEL_SAVE_PATH = "student_model.pth"

    # 31省 + 3特殊(警/学/O) + 26字母 + 10数字 = 70类
    CHARS = ["皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑", "苏", "浙", "京", "闽", "赣", "鲁",
             "豫", "鄂", "湘", "粤", "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁", "新",
             "警", "学", "O"] + \
            [chr(ord('A') + i) for i in range(26)] + [str(i) for i in range(10)]
    CHAR_DICT = {char: i for i, char in enumerate(CHARS)}
    NUM_CLASSES = len(CHARS)  # 70
    TEMPERATURE = 4.0


# ==========================================
# 1. CDAWM 自适应权重模块
# ==========================================
class CDAWM(nn.Module):
    def __init__(self, alpha=1.0, beta=1.0):
        super(CDAWM, self).__init__()
        self.alpha, self.beta = alpha, beta

    def forward(self, t1_logits, t2_logits, labels, tau):
        ce1 = F.cross_entropy(t1_logits, labels, reduction='none')
        ce2 = F.cross_entropy(t2_logits, labels, reduction='none')
        w_c1 = 1.0 - torch.exp(-ce1) / (torch.exp(-ce1) + torch.exp(-ce2) + 1e-6)
        w_c2 = 1.0 - w_c1
        p1, p2 = F.softmax(t1_logits / tau, dim=1), F.softmax(t2_logits / tau, dim=1)
        w_d1 = torch.std(p1, dim=1) / (torch.std(p1, dim=1) + torch.std(p2, dim=1) + 1e-6)
        w_d2 = 1.0 - w_d1
        return (self.alpha * w_c1 + self.beta * w_d1).unsqueeze(1), \
            (self.alpha * w_c2 + self.beta * w_d2).unsqueeze(1)


# ==========================================
# 2. Student 模型 (带 Self-Attention 增强)
# ==========================================
class StudentNet(nn.Module):
    def __init__(self, num_classes):
        super(StudentNet, self).__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.sfem = nn.LSTM(128, 128, bidirectional=True, batch_first=True)
        # Lily 要求的核心：Self-Attention before Fusion
        self.self_attn = nn.MultiheadAttention(256, num_heads=4)
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        feat = self.backbone(x)
        b, c, h, w = feat.shape
        x = feat.permute(0, 2, 3, 1).reshape(b, h * w, c)
        x, _ = self.sfem(x)
        x = x.permute(1, 0, 2)
        attn_out, _ = self.self_attn(x, x, x)
        x = attn_out.permute(1, 0, 2)
        logits = self.classifier(x.mean(dim=1))
        return logits, feat


# ==========================================
# 3. 双模态数据读取 [cite: 161]
# ==========================================
class LPRDualModalDataset(Dataset):
    def __init__(self, ann_path, crop_dirs):
        self.samples = []
        with open(ann_path, 'r', encoding='utf-8-sig') as f:
            for line in f:
                fname, label = line.strip().split('\t')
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
        # 模拟增强模态 (CLAHE)
        enh_img = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(enh_img)
        l = cv2.createCLAHE(clipLimit=3.0).apply(l)
        enh_img = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
        enh_t = torch.from_numpy(enh_img.transpose(2, 0, 1)).float() / 255.0
        label_idx = Config.CHAR_DICT.get(label_str[0], 0)
        return raw_t, enh_t, torch.tensor(label_idx)


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = LPRDualModalDataset(Config.ANN_PATH, Config.RAW_CROP_DIRS)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    student = StudentNet(Config.NUM_CLASSES).to(device)
    teacher1 = StudentNet(Config.NUM_CLASSES).to(device).eval()
    teacher2 = StudentNet(Config.NUM_CLASSES).to(device).eval()
    cdawm = CDAWM().to(device)
    optimizer = torch.optim.Adam(student.parameters(), lr=1e-4)

    print(f"开始训练，样本数: {len(dataset)}")
    for epoch in range(10):
        total_loss = 0
        for raw, enh, labels in loader:
            raw, enh, labels = raw.to(device), enh.to(device), labels.to(device)
            with torch.no_grad():
                t1_logits, t1_f = teacher1(raw)
                t2_logits, t2_f = teacher2(enh)
            s_logits, s_f = student(raw)
            w1, w2 = cdawm(t1_logits, t2_logits, labels, Config.TEMPERATURE)
            loss_kd = F.kl_div(F.log_softmax(s_logits / Config.TEMPERATURE, dim=1),
                               F.softmax((w1 * t1_logits + w2 * t2_logits) / Config.TEMPERATURE, dim=1),
                               reduction='batchmean')
            loss = F.cross_entropy(s_logits, labels) + 10 * loss_kd + F.mse_loss(s_f, t2_f)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch} | Loss: {total_loss / len(loader):.4f}")

    torch.save(student.state_dict(), Config.MODEL_SAVE_PATH)
    print(f"✅ 模型已保存至 {Config.MODEL_SAVE_PATH}")


if __name__ == "__main__": train()