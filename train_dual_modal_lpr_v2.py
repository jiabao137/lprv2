import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import cv2
import numpy as np
import os


# ==========================================
# 0. 配置与 70 类字符集 (与之前对齐)
# ==========================================
class Config:
    RAW_CROP_DIRS = [r"E:\PythonProject10\crop_output1", r"E:\PythonProject10\crop_output2"]
    ANN_PATH = r"E:\PythonProject10\annotation_output\merged_annotation.txt"
    MODEL_SAVE_PATH = "student_model_v2.pth"

    CHARS = ["皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑", "苏", "浙", "京", "闽", "赣", "鲁",
             "豫", "鄂", "湘", "粤", "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁", "新",
             "警", "学", "O"] + [chr(ord('A') + i) for i in range(26)] + [str(i) for i in range(10)]
    CHAR_DICT = {char: i for i, char in enumerate(CHARS)}
    NUM_CLASSES = len(CHARS)
    NUM_POSITIONS = 7  # 标准车牌 7 位
    TEMPERATURE = 4.0


# ==========================================
# 1. Student 模型 (多头分类架构)
# ==========================================
class StudentNetV2(nn.Module):
    def __init__(self, num_classes, num_pos):
        super(StudentNetV2, self).__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.sfem = nn.LSTM(128, 128, bidirectional=True, batch_first=True)
        self.self_attn = nn.MultiheadAttention(256, num_heads=4)

        # 核心：为 7 个位置分别设置分类头
        self.heads = nn.ModuleList([nn.Linear(256, num_classes) for _ in range(num_pos)])

    def forward(self, x):
        feat = self.backbone(x)
        b, c, h, w = feat.shape
        x = feat.permute(0, 2, 3, 1).reshape(b, h * w, c)
        x, _ = self.sfem(x)
        x = x.permute(1, 0, 2)
        attn_out, _ = self.self_attn(x, x, x)
        x = attn_out.permute(1, 0, 2)

        feature_vector = x.mean(dim=1)
        # 输出 7 个位置的 logits
        logits_list = [head(feature_vector) for head in self.heads]
        return logits_list, feat


# ==========================================
# 2. 数据处理 (返回 7 位标签)
# ==========================================
class LPRMultiPosDataset(Dataset):
    def __init__(self, ann_path, crop_dirs):
        self.samples = []
        with open(ann_path, 'r', encoding='utf-8-sig') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) < 2 or len(parts[1]) < 7: continue
                fname, label = parts[0], parts[1][:7]  # 强制取前 7 位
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

        # 将 7 位字符串转为索引序列
        label_indices = torch.tensor([Config.CHAR_DICT.get(c, 0) for c in label_str], dtype=torch.long)
        return raw_t, label_indices


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = LPRMultiPosDataset(Config.ANN_PATH, Config.RAW_CROP_DIRS)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    student = StudentNetV2(Config.NUM_CLASSES, Config.NUM_POSITIONS).to(device)
    optimizer = torch.optim.Adam(student.parameters(), lr=1e-4)

    print(f"开始整牌识别训练 (7 Positions)，样本数: {len(dataset)}")
    for epoch in range(15):  # 增加 epoch 以学习更多特征
        student.train()
        epoch_loss = 0
        for raw, labels in loader:
            raw, labels = raw.to(device), labels.to(device)

            # 获取 7 个位置的预测
            logits_list, _ = student(raw)

            # 计算 7 个位置的总 Loss
            loss = 0
            for i in range(Config.NUM_POSITIONS):
                loss += F.cross_entropy(logits_list[i], labels[:, i])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        print(f"Epoch {epoch} | Total Loss: {epoch_loss / len(loader):.4f}")

    torch.save(student.state_dict(), Config.MODEL_SAVE_PATH)
    print(f"✅ 模型已保存至 {Config.MODEL_SAVE_PATH}")


if __name__ == "__main__": train()