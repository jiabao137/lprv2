import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
import os

# ==========================================
# 1. 核心路径配置
# ==========================================
# 必须加载在 5200 张 CCPD 上练好“内功”的基础权重
PRETRAINED_MODEL = r"E:\PythonProject10\student_model_v4.pth"
IMG_DIR = r"C:\Users\lenovo\Desktop\UH\2026-4-24\benchmarks-master\benchmarks-master\endtoend\eu\cropped_images"
LABEL_FILE = r"C:\Users\lenovo\Desktop\UH\2026-4-24\benchmarks-master\benchmarks-master\endtoend\eu\val_eu_cropped.txt"
# 保存为“对齐版”权重
SAVE_PATH = r"E:\PythonProject10\student_v4_eu_finetuned.pth"

# 微调参数：保持极小学习率，防止破坏 Backbone 特征提取能力
LR = 5e-5
EPOCHS = 80  # 稍微增加轮数，让模型适应新的空间分布
BATCH_SIZE = 8

# 70类字典：必须与 V4 架构严格对应
CHARS = [
    '皖', '沪', '津', '渝', '冀', '晋', '蒙', '辽', '吉', '黑', '苏', '浙', '京', '闽', '赣', '鲁', '豫', '鄂', '湘',
    '粤', '桂', '琼', '川', '贵', '云', '藏', '陕', '甘', '青', '宁', '新',
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K', 'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y',
    'Z',
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '-'
]
while len(CHARS) < 70: CHARS.append(f"blank_{len(CHARS)}")
CHARS_DICT = {char: i for i, char in enumerate(CHARS)}


# ==========================================
# 2. 空间对齐预处理 (Smart Cropping)
# ==========================================
def apply_adaptive_alignment(img):
    """
    削掉左侧 15% 的 SK 蓝条，使 7 位标签与 7 个分类头在空间上物理对齐。

    """
    h, w, _ = img.shape
    # 物理性移除干扰区，将字符 R 推向 Head 1 的感知中心
    left_cut = int(w * 0.15)
    right_cut = int(w * 0.98)
    img_cropped = img[:, left_cut:right_cut]

    # 应用 CLAHE 增强边缘对比度，辅助 Self-Attention 捕获几何特征
    lab = cv2.cvtColor(img_cropped, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)


class EULPRDataset(Dataset):
    def __init__(self, img_dir, label_file):
        self.img_dir = img_dir
        with open(label_file, "r", encoding="utf-8") as f:
            self.lines = f.readlines()

    def __len__(self): return len(self.lines)

    def __getitem__(self, idx):
        img_name, label_str = self.lines[idx].strip().split('\t')
        img = cv2.imread(os.path.join(self.img_dir, img_name))

        # 训练时即应用空间对齐
        img = apply_adaptive_alignment(img)
        img = cv2.resize(img, (100, 32))
        img = img.transpose(2, 0, 1) / 255.0

        # 标签处理 (RK906AJ -> 7个索引)
        label_indices = [CHARS_DICT.get(c, CHARS_DICT['-']) for c in label_str]
        while len(label_indices) < 7: label_indices.append(CHARS_DICT['-'])
        return torch.FloatTensor(img), torch.LongTensor(label_indices[:7])


# ==========================================
# 3. 定义 V4 网络架构
# ==========================================
class StudentNet(nn.Module):
    def __init__(self, num_classes=70):
        super(StudentNet, self).__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.sfem = nn.LSTM(128, 128, bidirectional=True, batch_first=True)
        self.self_attn = nn.MultiheadAttention(embed_dim=256, num_heads=4)
        self.heads = nn.ModuleList([nn.Linear(256, num_classes) for _ in range(7)])

    def forward(self, x):
        feat = self.backbone(x)  #
        b, c, h, w = feat.shape
        x = feat.permute(0, 2, 3, 1).reshape(b, h * w, c)
        x, _ = self.sfem(x)

        x = x.permute(1, 0, 2)
        attn_out, _ = self.self_attn(x, x, x)
        x = attn_out.permute(1, 0, 2)

        # 空间特征切片：将对齐后的特征图均分为 7 份
        avg_pool = x.size(1) // 7
        logits = [self.heads[i](x[:, i * avg_pool:(i + 1) * avg_pool, :].mean(dim=1)) for i in range(7)]
        return logits


# ==========================================
# 4. 训练程序
# ==========================================
def train_aligned():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StudentNet(num_classes=len(CHARS)).to(device)

    # 加载 CCPD 预训练权重实现知识迁移
    model.load_state_dict(torch.load(PRETRAINED_MODEL, map_location=device))
    print("✅ Pre-trained V4 loaded. Training with 15% Left-Crop Alignment...")

    loader = DataLoader(EULPRDataset(IMG_DIR, LABEL_FILE), batch_size=BATCH_SIZE, shuffle=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    model.train()
    for epoch in range(EPOCHS):
        loss_val = 0
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            # 计算 7 个分类头的联合损失
            l_total = sum([criterion(logits[i], labels[:, i]) for i in range(7)])
            l_total.backward()
            optimizer.step()
            loss_val += l_total.item()

        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch + 1}/{EPOCHS}], Aligned Loss: {loss_val / len(loader):.4f}")

    torch.save(model.state_dict(), SAVE_PATH)
    print(f"🎉 Aligned Model saved to: {SAVE_PATH}")


if __name__ == "__main__":
    train_aligned()