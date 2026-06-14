import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
import os

# ==========================================
# 1. 路径与核心配置
# ==========================================
PRETRAINED_MODEL = r"E:\PythonProject10\student_model_v4.pth"
IMG_DIR = r"C:\Users\lenovo\Desktop\UH\2026-4-24\benchmarks-master\benchmarks-master\endtoend\br\cropped_images"
LABEL_FILE = r"C:\Users\lenovo\Desktop\UH\2026-4-24\benchmarks-master\benchmarks-master\endtoend\br\val_br_cropped.txt"
SAVE_PATH = r"E:\PythonProject10\student_v4_br_ruthless.pth"

# 提高学习率以冲破“空白预测”的局部最优解
LR = 1e-4
EPOCHS = 80
BATCH_SIZE = 8

CHARS = [
    '皖', '沪', '津', '渝', '冀', '晋', '蒙', '辽', '吉', '黑', '苏', '浙', '京', '闽', '赣', '鲁', '豫', '鄂', '湘',
    '粤', '桂', '琼', '川', '贵', '云', '藏', '陕', '甘', '青', '宁', '新',
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K', 'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y',
    'Z',
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '-'
]
while len(CHARS) < 70: CHARS.append(f"blank")
CHARS_DICT = {char: i for i, char in enumerate(CHARS)}


# ==========================================
# 2. 增强型数据类：实施标签空间对齐
# ==========================================
class AlignedBRDataset(Dataset):
    def __init__(self, img_dir, label_file):
        self.img_dir = img_dir
        with open(label_file, "r", encoding="utf-8") as f:
            self.lines = f.readlines()

    def __len__(self): return len(self.lines)

    def __getitem__(self, idx):
        img_name, raw_label = self.lines[idx].strip().split('\t')

        # --- 核心修复：将 7 位纯字符映射为 7 位“带横线”序列 ---
        # 巴西车牌物理序列是: [L1][L2][L3][横线][D1][D2][D3][D4]
        # 我们强行让 7 个 Head 对应前 7 个视觉位: [L1][L2][L3][横线][D1][D2][D3]
        # 这样 Head 4 会专门学习识别那个短横线，从而消除后面位置的累积偏差
        aligned_label = raw_label[:3] + "-" + raw_label[3:6]

        img = cv2.imread(os.path.join(self.img_dir, img_name))
        # 缩放至 V4 标准输入
        img = cv2.resize(img, (100, 32))
        img = img.transpose(2, 0, 1) / 255.0

        indices = [CHARS_DICT.get(c, 69) for c in aligned_label]
        return torch.FloatTensor(img), torch.LongTensor(indices)


# ==========================================
# 3. StudentNet V4 架构
# ==========================================
class StudentNet(nn.Module):
    def __init__(self):
        super(StudentNet, self).__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.sfem = nn.LSTM(128, 128, bidirectional=True, batch_first=True)
        self.self_attn = nn.MultiheadAttention(embed_dim=256, num_heads=4)
        self.heads = nn.ModuleList([nn.Linear(256, 70) for _ in range(7)])

    def forward(self, x):
        feat = self.backbone(x)
        b, c, h, w = feat.shape
        x = feat.permute(0, 2, 3, 1).reshape(b, h * w, c)
        x, _ = self.sfem(x)
        x = x.permute(1, 0, 2)
        attn_out, _ = self.self_attn(x, x, x)
        x = attn_out.permute(1, 0, 2)
        avg_pool = x.size(1) // 7
        logits = [self.heads[i](x[:, i * avg_pool:(i + 1) * avg_pool, :].mean(dim=1)) for i in range(7)]
        return logits


# ==========================================
# 4. 训练程序
# ==========================================
def train_ruthless():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StudentNet().to(device)

    # 加载 CCPD 预训练权重
    model.load_state_dict(torch.load(PRETRAINED_MODEL, map_location=device))
    print("🚀 启动巴西车牌极限对齐训练 (Hyphen-Injected)...")

    loader = DataLoader(AlignedBRDataset(IMG_DIR, LABEL_FILE), batch_size=BATCH_SIZE, shuffle=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    model.train()
    for epoch in range(EPOCHS):
        total_loss = 0
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = sum([criterion(logits[i], labels[:, i]) for i in range(7)])
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch + 1}/{EPOCHS}], Ruthless-Loss: {total_loss / len(loader):.4f}")

    torch.save(model.state_dict(), SAVE_PATH)
    print(f"🎉 训练完成，模型已保存至: {SAVE_PATH}")


if __name__ == "__main__":
    train_ruthless()