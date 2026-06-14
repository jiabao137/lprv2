import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
import os

# ==========================================
# 1. 核心路径配置 (巴西版专用)
# ==========================================
# 加载在 5200 张 CCPD 上训练好的基础 V4 权重
PRETRAINED_MODEL = r"E:\PythonProject10\student_model_v4.pth"
# 指向刚才由 br_preprocess.py 生成的数据目录
IMG_DIR = r"C:\Users\lenovo\Desktop\UH\2026-4-24\benchmarks-master\benchmarks-master\endtoend\br\cropped_images"
LABEL_FILE = r"C:\Users\lenovo\Desktop\UH\2026-4-24\benchmarks-master\benchmarks-master\endtoend\br\val_br_cropped.txt"
# 微调后的权重保存路径
SAVE_PATH = r"E:\PythonProject10\student_v4_br_finetuned.pth"

# 微调参数
LR = 5e-5  # 小学习率，防止破坏预训练的骨干网络特征
EPOCHS = 60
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
# 2. 图像预处理：CLAHE (对齐 Teacher 2 引导空间)
# ==========================================
def apply_br_enhancement(img):
    """
    应用对比度增强，帮助 Self-Attention 层更好地捕获字符几何细节。

    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)


class BRDataset(Dataset):
    def __init__(self, img_dir, label_file):
        self.img_dir = img_dir
        with open(label_file, "r", encoding="utf-8") as f:
            self.lines = f.readlines()

    def __len__(self): return len(self.lines)

    def __getitem__(self, idx):
        img_name, label_str = self.lines[idx].strip().split('\t')
        img = cv2.imread(os.path.join(self.img_dir, img_name))

        # 应用增强处理
        img = apply_br_enhancement(img)
        img = cv2.resize(img, (100, 32))
        img = img.transpose(2, 0, 1) / 255.0

        # 巴西 7 位标签转换 (3字母+4数字，无符号)
        label_indices = [CHARS_DICT.get(c, CHARS_DICT['-']) for c in label_str]
        while len(label_indices) < 7: label_indices.append(CHARS_DICT['-'])
        return torch.FloatTensor(img), torch.LongTensor(label_indices[:7])


# ==========================================
# 3. 定义 StudentNet V4 架构
# ==========================================
class StudentNet(nn.Module):
    def __init__(self, num_classes=70):
        super(StudentNet, self).__init__()
        # Backbone: MobileNetV3-Small 基础
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.sfem = nn.LSTM(128, 128, bidirectional=True, batch_first=True)
        self.self_attn = nn.MultiheadAttention(embed_dim=256, num_heads=4)
        # 使用 heads 键名以匹配 pth 权重
        self.heads = nn.ModuleList([nn.Linear(256, num_classes) for _ in range(7)])

    def forward(self, x):
        feat = self.backbone(x)
        b, c, h, w = feat.shape
        x = feat.permute(0, 2, 3, 1).reshape(b, h * w, c)
        x, _ = self.sfem(x)

        # Self-Attention 层：强化跨领域字符关联
        x = x.permute(1, 0, 2)
        attn_out, _ = self.self_attn(x, x, x)
        x = attn_out.permute(1, 0, 2)

        # 7-Head 空间切片：完美对齐 3字母+4数字 结构
        avg_pool = x.size(1) // 7
        logits = [self.heads[i](x[:, i * avg_pool:(i + 1) * avg_pool, :].mean(dim=1)) for i in range(7)]
        return logits


# ==========================================
# 4. 微调执行程序
# ==========================================
def train_br():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StudentNet(num_classes=len(CHARS)).to(device)

    # 加载预训练权重
    try:
        model.load_state_dict(torch.load(PRETRAINED_MODEL, map_location=device))
        print("✅ Pre-trained V4 Model Loaded. Starting Brazilian Fine-tuning...")
    except Exception as e:
        print(f"❌ Load Error: {e}")
        return

    loader = DataLoader(BRDataset(IMG_DIR, LABEL_FILE), batch_size=BATCH_SIZE, shuffle=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    model.train()
    for epoch in range(EPOCHS):
        epoch_loss = 0
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()

            logits = model(imgs)
            # 联合损失函数：对 7 个位置进行对齐优化
            loss = sum([criterion(logits[i], labels[:, i]) for i in range(7)])

            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch + 1}/{EPOCHS}], BR-Loss: {epoch_loss / len(loader):.4f}")

    # 保存微调后的巴西版模型
    torch.save(model.state_dict(), SAVE_PATH)
    print(f"🎉 Brazilian Aligned Model saved to: {SAVE_PATH}")


if __name__ == "__main__":
    train_br()