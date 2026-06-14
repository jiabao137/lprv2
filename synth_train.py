import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
import os

# ==========================================
# 1. 路径与核心配置 (合成数据专用)
# ==========================================
# 注意：这里我们从随机初始化开始训练，或者加载基础 V4 权重
# 建议加载基础权重，以验证模型是否能通过合成数据“洗掉”汉字偏见
PRETRAINED_MODEL = r"E:\PythonProject10\student_model_v4.pth"
IMG_DIR_TRAIN = r"E:\PythonProject11\dataset\images\train"
LABEL_FILE_TRAIN = r"E:\PythonProject11\dataset\labels\train.txt"
SAVE_PATH = r"E:\PythonProject10\student_v4_synthetic.pth"

# 训练参数
LR = 1e-4
EPOCHS = 80
BATCH_SIZE = 32  # 合成数据简单，可以适当加大 Batch

# 字典：保持与 V4 架构一致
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
# 2. 合成数据专用 Dataset
# ==========================================
class SynthDataset(Dataset):
    def __init__(self, img_dir, label_file):
        self.img_dir = img_dir
        with open(label_file, "r", encoding="utf-8") as f:
            self.lines = f.readlines()

    def __len__(self): return len(self.lines)

    def __getitem__(self, idx):
        # 解析格式: 000001.jpg ABC1234
        line_parts = self.lines[idx].strip().split(' ')
        img_name, label_str = line_parts[0], line_parts[1]

        img_path = os.path.join(self.img_dir, img_name)
        img = cv2.imread(img_path)
        if img is None:  # 容错处理
            img = np.zeros((32, 100, 3), dtype=np.uint8)

        # 统一缩放至 100x32
        img = cv2.resize(img, (100, 32))
        img = img.transpose(2, 0, 1) / 255.0

        # 转换为索引
        indices = [CHARS_DICT.get(c, 69) for c in label_str]
        return torch.FloatTensor(img), torch.LongTensor(indices[:7])


# ==========================================
# 3. StudentNet V4 架构
# ==========================================
class StudentNet(nn.Module):
    def __init__(self):
        super(StudentNet, self).__init__()
        # Backbone 提取底层视觉特征
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        # SFEM 模块捕捉空间序列关联
        self.sfem = nn.LSTM(128, 128, bidirectional=True, batch_first=True)
        # 自注意力机制强化字符间几何约束
        self.self_attn = nn.MultiheadAttention(embed_dim=256, num_heads=4)
        # 7 个独立分类头，完美对应 7 位字符
        self.heads = nn.ModuleList([nn.Linear(256, 70) for _ in range(7)])

    def forward(self, x):
        feat = self.backbone(x)
        b, c, h, w = feat.shape
        x = feat.permute(0, 2, 3, 1).reshape(b, h * w, c)
        x, _ = self.sfem(x)
        x = x.permute(1, 0, 2)
        attn_out, _ = self.self_attn(x, x, x)
        x = attn_out.permute(1, 0, 2)

        # 核心：空间等分切片
        avg_pool = x.size(1) // 7
        logits = [self.heads[i](x[:, i * avg_pool:(i + 1) * avg_pool, :].mean(dim=1)) for i in range(7)]
        return logits


# ==========================================
# 4. 训练程序
# ==========================================
def train_synth():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StudentNet().to(device)

    # 加载预训练权重进行领域迁移
    if os.path.exists(PRETRAINED_MODEL):
        model.load_state_dict(torch.load(PRETRAINED_MODEL, map_location=device))
        print("✅ Pre-trained V4 Loaded. Training on Synthetic Data...")
    else:
        print("⚠️ No pre-trained model found. Training from scratch.")

    loader = DataLoader(SynthDataset(IMG_DIR_TRAIN, LABEL_FILE_TRAIN), batch_size=BATCH_SIZE, shuffle=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    model.train()
    for epoch in range(EPOCHS):
        epoch_loss = 0
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()

            logits = model(imgs)
            # 联合损失函数：对 7 个槽位进行同步优化
            loss = sum([criterion(logits[i], labels[:, i]) for i in range(7)])

            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch + 1}/{EPOCHS}], Synth-Loss: {epoch_loss / len(loader):.4f}")

    # 保存合成数据微调后的模型
    torch.save(model.state_dict(), SAVE_PATH)
    print(f"🎉 Synthetic Model saved to: {SAVE_PATH}")


if __name__ == "__main__":
    train_synth()