import torch
import torch.nn as nn
import cv2
import numpy as np
import os
from sklearn.metrics import confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. 配置参数 (指向 Ruthless 微调权重)
# ==========================================
MODEL_PATH = r"E:\PythonProject10\student_v4_br_ruthless.pth"
IMG_DIR = r"C:\Users\lenovo\Desktop\UH\2026-4-24\benchmarks-master\benchmarks-master\endtoend\br\cropped_images"
LABEL_FILE = r"C:\Users\lenovo\Desktop\UH\2026-4-24\benchmarks-master\benchmarks-master\endtoend\br\val_br_cropped.txt"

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
# 2. 定义 StudentNet V4 架构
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
        feat = self.backbone(x)
        b, c, h, w = feat.shape
        x = feat.permute(0, 2, 3, 1).reshape(b, h * w, c)
        x, _ = self.sfem(x)
        x = x.permute(1, 0, 2);
        attn_out, _ = self.self_attn(x, x, x);
        x = attn_out.permute(1, 0, 2)
        avg_pool = x.size(1) // 7
        logits = [self.heads[i](x[:, i * avg_pool:(i + 1) * avg_pool, :].mean(dim=1)) for i in range(7)]
        return logits


# ==========================================
# 3. 评估程序：生成 Position 1 & 7 混淆矩阵
# ==========================================
def run_evaluation():
    device = torch.device("cpu")
    model = StudentNet(num_classes=len(CHARS)).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    all_preds, all_labels = [], []
    with open(LABEL_FILE, "r", encoding="utf-8") as f:
        lines = f.readlines()

    print(f"🧐 正在对 {len(lines)} 张巴西极限裁剪样本进行对齐验证...")

    for line in lines:
        parts = line.strip().split('\t')
        if len(parts) < 2: continue
        img_name, raw_label = parts[0], parts[1]

        # --- 核心对齐：标签逻辑必须与训练一致 ---
        aligned_label = raw_label[:3] + "-" + raw_label[3:6]

        img = cv2.imread(os.path.join(IMG_DIR, img_name))
        img = cv2.resize(img, (100, 32))
        img = img.transpose(2, 0, 1) / 255.0
        img_tensor = torch.FloatTensor(img).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(img_tensor)
            preds = [torch.argmax(l, dim=1).item() for l in logits]

        label_indices = [CHARS_DICT.get(c, 69) for c in aligned_label]
        all_preds.append(preds)
        all_labels.append(label_indices)

    all_labels, all_preds = np.array(all_labels), np.array(all_preds)

    # 绘制 Position 1 (字母) 和 Position 7 (数字)
    for pos_idx, title in zip([0, 6], ["Position 1 (First Letter)", "Position 7 (Aligned Digit)"]):
        acc = accuracy_score(all_labels[:, pos_idx], all_preds[:, pos_idx])
        print(f"\n✅ {title} Accuracy: {acc * 100:.2f}%")

        present_labels = np.unique(np.concatenate([all_labels[:, pos_idx], all_preds[:, pos_idx]]))
        present_chars = [CHARS[i] for i in present_labels]
        cm = confusion_matrix(all_labels[:, pos_idx], all_preds[:, pos_idx], labels=present_labels)

        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=present_chars, yticklabels=present_chars)
        plt.title(f"{title} - FINAL ALIGNMENT SUCCESS\n(Model: student_v4_br_ruthless)")
        plt.show()


if __name__ == "__main__":
    run_evaluation()