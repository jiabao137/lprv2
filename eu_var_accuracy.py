import torch
import torch.nn as nn
import cv2
import numpy as np
import os
from sklearn.metrics import confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. 配置参数 (指向你微调后的最新权重)
# ==========================================
MODEL_PATH = r"E:\PythonProject10\student_v4_eu_finetuned.pth"
IMG_DIR = r"C:\Users\lenovo\Desktop\UH\2026-4-24\benchmarks-master\benchmarks-master\endtoend\eu\cropped_images"
LABEL_FILE = r"C:\Users\lenovo\Desktop\UH\2026-4-24\benchmarks-master\benchmarks-master\endtoend\eu\val_eu_cropped.txt"

# 70类字典：必须与训练 v4 时严格一致
CHARS = [
    '皖', '沪', '津', '渝', '冀', '晋', '蒙', '辽', '吉', '黑', '苏', '浙', '京', '闽', '赣', '鲁', '豫', '鄂', '湘',
    '粤', '桂', '琼', '川', '贵', '云', '藏', '陕', '甘', '青', '宁', '新',
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K', 'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y',
    'Z',
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '-'
]
while len(CHARS) < 70:
    CHARS.append(f"blank_{len(CHARS)}")

CHARS_DICT = {char: i for i, char in enumerate(CHARS)}


# ==========================================
# 2. 核心修复：自适应裁剪与增强 (解决空间偏移)
# ==========================================
def apply_adaptive_preprocessing(img):
    """
    通过物理裁剪削掉左侧 SK 蓝条干扰，实现图像空间与 7 位标注的对齐。

    """
    h, w, _ = img.shape
    # 削掉左侧约 15% 的国别标志区，让第一个字母对齐第一个 Head
    left_cut = int(w * 0.15)
    # 削掉右侧约 2% 的边缘边框噪声
    right_cut = int(w * 0.98)
    img_cropped = img[:, left_cut:right_cut]

    # 应用 CLAHE 增强边缘特征，适配 Teacher 2 引导的特征空间
    lab = cv2.cvtColor(img_cropped, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)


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
        # 使用 heads 键名匹配权重文件
        self.heads = nn.ModuleList([nn.Linear(256, num_classes) for _ in range(7)])

    def forward(self, x):
        feat = self.backbone(x)
        b, c, h, w = feat.shape
        x = feat.permute(0, 2, 3, 1).reshape(b, h * w, c)
        x, _ = self.sfem(x)

        x = x.permute(1, 0, 2)
        attn_out, _ = self.self_attn(x, x, x)
        x = attn_out.permute(1, 0, 2)

        # 7-Head 空间特征切片逻辑  [cite: 3, 26-27]
        avg_pool = x.size(1) // 7
        logits = [self.heads[i](x[:, i * avg_pool:(i + 1) * avg_pool, :].mean(dim=1)) for i in range(7)]
        return logits


# ==========================================
# 4. 评估程序
# ==========================================
def run_evaluation():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = StudentNet(num_classes=len(CHARS)).to(device)
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Error: Model not found at {MODEL_PATH}")
        return

    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    print("✅ Success: Adaptive Alignment Model loaded.")

    all_preds, all_labels = [], []
    with open(LABEL_FILE, "r", encoding="utf-8") as f:
        lines = f.readlines()

    print(f"Analyzing {len(lines)} Slovakian samples with Spatial Compensation...")

    for line in lines:
        parts = line.strip().split('\t')
        if len(parts) < 2: continue
        img_name, label_str = parts[0], parts[1]

        img = cv2.imread(os.path.join(IMG_DIR, img_name))
        if img is None: continue

        # 应用自适应裁剪：将 9 位物理布局对齐为 7 位语义布局
        img = apply_adaptive_preprocessing(img)
        img = cv2.resize(img, (100, 32))
        img = img.transpose(2, 0, 1) / 255.0
        img_tensor = torch.FloatTensor(img).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(img_tensor)
            preds = [torch.argmax(l, dim=1).item() for l in logits]

        # 转换 7 位标签
        label_indices = [CHARS_DICT.get(c, CHARS_DICT['-']) for c in label_str]
        while len(label_indices) < 7: label_indices.append(CHARS_DICT['-'])

        all_preds.append(preds[:7])
        all_labels.append(label_indices[:7])

    all_labels, all_preds = np.array(all_labels), np.array(all_preds)

    print("\n--- Corrected Alignment Results ---")
    for i in range(7):
        acc = accuracy_score(all_labels[:, i], all_preds[:, i])
        print(f"Position {i + 1} Accuracy: {acc * 100:.2f}%")

    # 绘制核心混淆矩阵 (Position 7)
    pos_idx = 6
    present_labels = np.unique(np.concatenate([all_labels[:, pos_idx], all_preds[:, pos_idx]]))
    present_chars = [CHARS[i] for i in present_labels]
    cm = confusion_matrix(all_labels[:, pos_idx], all_preds[:, pos_idx], labels=present_labels)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=present_chars, yticklabels=present_chars)
    plt.title(f"Position 7 Confusion Matrix (Spatial Aligned)\nAKD-AMMF Student V4 Fine-tuned")
    plt.xlabel("Predicted Character")
    plt.ylabel("True Character")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_evaluation()