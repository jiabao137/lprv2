import torch
import cv2
import os
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import confusion_matrix
# 核心修改：从 v4 脚本导入模型和配置
from train_dual_modal_lpr_v4 import StudentNetV4, Config

# 设置中文字体以支持省份显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


class ValDataset(Dataset):
    def __init__(self, ann_path, crop_dirs):
        self.samples = []
        with open(ann_path, 'r', encoding='utf-8-sig') as f:
            for line in f:
                p = line.strip().split('\t')
                if len(p) >= 2 and len(p[1]) >= 7:
                    for d in crop_dirs:
                        if os.path.exists(os.path.join(d, p[0])):
                            self.samples.append((os.path.join(d, p[0]), p[1][:7]))
                            break

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label_str = self.samples[idx]
        img = cv2.resize(cv2.imread(path), (100, 32))
        tensor = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0
        return tensor, label_str


def run_evaluation_v4():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 加载 V4 模型定义 [cite: 474, 483]
    model = StudentNetV4(num_classes=Config.NUM_CLASSES, num_pos=Config.NUM_POS).to(device)

    if os.path.exists(Config.MODEL_SAVE_PATH):
        model.load_state_dict(torch.load(Config.MODEL_SAVE_PATH, map_location=device))
        print(f"✅ Successfully loaded V4 Weights from {Config.MODEL_SAVE_PATH}")
    else:
        print("❌ Error: student_model_v4.pth not found!")
        return

    dataset = ValDataset(Config.ANN_PATH, Config.RAW_CROP_DIRS)
    loader = DataLoader(dataset, batch_size=1)
    model.eval()

    pos_c = [0] * Config.NUM_POS
    y_true_p1, y_pred_p1 = [], []
    y_true_p7, y_pred_p7 = [], []
    idx_to_char = {i: c for i, c in enumerate(Config.CHARS)}

    with torch.no_grad():
        for img, label_raw in loader:
            img = img.to(device)
            logits_list, _ = model(img)  # 使用空间切片后的多头输出
            for i in range(Config.NUM_POS):
                p_idx = torch.argmax(logits_list[i], dim=1).item()
                p_char = idx_to_char.get(p_idx, "Miss")
                t_char = label_raw[0][i]
                if p_char == t_char: pos_c[i] += 1
                if i == 0: y_true_p1.append(t_char); y_pred_p1.append(p_char)
                if i == 6: y_true_p7.append(t_char); y_pred_p7.append(p_char)

    print("\n" + "=" * 50)
    print("      Position-wise Accuracy Report (V4)")
    print("-" * 50)
    for i in range(Config.NUM_POS):
        acc = pos_c[i] / len(dataset) * 100
        print(f"Position {i + 1}: {acc:.2f}%")
    print("=" * 50)

    # 绘制混淆矩阵（英文标题与坐标轴）[cite: 319-320]
    plot_cm(y_true_p1, y_pred_p1, Config.CHARS[:31] + ["Miss", "Other"],
            "Position 1 (Province) Confusion Matrix", "cm_p1_v4.png")
    plot_cm(y_true_p7, y_pred_p7,
            [str(i) for i in range(10)] + [chr(ord('A') + i) for i in range(26)] + ["Miss", "Other"],
            "Position 7 (Terminal) Confusion Matrix", "cm_p7_v4.png")


def plot_cm(y_true, y_pred, labels, title, path):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.title(title, fontsize=15, fontweight='bold')
    plt.xlabel("Predicted Character", fontsize=12)  # Lily 要求的英文坐标 [cite: 319]
    plt.ylabel("True Character", fontsize=12)
    plt.savefig(path, dpi=300);
    plt.close()


if __name__ == "__main__": run_evaluation_v4()