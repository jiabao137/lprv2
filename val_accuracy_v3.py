import torch
import cv2
import os
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import confusion_matrix
from train_dual_modal_lpr_v3 import StudentNetV3, Config

# 解决混淆矩阵中文字符显示问题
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


def run_evaluation_v3():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 修正：现在 Config 中有 NUM_POS 属性了
    model = StudentNetV3(num_classes=Config.NUM_CLASSES, num_pos=Config.NUM_POS).to(device)

    if os.path.exists(Config.MODEL_SAVE_PATH):
        model.load_state_dict(torch.load(Config.MODEL_SAVE_PATH, map_location=device))
        print("✅ Weights loaded.")
    else:
        print("❌ Model not found!")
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
            logits_list, _ = model(img)
            for i in range(Config.NUM_POS):
                p_idx = torch.argmax(logits_list[i], dim=1).item()
                p_char = idx_to_char.get(p_idx, "Miss")
                t_char = label_raw[0][i]
                if p_char == t_char: pos_c[i] += 1
                if i == 0: y_true_p1.append(t_char); y_pred_p1.append(p_char)
                if i == 6: y_true_p7.append(t_char); y_pred_p7.append(p_char)

    print("\nAccuracy Report:")
    for i in range(Config.NUM_POS):
        print(f"Position {i + 1}: {pos_c[i] / len(dataset) * 100:.2f}%")

    # 绘图逻辑 (cm_p1_v3.png 和 cm_p7_v3.png)
    plot_cm(y_true_p1, y_pred_p1, Config.CHARS[:31] + ["Miss", "Other"], "Position 1 (Province)", "cm_p1_v3.png")
    plot_cm(y_true_p7, y_pred_p7,
            [str(i) for i in range(10)] + [chr(ord('A') + i) for i in range(26)] + ["Miss", "Other"],
            "Position 7 (Terminal)", "cm_p7_v3.png")


def plot_cm(y_true, y_pred, labels, title, path):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.title(f"{title} Confusion Matrix");
    plt.xlabel("Predicted");
    plt.ylabel("True")
    plt.savefig(path);
    plt.close()


if __name__ == "__main__": run_evaluation_v3()