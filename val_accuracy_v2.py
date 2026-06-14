import torch
import torch.nn as nn
import cv2
import os
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix
# 确保导入的是 v2 版本的模型定义
from train_dual_modal_lpr_v2 import StudentNetV2, Config, LPRMultiPosDataset

# ==========================================
# 0. 环境配置与中文字体修复
# ==========================================
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def plot_confusion_matrix_v2(y_true, y_pred, labels, title, save_path):
    """
    绘制混淆矩阵。
    用于量化分析 Miss (截断) 和 Other (幻觉) 错误。
    """
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(14, 12))
    sns.heatmap(cm, annot=False, cmap='Blues', fmt='g', xticklabels=labels, yticklabels=labels)
    plt.title(title, fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Character (X-axis)', fontsize=12)
    plt.ylabel('True Character (Y-axis)', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def run_val_v2():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载多头分类模型 (7 Heads)
    model = StudentNetV2(num_classes=Config.NUM_CLASSES, num_pos=Config.NUM_POSITIONS).to(device)
    if os.path.exists(Config.MODEL_SAVE_PATH):
        model.load_state_dict(torch.load(Config.MODEL_SAVE_PATH, map_location=device))
        print(f"✅ Successfully loaded Multi-head Model: {Config.MODEL_SAVE_PATH}")
    else:
        print("❌ Model not found! Please train with train_dual_modal_lpr_v2.py first.")
        return

    dataset = LPRMultiPosDataset(Config.ANN_PATH, Config.RAW_CROP_DIRS)
    loader = DataLoader(dataset, batch_size=1)
    model.eval()

    # 统计项
    pos_correct = [0] * Config.NUM_POSITIONS
    full_plate_correct = 0
    total_samples = 0

    # 混淆矩阵容器
    y_true_p1, y_pred_p1 = [], []
    y_true_p7, y_pred_p7 = [], []
    idx_to_char = {i: c for i, c in enumerate(Config.CHARS)}

    print("🚀 Starting Multi-position Evaluation...")
    with torch.no_grad():
        for img, labels in loader:
            img, labels = img.to(device), labels.to(device)
            logits_list, _ = model(img)  # 返回 7 个位置的预测列表

            total_samples += 1
            is_full_plate_correct = True

            # 遍历 7 个位置进行比对
            for i in range(Config.NUM_POSITIONS):
                pred_idx = torch.argmax(logits_list[i], dim=1).item()
                true_idx = labels[0, i].item()

                pred_char = idx_to_char.get(pred_idx, "Miss")
                true_char = idx_to_char.get(true_idx, "Unknown")

                if pred_idx == true_idx:
                    pos_correct[i] += 1
                else:
                    is_full_plate_correct = False

                # 记录 Position 1 (省份) 数据
                if i == 0:
                    y_true_p1.append(true_char)
                    y_pred_p1.append(pred_char)

                # 记录 Position 7 (末尾) 数据
                if i == 6:
                    y_true_p7.append(true_char)
                    y_pred_p7.append(pred_char)

            if is_full_plate_correct:
                full_plate_correct += 1

    # ==========================================
    # 1. 打印整牌与分位置性能报告
    # ==========================================
    print("\n" + "=" * 50)
    print("      AKD-AMMF Multi-head Evaluation Report")
    print("-" * 50)
    print(f"Full Plate Accuracy: {full_plate_correct / total_samples * 100:.2f}%")
    for i in range(Config.NUM_POSITIONS):
        acc = pos_correct[i] / total_samples * 100
        print(f"Position {i + 1} Accuracy: {acc:6.2f}%")
    print("=" * 50)

    # ==========================================
    # 2. 生成混淆矩阵图片
    # ==========================================
    # P1 标签：省份汉字
    p1_labels = Config.CHARS[:31] + ["Miss", "Other"]
    plot_confusion_matrix_v2(y_true_p1, y_pred_p1, p1_labels,
                             "Position 1 (Province) Confusion Matrix", "cm_p1_v2.png")

    # P7 标签：数字和字母
    p7_labels = [str(i) for i in range(10)] + [chr(ord('A') + i) for i in range(26)] + ["Miss", "Other"]
    plot_confusion_matrix_v2(y_true_p7, y_pred_p7, p7_labels,
                             "Position 7 (Terminal) Confusion Matrix", "cm_p7_v2.png")

    print("📉 Confusion matrices saved: cm_p1_v2.png and cm_p7_v2.png")


if __name__ == "__main__":
    run_val_v2()