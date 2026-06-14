import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
import os
import cv2
import numpy as np
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import confusion_matrix
# Import model architecture and configurations from the training script
from train_dual_modal_lpr import StudentNet, Config

# ==========================================
# 0. Environment Configuration
# ==========================================
# Using 'SimHei' or 'DejaVu Sans' to ensure Chinese characters in labels are rendered
# even though the axis titles are now in English.
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


class LPRValDataset(Dataset):
    """
    Dataset class for evaluating lead (P1) and terminal (P7) character accuracy
    across CCPD-Base and CCPD-Challenge subsets.
    """

    def __init__(self, ann_path, base_dir, chal_dir):
        self.samples = []
        if not os.path.exists(ann_path):
            print(f"❌ Annotation file not found: {ann_path}")
            return

        with open(ann_path, 'r', encoding='utf-8-sig') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) < 2: continue
                fname, label = parts[0], parts[1]

                # Filter for standard 7-character plates to ensure Position 7 exists
                if len(label) < 7: continue

                p1 = os.path.join(base_dir, fname)
                p2 = os.path.join(chal_dir, fname)

                if os.path.exists(p1):
                    self.samples.append((p1, label, "Base"))
                elif os.path.exists(p2):
                    self.samples.append((p2, label, "Challenge"))

        print(f"📊 Dataset Loaded: Found {len(self.samples)} valid 7-character plate images.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, subset = self.samples[idx]
        img = cv2.resize(cv2.imread(path), (100, 32))
        # Normalize and transpose to (C, H, W)
        tensor = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0
        return tensor, label, subset


def plot_confusion_matrix(y_true, y_pred, labels, title, save_path):
    """
    Plots and saves a confusion matrix with English axis titles.
    Useful for diagnosing 'Miss' (truncation) and 'Other' (hallucination) patterns.
    """
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(14, 12))
    sns.heatmap(cm, annot=False, cmap='Blues', fmt='g', xticklabels=labels, yticklabels=labels)

    # English Titles and Axis Labels
    plt.title(title, fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Character', fontsize=12)
    plt.ylabel('True Character', fontsize=12)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def run_evaluation():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Initialize model with 70-class classification head
    model = StudentNet(num_classes=Config.NUM_CLASSES).to(device)
    if os.path.exists(Config.MODEL_SAVE_PATH):
        model.load_state_dict(torch.load(Config.MODEL_SAVE_PATH, map_location=device))
        print(f"✅ Successfully loaded weights: {Config.MODEL_SAVE_PATH}")
    else:
        print("❌ Model weights not found. Please run train_dual_modal_lpr.py first.")
        return

    dataset = LPRValDataset(Config.ANN_PATH, Config.RAW_CROP_DIRS[0], Config.RAW_CROP_DIRS[1])
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    model.eval()

    # 2. Initialize metrics for edge-character performance analysis
    metrics = {
        "Base": {"p1_correct": 0, "p7_correct": 0, "total": 0},
        "Challenge": {"p1_correct": 0, "p7_correct": 0, "total": 0}
    }

    y_true_p1, y_pred_p1 = [], []
    y_true_p7, y_pred_p7 = [], []
    idx_to_char = {i: c for i, c in enumerate(Config.CHARS)}

    print("🚀 Evaluating Position 1 (Province) and Position 7 (Terminal)...")
    with torch.no_grad():
        for i, (img, label_list, subset_list) in enumerate(loader):
            img = img.to(device)
            # Forward pass through the student model enhanced with Self-Attention
            logits, _ = model(img)

            pred_idx = torch.argmax(logits, dim=1).item()
            pred_char = idx_to_char.get(pred_idx, "Miss")

            # Ground Truth parsing
            full_label = label_list[0]
            true_p1 = full_label[0]  # Pos 1: Provincial character
            true_p7 = full_label[6]  # Pos 7: Terminal alphanumeric character

            sub = subset_list[0]
            metrics[sub]["total"] += 1

            # Tracking Position 1 Accuracy
            y_true_p1.append(true_p1)
            y_pred_p1.append(pred_char)
            if pred_char == true_p1:
                metrics[sub]["p1_correct"] += 1

            # Tracking Position 7 Accuracy (Diagnostics for trailing edge truncation)
            y_true_p7.append(true_p7)
            y_pred_p7.append(pred_char)
            if pred_char == true_p7:
                metrics[sub]["p7_correct"] += 1

    # 3. Print Final Performance Report
    print("\n" + "=" * 60)
    print("      Step 2 AKD-AMMF Student Model - Edge Performance Report")
    print("-" * 60)
    for sub in ["Base", "Challenge"]:
        p1_acc = metrics[sub]["p1_correct"] / (metrics[sub]["total"] + 1e-6) * 100
        p7_acc = metrics[sub]["p7_correct"] / (metrics[sub]["total"] + 1e-6) * 100
        print(f"{sub:10} | P1 Accuracy: {p1_acc:6.2f}% | P7 Accuracy: {p7_acc:6.2f}%")
    print("=" * 60)

    # 4. Generate Confusion Matrices with English Labels
    # P1: Focus on provincial characters (first 31 indices)
    p1_labels = Config.CHARS[:31] + ["Miss", "Other"]
    plot_confusion_matrix(y_true_p1, y_pred_p1, p1_labels,
                          "Position 1 (Province) Confusion Matrix", "cm_p1.png")

    # P7: Focus on alphanumeric terminal characters
    p7_labels = [str(i) for i in range(10)] + [chr(ord('A') + i) for i in range(26)] + ["Miss", "Other"]
    plot_confusion_matrix(y_true_p7, y_pred_p7, p7_labels,
                          "Position 7 (Terminal) Confusion Matrix", "cm_p7.png")

    print("📉 Confusion matrices updated and saved: cm_p1.png and cm_p7.png")


if __name__ == "__main__":
    run_evaluation()