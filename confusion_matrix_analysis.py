import os
import re
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np
from paddleocr import PaddleOCR
import logging

logging.getLogger("ppocr").setLevel(logging.ERROR)

# Set matplotlib to support Chinese display
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


def get_image_files(folder):
    if not os.path.exists(folder): return []
    return [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]


def load_gt_dict(gt_path):
    gt_dict = {}
    with open(gt_path, 'r', encoding='utf-8-sig', errors='ignore') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                gt_dict[parts[0]] = parts[-1]
    return gt_dict


def plot_confusion_matrix(y_true, y_pred, title, save_path, figsize=(12, 10)):
    # Get unique labels
    labels = sorted(list(set(y_true) | set(y_pred)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    plt.figure(figsize=figsize)
    sns.heatmap(cm, annot=False, cmap='Blues', fmt='g', xticklabels=labels, yticklabels=labels)
    plt.title(title, fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Character', fontsize=12)
    plt.ylabel('True Character', fontsize=12)
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"✅ Saved matrix to: {save_path}")
    plt.close()


def main():
    print("🚀 Starting Confusion Matrix Analysis...")
    base_folder = r"E:\PythonProject10\crop_output1"
    challenge_folder = r"E:\PythonProject10\crop_output2"
    gt_path = r"E:\PythonProject10\annotation_output\merged_annotation.txt"

    ocr = PaddleOCR(use_angle_cls=True, lang="ch", show_log=False)
    all_images = get_image_files(base_folder) + get_image_files(challenge_folder)
    gt_dict = load_gt_dict(gt_path)

    true_first_chars = []
    pred_first_chars = []
    true_last_chars = []
    pred_last_chars = []

    print("🏃 Extracting characters for analysis (Takes about 1-2 mins)...")
    for img_path in all_images:
        filename = os.path.basename(img_path)
        if filename not in gt_dict: continue

        true_label = gt_dict[filename]
        clean_true = re.sub(r'[^A-Z0-9\u4e00-\u9fa5]', '', true_label.upper())
        if not clean_true: continue

        pred_label = ""
        try:
            result = ocr.ocr(img_path, cls=True)
            if result and result[0]:
                for text_line in result[0]:
                    pred_label += text_line[1][0]
        except Exception:
            pass

        clean_pred = re.sub(r'[^A-Z0-9\u4e00-\u9fa5]', '', pred_label.upper())

        # Logic for First Character (Province)
        true_first = clean_true[0]
        pred_first = clean_pred[0] if len(clean_pred) > 0 else "Miss"

        # Only collect misclassified pairs or all pairs depending on clarity, let's collect all for full matrix
        true_first_chars.append(true_first)
        pred_first_chars.append(pred_first)

        # Logic for Last Character
        true_last = clean_true[-1]
        pred_last = clean_pred[-1] if len(clean_pred) > 0 else "Miss"

        true_last_chars.append(true_last)
        pred_last_chars.append(pred_last)

    # Plot matrices
    print("📊 Generating First Character (Province) Confusion Matrix...")
    plot_confusion_matrix(true_first_chars, pred_first_chars,
                          'Confusion Matrix: First Character (Province)',
                          r'E:\PythonProject10\cm_first_char.png')

    print("📊 Generating Last Character Confusion Matrix...")
    plot_confusion_matrix(true_last_chars, pred_last_chars,
                          'Confusion Matrix: Last Character',
                          r'E:\PythonProject10\cm_last_char.png')


if __name__ == "__main__":
    main()