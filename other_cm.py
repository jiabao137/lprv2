import os
import re
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np
from paddleocr import PaddleOCR
import logging

logging.getLogger("ppocr").setLevel(logging.ERROR)

# 设置字体以支持中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# ==========================================
# 核心定义：合法的字符集与固定的坐标轴顺序
# ==========================================
# 用于判断的集合
VALID_PROVINCES = set("京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼")
VALID_LAST_CHARS = set("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ学警港澳挂领使")

# 强制固定的坐标轴标签（保证所有字符都会出现在坐标轴上）
LABELS_FIRST = list("京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼") + ["Other", "Miss"]
LABELS_LAST = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ学警港澳挂领使") + ["Other", "Miss"]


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


def plot_confusion_matrix(y_true, y_pred, labels, title, save_path, figsize=(16, 14)):
    # 强制使用传入的 labels 作为坐标轴
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    plt.figure(figsize=figsize)
    # 调整字体大小，适配包含所有字符的大矩阵
    sns.heatmap(cm, annot=False, cmap='Blues', fmt='g', xticklabels=labels, yticklabels=labels)
    plt.title(title, fontsize=20, fontweight='bold')
    plt.xlabel('Predicted Character', fontsize=16)
    plt.ylabel('True Character', fontsize=16)
    plt.xticks(rotation=90, fontsize=10)
    plt.yticks(rotation=0, fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"✅ Saved matrix to: {save_path}")
    plt.close()


def main():
    print("🚀 Starting Strict-Axis Confusion Matrix Analysis...")
    base_folder = r"E:\PythonProject10\crop_output1"
    challenge_folder = r"E:\PythonProject10\crop_output2"
    gt_path = r"E:\PythonProject10\annotation_output\merged_annotation.txt"

    ocr = PaddleOCR(use_angle_cls=True, lang="ch", show_log=False)
    all_images = get_image_files(base_folder) + get_image_files(challenge_folder)
    gt_dict = load_gt_dict(gt_path)

    true_first_chars, pred_first_chars = [], []
    true_last_chars, pred_last_chars = [], []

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

        # ==========================================
        # --- 第一位字符（省份）处理逻辑 ---
        # ==========================================
        true_first = clean_true[0]
        if true_first in VALID_PROVINCES:
            if len(clean_pred) > 0:
                pred_first = clean_pred[0]
                if pred_first not in VALID_PROVINCES:
                    pred_first = "Other"  # 所有不在31个省份里的乱字全部叫Other
            else:
                pred_first = "Miss"

            true_first_chars.append(true_first)
            pred_first_chars.append(pred_first)

        # ==========================================
        # --- 最后一位字符处理逻辑 ---
        # ==========================================
        true_last = clean_true[-1]
        if true_last in VALID_LAST_CHARS:
            if len(clean_pred) > 0:
                pred_last = clean_pred[-1]
                if pred_last not in VALID_LAST_CHARS:
                    pred_last = "Other"  # 所有不是字母数字的乱字全部叫Other
            else:
                pred_last = "Miss"

            true_last_chars.append(true_last)
            pred_last_chars.append(pred_last)

    print("📊 Generating First Character (Province) Confusion Matrix...")
    plot_confusion_matrix(true_first_chars, pred_first_chars, LABELS_FIRST,
                          'Confusion Matrix: Provincial Characters (Edge Position 1)',
                          r'E:\PythonProject10\cm_first_char.png')

    print("📊 Generating Last Character Confusion Matrix...")
    plot_confusion_matrix(true_last_chars, pred_last_chars, LABELS_LAST,
                          'Confusion Matrix: Terminal Characters (Edge Position 8)',
                          r'E:\PythonProject10\cm_last_char.png', figsize=(18, 14))


if __name__ == "__main__":
    main()