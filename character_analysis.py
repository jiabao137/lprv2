import os
import time
import re
from collections import defaultdict
from difflib import SequenceMatcher
import matplotlib.pyplot as plt
from paddleocr import PaddleOCR
import logging

logging.getLogger("ppocr").setLevel(logging.ERROR)

# Set matplotlib to support Chinese display (necessary if processing Chinese labels implicitly)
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


def main():
    print("🚀 Starting Character-Level Error Analysis...")
    base_folder = r"E:\PythonProject10\crop_output1"
    challenge_folder = r"E:\PythonProject10\crop_output2"
    gt_path = r"E:\PythonProject10\annotation_output\merged_annotation.txt"

    print("⏳ Loading PaddleOCR model...")
    ocr = PaddleOCR(use_angle_cls=True, lang="ch", show_log=False)

    all_images = get_image_files(base_folder) + get_image_files(challenge_folder)
    gt_dict = load_gt_dict(gt_path)

    # Count total and error occurrences per position
    position_total = defaultdict(int)
    position_error = defaultdict(int)
    total_processed = 0

    print("🏃 Running inference and character alignment (Takes about 1-2 mins)...")
    for img_path in all_images:
        filename = os.path.basename(img_path)
        if filename not in gt_dict:
            continue

        true_label = gt_dict[filename]

        try:
            result = ocr.ocr(img_path, cls=True)
            pred_label = ""
            if result and result[0]:
                for text_line in result[0]:
                    pred_label += text_line[1][0]
        except Exception:
            pred_label = ""

        clean_true = re.sub(r'[^A-Z0-9\u4e00-\u9fa5]', '', true_label.upper())
        clean_pred = re.sub(r'[^A-Z0-9\u4e00-\u9fa5]', '', pred_label.upper())

        if not clean_true:
            continue

        # Count total characters per position
        for i in range(len(clean_true)):
            position_total[i] += 1

        # Use SequenceMatcher for smart character alignment to find exact error positions
        matcher = SequenceMatcher(None, clean_true, clean_pred)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag != 'equal':  # If not 'equal' (i.e., replace, delete, insert)
                for i in range(i1, i2):
                    position_error[i] += 1

        total_processed += 1
        if total_processed % 500 == 0:
            print(f"   Processed {total_processed} images...")

    # --- Start plotting ---
    print("\n📊 Generating visualization plot...")
    positions = []
    error_rates = []
    labels = ["Pos 1\n(Province)", "Pos 2\n(City)", "Pos 3", "Pos 4", "Pos 5", "Pos 6", "Pos 7", "Pos 8\n(New Energy)"]

    for i in range(8):  # Maximum 8 characters on a license plate
        if position_total[i] > 0:
            rate = (position_error[i] / position_total[i]) * 100
            positions.append(labels[i] if i < len(labels) else f"Pos {i + 1}")
            error_rates.append(rate)

    plt.figure(figsize=(10, 6))
    bars = plt.bar(positions, error_rates, color='#ef5350', edgecolor='black', alpha=0.8)

    # Removed the exact percentage text labels on top of the bars to encourage visual trend analysis

    plt.title('Character-Level Error Rate in Degraded Environments (Baseline)', fontsize=16, fontweight='bold')
    plt.xlabel('Character Position on License Plate', fontsize=12)
    plt.ylabel('Error Rate (%)', fontsize=12)
    plt.ylim(0, max(error_rates) + 10)  # Add some top margin
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    # Save chart
    save_path = r"E:\PythonProject10\character_error_analysis.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Success! Plot saved to: {save_path}")
    plt.show()


if __name__ == "__main__":
    main()