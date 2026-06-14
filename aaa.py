import os
import time
from paddleocr import PaddleOCR
import logging
import re

logging.getLogger("ppocr").setLevel(logging.ERROR)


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
    print("🚀 Starting robust matching evaluation script...")
    base_folder = r"E:\PythonProject10\crop_output1"
    challenge_folder = r"E:\PythonProject10\crop_output2"
    gt_path = r"E:\PythonProject10\annotation_output\merged_annotation.txt"

    # [Optimization]: Enable use_angle_cls=True, which is highly beneficial for tilted plates in CCPD-Challenge
    print("⏳ Loading PaddleOCR model...")
    ocr = PaddleOCR(use_angle_cls=True, lang="ch", show_log=False)

    all_images = get_image_files(base_folder) + get_image_files(challenge_folder)
    print(f"📂 Total images found: {len(all_images)}")

    print("📄 Reading ground truth dictionary...")
    gt_dict = load_gt_dict(gt_path)
    print(f"   -> Successfully loaded labels: {len(gt_dict)}")

    correct_count = 0
    total_processed = 0
    error_print_count = 0
    start_time = time.time()

    print("\n🏃 Starting real-time prediction and exact evaluation...")
    try:
        for img_path in all_images:
            filename = os.path.basename(img_path)

            if filename not in gt_dict:
                continue

            true_label = gt_dict[filename]

            # Run prediction
            try:
                result = ocr.ocr(img_path, cls=True)
                pred_label = ""
                # [Core Fix 1]: Concatenate multiple text boxes if the OCR engine fragments the prediction!
                if result and result[0]:
                    for text_line in result[0]:
                        pred_label += text_line[1][0]
            except Exception as e:
                pred_label = "Error"

            # [Core Fix 2]: Aggressive text cleaning. Keep only Chinese characters, uppercase English letters, and digits.
            # Strip all punctuation, spaces, and special symbols.
            clean_true = re.sub(r'[^A-Z0-9\u4e00-\u9fa5]', '', true_label.upper())
            clean_pred = re.sub(r'[^A-Z0-9\u4e00-\u9fa5]', '', pred_label.upper())

            if clean_true == clean_pred and len(clean_true) > 0:
                correct_count += 1
            else:
                # Print the first 15 mismatched samples for qualitative observation
                if error_print_count < 15:
                    print(f"\n[⚠️ Mismatch Observation] File: {filename}")
                    print(f"   -> Ground Truth: {clean_true}")
                    print(f"   -> Prediction:   {clean_pred}  (Raw before cleaning: '{pred_label}')")
                    error_print_count += 1

            total_processed += 1

            if total_processed % 100 == 0:
                acc = correct_count / total_processed
                speed = total_processed / (time.time() - start_time)
                print(f"[{total_processed}/{len(all_images)}] Current Accuracy: {acc * 100:.2f}% | Speed: {speed:.1f} imgs/sec")

    except KeyboardInterrupt:
        print("\n🛑 Manually stopped by user!")

    final_acc = correct_count / total_processed if total_processed > 0 else 0
    print("\n========================================")
    print("📊 Final Evaluation Report")
    print("========================================")
    print(f"Total samples evaluated:   {total_processed}")
    print(f"Total correct predictions: {correct_count}")
    print(f"Overall Accuracy:          {final_acc:.4f} ({final_acc * 100:.2f}%)")
    print("========================================")


if __name__ == "__main__":
    main()