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
    print("🚀 启动鲁棒性匹配评估脚本...")
    base_folder = r"E:\PythonProject10\crop_output1"
    challenge_folder = r"E:\PythonProject10\crop_output2"
    gt_path = r"E:\PythonProject10\annotation_output\merged_annotation.txt"

    # 【优化】：开启 use_angle_cls=True，对 CCPD-Challenge 的倾斜车牌更有帮助
    print("⏳ 加载 PaddleOCR 模型...")
    ocr = PaddleOCR(use_angle_cls=True, lang="ch", show_log=False)

    all_images = get_image_files(base_folder) + get_image_files(challenge_folder)
    print(f"📂 发现总图片数: {len(all_images)} 张")

    print("📄 读取真实标签字典...")
    gt_dict = load_gt_dict(gt_path)
    print(f"   -> 成功加载标签: {len(gt_dict)} 个")

    correct_count = 0
    total_processed = 0
    error_print_count = 0
    start_time = time.time()

    print("\n🏃 开始实时预测与精准评估...")
    try:
        for img_path in all_images:
            filename = os.path.basename(img_path)

            if filename not in gt_dict:
                continue

            true_label = gt_dict[filename]

            # 运行预测
            try:
                result = ocr.ocr(img_path, cls=True)
                pred_label = ""
                # 【核心修复1】：如果 OCR 返回了多个文本框，必须把它们拼起来！
                if result and result[0]:
                    for text_line in result[0]:
                        pred_label += text_line[1][0]
            except Exception as e:
                pred_label = "Error"

            # 【核心修复2】：暴力清洗，只保留中文字符、大写英文字母和数字。剔除所有标点、空格、特殊符号
            clean_true = re.sub(r'[^A-Z0-9\u4e00-\u9fa5]', '', true_label.upper())
            clean_pred = re.sub(r'[^A-Z0-9\u4e00-\u9fa5]', '', pred_label.upper())

            if clean_true == clean_pred and len(clean_true) > 0:
                correct_count += 1
            else:
                # 打印前 15 个错误的样本，让你清楚看到为什么错
                if error_print_count < 15:
                    print(f"\n[⚠️ 错配观察] 文件: {filename}")
                    print(f"   -> 真实标签: {clean_true}")
                    print(f"   -> 预测结果: {clean_pred}  (清洗前原样: '{pred_label}')")
                    error_print_count += 1

            total_processed += 1

            if total_processed % 100 == 0:
                acc = correct_count / total_processed
                speed = total_processed / (time.time() - start_time)
                print(f"[{total_processed}/{len(all_images)}] 当前准确率: {acc * 100:.2f}% | 速度: {speed:.1f}张/秒")

    except KeyboardInterrupt:
        print("\n🛑 用户手动停止！")

    final_acc = correct_count / total_processed if total_processed > 0 else 0
    print("\n========================================")
    print("📊 最终评估报告")
    print("========================================")
    print(f"已评估样本数: {total_processed}")
    print(f"完全正确数量: {correct_count}")
    print(f"当前准确率: {final_acc:.4f} ({final_acc * 100:.2f}%)")
    print("========================================")


if __name__ == "__main__":
    main()