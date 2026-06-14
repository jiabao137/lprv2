import cv2
import os
import glob

# ==========================================
# 1. 路径配置
# ==========================================
BR_DIR = r"C:\Users\lenovo\Desktop\UH\2026-4-24\benchmarks-master\benchmarks-master\endtoend\br"
OUTPUT_DIR = os.path.join(BR_DIR, "cropped_images")
SAVE_LABEL_PATH = os.path.join(BR_DIR, "val_br_cropped.txt")

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)


def preprocess_br_safe():
    img_files = glob.glob(os.path.join(BR_DIR, "*.jpg"))
    print(f"🔍 启动安全裁剪模式（字符优先），处理 {len(img_files)} 组数据...")

    # --- 核心改进：将内缩比例大幅调低或设为 0 ---
    # 0.01 表示仅向内缩 1%，基本保留原始标注框的全部内容
    # 如果标注框本身就很准，建议直接设为 0.0
    margin_rate = 0.01

    processed_count = 0
    with open(SAVE_LABEL_PATH, "w", encoding="utf-8") as f_out:
        for img_path in img_files:
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            txt_path = os.path.join(BR_DIR, f"{base_name}.txt")
            if not os.path.exists(txt_path): continue

            with open(txt_path, "r", encoding="utf-8") as f_txt:
                parts = f_txt.read().strip().split()
                if len(parts) < 6: continue
                x, y, w, h, label = int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4]), parts[5]

            img = cv2.imread(img_path)
            if img is None: continue
            img_h, img_w = img.shape[:2]

            # 计算安全坐标：确保不切到字符笔画
            new_x = int(x + w * margin_rate)
            new_y = int(y + h * margin_rate)
            new_w = int(w * (1 - 2 * margin_rate))
            new_h = int(h * (1 - 2 * margin_rate))

            x1, y1 = max(0, new_x), max(0, new_y)
            x2, y2 = min(img_w, new_x + new_w), min(img_h, new_y + new_h)

            crop_img = img[y1:y2, x1:x2]
            if crop_img is None or crop_img.size == 0: continue

            # 保存并记录
            save_name = f"{base_name}.jpg"
            cv2.imwrite(os.path.join(OUTPUT_DIR, save_name), crop_img)
            f_out.write(f"{save_name}\t{label}\n")
            processed_count += 1

    print(f"\n✅ 安全裁剪完成！")
    print(f"🚀 字符现在应该完整了。请检查 cropped_images 文件夹，确认首尾字符没被切。")


if __name__ == "__main__":
    preprocess_br_safe()