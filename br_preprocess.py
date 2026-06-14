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


def preprocess_br():
    img_files = glob.glob(os.path.join(BR_DIR, "*.jpg"))
    print(f"🔍 正在扫描文件夹，共发现 {len(img_files)} 组巴西车牌数据...")

    processed_count = 0
    with open(SAVE_LABEL_PATH, "w", encoding="utf-8") as f_out:
        for img_path in img_files:
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            txt_path = os.path.join(BR_DIR, f"{base_name}.txt")

            if not os.path.exists(txt_path):
                continue

            with open(txt_path, "r", encoding="utf-8") as f_txt:
                content = f_txt.read().strip()
                parts = content.split()
                if len(parts) < 6: continue

                # 提取坐标：x, y, w, h 和标签
                try:
                    x, y, w, h, label = int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4]), parts[5]
                except ValueError:
                    print(f"⚠️ 坐标格式错误，跳过: {txt_path}")
                    continue

            img = cv2.imread(img_path)
            if img is None:
                print(f"⚠️ 图片读取失败，跳过: {img_path}")
                continue

            # 获取图片尺寸，防止裁剪越界
            img_h, img_w = img.shape[:2]

            # --- 核心修复：安全裁剪逻辑 ---
            # 确保裁剪区域在图片范围内
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(img_w, x + w)
            y2 = min(img_h, y + h)

            crop_img = img[y1:y2, x1:x2]

            # 检查裁剪结果是否为空
            if crop_img is None or crop_img.size == 0:
                print(f"⚠️ 裁剪区域无效 (Size 0)，跳过: {base_name}.jpg (坐标: {x},{y},{w},{h})")
                continue

            # 保存裁剪后的图片
            save_name = f"{base_name}.jpg"
            cv2.imwrite(os.path.join(OUTPUT_DIR, save_name), crop_img)

            # 生成训练所需的标签文件
            f_out.write(f"{save_name}\t{label}\n")
            processed_count += 1

    print(f"\n✅ 处理完成！")
    print(f"🚀 成功提取 {processed_count} 个样本，存放在: {OUTPUT_DIR}")


if __name__ == "__main__":
    preprocess_br()