import cv2
import os
import glob
import numpy as np

# 路径配置
BR_DIR = r"C:\Users\lenovo\Desktop\UH\2026-4-24\benchmarks-master\benchmarks-master\endtoend\br"
OUTPUT_DIR = os.path.join(BR_DIR, "cropped_images")
SAVE_LABEL_PATH = os.path.join(BR_DIR, "val_br_cropped.txt")

if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)


def smart_tight_crop(img):
    """
    通过寻找黑色字符的边界，自动去除冗余的白像素边框。

    """
    # 1. 转为灰度并二值化 (假设背景亮，字符暗)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 使用大津法自动寻找阈值，将字符变为白色(255)，背景变为黑色(0)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 2. 寻找所有非零像素（即字符笔画）的坐标
    coords = cv2.findNonZero(thresh)
    if coords is None: return img  # 如果没找到，返回原图

    # 3. 计算这些笔画的最小外接矩形
    x, y, w, h = cv2.boundingRect(coords)

    # 4. 执行极限裁剪
    return img[y:y + h, x:x + w]


def preprocess():
    img_files = glob.glob(os.path.join(BR_DIR, "*.jpg"))
    print(f"🚀 启动内容感知裁剪，正在压榨每一个白像素...")

    processed_count = 0
    with open(SAVE_LABEL_PATH, "w", encoding="utf-8") as f_out:
        for img_path in img_files:
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            txt_path = os.path.join(BR_DIR, f"{base_name}.txt")
            if not os.path.exists(txt_path): continue

            with open(txt_path, "r", encoding="utf-8") as f_txt:
                parts = f_txt.read().strip().split()
                if len(parts) < 6: continue
                ox, oy, ow, oh, label = int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4]), parts[5]

            img = cv2.imread(img_path)
            if img is None: continue

            # 第一步：按原始标注初剪
            initial_crop = img[max(0, oy):oy + oh, max(0, ox):ox + ow]

            # 第二步：智能寻找字符边缘并极限二剪
            final_crop = smart_tight_crop(initial_crop)

            # 保存
            cv2.imwrite(os.path.join(OUTPUT_DIR, f"{base_name}.jpg"), final_crop)
            f_out.write(f"{base_name}.jpg\t{label}\n")
            processed_count += 1

    print(f"✅ 处理完成！字符现在已经物理性地顶到了图像边缘。")


if __name__ == "__main__":
    preprocess()