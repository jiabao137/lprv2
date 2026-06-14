import cv2, os, glob

BR_DIR = r"C:\Users\lenovo\Desktop\UH\2026-4-24\benchmarks-master\benchmarks-master\endtoend\br"
OUTPUT_DIR = os.path.join(BR_DIR, "cropped_images")
SAVE_LABEL_PATH = os.path.join(BR_DIR, "val_br_cropped.txt")

if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)


def preprocess_br_zero():
    img_files = glob.glob(os.path.join(BR_DIR, "*.jpg"))
    processed_count = 0
    with open(SAVE_LABEL_PATH, "w", encoding="utf-8") as f_out:
        for img_path in img_files:
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            txt_path = os.path.join(BR_DIR, f"{base_name}.txt")
            if not os.path.exists(txt_path): continue

            with open(txt_path, "r", encoding="utf-8") as f_txt:
                parts = f_txt.read().strip().split()
                if len(parts) < 6: continue
                # 严格使用标注坐标，不扩不缩
                x, y, w, h, label = int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4]), parts[5]

            img = cv2.imread(img_path)
            if img is None: continue

            # 零边距裁剪：确保字符笔画从第 1 像素开始，到第 100 像素结束
            crop_img = img[max(0, y):y + h, max(0, x):x + w]
            if crop_img.size == 0: continue

            cv2.imwrite(os.path.join(OUTPUT_DIR, f"{base_name}.jpg"), crop_img)
            f_out.write(f"{base_name}.jpg\t{label}\n")
            processed_count += 1
    print(f"✅ 零边距处理完成，共 {processed_count} 张。")


if __name__ == "__main__": preprocess_br_zero()