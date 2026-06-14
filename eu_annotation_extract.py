import os
import cv2

# 1. 定义路径 (使用你提供的本地路径)
base_path = r"C:\Users\lenovo\Desktop\UH\2026-4-24\benchmarks-master\benchmarks-master\endtoend\eu"
output_img_dir = os.path.join(base_path, "cropped_images")
output_label_file = os.path.join(base_path, "val_eu_cropped.txt")

# 如果输出文件夹不存在则创建
if not os.path.exists(output_img_dir):
    os.makedirs(output_img_dir)

# 2. 准备写入新的标注文件
with open(output_label_file, "w", encoding="utf-8") as out_f:
    # 循环处理 test_001 到 test_097
    for i in range(1, 98):
        file_id = f"{i:03d}"  # 格式化为 001, 002...
        txt_name = f"test_{file_id}.txt"
        txt_path = os.path.join(base_path, txt_name)

        if not os.path.exists(txt_path):
            continue

        # 读取标注文件内容
        # 格式示例: test_001.jpg 188 209 107 24 PP587AO
        with open(txt_path, "r", encoding="utf-8") as f:
            line = f.read().strip()
            if not line:
                continue

            parts = line.split()
            img_name = parts[0]  # test_001.jpg
            x = int(parts[1])  # 188
            y = int(parts[2])  # 209
            w = int(parts[3])  # 107
            h = int(parts[4])  # 24
            plate_number = parts[5]  # PP587AO

        # 3. 读取并裁剪图像
        img_path = os.path.join(base_path, img_name)
        image = cv2.imread(img_path)

        if image is not None:
            # OpenCV 裁剪格式: [y:y+h, x:x+w]
            cropped_plate = image[y:y + h, x:x + w]

            # 保存裁剪后的车牌
            save_name = f"crop_{img_name}"
            save_path = os.path.join(output_img_dir, save_name)
            cv2.imwrite(save_path, cropped_plate)

            # 4. 写入标注文件 (格式: 文件名 \t 车牌号)
            out_f.write(f"{save_name}\t{plate_number}\n")
            print(f"Processed: {img_name} -> {plate_number}")

print(f"\n✅ 提取完成！")
print(f"裁剪后的图片在: {output_img_dir}")
print(f"新的标注文件在: {output_label_file}")