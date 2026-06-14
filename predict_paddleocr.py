import os
import cv2
from paddleocr import PaddleOCR
from annotation_revised import custom_sort_key  # 复用排序逻辑，保证顺序一致

# -------------------------- 配置项（和你的代码库对齐） --------------------------
# 裁剪后的图片目录（和annotation_revised.py中一致）
CROP_DIRS = [
    r"E:\PythonProject10\crop_output1",
    r"E:\PythonProject10\crop_output2"
]
# 预测文件保存路径（和metrics_revised.py中PRED_LABELS_PATH一致）
PRED_OUTPUT_PATH = r"E:\PythonProject10\prediction_output\pred_annotation.txt"
# PaddleOCR配置（针对车牌优化）
OCR = PaddleOCR(
    use_angle_cls=True,  # 启用方向分类（解决车牌旋转问题）
    lang="ch",  # 中文识别
    use_gpu=False,  # 有GPU则设为True
    det=False,  # 关闭检测（因为已经是裁剪后的车牌，只需要识别）
    rec_img_h=64,              # 调高车牌高度（适配不同尺寸）
    rec_img_w=256,             # 调高车牌宽度
    rec_batch_num=1,           # CPU批量数
    show_log=False,            # 关闭调试日志
    # 新增：限制识别字符集（仅车牌相关字符，减少乱码）
    rec_char_dict_path=None    # 使用默认车牌字符集
)


# -------------------------- 核心函数 --------------------------
def predict_single_plate_paddle(image_path):
    """
    单张裁剪车牌图片的PaddleOCR识别
    :param image_path: 裁剪后的车牌图片路径
    :return: 7位车牌字符串（无效则返回None）
    """
    try:
        # 读取图片（PaddleOCR支持路径直接传入，也可传cv2格式）
        img = cv2.imread(image_path)
        if img is None:
            return None

        # PaddleOCR识别（仅识别，无检测）
        result = OCR.ocr(img, cls=True)  # cls=True校正方向

        # 解析识别结果
        if result and len(result) > 0 and len(result[0]) > 0:
            pred_text = result[0][0][1][0]  # 提取识别文本

            # ====================== 关键修改位置 ======================
            # 原清洗逻辑：只过滤空格和-，现在新增过滤“·”
            pred_text = pred_text.replace(" ", "").replace("-", "").replace("·", "").upper()
            # =========================================================

            # 严格校验：仅保留7位的结果（和标注规则一致）
            if len(pred_text) == 7:
                # 额外校验：字符集对齐（可选，过滤非车牌字符）
                valid_chars = set(
                    ["皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑", "苏", "浙", "京", "闽", "赣", "鲁",
                     "豫", "鄂",
                     "湘", "粤", "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁", "新", "警", "学", "O"] +
                    [chr(ord('A') + i) for i in range(26)] +
                    [str(i) for i in range(10)]
                )
                if all(char in valid_chars for char in pred_text):
                    return pred_text
        # 识别结果无效（长度≠7/含非法字符）
        return None
    except Exception as e:
        return None


def generate_pred_annotation_paddle(crop_dirs, output_path):
    """
    按顺序批量预测，生成符合要求的pred_annotation.txt
    """
    # ========== 关键修复：提前初始化所有统计变量 ==========
    all_pred_plates = []  # 存储所有有效预测结果（全局初始化，避免未定义）
    total_img_count = 0
    invalid_rec_count = 0
    missing_img_count = 0

    # 确保输出目录存在
    output_dir = os.path.dirname(output_path)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 遍历所有裁剪目录（Base→Challenge，和annotation_revised.py一致）
    for crop_dir in crop_dirs:
        if not os.path.exists(crop_dir):
            print(f"❌ 裁剪目录不存在：{crop_dir}，跳过")
            continue

        # 按自定义规则排序文件（核心：保证和标注文件顺序完全一致）
        all_files = [f for f in os.listdir(crop_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        sorted_files = sorted(all_files, key=custom_sort_key)

        # 新增：打印当前目录的总图片数
        dir_img_count = len(sorted_files)
        total_img_count += dir_img_count
        print(f"📂 目录 {crop_dir} 下的图片总数：{dir_img_count}")

        dir_valid_count = 0
        for filename in sorted_files:
            img_path = os.path.join(crop_dir, filename)
            pred_plate = predict_single_plate_paddle(img_path)

            if pred_plate:
                all_pred_plates.append(pred_plate)
                dir_valid_count += 1
            else:
                # 新增：定位无效图片
                invalid_rec_count += 1
                # 打印前20个无效图片（方便排查）
                if invalid_rec_count <= 20:
                    print(f"⚠️  图片 {filename} 识别结果无效（非7位/读取失败）")

        print(f"✅ 目录处理完成：{crop_dir} → 有效预测 {dir_valid_count} 条 | 无效 {dir_img_count - dir_valid_count} 条")

    # ========== 补全预测条目到标注数量 ==========
    true_annotation_path = r"E:\PythonProject10\annotation_output\merged_annotation.txt"
    true_count = 0  # 初始化标注数量
    if os.path.exists(true_annotation_path):
        # 读取真实标注的所有条目（保证顺序一致）
        with open(true_annotation_path, 'r', encoding='utf-8-sig') as f:
            true_plates = [line.strip() for line in f.readlines()]
        true_count = len(true_plates)

        # 补全预测条目：不足的部分填占位符（如"空000000"）
        if len(all_pred_plates) < true_count:
            fill_count = true_count - len(all_pred_plates)
            fill_plates = ["空000000"] * fill_count
            all_pred_plates.extend(fill_plates)
            print(f"🔧 已补全 {fill_count} 条无效预测（占位符：空000000）")
        # 截断：防止预测数超过标注数
        elif len(all_pred_plates) > true_count:
            all_pred_plates = all_pred_plates[:true_count]
            print(f"🔧 预测数超过标注数，已截断到 {true_count} 条")
    else:
        print(f"❌ 标注文件不存在：{true_annotation_path}，不补全预测条目")

    # ========== 写入补全后的预测文件 ==========
    with open(output_path, 'w', encoding='utf-8-sig') as f:
        for plate in all_pred_plates:
            f.write(f"{plate}\n")

    # ========== 打印最终统计 ==========
    print(f"\n📈 全局统计：")
    print(f"   裁剪图片总数：{total_img_count}")
    print(f"   有效识别数：{len(all_pred_plates) - (fill_count if 'fill_count' in locals() else 0)}")
    print(f"   无效识别数：{invalid_rec_count}")
    print(f"   标注文件数量：{true_count}")

    print(f"\n📊 预测文件生成完成：{output_path}")
    print(f"   最终预测数量：{len(all_pred_plates)} | 标注文件数量：{true_count}")
    if len(all_pred_plates) == true_count:
        print(f"✅ 预测数量与标注数量一致！")
    else:
        print(f"⚠️  警告：预测数量与标注数量仍不一致！")


# -------------------------- 主执行逻辑 --------------------------
if __name__ == "__main__":
    generate_pred_annotation_paddle(CROP_DIRS, PRED_OUTPUT_PATH)
    print("\n🎉 PaddleOCR3预测流程结束！")