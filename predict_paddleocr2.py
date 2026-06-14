import os
import cv2
import numpy as np
from paddleocr import PaddleOCR


class PaddleOCRPredictor:
    def __init__(self):
        # 初始化PaddleOCR（仅保留预测必需配置）
        print("初始化PaddleOCR PP-OCRv3模型...")
        self.ocr = PaddleOCR(
            use_gpu=False,  # 强制CPU（根据环境调整）
            use_angle_cls=True,  # 角度分类（车牌可能倾斜）
            lang='ch',
            show_log=False  # 关闭冗余日志
        )
        print("模型初始化完成!")

    def extract_license_plate(self, img_path):
        """仅提取OCR预测的车牌文本，无评估逻辑"""
        img = cv2.imread(img_path)
        if img is None:
            return ""

        try:
            ocr_result = self.ocr.ocr(img, cls=True)
            # 极简提取逻辑：取置信度最高的文本
            if not ocr_result or not ocr_result[0]:
                return ""

            best_text = ""
            best_conf = 0.0
            for line in ocr_result[0]:
                text = line[1][0].strip()
                conf = line[1][1]
                if conf > best_conf and len(text) >= 2:  # 过滤过短文本
                    best_conf = conf
                    best_text = text

            # 兜底：无有效结果时取第一个
            if not best_text and ocr_result[0]:
                best_text = ocr_result[0][0][1][0].strip()

            return best_text
        except Exception as e:
            return ""

    def generate_pred_annotation(self, data_dir, output_txt="pred_annotation.txt"):
        """遍历数据集，生成预测标注文件"""
        image_files = []
        for root, _, files in os.walk(data_dir):
            for file in files:
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    image_files.append(os.path.join(root, file))

        if not image_files:
            print(f"❌ 错误：在 {data_dir} 中未找到图片文件（jpg/jpeg/png）")
            return

        # 写入预测结果（格式：图片路径 预测车牌）
        with open(output_txt, "w", encoding="utf-8") as f:
            for img_path in image_files:
                pred_plate = self.extract_license_plate(img_path)
                # 按标注文件格式写入（可根据需求调整格式）
                f.write(f"{img_path} {pred_plate}\n")

        print(f"✅ 预测标注文件已生成：{output_txt}")
        print(f"📊 处理图片总数：{len(image_files)}")


def main():
    predictor = PaddleOCRPredictor()
    # 替换为你的数据集目录（核心修改点）
    ccpd_data_dir = r"D:\BaiduNetdiskDownload\CCPD-Dataset"

    if not os.path.exists(ccpd_data_dir):
        print(f"❌ 错误：数据集目录不存在 → {ccpd_data_dir}")
        return

    # 生成预测标注文件
    predictor.generate_pred_annotation(ccpd_data_dir)


if __name__ == "__main__":
    main()