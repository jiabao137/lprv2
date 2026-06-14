import os
import random
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ===================== 全局配置 =====================
ROOT_DIR = r'D:\BaiduNetdiskDownload\CCPD-Dataset'  # 仅用于日志，实际用标注文件的绝对路径
ANNOTATION_PATH = r'E:\PythonProject10\annotation.txt'  # 标注文件路径
DEVICE = torch.device('cpu')  # 强制使用CPU
BATCH_SIZE = 8  # 按CPU性能调整
NUM_SAMPLE_IMAGES = 1200  # 采样数量（不超过总有效标注数）


# ===================== 数据集类（适配绝对路径）=====================
class CCPDDataset(Dataset):
    def __init__(self, annotation_path, num_images=None):
        self.annotation_path = annotation_path
        self.image_paths = []
        self.license_plates = []

        # 加载标注文件（直接读取绝对路径）
        self._load_annotations()
        # 采样指定数量的图片
        if num_images is not None and num_images > 0:
            self._sample_images(num_images)

    def _load_annotations(self):
        """加载标注文件（格式：图片绝对路径 车牌）"""
        if not os.path.exists(self.annotation_path):
            raise FileNotFoundError(f"标注文件不存在 → {self.annotation_path}")

        with open(self.annotation_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        for line in lines:
            line = line.strip()
            if not line:
                continue
            # 分割：绝对路径 车牌（注意路径含空格的情况，用split(' ', 1)）
            parts = line.split(' ', 1)
            if len(parts) != 2:
                print(f"跳过无效标注行：{line}")
                continue
            img_abs_path, plate = parts
            # 验证图片是否存在
            if os.path.exists(img_abs_path):
                self.image_paths.append(img_abs_path)
                self.license_plates.append(plate)
            else:
                print(f"警告：图片不存在 → {img_abs_path}")

        if len(self.image_paths) == 0:
            raise ValueError("未加载到任何有效图片，请检查标注文件和数据集路径")

    def _sample_images(self, num_images):
        """安全采样，避免超限"""
        total_available = len(self.image_paths)
        if num_images > total_available:
            print(f"警告：采样数量({num_images}) > 可用图片数({total_available})，自动调整为{total_available}")
            num_images = total_available

        sample_indices = random.sample(range(total_available), num_images)
        self.image_paths = [self.image_paths[i] for i in sample_indices]
        self.license_plates = [self.license_plates[i] for i in sample_indices]

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        """返回图片绝对路径和车牌（CPU模式）"""
        img_path = self.image_paths[idx]
        plate = self.license_plates[idx]
        return img_path, plate


# ===================== 评估指标计算 =====================
def calculate_accuracy(predictions, ground_truths):
    """完全匹配准确率"""
    correct = sum(1 for p, gt in zip(predictions, ground_truths) if p == gt)
    total = len(predictions)
    return correct / total if total > 0 else 0.0


def calculate_char_accuracy(predictions, ground_truths):
    """字符级准确率"""
    correct_chars = 0
    total_chars = 0
    for pred, gt in zip(predictions, ground_truths):
        total_chars += 7  # CCPD车牌固定7位
        # 逐字符匹配
        for i in range(min(len(pred), len(gt))):
            if pred[i] == gt[i]:
                correct_chars += 1
        # 长度不足部分计为错误
        correct_chars += max(0, 7 - max(len(pred), len(gt))) * 0
    return correct_chars / total_chars if total_chars > 0 else 0.0


# ===================== 主函数 =====================
def main():
    print(f"使用设备：{DEVICE}")
    print(f"标注文件路径：{ANNOTATION_PATH}")

    # 1. 加载数据集
    try:
        dataset = CCPDDataset(ANNOTATION_PATH, num_images=NUM_SAMPLE_IMAGES)
        dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)  # CPU用num_workers=0
        print(f"数据集加载完成 → 总样本数：{len(dataset)}")
    except Exception as e:
        print(f"数据集加载失败：{e}")
        return

    # 2. 模拟推理（替换为你的模型代码）
    all_predictions = []
    all_ground_truths = []

    for batch_idx, (img_paths, plates) in enumerate(dataloader):
        # 替换此处为你的模型推理逻辑
        # 示例：img = Image.open(img_paths[0]) → 预处理 → model推理 → pred_plate
        preds = plates  # 临时模拟：用真实车牌作为预测

        all_predictions.extend(preds)
        all_ground_truths.extend(plates)

        # 打印进度
        if (batch_idx + 1) % 10 == 0:
            print(f"处理进度：{batch_idx + 1}/{len(dataloader)} 批次")

    # 3. 计算指标
    if not all_predictions:
        print("无预测结果，无法计算指标")
        return

    acc = calculate_accuracy(all_predictions, all_ground_truths)
    char_acc = calculate_char_accuracy(all_predictions, all_ground_truths)

    # 4. 输出结果
    print("\n===================== 评估结果 =====================")
    print(f"整体准确率（完全匹配）：{acc:.4f} ({int(acc * 100)}%)")
    print(f"字符级准确率：{char_acc:.4f} ({int(char_acc * 100)}%)")
    print(f"总测试样本数：{len(all_ground_truths)}")


if __name__ == '__main__':
    main()