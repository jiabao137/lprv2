import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib as mpl
from collections import defaultdict, Counter
import os

# 1. 关闭字体查找警告
mpl.rcParams['font.sans-serif'] = ['Microsoft YaHei']  # 指定默认中文字体（微软雅黑）
mpl.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
plt.rcParams['font.family'] = 'sans-serif'
# ========== 原有代码继续 ==========

# -------------------------- 配置项 --------------------------
# 真实标注文件路径（你合并后的txt）
TRUE_LABELS_PATH = r"E:\PythonProject10\annotation_output\merged_annotation.txt"
# 预测结果文件路径（需按相同顺序保存预测的车牌，每行一个）
PRED_LABELS_PATH = r"E:\PythonProject10\prediction_output\pred_annotation.txt"
# 可视化保存路径（混淆矩阵图）
CONFUSION_MATRIX_SAVE_PATH = r"E:\PythonProject10\metrics_output\confusion_matrix.png"
# 所有可能的字符集合（匹配你的标注规则）
PROVINCES = ["皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑", "苏", "浙", "京", "闽", "赣", "鲁", "豫", "鄂",
             "湘", "粤", "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁", "新", "警", "学", "O"]
ALPHABETS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K', 'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W',
             'X', 'Y', 'Z', 'O']
ADS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K', 'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X',
       'Y', 'Z', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'O']
# 合并所有字符（用于混淆矩阵）
ALL_CHARS = PROVINCES + ALPHABETS + ADS


# -------------------------- 核心函数 --------------------------

def load_labels(file_path):
    """加载标注文件（真实/预测），返回车牌列表"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在：{file_path}")

    labels = []
    invalid_lines = []  # 记录无效行
    with open(file_path, 'r', encoding='utf-8-sig') as f:
        for line_num, line in enumerate(f, 1):
            plate = line.strip()
            if len(plate) == 7:  # 确保是7位有效车牌
                labels.append(plate)
            else:
                invalid_lines.append(f"行{line_num}：内容='{plate}'，长度={len(plate)}")

    # 打印调试信息
    print(f"✅ 加载标签完成：{file_path}")
    print(f"   有效车牌数：{len(labels)}")
    if invalid_lines:
        print(f"   无效行（前10行）：{invalid_lines[:10]}")
    return labels


def calculate_character_accuracy(true_plates, pred_plates):
    """计算字符级准确率：统计所有位置正确的字符数 / 总字符数"""
    if len(true_plates) != len(pred_plates):
        raise ValueError(f"真实标签数量（{len(true_plates)}）与预测标签数量（{len(pred_plates)}）不匹配！")

    correct_chars = 0
    total_chars = 0
    char_error_stats = defaultdict(Counter)  # 按位置统计字符错误

    for true_plate, pred_plate in zip(true_plates, pred_plates):
        for pos, (true_char, pred_char) in enumerate(zip(true_plate, pred_plate)):
            total_chars += 1
            if true_char == pred_char:
                correct_chars += 1
            else:
                char_error_stats[pos][(true_char, pred_char)] += 1  # 记录(真实,预测)错误对

    char_acc = correct_chars / total_chars if total_chars > 0 else 0.0
    return char_acc, char_error_stats


def calculate_plate_accuracy(true_plates, pred_plates):
    """计算车牌级准确率：完全正确的车牌数 / 总车牌数"""
    if len(true_plates) != len(pred_plates):
        raise ValueError(f"真实标签数量（{len(true_plates)}）与预测标签数量（{len(pred_plates)}）不匹配！")

    correct_plates = 0
    plate_errors = []  # 记录错误的车牌对 (真实, 预测)
    for true_plate, pred_plate in zip(true_plates, pred_plates):
        if true_plate == pred_plate:
            correct_plates += 1
        else:
            plate_errors.append((true_plate, pred_plate))

    plate_acc = correct_plates / len(true_plates) if len(true_plates) > 0 else 0.0
    return plate_acc, plate_errors


def build_confusion_matrix(true_plates, pred_plates, all_chars):
    """构建字符级混淆矩阵"""
    # 字符到索引的映射
    char2idx = {char: idx for idx, char in enumerate(all_chars)}
    idx2char = {idx: char for char, idx in char2idx.items()}

    # 初始化混淆矩阵
    cm = np.zeros((len(all_chars), len(all_chars)), dtype=int)

    # 填充混淆矩阵
    for true_plate, pred_plate in zip(true_plates, pred_plates):
        for true_char, pred_char in zip(true_plate, pred_plate):
            if true_char in char2idx and pred_char in char2idx:
                true_idx = char2idx[true_char]
                pred_idx = char2idx[pred_char]
                cm[true_idx][pred_idx] += 1

    return cm, char2idx, idx2char


def plot_confusion_matrix(cm, char2idx, save_path, top_k=20):
    """绘制混淆矩阵（只显示错误最多的前top_k个字符，避免图表过密）"""
    # 计算每个字符的总错误数（排除对角线）
    char_error_counts = {}
    for char, idx in char2idx.items():
        total = cm[idx].sum()
        correct = cm[idx, idx]
        error = total - correct
        if error > 0:
            char_error_counts[char] = error

    # 新增：无错误时直接提示并返回，不绘图
    if not char_error_counts:
        print("ℹ️  无字符识别错误，无需绘制混淆矩阵！")
        return

    # 取错误最多的前top_k个字符
    top_error_chars = sorted(char_error_counts.keys(), key=lambda x: char_error_counts[x], reverse=True)[:top_k]
    top_idx = [char2idx[char] for char in top_error_chars]

    # 截取混淆矩阵
    cm_subset = cm[np.ix_(top_idx, top_idx)]

    # 绘图
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm_subset,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=top_error_chars,
                yticklabels=top_error_chars)
    plt.xlabel('预测字符', fontsize=12)
    plt.ylabel('真实字符', fontsize=12)
    plt.title(f'车牌字符混淆矩阵（前{top_k}个错误最多字符）', fontsize=14)
    plt.tight_layout()

    # 保存图片
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"✅ 混淆矩阵已保存至：{save_path}")

def print_metrics_report(true_plates, pred_plates):
    """打印完整的评估报告"""
    # 1. 基础指标
    char_acc, char_error_stats = calculate_character_accuracy(true_plates, pred_plates)
    plate_acc, plate_errors = calculate_plate_accuracy(true_plates, pred_plates)

    print("=" * 50)
    print("🚗 车牌识别评估报告")
    print("=" * 50)
    print(f"总车牌数量：{len(true_plates)}")
    print(f"字符级准确率：{char_acc:.4f} ({int(char_acc * 100)}%)")
    print(f"车牌级准确率：{plate_acc:.4f} ({int(plate_acc * 100)}%)")
    print(f"完全正确的车牌数：{int(plate_acc * len(true_plates))} / {len(true_plates)}")
    print(f"错误车牌数：{len(plate_errors)}")
    print("-" * 50)

    # 2. 按位置统计字符错误
    print("\n📊 按位置统计字符错误（位置0=省份，1=字母，2-6=后5位）：")
    for pos in range(7):
        errors = char_error_stats.get(pos, Counter())
        if errors:
            top_errors = errors.most_common(3)  # 前3个高频错误
            print(f"  位置{pos}：共 {sum(errors.values())} 个错误 | 高频错误：{top_errors}")
        else:
            print(f"  位置{pos}：无错误")

    # 3. 示例错误车牌
    print("\n❌ 错误车牌示例（前5个）：")
    for i, (true, pred) in enumerate(plate_errors[:5]):
        print(f"  真实：{true} → 预测：{pred}")
    print("=" * 50)


# -------------------------- 主执行逻辑 --------------------------
if __name__ == "__main__":
    # 1. 加载标签
    true_plates = load_labels(TRUE_LABELS_PATH)
    pred_plates = load_labels(PRED_LABELS_PATH)

    # 2. 校验数量
    if len(true_plates) == 0 or len(pred_plates) == 0:
        raise ValueError("真实标签或预测标签为空！")

    # 3. 计算指标并打印报告
    print_metrics_report(true_plates, pred_plates)

    # 4. 构建并绘制混淆矩阵
    cm, char2idx, idx2char = build_confusion_matrix(true_plates, pred_plates, ALL_CHARS)
    plot_confusion_matrix(cm, char2idx, CONFUSION_MATRIX_SAVE_PATH, top_k=20)

    print("\n🎉 评估完成！所有结果已输出/保存")