import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import os
import matplotlib

# 解决混淆矩阵中文字符（如省份简称）显示为方块的问题
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False

# ==========================================
# 1. 直接从你的训练脚本中导入配置和模型结构
# ⚠️ 请确保你的训练脚本名字叫 run_experiments_mbv3.py
# 如果你起了别的名字，请把下面的 run_experiments_mbv3 改成你的文件名
# ==========================================
from run_experiments_ctc import Config, SingleModalNet, DualModalNet, LPRDataset


# ==========================================
# 2. CTC 贪婪解码算法 (Greedy Decoding)
# ==========================================
def ctc_decode(logits, blank_label=0):
    """
    将网络输出的 [Time, Batch, Classes] 解码为最终的字符序列
    """
    # 1. 获取每个时间步概率最大的类别索引
    # logits shape: [Time, Batch, Classes] -> [Batch, Time]
    pred_idx = logits.permute(1, 0, 2).argmax(dim=-1).cpu().numpy()

    decoded_seqs = []
    for seq in pred_idx:
        decoded = []
        prev_char = -1
        for char in seq:
            # 2. 去除连续重复的字符，并且去除空白符 (Blank)
            if char != prev_char and char != blank_label:
                decoded.append(char)
            prev_char = char

        # 3. 规整化：为了和长度为7的真实标签画混淆矩阵，我们将预测结果填充或截断到7位
        # （注意：Strict Accuracy 还是严格按照实际序列比对的，这里的截断仅为了画图矩阵的维度对齐）
        if len(decoded) > 7:
            decoded = decoded[:7]
        while len(decoded) < 7:
            decoded.append(blank_label)  # 不够长的补为空白

        decoded_seqs.append(decoded)

    return decoded_seqs


# ==========================================
# 3. 核心评估函数
# ==========================================
def evaluate_model(mode, model_path, dataset_loader, device):
    print(f"\n{'-' * 50}\n🔎 正在评估模型: {mode}\n{'-' * 50}")

    # 1. 实例化对应的网络结构
    if mode in ["1a_baseline_no_attention", "1b_baseline_with_attention", "3_dual_teacher_distillation"]:
        use_cbam = (mode != "1a_baseline_no_attention")
        model = SingleModalNet(use_cbam=use_cbam).to(device)
    elif mode == "2_multimodality":
        model = DualModalNet().to(device)

    # 2. 加载之前跑好的权重
    if not os.path.exists(model_path):
        print(f"❌ 找不到权重文件 {model_path}，跳过评估。")
        return
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f"✅ 成功加载权重: {model_path}")

    correct_strict = 0
    total_samples = 0

    all_true_chars = []
    all_pred_chars = []

    with torch.no_grad():
        for raw, enh, labels in dataset_loader:
            raw, enh, labels = raw.to(device), enh.to(device), labels.to(device)

            # 前向传播
            if mode == "2_multimodality":
                logits = model(raw, enh)
            else:
                logits = model(raw)

            # CTC 解码
            decoded_preds = ctc_decode(logits, blank_label=0)
            true_labels = labels.cpu().numpy().tolist()

            # 计算指标
            for pred_seq, true_seq in zip(decoded_preds, true_labels):
                total_samples += 1

                # 严格准确率 (SRR): 必须 7 个字符位置完全一致，且没有多预测或少预测
                if pred_seq == true_seq:
                    correct_strict += 1

                # 收集用于画混淆矩阵的字符
                all_true_chars.extend(true_seq)
                all_pred_chars.extend(pred_seq)

    # 3. 打印 Strict Accuracy
    srr_accuracy = (correct_strict / total_samples) * 100
    print(f"🎯 严格序列识别率 (Strict SRR): {srr_accuracy:.2f}% ({correct_strict}/{total_samples})")

    # 4. 生成并保存高分辨率混淆矩阵 PNG
    cm = confusion_matrix(all_true_chars, all_pred_chars, labels=range(Config.NUM_CLASSES))

    plt.figure(figsize=(24, 20))  # 设置足够大的画布以容纳 71 个类别
    sns.heatmap(cm, annot=False, cmap='Blues', cbar=True, fmt='g',
                xticklabels=Config.CHARS, yticklabels=Config.CHARS)

    plt.title(f'Confusion Matrix - {mode}\nStrict SRR: {srr_accuracy:.2f}%', fontsize=24)
    plt.xlabel('Predicted Label', fontsize=18)
    plt.ylabel('True Label', fontsize=18)
    plt.xticks(rotation=90, fontsize=10)
    plt.yticks(rotation=0, fontsize=10)

    # 调整布局并保存
    plt.tight_layout()
    cm_filename = f"CM_{mode}.png"
    plt.savefig(cm_filename, dpi=300)  # 300dpi 保存为高清大图，可直接放进大论文
    plt.close()

    print(f"🖼️ 混淆矩阵已保存为: {cm_filename}")


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 启动 CTC 评估流水线，使用设备: {device}")

    # 初始化 DataLoader (由于是评估，我们将 shuffle 设为 False)
    # 注意：这里调用的是原有的验证/测试集，如果你想看模型在原训练集上的收敛情况，直接跑即可
    dataset = LPRDataset()
    loader = DataLoader(dataset, batch_size=Config.BATCH_SIZE, shuffle=False)

    # 定义你要评估的四个模型及其权重路径
    experiments = [
        ("1a_baseline_no_attention", "model_1a_baseline_no_attention_mbv3.pth"),
        ("1b_baseline_with_attention", "model_1b_baseline_with_attention_mbv3.pth"),
        ("2_multimodality", "model_2_multimodality_mbv3.pth"),
        ("3_dual_teacher_distillation", "model_3_dual_teacher_distillation_mbv3.pth")
    ]

    # 循环自动评估并生成图表
    for mode, weight_path in experiments:
        evaluate_model(mode, weight_path, loader, device)

    print("\n🎉 所有实验评估完毕！请在文件夹中查看你的 SRR 数据和混淆矩阵图片！")