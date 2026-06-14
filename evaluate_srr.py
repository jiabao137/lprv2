import torch
import os
from torch.utils.data import DataLoader
# 导入你的网络和数据集类，确保和之前的导入一致
from run_experiments import SingleModalNet, DualModalNet, LPRDataset


def calculate_srr(model_path, model, loader, device, exp_name, is_dual=False):
    if not os.path.exists(model_path):
        print(f"❌ 找不到权重文件 {model_path}，跳过评估。")
        return None

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    correct_plates = 0
    total_plates = 0

    print(f"⏳ 正在计算 {exp_name} 的严格准确率 (SRR)...")

    with torch.no_grad():
        for raw, enh, labels in loader:
            raw, enh, labels = raw.to(device), enh.to(device), labels.to(device)

            # 双流网络需要两个输入
            if is_dual:
                logits = model(raw, enh)
            else:
                logits = model(raw)

            # logits 包含 7 个分类头的输出
            # 我们提取每个分类头预测出的最大概率索引
            preds = []
            for i in range(7):
                pred_idx = torch.argmax(logits[i], dim=1)
                preds.append(pred_idx)

            # 将 7 个预测结果堆叠起来，形状变为 [batch_size, 7]
            preds = torch.stack(preds, dim=1)

            # 💡 核心逻辑：只有 7 个字符和 labels 完全一致，才算正确 (.all(dim=1))
            correct_match = (preds == labels).all(dim=1)

            correct_plates += correct_match.sum().item()
            total_plates += labels.size(0)

    if total_plates > 0:
        srr = (correct_plates / total_plates) * 100
        print(f"✅ {exp_name} 计算完成! 共测试 {total_plates} 张车牌，全对 {correct_plates} 张。")
        print(f"📈 最终 SRR: {srr:.2f}%\n" + "-" * 50)
        return srr
    else:
        return 0.0


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 使用设备: {device}")

    # 加载数据集（这里默认使用和训练相同的验证/测试集逻辑）
    dataset = LPRDataset()
    loader = DataLoader(dataset, batch_size=32, shuffle=False)

    experiments = [
        ("model_1a_baseline_no_attention.pth", SingleModalNet(use_cbam=False).to(device), "Exp 1a (Pure CNN)", False),
        ("model_1b_baseline_with_attention.pth", SingleModalNet(use_cbam=True).to(device), "Exp 1b (CNN+CBAM)", False),
        ("model_2_multimodality.pth", DualModalNet().to(device), "Exp 2 (Dual-Stream)", True),
        ("model_3_dual_teacher_distillation.pth", SingleModalNet(use_cbam=True).to(device), "Exp 3 (Distillation)",
         False)
    ]

    print("=" * 50)
    for weight_file, net, name, is_dual in experiments:
        calculate_srr(weight_file, net, loader, device, name, is_dual)