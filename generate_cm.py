import torch
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader
# 注意这里多导入了一个 DualModalNet
from run_experiments import SingleModalNet, DualModalNet, LPRDataset, Config

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def plot_and_save_cm(y_true, y_pred, labels, title, save_path):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(14, 12))
    sns.heatmap(cm, annot=False, cmap='Blues', fmt='g', xticklabels=labels, yticklabels=labels)
    plt.title(title, fontsize=18, fontweight='bold')
    plt.xlabel('Predicted Character', fontsize=14)
    plt.ylabel('True Character', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"📉 成功生成矩阵图: {save_path}")


def evaluate_and_draw(model_path, model, loader, device, exp_name, is_dual=False):
    print(f"\n🚀 正在评估模型: {exp_name}")
    if not os.path.exists(model_path):
        print(f"❌ 找不到权重文件 {model_path}，请确认是否已训练完成。")
        return

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    y_true_all, y_pred_all = [], []
    idx_to_char = {i: c for i, c in enumerate(Config.CHARS)}

    with torch.no_grad():
        for raw, enh, labels in loader:
            raw, enh = raw.to(device), enh.to(device)

            # 🌟 核心区别：如果是实验2的双流网络，必须传两个图像进去！
            if is_dual:
                logits = model(raw, enh)
            else:
                logits = model(raw)

            for i in range(7):
                pred_idx = torch.argmax(logits[i], dim=1)
                true_idx = labels[:, i]

                for p, t in zip(pred_idx.cpu().numpy(), true_idx.cpu().numpy()):
                    pred_char = idx_to_char.get(p, "Miss")
                    true_char = idx_to_char.get(t, "Miss")
                    if true_char != "blank":
                        y_true_all.append(true_char)
                        y_pred_all.append(pred_char)

    cm_labels = [c for c in Config.CHARS if c != "blank"] + ["Miss", "Other"]
    plot_and_save_cm(y_true_all, y_pred_all, cm_labels, f"Confusion Matrix: {exp_name}", f"cm_{exp_name}.png")


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = LPRDataset()
    loader = DataLoader(dataset, batch_size=32, shuffle=False)

    # 🌟 这里配置了全部的 4 个实验，并用 True/False 标记是否为双模态
    experiments = [
        ("model_1a_baseline_no_attention.pth", SingleModalNet(use_cbam=False).to(device), "Exp 1a - Pure CNN Baseline",
         False),
        ("model_1b_baseline_with_attention.pth", SingleModalNet(use_cbam=True).to(device), "Exp 1b - CNN with CBAM",
         False),
        ("model_2_multimodality.pth", DualModalNet().to(device), "Exp 2 - Dual-Stream Multimodality", True),
        ("model_3_dual_teacher_distillation.pth", SingleModalNet(use_cbam=True).to(device), "Exp 3 - Distilled Student",
         False)
    ]

    for weight_file, net, name, is_dual in experiments:
        evaluate_and_draw(weight_file, net, loader, device, name.replace(" ", "_").lower(), is_dual)

    print("\n🎉 4 个实验的评估全部完成！早点休息！")