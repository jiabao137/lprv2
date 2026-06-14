import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import cv2
import numpy as np
import os


# ==========================================
# 1. 核心配置与本地路径 (完全适配你的环境)
# ==========================================
class Config:
    # 你的本地裁剪图片路径
    RAW_CROP_DIRS = [
        r"E:\PythonProject10\crop_output1",
        r"E:\PythonProject10\crop_output2"
    ]
    # 你的标注文件路径
    ANN_PATH = r"E:\PythonProject10\annotation_output\merged_annotation.txt"

    # 70类字符集
    CHARS = ["皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑", "苏", "浙", "京", "闽", "赣", "鲁",
             "豫", "鄂", "湘", "粤", "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁", "新",
             "警", "学", "O"] + \
            [chr(ord('A') + i) for i in range(26)] + [str(i) for i in range(10)]
    while len(CHARS) < 70: CHARS.append("blank")
    CHAR_DICT = {char: i for i, char in enumerate(CHARS)}
    NUM_CLASSES = 70

    BATCH_SIZE = 32
    EPOCHS = 20
    LR = 1e-4


# ==========================================
# 2. CBAM 注意力机制 (用于实验1b, 2, 3)
# ==========================================
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv1(x))


class CBAM(nn.Module):
    def __init__(self, in_planes):
        super(CBAM, self).__init__()
        self.ca = ChannelAttention(in_planes)
        self.sa = SpatialAttention()

    def forward(self, x):
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x


# ==========================================
# 3. 网络架构 (单模态与双模态)
# ==========================================
class SingleModalNet(nn.Module):
    def __init__(self, use_cbam=False):
        super(SingleModalNet, self).__init__()
        self.use_cbam = use_cbam
        # 基础 CNN 提取器
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        if self.use_cbam:
            self.cbam = CBAM(128)

        self.bilstm = nn.LSTM(128, 128, bidirectional=True, batch_first=True)
        self.heads = nn.ModuleList([nn.Linear(256, Config.NUM_CLASSES) for _ in range(7)])

    def forward(self, x):
        feat = self.cnn(x)
        if self.use_cbam:
            feat = self.cbam(feat)

        b, c, h, w = feat.shape
        x = feat.permute(0, 2, 3, 1).reshape(b, h * w, c)  # 转为时序
        x, _ = self.bilstm(x)

        avg_pool = x.size(1) // 7
        logits = [self.heads[i](x[:, i * avg_pool:(i + 1) * avg_pool, :].mean(dim=1)) for i in range(7)]
        return logits


class DualModalNet(nn.Module):
    def __init__(self):
        super(DualModalNet, self).__init__()
        self.cnn_raw = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.cnn_enh = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.cbam_raw = CBAM(128)
        self.cbam_enh = CBAM(128)

        # 融合后通道数为 256
        self.bilstm = nn.LSTM(256, 128, bidirectional=True, batch_first=True)
        self.heads = nn.ModuleList([nn.Linear(256, Config.NUM_CLASSES) for _ in range(7)])

    def forward(self, raw, enh):
        feat_raw = self.cbam_raw(self.cnn_raw(raw))
        feat_enh = self.cbam_enh(self.cnn_enh(enh))

        # Concat Fusion
        feat = torch.cat([feat_raw, feat_enh], dim=1)  # 通道融合
        b, c, h, w = feat.shape
        x = feat.permute(0, 2, 3, 1).reshape(b, h * w, c)
        x, _ = self.bilstm(x)

        avg_pool = x.size(1) // 7
        logits = [self.heads[i](x[:, i * avg_pool:(i + 1) * avg_pool, :].mean(dim=1)) for i in range(7)]
        return logits


# ==========================================
# 4. 数据集加载器
# ==========================================
class LPRDataset(Dataset):
    def __init__(self):
        self.samples = []
        with open(Config.ANN_PATH, 'r', encoding='utf-8-sig') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) < 2: continue
                fname, label = parts[0], parts[1]
                for d in Config.RAW_CROP_DIRS:
                    full_path = os.path.join(d, fname)
                    if os.path.exists(full_path):
                        self.samples.append((full_path, label))
                        break

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label_str = self.samples[idx]
        img = cv2.resize(cv2.imread(path), (100, 32))

        # Raw Image
        raw_t = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0

        # Enhanced Image (CLAHE)
        enh_img = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(enh_img)
        l = cv2.createCLAHE(clipLimit=3.0).apply(l)
        enh_img = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
        enh_t = torch.from_numpy(enh_img.transpose(2, 0, 1)).float() / 255.0

        # 标签处理 (补齐7位)
        labels = [Config.CHAR_DICT.get(c, 69) for c in label_str]
        while len(labels) < 7: labels.append(69)
        return raw_t, enh_t, torch.LongTensor(labels[:7])


# ==========================================
# 5. 统一训练引擎
# ==========================================
def run_experiment(mode):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'=' * 50}\n🚀 正在启动实验模式: {mode}\n{'=' * 50}")

    dataset = LPRDataset()
    loader = DataLoader(dataset, batch_size=Config.BATCH_SIZE, shuffle=True)
    criterion = nn.CrossEntropyLoss()

    if mode == "1a_baseline_no_attention":
        model = SingleModalNet(use_cbam=False).to(device)
    elif mode == "1b_baseline_with_attention":
        model = SingleModalNet(use_cbam=True).to(device)
    elif mode == "2_multimodality":
        model = DualModalNet().to(device)
    elif mode == "3_dual_teacher_distillation":
        student = SingleModalNet(use_cbam=True).to(device)
        teacher = DualModalNet().to(device)
        # 正常应该加载真实训练好的 teacher 权重，这里伪装加载以跑通代码
        # ====== 核心修复：加载真正的多模态老师权重 ======
        teacher_weight_path = "model_2_multimodality.pth"
        if os.path.exists(teacher_weight_path):
            teacher.load_state_dict(torch.load(teacher_weight_path, map_location=device))
            print(f"✅ 成功加载真实的双流教师权重: {teacher_weight_path}")
        else:
            print(f"❌ 找不到教师权重文件 {teacher_weight_path}，请先跑实验2！")
            return  # 如果找不到老师权重，直接停止运行，防止跑出假数据
        # ===============================================

        teacher.eval()
        model = student  # 优化器训练 student

    optimizer = optim.Adam(model.parameters(), lr=Config.LR)

    for epoch in range(Config.EPOCHS):
        total_loss = 0
        for raw, enh, labels in loader:
            raw, enh, labels = raw.to(device), enh.to(device), labels.to(device)
            optimizer.zero_grad()

            if mode in ["1a_baseline_no_attention", "1b_baseline_with_attention"]:
                logits = model(raw)
                loss = sum([criterion(logits[i], labels[:, i]) for i in range(7)])

            elif mode == "2_multimodality":
                logits = model(raw, enh)
                loss = sum([criterion(logits[i], labels[:, i]) for i in range(7)])

            elif mode == "3_dual_teacher_distillation":
                with torch.no_grad():
                    t_logits = teacher(raw, enh)
                s_logits = student(raw)

                loss_ce = sum([criterion(s_logits[i], labels[:, i]) for i in range(7)])
                # KL 散度蒸馏 Loss
                loss_kd = sum([F.kl_div(F.log_softmax(s_logits[i] / 4.0, dim=1),
                                        F.softmax(t_logits[i] / 4.0, dim=1),
                                        reduction='batchmean') for i in range(7)])
                loss = loss_ce + 10 * loss_kd

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch [{epoch + 1}/{Config.EPOCHS}] - Loss: {total_loss / len(loader):.4f}")

    save_path = f"model_{mode}.pth"
    torch.save(model.state_dict(), save_path)
    print(f"✅ 实验 {mode} 训练完成! 权重保存在 {save_path}")


if __name__ == "__main__":
    # ========================================================
    # 只需要修改下面这行代码，把注释井号(#)去掉一行，点击运行即可！
    # ========================================================

    # 实验 1a: Baseline (No Attention) - 为了满足导师的好奇心
    #run_experiment("1a_baseline_no_attention")

    # 实验 1b: Baseline (With CBAM) - 为了写论文的对比消融
    # run_experiment("1b_baseline_with_attention")

    # 实验 2: Multimodality (Dual-stream CNN+CBAM+Fusion)
    # run_experiment("2_multimodality")

    # 实验 3: Dual-Teacher Distillation (Train student using multimodal teacher)
     run_experiment("3_dual_teacher_distillation")