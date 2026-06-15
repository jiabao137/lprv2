import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import cv2
import numpy as np
import os


# ==========================================
# 1. 核心配置与本地路径
# ==========================================
class Config:
    RAW_CROP_DIRS = [
        r"E:\PythonProject10\crop_output1",
        r"E:\PythonProject10\crop_output2"
    ]
    ANN_PATH = r"E:\PythonProject10\annotation_output\merged_annotation.txt"

    CHARS = ["-", "皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑", "苏", "浙", "京", "闽", "赣", "鲁",
             "豫", "鄂", "湘", "粤", "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁", "新",
             "警", "学", "O"] + \
            [chr(ord('A') + i) for i in range(26)] + [str(i) for i in range(10)]

    while len(CHARS) < 71: CHARS.append("blank_pad")
    CHAR_DICT = {char: i for i, char in enumerate(CHARS)}
    NUM_CLASSES = len(CHARS)

    BATCH_SIZE = 32
    EPOCHS = 20
    LR = 5e-4


# ==========================================
# 2. OCR 专用的轻量级 MobileNetV3 骨干网络
# ==========================================
class hswish(nn.Module):
    def forward(self, x):
        return x * F.relu6(x + 3, inplace=True) / 6


class MobileBlock(nn.Module):
    def __init__(self, in_c, exp_c, out_c, stride):
        super().__init__()
        self.use_res_connect = stride == 1 and in_c == out_c
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, exp_c, 1, 1, 0, bias=False),
            nn.BatchNorm2d(exp_c),
            hswish(),
            nn.Conv2d(exp_c, exp_c, 3, stride, 1, groups=exp_c, bias=False),
            nn.BatchNorm2d(exp_c),
            hswish(),
            nn.Conv2d(exp_c, out_c, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_c)
        )

    def forward(self, x):
        return x + self.conv(x) if self.use_res_connect else self.conv(x)


class MobileNetV3_OCR(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False),  # 16x50
            nn.BatchNorm2d(16),
            hswish(),
            MobileBlock(16, 16, 16, stride=(2, 1)),  # 8x50
            MobileBlock(16, 64, 24, stride=(2, 2)),  # 4x25
            MobileBlock(24, 72, 24, stride=1),  # 4x25
            MobileBlock(24, 72, 40, stride=(2, 1)),  # 2x25
            MobileBlock(40, 120, 40, stride=1),  # 2x25
            MobileBlock(40, 120, 48, stride=1),  # 2x25
            MobileBlock(48, 288, 96, stride=(2, 1)),  # 1x25
            MobileBlock(96, 576, 96, stride=1),  # 1x25
            nn.Conv2d(96, 256, 1, 1, 0, bias=False),  # 1x25
            nn.BatchNorm2d(256),
            hswish()
        )

    def forward(self, x):
        return self.features(x)


# ==========================================
# 3. CBAM 注意力机制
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
# 4. 终极网络架构 (包含 use_cbam 开关)
# ==========================================
class SingleModalNet(nn.Module):
    def __init__(self, use_cbam=False):
        super(SingleModalNet, self).__init__()
        self.use_cbam = use_cbam

        self.cnn = MobileNetV3_OCR()

        # 只有在 1b 和 3(Student) 的时候才会激活 CBAM
        if self.use_cbam:
            self.cbam = CBAM(256)

        self.bilstm = nn.LSTM(256, 128, bidirectional=True, batch_first=True)
        self.ctc_fc = nn.Linear(256, Config.NUM_CLASSES)

    def forward(self, x):
        feat = self.cnn(x)  # [B, 256, 1, 25]

        # 1a 实验会跳过这步，直接将纯 CNN 特征送入 BiLSTM
        if self.use_cbam:
            feat = self.cbam(feat)

        b, c, h, w = feat.shape
        x = feat.permute(0, 3, 1, 2).reshape(b, w, c * h)

        x, _ = self.bilstm(x)
        logits = self.ctc_fc(x)

        return logits.permute(1, 0, 2)


class DualModalNet(nn.Module):
    def __init__(self):
        super(DualModalNet, self).__init__()
        self.cnn_raw = MobileNetV3_OCR()
        self.cnn_enh = MobileNetV3_OCR()
        self.cbam_raw = CBAM(256)
        self.cbam_enh = CBAM(256)

        self.bilstm = nn.LSTM(512, 128, bidirectional=True, batch_first=True)
        self.ctc_fc = nn.Linear(256, Config.NUM_CLASSES)

    def forward(self, raw, enh):
        feat_raw = self.cbam_raw(self.cnn_raw(raw))
        feat_enh = self.cbam_enh(self.cnn_enh(enh))

        feat = torch.cat([feat_raw, feat_enh], dim=1)

        b, c, h, w = feat.shape
        x = feat.permute(0, 3, 1, 2).reshape(b, w, c * h)

        x, _ = self.bilstm(x)
        logits = self.ctc_fc(x)

        return logits.permute(1, 0, 2)


# ==========================================
# 5. 数据集加载器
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

        raw_t = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0

        enh_img = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(enh_img)
        l = cv2.createCLAHE(clipLimit=3.0).apply(l)
        enh_img = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
        enh_t = torch.from_numpy(enh_img.transpose(2, 0, 1)).float() / 255.0

        labels = [Config.CHAR_DICT.get(c, 1) for c in label_str]
        return raw_t, enh_t, torch.LongTensor(labels[:7])


# ==========================================
# 6. 统一训练引擎
# ==========================================
def run_experiment(mode):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'=' * 50}\n🚀 启动 MobileNetV3 满血版实验: {mode}\n{'=' * 50}")

    dataset = LPRDataset()
    loader = DataLoader(dataset, batch_size=Config.BATCH_SIZE, shuffle=True)

    ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)

    # 在这里精确控制模型实例化，1a 是纯粹的无注意力架构
    if mode == "1a_baseline_no_attention":
        model = SingleModalNet(use_cbam=False).to(device)
    elif mode == "1b_baseline_with_attention":
        model = SingleModalNet(use_cbam=True).to(device)
    elif mode == "2_multimodality":
        model = DualModalNet().to(device)
    elif mode == "3_dual_teacher_distillation":
        student = SingleModalNet(use_cbam=True).to(device)
        teacher = DualModalNet().to(device)

        teacher_weight_path = "model_2_multimodality_mbv3.pth"
        if os.path.exists(teacher_weight_path):
            teacher.load_state_dict(torch.load(teacher_weight_path, map_location=device))
            print(f"✅ 成功加载多模态教师权重: {teacher_weight_path}")
        else:
            print(f"❌ 找不到教师权重 {teacher_weight_path}，请先运行实验 2！")
            return

        teacher.eval()
        model = student

    optimizer = optim.Adam(model.parameters(), lr=Config.LR)

    for epoch in range(Config.EPOCHS):
        total_loss = 0
        for raw, enh, labels in loader:
            raw, enh, labels = raw.to(device), enh.to(device), labels.to(device)
            optimizer.zero_grad()

            b = raw.size(0)

            if mode in ["1a_baseline_no_attention", "1b_baseline_with_attention"]:
                logits = model(raw)
            elif mode == "2_multimodality":
                logits = model(raw, enh)

            if mode != "3_dual_teacher_distillation":
                log_probs = F.log_softmax(logits, dim=2)
                t_len = log_probs.size(0)

                input_lengths = torch.full(size=(b,), fill_value=t_len, dtype=torch.long).to(device)
                target_lengths = torch.full(size=(b,), fill_value=7, dtype=torch.long).to(device)

                loss = ctc_loss(log_probs, labels, input_lengths, target_lengths)

            elif mode == "3_dual_teacher_distillation":
                with torch.no_grad():
                    t_logits = teacher(raw, enh)
                s_logits = student(raw)

                s_log_probs = F.log_softmax(s_logits, dim=2)
                t_len = s_log_probs.size(0)
                input_lengths = torch.full(size=(b,), fill_value=t_len, dtype=torch.long).to(device)
                target_lengths = torch.full(size=(b,), fill_value=7, dtype=torch.long).to(device)
                loss_ce = ctc_loss(s_log_probs, labels, input_lengths, target_lengths)

                temp = 4.0
                loss_kd = nn.KLDivLoss(reduction='batchmean')(
                    F.log_softmax(s_logits / temp, dim=2),
                    F.softmax(t_logits / temp, dim=2)
                ) * (temp * temp)

                loss = loss_ce + 10 * loss_kd

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch [{epoch + 1}/{Config.EPOCHS}] - Loss: {total_loss / len(loader):.4f}")

    save_path = f"model_{mode}_mbv3.pth"
    torch.save(model.state_dict(), save_path)
    print(f"✅ 实验 {mode} 训练完成! 权重保存在 {save_path}")


if __name__ == "__main__":
    # 按照先后顺序，依次解开注释跑这四个实验！

    # 第 1 步：最纯粹的单流基线 (MobileNetV3 + BiLSTM + CTC)，验证没有 CBAM 时的情况
    # run_experiment("1a_baseline_no_attention")

    # 第 2 步：加入 CBAM 的最强单流，这就是将来要在边缘设备部署的那个版本
    # run_experiment("1b_baseline_with_attention")

    # 第 3 步：多模态双流网络，负责教导学生的“老师”
    # run_experiment("2_multimodality")

    # 第 4 步：终极双师架构，用老师去蒸馏那个带有 CBAM 的单流学生！
     run_experiment("3_dual_teacher_distillation")