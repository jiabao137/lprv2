import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import cv2, numpy as np, os

# 配置保持一致
PRETRAINED_MODEL = r"E:\PythonProject10\student_model_v4.pth"
IMG_DIR = r"C:\Users\lenovo\Desktop\UH\2026-4-24\benchmarks-master\benchmarks-master\endtoend\br\cropped_images"
LABEL_FILE = r"C:\Users\lenovo\Desktop\UH\2026-4-24\benchmarks-master\benchmarks-master\endtoend\br\val_br_cropped.txt"
SAVE_PATH = r"E:\PythonProject10\student_v4_br_aligned.pth"

CHARS = ['皖', '沪', '津', '渝', '冀', '晋', '蒙', '辽', '吉', '黑', '苏', '浙', '京', '闽', '赣', '鲁', '豫', '鄂',
         '湘', '粤', '桂', '琼', '川', '贵', '云', '藏', '陕', '甘', '青', '宁', '新',
         'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K', 'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X',
         'Y', 'Z',
         '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '-']
while len(CHARS) < 70: CHARS.append(f"blank")
CHARS_DICT = {char: i for i, char in enumerate(CHARS)}


class AlignedBRDataset(Dataset):
    def __init__(self):
        with open(LABEL_FILE, "r", encoding="utf-8") as f: self.lines = f.readlines()

    def __len__(self): return len(self.lines)

    def __getitem__(self, idx):
        name, raw_label = self.lines[idx].strip().split('\t')
        # 核心：将 7 位纯文本转换为 7 位带横线标签 (例如: JGZ3298 -> JGZ-329)
        # 这样能让 4 块切片刚好对着图片里的短横线
        aligned_label = raw_label[:3] + "-" + raw_label[3:6]

        img = cv2.imread(os.path.join(IMG_DIR, name))
        img = cv2.resize(img, (100, 32)).transpose(2, 0, 1) / 255.0
        indices = [CHARS_DICT.get(c, 69) for c in aligned_label]
        return torch.FloatTensor(img), torch.LongTensor(indices)


# ... (此处省略与之前一致的 StudentNet 定义) ...

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StudentNet().to(device)
    model.load_state_dict(torch.load(PRETRAINED_MODEL, map_location=device))

    loader = DataLoader(AlignedBRDataset(), batch_size=8, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)  # 提高 LR
    criterion = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(80):  # 增加 Epoch
        for imgs, labels in loader:
            optimizer.zero_grad()
            logits = model(imgs.to(device))
            loss = sum([criterion(logits[i], labels[:, i].to(device)) for i in range(7)])
            loss.backward();
            optimizer.step()
        if (epoch + 1) % 10 == 0: print(f"Epoch {epoch + 1} Aligned")
    torch.save(model.state_dict(), SAVE_PATH)


if __name__ == "__main__": train()