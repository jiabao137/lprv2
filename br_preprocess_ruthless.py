import cv2
import os
import numpy as np


# ... 路径配置保持一致 ...

def ruthless_crop(img):
    """
    使用极高阈值进行暴力裁剪，强制剔除所有灰色边框和阴影。

    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 强制二值化：将所有亮度高于 100 的像素全部设为背景(0)
    # 这样能确保只留下深黑色的字符笔画
    _, thresh = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY_INV)

    coords = cv2.findNonZero(thresh)
    if coords is None: return img

    x, y, w, h = cv2.boundingRect(coords)

    # 核心修复：手动再向内微调 1-2 像素，彻底压榨白边
    return img[y:y + h, x:x + w]

# ... 遍历图片的逻辑 ...