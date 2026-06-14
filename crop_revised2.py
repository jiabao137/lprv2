import cv2
import numpy as np
import os

# 解析文件名提取四个顶点坐标（原逻辑保留）
def parse_filename(filename):
    fields = filename.split("-")
    vertices_str = fields[3].split("_")
    vertices_coords = [tuple(map(int, vertex.split("&"))) for vertex in vertices_str]
    return vertices_coords

# 裁剪车牌（新增向左加宽逻辑）
def crop_license_plate(image_path, vertices_coords, output_path, left_pad_ratio=0.08):
    """
    裁剪车牌，并人为向左加宽 bounding box 以保护边缘省份汉字
    :param left_pad_ratio: 向左侧加宽的比例，0.08 表示加宽车牌宽度的 8%
    """
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Unable to load image {image_path}")
        return

    points = np.array(vertices_coords, dtype=np.float32)
    points = points[[2, 3, 0, 1]]  # 重排顶点顺序: (tl, tr, br, bl) -> 左上, 右上, 右下, 左下
    (tl, tr, br, bl) = points

    # --- 新增逻辑：计算车牌宽度并向左延伸 Bounding Box ---
    # 计算当前 bounding box 的平均宽度
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    avg_width = (widthA + widthB) / 2.0

    # 计算需要向左延伸的像素值
    pad_x = int(avg_width * left_pad_ratio)

    # 将左上角和左下角的 X 坐标向左平移（注意不能小于0）
    tl[0] = max(0, tl[0] - pad_x)
    bl[0] = max(0, bl[0] - pad_x)

    # 更新坐标点集合
    points = np.array([tl, tr, br, bl], dtype=np.float32)
    # --------------------------------------------------------

    # 基于更新后的坐标，重新计算最终裁剪的宽和高
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))

    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(int(heightA), int(heightB))

    # 透视变换
    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(points, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))

    cv2.imwrite(output_path, warped)

# 单目录裁剪（原batch逻辑封装）
def process_single_dir(input_dir, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    # 统计处理数量
    count = 0
    for filename in os.listdir(input_dir):
        if filename.endswith(".jpg"):
            image_path = os.path.join(input_dir, filename)
            output_path = os.path.join(output_dir, filename)
            vertices_coords = parse_filename(filename)
            # 调用裁剪函数
            crop_license_plate(image_path, vertices_coords, output_path)
            count += 1
    print(f"✅ 处理完成：{input_dir} → {output_dir}，共裁剪 {count} 张图片")

# 批量处理多个目录
def batch_process_multiple_dirs(dir_pairs):
    for input_dir, output_dir in dir_pairs:
        if os.path.exists(input_dir):
            process_single_dir(input_dir, output_dir)
        else:
            print(f"❌ 输入目录不存在：{input_dir}")

# 主执行逻辑
if __name__ == "__main__":
    # 定义需要处理的数据集目录对（Base+Challenge）
    dataset_pairs = [
        (r"D:\BaiduNetdiskDownload\CCPD-Dataset\CCPD-Base", r"E:\PythonProject10\crop_output1"),
        (r"D:\BaiduNetdiskDownload\CCPD-Dataset\CCPD-Challenge", r"E:\PythonProject10\crop_output2")
    ]
    batch_process_multiple_dirs(dataset_pairs)