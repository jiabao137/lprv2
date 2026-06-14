import os

# ===================== 路径配置（按你的实际路径修改）=====================
# CCPD数据集根路径（包含CCPD-Base/CCPD-Challenge）
ROOT_DIR = r'D:\BaiduNetdiskDownload\CCPD-Dataset'
# 最终生成的标注文件路径
ANNOTATION_PATH = r'E:\PythonProject10\annotation.txt'

# ===================== 字符映射配置 =====================
provinces = ["皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑",
             "苏", "浙", "京", "闽", "赣", "鲁", "豫", "鄂", "湘", "粤",
             "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁",
             "新", "警", "学", "O"]
alphabets = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K', 'L', 'M',
             'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', 'O']
ads = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K', 'L', 'M', 'N',
       'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', '0', '1',
       '2', '3', '4', '5', '6', '7', '8', '9', 'O']


def generate_annotation():
    # 确保标注文件所在文件夹存在
    anno_dir = os.path.dirname(ANNOTATION_PATH)
    if not os.path.exists(anno_dir):
        os.makedirs(anno_dir)

    # 遍历两个子数据集（CCPD-Base/CCPD-Challenge）
    subset_dirs = ['CCPD-Base', 'CCPD-Challenge']
    total_written = 0  # 统计写入的标注数

    with open(ANNOTATION_PATH, 'w', encoding='utf-8') as f:
        for subset in subset_dirs:
            subset_path = os.path.join(ROOT_DIR, subset)
            if not os.path.exists(subset_path):
                print(f"警告：子数据集路径不存在 → {subset_path}")
                continue

            # 遍历当前子集下的所有图片
            for filename in os.listdir(subset_path):
                if not filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                    continue  # 跳过非图片文件

                # 解析CCPD文件名格式
                parts = filename.split('-')
                if len(parts) < 7:
                    print(f"跳过：文件名格式异常 → {filename}")
                    continue

                # 提取车牌字符索引
                license_plate_index = parts[4].split('_')
                if len(license_plate_index) != 7:
                    print(f"跳过：车牌索引数量异常 → {filename}")
                    continue

                # 拼接完整车牌
                license_plate = ""
                valid = True

                # 1. 省份简称（第一位）
                try:
                    province_idx = int(license_plate_index[0])
                    if 0 <= province_idx < len(provinces):
                        license_plate += provinces[province_idx]
                    else:
                        valid = False
                        print(f"无效省份索引 → {filename} | 索引：{province_idx}")
                except ValueError:
                    valid = False
                    print(f"省份索引非数字 → {filename}")

                # 2. 字母（第二位）
                if valid:
                    try:
                        letter_idx = int(license_plate_index[1])
                        if 0 <= letter_idx < len(alphabets):
                            license_plate += alphabets[letter_idx]
                        else:
                            valid = False
                            print(f"无效字母索引 → {filename} | 索引：{letter_idx}")
                    except ValueError:
                        valid = False
                        print(f"字母索引非数字 → {filename}")

                # 3. 后五位字符（字母+数字）
                if valid:
                    for i in range(2, 7):
                        try:
                            char_idx = int(license_plate_index[i])
                            if 0 <= char_idx < len(ads):
                                license_plate += ads[char_idx]
                            else:
                                valid = False
                                print(f"无效字符索引 → {filename} | 位置：{i} | 索引：{char_idx}")
                                break
                        except ValueError:
                            valid = False
                            print(f"字符索引非数字 → {filename} | 位置：{i}")
                            break

                # 4. 写入标注（关键修改：使用图片绝对路径）
                if valid:
                    img_abs_path = os.path.join(subset_path, filename)  # 绝对路径
                    f.write(f"{img_abs_path} {license_plate}\n")
                    total_written += 1

    print(f"\n标注生成完成！")
    print(f"标注文件路径：{ANNOTATION_PATH}")
    print(f"有效标注数量：{total_written}")


if __name__ == '__main__':
    generate_annotation()