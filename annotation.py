import os

# 数据集路径（图片所在文件夹）
dataset_path = r'E:\PythonProject10\crop_output2'
# 输出标签文件（覆盖原文件）
output_train_list = r'E:\PythonProject10\annotation_output2\annotation2.txt'

# 省份/字母/数字列表（和你之前一致）
provinces = ["皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑", "苏", "浙", "京", "闽", "赣", "鲁", "豫", "鄂",
             "湘", "粤", "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁", "新", "警", "学", "O"]
alphabets = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K', 'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W',
             'X', 'Y', 'Z', 'O']
ads = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K', 'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X',
       'Y', 'Z', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'O']


def custom_sort_key(filename):
    """
    自定义排序函数：根据 CCPD 文件名的前两个数值字段进行排序。
    格式: Area-Tilt_degree-...
    """
    try:
        # 移除非图片扩展名部分，方便处理
        name_without_ext = os.path.splitext(filename)[0]
        parts = name_without_ext.split('-')

        # 1. 提取 Area (parts[0])
        area = int(parts[0])

        # 2. 提取 Tilt degree (parts[1])。格式为 '95_113'，我们只取第一个值
        tilt_parts = parts[1].split('_')
        tilt_h = int(tilt_parts[0])

        # 返回 (Area, Tilt_h) 作为排序的键
        return (area, tilt_h)
    except (IndexError, ValueError):
        # 如果文件名格式不符合预期，将其放在排序末尾
        return (float('inf'), float('inf'))


# ----------------------------------------------------------------------
# 关键修改：获取所有文件并使用自定义函数进行排序
all_files = os.listdir(dataset_path)
sorted_files = sorted(all_files, key=custom_sort_key)
# ----------------------------------------------------------------------


# 关键：用 utf-8-sig 编码（避免 BOM 头干扰）
with open(output_train_list, 'w', encoding='utf-8-sig') as f_train:
    for filename in sorted_files:
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            # 提取车牌逻辑（保持不变）

            parts = filename.split('-')

            # 确保至少有 7 个字段
            if len(parts) >= 7:
                license_plate_index_str = parts[4]
                license_plate_index = license_plate_index_str.split('_')

                # 车牌有 7 个字符（省份+字母+5个字符），所以应该有 7 个索引
                if len(license_plate_index) != 7:
                    # print(f"跳过无效索引行：{filename}")
                    continue

                # 生成车牌标签
                license_plate = ''
                valid = True

                try:
                    # 1. 省份
                    province_index = int(license_plate_index[0])
                    if 0 <= province_index < len(provinces):
                        license_plate += provinces[province_index]
                    else:
                        valid = False
                    if not valid: continue

                    # 2. 字母
                    letter_index = int(license_plate_index[1])
                    if 0 <= letter_index < len(alphabets):
                        license_plate += alphabets[letter_index]
                    else:
                        valid = False
                    if not valid: continue

                    # 3. 剩余 5 个字符
                    for i in range(2, 7):
                        char_index = int(license_plate_index[i])
                        if 0 <= char_index < len(ads):
                            license_plate += ads[char_index]
                        else:
                            valid = False
                            break

                except ValueError:
                    # 索引不是数字，无效
                    valid = False

                if valid:
                    # 写入车牌号（每行一个）
                    f_train.write(f"{license_plate.strip()}\n")

print("标签文件重新生成完成！")