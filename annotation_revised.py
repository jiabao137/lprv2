import os

provinces = ["皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑", "苏", "浙", "京", "闽", "赣", "鲁", "豫", "鄂",
             "湘", "粤", "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁", "新", "警", "学", "O"]
alphabets = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K', 'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W',
             'X', 'Y', 'Z', 'O']
ads = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K', 'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X',
       'Y', 'Z', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'O']


def custom_sort_key(filename):
    try:
        name_without_ext = os.path.splitext(filename)[0]
        parts = name_without_ext.split('-')
        area = int(parts[0])
        tilt_h = int(parts[1].split('_')[0])
        return (area, tilt_h)
    except:
        return (float('inf'), float('inf'))


def generate_annotation(crop_dirs, output_txt):
    output_dir = os.path.dirname(output_txt)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    with open(output_txt, 'w', encoding='utf-8-sig') as f_merge:
        total_count = 0
        for crop_dir in crop_dirs:
            if not os.path.exists(crop_dir):
                continue
            all_files = os.listdir(crop_dir)
            sorted_files = sorted(all_files, key=custom_sort_key)

            dir_count = 0
            for filename in sorted_files:
                if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                    parts = filename.split('-')
                    if len(parts) >= 7:
                        license_plate_index = parts[4].split('_')
                        if len(license_plate_index) != 7: continue

                        license_plate = ''
                        try:
                            province_index = int(license_plate_index[0])
                            letter_index = int(license_plate_index[1])
                            license_plate += provinces[province_index] + alphabets[letter_index]
                            for i in range(2, 7):
                                license_plate += ads[int(license_plate_index[i])]

                            # 【核心修改点】：同时写入文件名和标签，用制表符隔开
                            f_merge.write(f"{filename}\t{license_plate.strip()}\n")
                            dir_count += 1
                            total_count += 1
                        except:
                            pass
            print(f"✅ 标注完成：{crop_dir} → 有效标注 {dir_count} 条")
        print(f"\n🎉 合并标注文件：{output_txt}，总有效 {total_count} 条")


if __name__ == "__main__":
    crop_directories = [r"E:\PythonProject10\crop_output1", r"E:\PythonProject10\crop_output2"]
    merged_annotation = r"E:\PythonProject10\annotation_output\merged_annotation.txt"
    generate_annotation(crop_directories, merged_annotation)