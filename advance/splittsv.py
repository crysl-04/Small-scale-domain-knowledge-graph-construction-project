import os
import random


def split_file(input_path, output_base_path, output_incremental_path, ratio=2/3):
    # 读取数据
    with open(input_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # 拆分表头和数据
    header = lines[0]
    data = lines[1:]

    # 打乱顺序
    random.shuffle(data)

    # 划分数据
    split_index = int(len(data) * ratio)
    base_data = data[:split_index]
    incremental_data = data[split_index:]

    # 创建输出目录
    os.makedirs(os.path.dirname(output_base_path), exist_ok=True)
    os.makedirs(os.path.dirname(output_incremental_path), exist_ok=True)

    # 写入 base 文件
    with open(output_base_path, 'w', encoding='utf-8') as f:
        f.write(header)
        f.writelines(base_data)

    # 写入 incremental 文件
    with open(output_incremental_path, 'w', encoding='utf-8') as f:
        f.write(header)
        f.writelines(incremental_data)

    print(f"拆分完成: {os.path.basename(input_path)}")
    print(f"  → Base: {len(base_data)} 行 -> {output_base_path}")
    print(
        f"  → Incremental: {len(incremental_data)} 行 -> {output_incremental_path}\n")


# === 示例调用 ===
file_map = {
    'result\\6.4\\dataself\\sports_test_relation_tuples.csv': 'test',
    'result\\6.4\\dataself\\sports_train_relation_tuples.csv': 'train',
    'result\\6.4\\dataself\\sports_valid_relation_tuples.csv': 'valid'
}

for input_path, prefix in file_map.items():
    base_output = f'result\\6.4\\incre\\{prefix}_base.tsv'
    inc_output = f'result\\6.4\\incre\\{prefix}_incremental.tsv'
    split_file(input_path, base_output, inc_output)


'''
(pytorch) PS C:\code\knowledge-graph> python s1/splittsv.py
拆分完成: sports_test_relation_tuples.csv
  → Base: 294 行 -> result\6.4\incre\test_base.tsv
  → Incremental: 148 行 -> result\6.4\incre\test_incremental.tsv

拆分完成: sports_train_relation_tuples.csv
  → Base: 941 行 -> result\6.4\incre\train_base.tsv
  → Incremental: 471 行 -> result\6.4\incre\train_incremental.tsv

拆分完成: sports_valid_relation_tuples.csv
  → Base: 507 行 -> result\6.4\incre\valid_base.tsv
  → Incremental: 254 行 -> result\6.4\incre\valid_incremental.tsv
'''
