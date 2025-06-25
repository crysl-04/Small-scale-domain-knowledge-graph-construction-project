import csv
import os

def convert_csv_to_tsv_inplace(file_path):
    # 读取原始 CSV 数据
    with open(file_path, 'r', encoding='utf-8') as infile:
        reader = csv.reader(infile)
        lines = list(reader)

    # 删除表头（如果存在）
    if lines and lines[0] == ['entity1', 'relation', 'entity2']:
        lines = lines[1:]

    # 检查数据格式
    cleaned_lines = []
    for i, row in enumerate(lines, start=2):
        if len(row) != 3:
            print(f"⚠️ 第 {i} 行不是 3 列，跳过: {row}")
            continue
        cleaned_lines.append('\t'.join(col.strip() for col in row))

    # 直接覆盖原文件为 TSV 格式
    with open(file_path, 'w', encoding='utf-8') as outfile:
        for line in cleaned_lines:
            outfile.write(line + '\n')

    print(f"✅ 文件已覆盖为 TSV 格式: {file_path}")

# 示例调用
convert_csv_to_tsv_inplace('result/6.4/incre/test_base.tsv')
convert_csv_to_tsv_inplace('result/6.4/incre/test_incremental.tsv')

convert_csv_to_tsv_inplace('result/6.4/incre/train_base.tsv')
convert_csv_to_tsv_inplace('result/6.4/incre/train_incremental.tsv')

convert_csv_to_tsv_inplace('result/6.4/incre/valid_base.tsv')
convert_csv_to_tsv_inplace('result/6.4/incre/valid_incremental.tsv')

