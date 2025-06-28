import csv
from collections import Counter

def count_relation_tuples(file_path):
    total = 0
    relation_counter = Counter()
    with open(file_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)  # 跳过表头行
        for row in reader:
            if len(row) != 3:
                continue  # 跳过异常行
            _, relation, _ = row
            relation_counter[relation] += 1
            total += 1
    return total, relation_counter

if __name__ == "__main__":
    files = ["train_relation_tuples.csv", "valid_relation_tuples.csv", "test_relation_tuples.csv"]
    for file in files:
        total, relation_counts = count_relation_tuples(file)
        print(f"文件 {file} 总三元组数: {total}")
        print(f"关系类型统计（前10）:")
        for rel, count in relation_counts.most_common(10):
            print(f"  {rel}: {count}")
        print("-" * 40)
