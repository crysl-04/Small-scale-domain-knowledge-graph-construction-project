import json
import pandas as pd

# 读取三个 JSON 文件的路径
files = {
    "Train": "entity_summary_train.json",
    "Valid": "entity_summary_valid.json",
    "Test": "entity_summary_test.json"
}

# 收集所有实体类型
entity_types = set()
file_data = {}

for split, path in files.items():
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        file_data[split] = data
        entity_types.update(data.keys())

entity_types = sorted(entity_types)

# 创建一个完整的 DataFrame 来保存 total 和 unique
rows = []
for et in entity_types:
    row = {"Entity Type": et}
    for split in files.keys():
        stats = file_data[split].get(et, {"total": 0, "unique": 0})
        row[f"{split}_total"] = stats.get("total", 0)
        row[f"{split}_unique"] = stats.get("unique", 0)
    rows.append(row)

df_full = pd.DataFrame(rows).set_index("Entity Type")

# 输出并保存
print(df_full)
df_full.to_csv("all_entity_statistics.csv")
