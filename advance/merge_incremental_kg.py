import os

def load_kg(file_path):
    triples = []
    with open(file_path, 'r', encoding='utf-8') as f:
        next(f)  # 如果有表头，跳过第一行
        for line in f:
            line = line.strip()
            if not line:  # 跳过空行
                continue
            parts = line.split('\t')
            if len(parts) != 3:
                print(f"Warning: malformed line skipped: {line}")
                continue
            h, r, t = parts
            triples.append((h, r, t))
    return triples


def load_id_file(file_path):
    id_map = {}
    if not os.path.exists(file_path):
        return id_map
    with open(file_path, 'r', encoding='utf-8') as f:
        next(f)  # skip the first line
        for line in f:
            item, idx = line.strip().split('\t')
            id_map[item] = int(idx)
    return id_map

def save2id(file_path, items):
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(str(len(items)) + "\n")
        for item, idx in items.items():
            f.write(f"{item}\t{idx}\n")

def save_kg(file_path, triples):
    with open(file_path, "w", encoding="utf-8") as f:
        for h, r, t in triples:
            f.write(f"{h}\t{r}\t{t}\n")

if __name__ == "__main__":
    base_kg_path = "result/sampletxt2/sports_test_triples.tsv"
    new_kg_path = "result/sampletxt2/sports_test_add_data.tsv"
    merged_kg_path = "result/sampletxt2/merged_kg.txt"
    
    base_entity2id_path = "result/sampletxt2/base_entity2id.txt"
    base_relation2id_path = "result/sampletxt2/base_relation2id.txt"
    
    merged_entity2id_path = "result/sampletxt2/merged_entity2id.txt"
    merged_relation2id_path = "result/sampletxt2/merged_relation2id.txt"

    base_triples = load_kg(base_kg_path)
    new_triples = load_kg(new_kg_path)
    merged_triples = base_triples + new_triples

    # 加载基础映射
    entity2id = load_id_file(base_entity2id_path)
    relation2id = load_id_file(base_relation2id_path)

    max_ent_id = max(entity2id.values(), default=-1)
    max_rel_id = max(relation2id.values(), default=-1)

    # 更新映射，但不改原始文件，而是保存到新的文件
    for h, r, t in new_triples:
        for ent in [h, t]:
            if ent not in entity2id:
                max_ent_id += 1
                entity2id[ent] = max_ent_id
        if r not in relation2id:
            max_rel_id += 1
            relation2id[r] = max_rel_id

    save_kg(merged_kg_path, merged_triples)
    save2id(merged_entity2id_path, entity2id)
    save2id(merged_relation2id_path, relation2id)

    print(f"Merged KG saved to {merged_kg_path}")
    print(f"New entity2id saved to {merged_entity2id_path}")
    print(f"New relation2id saved to {merged_relation2id_path}")

def merge_kg_and_ids(base_kg_paths, new_kg_paths, base_entity2id_path, base_relation2id_path,
                     merged_kg_paths, merged_entity2id_path, merged_relation2id_path):
    # 加载实体关系映射
    entity2id = load_id_file(base_entity2id_path)
    relation2id = load_id_file(base_relation2id_path)

    max_ent_id = max(entity2id.values(), default=-1)
    max_rel_id = max(relation2id.values(), default=-1)

    merged_triples_all = {key: [] for key in merged_kg_paths.keys()}

    # 合并数据并扩充entity2id和relation2id
    for data_type in base_kg_paths.keys():  # 'train', 'valid', 'test'
        base_triples = load_kg(base_kg_paths[data_type])
        new_triples = load_kg(new_kg_paths[data_type])
        merged_triples = base_triples + new_triples
        merged_triples_all[data_type] = merged_triples

        for h, r, t in new_triples:
            for ent in [h, t]:
                if ent not in entity2id:
                    max_ent_id += 1
                    entity2id[ent] = max_ent_id
            if r not in relation2id:
                max_rel_id += 1
                relation2id[r] = max_rel_id

    # 保存合并后的三元组文件
    for data_type, path in merged_kg_paths.items():
        save_kg(path, merged_triples_all[data_type])

    # 保存新的实体和关系映射文件
    save2id(merged_entity2id_path, entity2id)
    save2id(merged_relation2id_path, relation2id)

    print("✅ KG triples and IDs merged and saved.")


if __name__ == "__main__":
    base_kg_paths = {
        'train': "result/6.4/incre/train_base.tsv",
        'valid': "result/6.4/incre/valid_base.tsv",
        'test':  "result/6.4/incre/test_base.tsv"
    }
    new_kg_paths = {
        'train': "result/6.4/incre/train_incremental.tsv",
        'valid': "result/6.4/incre/valid_incremental.tsv",
        'test':  "result/6.4/incre/test_incremental.tsv"
    }
    merged_kg_paths = {
        'train': "result/6.4/incre/res/merged_train.tsv",
        'valid': "result/6.4/incre/res/merged_valid.tsv",
        'test':  "result/6.4/incre/res/merged_test.tsv"
    }

    base_entity2id_path = "result/6.4/incre/res/base_entity2id.txt"
    base_relation2id_path = "result/6.4/incre/res/base_relation2id.txt"
    merged_entity2id_path = "result/6.4/incre/res/merged_entity2id.txt"
    merged_relation2id_path = "result/6.4/incre/res/merged_relation2id.txt"

    merge_kg_and_ids(base_kg_paths, new_kg_paths, base_entity2id_path, base_relation2id_path,
                     merged_kg_paths, merged_entity2id_path, merged_relation2id_path)
