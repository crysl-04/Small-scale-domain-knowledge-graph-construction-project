import os

def build_id_mappings(files):
    entities = set()
    relations = set()

    for file_path in files:
        if not os.path.exists(file_path):
            print(f"Warning: file {file_path} not found, skipping.")
            continue
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue  # 跳过空行
                parts = line.split('\t')
                if len(parts) != 3:
                    print(f"Warning: line {line_num} in {file_path} is malformed: {line}")
                    continue
                h, r, t = parts
                entities.add(h)
                entities.add(t)
                relations.add(r)

    entity2id = {ent: idx for idx, ent in enumerate(sorted(entities))}
    relation2id = {rel: idx for idx, rel in enumerate(sorted(relations))}

    return entity2id, relation2id

def save2id(file_path, items):
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(str(len(items)) + "\n")
        for item, idx in items.items():
            f.write(f"{item}\t{idx}\n")

if __name__ == "__main__":
    # 这里加入你所有数据集的路径，保证完整性
    # files = [
    #     'result/sampletxt2/sports_train_triples.tsv',
    #     'result/sampletxt2/sports_valid_triples.tsv',
    #     'result/sampletxt2/sports_test_triples.tsv'
    # ]
    # files = [
    #     'result/sampletxt2/sports_train_add_data.tsv',
    #     'result/sampletxt2/sports_valid_add_data.tsv',
    #     'result/sampletxt2/sports_test_add_data.tsv'
    # ]
    # files = [
    #     'result/6.4/incre/train_base.tsv',
    #     'result/6.4/incre/valid_base.tsv',
    #     'result/6.4/incre/test_base.tsv'
    # ]
    files = [
        'result/6.4/incre/train_base.tsv',
        'result/6.4/incre/valid_base.tsv',
        'result/6.4/incre/test_base.tsv'
    ]

    entity2id, relation2id = build_id_mappings(files)

    save2id("result/6.4/incre/res/base_entity2id.txt", entity2id)
    save2id("result/6.4/incre/res/base_relation2id.txt", relation2id)

    print("Entity and Relation mappings saved.")
