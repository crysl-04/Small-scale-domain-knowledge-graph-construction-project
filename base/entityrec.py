from datasets import load_dataset
import spacy
from collections import defaultdict
import json
import pycountry

def parse_conll_dataset(dataset_split):
    """
    dataset_split是load_dataset("conll2003", split=...)返回的Dataset对象
    里面每条的' text'字段是原始一行文本，需要逐行解析，按空行分句
    """
    sentences = []
    sentence = {"tokens": [], "pos_tags": [], "chunk_tags": [], "ner_tags": []}

    for item in dataset_split:
        line = item["text"].strip()
        if not line:
            if sentence["tokens"]:
                sentences.append(sentence)
                sentence = {"tokens": [], "pos_tags": [], "chunk_tags": [], "ner_tags": []}
            continue
        if line.startswith("-DOCSTART-"):
            continue
        splits = line.split()
        if len(splits) != 4:
            continue
        token, pos, chunk, ner = splits
        sentence["tokens"].append(token)
        sentence["pos_tags"].append(pos)
        sentence["chunk_tags"].append(chunk)
        sentence["ner_tags"].append(ner)
    if sentence["tokens"]:
        sentences.append(sentence)
    return sentences


# 1. 准备国家集
countries = {country.name.upper() for country in pycountry.countries}
countries.update({"UK", "U.K.", "USA", "US"})
'''

custom_countries = {"UK", "U.K.", "USA", "US"}

for c in custom_countries:
    status = "✅ 在集合中" if c in countries else "❌ 不在集合中"
    print(f"{c}: {status}")

US: ❌ 不在集合中
USA: ❌ 不在集合中
U.K.: ❌ 不在集合中
UK: ❌ 不在集合中
'''

def preprocess_text(text):
    return text.replace("-", " ")

def correct_gpe_labels(entities):
    corrected = []
    for text, label in entities:
        if text.upper() in countries and label != "GPE":
            corrected.append((text, "GPE"))
        else:
            corrected.append((text, label))
    return corrected

def extract_entities_with_correction(text, nlp):
    text = preprocess_text(text)
    doc = nlp(text)
    entities = [(ent.text, ent.label_) for ent in doc.ents]
    corrected_entities = correct_gpe_labels(entities)
    return corrected_entities

def extract_entities(text, nlp):
    doc = nlp(text)
    return [(ent.text, ent.label_) for ent in doc.ents]

def process_dataset(split_name, data, nlp, max_samples=None):
    entity_dict = defaultdict(list)
    sentence_entity_list = []  # ⬅️ 新增：逐句实体识别结果存储

    print(f"\n处理数据集：{split_name}，句子数：{len(data)}")

    for i, example in enumerate(data):
        if max_samples and i >= max_samples:
            break
        text = " ".join(example["tokens"])
        entities = extract_entities_with_correction(text, nlp)

        # 保存逐句实体识别结果
        sentence_entity_list.append({
            "text": text,
            "entities": entities
        })

        if i < 3:
            print(f"示例{i+1}实体识别结果:", entities)

        for ent_text, ent_label in entities:
            entity_dict[ent_label].append(ent_text)

    # 保存分类汇总结果
    output_data = {}
    for label, entities in entity_dict.items():
        unique_entities = list(set(entities))
        output_data[label] = {
            "total": len(entities),
            "unique": len(unique_entities),
            "examples": unique_entities[:10],
            "all_entities": unique_entities
        }

    # 保存汇总结果 JSON
    file_name_summary = f"result/6.4/entity_summary_{split_name}.json"
    with open(file_name_summary, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=4, ensure_ascii=False)
    print(f"✅ {split_name} 实体识别统计已保存到 '{file_name_summary}'")

    # 保存逐句实体识别 JSON ⬇️⬇️⬇️
    file_name_sentence = f"result/6.4/entities_per_sentence_{split_name}.json"
    with open(file_name_sentence, "w", encoding="utf-8") as f:
        json.dump(sentence_entity_list, f, indent=4, ensure_ascii=False)
    print(f"✅ {split_name} 逐句实体识别结果已保存到 '{file_name_sentence}'")


import json
from collections import defaultdict

def process_txt_file_for_ner(txt_path, nlp, split_name="custom", max_samples=None):
    entity_dict = defaultdict(list)
    sentence_entity_list = []

    # 读取文本文件
    with open(txt_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    
    print(f"\n🔍 开始处理文本文件：{txt_path}，共 {len(lines)} 行")

    for i, line in enumerate(lines):
        if max_samples and i >= max_samples:
            break

        entities = extract_entities_with_correction(line, nlp)

        # 保存逐句实体识别结果
        sentence_entity_list.append({
            "text": line,
            "entities": entities
        })

        if i < 3:
            print(f"示例{i+1} 实体识别结果:", entities)

        for ent_text, ent_label in entities:
            entity_dict[ent_label].append(ent_text)

    # 分类汇总结果
    output_data = {}
    for label, entities in entity_dict.items():
        unique_entities = list(set(entities))
        output_data[label] = {
            "total": len(entities),
            "unique": len(unique_entities),
            "examples": unique_entities[:10],
            "all_entities": unique_entities
        }

    # 保存汇总结果
    file_name_summary = f"result/6.4/dataself/entity_summary_{split_name}.json"
    with open(file_name_summary, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=4, ensure_ascii=False)
    print(f"✅ 实体识别统计已保存到 '{file_name_summary}'")

    # 保存逐句识别结果
    file_name_sentence = f"result/6.4/dataself/entities_per_sentence_{split_name}.json"
    with open(file_name_sentence, "w", encoding="utf-8") as f:
        json.dump(sentence_entity_list, f, indent=4, ensure_ascii=False)
    print(f"✅ 每行文本实体识别结果已保存到 '{file_name_sentence}'")


def main():
    print("加载spaCy模型...")
    nlp = spacy.load("en_core_web_lg")

    print("加载CoNLL-2003原始数据集...")

    text = "U.N. official Ekeus heads for Baghdad."
    print("测试单条文本实体识别...")
    print(extract_entities(text, nlp))

    text = "SOCCER - JAPAN GET LUCKY WIN , CHINA IN SURPRISE DEFEAT ."
    print("测试单条文本实体识别...")
    print(extract_entities(text, nlp))
    print("测试单条文本实体识别（带GPE修正）...")
    print(extract_entities_with_correction(text, nlp))

    # # 这里每条是原始一行文本，需要逐行解析
    # dataset_train = load_dataset("conll2003", split="train")
    # dataset_valid = load_dataset("conll2003", split="validation")
    # dataset_test = load_dataset("conll2003", split="test")

    # print("预处理训练集...")
    # train_data = parse_conll_dataset(dataset_train)
    # print("预处理验证集...")
    # valid_data = parse_conll_dataset(dataset_valid)
    # print("预处理测试集...")
    # test_data = parse_conll_dataset(dataset_test)

    # print("用spaCy进行实体识别并统计...")
    # process_dataset("train", train_data, nlp)
    # process_dataset("valid", valid_data, nlp)
    # process_dataset("test", test_data, nlp)

    # 处理自定义文本文件
    process_txt_file_for_ner("result/6.4/dataself/sports_train_sentences.txt", nlp, split_name="sports_train")

    process_txt_file_for_ner("result/6.4/dataself/sports_valid_sentences.txt", nlp, split_name="sports_valid")

    process_txt_file_for_ner("result/6.4/dataself/sports_test_sentences.txt", nlp, split_name="sports_test")


if __name__ == "__main__":
    main()


