import json
import spacy
from spacy.tokens import DocBin
from seqeval.metrics import classification_report
import os
import datetime

def map_onto_conll_types(entity_label: str) -> str:
    mapping = {
        "PERSON": "PER",
        "LOC": "LOC",
        "ORG": "ORG",
        "FAC": "LOC",
        "GPE": "LOC",
        "DATE": "MISC",
        "CARDINAL": "MISC",
        "EVENT": "MISC",
        "PRODUCT": "MISC",
        "WORK_OF_ART": "MISC",
        "LAW": "MISC",
        "LANGUAGE": "MISC",
        "NORP": "MISC",
        "MONEY": "MISC",
        "PERCENT": "MISC",
        "QUANTITY": "MISC",
        "ORDINAL": "MISC",
        "TIME": "MISC"
    }
    return mapping.get(entity_label, "MISC")


def load_second_model_predicted(file_path: str) -> list[dict]:
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        print(f"已加载第二个模型预测文件: {file_path}，条数: {len(data)}")
        return data
    except Exception as e:
        print(f"加载第二个模型预测文件失败: {e}")
        return []

def load_true_docs(true_file: str) -> list[spacy.tokens.Doc]:
    try:
        nlp = spacy.blank("en")
        db = DocBin().from_disk(true_file)
        true_docs = list(db.get_docs(nlp.vocab))
        print(f"已加载真实标注: {true_file}")
        return true_docs
    except FileNotFoundError:
        print(f"错误：真实标注文件 '{true_file}' 未找到。")
        return []

def get_iob_tags_from_ents_with_blank(doc: spacy.tokens.Doc):
    nlp_blank = spacy.blank("en")
    doc_retokenized = nlp_blank(doc.text)
    tags = ['O'] * len(doc_retokenized)
    for ent in doc.ents:
        start_char = ent.start_char
        end_char = ent.end_char
        start_token_index = -1
        end_token_index = -1
        for i, token in enumerate(doc_retokenized):
            if token.idx == start_char:
                start_token_index = i
            if token.idx + len(token.text) == end_char:
                end_token_index = i + 1
                break
            elif token.idx <= start_char < token.idx + len(token.text):
                start_token_index = i
            elif token.idx < end_char <= token.idx + len(token.text):
                end_token_index = i + 1
                break
        if start_token_index != -1 and end_token_index != -1:
            for i in range(start_token_index, end_token_index):
                if i == start_token_index:
                    tags[i] = f'B-{ent.label_}'
                else:
                    tags[i] = f'I-{ent.label_}'
    return tags

def get_iob_tags_from_predicted_with_blank_tokenizer(text: str, predicted_entities: list[list[str]]):
    nlp_blank = spacy.blank("en")
    doc = nlp_blank(text)
    tags = ['O'] * len(doc)
    for entity_text, entity_label in predicted_entities:
        mapped_label = map_onto_conll_types(entity_label)  # 添加映射
        start_char = text.find(entity_text)
        if start_char == -1:
            continue
        end_char = start_char + len(entity_text)
        start_token_index = -1
        end_token_index = -1
        for i, token in enumerate(doc):
            if token.idx == start_char:
                start_token_index = i
            if token.idx + len(token.text) == end_char:
                end_token_index = i + 1
                break
            elif token.idx <= start_char < token.idx + len(token.text):
                start_token_index = i
            elif token.idx < end_char <= token.idx + len(token.text):
                end_token_index = i + 1
                break
        if start_token_index != -1 and end_token_index != -1 and start_token_index < end_token_index:
            for i in range(start_token_index, end_token_index):
                if i == start_token_index:
                    tags[i] = f'B-{mapped_label}'
                else:
                    tags[i] = f'I-{mapped_label}'
    return tags


def evaluate_iob_and_save_second_model(predicted_data: list[dict], true_file: str, output_dir="result/6.4/eval_res") -> None:
    true_tags = []
    pred_tags = []
    true_docs = load_true_docs(true_file)
    nlp_blank = spacy.blank("en")

    num_samples = len(predicted_data)
    print(f"开始处理第二个模型预测样本 {num_samples} 条进行评估...")

    for i, (item, true_doc) in enumerate(zip(predicted_data, true_docs)):
        print(f"处理样本 {i+1}/{num_samples}...")
        true_iob_tags = get_iob_tags_from_ents_with_blank(true_doc)
        pred_iob_tags = get_iob_tags_from_predicted_with_blank_tokenizer(item['text'], item['entities'])
        doc_predicted = nlp_blank(item['text'])

        if len(true_iob_tags) == len(pred_iob_tags) == len(doc_predicted):
            true_tags.append(true_iob_tags)
            pred_tags.append(pred_iob_tags)
        else:
            print(f"警告：文本长度不匹配，跳过样本: '{item['text'][:30]}...'")

    print("完成 IOB 标签转换，开始计算评估报告...")
    report = classification_report(true_tags, pred_tags, zero_division=0)

    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "s.evaluation_report_iob_second_model.txt")

    with open(output_file, "w", encoding="utf-8") as f:
        f.write("基于 IOB 标签的评估报告 (第二个模型，使用 spacy.blank('en') 分词器):\n")
        f.write(report)
        f.write(f"\n评估时间: {datetime.datetime.now().isoformat()}")

    print(f"第二个模型评估报告已保存到: {output_file}")

if __name__ == "__main__":
    base_path = "result/6.4"
    subsets = ["train", "valid", "test"]

    for subset in subsets:
        print(f"\n开始评估数据集: {subset}")

        true_file = f"{base_path}/data/{subset}.spacy"
        predicted_file_second = f"{base_path}/entities_per_sentence_{subset}.json"

        predicted_data_second = load_second_model_predicted(predicted_file_second)
        true_docs_loaded = load_true_docs(true_file)

        if not predicted_data_second or not true_docs_loaded or len(predicted_data_second) != len(true_docs_loaded):
            print(f"错误：{subset} 数据集加载失败或预测数据和真实标注条数不匹配。")
        else:
            output_dir = f"{base_path}/eval_res/{subset}"
            evaluate_iob_and_save_second_model(predicted_data_second, true_file, output_dir)
