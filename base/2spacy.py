from datasets import load_dataset
import spacy
from spacy.tokens import DocBin
from tqdm import tqdm
import os

def parse_conll_dataset(dataset_split):
    """
    将 HuggingFace `conll2003` 数据集分割成句子级别。
    每条数据是 `text` 字段表示的一个原始 conll 行。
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

def convert_to_spacy(sentences, output_path):
    """
    将解析后的句子数据转换为 SpaCy 的 DocBin 格式保存.
    """
    nlp = spacy.blank("en")
    doc_bin = DocBin()

    for item in tqdm(sentences, desc=f"转换中: {output_path}"):
        tokens = item["tokens"]
        labels = item["ner_tags"]

        doc = nlp.make_doc(" ".join(tokens))
        ents = []

        # 字符偏移计算实体位置
        i = 0
        char_idx = 0
        while i < len(tokens):
            token = tokens[i]
            label = labels[i]
            start = char_idx
            end = start + len(token)

            if label.startswith("B-"):
                ent_label = label[2:]
                j = i + 1
                while j < len(tokens) and labels[j] == f"I-{ent_label}":
                    end += 1 + len(tokens[j])  # 空格 + token长度
                    j += 1
                span = doc.char_span(start, end, label=ent_label)
                if span:
                    ents.append(span)
                i = j
                char_idx = end + 1 if j < len(tokens) else end
            else:
                i += 1
                char_idx = end + 1

        doc.ents = ents
        doc_bin.add(doc)

    doc_bin.to_disk(output_path)
    print(f"✅ 已保存: {output_path}")

def process_split(split_name, save_dir="result/6.4/data"):
    print(f"\n🚀 正在处理 split: {split_name}")
    dataset = load_dataset("conll2003", split=split_name)
    sentences = parse_conll_dataset(dataset)
    os.makedirs(save_dir, exist_ok=True)
    output_path = os.path.join(save_dir, f"{split_name}.spacy")
    convert_to_spacy(sentences, output_path)

if __name__ == "__main__":
    for split in ["train", "validation", "test"]:
        process_split(split)
