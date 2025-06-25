from datasets import load_dataset

def parse_conll_dataset(dataset_split):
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

def save_sentences_plain(data, file_path):
    with open(file_path, "w", encoding="utf-8") as f:
        for sentence in data:
            line = " ".join(sentence["tokens"])
            f.write(line + "\n")

def main():
    print("加载CoNLL-2003数据集...")
    dataset_train = load_dataset("conll2003", split="train")
    dataset_valid = load_dataset("conll2003", split="validation")
    dataset_test = load_dataset("conll2003", split="test")

    print("预处理训练集...")
    train_data = parse_conll_dataset(dataset_train)
    print(f"训练集句子数: {len(train_data)}")

    print("预处理验证集...")
    valid_data = parse_conll_dataset(dataset_valid)
    print(f"验证集句子数: {len(valid_data)}")

    print("预处理测试集...")
    test_data = parse_conll_dataset(dataset_test)
    print(f"测试集句子数: {len(test_data)}")

    print("保存纯文本句子，每行一句...")
    save_sentences_plain(train_data, "result/6.4/train_sentences.txt")
    save_sentences_plain(valid_data, "result/6.4/valid_sentences.txt")
    save_sentences_plain(test_data, "result/6.4/test_sentences.txt")

    print("保存完成！")

if __name__ == "__main__":
    main()


'''
三个纯文本文件：

train_sentences.txt

valid_sentences.txt

test_sentences.txt

每个文件中，每一行是一条预处理后的句子

句子由原始CoNLL-2003数据集中每个句子的所有token用空格连接构成

里面只包含纯文本的句子，没有标签、没有标点分割符等额外信息

'''