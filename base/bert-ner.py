from transformers import AutoTokenizer, AutoModelForTokenClassification

model_name = "dslim/bert-base-NER"
save_dir = "./bert_base_ner_local"

# 下载并保存模型和分词器
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForTokenClassification.from_pretrained(model_name)

tokenizer.save_pretrained(save_dir)
model.save_pretrained(save_dir)
