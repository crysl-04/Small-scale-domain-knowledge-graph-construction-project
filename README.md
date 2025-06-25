#### predict_entities_lg.py

python scripts/predict_entities_lg.py

该脚本实现了以下功能：
加载SpaCy数据：从.spacy文件中加载文档数据。
实体识别：使用SpaCy的en_core_web_lg模型对文档进行实体识别。
类型映射：将识别的实体类型映射到CoNLL-2003标准的类型。
保存结果：将预测的实体及其类型保存到CSV和JSON文件中。
统计实体计数：统计每种CoNLL-2003实体类型的出现次数。


#### evaluate_lg.py

python scripts/evaluate_lg.py

加载预测结果和真实标注数据：
从JSON文件中加载预测的实体识别结果。
从SpaCy格式的.spacy文件中加载真实标注数据。
将预测和真实标注转换为IOB标签格式：
使用spacy.blank('en')分词器对文本进行分词。
将预测的实体和真实标注转换为IOB标签序列。
评估预测结果：
使用seqeval库对预测的IOB标签和真实标注的IOB标签进行评估。
生成评估报告，包括精确度（Precision）、召回率（Recall）和F1分数（F1 Score）。
保存评估结果：
将评估报告保存到指定的输出目录中。


#### dataset.py

python scripts/dataset.py

load_conll_data(file_path) 函数:

接收 CoNLL 格式文件的路径作为输入。
逐行读取文件，提取词语（第一列）和实体标签（第四列）。
当遇到空行时，表示一个句子的结束。
创建一个 spaCy Doc 对象，并将提取的词语添加到其中。
遍历实体标签，根据 'B-' 和 'I-' 前缀识别命名实体的起始和结束位置以及类型。
创建 Span 对象来表示识别出的实体，并将其添加到 doc.ents 中。
返回包含 Doc 对象的列表。
save_spacy_format(data, output_path, nlp) 函数:

与之前的代码相同，用于将 spaCy Doc 对象列表保存为 .spacy 格式。
if __name__ == "__main__": 代码块:

初始化一个空的 spaCy 英文语言模型 (nlp = spacy.blank("en")).
指定数据集目录为 "conll2003"。
构建训练集、验证集和测试集文件的完整路径。
分别调用 load_conll_data 函数加载数据。
调用 save_spacy_format 函数将加载的数据保存为 train.spacy, dev.spacy, 和 test.spacy 文件。
打印转换完成的消息。

#### refer.py 构建知识图谱项目

python scripts/refer.py


#### test.py 仿照项目进行知识图谱搭建

python scripts/test.py

实现了以下任务：

实体识别： 使用 SpaCy 预训练模型进行命名实体识别和分类。
关系抽取： 尝试使用 SpaCy 的依存句法分析提取实体之间的关系，但方法较为基础，未使用 Matcher 或 Pattern Matching。
知识图谱： 将抽取的实体和关系整理为类似三元组的结构（在 Pandas DataFrame 中），并使用 NetworkX 进行了可视化（选做）。


代码尚未完全实现的任务包括：

微调自定义 NER 模型（加分项）。
使用 SpaCy 的 Matcher 或 Pattern Matching 进行更精确的关系抽取。
准确地从示例句子中提取出特定的关系类型（如 "affiliated_with" 和 "travels_to"）。
将知识图谱数据保存到 .csv 或 .json 文件。


python -m spacy train config.cfg --paths.train ./train.spacy --paths.dev ./dev.spacy


![alt text](add9be0165266d306f914dba734b2a3.png)

#### predict_model.py

python scripts/predict_model.py

训练后的模型进行预测
输出：
```
映射后的预测实体和计数已成功保存到 res\test_predicted_entities_new_model.json
映射后的预测实体和计数已成功保存到 JSON 文件完成 (基于新训练的模型)。
```


#### evaluate_model.py

python scripts/evaluate_model.py

评估新模型的预测结果