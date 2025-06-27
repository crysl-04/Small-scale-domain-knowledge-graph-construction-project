### 小规模领域知识图谱构建项目

##### 成员：罗熙玥  

> 负责的任务模块，包括命名实体识别（NER）、关系抽取（RE）、知识图谱构建，以及知识图谱增量更新。
##### 成员：何海艳
 > 负责的任务模块，包括知识表示学习、对知识表示学习效果的评估、以及图演化表示方法（Dynamic KGE）
---

##### 项目结构

```
.
├── base/           # 实体识别与关系抽取模块
├── advance/        # 图谱增量更新与表示学习模块
├── result/         # 所有中间输出与结果可视化
├── sports/         # 针对体育领域新闻

```

---

##### 1. base 模块说明（实体识别 & 关系抽取）

| 文件名                       | 功能说明                           |
| ------------------------- | ------------------------------ |
| `2spacy.py`               | 将原始文本转换为 spaCy 支持的数据格式（.spacy） |
| `datasetsen.py`           | 读取并组织英文数据集（如CoNLL-2003）        |
| `entityrec.py`            | 使用 spaCy 预训练模型进行命名实体识别         |
| `evaluate_lg_vs_spacy.py` | 对比多种 NER 模型的性能（如 lg 与自定义模型）    |
| `relation.py`             | 使用 spaCy 的句法分析进行规则关系抽取         |
| `sample.py`               | 抽样生成小规模数据集用于调试与可视化             |
| `krl.py`               | 使用得到的三元组进行知识表示学习并对学习效果进行评估             |

---

##### 2. advance 模块说明（图谱增量更新）

| 文件名                       | 功能说明                 |
| ------------------------- | -------------------- |
| `prepare_base_data.py`    | 准备原始三元组数据用于基础图谱训练    |
| `prepare_new_kg.py`       | 加载并处理新增实体与关系构建增量图谱   |
| `merge_incremental_kg.py` | 实现新旧图谱三元组的合并策略，确保一致性 |
| `train_base.py`           | 使用 TransE 模型训练基础图谱   |
| `train_incremental.py`    | 在基础图谱基础上进行增量训练       |
| `train_transe.py`         | TransE 模型训练总控脚本      |
| `compare.py`              | 比较基础与增量图谱的嵌入变化与性能    |
| `2id.py`, `splittsv.py`   | ID映射工具和TSV格式转换       |
| `utils.py`, `model.py`    | 辅助工具函数与模型类封装         |
| `dataformat.py`           | 格式处理模块：将文本转为KGE支持格式  |
| `dynamic_kge.py`           | 实现动态知识图谱 |

---

##### 3. sports 模块说明（体育新闻信息抽取）

该模块实现一个面向**体育新闻文本的结构化信息抽取系统**，自动生成三元组以服务知识图谱构建。

###### 功能简介

* 从非结构化体育新闻中提取：

  * 球队比分与进球信息
  * 球队战绩与积分排名
  * 球员位置等静态属性
* 支持多抽取器并行执行，结构化输出（实体, 关系, 实体/数值）

###### 文件结构

```
sports/
├── main.py                  # 主流程入口，自动加载抽取器
├── requirements.txt         # 依赖库说明
└── extractors/              # 多个信息抽取器模块
    ├── extractor_base.py            # 抽取器基类接口
    ├── match_score_extractor.py    # 抽取比分与进球信息
    ├── ranking_extractor.py        # 抽取球队排名/战绩
    ├── team_score_extractor.py     # 抽取简洁比分
    └── position_extractor.py       # 抽取球员位置
```

* **模块化抽取器架构**：支持按需添加新抽取维度
* **规则+NLP结合**：利用 SpaCy + 正则表达式提升抽取准确性
* **统一接口规范**：各抽取器统一使用 `extract(news_text) → triples` 接口

###### 抽取输出示例

* `(Team, scored, 2)`
* `(Player, scored_for, Team)`
* `(Player, position, Goalkeeper)`
* `(Team, points, 30)`

---

##### 4. result 文件夹说明

```
result/
├── entities_per_sentence_*.json       # 每句识别的实体列表
├── entity_summary_*.json              # 每个数据子集的统计/归类摘要
├── *_relation_tuples.csv              # 构建出的三元组（实体1, 关系, 实体2）
├── data/*.spacy                       # NER训练所用二进制格式
├── data/*.txt/png                       # 知识表示学习的输出结果以及动态知识图谱的输出结果和可视化图像
├── eval_res/*.txt                     # 不同模型的实体识别评估报告
├── incre/*.tsv                        # KGE模型输入的三元组（基础 & 增量）
├── sportsres/                         # 领域数据处理结果（sports）
└── sports/res/graph/*.png             # 可视化生成的知识图谱结构图
```
