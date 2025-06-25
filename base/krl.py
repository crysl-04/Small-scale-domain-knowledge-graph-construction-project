import os
from pykeen.pipeline import pipeline
from pykeen.triples import TriplesFactory

# 路径（确保你提取三元组后的文件路径正确）
train_path = "../result/incre/train_base.tsv"
valid_path = "../result/incre/valid_base.tsv"
test_path  = "../result/incre/test_base.tsv"




# 创建 TriplesFactory（读取 TSV 文件）
training = TriplesFactory.from_path(train_path)
validation = TriplesFactory.from_path(valid_path)
testing = TriplesFactory.from_path(test_path)

# 保存训练结果的目录
save_dir = '../output/custom_DistMult_from_tsv'
os.makedirs(save_dir, exist_ok=True)

print(f"训练集三元组数: {len(training.triples)}")
print(f"实体数: {len(training.entity_to_id)}")
print(f"关系数: {len(training.relation_to_id)}")

# 训练模型（以 DistMult 为例）
result = pipeline(
    training=training,
    validation=validation,
    testing=testing,
    model='DistMult',
    training_kwargs={"num_epochs": 500},  # 增加轮数
    model_kwargs={"embedding_dim": 200},  # 增加维度
    evaluation_kwargs={"batch_size": 32},
    random_seed=42,
)

# 绘图查看训练损失
result.plot_losses()

# 保存模型和结果
result.save_to_directory(save_dir)

print(result.get_metric('hits_at_10'))    # 打印 Hits@10 指标
print(result.get_metric('mean_reciprocal_rank'))  # MRR 指标
print(result.get_metric('mean_rank'))  # MR 指标

print(result.metric_results)



#评估
#链接预测

from pykeen.evaluation import RankBasedEvaluator
from pykeen.models import TransE
from pykeen.sampling import NegativeSampler

# 加载模型和数据集
model=result.model

# 创建评估器
evaluator = RankBasedEvaluator()

# 运行评估
metrics = evaluator.evaluate(
    model=model,
    mapped_triples=testing.mapped_triples,
    additional_filter_triples=[
        training.mapped_triples,
        validation.mapped_triples
    ],
    batch_size=256,
   
)
print(metrics.to_flat_dict())

print(f"Hits@1: {metrics.get_metric('hits_at_1')}")
print(f"Hits@10: {metrics.get_metric('hits_at_10')}")
print(f"Mean Rank: {metrics.get_metric('mean_rank')}")
print(f"MRR: {metrics.get_metric('mean_reciprocal_rank')}")
entity_embeddings = model.entity_representations[0](indices=None)
print(entity_embeddings.shape)

#三元组分类
import numpy as np
from pykeen.sampling import BasicNegativeSampler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.metrics import precision_recall_curve
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
import torch

negative_sampler = BasicNegativeSampler(
    mapped_triples=testing.mapped_triples,
    num_negs_per_pos=1, 
    filtered=True     
)

# 生成负样本
mapped_triples = testing.mapped_triples
negative_triples,_ = negative_sampler.sample(mapped_triples)
positive_triples = mapped_triples

negative_triples = negative_triples.reshape(-1, 3)

# 合并并标记数据
X = np.vstack([positive_triples, negative_triples])
y = np.array([1]*len(positive_triples) + [0]*len(negative_triples))
print("标签分布：", np.unique(y, return_counts=True))

# 划分训练测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# 获取实体和关系的嵌入表示
def get_embeddings(triples, model):
    device = next(model.parameters()).device
    h = torch.as_tensor(triples[:, 0], dtype=torch.long, device=device)
    r = torch.as_tensor(triples[:, 1], dtype=torch.long, device=device)
    t = torch.as_tensor(triples[:, 2], dtype=torch.long, device=device)
    # ComplEx 返回复数，需分离实部和虚部
    def to_real(x):
        if np.iscomplexobj(x):
            return np.concatenate([x.real, x.imag], axis=1)
        return x
    h_embs = to_real(model.entity_representations[0](h).detach().cpu().numpy())
    r_embs = to_real(model.relation_representations[0](r).detach().cpu().numpy())
    t_embs = to_real(model.entity_representations[0](t).detach().cpu().numpy())
    return np.concatenate([h_embs, r_embs, t_embs], axis=1)

# 获取训练集和测试集的特征
X_train_emb = get_embeddings(X_train, result.model)
X_test_emb = get_embeddings(X_test, result.model)

# 训练分类器
clf = LogisticRegression()
clf.fit(X_train_emb, y_train)

# 评估
accuracy = clf.score(X_test_emb, y_test)
print(f"Classification Accuracy: {accuracy:.4f}")



X_train_tensor = torch.as_tensor(X_train, dtype=torch.long, device=next(result.model.parameters()).device)
X_test_tensor = torch.as_tensor(X_test, dtype=torch.long, device=next(result.model.parameters()).device)

# 获取三元组得分
train_scores = result.model.score_hrt(X_train_tensor).detach().cpu().numpy()
test_scores = result.model.score_hrt(X_test_tensor).detach().cpu().numpy()

# 将得分转换为概率(使用sigmoid)
train_probs = 1 / (1 + np.exp(-train_scores))
test_probs = 1 / (1 + np.exp(-test_scores))

# 计算AUC
auc = roc_auc_score(y_test, test_probs)
print(f"AUC Score: {auc:.4f}")

# 使用最佳阈值计算准确率
precision, recall, thresholds = precision_recall_curve(y_train, train_probs)
f1_scores = 2 * (precision * recall) / (precision + recall + 1e-9)
best_threshold = thresholds[np.argmax(f1_scores)]

test_preds = (test_probs > best_threshold).astype(int)
accuracy = accuracy_score(y_test, test_preds)
print(f"Accuracy with optimal threshold: {accuracy:.4f}")

#实体补全
from pykeen.evaluation import RankBasedEvaluator

evaluator = RankBasedEvaluator()


print(training.mapped_triples.shape)
print(testing.mapped_triples.shape)
print(validation.mapped_triples.shape)
# 头实体补全
head_results = evaluator.evaluate(
    model=result.model,
    mapped_triples=testing.mapped_triples,
   additional_filter_triples=[
   testing.mapped_triples,
   validation.mapped_triples
   ],
    batch_size=256,
    slice_size=10000, 
    targets=["head"]  # 指定补全头实体
)

print("Head Entity Prediction Results:")
print(f"Hits@10: {head_results.get_metric('hits_at_10')}")

# 尾实体补全
tail_results = evaluator.evaluate(
    model=result.model,
    mapped_triples=testing.mapped_triples,
    additional_filter_triples=[
        training.mapped_triples,
        validation.mapped_triples
    ],
    batch_size=256,
    targets=["tail"],  # 指定补全尾实体
)

print("Tail Entity Prediction Results:")
print(f"Hits@10: {tail_results.get_metric('hits_at_10')}")

#头尾都进行补全
all_results= evaluator.evaluate(
    model=result.model,
    mapped_triples=testing.mapped_triples,
    additional_filter_triples=[
        training.mapped_triples,
        validation.mapped_triples
    ],
    batch_size=256,
    targets=["head","tail"],  # 指定补全头和尾
)
print("Head and Tail Entity Prediction Results:")
print(f"Hits@10: {all_results.get_metric('hits_at_10')}")
