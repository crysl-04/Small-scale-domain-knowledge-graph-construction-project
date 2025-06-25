def load_icews14_data(file_path):
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for idx, line in enumerate(f, 1):
            parts = line.strip().split('\t')
            if len(parts) < 4:
                print(f"⚠️ 第{idx}行不足4列，已跳过：{parts}")
                continue
            # 只取前4列，忽略后面多余的
            h, r, t, ts = parts[:4]
            data.append({'head': h, 'relation': r, 'tail': t, 'timestamp': ts})
    return data

train_data = load_icews14_data('../result/incre/train_base_time.tsv')
test_data = load_icews14_data('../result/incre/test_base_time.tsv')
print(train_data[0])
print(test_data[0])

import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd

#RE-NET dynamic kge

# 转DataFrame，方便排序
df = pd.DataFrame(train_data)
df = df.sort_values('timestamp').reset_index(drop=True)

# 只用部分数据做示范，实际训练用全部
df = df.iloc[:1000]

# 构造实体和关系字典映射
entities = pd.Index(pd.concat([df['head'], df['tail']]).unique())
entity2id = {ent: i for i, ent in enumerate(entities)}

relations = pd.Index(df['relation'].unique())
relation2id = {rel: i for i, rel in enumerate(relations)}

# 数字化事件
df['h_id'] = df['head'].map(entity2id)
df['t_id'] = df['tail'].map(entity2id)
df['r_id'] = df['relation'].map(relation2id)


#模型定义
class RENET(nn.Module):
    def __init__(self, num_entities, num_relations, embedding_dim=100, hidden_dim=100):
        super(RENET, self).__init__()
        self.embedding_dim = embedding_dim
        self.num_entities = num_entities
        self.num_relations = num_relations
        
        # 实体初始嵌入
        self.entity_embedding = nn.Embedding(num_entities, embedding_dim)
        # 关系嵌入
        self.relation_embedding = nn.Embedding(num_relations, embedding_dim)
        
        # RNN更新实体状态
        self.rnn = nn.GRU(input_size=embedding_dim*2, hidden_size=hidden_dim, batch_first=True)
        
        # 预测头尾实体之间关系得分的线性层
        self.scoring = nn.Linear(hidden_dim, 1)
        
    def forward(self, h_ids, r_ids, t_ids, histories):
        """
        h_ids, r_ids, t_ids: 当前事件的batch索引
        histories: 包含每个实体过去事件的嵌入序列，长度batch_size x seq_len x embedding_dim*2
        """
        # 取当前头实体、关系和尾实体嵌入
        h_emb = self.entity_embedding(h_ids)    # (batch, emb_dim)
        r_emb = self.relation_embedding(r_ids) # (batch, emb_dim)
        t_emb = self.entity_embedding(t_ids)    # (batch, emb_dim)
        
        # 组合输入到RNN：历史 + 当前事件（这里简化用当前h_emb和r_emb拼接）
        # histories形状: batch x seq_len x (emb_dim*2)
        rnn_input = histories
        
        # RNN更新实体状态
        out, hidden = self.rnn(rnn_input)
        
        # 取最后隐藏层作为实体当前状态表示
        entity_state = out[:, -1, :]   # (batch, hidden_dim)
        
        # 计算预测得分（简单线性层）
        score = self.scoring(entity_state)  # (batch, 1)
        return score.view(-1)



    
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = RENET(num_entities=len(entity2id), num_relations=len(relation2id))
model.to(device)

optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.BCEWithLogitsLoss()

# 构造训练batch，这里为示范只用单条事件
for epoch in range(10):
    total_loss = 0
    for idx, row in df.iterrows():
        h_id = torch.tensor([row['h_id']], dtype=torch.long).to(device)
        r_id = torch.tensor([row['r_id']], dtype=torch.long).to(device)
        t_id = torch.tensor([row['t_id']], dtype=torch.long).to(device)
        
        # 模拟实体历史事件嵌入序列 (batch_size=1, seq_len=1, emb_dim*2)
        # 实际中你需要构建每个实体过去事件的真实序列
        history_emb = torch.cat([model.entity_embedding(h_id), model.relation_embedding(r_id)], dim=1).unsqueeze(1).to(device)
        
        optimizer.zero_grad()
        output = model(h_id, r_id, t_id, history_emb)
        
        # 这里示例以标签1训练所有正样本
        label = torch.tensor([1.0], dtype=torch.float32).to(device)
        loss = criterion(output, label)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    print(f"Epoch {epoch} Loss: {total_loss/len(df):.4f}")
df_test = pd.DataFrame(test_data)
df_test = df_test.sort_values('timestamp').reset_index(drop=True)

def evaluate(model, df_test, entity2id, relation2id, device='cpu', top_k=[1, 10]):
    model.eval()
    hits_at_k = {k: 0 for k in top_k}
    mrr_total = 0
    total = 0
    
    # 映射ID
    df_test = df_test.copy()
    df_test['h_id'] = df_test['head'].map(entity2id)
    df_test['t_id'] = df_test['tail'].map(entity2id)
    df_test['r_id'] = df_test['relation'].map(relation2id)

    # 删除包含未知实体或关系的行
    before = len(df_test)
    df_test = df_test.dropna(subset=['h_id', 't_id', 'r_id'])
    after = len(df_test)
    if before > after:
        print(f"⚠️ 跳过了 {before - after} 个包含未知实体或关系的测试样本")

    # 转为整数类型
    df_test['h_id'] = df_test['h_id'].astype(int)
    df_test['t_id'] = df_test['t_id'].astype(int)
    df_test['r_id'] = df_test['r_id'].astype(int)
    print(f"评估前样本数: {len(df_test)}")
    with torch.no_grad():
        for idx, row in df_test.iterrows():
            if idx == 0:
                print(row)
            h_id = torch.tensor([row['h_id']], dtype=torch.long).to(device)
            r_id = torch.tensor([row['r_id']], dtype=torch.long).to(device)
            true_tail = row['t_id']

            # 构造简化版历史表示（如不需要历史可忽略）
            history_emb = torch.cat([model.entity_embedding(h_id), model.relation_embedding(r_id)], dim=1).unsqueeze(1)

            all_tail_ids = torch.arange(len(entity2id)).to(device)
            batch_size = all_tail_ids.shape[0]

            h_ids = h_id.repeat(batch_size)
            r_ids = r_id.repeat(batch_size)
            t_ids = all_tail_ids

            # 扩展 history 表达
            history_batch = history_emb.repeat(batch_size, 1, 1)

            # 打分
            scores = model(h_ids, r_ids, t_ids, history_batch)

            # 获取排序后的实体索引
            _, ranked_indices = torch.sort(scores, descending=True)
            ranked_entities = all_tail_ids[ranked_indices]

            # 找出 true_tail 的排名（注意：+1 因为排名从1开始）
            rank = (ranked_entities == true_tail).nonzero(as_tuple=True)[0].item() + 1

            mrr_total += 1.0 / rank
            total += 1
            for k in top_k:
                if rank <= k:
                    hits_at_k[k] += 1

    # 统计评估指标
    mrr = mrr_total / total if total > 0 else 0.0
    hits = {f'Hits@{k}': hits_at_k[k] / total for k in top_k}

    print(f"✅ Evaluated {total} triples")
    print(f"MRR: {mrr:.4f}")
    for k in top_k:
        print(f"Hits@{k}: {hits[f'Hits@{k}']:.4f}")
    
    return mrr, hits
evaluate(model, df_test.head(1000), entity2id, relation2id, device=device, top_k=[1, 10])


from collections import defaultdict
import numpy as np

# 保存实体在每个时间戳的嵌入向量（以head为主）
entity_embeddings_over_time = defaultdict(list)
timestamps = []

with torch.no_grad():
    for idx, row in df.iterrows():
        h_id = torch.tensor([row['h_id']], dtype=torch.long).to(device)
        r_id = torch.tensor([row['r_id']], dtype=torch.long).to(device)

        # 构造历史（此处简单模拟，真实历史可扩展）
        history_emb = torch.cat([
            model.entity_embedding(h_id),
            model.relation_embedding(r_id)
        ], dim=1).unsqueeze(1)

        # 获取当前嵌入状态（用于轨迹）
        output, hidden = model.rnn(history_emb)
        current_embedding = output[:, -1, :].squeeze(0).cpu().numpy()

        ts = row['timestamp']
        timestamps.append(ts)
        entity_embeddings_over_time[row['head']].append((ts, current_embedding))

import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# 选择某个实体，比如 'United States'，你也可以改为其他实体名
print("已有的实体名称：", list(entity_embeddings_over_time.keys())[:10])
target_entity = 'former player'
trajectory = entity_embeddings_over_time[target_entity]

# 按时间排序
trajectory.sort(key=lambda x: x[0])
times, vectors = zip(*trajectory)

# PCA降维至2D
pca = PCA(n_components=2)
coords_2d = pca.fit_transform(np.stack(vectors))

# 可视化轨迹
plt.figure(figsize=(8, 6))
plt.plot(coords_2d[:, 0], coords_2d[:, 1], marker='o', linestyle='-', color='blue')

# 标注时间点（可选）
for i, ts in enumerate(times):
    if i % max(1, len(times) // 10) == 0:  # 控制标注密度
        plt.text(coords_2d[i, 0], coords_2d[i, 1], ts, fontsize=8)

plt.title(f"Evolution Trajectory of Entity: {target_entity}")
plt.xlabel('PCA Dimension 1')
plt.ylabel('PCA Dimension 2')
plt.grid(True)
plt.tight_layout()
plt.show()

def get_entity_relations_and_timestamps(entity, entity2id, relation2id, df):
    entity_id = entity2id.get(entity)
    if entity_id is None:
        return []
    # 筛选头实体是entity的所有记录
    subset = df[df['h_id'] == entity_id]
    
    # 建立id到关系名的映射
    id2relation = {v: k for k, v in relation2id.items()}
    
    # 提取关系名和时间戳，转换成列表的形式 [(relation, timestamp), ...]
    result = []
    for _, row in subset.iterrows():
        rid = row['r_id']
        rel_name = id2relation.get(rid, None)
        if rel_name is not None:
            ts = row['timestamp']
            result.append((rel_name, ts))
    return result

relations_and_timestamps = get_entity_relations_and_timestamps('former player', entity2id, relation2id, df)
for rel, ts in relations_and_timestamps:
    print(f"关系: {rel}，时间戳: {ts}")


df['timestamp'] = pd.to_numeric(df['timestamp'], errors='coerce')
def predict_future_tails(model, entity, relation, current_time, entity2id, relation2id, top_k=5):
    model.eval()
    h_id = torch.tensor([entity2id[entity]], dtype=torch.long).to(device)
    r_id = torch.tensor([relation2id[relation]], dtype=torch.long).to(device)

    # 获取历史记录
    history_rows = df[(df['h_id'] == entity2id[entity]) & (df['timestamp'] < current_time)]
    if len(history_rows) == 0:
        print("No history for this entity before given time.")
        return []

    h_hist_ids = torch.tensor(history_rows['h_id'].values, dtype=torch.long).to(device)
    r_hist_ids = torch.tensor(history_rows['r_id'].values, dtype=torch.long).to(device)
    hist_emb = torch.cat([
        model.entity_embedding(h_hist_ids),
        model.relation_embedding(r_hist_ids)
    ], dim=1).unsqueeze(0)

    time_deltas = current_time - history_rows['timestamp'].values
    time_deltas = torch.tensor(time_deltas, dtype=torch.float32).unsqueeze(0).unsqueeze(-1).to(device)

    all_tail_ids = torch.arange(len(entity2id)).to(device)
    batch_size = all_tail_ids.shape[0]

    h_ids = h_id.repeat(batch_size)
    r_ids = r_id.repeat(batch_size)
    t_ids = all_tail_ids

    hist_batch = hist_emb.repeat(batch_size, 1, 1)
    time_batch = time_deltas.repeat(batch_size, 1, 1)

    with torch.no_grad():
        scores = model(h_ids, r_ids, t_ids, hist_batch)

    top_scores, top_indices = torch.topk(scores, top_k)
    predicted_tails = [list(entity2id.keys())[idx] for idx in top_indices.cpu().numpy()]
    return predicted_tails

# 示例调用
predicted = predict_future_tails(model, entity='former player', relation='coach', current_time=6, entity2id=entity2id, relation2id=relation2id)
print("预测的尾实体：", predicted)
