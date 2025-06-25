import os
import random
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

def load_id_mapping(file_path):
    mapping = {}
    with open(file_path, "r", encoding="utf-8") as f:
        next(f)
        for line in f:
            item, idx = line.strip().split("\t")
            mapping[item] = int(idx)
    return mapping

def load_triples(file_path, ent2id, rel2id):
    triples = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            h, r, t = line.strip().split("\t")
            if h in ent2id and r in rel2id and t in ent2id:
                triples.append((ent2id[h], rel2id[r], ent2id[t]))
            else:
                print(f"Warning: triple with unknown entity/relation skipped: {h}, {r}, {t}")
    return triples

class TransE(nn.Module):
    def __init__(self, n_entities, n_relations, embedding_dim=100, margin=1.0):
        super(TransE, self).__init__()
        self.margin = margin
        self.embedding_dim = embedding_dim
        self.ent_embeddings = nn.Embedding(n_entities, embedding_dim)
        self.rel_embeddings = nn.Embedding(n_relations, embedding_dim)

        nn.init.xavier_uniform_(self.ent_embeddings.weight.data)
        nn.init.xavier_uniform_(self.rel_embeddings.weight.data)

    def forward(self, pos_triplets, neg_triplets):
        pos_h = self.ent_embeddings(pos_triplets[:,0])
        pos_r = self.rel_embeddings(pos_triplets[:,1])
        pos_t = self.ent_embeddings(pos_triplets[:,2])
        neg_h = self.ent_embeddings(neg_triplets[:,0])
        neg_r = self.rel_embeddings(neg_triplets[:,1])
        neg_t = self.ent_embeddings(neg_triplets[:,2])

        pos_score = torch.norm(pos_h + pos_r - pos_t, p=1, dim=1)
        neg_score = torch.norm(neg_h + neg_r - neg_t, p=1, dim=1)

        loss = torch.relu(self.margin + pos_score - neg_score).mean()
        return loss

    def score_triplet(self, h, r, t):
        # 计算三元组距离分数（越小越好）
        h_e = self.ent_embeddings(h)
        r_e = self.rel_embeddings(r)
        t_e = self.ent_embeddings(t)
        score = torch.norm(h_e + r_e - t_e, p=1, dim=1)
        return score

def generate_negative_sample(triple, n_entities):
    h, r, t = triple
    corrupt_head = random.random() < 0.5
    if corrupt_head:
        h = random.randint(0, n_entities - 1)
    else:
        t = random.randint(0, n_entities - 1)
    return (h, r, t)

def evaluate_model(model, triples, n_entities, device, hits_k=(1,3,10), max_test=100):
    """
    评估模型链接预测指标：MR, MRR, Hits@K
    只用部分数据（max_test）做评估，避免太慢
    """
    model.eval()
    with torch.no_grad():
        mrr_total = 0
        mr_total = 0
        hits = {k: 0 for k in hits_k}
        test_samples = triples if len(triples) < max_test else random.sample(triples, max_test)

        for h, r, t in test_samples:
            h_tensor = torch.tensor([h]*n_entities, dtype=torch.long).to(device)
            r_tensor = torch.tensor([r]*n_entities, dtype=torch.long).to(device)
            t_tensor = torch.tensor(range(n_entities), dtype=torch.long).to(device)

            # 计算替换尾实体的得分
            scores = model.score_triplet(h_tensor, r_tensor, t_tensor)  # (n_entities,)
            scores = scores.cpu().numpy()
            # 排名越低越好，score越小排名越靠前
            rank = (scores < scores[t]).sum() + 1  # 真实三元组的排名

            mr_total += rank
            mrr_total += 1.0 / rank
            for k in hits_k:
                if rank <= k:
                    hits[k] += 1

            # 同理，替换头实体的得分
            h_tensor = torch.tensor(range(n_entities), dtype=torch.long).to(device)
            t_tensor = torch.tensor([t]*n_entities, dtype=torch.long).to(device)

            scores = model.score_triplet(h_tensor, r_tensor, t_tensor)
            scores = scores.cpu().numpy()
            rank = (scores < scores[h]).sum() + 1
            mr_total += rank
            mrr_total += 1.0 / rank
            for k in hits_k:
                if rank <= k:
                    hits[k] += 1

        num = 2 * len(test_samples)
        print(f"Evaluation Results on {len(test_samples)} samples:")
        print(f"Mean Rank (MR): {mr_total / num:.4f}")
        print(f"Mean Reciprocal Rank (MRR): {mrr_total / num:.4f}")
        for k in hits_k:
            print(f"Hits@{k}: {hits[k] / num:.4f}")

def train_transe(base_kg_path, entity2id_path, relation2id_path, epochs=100, batch_size=128, embedding_dim=100):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ent2id = load_id_mapping(entity2id_path)
    rel2id = load_id_mapping(relation2id_path)
    triples = load_triples(base_kg_path, ent2id, rel2id)

    n_entities = len(ent2id)
    n_relations = len(rel2id)

    model = TransE(n_entities, n_relations, embedding_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        random.shuffle(triples)
        for i in range(0, len(triples), batch_size):
            batch = triples[i:i+batch_size]
            pos_batch = torch.tensor(batch, dtype=torch.long).to(device)
            neg_batch = []
            for triple in batch:
                neg_batch.append(generate_negative_sample(triple, n_entities))
            neg_batch = torch.tensor(neg_batch, dtype=torch.long).to(device)

            optimizer.zero_grad()
            loss = model(pos_batch, neg_batch)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss:.4f}")

        # 每5个epoch评估一次
        if (epoch + 1) % 5 == 0:
            evaluate_model(model, triples, n_entities, device)

    # 保存embedding和映射
    save_path = "result/sampletxt2/trained_transe_model_sports_test.pth"
    torch.save({
        'entity_embeddings': model.ent_embeddings.state_dict(),
        'relation_embeddings': model.rel_embeddings.state_dict(),
        'ent2id': ent2id,
        'rel2id': rel2id,
    }, save_path)
    print(f"Training completed and model saved as {save_path}")

if __name__ == "__main__":
    base_kg_path="result/sampletxt2/sports_test_triples.tsv"
    entity2id_path="result/sampletxt2/base_entity2id.txt"
    relation2id_path="result/sampletxt2/base_relation2id.txt"

    train_transe(base_kg_path, entity2id_path, relation2id_path, epochs=50, batch_size=64, embedding_dim=100)
