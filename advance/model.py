import torch
import torch.nn as nn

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
        h_e = self.ent_embeddings(h)
        r_e = self.rel_embeddings(r)
        t_e = self.ent_embeddings(t)
        score = torch.norm(h_e + r_e - t_e, p=1, dim=1)
        return score
