import torch
import random
import numpy as np

def load_id_mapping(file_path):
    mapping = {}
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue  # 跳过空行

            parts = line.split("\t")
            if len(parts) != 2:
                print(f"Warning: malformed line skipped: {line}")
                continue

            item, idx = parts
            item = item.strip()
            try:
                idx = int(idx.strip())
            except ValueError:
                print(f"Warning: invalid index skipped: {line}")
                continue

            mapping[item] = idx

    return mapping



def load_triples(file_path, ent2id, rel2id):
    triples = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue  # 跳过空行
            try:
                h, r, t = line.split("\t")
                if h in ent2id and r in rel2id and t in ent2id:
                    triples.append((ent2id[h], rel2id[r], ent2id[t]))
                else:
                    print(f"Warning: triple with unknown entity/relation skipped: {h}, {r}, {t}")
            except ValueError:
                print(f"Warning: Malformed line skipped: {line}")
    return triples

def evaluate_model(model, triples, n_entities, device, hits_k=(1, 3, 10), max_test=100, logger=None):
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

            scores = model.score_triplet(h_tensor, r_tensor, t_tensor)
            scores = scores.cpu().numpy()
            rank = (scores < scores[t]).sum() + 1

            mr_total += rank
            mrr_total += 1.0 / rank
            for k in hits_k:
                if rank <= k:
                    hits[k] += 1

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
        msg = [
            f"Evaluation Results on {len(test_samples)} samples:",
            f"Mean Rank (MR): {mr_total / num:.4f}",
            f"Mean Reciprocal Rank (MRR): {mrr_total / num:.4f}",
        ] + [f"Hits@{k}: {hits[k] / num:.4f}" for k in hits_k]

        for line in msg:
            if logger:
                logger.write(line)
            else:
                print(line)
