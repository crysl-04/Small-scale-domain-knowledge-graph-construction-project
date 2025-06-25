import os
import torch
import torch.optim as optim
import random
from model import TransE
from utils import load_id_mapping, load_triples, evaluate_model


class Logger:
    def __init__(self, filepath):
        self.file = open(filepath, "a", encoding="utf-8")

    def write(self, message):
        print(message)
        self.file.write(message + "\n")

    def close(self):
        self.file.close()


def generate_negative_sample(triple, n_entities):
    h, r, t = triple
    if random.random() < 0.5:
        h = random.randint(0, n_entities - 1)
    else:
        t = random.randint(0, n_entities - 1)
    return (h, r, t)


def train_incremental(
    train_path,
    valid_path,
    test_path,
    entity2id_path,
    relation2id_path,
    old_model_path,
    save_path,
    logger,
    epochs=20,
    batch_size=128,
    embedding_dim=100,
    learning_rate=0.001
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ent2id = load_id_mapping(entity2id_path)
    rel2id = load_id_mapping(relation2id_path)
    train_triples = load_triples(train_path, ent2id, rel2id)
    valid_triples = load_triples(valid_path, ent2id, rel2id)
    test_triples = load_triples(test_path, ent2id, rel2id)

    logger.write(
        f"Loaded {len(train_triples)} training triples, {len(valid_triples)} validation triples, and {len(test_triples)} test triples.")
    logger.write(f"Entities: {len(ent2id)}, Relations: {len(rel2id)}")

    n_entities = len(ent2id)
    n_relations = len(rel2id)

    model = TransE(n_entities, n_relations, embedding_dim).to(device)

    if os.path.exists(old_model_path):
        logger.write("Loading pretrained model...")
        checkpoint = torch.load(old_model_path, map_location=device)

        # 兼容两种保存格式：如果有 'model_state_dict' 字段，优先用它
        if 'model_state_dict' in checkpoint:
            old_state_dict = checkpoint['model_state_dict']
        else:
            old_state_dict = checkpoint

        # 找出旧实体、关系embedding权重的键（一般是 ent_embeddings.weight 和 rel_embeddings.weight）
        old_ent_emb_keys = [
            k for k in old_state_dict.keys() if "ent_embeddings" in k]
        old_rel_emb_keys = [
            k for k in old_state_dict.keys() if "rel_embeddings" in k]

        old_num_entities = None
        old_num_relations = None
        for k in old_ent_emb_keys:
            if "weight" in k:
                old_num_entities = old_state_dict[k].shape[0]
                break
        for k in old_rel_emb_keys:
            if "weight" in k:
                old_num_relations = old_state_dict[k].shape[0]
                break

        logger.write(
            f"ℹ️ Extending from {old_num_entities} to {n_entities} entities.")
        logger.write(
            f"ℹ️ Extending from {old_num_relations} to {n_relations} relations.")

        # 先加载旧embedding参数到新模型对应位置
        with torch.no_grad():
            for k, v in old_state_dict.items():
                if "ent_embeddings.weight" in k:
                    model.ent_embeddings.weight[:old_num_entities].copy_(v)
                elif "rel_embeddings.weight" in k:
                    model.rel_embeddings.weight[:old_num_relations].copy_(v)

        # 加载其他匹配参数
        model_state_dict = model.state_dict()
        for name, param in old_state_dict.items():
            if name in model_state_dict and model_state_dict[name].size() == param.size():
                model_state_dict[name].copy_(param)
    else:
        logger.write("⚠️ No pretrained model found, training from scratch.")

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        random.shuffle(train_triples)

        for i in range(0, len(train_triples), batch_size):
            batch = train_triples[i:i+batch_size]
            pos_batch = torch.tensor(batch, dtype=torch.long).to(device)
            neg_batch = [generate_negative_sample(
                triple, n_entities) for triple in batch]
            neg_batch = torch.tensor(neg_batch, dtype=torch.long).to(device)

            optimizer.zero_grad()
            loss = model(pos_batch, neg_batch)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        logger.write(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss:.4f}")

        if (epoch + 1) % 5 == 0:
            logger.write(f"📊 Validation at epoch {epoch+1}:")
            evaluate_model(model, valid_triples, n_entities,
                           device, logger=logger)

    torch.save({
        'entity_embeddings': model.ent_embeddings.state_dict(),
        'relation_embeddings': model.rel_embeddings.state_dict(),
        'ent2id': ent2id,
        'rel2id': rel2id,
    }, save_path)
    logger.write(
        f"Incremental training completed and model saved as {save_path}")

    logger.write("🧪 Final evaluation on test set:")
    evaluate_model(model, test_triples, n_entities, device, logger=logger)


if __name__ == "__main__":
    log_path = "result/6.4/incre/res/training_incremental_log_spacy.txt"
    logger = Logger(log_path)

    train_incremental(
        train_path="result/6.4/incre/res/merged_train.tsv",
        valid_path="result/6.4/incre/res/merged_valid.tsv",
        test_path="result/6.4/incre/res/merged_test.tsv",
        entity2id_path="result/6.4/incre/res/merged_entity2id.txt",
        relation2id_path="result/6.4/incre/res/merged_relation2id.txt",
        old_model_path="result/6.4/incre/res/trained_transe_model_sports_spacy.pth",
        save_path="result/6.4/incre/res/updated_transe_model_spacy.pth",
        logger=logger,
        epochs=50,
        batch_size=128,
        embedding_dim=100,
        learning_rate=0.0005
    )

    logger.close()
