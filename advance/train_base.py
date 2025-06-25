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
        print(message)  # 控制台打印
        self.file.write(message + "\n")  # 写入文件

    def close(self):
        self.file.close()


def generate_negative_sample(triple, n_entities):
    h, r, t = triple
    if random.random() < 0.5:
        h = random.randint(0, n_entities - 1)
    else:
        t = random.randint(0, n_entities - 1)
    return (h, r, t)


def train_transe(train_triples, valid_triples, n_entities, n_relations, logger, embedding_dim=100, epochs=50, batch_size=128):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TransE(n_entities, n_relations, embedding_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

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
            # 这里假设 evaluate_model 函数内部也做了打印
            evaluate_model(model, test_triples, n_entities,
                           device, logger=logger)

    return model


if __name__ == "__main__":
    base_path = "result/6.4/incre"
    log_path = os.path.join(base_path, "res/training_log_spacy.txt")
    logger = Logger(log_path)

    entity2id_path = os.path.join(base_path, "res/base_entity2id.txt")
    relation2id_path = os.path.join(base_path, "res/base_relation2id.txt")
    train_path = os.path.join(base_path, "train_base.tsv")
    valid_path = os.path.join(base_path, "valid_base.tsv")
    test_path = os.path.join(base_path, "test_base.tsv")

    ent2id = load_id_mapping(entity2id_path)
    rel2id = load_id_mapping(relation2id_path)
    n_entities = len(ent2id)
    n_relations = len(rel2id)

    train_triples = load_triples(train_path, ent2id, rel2id)
    valid_triples = load_triples(valid_path, ent2id, rel2id)
    test_triples = load_triples(test_path, ent2id, rel2id)

    logger.write(f"验证集大小: {len(valid_triples)}")
    logger.write(f"训练集大小: {len(train_triples)}")
    logger.write(f"测试集大小: {len(test_triples)}")
    logger.write(f"实体数量: {n_entities}, 关系数量: {n_relations}")

    logger.write("🚀 Starting TransE training...")
    model = train_transe(train_triples, valid_triples, n_entities, n_relations, logger,
                         embedding_dim=100, epochs=50, batch_size=128)

    logger.write("Training complete.\n🧪 Final evaluation on test set:")
    evaluate_model(model, test_triples, n_entities, torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"), max_test=100, logger=logger)

    save_path = os.path.join(
        base_path, "res/trained_transe_model_sports_spacy.pth")
    torch.save({
        'model_state_dict': model.state_dict(),
        'ent2id': ent2id,
        'rel2id': rel2id
    }, save_path)
    logger.write(f"💾 模型已保存到 {save_path}")

    logger.close()
