import torch
from model import TransE
from utils import load_id_mapping, load_triples, evaluate_model

def load_model(model_path, entity2id_path, relation2id_path, embedding_dim=100):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    ent2id = load_id_mapping(entity2id_path)
    rel2id = load_id_mapping(relation2id_path)
    n_entities = len(ent2id)
    n_relations = len(rel2id)

    model = TransE(n_entities, n_relations, embedding_dim).to(device)
    
    checkpoint = torch.load(model_path)
    model.ent_embeddings.load_state_dict(checkpoint['entity_embeddings'])
    model.rel_embeddings.load_state_dict(checkpoint['relation_embeddings'])

    return model, ent2id, rel2id, device

def run_evaluation(model, triples_path, ent2id, rel2id, device):
    triples = load_triples(triples_path, ent2id, rel2id)
    evaluate_model(model, triples, len(ent2id), device)

if __name__ == "__main__":
    # 基础模型配置（如：sports）
    base_model_path = "result/sampletxt2/trained_transe_model_sports_test.pth"
    base_entity2id = "result/sampletxt2/sports_entity2id.txt"
    base_relation2id = "result/sampletxt2/sports_relation2id.txt"
    base_test_path = "result/sampletxt2/sports_test.txt"

    # 增量模型配置（如：sports + music）
    inc_model_path = "data/updated_transe_model.pth"
    inc_entity2id = "result/sampletxt2/merged_entity2id.txt"
    inc_relation2id = "result/sampletxt2/merged_relation2id.txt"
    inc_test_path_old = "result/sampletxt2/sports_test.txt"
    inc_test_path_new = "result/sampletxt2/music_test.txt"
    inc_test_path_all = "result/sampletxt2/merged_test.txt"

    print("🎯 Evaluating Base Model (sports)...")
    base_model, base_ent2id, base_rel2id, device = load_model(base_model_path, base_entity2id, base_relation2id)
    run_evaluation(base_model, base_test_path, base_ent2id, base_rel2id, device)

    print("\n🎯 Evaluating Incremental Model (sports + music)...")
    inc_model, inc_ent2id, inc_rel2id, device = load_model(inc_model_path, inc_entity2id, inc_relation2id)
    
    print("\n➡️ Old domain (sports test):")
    run_evaluation(inc_model, inc_test_path_old, inc_ent2id, inc_rel2id, device)

    print("\n➡️ New domain (music test):")
    run_evaluation(inc_model, inc_test_path_new, inc_ent2id, inc_rel2id, device)

    print("\n➡️ Combined test set:")
    run_evaluation(inc_model, inc_test_path_all, inc_ent2id, inc_rel2id, device)
