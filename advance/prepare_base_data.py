import os

def prepare_base_kg():
    # 基础医疗领域知识图谱示例（50条）
    triples = [
        ("Cold", "has_symptom", "Cough"),
        ("Cold", "has_symptom", "Runny_Nose"),
        ("Cold", "has_symptom", "Sneezing"),
        ("Cold", "has_drug", "Paracetamol_Compound"),
        ("Paracetamol_Compound", "has_side_effect", "Stomach_Pain"),
        ("Fever", "has_drug", "Ibuprofen"),
        ("Fever", "has_symptom", "Cough"),
        ("Fever", "caused_by", "Virus_Infection"),
        ("Ibuprofen", "has_side_effect", "Stomach_Pain"),
        ("Influenza", "has_symptom", "Fever"),
        ("Influenza", "has_symptom", "Headache"),
        ("Influenza", "has_drug", "Antibiotics"),
        ("Antibiotics", "has_side_effect", "Nausea"),
        ("Allergy", "has_symptom", "Skin_Rash"),
        ("Allergy", "has_drug", "Antihistamine"),
        ("Antihistamine", "has_side_effect", "Dizziness"),
        ("Cold", "has_symptom", "Sore_Throat"),
        ("Fever", "has_symptom", "Fatigue"),
        ("Virus_Infection", "caused_by", "Influenza"),
        ("Skin_Rash", "has_drug", "Traditional_Chinese_Medicine"),
        ("Bronchitis", "has_symptom", "Cough"),
        ("Bronchitis", "has_symptom", "Chest_Pain"),
        ("Bronchitis", "has_drug", "Antibiotics"),
        ("Asthma", "has_symptom", "Shortness_of_Breath"),
        ("Asthma", "has_drug", "Antihistamine"),
        ("Vaccine", "treats", "Virus_Infection"),
        ("Immunity", "caused_by", "Vaccine"),
        ("Diabetes", "has_symptom", "Fatigue"),
        ("Diabetes", "has_symptom", "High_Blood_Pressure"),
        ("Diabetes", "has_drug", "Insulin"),
        ("Hypertension", "has_symptom", "High_Blood_Pressure"),
        ("Heart_Disease", "caused_by", "Hypertension"),
        ("Heart_Disease", "has_symptom", "Chest_Pain"),
        ("Cholesterol", "caused_by", "Obesity"),
        ("Obesity", "caused_by", "Unhealthy_Diet"),
        ("Exercise", "treats", "Obesity"),
        ("Healthy_Diet", "treats", "Obesity"),
        ("Smoking", "caused_by", "Psychological_Stress"),
        ("Smoking", "caused_by", "Addiction"),
        ("Lung_Cancer", "caused_by", "Smoking"),
        ("Lung_Cancer", "has_drug", "Chemotherapy"),
        ("Lung_Cancer", "has_drug", "Radiation_Therapy"),
        ("Depression", "has_symptom", "Psychological_Stress"),
        ("Depression", "has_drug", "Antidepressant"),
        ("Anxiety", "has_symptom", "Psychological_Stress"),
        ("Sleep_Disorder", "has_symptom", "Fatigue"),
        ("Melatonin", "treats", "Sleep_Disorder"),
        ("Pain_Reliever", "has_side_effect", "Dizziness"),
        ("Antiviral_Drug", "treats", "Virus_Infection"),
        ("Antifungal", "treats", "Fungal_Infection"),
        ("Severe_Allergic_Reaction", "has_symptom", "Skin_Rash"),
        ("Severe_Allergic_Reaction", "has_drug", "Antihistamine"),
        ("Severe_Allergic_Reaction", "has_drug", "Epinephrine"),
        ("Epinephrine", "treats", "Severe_Allergic_Reaction"),
        ("Cold", "has_drug", "Traditional_Chinese_Medicine"),
        ("Traditional_Chinese_Medicine", "has_side_effect", "Nausea"),
        ("Virus_Infection", "caused_by", "Influenza"),
        ("Asthma", "has_side_effect", "Dizziness"),
        ("Fever", "has_drug", "Antiviral_Drug"),
        ("Cough", "has_drug", "Pain_Reliever")
    ]
    return triples

def save_kg(file_path, triples):
    with open(file_path, "w", encoding="utf-8") as f:
        for h, r, t in triples:
            f.write(f"{h}\t{r}\t{t}\n")
    print(f"Saved {len(triples)} triples to {file_path}")

def save_id(file_path, items):
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(str(len(items)) + "\n")
        for i, item in enumerate(items):
            f.write(f"{item}\t{i}\n")
    print(f"Saved {len(items)} items to {file_path}")

def extract_entities_relations(triples):
    entities = set()
    relations = set()
    for h, r, t in triples:
        entities.add(h)
        entities.add(t)
        relations.add(r)
    return sorted(list(entities)), sorted(list(relations))

if __name__ == "__main__":
    # 定义data目录路径
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(data_dir, exist_ok=True)

    base_triples = prepare_base_kg()

    base_kg_path = os.path.join(data_dir, "base_kg.txt")
    entity2id_path = os.path.join(data_dir, "entity2id.txt")
    relation2id_path = os.path.join(data_dir, "relation2id.txt")

    # 保存基础三元组
    save_kg(base_kg_path, base_triples)

    # 抽取实体和关系并保存ID文件
    entities, relations = extract_entities_relations(base_triples)
    save_id(entity2id_path, entities)
    save_id(relation2id_path, relations)
