def prepare_new_kg():
    new_triples = [
        ("COVID_19", "has_symptom", "Fever"),
        ("COVID_19", "has_symptom", "Cough"),
        ("COVID_19", "has_symptom", "Shortness_of_Breath"),
        ("COVID_19", "caused_by", "Coronavirus"),
        ("Coronavirus", "treated_by", "COVID_19_Vaccine"),
        ("COVID_19_Vaccine", "treats", "COVID_19"),
        ("COVID_19", "has_drug", "Antiviral_Drug"),
        ("Antiviral_Drug", "has_side_effect", "Nausea"),
        ("COVID_19", "has_drug", "Pain_Reliever"),
        ("COVID_19", "has_drug", "Antibiotics"),
    ]
    return new_triples

def save_kg(file_path, triples):
    with open(file_path, "w", encoding="utf-8") as f:
        for h, r, t in triples:
            f.write(f"{h}\t{r}\t{t}\n")

if __name__ == "__main__":
    import os
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(data_dir, exist_ok=True)
    new_kg_path = os.path.join(data_dir, "new_kg.txt")
    new_triples = prepare_new_kg()
    save_kg(new_kg_path, new_triples)
