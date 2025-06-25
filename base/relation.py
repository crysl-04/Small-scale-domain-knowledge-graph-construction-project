import spacy
import json
from collections import defaultdict
import pandas as pd

# --- 你的 get_complete_entity 函数 ---


def get_complete_entity(token):
    if token.pos_ not in ("NOUN", "PROPN"):
        return token.text
    if token.dep_ == "appos":
        token = token.head
    modifiers = [child for child in token.children if child.dep_ in (
        "compound", "amod")]
    core_tokens = modifiers + [token]
    core_tokens = sorted(core_tokens, key=lambda t: t.i)
    phrase = " ".join(t.text for t in core_tokens)
    if len(phrase.split()) > 10 or any(phrase.lower().startswith(w) for w in ("that ", "which ", "what ", "if ")):
        return token.text
    return phrase


# --- 关系抽取模板函数 ---
def extract_T1(doc):
    triples = []
    for token in doc:
        if token.pos_ == "VERB":
            subj = [child for child in token.children if child.dep_ == "nsubj"]
            obj = [child for child in token.children if child.dep_ == "dobj"]
            is_negated = any(child.dep_ == "neg" for child in token.children)
            relation = "not " + token.lemma_ if is_negated else token.lemma_
            for s in subj:
                for o in obj:
                    triples.append((get_complete_entity(
                        s), relation, get_complete_entity(o)))
    return triples


def extract_T2(doc):
    triples = []
    for token in doc:
        if token.pos_ == "AUX" or token.lemma_ == "be":
            is_negated = any(child.dep_ == "neg" for child in token.children)
            relation = "not " + token.lemma_ if is_negated else token.lemma_
            subj = [child for child in token.children if child.dep_ == "nsubj"]
            comp = [child for child in token.children if child.dep_ in (
                "attr", "oprd")]
            for s in subj:
                for c in comp:
                    triples.append((get_complete_entity(
                        s), relation, get_complete_entity(c)))
    return triples


def extract_T3(doc):
    triples = []
    for token in doc:
        if token.pos_ == "VERB":
            is_negated = any(child.dep_ == "neg" for child in token.children)
            subjects = [
                child for child in token.children if child.dep_ == "nsubj"]
            for prep in [child for child in token.children if child.dep_ == "prep"]:
                pobj = [child for child in prep.children if child.dep_ == "pobj"]
                for subj in subjects:
                    for obj in pobj:
                        relation = ("not " if is_negated else "") + \
                            token.lemma_ + " " + prep.text
                        triples.append((get_complete_entity(
                            subj), relation, get_complete_entity(obj)))
    return triples


def extract_T4(doc):
    triples = []
    for token in doc:
        if token.tag_ in ("VBN", "VBD"):
            is_negated = any(child.dep_ == "neg" for child in token.children)
            relation = "not " + token.lemma_ if is_negated else token.lemma_
            subj = [child for child in token.children if child.dep_ == "nsubjpass"]
            agent = [child for child in token.children if child.dep_ == "agent"]
            for a in agent:
                pobj = [c for c in a.children if c.dep_ == "pobj"]
                for s in subj:
                    for o in pobj:
                        triples.append((get_complete_entity(
                            o), relation, get_complete_entity(s)))
    return triples


def extract_T6(doc):
    triples = []
    for token in doc:
        if token.pos_ == "VERB":
            is_negated = any(child.dep_ == "neg" for child in token.children)
            relation = "not " + token.lemma_ if is_negated else token.lemma_
            subj = [child for child in token.children if child.dep_ == "nsubj"]
            dobj = [child for child in token.children if child.dep_ == "dobj"]
            for d in dobj:
                conj = [c for c in d.children if c.dep_ == "conj"]
                all_objs = [d] + conj
                for s in subj:
                    for o in all_objs:
                        triples.append((get_complete_entity(
                            s), relation, get_complete_entity(o)))
    return triples


def extract_T7(doc):
    triples = []
    for token in doc:
        if token.pos_ == "VERB":
            is_negated = any(child.dep_ == "neg" for child in token.children)
            relation = "not " + token.lemma_ if is_negated else token.lemma_
            subj = [child for child in token.children if child.dep_ == "nsubj"]
            for s in subj:
                conjs = [c for c in s.children if c.dep_ == "conj"]
                all_subj = [s] + conjs
                obj = [child for child in token.children if child.dep_ == "dobj"]
                for ss in all_subj:
                    for o in obj:
                        triples.append((get_complete_entity(
                            ss), relation, get_complete_entity(o)))
    return triples


def extract_T9(doc):
    triples = []
    for token in doc:
        if token.dep_ in ("prep", "dative"):
            for pobj in [child for child in token.children if child.dep_ == "pobj"]:
                for relcl in [child for child in pobj.children if child.dep_ == "relcl"]:
                    is_negated = any(
                        child.dep_ == "neg" for child in relcl.children)
                    relation = "not " + relcl.lemma_ if is_negated else relcl.lemma_
                    subj = [child for child in relcl.children if child.dep_ in (
                        "nsubj", "nsubjpass")]
                    obj = [child for child in relcl.children if child.dep_ in (
                        "dobj", "attr", "pobj")]
                    for s in subj:
                        for o in obj:
                            if s.text.lower() in ("who", "that", "which"):
                                triples.append((pobj.text, relation, o.text))
                            else:
                                triples.append((s.text, relation, o.text))
    return triples


def extract_T10_recover_from_noun_root(doc):
    triples = []
    for token in doc:
        if token.dep_ == "ROOT" and token.pos_ == "NOUN":
            verb_like = [
                child for child in token.children if child.dep_ == "compound"]
            subjects = []
            for subj in [child for child in token.children if child.dep_ in ("nmod", "nsubj")]:
                subjects.append(subj)
                subjects.extend(
                    [conj for conj in subj.children if conj.dep_ == "conj"])
            objects = [token] + \
                [child for child in token.children if child.dep_ == "conj"]
            for pred in verb_like:
                for subj in subjects:
                    for obj in objects:
                        if subj.text == obj.text:
                            continue
                        triples.append((subj.text, pred.lemma_, obj.text))
    return triples


def extract_E5(doc):
    triples = []
    for token in doc:
        if token.dep_ == "xcomp" and token.head.pos_ == "VERB":
            subject_tokens = [t for t in doc if t.i <
                              token.i and t.head == token.head]
            subject_text = " ".join([t.text for t in subject_tokens])
            obj = find_obj_text(token)
            if subject_text and obj:
                triples.append((subject_text, token.lemma_, obj))
    return triples


def find_obj_text(verb_token):
    for child in verb_token.children:
        if child.dep_ in ("dobj", "obj"):
            return child.text
    return ""


def extract_T13(doc):
    triples = []
    for token in doc:
        if token.dep_ == "ROOT":
            is_negated = any(child.dep_ == "neg" for child in token.children)
            relation = "not " + token.lemma_ if is_negated else token.lemma_
            subj_clause = [
                child for child in token.children if child.dep_ == "csubj"]
            obj = [child for child in token.children if child.dep_ in (
                "attr", "dobj")]
            for c in subj_clause:
                subj_text = " ".join([t.text for t in c.subtree])
                for o in obj:
                    triples.append(
                        (subj_text, relation, get_complete_entity(o)))
    return triples


def extract_T14(doc):
    triples = []
    for token in doc:
        if token.lemma_ == "be" and any(child.lower_ == "there" and child.dep_ == "expl" for child in token.children):
            is_negated = any(child.dep_ == "neg" for child in token.children)
            relation_base = "not exist" if is_negated else "exist"
            subj = next((child for child in token.children if child.dep_ in (
                "attr", "nsubj") and child.lower_ != "there"), None)
            if subj:
                relation = relation_base
                location = ""
                for prep in subj.children:
                    if prep.dep_ == "prep":
                        pobj = next(
                            (c for c in prep.children if c.dep_ == "pobj"), None)
                        if pobj:
                            relation = f"{relation_base} in {prep.text} {pobj.text}"
                            location = pobj.text
                triples.append((get_complete_entity(subj), relation, location))
    return triples


# --- 抽取器列表 ---
active_extractors = [
    extract_T1, extract_T2, extract_T3, extract_T4,
    extract_T6, extract_T7, extract_T9, extract_T10_recover_from_noun_root,
    extract_E5, extract_T13, extract_T14
]

# # ####### 测试 ##########
# examples = [
#     "Syria accused Israel on Wednesday of launching a hysterical campaign against it after Israeli television reported that Damascus had recently test fired a missile ."

#     # "The cat chased the mouse.",  # T1
#     # "The cat did not chase the mouse.",  # T1-Neg
#     # "She is a doctor.",  # T2
#     # "She is not a doctor.",  # T2-Neg
#     # "He works at Microsoft.",  # T3
#     # "He does not work at Microsoft.",  # T3-Neg
#     # "He trusts her.",  # T1
#     # "He does not trust her.",  # T1-Neg
#     # "The book was written by John.",  # T4
#     # "The book was not written by John.",  # T4-Neg
#     # #"She said that he lied.",  # T5 (没放T5函数，不调用)
#     # #"She did not say that he lied.",  # T5-Neg
#     # "He supports law and order.",  # T6
#     # "He does not support law and order.",  # T6-Neg
#     # "France and Germany signed the agreement.",  # T7
#     # "France and Germany did not sign the agreement.",  # T7-Neg
#     # "The European Commission made a decision.",  # T8 (没放T8函数，不调用)
#     # "The European Commission did not make a decision.",  # T8-Neg
#     # "She gave advice to customers who buy meat.",  # T9
#     # "She did not give advice to customers who buy meat.",  # T9-Neg
#     # "Britain and France support law and order at the conference.",  # T6+T7 T10
#     # "Britain and France do not support law and order at the conference.",  # T6+T7 T10-Neg
#     # "That she lied shocked me.",  # E5
#     # "That she lied did not shock me.",  # E5-Neg
#     # #"If you work hard, you will succeed.",  # Conditional (没放相关函数)
#     # #"If you do not work hard, you will not succeed.",  # Conditional-Neg
#     # "The fact that she won surprised us.",  # T13
#     # "The fact that she won did not surprise us.",  # T13-Neg
#     # "What he said really hurt me.",  # T13
#     # "What he said did not hurt me.",  # T13-Neg
#     # "There is a cat on the table.",  # T14
#     # "There is not a cat on the table.",  # T14-Neg
#     # #"She wishes she could fly.",  # Modal/Wish (没放相关函数)
#     # #"She does not wish she could fly.",  # Modal/Wish-Neg
#     # "I don't like apples."  # T1-Neg
#  ]
# nlp = spacy.load("en_core_web_lg")

# def run_all_extractors_with_dedup(examples, extractors):
#     for i, sentence in enumerate(examples):
#         print(f"Sentence {i+1}: {sentence}")
#         doc = nlp(sentence)
#         all_triples = []
#         for extractor in extractors:
#             triples = extractor(doc)
#             if triples:
#                 print(f"  [{extractor.__name__}] triples:")
#                 for t in triples:
#                     print(f"    {t}")
#                 all_triples.extend(triples)
#         if not all_triples:
#             print("  No triples extracted.")
#         else:
#             # 去重
#             unique_triples = list(set(all_triples))
#             # print(f"  >>> Deduplicated triples ({len(unique_triples)}):")
#             for t in unique_triples:
#                 print(f"    {t}")
#         print()

# run_all_extractors_with_dedup(examples, active_extractors)

# --- 去重函数 ---


def deduplicate_triples(triples):
    seen = set()
    unique = []
    for triple in triples:
        if triple not in seen:
            seen.add(triple)
            unique.append(triple)
    return unique

# --- 读取实体文件，构建有效实体集合 ---


def load_valid_entities(entity_file):
    with open(entity_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    entities = set()
    for label, info in data.items():
        # 先尝试读取所有实体字段
        if "all_entities" in info:
            entities.update(info["all_entities"])
        else:
            # 兼容老文件，只读取examples
            entities.update(info.get("examples", []))
    return entities


# --- 过滤代词列表 ---
PRONOUNS = {
    "i", "you", "he", "she", "it", "we", "they",
    "me", "him", "her", "us", "them",
    "my", "your", "his", "its", "our", "their",
    "this", "that", "these", "those",
    "who", "whom", "whose", "which", "what"
}


def is_pronoun(entity):
    return entity.lower().strip() in PRONOUNS

# --- 主抽取函数，结合实体过滤 ---


def extract_relation_tuples(text, nlp, valid_entities):
    all_triples = []
    doc = nlp(text)
    for extractor in active_extractors:
        all_triples.extend(extractor(doc))

    final_triples = []
    seen = set()
    for triple in all_triples:
        subj, rel, obj = triple

        # 跳过代词
        if is_pronoun(subj) or is_pronoun(obj):
            continue

        # # 新增：只保留在实体集合中的三元组
        # if subj not in valid_entities or obj not in valid_entities:
        #     continue

        if triple not in seen:
            seen.add(triple)
            final_triples.append(triple)

    return final_triples


def extract_relation_tuples_in_entity(text, nlp, valid_entities):
    all_triples = []
    doc = nlp(text)
    for extractor in active_extractors:
        all_triples.extend(extractor(doc))

    final_triples = []
    seen = set()
    for triple in all_triples:
        subj, rel, obj = triple

        # 跳过代词
        if is_pronoun(subj) or is_pronoun(obj):
            continue

        # # 新增：只保留在实体集合中的三元组
        if subj not in valid_entities or obj not in valid_entities:
            continue

        if triple not in seen:
            seen.add(triple)
            final_triples.append(triple)

    return final_triples


def process_dataset(split_name, nlp, valid_entities):
    import json
    import pandas as pd

    input_file = f"result/6.4/{split_name}_sentences.txt"
    output_file = f"result/6.4/{split_name}_relation_tuples.jsonl"
    output_file_entity = f"result/6.4/{split_name}_relation_tuples_entity.jsonl"
    csv_output_file = f"result/6.4/{split_name}_relation_tuples.csv"
    csv_output_file_entity = f"result/6.4/{split_name}_relation_tuples_entity.csv"
    extracted_sentences_file = f"result/6.4/{split_name}_extracted_sentences.txt"
    extracted_sentences_file_entity = f"result/6.4/{split_name}_extracted_sentences_entity.txt"

    extracted_count = 0
    total_sentences = 0

    all_tuples = []
    all_tuples_entity = []

    with open(input_file, "r", encoding="utf-8") as fin, \
            open(output_file, "w", encoding="utf-8") as fout, \
            open(output_file_entity, "w", encoding="utf-8") as fout_entity, \
            open(extracted_sentences_file, "w", encoding="utf-8") as fsent, \
            open(extracted_sentences_file_entity, "w", encoding="utf-8") as fsent_entity:

        for line in fin:
            text = line.strip()
            if not text:
                continue
            total_sentences += 1

            triples = extract_relation_tuples(text, nlp, valid_entities)
            triples_entity = extract_relation_tuples_in_entity(
                text, nlp, valid_entities)

            if triples:
                extracted_count += 1
                fout.write(json.dumps(
                    {"text": text, "triples": triples}, ensure_ascii=False) + "\n")
                fsent.write(text + "\n")
                for triple in triples:
                    if isinstance(triple, dict):
                        all_tuples.append(
                            (triple["head"], triple["relation"], triple["tail"]))
                    else:
                        all_tuples.append(triple)

            if triples_entity:
                fout_entity.write(json.dumps(
                    {"text": text, "triples": triples_entity}, ensure_ascii=False) + "\n")
                fsent_entity.write(text + "\n")
                for triple in triples_entity:
                    if isinstance(triple, dict):
                        all_tuples_entity.append(
                            (triple["head"], triple["relation"], triple["tail"]))
                    else:
                        all_tuples_entity.append(triple)

    print(f"[{split_name}] 总句子数: {total_sentences}")
    print(f"[{split_name}] 提取出三元组的句子数: {extracted_count}")
    print(f"[{split_name}] 提取比例: {extracted_count / total_sentences:.2%}")

    # 保存两个csv文件
    pd.DataFrame(all_tuples, columns=["entity1", "relation", "entity2"]) \
        .to_csv(csv_output_file, index=False, encoding="utf-8-sig")
    pd.DataFrame(all_tuples_entity, columns=["entity1", "relation", "entity2"]) \
        .to_csv(csv_output_file_entity, index=False, encoding="utf-8-sig")

    print(f"[{split_name}] 三元组保存到 CSV 文件: {csv_output_file}")
    print(f"[{split_name}] 实体内三元组保存到 CSV 文件: {csv_output_file_entity}")
    print(f"[{split_name}] 抽取成功的句子保存到文本文件: {extracted_sentences_file}")
    print(f"[{split_name}] 实体内抽取成功的句子保存到文本文件: {extracted_sentences_file_entity}")


# def test_single_sentence(text, nlp, valid_entities):
#     print(f"输入句子: {text}")
#     triples = extract_relation_tuples(text, nlp, valid_entities)
#     if triples:
#         print("抽取出的三元组:")
#         for subj, rel, obj in triples:
#             print(f"  ({subj}, {rel}, {obj})")
#     else:
#         print("没有抽取出三元组")

if __name__ == "__main__":
    nlp = spacy.load("en_core_web_lg")

    # for split in ["sports_test","sports_train", "sports_valid"]:
    #     entity_file = f"result/6.4/dataself/entity_summary_{split}.json"
    #     valid_entities = load_valid_entities(entity_file)

    #     process_dataset(split, nlp, valid_entities)
    # for split in ["test","train", "valid"]:
    #     entity_file = f"result/6.4/entity_summary_{split}.json"
    #     valid_entities = load_valid_entities(entity_file)

    #     process_dataset(split, nlp, valid_entities)

    entity_file = f"result/entity_summary_test.json"
    valid_entities = load_valid_entities(entity_file)

    # # 手动调试句子（可选）
    # test_text = "SOCCER - JAPAN GET LUCKY WIN , CHINA IN SURPRISE DEFEAT ."
    # test_single_sentence(test_text, nlp, valid_entities)
    text = """
SOCCER - REINSTATED ALBANIA NAMES SQUAD TO PLAY N.IRELAND .
TIRANA 1996-12-07
Albanian coach Astrit Hafizi said on Saturday it was important that his players brush aside the country 's short ban by FIFA in order to concentrate on next Saturday'sWorld Cup group nine qualifier against Northern Ireland .
World soccer 's governing body reinstated Albania last Tuesday after the Balkan country 's government lifted suspensions on various soccer officials .
FIFA had banned Albania indefinitely after its sports ministry had ordered the suspension of Albanian Football Association general secretary Eduard Dervishi and dissolved the executive committee .
" We would be very happy with a draw in Belfast , " said Hafizi . "
Especially if one takes into consideration our difficult post-suspension situation and the fact Northern Ireland is very keen to win . "
Regular defender Artur Lekbello , who is injured , was missing from Hafizi 's squad named on Saturday for the Belfast match .
Squad :
Goalkeepers - Blendi Nallbani , Armir Grima
Defenders - Rudi Vata , Saimir Malko , Arjan Xhumba , Ilir Shulku , Afrim Tole , Nevil Dede , Arjan Bellai
Midfielders - Bledar Kola , Altin Haxhi , Sokol Prenga , Ervin Fakaj
Forwards - Altin Rraklli , Viktor Paco , Fatmir Vata , Erjon Bogdani .
"""

    triples = extract_relation_tuples(text, nlp, valid_entities)
    print("抽取出的三元组:")
    for subj, rel, obj in triples:
        print(f"  ({subj}, {rel}, {obj})")
