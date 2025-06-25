import spacy
import pycountry

# --- 国家集用于纠正地名实体 ---
countries = {country.name.upper() for country in pycountry.countries}
countries.update({"UK", "U.K.", "USA", "US", "CHINA", "JAPAN"})

def preprocess_text(text):
    return text.replace("-", " ")

def correct_gpe_labels(entities):
    corrected = []
    for text, label in entities:
        if text.upper() in countries and label != "GPE":
            corrected.append((text, "GPE"))
        else:
            corrected.append((text, label))
    return corrected

def extract_entities_with_correction(text, nlp):
    text = preprocess_text(text)
    doc = nlp(text)
    entities = [(ent.text, ent.label_) for ent in doc.ents]
    return correct_gpe_labels(entities)

def normalize(text):
    return text.lower().strip()

def extract_precise_triples(doc):
    triples = []
    for sent in doc.sents:
        root = [token for token in sent if token.dep_ == "ROOT"]
        if not root:
            continue
        root = root[0]

        subjects = [w for w in root.lefts if w.dep_ in {"nsubj", "nsubjpass"}]
        dobjs = [w for w in root.rights if w.dep_ == "dobj"]

        for subj in subjects:
            if not dobjs:
                continue
            dobj = dobjs[0]

            # 加回修饰词和介词短语
            modifiers = [child.text for child in dobj.lefts if child.dep_ == "amod"]

            prep_phrases = []
            for child in dobj.rights:
                if child.dep_ == "prep":
                    prep_phrase = " ".join([tok.text for tok in child.subtree])
                    prep_phrases.append(prep_phrase)

            obj_text = " ".join(modifiers + [dobj.text] + prep_phrases)
            triples.append((subj.text, root.lemma_, obj_text))
    return triples

def extract_precise_triples(doc):
    triples = []

    def extract_from_verb(verb, subject=None):
        """
        给定一个谓词动词verb，提取所有 (subject, verb, object) 三元组
        支持嵌套从句，如ccomp、xcomp、advcl等
        """
        subj = subject
        for tok in verb.lefts:
            if tok.dep_ in {"nsubj", "nsubjpass"}:
                subj = tok

        if subj is None:
            return  # 没主语不处理

        for tok in verb.rights:
            if tok.dep_ in {"dobj", "attr", "oprd"}:
                triples.append((subj.text, verb.lemma_, tok.text))

            elif tok.dep_ == "prep":
                pobj = [t for t in tok.children if t.dep_ == "pobj"]
                if pobj:
                    obj_text = f"{tok.text} {pobj[0].text}"
                    triples.append((subj.text, verb.lemma_, obj_text))

            elif tok.dep_ in {"ccomp", "xcomp", "advcl", "conj"} and tok.pos_ == "VERB":
                # 遇到从句谓词时，递归提取
                extract_from_verb(tok, subject=subj)

    for sent in doc.sents:
        for token in sent:
            if token.dep_ == "ROOT" and token.pos_ == "VERB":
                extract_from_verb(token)

    return triples


def entity_match(word, entities):
    word_norm = normalize(word)
    for ent_text, ent_label in entities:
        ent_norm = normalize(ent_text)
        if word_norm == ent_norm or word_norm in ent_norm or ent_norm in word_norm:
            return ent_text, ent_label
    return None, None

def extract_entity_triples(doc, entities):
    raw_triples = extract_precise_triples(doc)
    filtered_triples = []
    for subj, pred, obj in raw_triples:
        subj_ent, _ = entity_match(subj, entities)
        obj_ent, _ = entity_match(obj, entities)
        
        # 如果主语或者宾语中任意一个是实体，用实体文本替换对应部分，另一个保持原文本
        subj_out = subj_ent if subj_ent else subj
        obj_out = obj_ent if obj_ent else obj
        
        if subj_ent or obj_ent:
            filtered_triples.append((subj_out, pred, obj_out))
    return filtered_triples


if __name__ == "__main__":
    nlp = spacy.load("en_core_web_lg")
    text = "SOCCER - JAPAN GET LUCKY WIN , CHINA IN SURPRISE DEFEAT ."
    #text = "Japan began the defence of their Asian Cup title with a lucky 2-1 win against Syria in a Group C championship match on Friday ."
    #text = "Nadim Ladki"
    #text = "But China saw their luck desert them in the second match of the group , crashing to a surprise 2-0 defeat to newcomers Uzbekistan ."
    text = "China controlled most of the match and saw several chances missed until the 78th minute when Uzbek striker Igor Shkvyrin took advantage of a misdirected defensive header to lob the ball over the advancing Chinese keeper and into an empty net ."
    entities = extract_entities_with_correction(text, nlp)
    doc = nlp(preprocess_text(text))
    print("\nspaCy依存句法结构:")
    print(f"{'Text':<12} {'Dep':<10} {'Head':<12} {'POS':<8} {'Tag':<6} {'Lemma':<12} {'EntType':<8} {'Morph'}")
    for token in doc:
        print(f"{token.text:<12} {token.dep_:<10} {token.head.text:<12} {token.pos_:<8} {token.tag_:<6} {token.lemma_:<12} {token.ent_type_:<8} {token.morph}")


    print("识别到的实体及其类型:")
    for ent_text, ent_label in entities:
        print(f"{ent_text} : {ent_label}")

    triples = extract_entity_triples(doc, entities)
    print("\n最终抽取的实体相关三元组:")
    for triple in triples:
        print(triple)
