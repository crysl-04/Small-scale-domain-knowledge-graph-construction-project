# main.py
import os
import importlib
from extractors.extractor_base import BaseExtractor
from extractors.match_score_extractor import MatchScoreExtractor
from extractors.ranking_extractor import RankingExtractor
from extractors.position_extractor import PositionExtractor
from extractors.team_score_extractor import TeamScoreExtractor


def load_extractors():  
    extractors = [
        # MatchScoreExtractor(),
        # RankingExtractor(),
        PositionExtractor(),
        #TeamScoreExtractor()
    ]
    print(f"[INFO] Loaded {len(extractors)} extractor(s).")
    return extractors


def read_news_articles(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return [n.strip() for n in f.read().split("\n\n") if n.strip()]
    
def main():
    import csv

    file_path = "result/6.4/sports/4_test.txt"
    

    # 1. 获取输入目录
    input_dir = os.path.dirname(file_path)

    # 2. 获取输入文件名（不含扩展名）
    input_filename = os.path.splitext(os.path.basename(file_path))[0]

    # 3. 构造输出路径：res 子目录 + 文件名加 _triples.tsv
    output_dir = os.path.join(input_dir, "res")
    os.makedirs(output_dir, exist_ok=True)
    output_filename = f"{input_filename}_triples.tsv"
    output_path = os.path.join(output_dir, output_filename)
    articles = read_news_articles(file_path)
    extractors = load_extractors()

    extractor_counts = {extractor.name: 0 for extractor in extractors}
    all_triples = []  # 用于保存所有三元组

    for i, article in enumerate(articles):
        print("=" * 40)
        print(f"📰 News Article {i + 1}")
        print("=" * 40)

        for extractor in extractors:
            triples = extractor.extract(article)
            if triples:
                extractor_counts[extractor.name] += len(triples)
                print(f"\n👉 Extracted by [{extractor.name}]:")
                for triple in triples:
                    print("   -", triple)
                    all_triples.append(triple)  # 直接添加三元组 (subj, pred, obj)

    # 写入 TSV 文件，不包含 extractor name
    with open(output_path, mode="w", newline='', encoding='utf-8') as f:
        writer = csv.writer(f, delimiter='\t')
        writer.writerow(["subject", "predicate", "object"])  # 表头
        writer.writerows(all_triples)

    print("\n" + "=" * 40)
    print("📊 Extraction Summary:")
    for name, count in extractor_counts.items():
        print(f"  - {name}: {count} triples extracted")

    print(f"\n📝 All triples written to: {output_path}")


if __name__ == "__main__":
    main()
