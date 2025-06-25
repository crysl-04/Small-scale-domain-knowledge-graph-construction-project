# sports_result4.py
import re
import spacy
import os
from extractors.extractor_base import BaseExtractor  # 根据你的项目路径调整导入

nlp = spacy.load("en_core_web_lg")

positions = ["Goalkeepers", "Defenders", "Midfielders", "Forwards"]

class PositionExtractor(BaseExtractor):
    def extract(self, news_text: str):
        return self.process_single_news_article(news_text)

    def extract_position_player_relations(self, text):
        triples = []
        pattern = re.compile(
            r"({})\s*-\s*([^.]+?)(?=\s*(?:{}|$)|\.)".format("|".join(positions), "|".join(positions)),
            re.IGNORECASE | re.DOTALL
        )
        matches = pattern.findall(text)

        extracted_players = set()

        for position_raw, players_str_raw in matches:
            normalized_position = ""
            for p in positions:
                if position_raw.lower() == p.lower():
                    normalized_position = p[:-1]
                    break
            if not normalized_position:
                normalized_position = position_raw.replace('s', '')

            player_names_raw = [name.strip() for name in re.split(r',\s*|\s*and\s*', players_str_raw) if name.strip()]

            for player_name_candidate in player_names_raw:
                doc_player = nlp(player_name_candidate)
                person_ents = [ent.text for ent in doc_player.ents if ent.label_ == "PERSON" and ent.text == player_name_candidate]

                final_player_name = None
                if person_ents:
                    final_player_name = person_ents[0]
                else:
                    if re.match(r"^[A-Z][a-zA-Z\s\-']+$", player_name_candidate):
                        final_player_name = player_name_candidate

                if final_player_name and final_player_name not in extracted_players:
                    triples.append((final_player_name, "position", normalized_position))
                    extracted_players.add(final_player_name)

        return triples

    def process_single_news_article(self, news_text):
        lines = [line.strip() for line in news_text.splitlines() if line.strip()]
        article_triples = []
        for line in lines:
            triples_from_line = self.extract_position_player_relations(line)
            if triples_from_line:
                article_triples.extend(triples_from_line)
        return article_triples
