# extractors/ranking_extractor.py
# sports_result2.py
import re
import spacy
from spacy.matcher import Matcher
from extractors.extractor_base import BaseExtractor

class RankingExtractor(BaseExtractor):
    def __init__(self):
        self.nlp = spacy.load("en_core_web_lg")
        self.matcher = Matcher(self.nlp.vocab)
        team_pattern = [
            {"POS": "PROPN", "IS_TITLE": True},
            {"POS": "PROPN", "IS_TITLE": True, "OP": "?"},
            {"POS": "PROPN", "IS_TITLE": True, "OP": "?"},
        ]
        self.matcher.add("TEAM", [team_pattern])

        self.TEMPLATE_MAP = {
            4: ["played", "won", "lost", "points"],
            5: ["won", "lost", "tied", "points_for", "points_against"],
            6: ["won", "lost", "tied", "goals_for", "goals_against", "points"],
            7: ["played", "won", "drawn", "lost", "goals_for", "goals_against", "points"],
        }

    def extract_team_and_numbers(self, line):
        doc = self.nlp(line)
        matches = self.matcher(doc)
        if matches:
            match_id, start, end = matches[0]
            team_name = doc[start:end].text
            tail_text = line[doc[end].idx:] if end < len(doc) else ""
            numbers = [int(x) for x in re.findall(r"\d+", tail_text)]
            return team_name, numbers

        m = re.match(r"^([^\d]+)", line)
        team_name = m.group(1).strip() if m else ""
        numbers = [int(x) for x in re.findall(r"\d+", line)]
        return team_name, numbers

    def map_to_triples(self, team, numbers):
        n = len(numbers)
        fields = self.TEMPLATE_MAP.get(n)
        if not fields:
            # 这里可以改成日志或忽略
            return []
        triples = []
        for field, value in zip(fields, numbers):
            triples.append((team, field, value))
        return triples

    def extract(self, news_text: str):
        lines = [line.strip() for line in news_text.splitlines() if line.strip()]
        all_triples = []
        for line in lines:
            team, numbers = self.extract_team_and_numbers(line)
            if not team or not numbers:
                continue
            triples = self.map_to_triples(team, numbers)
            all_triples.extend(triples)
        return all_triples
