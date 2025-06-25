# sports_reusult3.py
# extractors/score_extractor.py
import re
import spacy
from spacy.matcher import Matcher
from extractors.extractor_base import BaseExtractor

class TeamScoreExtractor(BaseExtractor):
    def __init__(self):
        self.nlp = spacy.load("en_core_web_lg")
        self.matcher = Matcher(self.nlp.vocab)
        team_pattern = [
            {"POS": "PROPN", "IS_TITLE": True},
            {"POS": "PROPN", "IS_TITLE": True, "OP": "?"},
            {"POS": "PROPN", "IS_TITLE": True, "OP": "?"},
        ]
        self.matcher.add("TEAM", [team_pattern])

    def extract_teams_and_scores(self, line):
        doc = self.nlp(line)
        matches = self.matcher(doc)
        teams = []
        for _, start, end in matches:
            teams.append(doc[start:end].text)
            if len(teams) == 2:
                break
        scores = re.findall(r"\b\d+\b", line)
        if len(teams) == 2 and len(scores) >= 2:
            return teams[0], int(scores[0]), teams[1], int(scores[1])
        return None

    def build_triples(self, team1, score1, team2, score2):
        triples = [
            (team1, "score", score1),
            (team2, "score", score2),
            (team1, "played_against", team2),
        ]
        return triples

    def extract(self, news_text: str):
        lines = [line.strip() for line in news_text.splitlines() if line.strip()]
        all_triples = []
        for line in lines:
            res = self.extract_teams_and_scores(line)
            if not res:
                continue
            triples = self.build_triples(*res)
            all_triples.extend(triples)
        return all_triples
