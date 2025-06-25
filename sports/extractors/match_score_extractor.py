# sports_result1.py
import re
import spacy
from spacy.matcher import Matcher
from extractors.extractor_base import BaseExtractor

class MatchScoreExtractor(BaseExtractor):
    def __init__(self):
        self.nlp = spacy.load("en_core_web_lg")
        self.matcher = Matcher(self.nlp.vocab)
        team_pattern = [
            {"POS": "PROPN", "IS_TITLE": True},
            {"POS": "PROPN", "IS_TITLE": True, "OP": "?"},
            {"POS": "PROPN", "IS_TITLE": True, "OP": "?"},
        ]
        self.matcher.add("TEAM", [team_pattern])

    @property
    def name(self):
        return self.__class__.__name__

    def extract_teams(self, doc):
        matches = self.matcher(doc)
        unique_teams = []
        seen = set()
        for _, start, end in matches:
            team_candidate = doc[start:end].text
            if team_candidate not in seen:
                unique_teams.append(team_candidate)
                seen.add(team_candidate)
            if len(unique_teams) == 2:
                break
        return unique_teams

    def parse_goals(self, text):
        results = []
        parts = [p.strip() for p in text.split(",")]
        for part in parts:
            m = re.match(r"([A-Za-z\s\-]+)\s+(\d+)", part)
            if m:
                player = m.group(1).strip()
                minute = int(m.group(2))
                results.append((player, minute))
        return results

    def extract_match_info(self, line):
        doc = self.nlp(line)
        teams = self.extract_teams(doc)
        if len(teams) < 2:
            return None

        match_regex = r"(.+?)\s+(\d+)\s*(?:\(([^)]+)\))?\s*([A-Z][a-zA-Z\s\-.]*?)\s+(\d+)\s*(?:\(([^)]+)\))?"
        match = re.search(match_regex, line)
        if not match:
            return None

        team1_name_raw, score1_str, goals1_raw, team2_name_raw, score2_str, goals2_raw = match.groups()
        temp_doc1 = self.nlp(team1_name_raw.strip())
        confirmed_team1_list = self.extract_teams(temp_doc1)
        final_team1 = confirmed_team1_list[0] if confirmed_team1_list else None
        temp_doc2 = self.nlp(team2_name_raw.strip())
        confirmed_team2_list = self.extract_teams(temp_doc2)
        final_team2 = confirmed_team2_list[0] if confirmed_team2_list else None
        if not final_team1 or not final_team2:
            return None

        teams_ordered = [final_team1, final_team2]
        score1 = int(score1_str)
        score2 = int(score2_str)
        goals = {teams_ordered[0]: [], teams_ordered[1]: []}
        if goals1_raw:
            goals[teams_ordered[0]] = self.parse_goals(goals1_raw)
        if goals2_raw:
            goals[teams_ordered[1]] = self.parse_goals(goals2_raw)

        return {
            "teams": teams_ordered,
            "score": [score1, score2],
            "goals": goals
        }

    def build_triples(self, info):
        triples = []
        teams = info["teams"]
        scores = info["score"]
        goals = info["goals"]

        for i, team in enumerate(teams):
            triples.append((team, "scored", scores[i]))
        for team in teams:
            for player, minute in goals[team]:
                triples.append((player, "scored_for", team))
                triples.append((player, "scored_at_minute", minute))
        return triples

    def extract(self, news_text: str):
        triples_all = []
        # 支持多篇新闻，以空行分隔
        news_articles = [n.strip() for n in re.split(r'\n\s*\n', news_text) if n.strip()]
        for article in news_articles:
            lines = [line.strip() for line in article.splitlines() if line.strip()]
            for line in lines:
                info = self.extract_match_info(line)
                if info:
                    triples = self.build_triples(info)
                    triples_all.extend(triples)
        return triples_all
