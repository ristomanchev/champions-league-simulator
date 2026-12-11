"""Club names. A club's identity is its Wikipedia article title; domestic sources are mapped to it."""

from __future__ import annotations

import re
import unicodedata

# domestic-source name -> Wikipedia article title, where tidying the name is not enough
ALIASES = {
    "Athletic Club": "Athletic Bilbao",
    "Club Atlético de Madrid": "Atlético Madrid",
    "Rayo Vallecano de Madrid": "Rayo Vallecano",
    "Real Betis Balompié": "Real Betis",
    "Real Sociedad de Fútbol": "Real Sociedad",
    "1. FC Heidenheim 1846": "1. FC Heidenheim",
    "FC Bayern München": "FC Bayern Munich",
    "FC Internazionale Milano": "Inter Milan",
    "Racing Club de Lens": "RC Lens",
    "RC Strasbourg": "RC Strasbourg Alsace",
    "Olympique Marseille": "Olympique de Marseille",
    "Stade Rennais": "Stade Rennais FC",
    "Stade Rennais FC 1901": "Stade Rennais FC",
    "ES Troyes AC": "ESTAC Troyes",
    "AZ": "AZ Alkmaar",
    "FC Twente '65": "FC Twente",
    "Feyenoord Rotterdam": "Feyenoord",
    "NEC": "NEC Nijmegen",
    "PSV": "PSV Eindhoven",
    "SC Cambuur-Leeuwarden": "SC Cambuur",
    "Vitesse": "SBV Vitesse",
    "Willem II": "Willem II Tilburg",
    "sc Heerenveen": "SC Heerenveen",
    "Sporting Braga": "S.C. Braga",
    "Sporting Clube de Braga": "S.C. Braga",
    "Sport Lisboa e Benfica": "S.L. Benfica",
    "Sporting Clube de Portugal": "Sporting CP",
    "Vitória Guimarães": "Vitória S.C.",
    "Boavista": "Boavista FC",
    "GD Estoril": "GD Estoril Praia",
    "Paços de Ferreira": "F.C. Paços de Ferreira",
}

# short names for tables and charts
SHORT = {
    "Paris Saint-Germain FC": "PSG",
    "FC Bayern Munich": "Bayern",
    "Real Madrid CF": "Real Madrid",
    "Liverpool F.C.": "Liverpool",
    "Inter Milan": "Inter",
    "Manchester City F.C.": "Man City",
    "Manchester United F.C.": "Man United",
    "Arsenal F.C.": "Arsenal",
    "FC Barcelona": "Barcelona",
    "Atlético Madrid": "Atlético",
    "Borussia Dortmund": "Dortmund",
    "AS Roma": "Roma",
    "Aston Villa F.C.": "Aston Villa",
    "FC Porto": "Porto",
    "Club Brugge KV": "Club Brugge",
    "PSV Eindhoven": "PSV",
    "Villarreal CF": "Villarreal",
    "SSC Napoli": "Napoli",
    "Lille OSC": "Lille",
    "FC Shakhtar Donetsk": "Shakhtar",
    "Galatasaray S.K. (football)": "Galatasaray",
    "Fenerbahçe S.K. (football)": "Fenerbahçe",
    "FK Bodø/Glimt": "Bodø/Glimt",
    "SK Slavia Prague": "Slavia Prague",
    "VfB Stuttgart": "Stuttgart",
    "Como 1907": "Como",
    "RC Lens": "Lens",
    "AEK Athens F.C.": "AEK Athens",
    "Viking FK": "Viking",
    "ŠK Slovan Bratislava": "Slovan",
    "Sabah FK (Azerbaijan)": "Sabah",
    "RB Leipzig": "Leipzig",
}


def _key(name: str) -> str:
    """Comparison key: 'Arsenal F.C.', 'Arsenal FC' and 'Arsenal' agree; word order is kept."""
    text = unicodedata.normalize("NFKD", name)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower().replace(".", "")
    words = re.sub(r"[^a-z0-9 ]", " ", text).split()
    return " ".join(w for w in words if w not in {"fc", "cf", "afc", "cd", "sc", "sl", "as"})


def short(name: str) -> str:
    return SHORT.get(name, name)


def to_articles(names: list[str], articles: list[str]) -> dict[str, str]:
    """Map the names of one association's league to its clubs' article titles.

    Clubs that never played in Europe have no article in the data and keep their own name.
    """
    by_key: dict[str, str] = {}
    for article in articles:
        if by_key.setdefault(_key(article), article) != article:
            raise ValueError(f"ambiguous club names: {article!r} and {by_key[_key(article)]!r}")
    out = {}
    for name in names:
        alias = ALIASES.get(name, name)
        out[name] = by_key.get(_key(alias), alias)
    return out
