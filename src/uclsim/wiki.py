"""European club results from Wikipedia's match pages (CC BY-SA 4.0).

Wikipedia is the only open source found that covers all three UEFA club competitions and their
qualifying rounds with exact dates. Every club is identified by the article its name links to,
so "Bayern Munich" and "FC Bayern Munich" are the same club in every season.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import requests

from uclsim.config import RAW, USER_AGENT

API = "https://en.wikipedia.org/w/index.php"
QUERY = "https://en.wikipedia.org/w/api.php"
CACHE = RAW / "wiki"
log = logging.getLogger(__name__)


def season_label(season: int) -> str:
    return f"{season}–{(season + 1) % 100:02d}"


def page_titles(season: int) -> list[tuple[str, str, str]]:
    """(competition, stage, page title) for every page that holds results of a season."""
    main = "league phase" if season >= 2024 else "group stage"
    names = {"UCL": "UEFA Champions League", "UEL": "UEFA Europa League"}
    if season >= 2021:
        names["UECL"] = (
            "UEFA Conference League" if season >= 2024 else "UEFA Europa Conference League"
        )
    pages = []
    for comp, name in names.items():
        prefix = f"{season_label(season)} {name}"
        pages += [
            (comp, "main", f"{prefix} {main}"),
            (comp, "knockout", f"{prefix} knockout phase"),
            (comp, "qualifying", f"{prefix} qualifying"),
            (comp, "final", f"{season + 1} {name} final"),
        ]
        if comp == "UECL":
            for rounds in ("first and second", "third and play-off"):
                pages.append((comp, "qualifying", f"{prefix} qualifying ({rounds} round matches)"))
    return pages


def _session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    return s


def fetch_page(title: str, refresh: bool = False, session: requests.Session | None = None) -> str:
    """Raw wikitext of a page, following redirects and cached on disk."""
    path = CACHE / (re.sub(r"[^\w]+", "_", title) + ".txt")
    if path.exists() and not refresh:
        return path.read_text(encoding="utf-8")
    session = session or _session()
    target = title
    for _ in range(3):
        resp = session.get(API, params={"title": target, "action": "raw"}, timeout=60)
        if resp.status_code == 404:
            return ""
        resp.raise_for_status()
        text = resp.text
        redirect = re.match(r"\s*#REDIRECT\s*\[\[([^\]|#]+)", text, re.I)
        time.sleep(0.5)
        if not redirect:
            break
        target = redirect.group(1)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text


# ----------------------------------------------------------------------------- wikitext parsing


def templates(text: str, names: re.Pattern[str]) -> Iterator[str]:
    """Bodies of the {{templates}} whose name matches, with nested braces balanced."""
    for m in re.finditer(r"\{\{", text):
        if not names.match(text, m.end()):
            continue
        depth, i = 0, m.start()
        while i < len(text) - 1:
            pair = text[i : i + 2]
            if pair == "{{":
                depth += 1
                i += 2
            elif pair == "}}":
                depth -= 1
                i += 2
                if depth == 0:
                    yield text[m.end() : i - 2]
                    break
            else:
                i += 1


def params(body: str) -> dict[str, str]:
    """Named parameters of a template body, ignoring pipes inside nested links and templates."""
    parts, depth, start, i = [], 0, 0, 0
    while i < len(body):
        pair = body[i : i + 2]
        if pair in ("{{", "[["):
            depth += 1
            i += 2
        elif pair in ("}}", "]]"):
            depth -= 1
            i += 2
        elif body[i] == "|" and depth == 0:
            parts.append(body[start:i])
            i += 1
            start = i
        else:
            i += 1
    parts.append(body[start:])
    out = {}
    for part in parts[1:]:
        key, eq, value = part.partition("=")
        if eq:
            out[key.strip().lower()] = value.strip()
    return out


BOX = re.compile(r"\s*(#invoke:\s*)?football\s?box(?!\s*(collapsible)?\s*end)", re.I)
REF = re.compile(r"<ref[^>/]*/>|<ref.*?</ref>|<!--.*?-->", re.S | re.I)
FLAG = re.compile(
    r"\{\{\s*(?:#invoke:\s*flag\s*\|\s*)?(?:fbaicon|flagicon|fbaicon-r|flagdeco)\s*\|\s*([A-Za-z ]+)",
    re.I,
)
START_DATE = re.compile(r"\{\{\s*start date\s*\|\s*(\d{4})\s*\|\s*(\d{1,2})\s*\|\s*(\d{1,2})", re.I)
LINK = re.compile(r"\[\[([^\]|#]+)")
FULL_LINK = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|([^\]]*))?\]\]")
GOAL = re.compile(r"\{\{\s*goal\s*\|([^{}]*)\}\}", re.I)


def _plain(value: str) -> str:
    """Display text of a team cell without flags, notes and formatting."""
    value = FULL_LINK.sub(lambda m: m.group(2) or m.group(1), value)
    while (stripped := re.sub(r"\{\{[^{}]*\}\}", "", value)) != value:
        value = stripped
    return re.sub(r"'{2,}|<[^>]+>|&nbsp;", " ", value).strip()


def _club(value: str, known: dict[str, str]) -> tuple[str, str]:
    """(article title, country code). Second legs repeat the name without a link, so ``known``
    remembers which article each display name on the page linked to."""
    flag = FLAG.search(value)
    country = flag.group(1).strip().upper() if flag else ""
    for link in LINK.findall(value):
        if not link.lower().startswith(("file:", "image:")):
            title = link.strip().replace("_", " ")
            known[_plain(value)] = title
            return title, country
    return known.get(_plain(value), ""), country


def _goal_minutes(value: str) -> list[int]:
    """Goal minutes; stoppage time such as 90+3 counts as the 90th minute."""
    minutes = []
    for args in GOAL.findall(value):
        for token in args.split("|")[::2]:
            m = re.match(r"\s*(\d+)", token)
            if m:
                minutes.append(int(m.group(1)))
    return minutes


def parse_matches(text: str) -> list[dict]:
    """Every match box on a page. Goals are the score after 90 minutes; ``aet`` marks ties that
    went further. A match whose 90-minute score can't be recovered gets no goals."""
    rows = []
    known: dict[str, str] = {}
    for body in templates(REF.sub("", text), BOX):
        p = params(body)
        date = START_DATE.search(p.get("date", ""))
        home, home_country = _club(p.get("team1", ""), known)
        away, away_country = _club(p.get("team2", ""), known)
        if not date:
            continue
        if not (home and away):
            if p.get("team1") and "winner" not in (p["team1"] + p.get("team2", "")).lower():
                log.warning("unknown club in %r v %r", p.get("team1"), p.get("team2"))
            continue
        raw = re.sub(r"\{\{\s*nowrap\s*\|", "", p.get("score", ""))
        score = re.search(r"(\d+)\s*[–\-−]\s*(\d+)", raw)
        aet = bool(p.get("aet") or re.search(r"\baet\b|a\.e\.t", raw, re.I))
        notes = " ".join(p.get(k, "") for k in ("score", "scorenote", "note"))
        if re.search(r"cancel", p.get("score", ""), re.I):
            status = "cancelled"
        elif re.search(r"award|awd|w/o|walkover|forfeit", notes, re.I):
            status = "awarded"  # a result given by UEFA, not played
        else:
            status = "played" if score else "scheduled"
        hg = ag = None
        won = ""  # who won on the night, penalties included
        if status == "played":
            hg, ag = int(score.group(1)), int(score.group(2))
            pens = re.search(r"(\d+)\s*[–\-−]\s*(\d+)", p.get("penaltyscore", ""))
            lead = hg - ag or (int(pens.group(1)) - int(pens.group(2)) if pens else 0)
            won = "home" if lead > 0 else "away" if lead < 0 else ""
            if aet:
                h_min, a_min = (
                    _goal_minutes(p.get("goals1", "")),
                    _goal_minutes(p.get("goals2", "")),
                )
                if len(h_min) == hg and len(a_min) == ag:
                    hg, ag = sum(m <= 90 for m in h_min), sum(m <= 90 for m in a_min)
                else:
                    hg = ag = None
        rows.append(
            {
                "date": pd.Timestamp(*map(int, date.groups())),
                "home": home,
                "away": away,
                "home_country": home_country,
                "away_country": away_country,
                "status": status,
                "home_goals": hg,
                "away_goals": ag,
                "aet": aet,
                "won": won,
                "stadium": " / ".join(LINK.findall(p.get("stadium", ""))[:2]),  # ground / city
            }
        )
    return rows


def resolve_redirects(titles: list[str], cache: Path | None = None) -> dict[str, str]:
    """Final article title for every linked title, via Wikipedia's redirect table."""
    cache = cache or CACHE / "redirects.csv"
    known = {}
    if cache.exists():
        known = pd.read_csv(cache).set_index("title")["target"].to_dict()
    todo = sorted(set(titles) - set(known))
    session = _session()
    for i in range(0, len(todo), 50):
        batch = todo[i : i + 50]
        resp = session.get(
            QUERY,
            params={"action": "query", "redirects": 1, "format": "json", "titles": "|".join(batch)},
            timeout=60,
        )
        resp.raise_for_status()
        query = resp.json()["query"]
        normal = {n["from"]: n["to"] for n in query.get("normalized", [])}
        redirect = {r["from"]: r["to"] for r in query.get("redirects", [])}
        for title in batch:
            step = normal.get(title, title)
            known[title] = redirect.get(step, step)
        time.sleep(0.5)
    if todo:
        cache.parent.mkdir(parents=True, exist_ok=True)
        pd.Series(known, name="target").rename_axis("title").to_csv(cache)
    return {t: known[t] for t in titles}


def european_matches(seasons: range, refresh_season: int | None = None) -> pd.DataFrame:
    session = _session()
    rows = []
    for season in seasons:
        for comp, stage, title in page_titles(season):
            text = fetch_page(title, refresh=season == refresh_season, session=session)
            matches = parse_matches(text)
            for row in matches[:1] if stage == "final" else matches:
                rows.append({"season": season, "comp": comp, "stage": stage, **row})
    df = pd.DataFrame(rows)
    names = resolve_redirects(sorted(set(df["home"]) | set(df["away"])))
    df["home"], df["away"] = df["home"].map(names), df["away"].map(names)
    return df.drop_duplicates(["comp", "date", "home", "away"]).reset_index(drop=True)


def pots(season: int) -> pd.DataFrame:
    """Draw pots of a Champions League season with each club's UEFA coefficient."""
    text = REF.sub("", fetch_page(f"{season_label(season)} UEFA Champions League league phase"))
    rows = []
    for pot in range(1, 5):
        start = re.search(rf"\|\+\s*Pot {pot}\b", text)
        if not start:
            raise ValueError(f"no pot {pot} on the {season_label(season)} page")
        block = text[start.end() : text.index("\n|}", start.end())]
        for row in re.split(r"\n\|-", block)[1:]:
            club, coefficient = LINK.search(row), re.search(r"\|\s*(\d+\.\d+)\s*$", row.strip())
            if club and coefficient:
                flag = FLAG.search(row)
                rows.append(
                    (club.group(1), flag.group(1).upper(), pot, float(coefficient.group(1)))
                )
    df = pd.DataFrame(rows, columns=["club", "country", "pot", "coefficient"])
    df["club"] = df["club"].map(resolve_redirects(list(df["club"])))
    if df.groupby("pot").size().tolist() != [9] * 4:
        raise ValueError(
            f"expected four pots of nine clubs, found {df.groupby('pot').size().tolist()}"
        )
    return df


def qualified(season: int) -> dict[int, str]:
    """Official league-phase positions 1 to 24, as listed on the knockout phase page."""
    text = REF.sub("", fetch_page(f"{season_label(season)} UEFA Champions League knockout phase"))
    found = re.findall(r"\n! (\d+)\n\|[^\n]*?\[\[([^\]|#]+)", text)
    names = resolve_redirects([name for _, name in found])
    return {int(pos): names[name] for pos, name in found}
