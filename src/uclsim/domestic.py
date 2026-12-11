"""Domestic league results for the associations that send most clubs to the Champions League.

* 2020/21 to 2022/23: openfootball (public domain, CC0).
* 2023/24 onwards: a Kaggle dataset refreshed daily from football-data.org (CC BY-NC-SA 4.0). It
  appends a new copy of every match each day, so only the latest copy of each match is kept.
"""

from __future__ import annotations

import io
import json
import zipfile

import pandas as pd
import requests

from uclsim.config import RAW, USER_AGENT

OPENFOOTBALL = "https://raw.githubusercontent.com/openfootball/football.json/master"
KAGGLE = "https://www.kaggle.com/api/v1/datasets/download/adrianjuliusaluoch/live-european-football-match-results"
KAGGLE_FILE = RAW / "kaggle" / "football_matches.parquet"
KAGGLE_FROM = 2023

# association -> (openfootball file, football-data.org competition code)
LEAGUES = {
    "ENG": ("en.1", "PL"),
    "ESP": ("es.1", "PD"),
    "GER": ("de.1", "BL1"),
    "ITA": ("it.1", "SA"),
    "FRA": ("fr.1", "FL1"),
    "NED": ("nl.1", "DED"),
    "POR": ("pt.1", "PPL"),
}


def openfootball_league(season: int, country: str) -> pd.DataFrame:
    code = LEAGUES[country][0]
    path = RAW / "openfootball" / f"{season}_{code}.json"
    if not path.exists():
        url = f"{OPENFOOTBALL}/{season}-{(season + 1) % 100:02d}/{code}.json"
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=60)
        resp.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(resp.text, encoding="utf-8")
    rows = []
    for m in json.loads(path.read_text(encoding="utf-8"))["matches"]:
        score = (m.get("score") or {}).get("ft")
        if score:
            rows.append((pd.Timestamp(m["date"]), m["team1"], m["team2"], *score))
    df = pd.DataFrame(rows, columns=["date", "home", "away", "home_goals", "away_goals"])
    return df.assign(season=season, comp=country)


def kaggle_snapshot(refresh: bool = False) -> pd.DataFrame:
    """Latest copy of every match in the Kaggle dataset, with the score after 90 minutes."""
    if refresh or not KAGGLE_FILE.exists():
        resp = requests.get(KAGGLE, headers={"User-Agent": USER_AGENT}, timeout=300)
        resp.raise_for_status()
        KAGGLE_FILE.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
            KAGGLE_FILE.write_bytes(z.read("football_matches.parquet"))
    return latest_copies(pd.read_parquet(KAGGLE_FILE))


def latest_copies(raw: pd.DataFrame) -> pd.DataFrame:
    raw = raw.assign(
        done=raw["status"].eq("FINISHED"), updated=pd.to_datetime(raw["lastUpdated"], utc=True)
    )
    m = raw.sort_values(["done", "updated"]).drop_duplicates("id", keep="last")
    regular = m["score.duration"].eq("REGULAR")
    out = pd.DataFrame(
        {
            "date": pd.to_datetime(m["utcDate"], utc=True)
            .dt.tz_convert("Europe/Zurich")
            .dt.normalize()
            .dt.tz_localize(None),
            "comp": m["competition.code"],
            "stage": m["stage"],
            "matchday": m["matchday"],
            "home": m["homeTeam.name"],
            "away": m["awayTeam.name"],
            "home_goals": m["score.fullTime.home"].where(regular, m["score.regularTime.home"]),
            "away_goals": m["score.fullTime.away"].where(regular, m["score.regularTime.away"]),
        }
    )
    out.loc[~m["done"], ["home_goals", "away_goals"]] = None
    out["season"] = out["date"].dt.year - (out["date"].dt.month < 7)
    return out.reset_index(drop=True)


def older_seasons(first: int) -> pd.DataFrame:
    """The seasons before the Kaggle dataset starts."""
    leagues = [openfootball_league(s, c) for s in range(first, KAGGLE_FROM) for c in LEAGUES]
    return pd.concat(leagues, ignore_index=True)


def league_matches(snapshot: pd.DataFrame) -> pd.DataFrame:
    """The seven leagues from the Kaggle dataset, named by association."""
    country_of = {code: country for country, (_, code) in LEAGUES.items()}
    m = snapshot[snapshot["comp"].isin(country_of)]
    return m.assign(comp=m["comp"].map(country_of)).drop(columns=["stage", "matchday"])


def domestic_matches(first: int, refresh: bool = False) -> pd.DataFrame:
    return pd.concat(
        [older_seasons(first), league_matches(kaggle_snapshot(refresh))], ignore_index=True
    )
