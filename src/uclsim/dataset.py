"""One table of matches from all sources, ready for the model."""

from __future__ import annotations

import numpy as np
import pandas as pd

from uclsim import domestic, wiki
from uclsim.clubs import to_articles
from uclsim.config import FIRST_SEASON, PROCESSED, SEASON

MATCHES = PROCESSED / "matches.parquet"

# Clubs that have had to play home European matches abroad since these dates.
NO_HOME_SINCE = {
    "UKR": pd.Timestamp("2022-03-01"),
    "BLR": pd.Timestamp("2022-03-01"),
    "ISR": pd.Timestamp("2023-10-07"),
}
# Grounds whose country can't be told from the clubs that usually play there.
GROUND_COUNTRY = {"Colovray Sports Centre": "SUI"}
EUROPE = ("UCL", "UEL", "UECL")


def build(refresh: bool = False, season: int = SEASON) -> pd.DataFrame:
    europe = wiki.european_matches(
        range(FIRST_SEASON, season + 1), refresh_season=season if refresh else None
    )
    return assemble(europe, domestic.domestic_matches(FIRST_SEASON, refresh))


def assemble(europe: pd.DataFrame, league_matches: pd.DataFrame) -> pd.DataFrame:
    """Join European and domestic matches, with one name and one association per club."""
    europe = europe.copy()
    sides = pd.concat(
        [
            europe[["home", "home_country"]].set_axis(["club", "country"], axis=1),
            europe[["away", "away_country"]].set_axis(["club", "country"], axis=1),
        ]
    )
    sides = sides[sides["country"] != ""].replace({"country": {"MON": "FRA"}})
    country = sides.groupby("club")["country"].agg(lambda s: s.mode().iat[0])
    europe["home_country"] = europe["home"].map(country)
    europe["away_country"] = europe["away"].map(country)
    europe["neutral"] = europe["stage"].eq("final") | _abroad(europe)

    leagues = []
    for code, df in league_matches.groupby("comp"):
        names = sorted(set(df["home"]) | set(df["away"]))
        mapping = to_articles(names, sorted(country.index[country == code]))
        df = df.assign(
            home=df["home"].map(mapping),
            away=df["away"].map(mapping),
            home_country=code,
            away_country=code,
            stage="league",
            status=np.where(df["home_goals"].notna(), "played", "scheduled"),
            neutral=False,
        )
        leagues.append(df)
    matches = pd.concat([europe, *leagues], ignore_index=True)
    matches = matches.sort_values(["date", "comp", "home"]).reset_index(drop=True)
    matches["europe"] = matches["comp"].isin(EUROPE)
    cols = ["season", "date", "comp", "stage", "europe", "home", "away", "home_country"]
    cols += ["away_country", "status", "home_goals", "away_goals", "neutral", "aet", "won"]
    cols += ["stadium"]
    matches["aet"] = matches["aet"].eq(True)
    matches[["stadium", "won"]] = matches[["stadium", "won"]].fillna("")
    for goals in ("home_goals", "away_goals"):
        matches[goals] = matches[goals].astype("float")
    return matches[cols]


def _abroad(europe: pd.DataFrame) -> pd.Series:
    """Home matches played in another country: bans, travel rules, or one-venue tournaments.

    A ground belongs to the country whose clubs host there most often.
    """
    since = europe["home_country"].map(NO_HOME_SINCE)
    barred = since.notna() & (europe["date"] >= since)
    ground = europe["stadium"].str.split(" / ").str[0]
    usual = europe[~barred & (europe["stage"] != "final")].groupby(ground)["home_country"]
    owner = usual.agg(lambda s: s.mode().iat[0]).to_dict() | GROUND_COUNTRY
    country = ground.map(owner)
    return barred | (country.notna() & (country != europe["home_country"]))


def load(rebuild: bool = False, refresh: bool = False) -> pd.DataFrame:
    if rebuild or refresh or not MATCHES.exists():
        matches = build(refresh)
        MATCHES.parent.mkdir(parents=True, exist_ok=True)
        matches.to_parquet(MATCHES, index=False)
    return pd.read_parquet(MATCHES)


def league_phase(matches: pd.DataFrame, season: int) -> pd.DataFrame:
    """The 144 Champions League league-phase matches of a season, with matchday numbers."""
    m = matches[
        (matches["comp"] == "UCL") & (matches["stage"] == "main") & (matches["season"] == season)
    ]
    m = m.sort_values(["date", "home"]).reset_index(drop=True)
    played: dict[str, int] = {}
    days = []
    for row in m.itertuples():
        day = max(played.get(row.home, 0), played.get(row.away, 0)) + 1
        played[row.home] = played[row.away] = day
        days.append(day)
    return m.assign(matchday=days)
