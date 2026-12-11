import pandas as pd
import pytest

from uclsim import clubs, dataset, domestic, wiki

PAGE = """
{{Football box
|date       = {{Start date|2026|2|17|df=y}}
|team1      = [[Juventus FC|Juventus]] {{fbaicon|ITA}}
|score      = 2–1
|team2      = {{#invoke:flag|fbaicon|NED}} [[PSV Eindhoven]]
|goals1     = *[[A|A]] {{goal|34}} *[[B|B]] {{goal|82}}
|goals2     = *[[C|C]] {{goal|56}}
|referee    = Someone<ref>{{cite web |title=3–3}}</ref>
}}
{{#invoke:Football box|main
|date       = {{Start date|2026|2|25|df=y}}
|team1      = PSV Eindhoven {{fbaicon|NED}}
|score      = 3–1 {{aet}}
|aet        = yes
|team2      = {{fbaicon|ITA}} Juventus
|goals1     = *[[D|D]] {{goal|53|pen.|74}} *[[E|E]] {{goal|98}}
|goals2     = *[[F|F]] {{goal|63}}
}}
{{Football box
|date       = {{Start date|2026|5|30|df=y}}
|team1      = [[Juventus FC|Juventus]] {{fbaicon|ITA}}
|score      = 1–1 {{aet}}
|aet        = yes
|team2      = {{fbaicon|NED}} [[PSV Eindhoven]]
|goals1     = *[[A|A]] {{goal|90+4}}
|goals2     = *[[C|C]] {{goal|6}}
|penaltyscore = 3–4
}}
{{Football box
|date       = {{Start date|2026|1|20|df=y}}
|team1      = [[Juventus FC|Juventus]] {{fbaicon|ITA}}
|score      = v
|team2      = {{fbaicon|NED}} [[PSV Eindhoven]]
}}
{{Football box
|date       = {{Start date|2026|1|27|df=y}}
|team1      = [[Juventus FC|Juventus]] {{fbaicon|ITA}}
|score      = 3–0
|scorenote  = Awarded{{refn|The match was cancelled}}
|team2      = {{fbaicon|NED}} [[PSV Eindhoven]]
}}
"""


def test_match_boxes():
    first, second, final, unplayed, awarded = wiki.parse_matches(PAGE)
    assert (first["home"], first["away"]) == ("Juventus FC", "PSV Eindhoven")
    assert (first["home_country"], first["away_country"]) == ("ITA", "NED")
    assert (first["home_goals"], first["away_goals"], first["won"]) == (2, 1, "home")
    # the second leg has no links, and its extra-time goal doesn't count
    assert (second["home"], second["away"]) == ("PSV Eindhoven", "Juventus FC")
    assert (second["home_goals"], second["away_goals"]) == (2, 1)
    # stoppage-time goals count; the shoot-out decides who won
    assert (final["home_goals"], final["away_goals"], final["won"]) == (1, 1, "away")
    assert (unplayed["home_goals"], unplayed["status"]) == (None, "scheduled")
    assert (awarded["home_goals"], awarded["status"]) == (None, "awarded")  # never played
    assert final["date"] == pd.Timestamp("2026-05-30")


def row(match_id, status, updated, home=None, away=None, duration="REGULAR", regular=(None, None)):
    return {
        "id": match_id, "status": status, "lastUpdated": updated, "utcDate": "2026-09-08T19:00:00Z",
        "competition.code": "CL", "stage": "LEAGUE_STAGE", "matchday": 1,
        "homeTeam.name": "A", "awayTeam.name": "B", "score.duration": duration,
        "score.fullTime.home": home, "score.fullTime.away": away,
        "score.regularTime.home": regular[0], "score.regularTime.away": regular[1],
    }  # fmt: skip


def test_kaggle_copies_are_reduced_to_one_per_match():
    raw = pd.DataFrame(
        [
            row(1, "FINISHED", "2026-09-09T00:00:00Z", 2, 1),
            row(1, "TIMED", "2026-09-10T00:00:00Z"),  # a stale copy saved later
            row(2, "FINISHED", "2026-09-09T00:00:00Z", 5, 4, "PENALTY_SHOOTOUT", (1, 1)),
            row(3, "TIMED", "2026-09-01T00:00:00Z"),
        ]
    )
    m = domestic.latest_copies(raw).sort_values("home_goals", ascending=False)
    assert len(m) == 3
    assert m[["home_goals", "away_goals"]].iloc[0].tolist() == [2, 1]
    assert m[["home_goals", "away_goals"]].iloc[1].tolist() == [1, 1]  # 90 minutes, not penalties
    assert m["home_goals"].isna().sum() == 1
    assert set(m["season"]) == {2026}


def test_club_names_meet():
    names = ["Arsenal FC", "FC Bayern München", "Sport Lisboa e Benfica", "Burnley FC"]
    articles = ["Arsenal F.C.", "FC Bayern Munich", "S.L. Benfica"]
    assert clubs.to_articles(names, articles) == {
        "Arsenal FC": "Arsenal F.C.",
        "FC Bayern München": "FC Bayern Munich",
        "Sport Lisboa e Benfica": "S.L. Benfica",
        "Burnley FC": "Burnley FC",  # never in Europe: keeps its own name
    }
    with pytest.raises(ValueError, match="ambiguous"):
        clubs.to_articles([], ["FC Porto", "Porto"])


def test_home_matches_abroad_are_neutral():
    def match(date, home, country, ground, stage="main"):
        return {
            "season": 2024, "date": pd.Timestamp(date), "comp": "UEL", "stage": stage,
            "home": home, "away": "Visitors", "home_country": country, "away_country": "SWE",
            "status": "played", "home_goals": 1, "away_goals": 0, "aet": False, "won": "home",
            "stadium": ground,
        }  # fmt: skip

    europe = pd.DataFrame(
        [
            match("2021-09-16", "Dynamo", "UKR", "Olympic Stadium / Kyiv"),
            match("2024-09-25", "Dynamo", "UKR", "Volksparkstadion / Hamburg"),  # barred at home
            match("2024-09-26", "Debrecen", "HUN", "Nagyerdei Stadion / Debrecen"),
            match("2024-10-03", "Debrecen", "HUN", "Nagyerdei Stadion / Debrecen"),
            match("2024-11-28", "Besiktas", "TUR", "Nagyerdei Stadion / Debrecen"),  # moved
            match("2025-05-21", "Debrecen", "HUN", "Nagyerdei Stadion / Debrecen", "final"),
        ]
    )
    league = pd.DataFrame(columns=["season", "date", "comp", "home", "away", "home_goals"])
    matches = dataset.assemble(europe, league)
    assert matches["neutral"].tolist() == [False, True, False, False, True, True]
