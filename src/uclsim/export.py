"""Write everything the web app needs as small JSON files, plus a dated copy of the forecast."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from uclsim import backtest, draw, evaluate, model, simulate
from uclsim.clubs import short
from uclsim.config import SEASON, WEB_DATA

BROWSER_DRAWS = 400  # posterior draws shipped to the browser
SCALE = 1000  # strengths are stored as integers in thousandths


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8"
    )


def _ints(x: np.ndarray) -> list[int]:
    return np.rint(np.asarray(x) * SCALE).astype(int).ravel().tolist()


def as_of(matches: pd.DataFrame) -> pd.Timestamp:
    """The day after the latest result in the data."""
    return matches.loc[matches["home_goals"].notna(), "date"].max() + pd.Timedelta(days=1)


def export_season(
    matches: pd.DataFrame, n_sims: int = 100_000, out: Path = WEB_DATA
) -> pd.DataFrame:
    season = simulate.load_season(matches, SEASON)
    strengths = model.fit(matches, as_of(matches))
    clubs = season.clubs
    names, countries = list(clubs["club"]), list(clubs["country"])
    rng = np.random.default_rng(SEASON)
    draws = strengths.draw(names, countries, 2000, rng)
    summary = simulate.simulate(season, draws, n_sims, rng).summary()
    lh, la = draws.rates(season.home, season.away, season.neutral)
    probs = model.outcome_probs(lh, la, draws.rho).mean(0)

    small = strengths.draw(names, countries, BROWSER_DRAWS, np.random.default_rng(1))
    played = ~np.isnan(season.hg)
    done = int(min((season.matchday[~played] - 1).min(initial=8), 8))
    _write(
        out / "season.json",
        {
            "season": f"{SEASON}/{(SEASON + 1) % 100}",
            "results_to": str((as_of(matches) - pd.Timedelta(days=1)).date()),
            "matchdays_done": done,
            "simulations": n_sims,
            "clubs": [
                {
                    "name": short(r.club), "country": r.country, "pot": int(r.pot),
                    "coefficient": r.coefficient, "points": round(r.exp_points, 2),
                    **{s: round(float(getattr(r, s)), 4) for s in simulate.STAGES},
                }
                for r in summary.itertuples()
            ],
            "matches": [
                {
                    "home": int(season.home[i]), "away": int(season.away[i]),
                    "matchday": int(season.matchday[i]), "date": str(pd.Timestamp(season.date[i]).date()),
                    "neutral": bool(season.neutral[i]),
                    "score": [int(season.hg[i]), int(season.ag[i])] if played[i] else None,
                    "p": [round(float(x), 3) for x in probs[i]],
                }
                for i in range(len(season.home))
            ],
            "strengths": {
                "scale": SCALE, "draws": BROWSER_DRAWS, "rho": round(draws.rho, 4),
                "attack": _ints(small.attack), "defence": _ints(small.defence),
                "level": _ints(small.level), "home": _ints(small.home),
            },
        },
    )  # fmt: skip
    table = summary.assign(club=summary["club"].map(short)).round(4)
    table = table.sort_values("exp_position").reset_index(drop=True)
    forecasts = out / "forecasts"
    forecasts.mkdir(parents=True, exist_ok=True)
    table.to_csv(forecasts / f"{SEASON}-after-matchday-{done}.csv", index=False)
    return table


def export_luck(matches: pd.DataFrame, out: Path = WEB_DATA) -> pd.DataFrame:
    """Uses strengths from before the first matchday, so a club's own results can't make its
    opponents look weaker in hindsight."""
    season = simulate.load_season(matches, SEASON)
    strengths = model.fit(matches, pd.Timestamp(season.date.min()))
    luck = draw.analyse(season, strengths)
    overall = luck.overall
    table = luck.table.merge(draw.so_far(season, strengths), on="club")
    # robustness: the same question with today's strengths
    today = draw.analyse(season, model.fit(matches, as_of(matches)), n_sims=20_000).table
    overall["agreement_with_today"] = float(
        np.corrcoef(table["draw_gain"], today["draw_gain"])[0, 1]
    )
    keep = [
        "xpts",
        "xpts_avg",
        "xpts_low",
        "xpts_high",
        "draw_gain",
        "kinder_than",
        "top8",
        "top8_avg",
    ]
    keep += ["top24", "top24_avg", "expected", "expected_left"]
    _write(
        out / "luck.json",
        {
            "overall": {k: round(v, 3) for k, v in overall.items()},
            "clubs": [
                {"name": short(r["club"]), "pot": int(r["pot"]), "points": int(r["points"])}
                | {k: round(float(r[k]), 4) for k in keep}
                for _, r in table.sort_values("draw_gain", ascending=False).iterrows()
            ],
        },
    )
    return table


def export_quality(matches: pd.DataFrame, out: Path = WEB_DATA) -> pd.DataFrame:
    scores, _ = evaluate.compare(matches)
    results = backtest.run(matches)
    skill = backtest.skill(results).reset_index()
    rel = backtest.reliability(results)
    champions = []
    for season, block in results[(results["stage"] == "winner") & results["actual"]].groupby(
        "season"
    ):
        chances = block.set_index("matchday")["p"]
        champions.append(
            {"season": f"{season}/{(season + 1) % 100}", "club": short(block["club"].iat[0]),
             "before_matchday_1": round(chances[1], 3), "before_matchday_7": round(chances[7], 3)}
        )  # fmt: skip
    _write(
        out / "quality.json",
        {
            "matches": scores.round(4).to_dict("records"),
            "seasons": json.loads(skill.round(4).to_json(orient="records")),
            "reliability": rel.round(4).to_dict("records"),
            "champions": champions,
        },
    )
    return scores
