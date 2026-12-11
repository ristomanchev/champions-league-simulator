"""Season-level evaluation: how good were the simulator's chances in seasons that are finished?"""

from __future__ import annotations

import numpy as np
import pandas as pd

from uclsim import model, simulate

SEASONS = (2024, 2025)
MATCHDAYS = (1, 3, 5, 7, 8)  # forecast made just before this matchday


def forecast(matches, season: int, matchday: int, n_sims: int, pots=None, seed: int = 0):
    """Forecast a past season using only what was known before a matchday."""
    full = simulate.load_season(matches, season, pots)
    asof = pd.Timestamp(full.date[full.matchday == matchday].min())
    strengths = model.fit(matches, asof)
    rng = np.random.default_rng(seed)
    draws = strengths.draw(list(full.clubs["club"]), list(full.clubs["country"]), 1000, rng)
    return full, simulate.simulate(full.before(matchday), draws, n_sims, rng)


def run(matches: pd.DataFrame, n_sims: int = 20_000, pots=None) -> pd.DataFrame:
    """One row per season, matchday, club and stage: the forecast, two baselines and the truth."""
    rows = []
    for season in SEASONS:
        truth = None
        for matchday in MATCHDAYS:
            full, result = forecast(matches, season, matchday, n_sims, pots)
            if truth is None:
                rng = np.random.default_rng(0)
                any_draws = model.fit(matches, pd.Timestamp(full.date.max())).draw(
                    list(full.clubs["club"]), list(full.clubs["country"]), 1, rng
                )
                truth = simulate.simulate(full, any_draws, 1, rng).reached
            for stage in simulate.STAGES:
                actual = truth[stage][0]
                p = result.reached[stage].mean(0)
                base = np.full(len(p), actual.mean())
                rows.append(
                    pd.DataFrame(
                        {
                            "season": season, "matchday": matchday, "stage": stage,
                            "club": full.clubs["club"], "p": p, "base": base, "actual": actual,
                        }
                    )
                )  # fmt: skip
            # "The table stays as it is": the natural guess without a model.
            table_now = simulate.rules.league_table(
                full.home[full.matchday < matchday], full.away[full.matchday < matchday],
                full.hg[full.matchday < matchday], full.ag[full.matchday < matchday],
                full.clubs["coefficient"].to_numpy(),
            )  # fmt: skip
            for stage, cut in (("top8", 8), ("top24", 24)):
                block = next(r for r in rows[-len(simulate.STAGES) :] if r["stage"].iat[0] == stage)
                block["table"] = (table_now.position[0] <= cut).astype(float)
    return pd.concat(rows, ignore_index=True)


def skill(results: pd.DataFrame) -> pd.DataFrame:
    """Brier scores (mean squared error of the chances; lower is better)."""
    r = results.assign(
        model=(results["p"] - results["actual"]) ** 2,
        same_for_all=(results["base"] - results["actual"]) ** 2,
        table_stays=(results["table"] - results["actual"]) ** 2,
    )
    return r.groupby(["stage", "matchday"])[["model", "same_for_all", "table_stays"]].mean()


def reliability(results: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    """Forecast chance against how often it happened, for the league-phase questions."""
    r = results[results["stage"].isin(["top8", "top24"])]
    group = np.clip((r["p"] * bins).astype(int), 0, bins - 1)
    return r.groupby(group).agg(
        forecast=("p", "mean"), happened=("actual", "mean"), n=("p", "size")
    )
