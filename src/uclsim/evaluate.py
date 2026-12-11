"""Match-level evaluation: predict each week of European matches from earlier results only."""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from itertools import product

import numpy as np
import pandas as pd

from uclsim import model

TUNE_SEASONS = (2022, 2023)
TEST_SEASONS = (2024, 2025, 2026)


def _targets(matches: pd.DataFrame, seasons) -> pd.DataFrame:
    m = matches[matches["europe"] & matches["home_goals"].notna() & matches["season"].isin(seasons)]
    m = m[m["stage"] != "qualifying"]
    monday = m["date"] - pd.to_timedelta(m["date"].dt.weekday, unit="D")
    return m.assign(week=monday)


def predict_week(args) -> pd.DataFrame:
    matches, block, week, params = args
    s = model.fit(matches, week, params)
    countries = dict(zip(block["home"], block["home_country"], strict=True))
    countries |= dict(zip(block["away"], block["away_country"], strict=True))
    clubs = sorted(countries)
    index = {c: i for i, c in enumerate(clubs)}
    best = s.draw(clubs, [countries[c] for c in clubs], 0, np.random.default_rng(0))
    lh, la = best.rates(
        block["home"].map(index).to_numpy(),
        block["away"].map(index).to_numpy(),
        block["neutral"].to_numpy(),
    )
    probs = model.outcome_probs(lh[0], la[0], s.rho)
    return block.assign(
        lh=lh[0], la=la[0], p_home=probs[:, 0], p_draw=probs[:, 1], p_away=probs[:, 2]
    )


def walk_forward(matches: pd.DataFrame, seasons, params: model.Params, pool) -> pd.DataFrame:
    targets = _targets(matches, seasons)
    slim = matches.drop(columns=["stadium", "stage", "aet", "won"])
    jobs = [(slim, block, week, params) for week, block in targets.groupby("week")]
    return pd.concat(pool.map(predict_week, jobs), ignore_index=True)


def outcome(df: pd.DataFrame) -> np.ndarray:
    """0 home win, 1 draw, 2 away win, after 90 minutes."""
    return (1 - np.sign(df["home_goals"] - df["away_goals"])).astype(int).to_numpy()


def scores(probs: np.ndarray, result: np.ndarray) -> dict[str, float]:
    """Log loss and ranked probability score; lower is better for both."""
    hit = np.eye(3)[result]
    rps = ((probs.cumsum(1) - hit.cumsum(1)) ** 2).sum(1) / 2
    log_loss = -np.log(probs[np.arange(len(result)), result])
    return {"n": len(result), "log_loss": log_loss.mean(), "rps": rps.mean()}


def model_probs(df: pd.DataFrame) -> np.ndarray:
    return df[["p_home", "p_draw", "p_away"]].to_numpy()


def make_pool() -> ProcessPoolExecutor:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = "1"
    return ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2))


GRID = {
    "half_life": (365.0, 600.0, 900.0),
    "europe_weight": (1.0, 2.0, 3.0),
    "sd_club": (0.15, 0.2, 0.25),
    "sd_country": (0.3, 0.5, 0.7, 1.0),
}


def tune(matches: pd.DataFrame) -> pd.DataFrame:
    """Grid search on the tuning seasons only."""
    rows = []
    with make_pool() as pool:
        for values in product(*GRID.values()):
            params = replace(model.Params(), **dict(zip(GRID, values, strict=True)))
            pred = walk_forward(matches, TUNE_SEASONS, params, pool)
            row = {k: v for k, v in asdict(params).items() if k in GRID}
            rows.append(row | scores(model_probs(pred), outcome(pred)))
    return pd.DataFrame(rows).sort_values("log_loss").reset_index(drop=True)


def base_rates(matches: pd.DataFrame, pred: pd.DataFrame) -> np.ndarray:
    """Baseline that ignores who is playing: home/draw/away shares in earlier European matches."""
    first = pred["date"].min()
    past = matches[matches["europe"] & (matches["date"] < first) & matches["home_goals"].notna()]
    share = np.bincount(outcome(past), minlength=3) / len(past)
    return np.tile(share, (len(pred), 1))


def compare(matches: pd.DataFrame, seasons=TEST_SEASONS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Test-season scores for the model, a version that treats all leagues as equally strong, and
    base rates. Returns (summary table, the model's predictions)."""
    with make_pool() as pool:
        full = walk_forward(matches, seasons, model.Params(), pool)
        flat = walk_forward(matches, seasons, replace(model.Params(), sd_country=0.01), pool)
    rows = []
    for name, probs in (
        ("model", model_probs(full)),
        ("model, all leagues equal", model_probs(flat)),
        ("base rates", base_rates(matches, full)),
    ):
        for group, mask in (
            ("UCL", full["comp"].eq("UCL")),
            ("all three competitions", full["comp"].notna()),
            *(
                (f"UCL {s}/{(s + 1) % 100}", full["comp"].eq("UCL") & full["season"].eq(s))
                for s in seasons
            ),
        ):
            use = mask.to_numpy()
            rows.append({"model": name, "matches": group} | scores(probs[use], outcome(full)[use]))
    return pd.DataFrame(rows), full
