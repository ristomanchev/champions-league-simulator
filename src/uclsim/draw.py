"""The luck of the draw: how the same clubs would fare under other league-phase draws.

A legal draw gives every club two opponents from each pot, one at home and one away, nobody from
its own association and at most two from any other. Random legal draws are made by starting from
the real one and repeatedly swapping opponents, keeping every rule satisfied after each swap. The
result is close to uniform over legal draws; UEFA's software picks clubs one after another, so its
odds for a particular draw may differ slightly.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

from uclsim import model, rules
from uclsim.simulate import Season, sample_scores

MAX_PER_ASSOCIATION = 2


def violations(home, away, pot, country) -> list[str]:
    """Every rule a draw breaks (empty for a legal draw)."""
    out = []
    n = len(pot)
    pairs = Counter(frozenset(p) for p in zip(home, away, strict=True))
    if len(pairs) != len(home):
        out.append("two clubs meet twice")
    for c in range(n):
        hosts = [away[m] for m in range(len(home)) if home[m] == c]
        visits = [home[m] for m in range(len(home)) if away[m] == c]
        if sorted(pot[o] for o in hosts) != [1, 2, 3, 4] or sorted(pot[o] for o in visits) != [
            1,
            2,
            3,
            4,
        ]:
            out.append(f"club {c} does not have one home and one away match per pot")
        met = Counter(country[o] for o in hosts + visits)
        if met[country[c]]:
            out.append(f"club {c} meets its own association")
        if met and max(met.values()) > MAX_PER_ASSOCIATION:
            out.append(f"club {c} meets an association more than twice")
    return out


class Shuffler:
    """Random walk over legal draws."""

    def __init__(self, home, away, pot, country, seed: int = 0):
        self.home, self.away = [int(x) for x in home], [int(x) for x in away]
        self.country = list(country)
        self.rng = random.Random(seed)
        self.met = {frozenset(p) for p in zip(self.home, self.away, strict=True)}
        self.count = [Counter() for _ in pot]
        groups: dict[tuple[int, int], list[int]] = {}
        for m, (h, a) in enumerate(zip(self.home, self.away, strict=True)):
            self.count[h][self.country[a]] += 1
            self.count[a][self.country[h]] += 1
            groups.setdefault((pot[h], pot[a]), []).append(m)
        self.groups = list(groups.values())
        self.same_pot = [g for (p, q), g in groups.items() if p == q]

    def _fits(self, club: int, gain: int, lose: int) -> bool:
        """May ``club`` swap opponent ``lose`` for ``gain``?"""
        new = self.country[gain]
        if club == gain or new == self.country[club] or frozenset((club, gain)) in self.met:
            return False
        have = self.count[club][new] - (self.country[lose] == new)
        return have < MAX_PER_ASSOCIATION

    def _swap(self) -> None:
        one, two = self.rng.sample(self.rng.choice(self.groups), 2)
        a, b, c, d = self.home[one], self.away[one], self.home[two], self.away[two]
        if len({a, b, c, d}) < 4:
            return
        if not (
            self._fits(a, d, b)
            and self._fits(d, a, c)
            and self._fits(c, b, d)
            and self._fits(b, c, a)
        ):
            return
        self.met -= {frozenset((a, b)), frozenset((c, d))}
        self.met |= {frozenset((a, d)), frozenset((c, b))}
        for club, gain, lose in ((a, d, b), (d, a, c), (c, b, d), (b, c, a)):
            self.count[club][self.country[lose]] -= 1
            self.count[club][self.country[gain]] += 1
        self.away[one], self.away[two] = d, b

    def _reverse_triangle(self) -> None:
        """Turn a hosts b hosts c hosts a round the other way (swaps alone can't do this)."""
        group = self.rng.choice(self.same_pot)
        visits = {self.home[m]: m for m in group}
        one = self.rng.choice(group)
        two = visits[self.away[one]]
        three = visits[self.away[two]]
        if self.away[three] == self.home[one]:
            for m in (one, two, three):
                self.home[m], self.away[m] = self.away[m], self.home[m]

    def step(self, n: int) -> None:
        for i in range(n):
            if i % 20:
                self._swap()
            else:
                self._reverse_triangle()


def legal_draws(
    season: Season, n: int, thin: int = 1500, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """``n`` random legal draws as (home, away) arrays of shape (n, 144)."""
    walk = Shuffler(
        season.home, season.away, list(season.clubs["pot"]), list(season.clubs["country"]), seed
    )
    walk.step(20 * thin)
    home, away = np.empty((n, 144), dtype=int), np.empty((n, 144), dtype=int)
    for i in range(n):
        walk.step(thin)
        home[i], away[i] = walk.home, walk.away
    return home, away


def expected_points(draws: model.Draws, neutral_home: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Expected points of a home club (row) against a visitor (column), and of the visitor."""
    n = draws.attack.shape[1]
    h, a = np.divmod(np.arange(n * n), n)
    lh, la = draws.rates(h, a, neutral_home[h])
    p = model.outcome_probs(lh, la, draws.rho).mean(0)
    return (3 * p[:, 0] + p[:, 1]).reshape(n, n), (3 * p[:, 2] + p[:, 1]).reshape(n, n)


def schedule_points(home, away, at_home, on_visit, n_clubs: int = 36) -> np.ndarray:
    """Expected points of every club for one draw (or an array of draws)."""
    home, away = np.atleast_2d(home), np.atleast_2d(away)
    out = np.zeros((len(home), n_clubs))
    rows = np.broadcast_to(np.arange(len(home))[:, None], home.shape)
    np.add.at(out, (rows, home), at_home[home, away])
    np.add.at(out, (rows, away), on_visit[home, away])
    return out


def _chances(season: Season, home, away, neutral_home, draws, n_sims: int, rng):
    """Simulated points and positions when the whole league phase is played from scratch."""
    pick = rng.integers(len(draws), size=n_sims)
    lh, la = draws.rates(home, away, neutral_home[home])
    hg, ag = sample_scores(lh[pick], la[pick], draws.rho, rng)
    table = rules.league_table(home, away, hg, ag, season.clubs["coefficient"].to_numpy())
    return table.points, table.position


@dataclass
class Luck:
    table: pd.DataFrame  # one row per club: the real draw against the others
    overall: dict[str, float]  # how much the draw matters next to strength and match luck
    points: np.ndarray  # expected points of every club (columns) under every other draw (rows)


def analyse(
    season: Season,
    strengths: model.Strengths,
    n_draws: int = 2000,
    n_sims: int = 100_000,
    seed: int = 0,
) -> Luck:
    """Compare the real draw with random legal ones, for clubs of the given strengths."""
    rng = np.random.default_rng(seed)
    clubs = season.clubs
    draws = strengths.draw(list(clubs["club"]), list(clubs["country"]), 400, rng)
    neutral_home = np.zeros(len(clubs), dtype=bool)
    neutral_home[np.unique(season.home[season.neutral])] = True
    at_home, on_visit = expected_points(draws, neutral_home)

    home, away = legal_draws(season, n_draws, seed=seed)
    others = schedule_points(home, away, at_home, on_visit)
    real = schedule_points(season.home, season.away, at_home, on_visit)[0]

    points, position = _chances(season, season.home, season.away, neutral_home, draws, n_sims, rng)
    per_draw = max(1, n_sims // n_draws)
    pos_other = np.concatenate(
        [
            _chances(season, h, a, neutral_home, draws, per_draw, rng)[1]
            for h, a in zip(home, away, strict=True)
        ]
    )
    out = clubs.copy()
    out["xpts"] = real
    out["xpts_avg"] = others.mean(0)
    out["xpts_low"], out["xpts_high"] = np.percentile(others, [5, 95], axis=0)
    out["xpts_sd"] = others.std(0)
    out["draw_gain"] = real - others.mean(0)
    out["kinder_than"] = (others < real).mean(0)  # share of legal draws that were harder
    for stage, cut in (("top8", 8), ("top24", 24)):
        out[stage] = (position <= cut).mean(0)
        out[f"{stage}_avg"] = (pos_other <= cut).mean(0)

    best = strengths.draw(list(clubs["club"]), list(clubs["country"]), 0, rng)
    fixed, _ = _chances(season, season.home, season.away, neutral_home, best, 20_000, rng)
    overall = {
        "sd_strength": float(others.mean(0).std()),  # how far apart the clubs are
        "sd_draw": float(np.sqrt((others.var(0)).mean())),  # same club, different draws
        "sd_matches": float(np.sqrt(fixed.var(0).mean())),  # same club, same draw, replayed
        "n_draws": n_draws,
    }
    return Luck(out, overall, others)


def so_far(season: Season, strengths: model.Strengths, seed: int = 0) -> pd.DataFrame:
    """Points won against points expected from the opponents met so far, and what is left."""
    rng = np.random.default_rng(seed)
    clubs = season.clubs
    draws = strengths.draw(list(clubs["club"]), list(clubs["country"]), 400, rng)
    neutral_home = np.zeros(len(clubs), dtype=bool)
    neutral_home[np.unique(season.home[season.neutral])] = True
    at_home, on_visit = expected_points(draws, neutral_home)
    done = ~np.isnan(season.hg)
    h, a, hg, ag = season.home[done], season.away[done], season.hg[done], season.ag[done]
    points = np.zeros(len(clubs))
    np.add.at(points, h, np.where(hg > ag, 3, np.where(hg == ag, 1, 0)))
    np.add.at(points, a, np.where(ag > hg, 3, np.where(hg == ag, 1, 0)))
    return clubs[["club"]].assign(
        points=points,
        expected=schedule_points(h, a, at_home, on_visit)[0],
        expected_left=schedule_points(season.home[~done], season.away[~done], at_home, on_visit)[0],
    )
