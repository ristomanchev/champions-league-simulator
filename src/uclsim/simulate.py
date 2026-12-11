"""Monte Carlo simulation of a Champions League season, from any point in it."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from uclsim import model, rules, wiki
from uclsim.dataset import league_phase

STAGES = ["top8", "top24", "last16", "quarter", "semi", "final", "winner"]


@dataclass
class Season:
    """Everything fixed about a season: clubs, fixtures and results so far."""

    season: int
    clubs: pd.DataFrame  # index 0..35: club, country, pot, coefficient
    home: np.ndarray
    away: np.ndarray
    neutral: np.ndarray
    matchday: np.ndarray
    date: np.ndarray
    hg: np.ndarray  # NaN until played
    ag: np.ndarray
    knockout: pd.DataFrame = field(default_factory=pd.DataFrame)

    def before(self, matchday: int) -> Season:
        """The season as it stood before a matchday (used for back-testing)."""
        keep = self.matchday < matchday
        return Season(
            self.season, self.clubs, self.home, self.away, self.neutral, self.matchday, self.date,
            np.where(keep, self.hg, np.nan), np.where(keep, self.ag, np.nan),
            self.knockout.iloc[:0],
        )  # fmt: skip


def load_season(matches: pd.DataFrame, season: int, pots: pd.DataFrame | None = None) -> Season:
    """``pots`` may hold the draw pots of several seasons; without it they come from Wikipedia."""
    if pots is None:
        clubs = wiki.pots(season)
    else:
        clubs = pots.loc[pots["season"] == season, ["club", "country", "pot", "coefficient"]]
    clubs = clubs.sort_values(["pot", "coefficient"], ascending=[True, False])
    clubs = clubs.reset_index(drop=True)
    index = {c: i for i, c in enumerate(clubs["club"])}
    m = league_phase(matches, season)
    unknown = (set(m["home"]) | set(m["away"])) ^ set(index)
    if unknown:
        raise ValueError(f"fixtures and pots disagree about {unknown}")
    k = matches[(matches["comp"] == "UCL") & (matches["season"] == season)]
    k = k[k["stage"].isin(["knockout", "final"])].sort_values("date")
    k = k[k["home"].isin(index) & k["away"].isin(index)]
    k = k.assign(home=k["home"].map(index), away=k["away"].map(index))
    return Season(
        season, clubs, m["home"].map(index).to_numpy(), m["away"].map(index).to_numpy(),
        m["neutral"].to_numpy(), m["matchday"].to_numpy(), m["date"].to_numpy(),
        m["home_goals"].to_numpy(), m["away_goals"].to_numpy(), k.reset_index(drop=True),
    )  # fmt: skip


def sample_scores(lh: np.ndarray, la: np.ndarray, rho: float, rng: np.random.Generator):
    """Scores from the Dixon-Coles distribution: draw Poisson goals, then accept or redraw."""
    lh, la = np.broadcast_arrays(lh, la)
    h, a = rng.poisson(lh), rng.poisson(la)
    if rho == 0:
        return h, a
    bound = np.maximum.reduce(
        [np.ones_like(lh), 1 - lh * la * rho, 1 + lh * rho, 1 + la * rho, np.full_like(lh, 1 - rho)]
    )
    todo = np.nonzero(rng.random(lh.shape) * bound >= model.tau(h, a, lh, la, rho))
    while len(todo[0]):
        l1, l2 = lh[todo], la[todo]
        h2, a2 = rng.poisson(l1), rng.poisson(l2)
        h[todo], a[todo] = h2, a2
        again = rng.random(l1.shape) * bound[todo] >= model.tau(h2, a2, l1, l2, rho)
        todo = tuple(t[again] for t in todo)
    return h, a


@dataclass
class Result:
    season: Season
    table: rules.Table
    reached: dict[str, np.ndarray]  # stage -> (sims, clubs) booleans

    def summary(self) -> pd.DataFrame:
        out = self.season.clubs.copy()
        out["exp_points"] = self.table.points.mean(0)
        out["exp_position"] = self.table.position.mean(0)
        for stage in STAGES:
            out[stage] = self.reached[stage].mean(0)
        return out


class _Knockout:
    """Plays ties for every simulated season at once, using real results where they exist."""

    def __init__(self, season: Season, draws: model.Draws, pick: np.ndarray, rng):
        self.draws, self.pick, self.rng = draws, pick, rng
        n = len(season.clubs)
        self.known: dict[str, np.ndarray] = {}
        self.through: dict[str, set[int]] = {}
        self.pairs: dict[str, set[frozenset[int]]] = {}
        self._read(season, n)

    def _read(self, season: Season, n: int) -> None:
        k = season.knockout
        names = ["playoff"] * 16 + ["last16"] * 16 + ["quarter"] * 8 + ["semi"] * 4 + ["final"]
        for name, row in zip(names, k.itertuples(), strict=False):
            self.pairs.setdefault(name, set()).add(frozenset((row.home, row.away)))
            if not np.isnan(row.home_goals):
                grid = self.known.setdefault(name, np.full((n, n, 2), -1))
                grid[row.home, row.away] = row.home_goals, row.away_goals
                if name == "final":  # one neutral match, so either order
                    grid[row.away, row.home] = row.away_goals, row.home_goals
        # Whoever appears in a later round went through, whatever happened after 90 minutes.
        rounds = ["playoff", "last16", "quarter", "semi", "final"]
        for now, later in zip(rounds, rounds[1:], strict=False):
            self.through[now] = {c for pair in self.pairs.get(later, ()) for c in pair}
        last = k.iloc[len(names) - 1 :]
        self.through["final"] = {
            row.home if row.won == "home" else row.away for row in last.itertuples() if row.won
        }

    def _leg(self, name: str, home, away, neutral=False):
        lh, la = self.draws.rates(home, away, neutral, draw=self.pick)
        h, a = sample_scores(lh, la, self.draws.rho, self.rng)
        if name in self.known:
            real = self.known[name][home, away]
            h, a = (
                np.where(real[:, 0] >= 0, real[:, 0], h),
                np.where(real[:, 1] >= 0, real[:, 1], a),
            )
        return h, a, lh, la

    def _settle(self, name: str, one, two, lead, l1, l2):
        """Winner when ``one`` leads by ``lead``: extra time at a third of the rates, then a
        penalty shoot-out that is a coin flip."""
        extra = self.rng.poisson(l1 / 3) - self.rng.poisson(l2 / 3)
        lead = np.where(lead == 0, extra, lead)
        lead = np.where(lead == 0, np.where(self.rng.random(len(lead)) < 0.5, 1, -1), lead)
        through = list(self.through.get(name, ()))
        if through:
            one_in, two_in = np.isin(one, through), np.isin(two, through)
            lead = np.where(one_in & ~two_in, 1, np.where(two_in & ~one_in, -1, lead))
        return np.where(lead > 0, one, two)

    def tie(self, name: str, seed, other):
        """Two legs; the seed hosts the second."""
        h1, a1, _, _ = self._leg(name, other, seed)
        h2, a2, l_seed, l_other = self._leg(name, seed, other)
        return self._settle(name, seed, other, a1 + h2 - h1 - a2, l_seed, l_other)

    def final(self, one, two):
        h, a, l1, l2 = self._leg("final", one, two, neutral=True)
        return self._settle("final", one, two, h - a, l1, l2)


def simulate(
    season: Season, draws: model.Draws, n_sims: int, rng: np.random.Generator, knockout: bool = True
) -> Result:
    """Play out the rest of the season ``n_sims`` times, each with its own draw of strengths."""
    pick = rng.integers(len(draws), size=n_sims)
    played = ~np.isnan(season.hg)
    hg = np.tile(np.nan_to_num(season.hg).astype(np.int64), (n_sims, 1))
    ag = np.tile(np.nan_to_num(season.ag).astype(np.int64), (n_sims, 1))
    if (~played).any():
        todo = ~played
        lh, la = draws.rates(season.home[todo], season.away[todo], season.neutral[todo])
        hg[:, todo], ag[:, todo] = sample_scores(lh[pick], la[pick], draws.rho, rng)
    table = rules.league_table(
        season.home, season.away, hg, ag, season.clubs["coefficient"].to_numpy()
    )
    reached = {"top8": table.position <= 8, "top24": table.position <= 24}
    if knockout:
        reached |= _play_knockout(season, table, draws, pick, rng)
    return Result(season, table, reached)


def _play_knockout(season: Season, table: rules.Table, draws, pick, rng) -> dict[str, np.ndarray]:
    n, n_clubs = table.order.shape
    rows = np.arange(n)
    ko = _Knockout(season, draws, pick, rng)
    draw = rules.KnownDraw()
    if ko.pairs and not np.isnan(season.hg).any():
        draw = rules.read_draw(table.order[0], ko.pairs)

    def coin(value: bool | None) -> np.ndarray:
        return rng.random(n) < 0.5 if value is None else np.full(n, value)

    def at(position: int) -> np.ndarray:
        return table.order[:, position - 1]

    def mark(*clubs: np.ndarray) -> np.ndarray:
        out = np.zeros((n, n_clubs), dtype=bool)
        for c in clubs:
            out[rows, c] = True
        return out

    def swap(flag, one, two):
        return np.where(flag, one, two), np.where(flag, two, one)

    playoff = []
    for s, ((s1, s2), (u1, u2)) in enumerate(rules.PLAYOFFS):
        opp1, opp2 = swap(coin(draw.playoff[s]), at(u1), at(u2))
        playoff.append((ko.tie("playoff", at(s1), opp1), ko.tie("playoff", at(s2), opp2)))
    last16, field16 = [], []
    for s, ((s1, s2), section) in enumerate(rules.ROUND_OF_16):
        opp1, opp2 = swap(coin(draw.last16[s]), *playoff[section])
        field16 += [at(s1), at(s2), opp1, opp2]
        last16.append((ko.tie("last16", at(s1), opp1), ko.tie("last16", at(s2), opp2)))

    d1, d2 = swap(coin(draw.half_d), *last16[rules.D])
    c1, c2 = swap(coin(draw.half_c), *last16[rules.C])
    (a1, a2), (b1, b2) = last16[rules.A], last16[rules.B]
    upper = ko.tie("quarter", a1, d1), ko.tie("quarter", a2, d2)
    lower = ko.tie("quarter", b1, c1), ko.tie("quarter", b2, c2)
    low1, low2 = swap(coin(draw.half_b), *lower)
    finalists = ko.tie("semi", upper[0], low1), ko.tie("semi", upper[1], low2)
    return {
        "last16": mark(*field16),
        "quarter": mark(*(w for pair in last16 for w in pair)),
        "semi": mark(*upper, *lower),
        "final": mark(*finalists),
        "winner": mark(ko.final(*finalists)),
    }
