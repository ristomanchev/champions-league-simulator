"""Team strengths on one European scale.

Goals are Poisson with a Dixon-Coles correction for low scores:

    log(home rate) = level + home edge + attack[home] - defence[away]
    log(away rate) = level             + attack[away] - defence[home]

A club's attack is its association's average plus its own deviation, and the same for defence.
Domestic matches show how clubs compare within a league; European matches and qualifiers show how
leagues compare with each other. Clubs with few European matches are pulled towards what their
association has done, which is what makes Bodø/Glimt comparable with Arsenal.

Recent matches count more. The fit is the peak of the posterior, and its curvature gives the
uncertainty that the simulator draws from.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize_scalar


@dataclass(frozen=True)
class Params:
    """Defaults were chosen on 2022/23 and 2023/24 European matches only (``uclsim tune``)."""

    half_life: float = 600.0  # days until a match counts half
    window: int = 3 * 365  # days of history used
    europe_weight: float = 1.0  # weight of a European match relative to a domestic one
    sd_club: float = 0.25  # prior spread of clubs around their association
    sd_country: float = 1.0  # prior spread of associations
    sd_league: float = 0.2  # prior spread of league scoring levels


def tau(hg, ag, lh, la, rho):
    """Dixon-Coles factor: moves probability between 0-0, 1-0, 0-1 and 1-1."""
    out = np.ones(np.broadcast(hg, ag, lh, la).shape)
    out = np.where((hg == 0) & (ag == 0), 1 - lh * la * rho, out)
    out = np.where((hg == 0) & (ag == 1), 1 + lh * rho, out)
    out = np.where((hg == 1) & (ag == 0), 1 + la * rho, out)
    return np.where((hg == 1) & (ag == 1), 1 - rho, out)


@dataclass
class Strengths:
    """A fitted model: posterior mean and a square root of the covariance."""

    clubs: dict[str, int]
    countries: dict[str, int]
    mean: np.ndarray
    chol: np.ndarray  # lower Cholesky factor of the posterior precision
    rho: float
    params: Params

    def _rows(self, clubs: list[str], countries: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Design rows giving each club's attack and defence."""
        n, c, k = len(clubs), len(self.clubs), len(self.countries)
        att, dfc = np.zeros((n, len(self.mean))), np.zeros((n, len(self.mean)))
        for row, (club, country) in enumerate(zip(clubs, countries, strict=True)):
            if club in self.clubs:
                att[row, self.clubs[club]] = 1
                dfc[row, c + self.clubs[club]] = 1
            if country in self.countries:
                att[row, 2 * c + self.countries[country]] = 1
                dfc[row, 2 * c + k + self.countries[country]] = 1
        return att, dfc

    def draw(
        self, clubs: list[str], countries: list[str], n: int, rng: np.random.Generator
    ) -> Draws:
        """``n`` posterior draws of the clubs' strengths (``n=0`` gives the single best estimate)."""
        theta = self.mean[None, :]
        if n:
            z = rng.standard_normal((len(self.mean), n))
            theta = theta + solve_triangular(self.chol, z, lower=True, trans="T").T
        att, dfc = self._rows(clubs, countries)
        tail = 2 * len(self.clubs) + 2 * len(self.countries)
        return Draws(
            attack=theta @ att.T,
            defence=theta @ dfc.T,
            level=theta[:, tail],
            home=theta[:, tail + 2],
            rho=self.rho,
        )


@dataclass
class Draws:
    """Posterior draws: ``attack`` and ``defence`` have one row per draw and one column per club."""

    attack: np.ndarray
    defence: np.ndarray
    level: np.ndarray
    home: np.ndarray  # home edge in European matches
    rho: float

    def __len__(self) -> int:
        return len(self.level)

    def rates(self, home: np.ndarray, away: np.ndarray, neutral=False, draw=None):
        """Expected goals for matches between club indices; rows are draws unless ``draw`` picks
        one draw for each match."""
        if draw is None:
            edge = self.home[:, None] * ~np.broadcast_to(neutral, np.shape(home))
            lh = self.level[:, None] + edge + self.attack[:, home] - self.defence[:, away]
            la = self.level[:, None] + self.attack[:, away] - self.defence[:, home]
        else:
            edge = self.home[draw] * ~np.broadcast_to(neutral, np.shape(home))
            lh = self.level[draw] + edge + self.attack[draw, home] - self.defence[draw, away]
            la = self.level[draw] + self.attack[draw, away] - self.defence[draw, home]
        return np.exp(lh), np.exp(la)


def fit(matches: pd.DataFrame, asof: pd.Timestamp, params: Params | None = None) -> Strengths:
    """Fit on matches played strictly before ``asof``."""
    params = params or Params()
    m = matches[matches["home_goals"].notna() & (matches["date"] < asof)]
    m = m[m["date"] >= asof - pd.Timedelta(days=params.window)]
    if m.empty:
        raise ValueError(f"no matches before {asof}")

    clubs = {c: i for i, c in enumerate(sorted(set(m["home"]) | set(m["away"])))}
    countries = {
        c: i for i, c in enumerate(sorted(set(m["home_country"]) | set(m["away_country"])))
    }
    domestic = m.loc[~m["europe"], "comp"]
    leagues = {c: i for i, c in enumerate(sorted(domestic.unique()))}
    n, c, k = len(m), len(clubs), len(countries)

    h, a = m["home"].map(clubs).to_numpy(), m["away"].map(clubs).to_numpy()
    hc, ac = (
        m["home_country"].map(countries).to_numpy(),
        m["away_country"].map(countries).to_numpy(),
    )
    europe, home = m["europe"].to_numpy(), ~m["neutral"].to_numpy()

    # columns: club attack, club defence, country attack, country defence,
    #          level, domestic home edge, European home edge, league scoring levels
    tail = 2 * c + 2 * k
    p = tail + 3 + len(leagues)
    i, j = np.arange(n), n + np.arange(n)
    league = np.full(n, -1)
    league[~europe] = domestic.map(leagues).to_numpy()
    in_league, away_side = league >= 0, 2 * c + k
    entries = [  # (rows, columns, value)
        (i, h, 1), (j, a, 1), (i, c + a, -1), (j, c + h, -1),
        (i, 2 * c + hc, 1), (j, 2 * c + ac, 1), (i, away_side + ac, -1), (j, away_side + hc, -1),
        (np.arange(2 * n), np.full(2 * n, tail), 1),
        (i[~europe], np.full((~europe).sum(), tail + 1), 1),
        (i[europe & home], np.full((europe & home).sum(), tail + 2), 1),
        (i[in_league], tail + 3 + league[in_league], 1),
        (j[in_league], tail + 3 + league[in_league], 1),
    ]  # fmt: skip
    x = sparse.csr_matrix(
        (
            np.concatenate([np.full(len(r), float(v)) for r, _, v in entries]),
            (
                np.concatenate([r for r, _, _ in entries]),
                np.concatenate([q for _, q, _ in entries]),
            ),
        ),
        shape=(2 * n, p),
    )

    prior_sd = np.concatenate(
        [
            np.full(2 * c, params.sd_club),
            np.full(2 * k, params.sd_country),
            [10.0, 0.5, 0.5],
            np.full(len(leagues), params.sd_league),
        ]
    )
    precision = prior_sd**-2.0

    hg, ag = m["home_goals"].to_numpy(), m["away_goals"].to_numpy()
    y = np.concatenate([hg, ag])
    age = (asof - m["date"]).dt.days.to_numpy()
    w = 0.5 ** (age / params.half_life) * np.where(europe, params.europe_weight, 1.0)
    ww = np.concatenate([w, w])

    theta = np.zeros(p)
    theta[tail] = np.log(np.average(y, weights=ww))
    for _ in range(50):
        mu = np.exp(x @ theta)
        grad = x.T @ (ww * (y - mu)) - precision * theta
        step = cho_solve(cho_factor(_hessian(x, ww * mu, precision)), grad)
        theta += np.clip(step, -1, 1)
        if np.abs(step).max() < 1e-8:
            break
    else:
        raise RuntimeError("strength model did not converge")

    mu = np.exp(x @ theta)
    lh, la = mu[:n], mu[n:]

    def loss(rho: float) -> float:
        t = tau(hg, ag, lh, la, rho)
        return np.inf if (t <= 0).any() else -float(np.sum(w * np.log(t)))

    rho = float(minimize_scalar(loss, bounds=(-0.2, 0.2), method="bounded").x)
    chol = np.linalg.cholesky(_hessian(x, ww * mu, precision))
    return Strengths(clubs, countries, theta, chol, rho, params)


def _hessian(x: sparse.csr_matrix, weights: np.ndarray, precision: np.ndarray) -> np.ndarray:
    """Curvature of the log posterior: x' W x plus the prior precision."""
    hess = (x.T @ x.multiply(weights[:, None]).tocsr()).toarray()
    hess[np.diag_indices_from(hess)] += precision
    return hess


MAX_GOALS = 12


def score_matrix(lh: np.ndarray, la: np.ndarray, rho: float) -> np.ndarray:
    """P(home goals, away goals) for arrays of rates; the last two axes are the goals."""
    g = np.arange(MAX_GOALS + 1)
    log_fact = np.cumsum(np.concatenate([[0.0], np.log(np.arange(1, MAX_GOALS + 1))]))
    lh, la = np.asarray(lh)[..., None], np.asarray(la)[..., None]
    ph = np.exp(g * np.log(lh) - lh - log_fact)
    pa = np.exp(g * np.log(la) - la - log_fact)
    grid = ph[..., :, None] * pa[..., None, :]
    grid = grid * tau(g[:, None], g[None, :], lh[..., None], la[..., None], rho)
    return grid / grid.sum(axis=(-1, -2), keepdims=True)


def outcome_probs(lh: np.ndarray, la: np.ndarray, rho: float) -> np.ndarray:
    """P(home win, draw, away win) on the last axis."""
    grid = score_matrix(lh, la, rho)
    home = np.tril(grid, -1).sum(axis=(-1, -2))
    draw = np.trace(grid, axis1=-2, axis2=-1)
    return np.stack([home, draw, 1 - home - draw], axis=-1)
