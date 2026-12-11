"""The 2024-onwards Champions League format: league-phase ranking and the knockout bracket.

Ranking (Regulations of the UEFA Champions League 2026/27, article 18): points, goal difference,
goals, away goals, wins, away wins, then opponents' points, goal difference and goals, then
disciplinary points (not modelled) and club coefficient.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_CLUBS = 36

# Play-off sections I-IV: seeded positions against unseeded positions.
PLAYOFFS = (((9, 10), (23, 24)), ((11, 12), (21, 22)), ((13, 14), (19, 20)), ((15, 16), (17, 18)))
# Round-of-16 sections A-D: seeded positions against the winners of a play-off section.
ROUND_OF_16 = (((1, 2), 3), ((3, 4), 2), ((5, 6), 1), ((7, 8), 0))
A, B, C, D = range(4)


@dataclass
class Table:
    points: np.ndarray  # (sims, clubs)
    goal_diff: np.ndarray
    order: np.ndarray  # (sims, 36): club in each position, best first
    position: np.ndarray  # (sims, clubs): 1 is top


def league_table(
    home: np.ndarray, away: np.ndarray, hg: np.ndarray, ag: np.ndarray, coefficient: np.ndarray
) -> Table:
    """Final tables for simulated seasons. ``home``/``away`` are club indices per match and the
    goal arrays have one row per season."""
    hg, ag = np.atleast_2d(hg).astype(np.int64), np.atleast_2d(ag).astype(np.int64)
    n = len(coefficient)
    at_home = np.zeros((len(home), n), dtype=np.int64)
    at_away = np.zeros_like(at_home)
    at_home[np.arange(len(home)), home] = 1
    at_away[np.arange(len(away)), away] = 1
    opponents = np.minimum(at_home.T @ at_away + at_away.T @ at_home, 1)

    home_win, away_win, drawn = hg > ag, ag > hg, hg == ag
    wins_away = away_win @ at_away
    wins = home_win @ at_home + wins_away
    points = 3 * wins + drawn @ at_home + drawn @ at_away
    goals_away = ag @ at_away
    goals = hg @ at_home + goals_away
    diff = goals - hg @ at_away - ag @ at_home

    # Pack the criteria into one sortable integer, most important first.
    criteria = [
        (points, 25),
        (diff + 100, 201),
        (goals, 101),
        (goals_away, 64),
        (wins, 9),
        (wins_away, 5),
        (points @ opponents, 193),
        (diff @ opponents + 400, 801),
        (goals @ opponents, 401),
        (np.broadcast_to(np.argsort(np.argsort(coefficient, kind="stable")), points.shape), n),
    ]
    key = np.zeros(points.shape, dtype=np.int64)
    for value, size in criteria:
        key = key * size + np.clip(value, 0, size - 1)
    order = np.argsort(-key, axis=1, kind="stable")
    position = np.empty_like(order)
    np.put_along_axis(position, order, np.arange(1, n + 1)[None, :], axis=1)
    return Table(points, diff, order, position)


@dataclass
class KnownDraw:
    """What the real draws have already settled; None means still open.

    playoff[s]  the section's first seed (9, 11, 13, 15) meets the first unseeded position
    last16[s]   the section's first seed (1, 3, 5, 7) meets the winner of the first play-off tie
    half_d      1's side of the bracket also holds 7's round-of-16 tie (otherwise 8's)
    half_c      3's side of the bracket also holds 5's tie (otherwise 6's)
    half_b      1 and 3 are on the same side of the bracket
    """

    playoff: tuple[bool | None, ...] = (None,) * 4
    last16: tuple[bool | None, ...] = (None,) * 4
    half_d: bool | None = None
    half_c: bool | None = None
    half_b: bool | None = None


def read_draw(order: np.ndarray, pairs: dict[str, set[frozenset[int]]]) -> KnownDraw:
    """Work out the draw from the real knockout fixtures.

    ``order`` is the final league table (club per position) and ``pairs`` holds the known ties of
    each round ("playoff", "last16", "quarter", "semi") as sets of two clubs.
    """
    club = {pos: int(c) for pos, c in enumerate(order, start=1)}

    def met(round_name: str, one: set[int], other: set[int]) -> bool | None:
        ties = [t for t in pairs.get(round_name, ()) if t & one]
        return bool(any(t & other for t in ties)) if ties else None

    playoff, tie_clubs = [], []
    for (s1, s2), (u1, u2) in PLAYOFFS:
        first = met("playoff", {club[s1]}, {club[u1]})
        playoff.append(first)
        both = [{club[s1], club[u1 if first else u2]}, {club[s2], club[u2 if first else u1]}]
        tie_clubs.append(both if first is not None else [set(), set()])

    last16, slots = [], []
    for (s1, s2), section in ROUND_OF_16:
        first = (
            met("last16", {club[s1]}, tie_clubs[section][0])
            if playoff[section] is not None
            else None
        )
        last16.append(first)
        one, two = tie_clubs[section] if first else tie_clubs[section][::-1]
        slots.append(({club[s1]} | one, {club[s2]} | two) if first is not None else (set(), set()))

    half_d = met("quarter", slots[A][0], slots[D][0])
    half_c = met("quarter", slots[B][0], slots[C][0])
    half_b = None
    if half_d is not None and half_c is not None:
        top = slots[A][0] | slots[D][0 if half_d else 1]
        half_b = met("semi", top, slots[B][0] | slots[C][0 if half_c else 1])
    return KnownDraw(tuple(playoff), tuple(last16), half_d, half_c, half_b)
