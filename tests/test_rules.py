"""The ranking and bracket code against what really happened in 2024/25 and 2025/26."""

import numpy as np
import pytest
from conftest import SEASONS

from uclsim import rules, simulate


def table_of(season):
    return rules.league_table(
        season.home, season.away, season.hg, season.ag, season.clubs["coefficient"].to_numpy()
    )


def test_official_positions(season):
    official = SEASONS[str(season.season)]["official"]
    assert table_of(season).order[0, :24].tolist() == official


def test_real_results_reproduce_the_real_tournament(season, draws):
    """With every result known, all simulated seasons must follow the real bracket."""
    result = simulate.simulate(season, draws, 40, np.random.default_rng(0))
    for stage, size in zip(simulate.STAGES, (8, 24, 16, 8, 4, 2, 1), strict=True):
        share = result.reached[stage].mean(0)
        assert set(np.unique(share)) <= {0.0, 1.0}, stage
        assert share.sum() == size
    champion = season.clubs["club"][result.reached["winner"][0].argmax()]
    assert champion == "Paris Saint-Germain FC"  # won both seasons


@pytest.mark.parametrize(
    ("hg", "ag", "first"),
    [
        ([2, 0], [0, 1], 0),  # level on points: goal difference (+2 against +1)
        ([1, 1], [0, 2], 2),  # level on points and difference: goals scored
    ],
)
def test_tie_breakers(hg, ag, first):
    # club 0 hosts club 1, club 3 hosts club 2
    table = rules.league_table(
        np.array([0, 3]), np.array([1, 2]), np.array(hg), np.array(ag), np.array([1.0, 2, 3, 4])
    )
    assert table.order[0, 0] == first


def test_away_goals_then_coefficient():
    # both win 1-0; club 2 does it away, so away goals put it first
    table = rules.league_table(
        np.array([0, 3]),
        np.array([1, 2]),
        np.array([1, 0]),
        np.array([0, 1]),
        np.array([9.0, 1, 1, 1]),
    )
    assert table.order[0, 0] == 2
    # nothing played between them: only the coefficient separates the clubs
    table = rules.league_table(
        np.array([0, 2]),
        np.array([1, 3]),
        np.array([0, 0]),
        np.array([0, 0]),
        np.array([1.0, 4, 2, 3]),
    )
    assert table.order[0].tolist() == [1, 3, 2, 0]
