import numpy as np
import pytest

from uclsim import model, simulate


def test_sampled_scores_follow_the_model():
    rng = np.random.default_rng(0)
    lh, la, rho = 1.6, 0.9, -0.12
    h, a = simulate.sample_scores(np.full(400_000, lh), np.full(400_000, la), rho, rng)
    grid = model.score_matrix(lh, la, rho)
    for score in ((0, 0), (1, 0), (0, 1), (1, 1), (2, 1)):
        assert np.mean((h == score[0]) & (a == score[1])) == pytest.approx(grid[score], abs=0.003)


def test_half_played_season(season, draws):
    now = season.before(7)
    assert np.isnan(now.hg).sum() == 36
    assert now.knockout.empty  # later rounds must not leak into an earlier forecast
    result = simulate.simulate(now, draws, 3000, np.random.default_rng(1))
    totals = [result.reached[s].sum(1) for s in simulate.STAGES]
    assert [set(t) for t in totals] == [{8}, {24}, {16}, {8}, {4}, {2}, {1}]
    # nobody can lose points already won, or gain more than six
    won = simulate.rules.league_table(
        season.home[season.matchday < 7], season.away[season.matchday < 7],
        season.hg[season.matchday < 7], season.ag[season.matchday < 7], np.arange(36.0),
    ).points[0]  # fmt: skip
    assert (result.table.points >= won).all()
    assert (result.table.points <= won + 6).all()


def test_each_round_is_a_subset_of_the_one_before(season, draws):
    r = simulate.simulate(season.before(1), draws, 500, np.random.default_rng(2)).reached
    order = ["top24", "last16", "quarter", "semi", "final", "winner"]
    for earlier, later in zip(order, order[1:], strict=False):
        assert not (r[later] & ~r[earlier]).any()
    assert not (r["top8"] & ~r["last16"]).any()


def test_stronger_clubs_do_better(season, draws):
    s = simulate.simulate(season.before(1), draws, 5000, np.random.default_rng(3)).summary()
    assert s["top8"][:9].mean() > 0.4 > 0.05 > s["top8"][27:].mean()
