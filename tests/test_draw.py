import numpy as np

from uclsim import draw


def rules_broken(season, home, away):
    return draw.violations(
        list(home), list(away), list(season.clubs["pot"]), list(season.clubs["country"])
    )


def test_the_real_draws_are_legal(season):
    assert rules_broken(season, season.home, season.away) == []


def test_shuffled_draws_stay_legal_and_differ(season):
    home, away = draw.legal_draws(season, 25)
    real = set(zip(season.home.tolist(), season.away.tolist(), strict=True))
    for h, a in zip(home, away, strict=True):
        assert rules_broken(season, h, a) == []
        assert len(real & set(zip(h.tolist(), a.tolist(), strict=True))) < 45  # of 144


def test_illegal_draws_are_caught(season):
    home = season.home.copy()
    home[2] = home[3]
    assert rules_broken(season, home, season.away)


def test_expected_points_add_up(season, draws):
    at_home, on_visit = draw.expected_points(draws, np.zeros(36, dtype=bool))
    total = at_home + on_visit
    assert ((total > 2) & (total < 3)).all()  # three points, or two for a draw
    points = draw.schedule_points(season.home, season.away, at_home, on_visit)
    assert np.isclose(points.sum(), (at_home + on_visit)[season.home, season.away].sum())
