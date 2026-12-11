import numpy as np
import pandas as pd
import pytest

from uclsim import model


def fake_matches(n=4000, seed=0):
    """Two leagues of ten clubs, league A stronger, with some European matches between them."""
    rng = np.random.default_rng(seed)
    strength = {f"A{i}": 0.5 - i * 0.05 for i in range(10)} | {
        f"B{i}": -0.1 - i * 0.05 for i in range(10)
    }
    clubs = list(strength)
    rows = []
    for i in range(n):
        europe = i % 4 == 0
        home = clubs[rng.integers(20)]
        same = [c for c in clubs if c != home and (c[0] == home[0]) != europe]
        away = same[rng.integers(len(same))]
        gap = strength[home] - strength[away]
        rows.append(
            {
                "date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=int(i * 700 / n)),
                "comp": "UCL" if europe else home[0], "europe": europe, "neutral": False,
                "home": home, "away": away, "home_country": home[0], "away_country": away[0],
                "home_goals": float(rng.poisson(np.exp(0.2 + 0.25 + gap))),
                "away_goals": float(rng.poisson(np.exp(0.2 - gap))),
            }
        )  # fmt: skip
    return pd.DataFrame(rows), strength


def test_recovers_known_strengths():
    matches, strength = fake_matches()
    fit = model.fit(matches, pd.Timestamp("2026-01-01"))
    clubs = list(strength)
    d = fit.draw(clubs, [c[0] for c in clubs], 0, np.random.default_rng(0))
    total = (d.attack + d.defence)[0] / 2
    truth = np.array(list(strength.values()))
    assert np.corrcoef(total, truth)[0, 1] > 0.97
    assert total[:10].mean() - total[10:].mean() == pytest.approx(0.6, abs=0.1)  # league gap
    assert d.home[0] == pytest.approx(0.25, abs=0.08)


def test_future_results_are_never_used():
    matches, _ = fake_matches()
    asof = pd.Timestamp("2025-03-01")
    changed = matches.copy()
    changed.loc[changed["date"] >= asof, ["home_goals", "away_goals"]] = [9.0, 0.0]
    assert np.array_equal(model.fit(matches, asof).mean, model.fit(changed, asof).mean)


def test_unknown_club_gets_its_association_average():
    matches, _ = fake_matches()
    fit = model.fit(matches, pd.Timestamp("2026-01-01"))
    d = fit.draw(["New club"], ["A"], 4000, np.random.default_rng(0))
    known = fit.draw(["A4"], ["A"], 4000, np.random.default_rng(0))
    assert d.attack.mean() == pytest.approx(known.attack.mean(), abs=0.25)


def test_score_matrix_is_a_distribution():
    grid = model.score_matrix(np.array([0.3, 1.4, 3.5]), np.array([2.0, 1.1, 0.4]), -0.1)
    assert grid.sum(axis=(1, 2)) == pytest.approx([1, 1, 1])
    assert (grid >= 0).all()
    p = model.outcome_probs(np.array([2.5]), np.array([0.5]), 0.0)[0]
    assert p.sum() == pytest.approx(1)
    assert p[0] > 0.7


def test_neutral_ground_removes_the_home_edge(draws):
    lh, _ = draws.rates(np.array([3]), np.array([4]), np.array([False]))
    neutral, _ = draws.rates(np.array([3]), np.array([4]), np.array([True]))
    assert (lh / neutral).ravel() == pytest.approx(np.exp(draws.home))
