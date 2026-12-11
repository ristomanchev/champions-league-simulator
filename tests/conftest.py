import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from uclsim import model, simulate

SEASONS = json.loads((Path(__file__).parent / "data" / "seasons.json").read_text(encoding="utf-8"))


def real_season(year: int) -> simulate.Season:
    """A finished season: 144 league-phase matches and 45 knockout matches."""
    raw = SEASONS[str(year)]
    m = list(zip(*raw["matches"], strict=True))
    return simulate.Season(
        season=year,
        clubs=pd.DataFrame(raw["clubs"], columns=["club", "country", "pot", "coefficient"]),
        home=np.array(m[0]), away=np.array(m[1]),
        neutral=np.zeros(144, dtype=bool),
        matchday=np.array(m[4]), date=np.array(m[5], dtype="datetime64[ns]"),
        hg=np.array(m[2], dtype=float), ag=np.array(m[3], dtype=float),
        knockout=pd.DataFrame(raw["knockout"], columns=["home", "away", "home_goals", "away_goals", "won"]),
    )  # fmt: skip


@pytest.fixture(params=[2024, 2025])
def season(request):
    return real_season(request.param)


@pytest.fixture
def draws():
    """Strengths that fall with the club's index, with some spread between draws."""
    rng = np.random.default_rng(0)
    n = 50
    base = np.linspace(0.5, -0.5, 36)
    return model.Draws(
        attack=base + rng.normal(0, 0.1, (n, 36)),
        defence=base + rng.normal(0, 0.1, (n, 36)),
        level=np.full(n, 0.1),
        home=np.full(n, 0.25),
        rho=-0.05,
    )
