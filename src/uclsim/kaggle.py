"""Build the folder that is published as a Kaggle dataset: match results, draw pots and this code.

Only sources that allow it are included. Domestic results from 2023/24 onwards are not: their
licence is non-commercial, so the notebook attaches the Kaggle dataset they come from.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from uclsim import domestic, wiki
from uclsim.config import ROOT, SEASON

FOLDER = ROOT / "kaggle" / "dataset"
FIRST_POTS = 2024  # first season with one league table and four pots of nine


def build(matches: pd.DataFrame, folder: Path = FOLDER) -> dict[str, int]:
    """Write the dataset folder and return the number of rows in each file."""
    folder.mkdir(parents=True, exist_ok=True)
    domestic_cols = ["season", "date", "comp", "home", "away", "home_goals", "away_goals"]
    tables = {
        "european_matches": matches[matches["europe"]].drop(columns="europe"),
        "domestic_matches_2020_2022": matches.loc[
            ~matches["europe"] & (matches["season"] < domestic.KAGGLE_FROM), domestic_cols
        ],
        "pots": pd.concat([wiki.pots(s).assign(season=s) for s in range(FIRST_POTS, SEASON + 1)])[
            ["season", "pot", "club", "country", "coefficient"]
        ],
    }
    for name, table in tables.items():
        goals = [c for c in table.columns if c.endswith("_goals")]
        table.astype(dict.fromkeys(goals, "Int64")).to_csv(folder / f"{name}.csv", index=False)

    code = folder / "uclsim"
    shutil.rmtree(code, ignore_errors=True)
    shutil.copytree(
        Path(__file__).parent, code, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    return {name: len(table) for name, table in tables.items()}
