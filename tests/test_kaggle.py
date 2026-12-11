import pandas as pd

from uclsim import dataset, kaggle


def matches():
    europe = pd.DataFrame(
        {
            "season": [2025, 2026], "date": pd.to_datetime(["2025-09-16", "2027-01-20"]), "comp": "UCL",
            "stage": "main", "home": ["Arsenal F.C.", "RC Lens"], "away": ["RC Lens", "Arsenal F.C."],
            "home_country": ["ENG", "FRA"], "away_country": ["FRA", "ENG"], "status": ["played", "scheduled"],
            "home_goals": [2, None], "away_goals": [1, None], "aet": False, "won": ["home", ""],
            "stadium": ["Emirates Stadium / London", "Stade Bollaert / Lens"],
        }
    )  # fmt: skip
    league = pd.DataFrame(
        {
            "season": [2022, 2023], "date": pd.to_datetime(["2022-08-05", "2023-08-12"]), "comp": "ENG",
            "home": "Arsenal FC", "away": "Burnley FC", "home_goals": [3, 2], "away_goals": [0, 1],
        }
    )  # fmt: skip
    return dataset.assemble(europe, league)


def test_dataset_folder(tmp_path, monkeypatch):
    pots = pd.DataFrame({"club": ["RC Lens"], "country": "FRA", "pot": 4, "coefficient": 20.0})
    monkeypatch.setattr(kaggle.wiki, "pots", lambda season: pots)
    table = matches()
    kaggle.build(table, tmp_path)

    # league results from 2023/24 have a non-commercial licence, so they must stay out
    league = pd.read_csv(tmp_path / "domestic_matches_2020_2022.csv", parse_dates=["date"])
    assert league["season"].tolist() == [2022]
    assert (tmp_path / "uclsim" / "model.py").exists()

    # the files give back exactly the table they came from
    europe = pd.read_csv(tmp_path / "european_matches.csv", parse_dates=["date"])
    again = dataset.assemble(europe, league)
    expected = table[table["season"] != 2023].reset_index(drop=True)
    pd.testing.assert_frame_equal(again, expected, check_dtype=False)
