from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
WEB_DATA = ROOT / "web" / "data"

SEASON = 2026  # the season being simulated, named by its first year
FIRST_SEASON = 2020  # first season of European results
USER_AGENT = "uclsim/0.1 (open-source football simulator)"
