"""The browser simulator must agree with the Python one that produced the published numbers."""

import json
import shutil
import subprocess

import pytest

from uclsim.config import ROOT, WEB_DATA
from uclsim.simulate import STAGES

SCRIPT = """
import {{ readFileSync }} from "node:fs";
const {{ simulate }} = await import({module!r});
const data = JSON.parse(readFileSync({data!r}));
const open = data.matches.findIndex((m) => !m.score);
const run = (picks, n) => simulate(data, picks, n);
console.log(JSON.stringify({{ open, base: run({{}}, 40000), home: run({{ [open]: 0 }}, 4000),
  away: run({{ [open]: 2 }}, 4000), plain: run({{}}, 4000) }}));
"""


@pytest.fixture(scope="module")
def browser():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is not installed")
    script = SCRIPT.format(
        module=(ROOT / "web" / "sim.js").as_uri(), data=str(WEB_DATA / "season.json")
    )
    out = subprocess.run(
        [node, "--input-type=module", "-e", script], capture_output=True, text=True, check=True
    )
    return json.loads(out.stdout)


@pytest.fixture(scope="module")
def published():
    return json.loads((WEB_DATA / "season.json").read_text(encoding="utf-8"))


def test_browser_agrees_with_python(browser, published):
    for club, js in zip(published["clubs"], browser["base"], strict=True):
        assert js["points"] == pytest.approx(club["points"], abs=0.15), club["name"]
        for stage in STAGES:
            assert js[stage] == pytest.approx(club[stage], abs=0.025), (club["name"], stage)


def test_picks_are_respected(browser, published):
    if browser["open"] < 0:
        pytest.skip("the league phase is over")
    match = published["matches"][browser["open"]]
    home = match["home"]
    assert (
        browser["home"][home]["points"]
        > browser["plain"][home]["points"]
        > browser["away"][home]["points"]
    )
    assert browser["home"][home]["points"] - browser["away"][home]["points"] == pytest.approx(
        3, abs=0.01
    )
