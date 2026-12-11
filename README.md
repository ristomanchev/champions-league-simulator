# Champions League simulator

[Kaggle notebook](https://www.kaggle.com/code/riste99/did-the-draw-decide-it-champions-league-26-27) ·
[Dataset](https://www.kaggle.com/datasets/riste99/uefa-club-competition-results-since-2020)

Who gets through in the 2026/27 Champions League, and how much did the draw matter? This project rates every club from
six years of results, plays the rest of the season 100,000 times, and compares the real draw with 2,000 others that
the rules allow.

![The app: every club's chances and the what-if panel](docs/app.png)

## What I found

Results up to 10 December 2026, after six of the eight matchdays.

- **The draw matters, but match luck matters more than five times as much.** Another draw moves a club's points by
  about 0.6. Playing the same matches again moves them by about 3.3.
- **Manchester City had the hardest draw.** 99.5% of the legal draws were kinder to them. Before the first match, it cut
  their chance of a top-eight place from 65% to 51%.
- **Arsenal are the favourites with 23%**, followed by Barcelona (13%), PSG (11%) and Manchester City (10%).

<details>
<summary>Who was helped by the draw (chart)</summary>

![Expected points won or lost through the draw, for all 36 clubs](docs/luck.png)

</details>

## Does it work?

Every forecast below uses only results from before the match. The settings were chosen on 2022/23 and 2023/24, and the
test covers the 486 Champions League matches played since then. Lower is better.

| | Log loss | Ranked probability score |
|---|---|---|
| **This model** | **0.906** | **0.197** |
| Same model, all leagues treated as equal | 0.930 | 0.204 |
| Usual shares of home wins, draws and away wins | 1.018 | 0.237 |

I also went back to the last two seasons and simulated them from five moments each. Before matchday 7, the error of the
top-8 and top-24 chances (Brier score) was 40% to 46% lower than when assuming that the table stays as it is.

**Where it is weak**

- Chances between 50% and 90% were a little too high in those two seasons.
- The chance of winning the trophy is hard to check. PSG won both seasons, and the model gave them only 2% and 4%
  before the first match.
- It knows results, not injuries, transfers or line-ups.
- I haven't compared it with bookmakers.

## Run it

You need [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
make setup    # install
make web      # open the app at http://localhost:8000
make update   # download new results and rebuild the forecast (about a minute)
make check    # lint and tests
```

The app is a static page. It runs its own copy of the simulator in the browser, so you can pick results for the
remaining matches and see the chances change. A test checks that the JavaScript and Python versions agree.

## How it works

1. **Data.** European matches come from Wikipedia, with all three competitions and the qualifying rounds. They show how
   leagues compare with each other. League matches from seven countries show how clubs compare inside a league.
2. **Club strength.** Goals follow a Poisson distribution with the Dixon-Coles correction. Each club has an attack and a
   defence that start from its country's average. Recent matches count more.
3. **Simulation.** Each simulated season uses a different plausible set of strengths, so the model's doubt is part of the
   result. The tie-breakers and the bracket follow the real rules. With the real scores as input, the code gives all 48
   official top-24 positions of the last two seasons and both champions.
4. **The draw.** Other legal draws are made by swapping opponents in the real one while keeping every rule.

| Folder | What is inside |
|---|---|
| [src/uclsim](src/uclsim) | Data, model, simulator, draw analysis and evaluation |
| [web](web) | The app |
| [kaggle](kaggle) | The Kaggle notebook and the description of the dataset |
| [tests](tests) | Tests, with the last two seasons as real examples |

## Kaggle

[The notebook](https://www.kaggle.com/code/riste99/did-the-draw-decide-it-champions-league-26-27) tells the story of the
draw step by step. It uses [a dataset](https://www.kaggle.com/datasets/riste99/uefa-club-competition-results-since-2020)
built from this repository: `make kaggle` writes the match results, the draw pots and a copy of the code to
`kaggle/dataset`.

## Data and licences

The code is under the [MIT licence](LICENSE). The data has its own licences:

- European matches and draw pots: [Wikipedia](https://en.wikipedia.org/), CC BY-SA 4.0. This includes the results in
  `web/data` and `tests/data`.
- League matches 2020/21 to 2022/23: [openfootball](https://github.com/openfootball/football.json), public domain.
- League matches since 2023/24:
  [Live European Football Match Results](https://www.kaggle.com/datasets/adrianjuliusaluoch/live-european-football-match-results),
  from football-data.org, CC BY-NC-SA 4.0. They are downloaded when you run `make update` and are not stored here.

This project has no connection with UEFA.
