"""Command line: ``uclsim update`` refreshes the data and rebuilds the web app's files."""

from __future__ import annotations

import argparse
import logging

from uclsim import backtest, dataset, evaluate, export, kaggle


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="uclsim", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    update = sub.add_parser("update", help="download new results and rebuild the forecast")
    update.add_argument("--offline", action="store_true", help="use the data already downloaded")
    update.add_argument("--only", choices=["season", "luck", "quality"], help="rebuild one part")
    sub.add_parser("kaggle", help="rebuild the Kaggle dataset folder from the downloaded data")
    sub.add_parser("tune", help="grid search on the tuning seasons (takes a few minutes)")
    sub.add_parser("backtest", help="score past forecasts")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.command == "update":
        matches = dataset.load(rebuild=True, refresh=not args.offline)
        logging.info("%d matches, results before %s", len(matches), export.as_of(matches).date())
        if args.only in (None, "season"):
            table = export.export_season(matches)
            cols = ["club", "exp_points", "top8", "top24", "semi", "winner"]
            print(table[cols].to_string(index=False))
        if args.only in (None, "luck"):
            export.export_luck(matches)
        if args.only in (None, "quality"):
            export.export_quality(matches)
    elif args.command == "kaggle":
        for name, rows in kaggle.build(dataset.load()).items():
            print(f"{name}.csv: {rows:,} rows")
    elif args.command == "tune":
        print(evaluate.tune(dataset.load()).to_string())
    else:
        matches = dataset.load()
        scores, _ = evaluate.compare(matches)
        print(scores.round(4).to_string(index=False))
        results = backtest.run(matches)
        print(backtest.skill(results).round(4).to_string())
        print(backtest.reliability(results).round(3).to_string())


if __name__ == "__main__":
    main()
