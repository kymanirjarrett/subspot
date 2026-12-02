"""Bundle the current season into the iOS app: the Core ML model and ``season.json``.

    python -m subspot_ml.snapshot

The app has no server, so everything it shows comes from this snapshot:

1. Downloads the current season's results and football-data's upcoming fixtures (always fresh;
   the previous two seasons come from the ``ml/data/raw`` cache).
2. Retrains the PyTorch model on the latest two years, current season included, so promoted
   sides have ratings, and exports it to ``ios/Subspot/Resources/GoalRates.mlpackage``.
3. Writes ``ios/Subspot/Resources/season.json``: the current table, every remaining fixture (in a
   double round robin each ordered pair meets once) and the dated upcoming fixtures.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
from pathlib import Path

import pandas as pd

from subspot_ml.backtest import REPO_ROOT, TRAIN_WINDOW, load_seasons
from subspot_ml.data.football_data import SITE, download, load_matches, season_url
from subspot_ml.data.teams import canonical_team
from subspot_ml.export_coreml import to_coreml
from subspot_ml.models.neural import NeuralGoals

CURRENT_SEASON = "2627"
HISTORY = ("2425", "2526")
FIXTURES_URL = f"{SITE}fixtures.csv"
# Chosen on 2020-21 by `python -m subspot_ml.train` (see the README's PyTorch results).
MODEL_SETTINGS = {"dim": 1, "l2": 10.0, "xi": 0.003}
APP_RESOURCES = REPO_ROOT / "ios" / "Subspot" / "Resources"


def league_table(played: pd.DataFrame, teams: list[str]) -> list[dict]:
    """Points, goals and games played per team, from the season's results."""
    rows = {t: {"id": t, "played": 0, "points": 0, "goalsFor": 0, "goalsAgainst": 0} for t in teams}
    for m in played.itertuples():
        for team, scored, conceded in (
            (m.home, m.home_goals, m.away_goals),
            (m.away, m.away_goals, m.home_goals),
        ):
            row = rows[team]
            row["played"] += 1
            row["goalsFor"] += int(scored)
            row["goalsAgainst"] += int(conceded)
            row["points"] += 3 if scored > conceded else 1 if scored == conceded else 0
    return [rows[t] for t in teams]


def remaining_fixtures(played: pd.DataFrame, teams: list[str]) -> list[dict]:
    """Every ordered (home, away) pair that has not been played yet."""
    done = set(zip(played["home"], played["away"], strict=True))
    return [
        {"home": h, "away": a} for h, a in itertools.permutations(teams, 2) if (h, a) not in done
    ]


def upcoming_fixtures(path: Path, teams: list[str]) -> list[dict]:
    """football-data's next fixtures for the Premier League (division E0), soonest first."""
    raw = pd.read_csv(path, encoding="utf-8-sig")  # the file starts with a byte-order mark
    raw = raw[raw["Div"] == "E0"]
    dates = pd.to_datetime(raw["Date"] + " " + raw["Time"], format="%d/%m/%Y %H:%M")
    fixtures = [
        {"kickoff": d.isoformat(), "home": canonical_team(h), "away": canonical_team(a)}
        for d, h, a in zip(dates, raw["HomeTeam"], raw["AwayTeam"], strict=True)
    ]
    unknown = {f[side] for f in fixtures for side in ("home", "away")} - set(teams)
    if unknown:
        raise ValueError(f"upcoming fixtures name teams outside this season: {sorted(unknown)}")
    return sorted(fixtures, key=lambda f: f["kickoff"])


def build_snapshot(current_csv: Path, fixtures_csv: Path) -> tuple[dict, pd.DataFrame]:
    """The ``season.json`` contents and the season's played matches, from the downloaded CSVs."""
    played = load_matches(current_csv)
    raw = pd.read_csv(current_csv, encoding="latin-1")
    # Both columns, so a side that has only played away so far still gets its display name.
    sources = pd.concat([raw["HomeTeam"], raw["AwayTeam"]]).dropna()
    names = dict(zip(sources.map(canonical_team), sources, strict=True))
    teams = sorted(set(played["home"]) | set(played["away"]))
    if len(teams) != 20:
        raise ValueError(f"expected 20 teams in {CURRENT_SEASON}, found {len(teams)}")

    table = league_table(played, teams)
    for row in table:
        row["name"] = names[row["id"]]
    snapshot = {
        "asOf": str(pd.to_datetime(played["date"]).max().date()),
        "season": f"20{CURRENT_SEASON[:2]}-{CURRENT_SEASON[2:]}",
        "table": table,
        "remaining": remaining_fixtures(played, teams),
        "upcoming": upcoming_fixtures(fixtures_csv, teams),
    }
    return snapshot, played


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "ml" / "data" / "raw")
    parser.add_argument("--out-dir", type=Path, default=APP_RESOURCES)
    args = parser.parse_args(argv)

    current_csv = args.data_dir / f"{CURRENT_SEASON}.csv"
    fixtures_csv = args.data_dir / "fixtures.csv"
    args.data_dir.mkdir(parents=True, exist_ok=True)
    download(season_url(CURRENT_SEASON), current_csv)
    download(FIXTURES_URL, fixtures_csv)

    # Everything that can fail runs before anything is written, so a failed run never leaves a
    # new model next to an old season.json (their team lists must match).
    snapshot, played = build_snapshot(current_csv, fixtures_csv)
    history = load_seasons(args.data_dir, HISTORY)
    matches = pd.concat([history, played.assign(season=CURRENT_SEASON)], ignore_index=True)
    dates = pd.to_datetime(matches["date"])
    model = NeuralGoals(**MODEL_SETTINGS).fit(matches[dates >= dates.max() - TRAIN_WINDOW])
    mlmodel = to_coreml(model)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Stage both files next to their destinations (coremltools wants the .mlpackage suffix),
    # then swap them in together.
    staging = args.out_dir / ".staging"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir()
    mlmodel.save(str(staging / "GoalRates.mlpackage"))
    (staging / "season.json").write_text(json.dumps(snapshot, indent=2) + "\n")
    shutil.rmtree(args.out_dir / "GoalRates.mlpackage", ignore_errors=True)
    os.replace(staging / "GoalRates.mlpackage", args.out_dir / "GoalRates.mlpackage")
    os.replace(staging / "season.json", args.out_dir / "season.json")
    staging.rmdir()
    print(
        f"Snapshot as of {snapshot['asOf']}: {len(played)} played, "
        f"{len(snapshot['remaining'])} remaining, {len(snapshot['upcoming'])} upcoming"
    )


if __name__ == "__main__":
    main()
