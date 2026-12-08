"""Load Premier League goal timelines from openfootball/england.

openfootball (https://github.com/openfootball/england) is public domain (CC0). Its season files
list each match on one line, followed by the scorers in parentheses, home side first:

    15:00   Brighton & Hove Albion  1-1 (0-0)  Fulham
                  (Matt ORILEY 55'(p); RODRIGO MUNIZ 90+7')

A semicolon separates home goals from away goals. When only one side scored there is no
semicolon, and the goals belong to whichever side the score credits. Own goals carry ``(og)``
and are listed under the side credited with the goal, so they need no special handling.

Stoppage time is written as ``90+4'`` (or ``45+2'`` before half-time). Each goal keeps the
regulation minute (90 or 45) in ``minute`` and the added minutes in ``stoppage``; a model on a
90-minute clock treats stoppage goals as scored at the end of the half.

Only 2025-26 has scorers for every match. Earlier seasons list scores alone, so they cannot be
used here, and a match with goals but no scorer list raises rather than being dropped.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from subspot_ml.data.football_data import download, load_matches
from subspot_ml.data.football_data import season_url as results_url
from subspot_ml.data.teams import canonical_team

SITE = "https://raw.githubusercontent.com/openfootball/england/"
# Pinned so a later correction upstream cannot silently change results; bump it deliberately.
COMMIT = "c889666310d4b0197d5e74a3a2d0946b78473fbc"
SEASON = "2025-26"
DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "raw"

MATCH_COLUMNS = ["date", "home", "away", "home_goals", "away_goals"]
GOAL_COLUMNS = ["date", "home", "away", "side", "minute", "stoppage", "own_goal"]

_HEADER = re.compile(r"^=.*?(\d{4})/\d{2}\s*$")
_DATE = re.compile(r"^(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun) (\w{3}) (\d{1,2})(?: (\d{4}))?\s*$")
_MATCH = re.compile(
    r"^\s+(?:\d{1,2}:\d{2}\s+)?(?P<home>\S.*?)\s{2,}(?P<hg>\d+)-(?P<ag>\d+)"
    r"(?: \(\d+-\d+\))?\s{2,}(?P<away>\S.*?)\s*$"
)
_GOAL = re.compile(r"(\d+)(?:\+(\d+))?'((?:\([a-z]+\))*)")


def timeline_url(season: str = SEASON, commit: str = COMMIT) -> str:
    """URL of one season's Premier League file at a pinned commit."""
    return f"{SITE}{commit}/{season}/1-premierleague.txt"


def _goals(block: str, home_goals: int, away_goals: int) -> list[tuple[str, int, int, bool]]:
    sides = block.strip()[1:-1].split(";")
    if len(sides) == 1:
        if home_goals and away_goals:
            raise ValueError(f"scorers {block!r} do not say which side scored")
        sides = [sides[0], ""] if home_goals else ["", sides[0]]
    if len(sides) != 2:
        raise ValueError(f"scorers {block!r} have more than one ';'")
    return [
        (side, int(m[1]), int(m[2] or 0), "(og)" in m[3])
        for side, text in zip(("home", "away"), sides, strict=True)
        for m in _GOAL.finditer(text)
    ]


def parse_season(text: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse one season file into (matches, goals), checking every match's goals add up."""
    lines = text.splitlines()
    header = next((_HEADER.match(line) for line in lines if line.startswith("=")), None)
    if header is None:
        raise ValueError("no '= ... 2025/26' header to read the season from")
    start_year = int(header[1])

    matches, goals, date, i = [], [], None, 0
    while i < len(lines):
        line = lines[i]
        i += 1
        if found := _DATE.match(line):
            day = pd.to_datetime(f"{found[2]} {found[1]} {start_year}", format="%d %b %Y")
            # A season runs August to May: months before August belong to the next year.
            year = int(found[3]) if found[3] else start_year + (day.month < 8)
            date = day.replace(year=year)
            continue
        found = _MATCH.match(line)
        if found is None:
            continue
        if date is None:
            raise ValueError(f"match before any date line: {line.strip()!r}")
        home, away = canonical_team(found["home"]), canonical_team(found["away"])
        hg, ag = int(found["hg"]), int(found["ag"])

        # The scorer list may span lines and contains "(og)", so read until the parens balance.
        block = ""
        if i < len(lines) and lines[i].lstrip().startswith("("):
            while i < len(lines):
                block += " " + lines[i].strip()
                i += 1
                if block.count("(") == block.count(")"):
                    break
        scored = _goals(block, hg, ag) if block else []
        counts = (sum(g[0] == "home" for g in scored), sum(g[0] == "away" for g in scored))
        if counts != (hg, ag):
            raise ValueError(
                f"{date:%Y-%m-%d} {home} v {away}: score {hg}-{ag} but scorers give "
                f"{counts[0]}-{counts[1]}"
            )
        matches.append((date, home, away, hg, ag))
        goals.extend((date, home, away, *goal) for goal in scored)

    return pd.DataFrame(matches, columns=MATCH_COLUMNS), pd.DataFrame(goals, columns=GOAL_COLUMNS)


def check_join(timelines: pd.DataFrame, results: pd.DataFrame) -> None:
    """Raise unless both sources hold the same matches with the same full-time scores.

    ``timelines`` is ``parse_season``'s matches, ``results`` football-data.co.uk's for the same
    season. Joining on (date, home, away) catches a renamed team or a moved fixture.
    """
    keys = ["date", "home", "away"]
    joined = timelines.merge(
        results, on=keys, how="outer", indicator="source", suffixes=("", "_fd")
    )
    problems = [
        f"{row.date:%Y-%m-%d} {row.home} v {row.away} only in "
        + ("openfootball" if row.source == "left_only" else "football-data")
        for row in joined[joined["source"] != "both"].itertuples()
    ]
    both = joined[joined["source"] == "both"]
    wrong = both[
        (both["home_goals"] != both["home_goals_fd"])
        | (both["away_goals"] != both["away_goals_fd"])
    ]
    problems += [
        f"{row.date:%Y-%m-%d} {row.home} v {row.away}: openfootball "
        f"{row.home_goals}-{row.away_goals}, football-data {row.home_goals_fd}-{row.away_goals_fd}"
        for row in wrong.itertuples()
    ]
    if problems:
        raise ValueError(f"{len(problems)} matches disagree:\n" + "\n".join(problems))


def load_goal_timelines(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Every 2025-26 goal, checked against football-data.co.uk, downloading what isn't cached."""
    cache = data_dir / "openfootball"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{COMMIT[:7]}-{SEASON}.txt"
    if not path.exists():
        download(timeline_url(), path, site=SITE)
    matches, goals = parse_season(path.read_text(encoding="utf-8"))

    results_csv = data_dir / "2526.csv"
    if not results_csv.exists():
        download(results_url("2526"), results_csv)
    check_join(matches, load_matches(results_csv)[MATCH_COLUMNS])
    return goals


def main() -> None:
    goals = load_goal_timelines()
    matches = goals.groupby(["date", "home", "away"]).ngroups
    print(f"{len(goals)} goals in {matches} scoring matches; join with football-data.co.uk passed")


if __name__ == "__main__":
    main()
