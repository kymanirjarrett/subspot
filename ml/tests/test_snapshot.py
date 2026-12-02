from pathlib import Path

import pandas as pd
import pytest

from subspot_ml.snapshot import (
    build_snapshot,
    league_table,
    remaining_fixtures,
    upcoming_fixtures,
)

PLAYED = pd.DataFrame(
    {
        "home": ["arsenal", "chelsea", "arsenal"],
        "away": ["chelsea", "everton", "everton"],
        "home_goals": [2, 1, 0],
        "away_goals": [0, 1, 3],
    }
)
TEAMS = ["arsenal", "chelsea", "everton"]


def test_league_table_counts_points_and_goals() -> None:
    table = {row["id"]: row for row in league_table(PLAYED, TEAMS)}
    assert table["arsenal"] == {
        "id": "arsenal",
        "played": 2,
        "points": 3,
        "goalsFor": 2,
        "goalsAgainst": 3,
    }
    assert table["everton"]["points"] == 4  # a draw and a win


def test_remaining_fixtures_are_the_unplayed_ordered_pairs() -> None:
    remaining = remaining_fixtures(PLAYED, TEAMS)
    # 3 teams play 6 ordered pairs in a double round robin; 3 are done.
    assert len(remaining) == 3
    assert {"home": "chelsea", "away": "arsenal"} in remaining
    assert {"home": "arsenal", "away": "chelsea"} not in remaining


def test_upcoming_fixtures_keep_only_the_premier_league(tmp_path: Path) -> None:
    path = tmp_path / "fixtures.csv"
    path.write_text(
        "﻿Div,Date,Time,HomeTeam,AwayTeam\n"
        "E0,02/12/2026,20:15,Chelsea,Arsenal\n"
        "E2,01/12/2026,19:45,Barnsley,Wycombe\n"
        "E0,01/12/2026,20:00,Everton,Chelsea\n",
        encoding="utf-8",
    )
    fixtures = upcoming_fixtures(path, TEAMS)
    assert [f["home"] for f in fixtures] == ["everton", "chelsea"]  # soonest first
    assert fixtures[0]["kickoff"] == "2026-12-01T20:00:00"


def test_upcoming_fixture_with_a_team_outside_the_season_raises(tmp_path: Path) -> None:
    path = tmp_path / "fixtures.csv"
    path.write_text("Div,Date,Time,HomeTeam,AwayTeam\nE0,02/12/2026,20:15,Chelsea,Leeds\n")
    with pytest.raises(ValueError, match="leeds"):
        upcoming_fixtures(path, TEAMS)


# Twenty real club names (canonical_team must know them), in football-data's spelling.
CLUBS = [
    "Arsenal",
    "Aston Villa",
    "Bournemouth",
    "Brentford",
    "Brighton",
    "Burnley",
    "Chelsea",
    "Crystal Palace",
    "Everton",
    "Fulham",
    "Leeds",
    "Liverpool",
    "Man City",
    "Man United",
    "Newcastle",
    "Nott'm Forest",
    "Sunderland",
    "Tottenham",
    "West Ham",
    "Wolves",
]


def _season_csv(path: Path, clubs: list[str]) -> Path:
    """One round of played matches: club i hosts club i + half, so the second half only travel."""
    half = len(clubs) // 2
    rows = [f"16/08/2026,{clubs[i]},{clubs[i + half]},1,0" for i in range(half)]
    path.write_text("Date,HomeTeam,AwayTeam,FTHG,FTAG\n" + "\n".join(rows) + "\n")
    return path


def _fixtures_csv(path: Path) -> Path:
    path.write_text("Div,Date,Time,HomeTeam,AwayTeam\nE0,02/12/2026,20:15,Chelsea,Arsenal\n")
    return path


def test_build_snapshot_names_sides_that_have_only_played_away(tmp_path: Path) -> None:
    snapshot, played = build_snapshot(
        _season_csv(tmp_path / "s.csv", CLUBS), _fixtures_csv(tmp_path / "f.csv")
    )
    names = {row["id"]: row["name"] for row in snapshot["table"]}
    assert len(names) == 20
    assert names["wolves"] == "Wolves"  # Wolves have only played away
    assert len(played) == 10
    assert len(snapshot["remaining"]) == 380 - 10


def test_build_snapshot_rejects_a_season_without_20_teams(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="expected 20 teams"):
        build_snapshot(
            _season_csv(tmp_path / "s.csv", CLUBS[:18]), _fixtures_csv(tmp_path / "f.csv")
        )
