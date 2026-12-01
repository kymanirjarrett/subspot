from pathlib import Path

import pandas as pd
import pytest

from subspot_ml.snapshot import league_table, remaining_fixtures, upcoming_fixtures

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
