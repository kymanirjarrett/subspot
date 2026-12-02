"""League tables built from match results."""

from __future__ import annotations

import pandas as pd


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
