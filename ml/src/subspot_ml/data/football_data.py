"""Load Premier League results and closing odds from football-data.co.uk."""

from __future__ import annotations

import os
import re
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from subspot_ml.data.teams import canonical_team

SITE = "https://football-data.co.uk/"
BASE_URL = f"{SITE}mmz4281"
# A season CSV is about 200 KB; anything far bigger is not what we asked for.
MAX_DOWNLOAD_BYTES = 5_000_000

# Pinnacle closing odds: the sharpest public benchmark for a forecast.
_CLOSING_COLUMNS = {"PSCH": "close_home", "PSCD": "close_draw", "PSCA": "close_away"}

COLUMNS = [
    "date",
    "home",
    "away",
    "home_goals",
    "away_goals",
    "result",
    "close_home",
    "close_draw",
    "close_away",
]


def season_url(season: str) -> str:
    """URL of one Premier League season's CSV, e.g. ``season_url("2425")``."""
    if not re.fullmatch(r"\d{4}", season) or (int(season[:2]) + 1) % 100 != int(season[2:]):
        raise ValueError(f"season must look like '2425' (2024-25), got {season!r}")
    return f"{BASE_URL}/{season}/E0.csv"


def _parse_dates(raw: pd.Series) -> pd.Series:
    four_digit = pd.to_datetime(raw, format="%d/%m/%Y", errors="coerce")
    two_digit = pd.to_datetime(raw, format="%d/%m/%y", errors="coerce")
    return four_digit.fillna(two_digit)


def load_matches(path: str | Path) -> pd.DataFrame:
    """Read one season CSV into canonical columns, sorted by date.

    Unplayed fixtures are dropped and every team name is canonicalized, so an
    unknown spelling raises ``UnknownTeamError`` instead of losing the match.
    """
    raw = pd.read_csv(path, encoding="latin-1")
    played = raw.dropna(subset=["FTHG", "FTAG"]).copy()

    home_goals = played["FTHG"].astype(int)
    away_goals = played["FTAG"].astype(int)
    result = np.select([home_goals > away_goals, home_goals < away_goals], ["H", "A"], default="D")

    df = pd.DataFrame(
        {
            "date": _parse_dates(played["Date"]),
            "home": played["HomeTeam"].map(canonical_team),
            "away": played["AwayTeam"].map(canonical_team),
            "home_goals": home_goals,
            "away_goals": away_goals,
            "result": result,
        }
    )
    for source, target in _CLOSING_COLUMNS.items():
        df[target] = played[source].astype(float) if source in played else np.nan

    return df.sort_values("date", kind="stable").reset_index(drop=True)[COLUMNS]


def download(url: str, path: Path, timeout: float = 30.0, site: str = SITE) -> None:
    """Fetch ``url`` from ``site`` (football-data.co.uk by default) into ``path``, all or nothing.

    The body goes to a temporary file that replaces ``path`` only once the whole response has
    arrived, so an interrupted download never leaves a truncated CSV that later runs treat as
    cached. Redirects away from the site (including to plain HTTP) and oversized responses raise.
    """
    if not url.startswith(site):
        raise ValueError(f"refusing to download from outside {site}: {url}")
    with urllib.request.urlopen(url, timeout=timeout) as response:
        if not response.geturl().startswith(site):
            raise ValueError(f"{url} redirected outside {site}: {response.geturl()}")
        body = response.read(MAX_DOWNLOAD_BYTES + 1)
    if len(body) > MAX_DOWNLOAD_BYTES:
        raise ValueError(f"{url} is larger than {MAX_DOWNLOAD_BYTES} bytes")
    partial = path.with_name(path.name + ".part")
    partial.write_bytes(body)
    os.replace(partial, path)
