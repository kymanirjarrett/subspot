from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from subspot_ml.data import football_data
from subspot_ml.data.openfootball import (
    COMMIT,
    SITE,
    check_join,
    load_goal_timelines,
    parse_season,
    timeline_url,
)
from subspot_ml.data.teams import UnknownTeamError

# Lines copied from openfootball's 2025-26 file, trimmed to five matches. The January date has
# no year, so it also checks the season rolls into 2026.
SAMPLE = """= England | Premier League 2025/26

# Teams    20

▪ Regular Season - 1
Fri Aug 15 2025
  19:00   Liverpool  4-2 (1-0)  Bournemouth
                  (Hugo EKITIKE 37', Cody GAKPO 49', Federico Chiesa 88', MOHAMED SALAH 90+4';
                   Antoine SEMENYO 64', 76')
Sat Aug 16
  12:30   Aston Villa  0-0 (0-0)  Newcastle United
  15:00   Brighton & Hove Albion  1-1 (0-0)  Fulham
                  (Matt ORILEY 55'(p); RODRIGO MUNIZ 45+2'(og))
Sun Aug 17
  16:30   Manchester United  0-1 (0-1)  Arsenal
                  (Riccardo Calafiori 13')

▪ Regular Season - 21
Sat Jan 3
  15:00   Chelsea FC  2-0 (1-0)  Wolverhampton Wanderers
                  (Cole PALMER 20', 61')
"""

RESULTS_CSV = """Date,HomeTeam,AwayTeam,FTHG,FTAG
15/08/2025,Liverpool,Bournemouth,4,2
16/08/2025,Aston Villa,Newcastle,0,0
16/08/2025,Brighton,Fulham,1,1
17/08/2025,Man United,Arsenal,0,1
03/01/2026,Chelsea,Wolves,2,0
"""


def test_parse_season_reads_matches_and_goals() -> None:
    matches, goals = parse_season(SAMPLE)
    assert len(matches) == 5
    assert matches["date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2025-08-15",
        "2025-08-16",
        "2025-08-16",
        "2025-08-17",
        "2026-01-03",
    ]
    assert matches.loc[2, ["home", "away"]].tolist() == ["brighton", "fulham"]
    assert len(goals) == 4 + 2 + 2 + 1 + 2

    liverpool = goals[goals["home"] == "liverpool"]
    assert liverpool["side"].tolist() == ["home"] * 4 + ["away"] * 2
    assert liverpool["minute"].tolist() == [37, 49, 88, 90, 64, 76]
    assert liverpool["stoppage"].tolist() == [0, 0, 0, 4, 0, 0]

    # The own goal is listed, and counted, under the side credited with it.
    own_goal = goals[goals["own_goal"]].iloc[0]
    assert (own_goal["side"], own_goal["minute"], own_goal["stoppage"]) == ("away", 45, 2)

    # One scorer and no semicolon: the goal goes to the side the score credits.
    assert goals[goals["home"] == "man_united"]["side"].tolist() == ["away"]


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("Chelsea FC  2-0 (1-0)", "Chelsea FC  3-0 (1-0)", "score 3-0 but scorers give 2-0"),
        ("                  (Cole PALMER 20', 61')\n", "", "score 2-0 but scorers give 0-0"),
        ("(Riccardo Calafiori 13')", "(Riccardo Calafiori 13'; X 5')", "score 0-1 but scorers"),
        ("(Matt ORILEY 55'(p); ", "(Matt ORILEY 55'(p), ", "do not say which side"),
    ],
)
def test_parse_season_rejects_scorers_that_disagree_with_the_score(
    old: str, new: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message.replace("(", r"\(")):
        parse_season(SAMPLE.replace(old, new))


def test_parse_season_rejects_unknown_teams_and_missing_header() -> None:
    with pytest.raises(UnknownTeamError, match="Atletico"):
        parse_season(SAMPLE.replace("Aston Villa", "Atletico"))
    with pytest.raises(ValueError, match="header"):
        parse_season(SAMPLE.replace("= England | Premier League 2025/26", ""))


def _results(tmp_path: Path, csv: str = RESULTS_CSV) -> pd.DataFrame:
    path = tmp_path / "2526.csv"
    path.write_text(csv)
    return football_data.load_matches(path)[["date", "home", "away", "home_goals", "away_goals"]]


def test_check_join_passes_when_sources_agree(tmp_path: Path) -> None:
    check_join(parse_season(SAMPLE)[0], _results(tmp_path))


@pytest.mark.parametrize(
    ("csv", "message"),
    [
        (
            RESULTS_CSV.replace("03/01/2026,Chelsea,Wolves,2,0\n", ""),
            "chelsea v wolves only in openfootball",
        ),
        (RESULTS_CSV + "04/01/2026,Everton,Leeds,1,0\n", "everton v leeds only in football-data"),
        (
            RESULTS_CSV.replace("Brighton,Fulham,1,1", "Brighton,Fulham,2,1"),
            "openfootball 1-1, football-data 2-1",
        ),
    ],
)
def test_check_join_fails_loudly(tmp_path: Path, csv: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        check_join(parse_season(SAMPLE)[0], _results(tmp_path, csv))


def test_load_goal_timelines_reads_the_cache_without_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("tried to download")

    monkeypatch.setattr(football_data.urllib.request, "urlopen", no_network)
    (tmp_path / "openfootball").mkdir()
    (tmp_path / "openfootball" / f"{COMMIT[:7]}-2025-26.txt").write_text(SAMPLE)
    (tmp_path / "2526.csv").write_text(RESULTS_CSV)
    assert len(load_goal_timelines(tmp_path)) == 11


def test_timeline_url_is_pinned_and_downloads_only_from_its_site(tmp_path: Path) -> None:
    assert timeline_url() == f"{SITE}{COMMIT}/2025-26/1-premierleague.txt"
    # football_data.download still refuses any site but its own unless told otherwise.
    with pytest.raises(ValueError, match="outside"):
        football_data.download(timeline_url(), tmp_path / "x.txt")
