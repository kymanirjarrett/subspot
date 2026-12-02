from __future__ import annotations

from pathlib import Path

import pytest

from subspot_ml.data import football_data
from subspot_ml.data.football_data import download, load_matches, season_url
from subspot_ml.data.teams import UnknownTeamError


def test_load_matches_canonicalizes_and_drops_unplayed(sample_csv: Path) -> None:
    df = load_matches(sample_csv)
    assert len(df) == 7  # the unplayed Liverpool v Arsenal row is dropped
    assert df.loc[0, "home"] == "man_united"
    assert list(df["result"][:2]) == ["H", "A"]
    assert df["date"].is_monotonic_increasing


def test_closing_odds_are_kept(sample_csv: Path) -> None:
    df = load_matches(sample_csv)
    assert df.loc[0, ["close_home", "close_draw", "close_away"]].tolist() == [1.62, 4.10, 5.40]


def test_unknown_team_in_source_raises(tmp_path: Path) -> None:
    path = tmp_path / "bad.csv"
    path.write_text("Date,HomeTeam,AwayTeam,FTHG,FTAG\n16/08/2024,Arsenal,Atletico,1,0\n")
    with pytest.raises(UnknownTeamError, match="Atletico"):
        load_matches(path)


def test_season_url() -> None:
    assert season_url("2425").endswith("/mmz4281/2425/E0.csv")
    assert season_url("2425").startswith("https://football-data.co.uk/")
    assert season_url("9900").endswith("/9900/E0.csv")  # 1999-00 wraps the century
    for bad in ("2024-25", "2526x", "24a5", "2427", "2524"):
        with pytest.raises(ValueError):
            season_url(bad)


class _Response:
    """Stands in for urlopen's response: a body and the final URL after redirects."""

    def __init__(self, body: bytes, final_url: str) -> None:
        self.body, self.final_url = body, final_url

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def geturl(self) -> str:
        return self.final_url

    def read(self, limit: int) -> bytes:
        return self.body[:limit]


def _serve(monkeypatch: pytest.MonkeyPatch, body: bytes, final_url: str | None = None) -> None:
    def urlopen(url: str, timeout: float) -> _Response:
        assert timeout > 0
        return _Response(body, final_url or url)

    monkeypatch.setattr(football_data.urllib.request, "urlopen", urlopen)


def test_download_writes_the_whole_body(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, b"Date,HomeTeam\n")
    path = tmp_path / "2425.csv"
    download(season_url("2425"), path)
    assert path.read_bytes() == b"Date,HomeTeam\n"
    assert list(tmp_path.iterdir()) == [path]  # no .part file left behind


def test_download_rejects_a_redirect_off_site(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve(monkeypatch, b"poisoned", final_url="http://football-data.co.uk/mmz4281/2425/E0.csv")
    path = tmp_path / "2425.csv"
    with pytest.raises(ValueError, match="redirected"):
        download(season_url("2425"), path)
    assert not path.exists()


def test_download_rejects_oversized_and_off_site_urls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve(monkeypatch, b"x" * (football_data.MAX_DOWNLOAD_BYTES + 1))
    path = tmp_path / "2425.csv"
    with pytest.raises(ValueError, match="larger"):
        download(season_url("2425"), path)
    assert not path.exists()
    with pytest.raises(ValueError, match="outside"):
        download("https://example.com/E0.csv", path)
