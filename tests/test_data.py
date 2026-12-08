from collections import Counter
from urllib.parse import unquote
import xml.etree.ElementTree as ET

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.data import fetcher, providers
from src.data.images import monogram
from src.data.models import Match, Player, Team, database


def test_offline_cache(tmp_path):
    db = tmp_path / "ucl.db"
    counts = fetcher.initialize(db)
    assert fetcher.initialize(db) == counts
    engine = database(db)
    with Session(engine) as session:
        teams = session.scalars(select(Team)).all()
        players = session.scalars(select(Player)).all()
        matches = session.scalars(select(Match)).all()
        assert tuple(map(len, (teams, players, matches))) == counts
        assert len(teams) == 36 and len(matches) == 144
        assert min(Counter(p.team_id for p in players).values()) >= 20
        assert all((fetcher.ROOT / t.crest_url.lstrip("/")).read_bytes().startswith(b"\x89PNG") for t in teams)
        assert all(p.photo_url or p.fallback_image_url.startswith("data:image/svg+xml,") for p in players)
        assert any(p.name == "Bukayo Saka" and p.availability == "out" for p in players)
        assert sum(m.status == "FINISHED" for m in matches) == 90
        assert all(m.home_goals is None and m.away_goals is None and m.kickoff_utc for m in matches if m.matchday > 5)
        clubs = {t.id: t.name for t in teams}
        played = {(m.matchday, clubs[m.home_team_id], clubs[m.away_team_id], m.home_goals, m.away_goals)
                  for m in matches if m.status == "FINISHED"}
        assert played == set(map(tuple, fetcher.read_json(fetcher.ROOT / "seasons.json")[-1]["matches"]))
    engine.dispose()


def test_failed_refresh_rolls_back(tmp_path, monkeypatch):
    db = tmp_path / "ucl.db"
    fetcher.initialize(db)
    teams, players, matches = fetcher.offline()
    teams[0]["name"] = "Replacement"
    monkeypatch.setattr(fetcher, "offline", lambda: (teams, players + [players[0]], matches))
    with pytest.raises(IntegrityError):
        fetcher.initialize(db)
    engine = database(db)
    with Session(engine) as session:
        assert session.get(Team, teams[0]["id"]).name == "AEK Athens"
    engine.dispose()


def test_incomplete_schedule_rejected():
    teams, players, matches = fetcher.offline()
    with pytest.raises(ValueError, match="schedule"):
        fetcher.validate(teams, players, matches[:-1])


def test_monogram_is_valid_svg():
    svg = ET.fromstring(unquote(monogram("< &").split(",", 1)[1]))
    assert svg[-1].text == "<&"


def test_football_data_adapter():
    def get(path, **params):
        if path.endswith("/matches"):
            return {"matches": [{"stage": "QUALIFICATION"}, {
                "stage": "LEAGUE_STAGE", "id": 7, "matchday": 1, "utcDate": "2026-09-08T19:00:00Z",
                "homeTeam": {"id": 1}, "awayTeam": {"id": 2}, "status": "FINISHED",
                "score": {"fullTime": {"home": 0, "away": 1}}}]}
        club = int(path.split("/")[-1])
        return {"name": str(club), "area": {"name": "England"}, "squad": [{"id": club, "name": "Player"}]}
    teams, players, matches = providers.football_data(get)
    assert len(teams) == len(players) == 2 and len(matches) == 1
    assert matches[0]["home_goals"] == 0 and matches[0]["away_goals"] == 1


def test_api_football_adapter():
    def get(path, **params):
        if path == "/fixtures":
            return {"response": [{"league": {"round": "Semi-finals"}}, {
                "league": {"round": "League Stage - 6"}, "fixture": {"id": 1, "date": "2026-12-08T21:00:00+01:00",
                "status": {"short": "NS"}}, "teams": {"home": {"id": 1}, "away": {"id": 2}},
                "goals": {"home": None, "away": None}}]}
        if path == "/teams":
            return {"response": [{"team": {"id": n, "name": str(n)}} for n in (1, 2, 3)]}
        return {"response": [{"players": [{"id": params["team"], "name": "Player", "number": 9}]}]}
    teams, players, matches = providers.api_football(get)
    assert len(teams) == len(players) == 2 and len(matches) == 1
    assert matches[0]["kickoff_utc"].hour == 20 and matches[0]["home_goals"] is None
