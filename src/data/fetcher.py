"""Initialize the 2026/27 Champions League SQLite cache."""
import argparse
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
import json
import os
from pathlib import Path
import unicodedata

from dotenv import dotenv_values
from sqlalchemy import delete
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.orm import Session

from . import providers
from .models import Appearance, Base, CacheInfo, DetailFixture, HistoricalMatch, Match, Player, ProviderPlayer, Team, database

ROOT = Path(__file__).resolve().parents[2]
SEED = Path(__file__).with_name("seed")
DEFAULT_DB = ROOT / "instance" / "ucl.sqlite3"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def name_key(name):
    return "".join(c for c in unicodedata.normalize("NFKD", name.casefold()) if c.isalnum())


def offline():
    clubs = read_json(SEED / "clubs.json")
    report = read_json(ROOT / "player_availability.json")
    teams, players, matches = [], [], []
    for club in clubs:
        roster = club.pop("squad")
        club.pop("url")
        club["source"] = "uefa-seed"
        club["crest_url"] = f"/static/crests/{club['id']}.png"
        teams.append(club)
        reports = {name_key(r["player"]): r for r in report["clubs"][club["name"]]}
        for number, name, short, position, nation, age, goals in roster:
            row = dict(id=club["id"] * 1000 + number, team_id=club["id"], name=name,
                       jersey_number=number, position=position, nationality=nation, age=age, goals=goals)
            status = reports.get(name_key(short)) or reports.get(name_key(name))
            if club["name"] == "Barcelona" and name == "Xavi Espart":
                status = reports.get("espart")
            if status:
                row.update(availability=status["status"], availability_reason=status["reason"],
                           availability_date=date.fromisoformat(report["as_of"]))
            players.append(row)
    ids = {t["name"]: t["id"] for t in teams}
    for index, (day, played, home, away, x, y, cet) in enumerate(read_json(SEED / "fixtures.json"), 1):
        kickoff = datetime.fromisoformat(f"{played}T{cet}") - timedelta(hours=1) if cet else None
        matches.append(dict(id=index, season=2026, matchday=day, match_date=date.fromisoformat(played),
                            kickoff_utc=kickoff, home_team_id=ids[home], away_team_id=ids[away],
                            status="FINISHED" if x is not None else "SCHEDULED", home_goals=x, away_goals=y))
    return teams, players, matches


def validate(teams, players, matches):
    ids = {t["id"] for t in teams}
    if len(teams) != 36 or len(ids) != 36 or {p["team_id"] for p in players} != ids:
        raise ValueError("Expected 36 distinct league-phase clubs with squads")
    rounds, opponents, homes = defaultdict(list), defaultdict(set), Counter()
    for m in matches:
        home, away = m["home_team_id"], m["away_team_id"]
        rounds[m["matchday"]].extend([home, away])
        opponents[home].add(away)
        opponents[away].add(home)
        homes[home] += 1
        finished = m["status"] == "FINISHED"
        for score in (m["home_goals"], m["away_goals"]):
            if (score is not None) != finished or (finished and score < 0):
                raise ValueError("Fixture has an inconsistent score")
    if (set(rounds) != set(range(1, 9)) or any(len(r) != 36 or set(r) != ids for r in rounds.values())
            or any(len(opponents[t]) != 8 or homes[t] != 4 for t in ids)):
        raise ValueError("Incomplete or inconsistent league-phase schedule")


def load_history(session):
    rows = [dict(season=s, matchday=rd, match_date=date.fromisoformat(day), home=h, away=a,
                 home_goals=x, away_goals=y)
            for s, rd, day, h, a, x, y in read_json(SEED / "history.json")]
    stmt = insert(HistoricalMatch.__table__)
    session.execute(stmt.on_conflict_do_update(
        index_elements=["season", "home", "away"],
        set_={k: getattr(stmt.excluded, k) for k in ("matchday", "match_date", "home_goals", "away_goals")}), rows)


def initialize(path=DEFAULT_DB, *, key=None, provider="football-data"):
    if key:
        adapters = {"football-data": providers.football_data, "api-football": providers.api_football}
        if provider not in adapters:
            raise ValueError("FOOTBALL_PROVIDER must be football-data or api-football")
        rows = adapters[provider](providers.client(provider, key))
    else:
        rows = offline()
    validate(*rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = database(path)
    try:
        Base.metadata.create_all(engine)
        with Session(engine) as session, session.begin():
            load_history(session)
            for model in (Appearance, DetailFixture, ProviderPlayer, Match, Player, Team):
                session.execute(delete(model))
            for model, records in zip((Team, Player, Match), rows):
                session.add_all(model(**r) for r in records)
                session.flush()
            session.merge(CacheInfo(id=1,provider=provider if key else "offline",
                                    synced_at=datetime.now(timezone.utc).isoformat()))
    finally:
        engine.dispose()
    return tuple(map(len, rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", required=True, action="store_true")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    args = parser.parse_args()
    config = {**dotenv_values(ROOT / ".env"), **os.environ}
    provider = config.get("DATA_PROVIDER") or config.get("FOOTBALL_PROVIDER") or "football-data"
    key = (config.get("API_FOOTBALL_KEY") if provider=="api-football" else None) or config.get("FOOTBALL_API_KEY")
    teams, players, matches = initialize(args.db, key=key, provider=provider)
    print(f"{args.db} ({provider if key else 'offline UEFA snapshot'}): "
          f"{teams} teams, {players} players, {matches} fixtures")


if __name__ == "__main__":
    main()
