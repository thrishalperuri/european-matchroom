"""Refresh a staged SQLite snapshot, train, simulate, then publish one generation."""
import argparse
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sqlite3
from uuid import uuid4

from dotenv import dotenv_values
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.data import providers
from src.data.fetcher import DEFAULT_DB, ROOT, name_key
from src.data.models import Appearance, Base, DetailFixture, Match, Player, ProviderPlayer, database
from src.models.simulate import ARTIFACTS, simulate
from src.models.train import train


class SyncBusy(RuntimeError):
    pass


def settings():
    return {**dotenv_values(ROOT / ".env"), **os.environ}


def active(state, initial_db, initial_artifacts):
    pointer = Path(state)/"active.json"
    if pointer.exists():
        meta = json.loads(pointer.read_text(encoding="utf-8"))
        folder = pointer.parent/meta["generation"]
        return folder/"ucl.sqlite3", folder/"artifacts", meta
    db = Path(initial_db)
    # The seed has date precision for its football data. File time records cache creation/update.
    stamp = datetime.fromtimestamp(db.stat().st_mtime, timezone.utc).isoformat() if db.exists() else None
    provider=None
    if db.exists():
        with closing(sqlite3.connect(db.resolve().as_uri()+"?mode=ro",uri=True)) as conn:
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='cache_info'").fetchone():
                row=conn.execute("SELECT provider,synced_at FROM cache_info WHERE id=1").fetchone()
                if row:
                    provider,stamp=row
            else:
                row=conn.execute("SELECT source FROM teams LIMIT 1").fetchone()
                provider=row[0] if row else None
    live_provider=provider if provider in {"football-data","api-football"} else None
    return db, Path(initial_artifacts), dict(source="Live API" if live_provider else "Offline Snapshot",
                                            provider=live_provider,last_data_sync=stamp)


def schedule_map(local, remote):
    """Match identities from their directed, matchday-labelled fixture graphs."""
    def schedule(rows):
        draw = defaultdict(dict)
        for rnd, home, away in rows:
            if rnd in draw[home] or rnd in draw[away] or home == away:
                raise ValueError("Duplicate fixture on a league matchday")
            draw[home][rnd] = (1,away)
            draw[away][rnd] = (0,home)
        if len(draw)!=36 or any(set(v)!=set(range(1,9)) for v in draw.values()):
            raise ValueError("Expected the complete eight-matchday draw")
        return draw
    graphs = [schedule((m.matchday,m.home_team_id,m.away_team_id) for m in local),
              schedule((m["matchday"],m["home_team_id"],m["away_team_id"]) for m in remote)]
    colors = [{club:0 for club in graph} for graph in graphs]
    for _ in range(8):
        palette = {}
        refined = []
        for graph, old in zip(graphs,colors):
            layer = {}
            for club, rounds in graph.items():
                signature = (old[club],tuple((home,old[opp]) for _,(home,opp) in sorted(rounds.items())))
                layer[club] = palette.setdefault(signature,len(palette))
            refined.append(layer)
        colors = refined
        if set(colors[0].values()) != set(colors[1].values()):
            break
        if len(palette)==36:
            ids = {color:club for club,color in colors[0].items()}
            return {club:ids[color] for club,color in colors[1].items()}
    raise ValueError("Provider draw does not uniquely match the cached 36 clubs")


def ingest_details(session, task, get, remote_teams):
    match = session.get(Match, task.match_id)
    xg, entries = providers.api_football_details(get,task.remote_id)
    sides = {match.home_team_id,match.away_team_id}
    for remote, value in xg.items():
        team = remote_teams[remote]
        if team not in sides:
            raise ValueError("Unexpected xG team")
        if team==match.home_team_id:
            match.home_xg=value
        else:
            match.away_xg=value
    for row in entries:
        team = remote_teams[row["team"]]
        if team not in sides:
            raise ValueError("Unexpected player team")
        link = session.get(ProviderPlayer,row["player_id"])
        if link:
            player=session.get(Player,link.player_id)
        else:
            roster=session.scalars(select(Player).where(Player.team_id==team)).all()
            candidates=[p for p in roster if name_key(p.name)==name_key(row["name"])]
            # API-Football often abbreviates the given name. Use shirt number
            # only together with a matching surname to identify a seed player.
            if not candidates and row["number"] is not None:
                surname=name_key(row["name"].split()[-1])
                candidates=[p for p in roster if p.jersey_number==row["number"] and
                            name_key(p.name.split()[-1])==surname]
            if len(candidates)==1 and not session.scalar(select(ProviderPlayer).where(
                    ProviderPlayer.player_id==candidates[0].id)):
                player=candidates[0]
            else:
                pos={"G":"Goalkeeper","D":"Defender","M":"Midfielder","F":"Forward"}
                player=Player(team_id=team,name=row["name"],jersey_number=row["number"],
                              position=pos.get(row["position"]),photo_url=row["photo"])
                session.add(player)
                session.flush()
            session.add(ProviderPlayer(remote_id=row["player_id"],player_id=player.id))
        values={k:row[k] for k in ("minutes","goals","assists")}
        if any(v is not None and (type(v) is not int or v<0) for v in values.values()):
            raise ValueError("Invalid appearance statistics")
        session.add(Appearance(match_id=match.id,player_id=player.id,**values))
        history=session.scalars(select(Appearance).where(Appearance.player_id==player.id)).all()
        for key in values:
            measured=[getattr(a,key) for a in history]
            # Null stays unknown; do not mix partial live numerators with seed season totals.
            setattr(player,key,sum(measured) if all(v is not None for v in measured) else None)
    task.fetched=True


def refresh(db_path, provider, get, details, limit):
    remote = (providers.api_football_fixtures if provider=="api-football"
              else providers.football_data_fixtures)(get)
    engine=database(db_path)
    try:
        Base.metadata.create_all(engine)
        with Session(engine) as session, session.begin():
            local=session.scalars(select(Match).where(Match.season==2026)).all()
            mapping=schedule_map(local,remote)
            by_pair={(m.home_team_id,m.away_team_id):m for m in local}
            if len({m["id"] for m in remote})!=144:
                raise ValueError("Expected 144 distinct provider fixtures")
            new=0
            for row in remote:
                m=by_pair[mapping[row["home_team_id"]],mapping[row["away_team_id"]]]
                if m.matchday!=row["matchday"]:
                    raise ValueError("Fixture matchday mismatch")
                finished=row["status"]=="FINISHED"
                if m.status=="FINISHED" and not finished:
                    raise ValueError("Provider would regress a completed fixture")
                if finished and any(type(row[k]) is not int or row[k]<0 for k in ("home_goals","away_goals")):
                    raise ValueError("Completed fixture lacks a valid final score")
                if finished and m.status!="FINISHED":
                    new+=1
                    if provider=="api-football":
                        session.add(DetailFixture(match_id=m.id,remote_id=row["id"]))
                m.status="FINISHED" if finished else "SCHEDULED"
                for key in ("home_goals","away_goals","match_date","kickoff_utc"):
                    setattr(m,key,row[key])
            count=0
            if details and provider=="api-football":
                pending=session.scalars(select(DetailFixture).where(DetailFixture.fetched==False)
                                        .order_by(DetailFixture.match_id).limit(limit)).all()
                for task in pending:
                    ingest_details(session,task,get,mapping)
                    count+=1
            pending=len(session.scalars(select(DetailFixture.match_id).where(DetailFixture.fetched==False)).all())
            return dict(newly_completed=new, detail_requests=2*count, pending_details=pending)
    finally:
        engine.dispose()


def sync(*, state, initial_db=DEFAULT_DB, initial_artifacts=ARTIFACTS, provider, key,
         details=False, limit=8, get=None):
    if provider not in {"api-football","football-data"} or (not key and get is None):
        raise ValueError("Configure DATA_PROVIDER and its API key")
    if not 1<=limit<=54:
        raise ValueError("Detail fixture limit must be 1–54")
    state=Path(state)
    state.mkdir(parents=True,exist_ok=True)
    with closing(sqlite3.connect(state/"writer.sqlite3",timeout=0)) as lock:
        try:
            lock.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            raise SyncBusy("Another sync is running") from exc
        current,_,previous=active(state,initial_db,initial_artifacts)
        if previous["provider"] not in (None,provider):
            raise ValueError("Select the same provider as the active live generation")
        folder=state/uuid4().hex
        folder.mkdir()
        pointer=state/(folder.name+".tmp")
        try:
            path=folder/"ucl.sqlite3"
            with closing(sqlite3.connect(current.resolve().as_uri()+"?mode=ro",uri=True)) as src, closing(sqlite3.connect(path)) as dest:
                src.backup(dest)
            counts=refresh(path,provider,get or providers.client(provider,key),details,limit)
            artifacts=folder/"artifacts"
            train(path,artifacts)
            result=simulate(path,artifacts/"match_models.joblib",seed=42)
            stamp=datetime.now(timezone.utc).isoformat()
            with closing(sqlite3.connect(path)) as conn:
                conn.execute("INSERT OR REPLACE INTO cache_info(id,provider,synced_at) VALUES (1,?,?)",
                             (provider,stamp))
                conn.commit()
            result["generated_at"]=stamp
            (artifacts/"simulation.json").write_text(json.dumps(result,allow_nan=False),encoding="utf-8")
            meta=dict(source="Live API",provider=provider,last_data_sync=stamp,generation=folder.name,**counts)
            pointer.write_text(json.dumps(meta),encoding="utf-8")
            os.replace(pointer,state/"active.json")
        except BaseException:
            pointer.unlink(missing_ok=True)
            if not (state/"active.json").exists() or json.loads(
                    (state/"active.json").read_text(encoding="utf-8"))["generation"]!=folder.name:
                shutil.rmtree(folder)
            raise
        return meta


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details",action="store_true",help="Fetch new API-Football xG and appearances")
    parser.add_argument("--max-fixtures",type=int,default=8)
    args=parser.parse_args()
    env=settings()
    provider=env.get("DATA_PROVIDER") or "api-football"
    key=env.get("API_FOOTBALL_KEY") if provider=="api-football" else None
    try:
        result=sync(state=env.get("MATCHROOM_STATE") or DEFAULT_DB.parent/"live",provider=provider,
                    key=key or env.get("FOOTBALL_API_KEY"),details=args.details,limit=args.max_fixtures)
    except Exception as exc:
        parser.exit(1,f"Sync failed ({type(exc).__name__}): {exc}\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
