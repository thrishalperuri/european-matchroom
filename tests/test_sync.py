"""Offline fixtures exercise the real publish, train, simulate and Flask read paths."""
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from app import create_app
from src.data import sync as live
from src.data.fetcher import DEFAULT_DB
from src.data.models import Appearance, Match, Player, database
from src.models.simulate import ARTIFACTS


@pytest.fixture
def setup(tmp_path):
    state=tmp_path/"live"
    calls=[]
    engine=database(DEFAULT_DB)
    with Session(engine) as session:
        matches=session.scalars(select(Match).order_by(Match.id)).all()
        new=next(m for m in matches if m.status=="SCHEDULED")
        player=session.scalars(select(Player).where(Player.team_id==new.home_team_id)).first()
        fixtures=[]
        for m in matches:
            done=m.status=="FINISHED" or m.id==new.id
            fixtures.append(dict(league={"round":f"League Stage - {m.matchday}"},
                fixture=dict(id=10000+m.id,date=m.match_date.isoformat()+"T20:00:00Z",
                             status={"short":"FT" if done else "NS"}),
                teams={"home":{"id":m.home_team_id+100},"away":{"id":m.away_team_id+100}},
                goals={"home":0 if m.id==new.id else m.home_goals,
                       "away":2 if m.id==new.id else m.away_goals}))
    engine.dispose()

    def get(path,**params):
        calls.append((path,params))
        if path=="/fixtures":
            assert params==dict(league=2,season=2026)
            return {"response":fixtures}
        assert params=={"fixture":new.id+10000}
        team={"id":new.home_team_id+100}
        if path=="/fixtures/statistics":
            return {"response":[{"team":team,"statistics":[{"type":"expected_goals","value":"0.00"}]},
                {"team":{"id":new.away_team_id+100},"statistics":[{"type":"Expected Goals","value":"1.98"}]}]}
        assert path=="/fixtures/players"
        return {"response":[{"team":team,"players":[{"player":{"id":771,"name":player.name},
            "statistics":[{"games":{"minutes":73,"number":player.jersey_number},"goals":{"total":0,"assists":0}}]}]}]}
    return dict(state=state,provider="api-football",key=None,get=get),calls,new,player


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).digest()


def test_incremental_optional_details_and_published_views(setup):
    args,calls,new,p=setup
    first=live.sync(**args,details=False)
    assert first["newly_completed"]==first["pending_details"]==1
    assert [path for path,_ in calls]==["/fixtures"]
    second=live.sync(**args,details=True)
    assert second["detail_requests"]==2 and second["pending_details"]==0
    assert second["newly_completed"]==0
    calls.clear()
    third=live.sync(**args,details=True)
    assert [path for path,_ in calls]==["/fixtures"]
    db,artifacts,_=live.active(args["state"],DEFAULT_DB,ARTIFACTS)
    engine=database(db)
    with Session(engine) as session:
        m=session.get(Match,new.id)
        assert (m.home_goals,m.away_goals,m.home_xg,m.away_xg)==(0,2,0.0,1.98)
        assert len(session.scalars(select(Appearance)).all())==1
        player=session.get(Player,p.id)
        assert (player.minutes,player.goals,player.assists)==(73,0,0)
    engine.dispose()
    assert json.loads((artifacts/"simulation.json").read_text())["completed_matches"]==91
    client=create_app(dict(TESTING=True,MATCHROOM_STATE=args["state"])).test_client()
    assert client.get("/api/table").json["metadata"]==third
    result=client.get(f"/api/players/{p.id}").json
    assert result["live_fixtures_covered"]==1 and result["minutes"]==73
    assert "Live API" in client.get("/").get_data(as_text=True)


@pytest.mark.parametrize("failure",["provider","train","simulate"])
def test_failed_sync_keeps_previous_generation(setup,monkeypatch,failure):
    args,_,_,_=setup
    live.sync(**args,details=False)
    state=args["state"]
    db,artifacts,_=live.active(state,DEFAULT_DB,ARTIFACTS)
    files=[state/"active.json",db,*artifacts.iterdir()]
    before=[digest(p) for p in files]
    def fail(*args,**kwargs):
        raise RuntimeError("injected failure")
    if failure=="provider":
        source=args["get"]
        args["get"]=lambda path,**kw: fail() if path=="/fixtures/players" else source(path,**kw)
    else:
        monkeypatch.setattr(live,failure,fail)
    with pytest.raises(RuntimeError,match="injected"):
        live.sync(**args,details=True)
    assert [digest(p) for p in files]==before
    assert len([p for p in state.iterdir() if p.is_dir()])==1


def test_sync_auth_and_writer_lock(setup,monkeypatch):
    args,_,_,_=setup
    state=args["state"]
    app=create_app(dict(TESTING=True,MATCHROOM_STATE=state,SYNC_SECRET="",API_FOOTBALL_KEY="test",
                        DATA_PROVIDER="api-football"))
    client=app.test_client()
    assert client.post("/api/sync").status_code==503
    app.config["SYNC_SECRET"]="fixture-secret"
    for headers in ({},{"X-Sync-Token":"wrong"}):
        res=client.post("/api/sync",headers=headers)
        assert res.status_code==403 and res.json["error"]
    headers={"X-Sync-Token":"fixture-secret"}
    assert client.post("/api/sync",headers=headers,json={"details":1}).status_code==400
    state.mkdir()
    with sqlite3.connect(state/"writer.sqlite3") as lock:
        lock.execute("BEGIN IMMEDIATE")
        assert client.post("/api/sync",headers=headers).status_code==409
    monkeypatch.setattr(live.providers,"client",lambda provider,key:args["get"])
    result=client.post("/api/sync",headers=headers,json={"details":True})
    assert result.status_code==200 and result.json["metadata"]["detail_requests"]==2


def test_cli_uses_configured_state_and_budget(setup,monkeypatch,capsys):
    args,calls,_,_=setup
    monkeypatch.setattr(live,"settings",lambda:dict(DATA_PROVIDER="api-football",API_FOOTBALL_KEY="mock",
                                                    MATCHROOM_STATE=str(args["state"])))
    monkeypatch.setattr(live.providers,"client",lambda provider,key:args["get"])
    monkeypatch.setattr(sys,"argv",["sync","--details","--max-fixtures","1"])
    live.main()
    meta=json.loads(capsys.readouterr().out)
    assert meta==json.loads((args["state"]/"active.json").read_text())
    assert len(calls)==3 and meta["detail_requests"]==2
