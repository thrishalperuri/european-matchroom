"""Exercise Phase 4 against isolated copies of the real cache and model bundle."""
import json
import shutil
import sqlite3

import pytest

from app import create_app
from src.data.fetcher import DEFAULT_DB
from src.features.engineering import FEATURES
from src.models.simulate import ARTIFACTS


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    root=tmp_path_factory.mktemp("web")
    shutil.copytree(ARTIFACTS,root/"artifacts")
    shutil.copy2(DEFAULT_DB,root/"ucl.sqlite3")
    app=create_app(dict(TESTING=True, DB_PATH=root/"ucl.sqlite3",ARTIFACT_DIR=root/"artifacts",
                        MATCHROOM_STATE=root/"live"))
    return app.test_client(),root


def test_html_views(site):
    client,_=site
    club=client.get("/api/table").json["clubs"][0]
    team=client.get(f'/api/teams/{club["team_id"]}').json
    player=team["squad"][0]
    for path,markers in [
        ("/",["Match Predictor","Top 5 scorelines","Tale of the Tape","MD 6","MD 7","MD 8"]),
        ("/table",["Swiss Table","Re-run 5,000 Simulations", 'data-zone="Top 8"']),
        (f'/team/{team["id"]}',["Last five results",'id="trend"',"Predict Match",'id="positions"']),
        (f'/player/{player["id"]}',["Positional comparison","/static/jersey.svg","Minutes unavailable"])
    ]:
        response=client.get(path)
        assert response.status_code==200
        assert all(m in response.get_data(as_text=True) for m in markers)
    assert client.get(team["crest_url"]).status_code==200
    assert client.get("/static/vendor/chart.umd.js").status_code==200


def test_scheduled_and_hypothetical_predictions(site):
    client,root=site
    with sqlite3.connect(root/"ucl.sqlite3") as db:
        h,a=db.execute("SELECT home_team_id,away_team_id FROM matches WHERE status='SCHEDULED' LIMIT 1").fetchone()
    p=client.post("/api/predict",json=dict(home_team_id=h,away_team_id=a)).json
    assert p["home"]["id"]==h and p["away"]["id"]==a and not p["hypothetical"]
    assert p["matchday"] in (6,7,8)
    assert set(p["probabilities"])=={"home","away","draw"}
    assert sum(p["probabilities"].values())==pytest.approx(1)
    assert all(v>0 for v in p["poisson_goal_means"].values())
    scores=p["scorelines"]
    assert len(scores)==5 and scores==sorted(scores,key=lambda s:-s["probability"])
    assert set(FEATURES)<=p["features"].keys() and "market_value_ratio" in p["features"]
    assert "NaN" not in json.dumps(p,allow_nan=False)
    other=client.post("/api/predict",json=dict(home=p["away"]["name"].lower(),away=p["home"]["name"])).json
    assert other["hypothetical"] and other["matchday"] is None


@pytest.mark.parametrize("body,status",[
    ({},400),([],400),({"home":True,"away":"Arsenal"},400),
    ({"home":"Arsenal","away":"arsenal"},400),({"home_team_id":999999,"away":"Arsenal"},404),
    ({"home":"missing club","away":"Arsenal"},404)])
def test_selection_errors(site,body,status):
    res=site[0].post("/api/predict",json=body)
    assert res.status_code==status and res.json["error"]


def test_simulation_refresh(site):
    client,root=site
    old=client.get("/api/table").json
    assert len(old["clubs"])==36 and old["iterations"]==5000
    result=client.post("/api/table/simulate",json={"seed":27,"iterations":75})
    assert result.status_code==200
    data=result.json
    assert data["iterations"]==75 and data["seed"]==27
    assert client.get("/api/table").json==data
    assert json.loads((root/"artifacts/simulation.json").read_text(encoding="utf-8"))["seed"]==27
    for i,c in enumerate(data["clubs"],1):
        counts=c["current"]
        assert c["rank"]==i and counts["wins"]+counts["draws"]+counts["losses"]==counts["played"]
        assert c["projected_mean_points"]>=counts["points"]
        assert c["direct_r16_pct"]+c["knockout_playoff_pct"]+c["eliminated_pct"]==pytest.approx(100)
    for bad in [{"iterations":False},{"iterations":0},{"seed":-1}]:
        res=client.post("/api/table/simulate",json=bad)
        assert res.status_code==400 and res.json["error"]


def test_team_and_player_fields_and_populated_radar(site):
    client,root=site
    t=client.get("/api/teams/7889").json
    assert t["name"]=="Liverpool" and t["standing"]["rank"] in range(1,37)
    assert len(t["recent"])==len(t["trend"]["matches"])==5
    assert all(m["result"] in {"W","D","L"} for m in t["recent"])
    assert t["trend"]["metric"]=="Goals" and len(t["upcoming"])==3
    p=t["squad"][0]
    url=f'/api/players/{p["id"]}'
    before=client.get(url).json
    assert before["club"]["id"]==7889 and before["minutes"] is None
    assert all(v is None for v in before["per90"].values())
    with sqlite3.connect(root/"ucl.sqlite3") as db:
        db.execute("UPDATE players SET minutes=180,goals=2,assists=0,xg=1.5 WHERE id=?",(p["id"],))
        db.execute("UPDATE matches SET home_xg=1.2,away_xg=0.8 WHERE status='FINISHED'")
    after=client.get(url).json
    assert after["per90"]==after["positional_averages"]==dict(goals=1.0,assists=0.0,xg=0.75)
    assert 'id="radar"' in client.get(f'/player/{p["id"]}').get_data(as_text=True)
    assert client.get("/api/teams/7889").json["trend"]["metric"]=="xG"


@pytest.mark.parametrize("path",["/api/teams/9999999","/api/players/9999999","/api/teams/invalid"])
def test_api_not_found(site,path):
    res=site[0].get(path)
    assert res.status_code==404 and res.json["error"]
