"""Flask entry point for the 2026/27 match and qualification forecasts."""
import json
import hmac
import math
import os
from datetime import datetime, timezone, timedelta
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

import joblib
import pandas as pd
from flask import Flask, abort, g, jsonify, render_template, request
from sqlalchemy import select
from sqlalchemy.orm import Session
from werkzeug.exceptions import HTTPException

from src.data.fetcher import DEFAULT_DB
from src.data import sync as live
from src.data.models import Appearance, Match, Player, Team, database
from src.features.engineering import FEATURES, build_features, read_cache
from src.models.prediction import predict_match
from src.models.simulate import ARTIFACTS, STATS, simulate


def fields(obj, names):
    return {name: getattr(obj, name) for name in names.split()}


def club(t):
    return dict(**fields(t, "id name country stadium manager elo_rating market_value_eur source"),
                illustrative_ratings=t.source=="uefa-seed",
                crest_url=t.crest_url or t.fallback_image_url, fallback=t.fallback_image_url)


def athlete(p):
    return fields(p, "id name position jersey_number nationality age photo_url goals assists xg minutes availability availability_reason availability_date")


def create_app(config=None):
    app = Flask(__name__)
    env=live.settings()
    app.config.from_mapping(DB_PATH=DEFAULT_DB, ARTIFACT_DIR=ARTIFACTS)
    app.config.update({k:env.get(k) for k in ("SYNC_SECRET","API_FOOTBALL_KEY","FOOTBALL_API_KEY","DATA_PROVIDER","MATCHROOM_STATE")})
    app.config.update(config or {})
    state=app.config["MATCHROOM_STATE"] or Path(app.config["DB_PATH"]).parent/"live"

    @app.before_request
    def snapshot():
        if request.endpoint!="static":
            g.path,g.artifacts,g.meta=live.active(state,app.config["DB_PATH"],app.config["ARTIFACT_DIR"])

    def engine():
        if "engine" not in g:
            g.engine=database(g.path)
        return g.engine

    def db():
        if "session" not in g:
            g.session = Session(engine())
        return g.session

    @app.teardown_appcontext
    def close(_error):
        if "session" in g:
            g.session.close()
        if "engine" in g:
            g.engine.dispose()

    @app.errorhandler(HTTPException)
    def error(exc):
        if request.path.startswith("/api/"):
            return jsonify(error=exc.description), exc.code
        return exc

    def payload(optional=False):
        if optional and not request.data:
            return {}
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            abort(400, "Supply a JSON object.")
        return body

    def get(model, key):
        if not 0 < key <= 2**63-1:
            abort(404,f"Unknown {model.__name__.lower()}.")
        return db().get(model, key) or abort(404, f"Unknown {model.__name__.lower()}.")

    def resolve(value):
        if type(value) is int:
            return get(Team,value)
        if isinstance(value,str) and value.strip():
            return next((t for t in all_teams() if t.name.casefold()==value.strip().casefold()),None) or abort(404,"Unknown team.")
        abort(400,"Select a home and away team by integer ID or name.")

    def all_teams():
        if "teams" not in g:
            g.teams = db().scalars(select(Team).order_by(Team.name)).all()
        return g.teams

    def fixtures():
        return db().scalars(select(Match).where(Match.season==2026).order_by(Match.match_date,Match.kickoff_utc,Match.id)).all()

    def fixture(m):
        return dict(id=m.id, date=m.match_date.isoformat(), matchday=m.matchday,
                    home_team_id=m.home_team_id, away_team_id=m.away_team_id)

    @lru_cache(maxsize=1)
    def model(path,_modified):
        return joblib.load(path)

    def predict(home, away):
        if home.id == away.id:
            abort(400,"Choose two different clubs.")
        games, values = read_cache(engine())
        scheduled = [m for m in games if m["season"]==2026 and m["status"]=="SCHEDULED"]
        row = next((m for m in scheduled if m["home"]==home.name and m["away"]==away.name),None)
        hypothetical = row is None
        if hypothetical:
            day = min((m["match_date"] for m in scheduled),default=None)
            if day is None:
                day = max(m["match_date"] for m in games)+timedelta(days=1)
            row = dict(season=2026, match_date=day, home=home.name, away=away.name,
                       status="SCHEDULED", matchday=None, home_goals=None, away_goals=None,
                       home_xg=None, away_xg=None)
            games.append(row)
        frame = build_features(games,values)
        x = frame.loc[(frame.match_date==row["match_date"]) & (frame.home==home.name) &
                      (frame.away==away.name) & (frame.status=="SCHEDULED")]
        path=g.artifacts/"match_models.joblib"
        result = predict_match(model(path,path.stat().st_mtime_ns),x)
        features = {k:None if pd.isna(v) else float(v) for k,v in x.iloc[0][FEATURES].items()}
        ratio = features["squad_value_log_ratio"]
        features["market_value_ratio"] = math.exp(ratio) if ratio is not None else None
        return dict(**result, home=club(home), away=club(away), features=features,
                    fixture_date=row["match_date"].isoformat(), matchday=row["matchday"],
                    hypothetical=hypothetical)

    def table(result=None):
        if result is None:
            with (g.artifacts/"simulation.json").open(encoding="utf-8") as f:
                result = json.load(f)
                stamp = os.fstat(f.fileno()).st_mtime
            result.setdefault("generated_at",datetime.fromtimestamp(stamp,timezone.utc).isoformat())
        by_id = {t.id:t for t in all_teams()}
        rows = result["clubs"]
        rows.sort(key=lambda r:(*[-r["current"][k] for k in STATS],r["name"].casefold()))
        for rank,r in enumerate(rows,1):
            c=r["current"]
            draws=c["points"]-3*c["wins"]
            c.update(draws=draws, losses=c["played"]-c["wins"]-draws)
            r.update(rank=rank,crest_url=club(by_id[r["team_id"]])["crest_url"])
        return result

    def team_detail(key):
        t=get(Team,key)
        names={team.id:team.name for team in all_teams()}
        recent, upcoming=[], []
        for m in fixtures():
            if key not in (m.home_team_id,m.away_team_id):
                continue
            at_home = key==m.home_team_id
            opp=names[m.away_team_id if at_home else m.home_team_id]
            info=dict(**fixture(m),opponent=opp,venue="Home" if at_home else "Away")
            if m.status=="SCHEDULED":
                upcoming.append(info)
            elif m.status=="FINISHED":
                gf,ga=(m.home_goals,m.away_goals) if at_home else (m.away_goals,m.home_goals)
                xf,xa=(m.home_xg,m.away_xg) if at_home else (m.away_xg,m.home_xg)
                recent.append(dict(**info,goals_for=gf,goals_against=ga,xg_for=xf,xg_against=xa,
                                   result="W" if gf>ga else "L" if gf<ga else "D"))
        use_xg=bool(recent) and all(r["xg_for"] is not None and r["xg_against"] is not None for r in recent)
        trend=dict(metric="xG" if use_xg else "Goals",matches=[dict(date=r["date"],opponent=r["opponent"],
                   xg_for=r["xg_for"],xg_against=r["xg_against"],
                   attack=r["xg_for" if use_xg else "goals_for"],defence=r["xg_against" if use_xg else "goals_against"]) for r in recent])
        return dict(**club(t),standing=next(r for r in table()["clubs"] if r["team_id"]==key),
                    recent=recent[-5:],trend=trend,upcoming=upcoming,
                    squad=[athlete(p) for p in db().scalars(select(Player).where(Player.team_id==key).order_by(Player.name))])

    def player_detail(key):
        p=get(Player,key)
        peers=db().scalars(select(Player).where(Player.position==p.position, Player.minutes>0)).all()
        rates, averages={},{}
        for stat in ("goals","assists","xg"):
            value=getattr(p,stat)
            rates[stat]=90*value/p.minutes if p.minutes and p.minutes>0 and value is not None else None
            eligible=[q for q in peers if getattr(q,stat) is not None]
            averages[stat]=(90*sum(getattr(q,stat) for q in eligible)/sum(q.minutes for q in eligible)
                            if eligible else None)
        covered=(len(db().scalars(select(Appearance.match_id).where(Appearance.player_id==key)).all())
                 if g.meta.get("generation") else 0)
        return dict(**athlete(p),club=club(get(Team,p.team_id)),per90=rates,positional_averages=averages,
                    live_fixtures_covered=covered)

    @app.context_processor
    def navigation():
        metrics=json.loads((g.artifacts/"evaluation.json").read_text(encoding="utf-8"))["classifier"]
        return dict(nav_teams=[club(t) for t in all_teams()],metrics=metrics,data_meta=g.meta)

    def api(data):
        return jsonify(**data,metadata=g.meta)

    @app.get("/api/metadata")
    def api_metadata():
        return jsonify(g.meta)

    @app.post("/api/sync")
    def api_sync():
        secret=app.config.get("SYNC_SECRET")
        if not secret:
            abort(503,"Sync endpoint is disabled.")
        supplied=request.headers.get("X-Sync-Token","")
        if not hmac.compare_digest(supplied.encode(),secret.encode()):
            abort(403,"Invalid sync token.")
        body=payload(optional=True)
        details,limit=body.get("details",False),body.get("max_fixtures",8)
        if type(details) is not bool or type(limit) is not int or not 1<=limit<=54:
            abort(400,"Supply a boolean details flag and a max_fixtures integer (1–54).")
        provider=app.config["DATA_PROVIDER"] or "api-football"
        key=app.config["API_FOOTBALL_KEY"] if provider=="api-football" else None
        key=key or app.config["FOOTBALL_API_KEY"]
        if not key or provider not in {"api-football","football-data"}:
            abort(503,"Live provider is not configured.")
        try:
            meta=live.sync(state=state,initial_db=app.config["DB_PATH"],initial_artifacts=app.config["ARTIFACT_DIR"],
                           provider=provider,key=key,details=details,limit=limit)
        except live.SyncBusy:
            abort(409,"Another sync is running.")
        except Exception:
            app.logger.exception("Live sync failed before publication")
            abort(502,"Live sync failed. The previous snapshot is still active.")
        return jsonify(metadata=meta)

    @app.get("/")
    def index():
        future=[fixture(m) for m in fixtures() if m.status=="SCHEDULED"]
        default=future[0] if future else dict(home_team_id=all_teams()[0].id,away_team_id=all_teams()[1].id)
        def selection(k):
            v=request.args.get(k)
            if v is not None and not v.isdecimal():
                abort(400,"Expected an integer team ID.")
            return get(Team,int(v) if v is not None else default[k])
        return render_template("hub.html",fixtures=future,initial=predict(selection("home_team_id"),selection("away_team_id")))

    @app.post("/api/predict")
    def api_predict():
        body=payload()
        def selection(side):
            return resolve(body.get(side+"_team_id",body.get(side+"_team",body.get(side))))
        return api(predict(selection("home"),selection("away")))

    @app.get("/api/table")
    def api_table():
        return api(table())

    @app.post("/api/table/simulate")
    def api_simulate():
        body=payload(optional=True)
        n, seed=body.get("iterations",5000),body.get("seed")
        if type(n) is not int or not 1<=n<=50000:
            abort(400,"Iterations must be an integer from 1 to 50,000.")
        if seed is not None and (type(seed) is not int or seed<0):
            abort(400,"Seed must be a nonnegative integer.")
        artifacts=g.artifacts
        result=simulate(g.path,artifacts/"match_models.joblib",n,seed)
        result["generated_at"]=datetime.now(timezone.utc).isoformat()
        # Stage in the artifact directory so Windows inherits its ordinary ACL.
        path=artifacts/f".simulation-{uuid4().hex}.tmp"
        try:
            with path.open("x",encoding="utf-8") as stream:
                json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False)
            os.replace(path,artifacts/"simulation.json")
        finally:
            path.unlink(missing_ok=True)
        return api(table(result))

    @app.get("/table")
    def standings():
        return render_template("table.html",data=table())

    @app.get("/team/<int:team_id>")
    def team(team_id):
        return render_template("team.html",t=team_detail(team_id))

    @app.get("/player/<int:player_id>")
    def player(player_id):
        return render_template("player.html",p=player_detail(player_id))

    @app.get("/api/teams/<int:team_id>")
    def api_team(team_id):
        return api(team_detail(team_id))

    @app.get("/api/players/<int:player_id>")
    def api_player(player_id):
        return api(player_detail(player_id))
    return app


app=create_app()
