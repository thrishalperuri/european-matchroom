"""Convert the two supported provider formats into the common cache schema."""
import json
import math
from datetime import date, datetime, timezone
from time import sleep
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def client(provider, key):
    host, header = {
        "football-data": ("https://api.football-data.org/v4", "X-Auth-Token"),
        "api-football": ("https://v3.football.api-sports.io", "x-apisports-key"),
    }[provider]

    def get(path, **params):
        req = Request(host + path + "?" + urlencode(params), headers={header: key})
        for attempt in range(3):
            try:
                with urlopen(req, timeout=30) as response:
                    data = json.load(response)
            except HTTPError as error:
                if error.code != 429 or attempt == 2:
                    raise
                wait = error.headers.get("Retry-After", "")
                sleep(int(wait) if wait.isdigit() else 60)
                continue
            if data.get("errors"):
                raise ValueError(f"{provider} rejected the request to {path}")
            return data
    return get


def fixture(match_id, day, kickoff, home, away, status, scores):
    utc = datetime.fromisoformat(kickoff.replace("Z", "+00:00")).astimezone(timezone.utc)
    finished = status == "FINISHED"
    return dict(id=match_id, season=2026, matchday=day, match_date=utc.date(),
                kickoff_utc=utc.replace(tzinfo=None), home_team_id=home, away_team_id=away,
                status=status, home_goals=scores[0] if finished else None,
                away_goals=scores[1] if finished else None)


def football_data_fixtures(get):
    fixtures = get("/competitions/CL/matches", season=2026)["matches"]
    matches = []
    for m in fixtures:
        if m["stage"] not in {"LEAGUE_STAGE", "LEAGUE_PHASE"}:
            continue
        score = m["score"]["fullTime"]
        matches.append(fixture(m["id"], m["matchday"], m["utcDate"], m["homeTeam"]["id"],
                               m["awayTeam"]["id"], m["status"], (score["home"], score["away"])))
    return matches


def football_data(get):
    matches = football_data_fixtures(get)
    teams, players = [], []
    for club in participant_ids(matches):
        t = get(f"/teams/{club}")
        teams.append(dict(id=club, name=t["name"], short_name=t.get("tla") or t["name"],
                          country=t["area"]["name"], stadium=t.get("venue"), crest_url=t.get("crest"),
                          manager=(t.get("coach") or {}).get("name"), source="football-data"))
        for p in t["squad"]:
            birth = date.fromisoformat(p["dateOfBirth"]) if p.get("dateOfBirth") else None
            today = datetime.now(timezone.utc).date()
            age = today.year-birth.year-((today.month,today.day)<(birth.month,birth.day)) if birth else None
            players.append(dict(id=p["id"], team_id=club, name=p["name"], position=p.get("position"),
                                nationality=p.get("nationality"), age=age, jersey_number=p.get("shirtNumber")))
    return teams, players, matches


def participant_ids(matches):
    return sorted({m[field] for m in matches for field in ("home_team_id", "away_team_id")})


def api_football_fixtures(get):
    fixtures = get("/fixtures", league=2, season=2026)["response"]
    matches = []
    for m in fixtures:
        label, _, day = m["league"]["round"].rpartition(" - ")
        if label.casefold() not in {"league stage", "league phase"} or not day.isdigit():
            continue
        f = m["fixture"]
        status = f["status"]["short"]
        if status in {"FT", "AET", "PEN"}:
            status = "FINISHED"
        elif status in {"NS", "TBD"}:
            status = "SCHEDULED"
        matches.append(fixture(f["id"], int(day), f["date"], m["teams"]["home"]["id"],
                               m["teams"]["away"]["id"], status, (m["goals"]["home"],m["goals"]["away"])))
    return matches


def api_football_details(get, fixture_id):
    """One pair of requests for a caller-selected, newly finished fixture."""
    xg = {}
    for entry in get("/fixtures/statistics", fixture=fixture_id)["response"]:
        for stat in entry["statistics"]:
            if stat["type"].lower().replace("_", " ") in {"expected goals", "xg"}:
                value = stat["value"]
                if value is not None:
                    value = float(value)
                    if not math.isfinite(value) or value < 0:
                        raise ValueError("Invalid expected goals")
                xg[entry["team"]["id"]] = value
    appearances = []
    for entry in get("/fixtures/players", fixture=fixture_id)["response"]:
        for p in entry["players"]:
            if not p["statistics"]:
                continue
            stat = p["statistics"][0]
            game, goals = stat.get("games") or {}, stat.get("goals") or {}
            appearances.append(dict(team=entry["team"]["id"], player_id=p["player"]["id"],
                                    name=p["player"]["name"], photo=p["player"].get("photo"),
                                    number=game.get("number"), position=game.get("position"),
                                    minutes=game.get("minutes"), goals=goals.get("total"),
                                    assists=goals.get("assists")))
    return xg, appearances


def api_football(get):
    matches = api_football_fixtures(get)
    clubs = set(participant_ids(matches))
    teams, players = [], []
    for entry in get("/teams", league=2, season=2026)["response"]:
        t = entry["team"]
        if t["id"] not in clubs:
            continue
        teams.append(dict(id=t["id"], name=t["name"], short_name=t.get("code") or t["name"],
                          country=t.get("country"), stadium=(entry.get("venue") or {}).get("name"),
                          crest_url=t.get("logo"), source="api-football"))
        squad = get("/players/squads", team=t["id"])["response"]
        for p in squad[0]["players"] if squad else []:
            players.append(dict(id=p["id"], team_id=t["id"], name=p["name"], age=p.get("age"),
                                position=p.get("position"), jersey_number=p.get("number"), photo_url=p.get("photo")))
    return teams, players, matches
