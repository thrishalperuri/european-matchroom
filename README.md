# European Matchroom

European Matchroom turns a 36-club Champions League fixture list into match forecasts and qualification odds. Pick two clubs to compare win, draw and loss probabilities, inspect the five most likely scorelines, or simulate the rest of the league phase. Each club links to its results, chance-creation trend and squad.

## Model and evidence

| 2026/27 holdout · 90 completed matches | Multiclass log loss ↓ | Brier score ↓ |
| --- | ---: | ---: |
| Calibrated LightGBM | **0.8787** | **0.5128** |
| Historical outcome frequencies | 0.9848 | 0.5936 |

The evaluation model used 1,536 earlier league/group matches. Three expanding chronological splits fit the classifier and its sigmoid calibration. Fixtures on the same UTC date stay together. The feature builder commits observations after constructing that day's inputs. It uses lagged attack, defence, points and goal-difference EMAs, historical Elo differences, UCL rest and valuations published before matchday. Missing xG falls back to goals. The illustrative squad values in the offline UI are excluded from historical model inputs.

The production bundle refits on all available completed matches. Two LightGBM Poisson regressors estimate home and away scoring rates. Their joint score grid is rescaled within each outcome to agree with the calibrated classifier. Each simulation samples one scoreline per fixture and uses it for both points and goal difference. The baseline snapshot has 90 known scores, 54 fixtures to play and 5,000 trials. Fixture features remain fixed during each trial. Remaining exact ties after the club and opponent tiebreakers use seeded lots because disciplinary totals are unavailable. Brier scores above sum the three classwise squared errors per match.

## Architecture

| Component | Responsibility |
| --- | --- |
| `src/data/` | Provider adapters, SQLite cache, historical import and transactional live sync |
| `src/features/engineering.py` | Date-grouped pre-match features |
| `src/models/` | Training, calibration, scoreline inference and vectorized standings simulation |
| `app.py`, `templates/`, `static/` | Flask REST API and responsive Jinja views with locally bundled charting, fonts and crests |
| `artifacts/` | Bootstrap evaluation, production models and cached league projections |

The bundled season represents 7 December 2026, before matchday six. Club Elo and squad values in the seed are estimates. Unavailable player minutes and xG remain null. The navbar and `GET /api/metadata` show the active source and sync timestamp. For older offline caches that predate timestamp tracking, the displayed timestamp is the cache file's modification time.

## Run locally

From the project root on Windows using Python 3.12:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.data.fetcher --init
.\.venv\Scripts\python.exe -m src.models.train
.\.venv\Scripts\python.exe -m src.models.simulate --seed 42
.\.venv\Scripts\python.exe -m flask --app app run --host 127.0.0.1 --port 5000
```

For an existing Phase 4 environment, install the requirements and launch Flask using the last command. On Linux or macOS, use `python3.12 -m venv .venv` and `.venv/bin/python`. Initialize a fresh offline cache before setting provider credentials. The initializer replaces the bootstrap roster and fixtures. Use incremental sync for subsequent updates.

Open [European Matchroom locally](http://127.0.0.1:5000/). Run the tests with `python -m pytest -q` in the activated environment.

## Upgrade to live data

1. Copy `.env.example` to `.env`. Select `DATA_PROVIDER=api-football` with `API_FOOTBALL_KEY`, or `DATA_PROVIDER=football-data` with `FOOTBALL_API_KEY`. The provider plan must allow access to the 2026 season. Keep keys local.
2. Run `python -m src.data.sync` for fixture dates, statuses and scores. Each sync requests the 2026/27 league-phase schedule once, matches the directed draw to the cached clubs, and preserves their IDs. It retains the cached squads and adds newly observed players when detail data arrives.
3. With API-Football, run `python -m src.data.sync --details --max-fixtures 4` to fetch team xG and player minutes, goals and assists for up to four newly finished fixtures. This costs one schedule call plus up to eight detail calls before HTTP retries. Pending fixtures carry over between runs. The 90 already-final bootstrap fixtures never enter the queue. Each successfully checked fixture is recorded, including a provider response with no coverage. Football-data supports score refreshes only.
4. Optionally set a high-entropy `SYNC_SECRET` and restart Flask. The CLI and HTTP endpoint use the same sync pipeline. An unset secret disables the endpoint (503); an invalid token receives 403. One writer runs at a time; a second receives 409.

Example from PowerShell with the same secret supplied in the shell environment:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:5000/api/sync `
  -Headers @{"X-Sync-Token"=$env:SYNC_SECRET} -ContentType application/json `
  -Body '{"details":true,"max_fixtures":4}'
```

Player totals for enriched players cover their cached fixture appearances. Missing provider counts remain unknown. Individual player xG is separate from team xG. Team charts include newly available xG alongside observed goals when match coverage is partial.

**Publication and recovery.** Each sync takes a SQLite backup, stages provider updates, retrains, and generates a new simulation. A single atomic replacement of `active.json` publishes the completed generation. Every Flask request pins one generation. A failure leaves the previous pointer and all its files intact. The local default is `instance/live/`; set `MATCHROOM_STATE` to share a persistent location across the CLI and server. Previous generations are retained for recovery. Stop readers and writers before removing old generation directories, and keep the directory named by `active.json`.

## Docker and Render

```sh
docker build -t european-matchroom .
docker run --rm -p 8000:8000 -v matchroom-data:/data european-matchroom
```

Open [the container app](http://localhost:8000/). Add `--env-file .env` before the image name for live access. The image builds the offline database and models from the included seed, checks the Gunicorn config and starts a worker for an HTTP smoke test. It serves `app:app` using the port supplied in `PORT`. A volume at `/data` persists published live generations.

For Render, push this project directory as the repository root and choose **New → Blueprint**. Select the repository and apply `render.yaml`. The blueprint provisions a Docker web service on the **paid Starter plan with a 1 GB persistent disk**. Render generates the sync token. Add the provider key in the service environment when live sync is required. The initial deployment works offline. [Render Blueprint reference](https://render.com/docs/blueprint-spec)

### API

| Method | Path | Result |
| --- | --- | --- |
| POST | `/api/predict` | W/D/L probabilities, scoring rates, scorelines and pre-match features |
| GET / POST | `/api/table` / `/api/table/simulate` | Cached standings or a fresh Monte Carlo projection |
| GET | `/api/teams/<id>`, `/api/players/<id>` | Club and player profiles |
| GET | `/api/metadata` | Published source, last sync and live-generation counters |
| POST | `/api/sync` | Authenticated incremental refresh, retraining and publication |

The original direct winner classifier is preserved under `archive/winner-classifier/`. Historical seed preparation and tests still use the root `seasons.json`. More source and measurement details are in [the data notes](src/data/README.md).
