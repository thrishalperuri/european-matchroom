# 2026/27 Champions League application

- [x] Phase 1. Created the SQLAlchemy cache, provider adapters, offline dataset and image fallbacks. Verified both entry points with Python 3.12.16. Initialization stored 36 teams, 1,305 players and 144 fixtures. All six data tests passed.
- [x] Phase 2. Loaded 1,536 historical matches, trained calibrated LightGBM and Poisson models, saved artifacts and verified the training CLI and four model tests.
- [x] Phase 3. Seeded each trial from the six standings statistics of 90 finished SQLite fixtures and sampled the 54 scheduled scorelines from the calibrated outcome and conditional Poisson distributions. Saved 36 club projections to `artifacts/simulation.json`. The simulation holds fixture features fixed at the observed snapshot. Ranking uses the six requested statistics, then collective opponent points, goal difference and goals scored. Residual exact ties use seeded lots because disciplinary standings are unavailable.
- [x] Phase 4. Added the Flask match predictor, searchable 36-club standings and simulation refresh, club profiles and player profiles. Verified all four HTML views and five REST endpoints, calibrated predictions, validation errors, atomic simulation refresh and offline/live chart states.
- [x] Phase 5. Implemented incremental live sync and token protection, atomic publication of SQLite and model generations, source and timestamp metadata, Docker and Render deployment definitions, and the setup/metrics README. Archived the standalone winner classifier.

Phase 3 verification: `python -m src.models.simulate --seed 42` completed 5,000 iterations and the atomic JSON write in 1.656 seconds (timed after module imports). `python -m pytest -q` passed all 15 tests. Zone totals were 800%, 1,600% and 1,200%, with 100% per club. Flask can call `src.models.simulate.simulate(seed=42)` directly.

Phase 4 verification: the full pytest suite passed (28 tests in 7.61 seconds), using a workspace temporary directory and disabling pytest's cache plugin because the shared Windows pytest temp directory was inaccessible. Chrome verified fixture chips, a 5,000-run refresh, zone and squad filters, trend and radar charts, mobile widths and image loading. The original artifact directory was preserved in the workspace scratch area after a Windows access failure. The replacement bundle was regenerated from SQLite, reproduced both reported holdout metrics, and regenerated the seed-42 league forecast. Local fonts, Chart.js, Tailwind utilities and cached crests support offline use.

Launch in PowerShell from the project root:

```powershell
.\.venv\Scripts\python.exe -m flask --app app run --host 127.0.0.1 --port 5000
```

Open http://127.0.0.1:5000/.

Phase 5 verification: 34 tests passed in 20.90 seconds, including incremental xG and appearance ingestion, authentication, writer locking, CLI publication, and rollback on provider, training and simulation failures. Verified Dockerfile parsing, COPY sources, POSIX shell syntax, Render YAML, the Gunicorn command/configuration and a real HTTP response from its WSGI target. The Dockerfile also starts Gunicorn and requests the standings as a build-time smoke test. An actual Linux image build has not yet been verified in this shell.
