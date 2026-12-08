# Engineering rules

Build the 2026/27 Champions League application in the phases in PLANS.md.
Stop at each requested verification gate. Use Python 3.11+, Flask, SQLite
through SQLAlchemy, pandas, NumPy, scikit-learn and LightGBM. Use Jinja,
Tailwind CSS and Chart.js for the broadcast dashboard.

## Data and evaluation

Keep credentials in the environment or an untracked .env file. Cache fixtures,
squads and image references locally. Provide an SVG fallback for every image.
Distinguish demonstration data, estimates and observed results. Refresh the
cache atomically. Preserve missing scores for unplayed matches.

Build features from information available before kickoff. Shift rolling
statistics before use. Split chronologically by kickoff, keep simultaneous
fixtures together and train calibration on earlier data than the evaluation
period. Never use random folds, future results or present-day squad values
as historical observations. Report multiclass log loss and Brier score.

## Planned API contracts

- /api/predict returns home/draw/away probabilities, five scorelines and the pre-match feature breakdown for the selected clubs.
- /api/table returns 36 club projections with points, goal difference and probabilities of positions 1–8, 9–24 and 25–36.
- /api/teams/<id> returns club details, recent form, xG trend and squad.
- /api/players/<id> returns player details, per-90 metrics and positional comparisons.

Serve JSON errors for invalid selections and unknown IDs. Use accessible
labels, midnight navy #060B1E and responsive tables. Test each phase through
its documented entry point.
