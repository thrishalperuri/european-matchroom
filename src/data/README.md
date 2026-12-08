# Phase 1 data cache

From the project root in an active Python 3.11+ environment, run

```shell
python -m pip install -r src/data/requirements.txt
python -m src.data.fetcher --init
pytest tests/test_data.py
```

The default destination is `instance/ucl.sqlite3`. Use `--db PATH` to
initialize a separate cache. Reinitialization replaces all three data tables
in one transaction. With a provider key, the source changes to that provider
and IDs are scoped to its dataset.

Initialization also upserts 1,536 completed group and league-phase matches
from 2011/12 through 2025/26 into historical_matches. The bundled historical
seed reconciles 1,220 scores and club identities from seasons.json with the
dated OpenFootball results and adds the remaining rounds. To regenerate it,
run `python -m src.data.import_openfootball PATH_TO_CHECKOUT` with the
source at commit abfaeddc2ee3d14f99ecc163c9ddb46cb4d67cef.
[OpenFootball source](https://github.com/openfootball/champions-league/tree/abfaeddc2ee3d14f99ecc163c9ddb46cb4d67cef)

Install src/models/requirements.txt and run `python -m src.models.train`
to regenerate artifacts/match_models.joblib and artifacts/evaluation.json.
Features include lagged 5- and 10-match EMAs, historical Elo and days since
the last observed UCL league/group match within the season. They omit
domestic fixtures and player minutes. Missing xG uses observed goals from
that side of the completed match. Dated squad values can be loaded into
squad_values using the same club names and a date of first availability.
The offline seed has no dated valuations. Missing ratios remain null.

The historical evaluation model uses three expanding date-grouped fit and
calibration splits. Holdout features update after each completed match date.
The production classifier refits this ensemble on all completed dates.
Separate Poisson regressors estimate home and away goal means. At inference,
scoreline probabilities within each outcome are rescaled to the calibrated
home/draw/away totals. The Brier score sums squared errors across all three
classes per match, on a scale of 0 to 2. Calibration bins use ten fixed
probability intervals per outcome and include sample counts.

For live retrieval, set `FOOTBALL_API_KEY` and `FOOTBALL_PROVIDER` in a
project-root .env file or in the environment. Provider choices are
`football-data` (football-data.org v4, default) and `api-football`
(API-Sports v3). The account needs 2026 Champions League fixtures and team
squad access. Incomplete schedules and provider failures abort the refresh.

## Offline snapshot

The seed represents the field before matchday six on 7 December 2026.
It includes dates and scores for 90 completed matches and the remaining 54
fixtures. Completed fixtures have date precision. Scheduled kickoffs are
stored in UTC. Fixtures in the same date-only group must stay together in
chronological feature calculation and validation.
[UEFA fixture list](https://www.uefa.com/uefachampionsleague/news/02a8-2174c9e9019d-f909a77bd77a-1000/)

Each entry in seed/clubs.json identifies its UEFA squad page (append
`squad/` to the club URL). Squad rows contain shirt number, full name,
display name, position, nationality, age and published goals. Published
player totals may include qualifying rounds. Goalkeeper goals are unknown
because UEFA's corresponding column measures goals conceded. Club Elo and
market value are illustrative seed estimates. Coefficients, xG, assists,
minutes and other unavailable fields are nullable. Stadium names describe
club grounds, which can differ from a fixture's venue.
[UEFA club directory](https://www.uefa.com/uefachampionsleague/clubs/)

Player availability is joined within each club from the project's dated
player_availability.json snapshot. Only matched reports receive a status.
A missing status means unknown. Players absent from the published roster
remain in the original report. The status applies to the report date.

Offline team crest URLs resolve to bundled PNG files. Live adapters store
provider image URLs in SQLite. Both entity classes expose fallback_image_url
as a self-contained SVG monogram for missing photos and image-load errors.
The seed uses the football-logos collection, with Sabah and Slovan Bratislava
crests from FotMob. [Crest collection](https://github.com/luukhopman/football-logos)
