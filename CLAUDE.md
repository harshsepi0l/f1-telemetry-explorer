# Rules for agents in this repo

Each rule says what enforces it. `pytest -q` runs every check, locally and in CI (`.github/workflows/tests.yml`).

| Rule | Enforced by |
|---|---|
| Cars, track, corners, DRS zones and the speed chart are drawn only by `track_assets.js` and `speed_chart.js`, inlined by `app.page()`. A page calls those functions; it never defines its own copy. | `tests/test_repo_rules.py::test_shared_drawing_is_defined_once` |
| A number in `app.py` prose is computed from committed data (`data/views/`, `results/`) and formatted in, not typed. New typed numbers need a line in `tests/prose_numbers.txt` with a reason, an expiry date and who approved it. | `tests/test_repo_rules.py::test_app_prose_adds_no_typed_numbers` |
| The Duels race view keeps the car design, smooth motion, DRS green zones and numbered corners. Extend `race.html` through payload options, and diff its DOM before and after. | judgment (no automated DOM diff yet) |
| Build a mock of any new feature and get the owner's approval before changing app code. | judgment |
| Mock and build only the change the owner named. Put extra visuals, chart markers or text in your reply as an offer, not in the mock or the app. (b814554 added a chart nobody asked for; the pit stop mock added chart flags and card text when the owner wanted only a garage on the map.) | judgment |
| Commit messages are a short title only: at most 64 characters, no trailing period, no body, no Co-Authored-By or AI attribution line. | `tests/test_commit_messages.py` (reads the branch's commits against origin/main) |
| Work goes on a branch and merges through a PR with green `pytest`; never push to main (main redeploys Streamlit Cloud). | GitHub branch protection on main (PR required, `pytest` check required, admins included) |
| `speed_analysis.ipynb` (midterm Monza + six-race speed) and `tire_degradation.ipynb` run offline from committed data and are saved with outputs; the midterm notebook was renamed to `speed_analysis.ipynb`. The speed tables come from `pipeline/speed.py` (`data/views/quali_speed.csv`, `quali_segments.csv`). | `tests/test_notebooks.py`, `tests/test_speed.py` |
| The app reads only committed files. Downloads go through `race_data.download` (cached in gitignored `data/raw/`, generic User-Agent, 0.4 s between calls, waits out HTTP 429). | judgment |
