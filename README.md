# F1 Telemetry Explorer: Comparing Driver and Car Performance

A Streamlit app that asks where an F1 lap is won and what worn tires cost, using car telemetry from six dry 2025 races: Bahrain, Barcelona, Spielberg, Hungary, Zandvoort and Monza.

## Project Purpose

Formula 1 broadcasts show who was fastest, but rarely where on the lap or why. This project is for F1 fans and students who want to look past lap times but don't know how to work with raw car data.

**The three questions:**

1. **Speed (qualifying, the midterm question extended to six tracks):** Where on the lap is qualifying time won: top speed on the straights, or speed carried through the corners?
2. **Tires (race):** How much time does a driver lose per lap as tires age, how does that differ by compound and track, and does the loss speed up late in a stint?
3. **Duels (both):** For two real drivers, where on the lap does the gap come from in qualifying, and how does it change as both run the same tires through a race stint?

**From the midterm to the final:** the midterm used one session, the 2025 Italian GP qualifying from FastF1: Verstappen vs Norris for pole, then top speed vs corner speed across the grid. The final adds six dry races from OpenF1 with race laps, stints, pit stops and car data; grid-setting laps with corner windows timed on each lap's own clock and per-track confidence intervals; a tire model compared with a baseline, polynomial and RBF models on held-out stints and unseen races; fresh vs worn laps of the same tire set with bootstrap intervals and a Holm correction; and ten curated duels replayed through qualifying and a shared race stint, with pit stops.

**What the app does:** five tabs. The evidence is in `speed_analysis.ipynb` and `tire_degradation.ipynb`.

- **Home** (opens first): purpose and audience, the three questions, the main findings (computed from the committed data), the midterm-to-final summary, and what each tab does and how to use it.
- **Duels**: ten curated duels across the six races in the two-driver race view. A tire-age control swaps the cars' laps: Qualifying (the grid-setting laps), or a replay of the shared race stint opened at its Early, Mid or Late tire age, with the speed chart and the tire wear chart following the cars and one sentence on the gap. A driver who pits on the lap after the replay drives into a pit garage beside the start straight.
- **Data & preparation**: sources, cleaning, and how the ten duels and their laps were chosen.
- **Analysis & modeling**, two sections. **Speed analysis** (opens first): six qualifying sessions, top speed vs corner speed against lap time per track with 95% intervals, each driver's gap to pole split into corner windows and straights, a six-track summary, and any two drivers corner by corner. **Tire degradation**: tire curves, tire and fuel per lap, held-out model comparison, corner losses with 95% intervals and Holm, the model against the paired intervals, and each duel's race wear.
- **Limitations**: the four failure cases and what the data can't separate.

## Repository Contents

| File | Description |
|---|---|
| `app.py` | Streamlit app: the five tabs |
| `race.html` | Two-driver race view and speed chart (Duels tab). `app.py` fills in `__DATA__` before showing it |
| `track_assets.js`, `speed_chart.js` | Car design, smooth motion, DRS zones, corners and the speed chart, inlined into every view |
| `views.py` | Builds the view payloads from `data/views/` (no Streamlit), so tests can check them directly |
| `race_data.py` | Downloads OpenF1 race laps, stints and pit stops for the six races and applies the cleaning rules (drop reason per lap) |
| `degradation.py` | Tire models (baseline, linear, polynomial, RBF), held-out stint split, leave one race out, seed noise; writes `results/` |
| `corner_speed.py` | Picks paired fresh and worn laps from the same tire set and fetches their car data |
| `results/` | Model evaluation tables written by `degradation.py` |
| `tests/` | pytest suite for the data, models, views and app (`pip install -r requirements-dev.txt`, then `pytest -q`) |
| `data/races/`, `data/views/` | Small committed race summaries, the paired-stint data and the Duels data |
| `pipeline/` | Scripts that rebuild `data/views/` from OpenF1 (raw cache in `data/raw/`, not committed) |
| `f1_cache/2025/` | Parsed 2025 Italian GP qualifying cache, so `speed_analysis.ipynb` does not have to call the F1 API |
| `speed_analysis.ipynb` | Speed analysis notebook: the midterm Monza analysis (data loading, variable audit, data-quality checks, the two analytical questions, the lap-alignment check), extended to six 2025 qualifying sessions: grid-setting laps, pole vs P2 and any-pair corner and straight splits, six-track correlations with 95% intervals, a two-speed regression, the corner windows' share of the grid spread, each driver's gap to pole, and the midterm vs six-race comparison |
| `f1_analysis.py` | Helper functions used by the analysis notebook |
| `tire_degradation.ipynb` | Tire-degradation notebook: cleaning counts, tire curves, per-track tire and fuel terms, model comparison, paired fresh vs worn corner losses with the closure check and the 14 combinations against the model, seed noise over 20 splits, corner window width, the throttle-on shift after slow corners, and the duel selection. Runs offline from the committed data |
| `requirements.txt` | Python dependencies. FastF1 is pinned to 3.8.3 so it matches that cache |
| `AI_USE_DISCLOSURE.md` | AI-use disclosure |

## Data

**Sources:**

- [OpenF1](https://openf1.org/) (free, no login): race laps, stints, pit stops, race control, results, car data (speed, throttle, gear, DRS) and positions for six dry 2025 races: Monza, Bahrain, Barcelona, Spielberg, Hungary and Zandvoort, plus their qualifying sessions.
- Corner numbers and positions from the MultiViewer circuit API, the same source FastF1 uses for circuit info.
- [FastF1](https://docs.fastf1.dev/) 3.8.3 for the midterm 2025 Italian GP qualifying session used by the midterm part of `speed_analysis.ipynb`.

**Observation units:** for the tire model, one row is one lap of one driver in a race, with lap time, compound, tire age, lap number and a drop reason. For the corner analysis, one observation is a pair of laps from the same tire set, one early and one late in the stint. For the Duels view, one observation is a telemetry sample (about 3.7 per second) from one lap.

**Cleaning:** laps are dropped for no stint record, lap 1, pit-out, pit-in, no lap time, or being 3% or more slower than the driver's median (safety car, traffic). The Data & preparation tab and `tire_degradation.ipynb` show the counts per race.

### Data Access

You don't need to download anything by hand, and no API key is required. The app and `tire_degradation.ipynb` read only committed files in `data/` and `results/`. `speed_analysis.ipynb` reads the parsed qualifying files in `f1_cache/2025/` and the committed `data/views/quali_speed.csv` and `quali_segments.csv`.

- The F1 live-timing site often blocks cloud servers. That is why the parsed cache is in the repo.
- Only the local HTTP cache (`f1_cache/*.sqlite`) is gitignored. FastF1 rebuilds it if it needs to.
- If those `.ff1pkl` files are missing, FastF1 will try to download the session. That needs an internet connection and can take a minute or two.

### Rebuilding the view data

The app reads only committed files. To rebuild `data/views/` from OpenF1, run from the repo folder, in order:

```bash
python race_data.py && python corner_speed.py      # race laps, stints, pits, paired-lap car data
python pipeline/fetch_quali.py                      # qualifying laps, car data, positions, race results
python pipeline/compute.py                          # seconds per corner, closure, pole ceiling
python pipeline/candidates.py && python pipeline/lap_quality.py && python pipeline/select_duels.py
python pipeline/build_duels.py && python pipeline/build_views.py
python pipeline/speed.py                            # six-race grid-setting laps: quali_speed.csv, quali_segments.csv
```

Downloads are cached in `data/raw/` and skipped when present. Requests send a generic User-Agent, wait 0.4 s apart and wait out HTTP 429. With the cache in place the rebuild matches the committed files byte for byte.

## Setup and Run

Requires Python 3.10+.

```bash
# 1. Clone the repository
git clone https://github.com/harshsepi0l/f1-telemetry-explorer.git
cd f1-telemetry-explorer

# 2. (Optional) Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
```

The app opens at `http://localhost:8501`. Run the commands above from inside `f1-telemetry-explorer`. `race.html` and `data/` sit next to `app.py`.

The page opens on the Home tab.

To reproduce the analysis, stay in the same folder and run `jupyter notebook speed_analysis.ipynb`, then run all cells. It loads the qualifying session from `f1_cache/2025/`. If it says `No cached data found` or `Failed to load`:

- You started Jupyter from a different folder, or `f1_cache/2025/` did not come down with the clone.
- Do not replace `f1_cache/` with an empty folder. That makes FastF1 try the F1 website, which often fails.

`tire_degradation.ipynb` runs the same way and needs no network: it reads `data/races/`, `data/views/` and `results/`.

## Related Work

- **TracingInsights** posts F1 tire-degradation plots on [Substack](https://tracinginsights.substack.com/p/why-hamilton-lost-out-to-george-in) and in a [Streamlit app on Hugging Face](https://huggingface.co/spaces/tracinginsights/F1-analysis). It uses a fixed fuel correction of about 0.03 s per kg and a smoothed curve. It does not fit a model or test on held-out laps.
- **The [FastF1 example gallery](https://docs.fastf1.dev/gen_modules/examples_gallery/index.html)** has speed traces, gear maps, tire strategy and lap time plots for single sessions. It shows plots only, with no analysis.
- **Cappello and Hoegh, ["A State-Space Approach to Modeling Tire Degradation in Formula 1 Racing"](https://arxiv.org/abs/2512.00640)** (arXiv 2512.00640) fits a Bayesian state-space tire model to FastF1 lap times, for one driver in one race.
- **[schilamkur/F1-Tire-Degradation](https://github.com/schilamkur/F1-Tire-Degradation)** uses tree models to predict how many laps a set of tires lasts before it drops off. It predicts stint length, not lap time, and has no fuel term.
- **[TUMFTM/race-simulation](https://github.com/TUMFTM/race-simulation)** is a lap-by-lap race simulator for planning pit stops. It simulates strategy and does not fit tire wear to real lap data.

**What this project adds:** It estimates the fuel effect from the data instead of assuming it, scores linear and nonlinear tire models on whole held-out stints and on unseen races, and compares tire wear across six tracks. It measures where on the lap worn tires cost time, in seconds per corner with bootstrap confidence intervals, and checks those seconds against official lap and sector times. The Duels tab replays ten selected driver pairs through qualifying and a full shared race stint on the same tires, with the speed chart and the tire wear chart following the cars.

## Key Limitations

The Limitations tab lists these with the numbers behind them.

- **Four failure cases.** The model's predicted loss falls outside the paired-lap 95% CI for Monza Medium, Spielberg Medium, Hungary Hard and Zandvoort Medium. One linear model per race does not fit every compound.
- **One model does not transfer across tracks.** Leave-one-race-out error is clearly higher than the within-race error.
- **No evidence the loss speeds up late in a stint.** Polynomial and RBF models do not beat the linear one beyond the noise across 20 random splits.
- **Fuel and tire age move together.** Both change every lap. The fuel term is estimated from lap number, so it absorbs anything else that changes over a race (track grip, engine modes).
- **The duel replay is not the real race.** The two cars were never on track together. Each replays its own stint, lined up by tire age, often many race laps apart. The gap on screen is the difference between the two stints, not an on-track gap, and it includes the fuel difference between those race laps.
- **Duel stint replay positions.** Each lap runs at its official lap time, but within a lap a car follows that driver's nearest recorded lap, not that lap's own GPS. Laps under the safety car, pit laps and laps with broken car data are skipped.
- **Descriptive, not causal.** Driver, car and tire effects are not separated. Teammate duels share a car, which helps, but traffic and strategy still differ.
- **Speed analysis is an association.** About 20 grid-setting laps per track (15 at Zandvoort after the lap-quality filter), and teammates share a car, so the correlations are not causal and the laps are not independent. The midterm part of `speed_analysis.ipynb` covers one qualifying session (2025 Italian GP) with FastF1.
