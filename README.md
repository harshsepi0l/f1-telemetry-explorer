# F1 Telemetry Explorer: Comparing Driver and Car Performance

A Streamlit app that follows one story through six dry 2025 races: tire age lowers corner speed, lower corner speed costs seconds in each corner, and those seconds add up to the lap time, with the qualifying pole lap as the grip ceiling.

## Project Purpose

Formula 1 broadcasts show who was fastest, but rarely where on the lap or why. This project is for F1 fans and students who want to look past lap times but don't know how to work with raw car data.

**Primary question:** Where on the lap does one driver gain time over another in qualifying, and does that gain come from straight-line speed or corner speed?

**What the app does:** six tabs.

- **Home**: pick a race and compound. Three cars replay the pole lap, the mean fresh race lap and the mean worn race lap at their recorded lap times on the real track, with DRS zones and numbered corners. Two toggles add the three-line speed chart and the tire degradation chart (cumulative seconds lost to wear; its dot follows the worn car). Below: seconds lost per corner window with 95% CIs and Holm, and the whole-lap loss against the model.
- **Duels**: ten curated qualifying duels across the six races, each in the two-driver race view, with per-corner time differences and both drivers' race tire wear. The original Monza any-two-drivers view sits at the bottom.
- **Tire analysis**: tire curve, fresh vs worn speed, paired corner losses, driver wear, the stint replay and the per-track tables.
- **Data & preparation**, **Analysis & modeling**, **Limitations**: sources, cleaning, model results (held-out stints, leave one race out) and the four failure cases.

## Repository Contents

| File | Description |
|---|---|
| `app.py` | Streamlit app. Loads the session and passes the two laps into `race.html` |
| `race.html` | Two-driver race view and speed chart (Duels tab). `app.py` fills in `__DATA__` before showing it |
| `home.html` | Home viewer: pole, fresh and worn cars on one track |
| `track_assets.js`, `speed_chart.js` | Car design, smooth motion, DRS zones, corners and the speed chart, inlined into every view |
| `views.py` | Builds the view payloads from `data/views/` (no Streamlit), so tests can check them directly |
| `data/races/`, `data/views/` | Small committed race summaries and the Home and Duels data |
| `pipeline/` | Scripts that rebuild `data/views/` from OpenF1 (raw cache in `data/raw/`, not committed) |
| `f1_cache/2025/` | Parsed 2025 Italian GP qualifying cache, so the app does not have to call the F1 API |
| `analysis.ipynb` | Main analysis notebook: data loading, variable audit, data-quality checks, the two analytical questions, and the lap-alignment check |
| `f1_analysis.py` | Helper functions used by the analysis notebook |
| `requirements.txt` | Python dependencies. FastF1 is pinned to 3.8.3 so it matches that cache |
| `AI_USE_DISCLOSURE.md` | AI-use disclosure |

## Data

**Source:** [FastF1](https://docs.fastf1.dev/) 3.8.3, a Python library that wraps Formula 1's official live-timing feed.

**Session:** 2025 Italian Grand Prix, Qualifying (`fastf1.get_session(2025, "Italian Grand Prix", "Q")`).

**Observation unit:** One row is one telemetry sample from a driver's fastest qualifying lap: speed, throttle, brake, gear, DRS, RPM, X/Y position, and distance. Driver, team, lap time, and tire information (compound, tire age, new/used set) come from the laps table and are attached to each sample.

**Size:** About 12,000 telemetry rows × 25 columns (20 drivers, roughly 600 samples each), plus a laps table of 315 rows × 31 columns.

### Data Access

You don't need to download anything by hand, and no API key is required. The parsed qualifying files are already in `f1_cache/2025/`, so a normal run loads from those files.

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

The app opens at `http://localhost:8501`. Run the commands above from inside `f1-telemetry-explorer`. The cache and `race.html` sit next to `app.py`.

In the terminal you should see `Using cached data` and then `Finished loading data for 20 drivers`. That means it used the files in the repo and did not download the session. The first load still takes a few seconds because the telemetry files are large.

If the terminal says `No cached data found` or `Failed to load`:

- You started Streamlit from a different folder, or `f1_cache/2025/` did not come down with the clone.
- Do not replace `f1_cache/` with an empty folder. That makes FastF1 try the F1 website, which often fails.

The page opens on the Home tab. The Monza two-driver view is at the bottom of the Duels tab, under **Race around Monza**, with the lap and sector times under that. Corner numbers come from a small extra lookup. If that lookup fails, the race and the speed chart still run.

To reproduce the analysis, stay in the same folder and run `jupyter notebook analysis.ipynb`, then run all cells. The notebook uses the same cache.

## Related Work

- **TracingInsights** posts F1 tire-degradation plots on [Substack](https://tracinginsights.substack.com/p/why-hamilton-lost-out-to-george-in) and in a [Streamlit app on Hugging Face](https://huggingface.co/spaces/tracinginsights/F1-analysis). It uses a fixed fuel correction of about 0.03 s per kg and a smoothed curve. It does not fit a model or test on held-out laps.
- **The [FastF1 example gallery](https://docs.fastf1.dev/gen_modules/examples_gallery/index.html)** has speed traces, gear maps, tire strategy and lap time plots for single sessions. It shows plots only, with no analysis.
- **Cappello and Hoegh, ["A State-Space Approach to Modeling Tire Degradation in Formula 1 Racing"](https://arxiv.org/abs/2512.00640)** (arXiv 2512.00640) fits a Bayesian state-space tire model to FastF1 lap times, for one driver in one race.
- **[schilamkur/F1-Tire-Degradation](https://github.com/schilamkur/F1-Tire-Degradation)** uses tree models to predict how many laps a set of tires lasts before it drops off. It predicts stint length, not lap time, and has no fuel term.
- **[TUMFTM/race-simulation](https://github.com/TUMFTM/race-simulation)** is a lap-by-lap race simulator for planning pit stops. It simulates strategy and does not fit tire wear to real lap data.

**What this project adds:** The app lets someone with no coding background compare any two drivers' qualifying laps corner by corner, with the race view and the speed chart linked together. The final version extends this to race stints. It estimates the fuel effect from the data instead of assuming it, scores linear and nonlinear tire models on whole held-out stints, and compares tire wear across tracks with low and high wear.

## Key Limitations

- **One session, one lap per driver.** The app is only 2025 Italian GP qualifying, and only each driver's fastest lap. Gaps can still come from setup, fuel load, or a tow, not just the car or the driver.
- **Irregular telemetry sampling.** Car data comes in about every 0.2–0.3 s. Corner minimums are approximate, and integrating speed over distance is a bad way to measure time gaps: integrated lap length differs by about 30 m between drivers. Official sector times are used instead.
- **Tires and DRS barely change here.** Every fastest lap was on Softs (19 of 20 on a fresh set) and every driver had DRS open for about 1.5 km. This session cannot show how tires or DRS affect performance. That needs race data.
- **Brake is on/off only.** The channel says whether the driver is braking, not how hard.
- **Descriptive, not causal.** The analysis cannot split the car from the driver. n = 20 and teammates share cars, so the grid correlations are just associations.
- **Untimed laps dropped.** Out/in laps have no lap time. I dropped them rather than filling them in.
- **Corners are on the map.** The next data change is race stints, where tire compound, tire age, and DRS actually change.
