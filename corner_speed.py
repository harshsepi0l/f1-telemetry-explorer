"""Speed around the lap on fresh vs worn tires, from paired laps on the same set of tires.

Each pair is one driver-stint: its first kept lap while the tires are at most FRESH_MAX_AGE laps old, and its last
kept lap at least MIN_SPAN laps of tire age later. Run `python corner_speed.py` to download the car data of every
paired lap (cached in data/raw/, not committed) and write four small files per race that the app reads:
<race>_corners.csv, <race>_pairs.csv, <race>_corner_min.csv and <race>_speed.csv.
"""
import json

import numpy as np
import pandas as pd
from scipy import stats

import degradation
import race_data

FRESH_MAX_AGE = 5   # the fresh lap's tires are at most this many laps old
MIN_SPAN = 10       # the worn lap is at least this many laps of tire age later on the same set
WINDOW = 1.0        # % of the lap either side of a corner's slowest point searched on each lap
APEX_REACH = 2.5    # % of the lap within which a corner looks for the slowest point it belongs to
MIN_DROP = 10       # km/h a slowest point sits below the fastest speed within 3% of the lap either side
GRID = np.round(np.arange(0, 100.001, 0.25), 2)
RAW_DIR = race_data.DATA_DIR.parent / "raw"
CIRCUIT_URL = "https://api.multiviewer.app/api/v1/circuits/{key}/{year}"


def load(race, name):
    # corner names stay text: "1" and "1A" are both names, not numbers
    return pd.read_csv(race_data.path(race, name), dtype={"corner": str, "group": str})


def pairs(race):
    """One row per driver-stint that has a fresh and a worn kept lap, on compounds with a tire curve."""
    df = race_data.clean(race)
    laps = df[race_data.kept(df)]
    stints = laps.groupby("compound").stint.nunique()
    laps = laps[laps.compound.isin(stints.index[stints >= degradation.MIN_STINTS])]
    first = laps.loc[laps.groupby("stint").tyre_age.idxmin()].set_index("stint")
    last = laps.loc[laps.groupby("stint").tyre_age.idxmax()].set_index("stint")
    out = pd.DataFrame({
        "compound": first.compound, "driver": first.driver,
        "fresh_lap": first.lap_number, "worn_lap": last.lap_number,
        "fresh_age": first.tyre_age.astype(int), "worn_age": last.tyre_age.astype(int),
        "fresh_time": first.lap_time_s, "worn_time": last.lap_time_s,
    }).reset_index()
    out = out[(out.fresh_age <= FRESH_MAX_AGE) & (out.worn_age - out.fresh_age >= MIN_SPAN)]
    return out.sort_values(["compound", "driver", "fresh_lap"]).reset_index(drop=True)


def raw_path(race, name):
    return RAW_DIR / race / name


def lap_rows(race):
    return race_data.load_raw(race)[0].set_index(["driver_number", "lap_number"])


def fetch(race):
    (RAW_DIR / race).mkdir(parents=True, exist_ok=True)
    key = race_data.RACES[race]
    race_data.download(f"https://api.openf1.org/v1/sessions?session_key={key}", raw_path(race, "session.json"))
    session = json.loads(raw_path(race, "session.json").read_text())[0]
    race_data.download(CIRCUIT_URL.format(key=session["circuit_key"], year=session["year"]),
                       raw_path(race, "circuit.json"))
    race_data.download(f"https://api.openf1.org/v1/drivers?session_key={key}&csv=true", race_data.path(race, "drivers"))
    laps = lap_rows(race)
    for p in pairs(race).itertuples():
        for lap in (p.fresh_lap, p.worn_lap):
            row = laps.loc[(p.driver, lap)]
            start = pd.Timestamp(row.date_start).tz_localize(None) - pd.Timedelta(seconds=2)
            end = start + pd.Timedelta(seconds=row.lap_duration + 4)
            url = (f"https://api.openf1.org/v1/car_data?session_key={key}&driver_number={p.driver}"
                   f"&date>={start.isoformat()}&date<={end.isoformat()}&csv=true")
            race_data.download(url, raw_path(race, f"car_{p.driver}_{lap}.csv"))


def lap_trace(race, laps, driver, lap):
    """Speed samples of one lap against lap %, from integrating speed over time between the timing lines."""
    row = laps.loc[(driver, lap)]
    car = pd.read_csv(raw_path(race, f"car_{driver}_{lap}.csv"))
    t = (pd.to_datetime(car.date, format="ISO8601") - pd.Timestamp(row.date_start)).dt.total_seconds().to_numpy()
    order = np.argsort(t, kind="stable")
    t, v = t[order], car.speed.to_numpy(float)[order]
    dist = np.r_[0, np.cumsum((v[1:] + v[:-1]) / 2 / 3.6 * np.diff(t))]
    d0, d1 = np.interp([0, row.lap_duration], t, dist)
    inside = (t >= 0) & (t <= row.lap_duration)
    gaps = np.diff(np.r_[0, t[inside], row.lap_duration])
    return {"pct": (dist[inside] - d0) / (d1 - d0) * 100, "speed": v[inside],
            "length_m": d1 - d0, "max_gap_s": gaps.max(), "samples": int(inside.sum())}


def corner_positions(race):
    """Corners from the circuit info, placed on the lap by their nearest point on the race's reference lap."""
    circuit = json.loads(raw_path(race, "circuit.json").read_text())
    pts, _ = race_data.load_track(race)
    x, y = pts.x.to_numpy(float), pts.y.to_numpy(float)
    dist = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    total = dist[-1] + np.hypot(x[0] - x[-1], y[0] - y[-1])
    rows = []
    for c in circuit["corners"]:
        cx, cy = c["trackPosition"]["x"], c["trackPosition"]["y"]
        i = int(np.argmin(np.hypot(x - cx, y - cy)))
        rows.append({"corner": f"{c['number']}{c.get('letter') or ''}", "pct": dist[i] / total * 100,
                     "off_track_m": np.hypot(x[i] - cx, y[i] - cy) / 10, "length_m": c["length"] / 10})
    return pd.DataFrame(rows).sort_values("pct").reset_index(drop=True)


def slowest_points(trace):
    """Grid indices where the mean trace is lowest within 1.5% either side and MIN_DROP below the 3% surroundings.
    The first and last 3% are skipped: a trace that is still accelerating at the timing line is not a corner."""
    out = []
    for i in range(12, len(GRID) - 12):
        near, wide = trace[i - 6:i + 7], trace[i - 12:i + 13]
        if trace[i] == near.min() and wide.max() - trace[i] >= MIN_DROP:
            out.append(i)
    return np.array(out, dtype=int)


def group_corners(corners, trace):
    """Corners that share one slowest point form one group (e.g. T1-2); a flat-out corner keeps its own spot."""
    lows = GRID[slowest_points(trace)]
    apex = []
    for pct in corners.pct:
        near = lows[np.abs(lows - pct) <= APEX_REACH]
        apex.append(near[np.argmin(np.abs(near - pct))] if len(near) else round(pct, 2))
    corners = corners.assign(apex=apex, flat=~np.isin(apex, lows))
    names = corners.groupby("apex").corner.agg(lambda c: c.iloc[0] if len(c) == 1 else f"{c.iloc[0]}-{c.iloc[-1]}")
    return corners.assign(group=corners.apex.map(names))


def corner_speed(trace, apex, flat):
    """Slowest speed within WINDOW of the corner's slowest point, or the speed right at a flat-out corner."""
    if flat:
        return np.interp(apex, trace["pct"], trace["speed"])
    near = np.abs(trace["pct"] - apex) <= WINDOW
    return trace["speed"][near].min() if near.any() else np.nan


def build(race):
    laps, ps = lap_rows(race), pairs(race)
    traces = {(p.driver, lap): lap_trace(race, laps, p.driver, lap)
              for p in ps.itertuples() for lap in (p.fresh_lap, p.worn_lap)}
    median_len = np.nanmedian([tr["length_m"] for tr in traces.values()])
    good = {k: abs(tr["length_m"] / median_len - 1) < 0.03 and tr["max_gap_s"] < 2 for k, tr in traces.items()}
    ps = ps[[good[(p.driver, p.fresh_lap)] and good[(p.driver, p.worn_lap)] for p in ps.itertuples()]]

    on_grid = lambda driver, lap: np.interp(GRID, traces[(driver, lap)]["pct"], traces[(driver, lap)]["speed"])
    fresh = np.array([on_grid(p.driver, p.fresh_lap) for p in ps.itertuples()])
    worn = np.array([on_grid(p.driver, p.worn_lap) for p in ps.itertuples()])
    corners = group_corners(corner_positions(race), fresh.mean(axis=0))

    groups = corners.drop_duplicates("group")
    mins = pd.DataFrame([{"stint": p.stint, "group": g.group,
                          "fresh": corner_speed(traces[(p.driver, p.fresh_lap)], g.apex, g.flat),
                          "worn": corner_speed(traces[(p.driver, p.worn_lap)], g.apex, g.flat)}
                         for p in ps.itertuples() for g in groups.itertuples()])
    speed = pd.concat([pd.DataFrame({"compound": c, "pct": GRID,
                                     "fresh": fresh[(ps.compound == c).to_numpy()].mean(axis=0),
                                     "worn": worn[(ps.compound == c).to_numpy()].mean(axis=0)})
                       for c in ps.compound.unique()])

    corners.round(3).to_csv(race_data.path(race, "corners"), index=False)
    ps.round(3).to_csv(race_data.path(race, "pairs"), index=False)
    mins.round(1).to_csv(race_data.path(race, "corner_min"), index=False)
    speed.round({"fresh": 1, "worn": 1}).to_csv(race_data.path(race, "speed"), index=False)
    return {"race": race, "pairs": len(ps), "dropped laps": sum(not ok for ok in good.values()),
            "median lap m": round(median_len), "max corner off track m": round(corners.off_track_m.max(), 1)}


def corner_stats(race, compound):
    """Worn minus fresh corner speed per corner group: mean, 95% t interval over pairs, and n pairs.
    flat marks a corner with no slowest point of its own, measured as the speed right at the corner."""
    corners = load(race, "corners").drop_duplicates("group")
    ps = load(race, "pairs")
    mins = load(race, "corner_min").merge(ps[["stint", "compound"]], on="stint")
    mins = mins[mins.compound == compound]
    diff = (mins.worn - mins.fresh).groupby(mins.group)
    out = pd.DataFrame({"mean": diff.mean(), "sd": diff.std(), "n": diff.size()})
    half = stats.t.ppf(0.975, out.n - 1) * out.sd / np.sqrt(out.n)
    out = out.assign(lo=out["mean"] - half, hi=out["mean"] + half)
    out = corners.set_index("group")[["apex", "flat"]].join(out, how="inner").reset_index()
    return out.sort_values("apex").reset_index(drop=True)[["group", "apex", "flat", "mean", "lo", "hi", "n"]]


if __name__ == "__main__":
    rows = []
    for race in race_data.RACES:
        fetch(race)
        rows.append(build(race))
    print(pd.DataFrame(rows).to_string(index=False))
