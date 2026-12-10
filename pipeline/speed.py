"""Six-race qualifying speed tables: data/views/quali_speed.csv (one row per driver's grid-setting lap) and
data/views/quali_segments.csv (clock time through each corner window and straight of that lap, in lap order).

The grid-setting lap is the lap whose time matches the driver's last qualifying segment time in session_result
(Q3, Q2 or Q1). A lap is usable (ok) when its car data has no gap of 2 s or more and its integrated length is within
3% of the track's median. Reads data/raw; a missing car-data file is fetched once through race_data.download.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE)); sys.dont_write_bytecode = True
import core  # noqa: E402
import corner_speed as cs  # noqa: E402
import race_data  # noqa: E402

RAW = REPO / "data" / "raw"
OUT = REPO / "data" / "views"
API = "https://api.openf1.org/v1"
QUALI = {"monza": 9908, "bahrain": 10010, "barcelona": 9967, "spielberg": 9951, "hungary": 9924, "zandvoort": 9916}
MAX_GAP_S = 2.0
MAX_LENGTH_OFF = 0.03
MATCH_S = 0.002


def grid_time(durations):
    """session_result duration is a list [Q1, Q2, Q3]; the last time set is the one that set the grid slot."""
    times = [float(x) for x in str(durations).strip("[]").split(",") if x.strip() not in ("None", "nan", "")]
    return times[-1] if times else None


def car_file(race, sk, driver, lap):
    f = RAW / race / "quali" / f"car_data_{driver}_{int(lap.lap_number)}.csv"
    if not f.exists():
        start = pd.Timestamp(lap.date_start).tz_localize(None)
        a = (start - pd.Timedelta(seconds=3)).isoformat()
        b = (start + pd.Timedelta(seconds=lap.lap_duration + 3)).isoformat()
        race_data.download(f"{API}/car_data?session_key={sk}&driver_number={driver}&date>={a}&date<={b}&csv=true", f)
    return f


def lap_rows(race, sk):
    d = RAW / race / "quali"
    result = pd.read_csv(d / "session_result.csv")
    laps = pd.read_csv(d / "laps.csv").dropna(subset=["lap_duration"])
    drivers = pd.read_csv(d / "drivers.csv").set_index("driver_number")
    segs = core.segments(race)
    groups = cs.load(race, "corners").groupby("group", sort=False).agg(apex=("apex", "first"), flat=("flat", "first"))
    rows, seg_rows = [], []
    for r in result.sort_values("position").itertuples():
        best = grid_time(r.duration)
        if best is None:
            continue
        own = laps[laps.driver_number == r.driver_number]
        lap = own.iloc[(own.lap_duration - best).abs().argmin()]
        if abs(lap.lap_duration - best) > MATCH_S:
            raise ValueError(f"{race} car {r.driver_number}: no lap matches the grid time {best}")
        car = pd.read_csv(car_file(race, QUALI[race], r.driver_number, lap))
        car["date"] = pd.to_datetime(car.date, format="ISO8601").dt.tz_localize(None)
        row = pd.Series({"date_start": pd.Timestamp(lap.date_start).tz_localize(None).isoformat(),
                         "lap_duration": lap.lap_duration, "duration_sector_1": lap.duration_sector_1,
                         "duration_sector_2": lap.duration_sector_2})
        tr = core.trace(car, row)
        times = [core.seg_time_clock(tr, s["ranges"]) for s in segs]
        slow = [cs.corner_speed(tr, g.apex, g.flat) for g in groups.itertuples() if not g.flat]
        code = drivers.loc[r.driver_number, "name_acronym"]
        rows.append({"race": race, "pos": int(r.position), "driver": int(r.driver_number), "code": code,
                     "team": drivers.loc[r.driver_number, "team_name"],
                     "color": "#" + str(drivers.loc[r.driver_number, "team_colour"]),
                     "lap_number": int(lap.lap_number), "grid_time": best, "lap_time": lap.lap_duration,
                     "top_speed": float(tr["speed"].max()), "trap": lap.st_speed,
                     "corner_min_mean": float(np.mean(slow)),
                     "corner_time": sum(t for s, t in zip(segs, times) if s["kind"] == "corner"),
                     "straight_time": sum(t for s, t in zip(segs, times) if s["kind"] == "straight"),
                     "length_m": tr["length_m"], "max_gap_s": float(np.diff(tr["tt"]).max())})
        seg_rows += [{"race": race, "code": code, "order": i, "seg": s["name"], "kind": s["kind"], "t": t}
                     for i, (s, t) in enumerate(zip(segs, times))]
    return rows, seg_rows


def build():
    rows, seg_rows = [], []
    for race, sk in QUALI.items():
        r, s = lap_rows(race, sk)
        rows += r
        seg_rows += s
    df = pd.DataFrame(rows)
    length_off = (df.length_m / df.groupby("race").length_m.transform("median") - 1).abs()
    df["ok"] = (length_off <= MAX_LENGTH_OFF) & (df.max_gap_s < MAX_GAP_S)
    pole = df[df.pos == 1].set_index("race")
    for k in ("lap", "corner", "straight"):
        df[f"{k}_gap"] = df[f"{k}_time"] - df.race.map(pole[f"{k}_time"])
    df.round(4).to_csv(OUT / "quali_speed.csv", index=False)
    pd.DataFrame(seg_rows).round(4).to_csv(OUT / "quali_segments.csv", index=False)
    return df


if __name__ == "__main__":
    out = build()
    print(out.groupby("race", sort=False).agg(laps=("ok", "size"), ok=("ok", "sum")))
    print(out[~out.ok][["race", "pos", "code", "length_m", "max_gap_s"]])
