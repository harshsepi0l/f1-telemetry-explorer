"""Download raw OpenF1 laps, stints, pit stops, one reference lap of car positions and the car data of a fresh and a
worn lap per compound for the six 2025 races."""
import os
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

RACES = {"monza": 9912, "bahrain": 10014, "barcelona": 9971,
         "spielberg": 9955, "hungary": 9928, "zandvoort": 9920}
ENDPOINTS = {"laps": "laps", "stints": "stints", "pit": "pits"}
TRACK_DRIVER = 81
MIN_STINTS = 8  # a compound needs this many kept stints for a tire curve
COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]
DATA_DIR = Path(__file__).resolve().parent / "data" / "races"


def path(race, name):
    return DATA_DIR / f"{race}_{name}.csv"


def download(url, out):
    if out.exists() and out.stat().st_size > 0:
        return
    with urllib.request.urlopen(url, timeout=60) as resp:
        body = resp.read()
        if resp.status != 200 or not body:
            raise RuntimeError(f"{url} returned status {resp.status} with {len(body)} bytes")
    tmp = out.with_suffix(".tmp")
    tmp.write_bytes(body)
    os.replace(tmp, out)
    time.sleep(0.4)


def fetch(race):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for endpoint, name in ENDPOINTS.items():
        download(f"https://api.openf1.org/v1/{endpoint}?session_key={RACES[race]}&csv=true", path(race, name))
    fetch_track(race)
    fetch_speed(race)


def reference_lap(race):
    """TRACK_DRIVER's kept lap closest to that driver's median kept lap time, as a row of the raw laps file."""
    df = clean(race)
    laps = df[kept(df) & (df.driver == TRACK_DRIVER)]
    lap_number = laps.lap_number[(laps.lap_time_s - laps.lap_time_s.median()).abs().idxmin()]
    raw = load_raw(race)[0]
    return raw[(raw.driver_number == TRACK_DRIVER) & (raw.lap_number == lap_number)].iloc[0]


def lap_url(race, endpoint, lap):
    start = pd.Timestamp(lap.date_start).tz_localize(None)
    end = start + pd.Timedelta(seconds=lap.lap_duration)
    return (f"https://api.openf1.org/v1/{endpoint}?session_key={RACES[race]}&driver_number={lap.driver_number}"
            f"&date>={start.isoformat()}&date<={end.isoformat()}&csv=true")


def fetch_track(race):
    download(lap_url(race, "location", reference_lap(race)), path(race, "track"))


def curve_compounds(race):
    df = clean(race)
    stints = df[kept(df)].groupby("compound").stint.nunique()
    return [c for c in COMPOUNDS if stints.get(c, 0) >= MIN_STINTS]


def speed_laps(race, compound):
    """Raw rows of the lowest and highest tire age kept laps in one stint on this compound: TRACK_DRIVER's longest
    kept stint, or the longest kept stint of any driver when TRACK_DRIVER has none of 8 or more laps."""
    df = clean(race)
    laps = df[kept(df) & (df.compound == compound)]
    sizes = laps.groupby("stint").size()
    own = sizes[sizes.index.str.startswith(f"{TRACK_DRIVER}_")]
    stint = own.idxmax() if len(own) and own.max() >= 8 else sizes.idxmax()
    picked = laps[laps.stint == stint].sort_values("tyre_age").iloc[[0, -1]]
    raw = load_raw(race)[0].set_index(["driver_number", "lap_number"])
    rows = raw.loc[list(zip(picked.driver, picked.lap_number))].reset_index()
    return rows.assign(tyre_age=picked.tyre_age.astype(int).to_numpy())


def speed_path(race, lap):
    return path(race, f"car_{lap.driver_number}_{lap.lap_number}")


def fetch_speed(race):
    for compound in curve_compounds(race):
        for _, lap in speed_laps(race, compound).iterrows():
            download(lap_url(race, "car_data", lap), speed_path(race, lap))


def load_speed(race, compound):
    """(lap row, car data) for the fresh and the worn lap, with t in seconds from the lap start and pct of the lap
    distance from integrated speed (as FastF1's add_distance does), measured from the timing line at both ends."""
    out = []
    for _, lap in speed_laps(race, compound).iterrows():
        tel = pd.read_csv(speed_path(race, lap))
        t = (pd.to_datetime(tel.date, format="ISO8601") - pd.Timestamp(lap.date_start)).dt.total_seconds()
        tel = tel.assign(t=t)[(t >= 0) & (t <= lap.lap_duration)].drop_duplicates("t").reset_index(drop=True)
        v, t = tel.speed.to_numpy() / 3.6, tel.t.to_numpy()
        dist = v[0] * t[0] + np.r_[0, np.cumsum(v[1:] * np.diff(t))]
        total = dist[-1] + v[-1] * (lap.lap_duration - t[-1])
        out.append((lap, tel.assign(pct=dist / total * 100)))
    return out


def load_track(race):
    """Positions of the reference lap with t in seconds from the lap start, plus driver, lap and duration."""
    lap = reference_lap(race)
    pts = pd.read_csv(path(race, "track"))
    t = (pd.to_datetime(pts.date, format="ISO8601") - pd.Timestamp(lap.date_start)).dt.total_seconds()
    pts = pts.assign(t=t)[(t >= 0) & (t <= lap.lap_duration)].drop_duplicates("t")
    ref = {"driver": TRACK_DRIVER, "lap": int(lap.lap_number), "duration": float(lap.lap_duration)}
    return pts[["t", "x", "y"]].reset_index(drop=True), ref


def load_raw(race):
    return tuple(pd.read_csv(path(race, name)) for name in ENDPOINTS.values())


def kept(df):
    return df.drop_reason == ""


def slow(df):
    median = df.lap_duration.where(kept(df)).groupby(df.driver_number).transform("median")
    return ~(df.lap_duration < 1.03 * median)


DROP_RULES = {
    "no_stint": lambda df: df.stint_number.isna(),
    "lap_1": lambda df: ~(df.lap_number > 1),
    "pit_out": lambda df: df.is_pit_out_lap != False,
    "pit_in": lambda df: df.in_pits,
    "no_time": lambda df: df.lap_duration.isna(),
    "slow": slow,
}


def clean(race):
    laps, stints, pits = load_raw(race)
    df = laps.merge(stints[["driver_number", "stint_number", "lap_start", "lap_end", "compound", "tyre_age_at_start"]],
                    on="driver_number")
    df = df[(df.lap_number >= df.lap_start) & (df.lap_number <= df.lap_end)]
    df = df.drop_duplicates(["driver_number", "lap_number"])
    df = laps.merge(df[["driver_number", "lap_number", "stint_number", "lap_start", "compound", "tyre_age_at_start"]],
                    on=["driver_number", "lap_number"], how="left")
    df["in_pits"] = df.set_index(["driver_number", "lap_number"]).index.isin(
        pits.set_index(["driver_number", "lap_number"]).index)
    df["drop_reason"] = ""
    for reason, rule in DROP_RULES.items():
        df.loc[kept(df) & rule(df), "drop_reason"] = reason
    lap_time = df.lap_duration.where(kept(df))
    stint_number = df.stint_number.astype("Int64")
    return pd.DataFrame({
        "race": race,
        "driver": df.driver_number,
        "lap_number": df.lap_number,
        "lap_time_s": df.lap_duration,
        "compound": df.compound,
        "stint_number": stint_number,
        "stint": (df.driver_number.astype(str) + "_" + stint_number.astype(str)).where(stint_number.notna()),
        "tyre_age": df.tyre_age_at_start + df.lap_number - df.lap_start,
        "rel_time": lap_time - lap_time.groupby(df.driver_number).transform("mean"),
        "drop_reason": df.drop_reason,
    })


def clean_all():
    return pd.concat([clean(race) for race in RACES], ignore_index=True)


if __name__ == "__main__":
    rows = []
    for race, key in RACES.items():
        fetch(race)
        laps, stints, pits = load_raw(race)
        rows.append({"race": race, "session_key": key, "laps": len(laps),
                     "stints": len(stints), "pits": len(pits)})
    print(pd.DataFrame(rows).to_string(index=False))
