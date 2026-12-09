"""Qualifying and race-result cache for the six races, from OpenF1, into data/raw/<race>/quali/ and race/.

Per race: the qualifying session_result, laps, drivers and race_control; car_data and location for every driver's
fastest qualifying lap and for the front row's grid-setting lap (their Q3 time); and the race session_result and
race_control. Files already in the cache are not fetched again (race_data.download: generic User-Agent, 0.4 s
between requests, waits out HTTP 429). Writes data/raw/quali_index.json (the front row's laps).
"""
import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import race_data  # noqa: E402

RAW = REPO / "data" / "raw"
API = "https://api.openf1.org/v1"
QUALI = {"monza": 9908, "bahrain": 10010, "barcelona": 9967, "spielberg": 9951, "hungary": 9924, "zandvoort": 9916}


def q_times(s):
    return [None if v in ("None", "nan", "") else float(v) for v in s.strip("[]").split(",")]


def lap_data(race, sk, lap):
    """car_data and location for one lap, 3 s either side."""
    dn, ln = int(lap.driver_number), int(lap.lap_number)
    start = pd.Timestamp(lap.date_start).tz_localize(None)
    a, b = (start - pd.Timedelta(seconds=3)).isoformat(), (start + pd.Timedelta(seconds=lap.lap_duration + 3)).isoformat()
    for ep in ("car_data", "location"):
        race_data.download(f"{API}/{ep}?session_key={sk}&driver_number={dn}&date>={a}&date<={b}&csv=true",
                           RAW / race / "quali" / f"{ep}_{dn}_{ln}.csv")


def main():
    index = {}
    for race, sk in QUALI.items():
        d = RAW / race / "quali"
        d.mkdir(parents=True, exist_ok=True)
        (RAW / race / "race").mkdir(parents=True, exist_ok=True)
        for ep in ("session_result", "laps", "drivers", "race_control"):
            race_data.download(f"{API}/{ep}?session_key={sk}&csv=true", d / f"{ep}.csv")
        for ep in ("session_result", "race_control"):
            race_data.download(f"{API}/{ep}?session_key={race_data.RACES[race]}&csv=true",
                               RAW / race / "race" / f"{ep}.csv")
        laps = pd.read_csv(d / "laps.csv").dropna(subset=["lap_duration"])
        for lap in laps.loc[laps.groupby("driver_number").lap_duration.idxmin()].itertuples():
            lap_data(race, sk, lap)
        rows = []
        for r in pd.read_csv(d / "session_result.csv").sort_values("position").head(2).itertuples():
            best = q_times(r.duration)[2]
            mine = laps[laps.driver_number == r.driver_number]
            lap = mine.iloc[(mine.lap_duration - best).abs().argmin()]
            assert abs(lap.lap_duration - best) < 0.002, (race, r.driver_number, best, lap.lap_duration)
            lap_data(race, sk, lap)
            rows.append({"driver": int(r.driver_number), "position": int(r.position), "q": q_times(r.duration),
                         "lap": int(lap.lap_number), "lap_time": best, "fastest_in_laps": float(mine.lap_duration.min())})
        index[race] = {"session_key": sk, "top2": rows}
        print(race, [(x["driver"], x["lap"], x["lap_time"]) for x in rows])
    (RAW / "quali_index.json").write_text(json.dumps(index, indent=1))


if __name__ == "__main__":
    main()
