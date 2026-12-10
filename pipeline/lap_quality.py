"""Largest car-data gap (s) on every qualifying lap with cached car data (data/raw). Writes out/lap_quality.csv."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE.parent / "data" / "raw"
RACES = ["monza", "bahrain", "barcelona", "spielberg", "hungary", "zandvoort"]
rows = []
for race_dir in [RAW / race for race in RACES]:
    if not race_dir.is_dir():
        continue
    race = race_dir.name
    laps = pd.read_csv(race_dir / "quali" / "laps.csv").set_index(["driver_number", "lap_number"])
    files = list((RAW / race / "quali").glob("car_data_*.csv"))
    for f in files:
        dn, lap = (int(x) for x in f.stem.split("_")[2:4])
        row = laps.loc[(dn, lap)]
        t = (pd.to_datetime(pd.read_csv(f).date, format="ISO8601") - pd.Timestamp(row.date_start)).dt.total_seconds()
        t = np.sort(t[(t >= 0) & (t <= row.lap_duration)].to_numpy())
        rows.append({"race": race, "driver": dn, "lap": lap, "lap_time": row.lap_duration,
                     "max_gap_s": float(np.diff(np.r_[0, t, row.lap_duration]).max())})
q = pd.DataFrame(rows).drop_duplicates(["race", "driver", "lap"])
q.to_csv(HERE / "out" / "lap_quality.csv", index=False)
print(q[q.max_gap_s >= 2].to_string(index=False))
