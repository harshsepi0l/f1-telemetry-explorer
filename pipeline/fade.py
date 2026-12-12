"""Tire fade for the 10 duels: every race lap of both drivers, with the time lost in each corner window and straight
(core.segments) against the first measured lap on the same set of tires, fuel removed.
out/fade.json: {duel id: {segs: [{name, kind, ranges}], drivers: [[{lap, stint, compound, age, why, loss}]]}}.
why is race_data.clean's drop reason, or "bad_data" when the car data has a gap of MAX_GAP_S or more or a length more
than MAX_LEN_OFF from the driver's median lap; loss is only on the other laps. Fuel: the duel's fuel_s_per_lap times the
laps since that first lap, spread over the segments by their share of it. Car data is cached in data/raw/<race>/race/.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
import build_duels  # noqa: E402
import core  # noqa: E402
import race_data  # noqa: E402

RAW = HERE.parent / "data" / "raw"
MAX_GAP_S = 2.0
MAX_LEN_OFF = 0.03


def seg_times(race, dn, lap, row, segs):
    f = RAW / race / "race" / f"car_data_{dn}_{lap}.csv"
    start = pd.Timestamp(row.date_start).tz_localize(None) - pd.Timedelta(seconds=2)
    end = start + pd.Timedelta(seconds=row.lap_duration + 4)
    build_duels.get(f"https://api.openf1.org/v1/car_data?session_key={race_data.RACES[race]}&driver_number={dn}"
                    f"&date>={start.isoformat()}&date<={end.isoformat()}&csv=true", f)
    tr = core.trace(pd.read_csv(f), row)
    gap = np.diff(np.r_[0, tr["t"], row.lap_duration]).max()
    return np.array([core.seg_time_clock(tr, s["ranges"]) for s in segs]), gap, tr["length_m"]


def driver_laps(race, dn, segs, fuel):
    rows = race_data.load_raw(race)[0].set_index(["driver_number", "lap_number"])
    laps = race_data.clean(race)
    laps = laps[(laps.driver == dn) & laps.stint_number.notna()].sort_values("lap_number")  # no_stint: no tire data
    measured = {int(r.lap_number): seg_times(race, dn, int(r.lap_number), rows.loc[(dn, r.lap_number)], segs)
                for r in laps.itertuples() if not r.drop_reason}
    median_len = np.nanmedian([m[2] for m in measured.values()])
    out, first = [], {}
    for r in laps.itertuples():
        lap, stint = int(r.lap_number), int(r.stint_number)
        e = {"lap": lap, "stint": stint, "compound": r.compound, "age": int(r.tyre_age), "why": r.drop_reason}
        if lap in measured:
            t, gap, length = measured[lap]
            if not (gap < MAX_GAP_S and abs(length / median_len - 1) <= MAX_LEN_OFF):  # NaN: car read 0 km/h
                e["why"] = "bad_data"
            else:
                ref = measured[first.setdefault(stint, lap)][0]
                e["loss"] = [round(float(x), 3) for x in t - ref - fuel * (lap - first[stint]) * ref / ref.sum()]
        out.append(e)
    return out


def main():
    duels = json.loads((HERE / "out" / "duels10.json").read_text())
    fade = {}
    for d in duels:
        segs = core.segments(d["race"])
        fade[d["id"]] = {"segs": [{"name": s["name"], "kind": s["kind"], "ranges": [list(map(float, r)) for r in s["ranges"]]}
                                  for s in segs],
                         "drivers": [driver_laps(d["race"], dr["number"], segs, d["fuel_s_per_lap"]) for dr in d["drivers"]]}
        print(d["id"], [sum("loss" in e for e in x) for x in fade[d["id"]]["drivers"]], flush=True)
    (HERE / "out" / "fade.json").write_text(json.dumps(fade, separators=(",", ":")))


if __name__ == "__main__":
    main()
