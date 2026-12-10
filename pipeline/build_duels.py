"""Payload for the 10 selected duels.
out/duels10.json: per duel, both drivers in race.html's drivers shape (tel t/pct/speed/throttle/gear/drs, pos t/x/y),
lap times, sectors, DRS zones, numbered corners, per-corner-window time differences, and both drivers' race stints
(fuel-corrected laps, OLS slope with 95% CI, small-sample flag) plus the race model slope, and the Early, Mid and
Late stint race laps for both drivers at the same tire age (rule in duel_states.py) with their corner-window differences,
and the laps the stint replay runs (duel_states.replay).
out/duels10_compact.json: the same on a 0.5% grid. Car data comes from data/raw, fetched from OpenF1 if missing.
"""
import sys
sys.dont_write_bytecode = True
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core  # noqa: E402
import duel_states  # noqa: E402
from candidates import stint_slopes, q_times, MIN_LAPS, SPLIT  # noqa: E402

cs = core.cs
QRAW = P3 = RAW = HERE.parent / "data" / "raw"
OUT = HERE / "out"
QUALI = {"monza": 9908, "bahrain": 10010, "barcelona": 9967, "spielberg": 9951, "hungary": 9924, "zandvoort": 9916}
TRACKS = {"monza": "Monza", "bahrain": "Bahrain", "barcelona": "Barcelona", "spielberg": "Spielberg",
          "hungary": "Hungary", "zandvoort": "Zandvoort"}
NOTES = {("barcelona", "VER"): "VER's P10 includes a 10 s time penalty for causing a collision (race control, lap 66), "
                               "so the finishing order is not a tire effect alone.",
         ("barcelona", "ALB"): "ALB retired after 27 laps, so there is no finishing comparison.",
         ("zandvoort", "NOR"): "NOR retired after 64 laps, so there is no finishing comparison."}
G = np.round(np.arange(0, 100.001, 0.5), 2)


def r(x, n=3):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


def get(url, out):
    if out.exists() and out.stat().st_size > 0:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(6):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "generic-data-client/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = resp.read()
            break
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            time.sleep(float(e.headers.get("Retry-After") or 10))
    out.write_bytes(body)
    time.sleep(0.4)


def lap_files(race, dn, lap, row):
    files = {}
    for ep in ("car_data", "location"):
        cached = P3 / race / "quali" / f"{ep}_{dn}_{lap}.csv"
        mine = RAW / race / "quali" / f"{ep}_{dn}_{lap}.csv"
        if not cached.exists():
            start = pd.Timestamp(row.date_start).tz_localize(None)
            a = (start - pd.Timedelta(seconds=3)).isoformat()
            b = (start + pd.Timedelta(seconds=row.lap_duration + 3)).isoformat()
            get(f"https://api.openf1.org/v1/{ep}?session_key={QUALI[race]}&driver_number={dn}"
                f"&date>={a}&date<={b}&csv=true", mine)
        files[ep] = cached if cached.exists() else mine
    return files


def lap_payload(files, row):
    """One lap's trace (for the corner windows) and its race.html fields, from its car_data and location files."""
    car = pd.read_csv(files["car_data"])
    tr = core.trace(car, row)
    t = (pd.to_datetime(car.date, format="ISO8601") - pd.Timestamp(row.date_start)).dt.total_seconds().to_numpy()
    o = np.argsort(t, kind="stable")
    sub = car.iloc[o][(t[o] >= 0) & (t[o] <= row.lap_duration)]
    loc = pd.read_csv(files["location"])
    lt = (pd.to_datetime(loc.date, format="ISO8601") - pd.Timestamp(row.date_start)).dt.total_seconds()
    keep = (lt >= 0) & (lt <= row.lap_duration) & ((loc.x != 0) | (loc.y != 0))
    return tr, {
        "lap_time": r(row.lap_duration),
        "sectors": [r(row.duration_sector_1), r(row.duration_sector_2), r(row.duration_sector_3)],
        "tel": {"t": [r(x) for x in tr["t"]], "pct": [r(x) for x in tr["pct"]],
                "speed": [r(x, 1) for x in tr["speed"]], "throttle": [r(x, 1) for x in tr["throttle"]],
                "gear": [int(g) for g in sub.n_gear], "drs": [int(x >= 10) for x in sub.drs]},
        "pos": {"t": [r(x) for x in lt[keep]], "x": loc.x[keep].tolist(), "y": loc.y[keep].tolist()},
        "samples": len(tr["pct"]), "max_gap_s": r(np.diff(np.r_[0, tr["t"], row.lap_duration]).max()),
    }


def driver_lap(race, dn, seg_time, drivers):
    laps = pd.read_csv(QRAW / race / "quali" / "laps.csv")
    mine = laps[laps.driver_number == dn]
    row = mine.iloc[(mine.lap_duration - seg_time).abs().argmin()]
    assert abs(row.lap_duration - seg_time) < 0.002, (race, dn, seg_time, row.lap_duration)
    lap = int(row.lap_number)
    tr, fields = lap_payload(lap_files(race, dn, lap, row), row)
    d = drivers.loc[dn]
    return tr, {"code": d.name_acronym, "number": int(dn), "name": d.full_name, "team": d.team_name,
                "color": f"#{d.team_colour}", "lap": lap,
                "speed_trap": int(row.st_speed) if pd.notna(row.st_speed) else None, **fields}


def drs_zones(trs):
    grid = np.round(np.arange(0, 100.001, 0.25), 2)
    open_ = np.ones_like(grid, bool)
    for d in trs:
        open_ &= np.interp(grid, d["tel"]["pct"], d["tel"]["drs"]) > 0.5
    zones, start = [], None
    for g, op in zip(grid, open_):
        if op and start is None:
            start = g
        if not op and start is not None:
            zones.append([float(start), float(g)])
            start = None
    if start is not None:
        zones.append([float(start), 100.0])
    return [z for z in zones if z[1] - z[0] > 0.5]


def corner_deltas(race, ta, tb):
    out = []
    for s in core.segments(race):
        a, b = core.seg_time_clock(ta, s["ranges"]), core.seg_time_clock(tb, s["ranges"])
        out.append({"name": s["name"], "kind": s["kind"], "apex": r(s.get("apex"), 2), "a_s": r(a), "b_s": r(b), "diff": r(b - a)})
    return out


def state_payload(race, numbers, ref_len, st, laps):
    """Early, Mid and Late stint laps for both drivers at the same tire age, with their corner-window differences."""
    out, traces = duel_states.states(race, numbers, ref_len, st, laps, lap_payload, get, RAW)
    for key, s in out.items():
        a, b = s["drivers"]
        cd = corner_deltas(race, *traces[key])
        s.update(gap=r(b["lap_time"] - a["lap_time"]), gap_corr=r(b["corr"] - a["corr"]),
                 corner_sum=r(sum(c["diff"] for c in cd if c["kind"] == "corner")),
                 straight_sum=r(sum(c["diff"] for c in cd if c["kind"] != "corner")),
                 sector_gaps=[None if None in (x, y) else r(y - x) for x, y in zip(a["sectors"], b["sectors"])],
                 corner_deltas=cd)
        for lap in (a, b):
            lap["corr"] = r(lap["corr"])
    return out


def stints_payload(race, dn, st, laps):
    rows = []
    for s in st[st.driver == dn].sort_values("stint").itertuples():
        g = laps[(laps.driver == dn) & (laps.stint_number == s.stint)]
        rows.append({"stint": s.stint, "compound": s.compound, "n": s.n, "small": bool(s.small),
                     "slope": r(s.slope, 4), "lo": r(s.lo, 4), "hi": r(s.hi, 4),
                     "age": g.tyre_age.astype(int).tolist(), "lap": g.lap_number.astype(int).tolist(),
                     "time": [r(x) for x in g["corr"]]})
    return rows


if __name__ == "__main__":
    sel = json.loads((OUT / "selection.json").read_text())
    full, compact = [], []
    cache = {}
    for i, p in enumerate(sel["picks"]):
        race = p["race"]
        if race not in cache:
            cache[race] = stint_slopes(race)
        st, laps, fuel = cache[race]
        drivers = pd.read_csv(QRAW / race / "quali" / "drivers.csv").drop_duplicates("driver_number").set_index("driver_number")
        (ta, da), (tb, db) = (driver_lap(race, int(p[k + "_no"]), p["q" + k], drivers) for k in ("a", "b"))
        corners = cs.load(race, "corners")
        cd = corner_deltas(race, ta, tb)
        csum = sum(c["diff"] for c in cd if c["kind"] == "corner")
        ssum = sum(c["diff"] for c in cd if c["kind"] != "corner")
        wa = {"wear": r(p["wear_a"], 4), "se": r(p["se_a"], 4), "stints": stints_payload(race, int(p["a_no"]), st, laps)}
        wb = {"wear": r(p["wear_b"], 4), "se": r(p["se_b"], 4), "stints": stints_payload(race, int(p["b_no"]), st, laps)}
        note = " ".join(NOTES.get((race, c), "") for c in (p["a"], p["b"])).strip()
        d = {"id": f"{race}-{p['a']}-{p['b']}".lower(), "race": race, "track": TRACKS[race], "segment": p["seg"],
             "q_gap": r(p["q_gap"]), "sector_gaps": [r(y - x) for x, y in zip(da["sectors"], db["sectors"])],
             "corner_sum": r(csum), "straight_sum": r(ssum), "teammates": bool(p["teammates"]), "reversal": bool(p["strong_rev"]),
             "flip": bool(p["flip"]), "grid": [p["grid_a"], p["grid_b"]],
             "finish": [None if p["finish_a"] != p["finish_a"] else p["finish_a"],
                        None if p["finish_b"] != p["finish_b"] else p["finish_b"]],
             "classified": bool(p["classified"]), "why": p["why"], "contrast": r(p["contrast"]),
             "wear_diff": r(p["wear_diff"], 4), "z_wear": r(p["z_wear"], 2),
             "fuel_s_per_lap": r(fuel, 4), "model_tire_s_per_lap": r(SPLIT.loc[race, "tire s/lap"], 4),
             "note": note, "drs_pct": drs_zones([da, db]),
             "corners": [{"name": str(c), "pct": r(q, 2)} for c, q in zip(corners.corner, corners.pct)],
             "corner_deltas": cd, "drivers": [da, db], "wear": [wa, wb],
             "states": state_payload(race, (int(p["a_no"]), int(p["b_no"])),
                                     (ta["length_m"] + tb["length_m"]) / 2, st, laps),
             "replay": duel_states.replay(race, (int(p["a_no"]), int(p["b_no"])), st, laps)}
        full.append(d)
        sp = [np.interp(G, np.array(x["tel"]["pct"]), np.array(x["tel"]["speed"])) for x in (da, db)]
        tt = [np.interp(G, np.r_[0, x["tel"]["pct"], 100], np.r_[0, x["tel"]["t"], x["lap_time"]]) for x in (da, db)]
        px, py = np.array(da["pos"]["x"], float), np.array(da["pos"]["y"], float)
        k = np.linspace(0, len(px) - 1, 140).round().astype(int)
        compact.append({kk: d[kk] for kk in d if kk not in ("drivers", "wear", "states", "replay")} | {
            "drivers": [{kk: x[kk] for kk in ("code", "name", "team", "color", "lap", "lap_time", "sectors")} for x in (da, db)],
            "speed": [np.round(s).astype(int).tolist() for s in sp], "delta": np.round(tt[1] - tt[0], 3).tolist(),
            "outline": {"x": px[k].astype(int).tolist(), "y": py[k].astype(int).tolist()},
            "wear": [{"wear": w["wear"], "se": w["se"], "stints": w["stints"]} for w in (wa, wb)]})
        print(i, race, da["code"], db["code"], p["seg"], "gap", d["q_gap"], "corners", d["corner_sum"], "straights", d["straight_sum"],
              "sectors", d["sector_gaps"], "samples", da["samples"], db["samples"], "max dt", da["max_gap_s"], db["max_gap_s"],
              "drs", d["drs_pct"], "stints", [(s["compound"][0], s["n"], s["slope"]) for s in wa["stints"]],
              [(s["compound"][0], s["n"], s["slope"]) for s in wb["stints"]])
    (OUT / "duels10.json").write_text(json.dumps(full, default=float))
    (OUT / "duels10_compact.json").write_text(json.dumps(compact, separators=(",", ":"), default=float))
    print({f.name: f.stat().st_size for f in OUT.glob("duels10*.json")})
