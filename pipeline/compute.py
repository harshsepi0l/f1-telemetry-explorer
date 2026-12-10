"""All 6 races x every compound with >= 5 pairs: seconds lost per corner, closure, quali ceiling; plus the
qualifying two-driver payload per race and a cross-track summary.
Uses core.py with its quali source swapped for the pole lap picked from session_result (Q3 time,
data/raw/quali_index.json from fetch_quali.py). Writes pipeline/out/races.json and duels.json (front row per race).
"""
import sys
sys.dont_write_bytecode = True
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core  # noqa: E402

cs, race_data = core.cs, core.race_data
RAW, OUT = HERE.parent / "data" / "raw", HERE / "out"
OUT.mkdir(exist_ok=True)
INDEX = json.loads((RAW / "quali_index.json").read_text())
MIN_PAIRS = 5
TRACKS = {"monza": "Monza", "bahrain": "Bahrain", "barcelona": "Barcelona", "spielberg": "Spielberg",
          "hungary": "Hungary", "zandvoort": "Zandvoort"}


def qrow(race, dn, lap):
    laps = pd.read_csv(RAW / race / "quali" / "laps.csv")
    return laps[(laps.driver_number == dn) & (laps.lap_number == lap)].iloc[0]


def qcar(race, dn, lap):
    return pd.read_csv(RAW / race / "quali" / f"car_data_{dn}_{lap}.csv")


def quali_trace(race):
    p = INDEX[race]["top2"][0]
    return core.trace(qcar(race, p["driver"], p["lap"]), qrow(race, p["driver"], p["lap"]))


core.quali_trace = quali_trace
for race, v in INDEX.items():  # only used by core for the pole driver's own pairs
    p = v["top2"][0]
    core.QUALI[race] = ("-", f"{race}_q_car_{p['driver']}_{p['lap']}.csv", p["lap"])


def r(x, n=3):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


def compact(o, race, compound):
    """The paired-stint numbers, for one race and compound."""
    c, q = o["closure"], o["quali"]
    seg = pd.DataFrame(o["segments"])
    qs = pd.DataFrame(q["segments"])
    seg = seg.merge(qs[["name", "quali_s", "fresh_minus_q", "worn_minus_q", "q_kmh", "fresh_kmh", "worn_kmh"]]
                    if "q_kmh" in qs else qs[["name", "quali_s", "fresh_minus_q", "worn_minus_q"]], on="name")
    corners = []
    for s in seg.itertuples():
        corners.append({"name": s.name, "kind": s.kind, "len_pct": r(s.len_pct, 2),
                        "loss_raw": r(s.raw_loss), "lo_raw": r(s.raw_lo), "hi_raw": r(s.raw_hi), "sig_raw": bool(s.raw_sig),
                        "loss": r(s.loss), "lo": r(s.lo), "hi": r(s.hi), "sig": bool(s.sig),
                        "p_holm": r(s.p_holm_corners if s.kind == "corner" else s.p_holm_all, 4),
                        "dsv_raw": r(s.dsv_raw_loss),
                        "kmh": r(s.kmh, 1), "kmh_lo": r(s.kmh_lo, 1), "kmh_hi": r(s.kmh_hi, 1),
                        "q_s": r(s.quali_s), "fresh_minus_q": r(s.fresh_minus_q), "worn_minus_q": r(s.worn_minus_q),
                        "q_kmh": r(getattr(s, "q_kmh", np.nan), 1), "fresh_kmh": r(getattr(s, "fresh_kmh", np.nan), 1),
                        "worn_kmh": r(getattr(s, "worn_kmh", np.nan), 1)})
    cm = seg.kind == "corner"
    top = seg[cm].sort_values("raw_loss", ascending=False).iloc[0]
    topa = seg[cm].sort_values("loss", ascending=False).iloc[0]
    kmh_top = seg[cm].sort_values("kmh").iloc[0]
    return {
        "race": race, "track": TRACKS[race], "compound": compound, "n_pairs": c["n_pairs"],
        "fresh_age": r(c["fresh_age_mean"], 1), "worn_age": r(c["worn_age_mean"], 1), "dage": r(c["mean_dage"], 1),
        "fresh_lapno": r(c["fresh_lapno_mean"], 1), "worn_lapno": r(c["worn_lapno_mean"], 1),
        "fresh_time": r(c["fresh_time_mean"]), "worn_time": r(c["worn_time_mean"]),
        "lap_loss_raw": r(c["official_raw_lap_loss"]), "fuel_gain": r(c["fuel_gain_mean"]),
        "lap_loss": r(c["fuel_corrected_lap_loss"]), "lap_loss_ci": [r(x) for x in c["fuel_corrected_lap_loss_ci"]],
        "corner_sum": r(c["corner_sum_adj"]), "corner_sum_ci": [r(x) for x in c["corner_sum_adj_ci"]],
        "straight_sum": r(c["straight_sum_adj"]), "straight_sum_ci": [r(x) for x in c["straight_sum_adj_ci"]],
        "corner_sum_raw": r(c["corner_sum_raw"]), "straight_sum_raw": r(c["straight_sum_raw"]),
        "model_tire_race": r(c["model_pooled_tire"], 4), "model_fuel_race": r(c["model_pooled_fuel"], 4),
        "model_tire_compound": r(c["compound_fit_tire"], 4), "model_pred_race": r(c["model_pooled_pred"]),
        "model_pred_compound": r(c["compound_fit_pred"]),
        "top_corner_raw": {"name": top["name"], "s": r(top.raw_loss), "lo": r(top.raw_lo), "hi": r(top.raw_hi),
                           "kmh": r(top.kmh, 1), "kmh_lo": r(top.kmh_lo, 1), "kmh_hi": r(top.kmh_hi, 1)},
        "top_corner_adj": {"name": topa["name"], "s": r(topa.loss), "lo": r(topa.lo), "hi": r(topa.hi)},
        "top_corner_kmh": {"name": kmh_top["name"], "kmh": r(kmh_top.kmh, 1), "lo": r(kmh_top.kmh_lo, 1),
                           "hi": r(kmh_top.kmh_hi, 1), "s": r(kmh_top.raw_loss)},
        "sig_corners_raw": int(seg[cm].raw_sig.sum()), "sig_corners_adj": int(seg[cm].sig.sum()),
        "n_corners": int(cm.sum()),
        "quali": {k: (r(v) if isinstance(v, float) else v) for k, v in q.items() if k != "segments"},
        "segments": corners, "chart": o["chart"], "corners": o["corners"],
    }


def duel(race):
    """Top-2 grid drivers' Q3 laps in race.html's drivers shape, plus sectors, lap times and corners."""
    drivers = pd.read_csv(RAW / race / "quali" / "drivers.csv").drop_duplicates("driver_number").set_index("driver_number")
    out = []
    for p in INDEX[race]["top2"]:
        dn, lap = p["driver"], p["lap"]
        row = qrow(race, dn, lap)
        car = qcar(race, dn, lap)
        tr = core.trace(car, row)
        t = (pd.to_datetime(car.date, format="ISO8601") - pd.Timestamp(row.date_start)).dt.total_seconds().to_numpy()
        o = np.argsort(t, kind="stable")
        inside = (t[o] >= 0) & (t[o] <= row.lap_duration)
        sub = car.iloc[o][inside]
        loc = pd.read_csv(RAW / race / "quali" / f"location_{dn}_{lap}.csv")
        lt = (pd.to_datetime(loc.date, format="ISO8601") - pd.Timestamp(row.date_start)).dt.total_seconds()
        loc = loc[(lt >= 0) & (lt <= row.lap_duration) & ((loc.x != 0) | (loc.y != 0))]
        out.append({
            "code": drivers.loc[dn, "name_acronym"], "number": dn, "name": drivers.loc[dn, "full_name"],
            "team": drivers.loc[dn, "team_name"], "color": f"#{drivers.loc[dn, 'team_colour']}",
            "position": p["position"], "lap_time": row.lap_duration,
            "sectors": [r(row.duration_sector_1), r(row.duration_sector_2), r(row.duration_sector_3)],
            "speed_trap": int(row.st_speed) if pd.notna(row.st_speed) else None,
            "tel": {"t": [r(x) for x in tr["t"]], "pct": [r(x) for x in tr["pct"]],
                    "speed": [r(x, 1) for x in tr["speed"]], "throttle": [r(x, 1) for x in tr["throttle"]],
                    "gear": [int(g) for g in sub.n_gear], "drs": [int(d >= 10) for d in sub.drs]},
            "pos": {"t": [r(x) for x in lt[loc.index]], "x": loc.x.tolist(), "y": loc.y.tolist()},
            "samples": len(tr["pct"]), "max_gap_s": r(np.diff(np.r_[0, tr["t"], row.lap_duration]).max()),
            "length_m": r(tr["length_m"], 0),
        })
    a, b = out
    corners = cs.load(race, "corners")
    # DRS zones from where both drivers had the flap open (race.html's rule: open stretches on a quali lap)
    grid = np.round(np.arange(0, 100.001, 0.25), 2)
    open_ = np.ones_like(grid, bool)
    for d in out:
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
    zones = [z for z in zones if z[1] - z[0] > 0.5]
    if len(zones) > 1 and zones[0][0] == 0 and zones[-1][1] == 100.0:  # one zone across the line
        zones[-1] = [zones[-1][0], zones[0][1] + 100]
        zones = zones[1:]
    return {"race": race, "track": TRACKS[race], "session_key": INDEX[race]["session_key"],
            "gap_s": r(b["lap_time"] - a["lap_time"]),
            "sector_gaps": [r(y - x) for x, y in zip(a["sectors"], b["sectors"])],
            "drivers": out, "drs_pct": zones,
            "corners": [{"name": c, "pct": r(p, 2)} for c, p in zip(corners.corner, corners.pct)]}


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    allc, rows, clos, throttle = {}, [], [], []
    for race in race_data.RACES:
        ps = cs.load(race, "pairs")
        for compound, n in ps.compound.value_counts().items():
            if n < MIN_PAIRS:
                continue
            o = core.analyse(race, compound, quali=True, verbose=False)
            c = compact(o, race, compound)
            allc[f"{race}_{compound.lower()}"] = c
            throttle += [{"race": race, "compound": compound, **t} for t in o["throttle"]]
            cl = o["closure"]
            clos.append({"race": race, "cmp": compound[0], "n": c["n_pairs"], "dage": c["dage"],
                         "official raw": cl["official_raw_lap_loss"], "clock seg sum": cl["clock_segments_sum_raw"],
                         "ds/v seg sum (common L)": cl["dsv_segments_sum_raw"],
                         "ds/v max lap err": cl["dsv_lap_abs_err_max"],
                         "fuel-corr lap": cl["fuel_corrected_lap_loss"],
                         "lo": cl["fuel_corrected_lap_loss_ci"][0], "hi": cl["fuel_corrected_lap_loss_ci"][1], "corner+straight adj": cl["segments_sum_adj"],
                         "corners": cl["corner_sum_adj"], "straights": cl["straight_sum_adj"],
                         "slope_cmp x dage": cl["compound_fit_pred"], "slope_race x dage": cl["model_pooled_pred"]})
    (OUT / "races.json").write_text(json.dumps(allc, default=float))
    pd.DataFrame(throttle).to_csv(OUT / "throttle.csv", index=False)
    clos = pd.DataFrame(clos)
    clos["cmp slope in CI"] = (clos["slope_cmp x dage"] >= clos.lo) & (clos["slope_cmp x dage"] <= clos.hi)
    summary = []
    for race in race_data.RACES:
        cs_ = [v for v in allc.values() if v["race"] == race]
        best = max(cs_, key=lambda v: v["n_pairs"])
        summary.append({"race": race, "tire s/lap (model)": best["model_tire_race"],
                        "main cmp": best["compound"][0], "n": best["n_pairs"],
                        "top corner": best["top_corner_raw"]["name"], "s": best["top_corner_raw"]["s"],
                        "s lo": best["top_corner_raw"]["lo"], "s hi": best["top_corner_raw"]["hi"],
                        "km/h": best["top_corner_raw"]["kmh"], "kmh lo": best["top_corner_raw"]["kmh_lo"],
                        "kmh hi": best["top_corner_raw"]["kmh_hi"],
                        "lap loss (fuel corr)": best["lap_loss"], "lo": best["lap_loss_ci"][0], "hi": best["lap_loss_ci"][1],
                        "over dage": best["dage"], "model x dage": best["model_pred_race"],
                        "pole": best["quali"]["lap"], "fresh-pole": best["quali"]["fresh_gap"],
                        "fuel part": best["quali"]["fuel_fresh"], "tire part": best["quali"]["tire_fresh"],
                        "other": best["quali"]["rest_fresh"]})
    summary = pd.DataFrame(summary)
    print(summary.round(3).to_string(index=False))
    summary.round(4).to_csv(OUT / "summary.csv", index=False)
    print(clos.round(3).to_string(index=False))
    clos.round(4).to_csv(OUT / "closure.csv", index=False)

    duels = {race: duel(race) for race in race_data.RACES}
    (OUT / "duels.json").write_text(json.dumps(duels, default=float))
    for race, d in duels.items():
        a, b = d["drivers"]
        print(race, a["code"], a["lap_time"], a["sectors"], b["code"], b["lap_time"], b["sectors"], "gap", d["gap_s"],
              "samples", a["samples"], b["samples"], "max gap", a["max_gap_s"], b["max_gap_s"],
              "pos pts", len(a["pos"]["x"]), len(b["pos"]["x"]), "drs zones", d["drs_pct"])

    windows = []
    for win in (1.0, 2.0, 3.0):
        core.WIN = win
        cl = core.analyse("bahrain", "MEDIUM", verbose=False)["closure"]
        windows.append({"race": "bahrain", "compound": "MEDIUM", "window_pct": win,
                        "corner_sum_raw": cl["corner_sum_raw"], "straight_sum_raw": cl["straight_sum_raw"],
                        "lap_loss_raw": cl["official_raw_lap_loss"]})
    core.WIN = 2.0
    pd.DataFrame(windows).to_csv(OUT / "windows.csv", index=False)
