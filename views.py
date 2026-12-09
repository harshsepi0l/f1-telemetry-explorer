"""Payloads for the browser views (race.html, home.html), built from plain data with no Streamlit.

race.html takes {view, track, drs, corners, drivers, title?, place?}; each driver is
{code, team, color, lap, dashed, tel: {t, pct, speed, throttle, gear, drs}, pos: {t, x, y}} in map coordinates.
home.html takes the same track, drs and corners plus three cars (pole, fresh, worn) and the cumulative tire loss.
The committed inputs live in data/views/: circuits.csv (corner positions), duels.json and home.json.
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

VIEW_W, VIEW_H, PAD = 800, 440, 40                      # track map coordinate space
VIEWS_DIR = Path(__file__).resolve().parent / "data" / "views"
RACE_DATA_DIR = Path(__file__).resolve().parent / "data" / "races"
TRACK_NAMES = {"monza": "Monza", "bahrain": "Bahrain", "barcelona": "Barcelona", "spielberg": "Spielberg",
               "hungary": "Hungary", "zandvoort": "Zandvoort"}
COMPOUND_COLORS = {"Soft": "#E10600", "Medium": "#F2C200", "Hard": "#8C8C8C"}
POLE_SIDE, FRESH_SIDE, WORN_SIDE = 0, -1, 1             # lane of each Home car (placeCar side)


def rounded(values, nd):
    return [round(float(v), nd) for v in values]


def lighten(hex_color, amount):
    # mix a hex color toward white, used to tell teammates apart
    rgb = [int(hex_color.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)]
    return "#" + "".join(f"{round(c + (255 - c) * amount):02X}" for c in rgb)


def make_projector(pos):
    # Rotate the circuit so its long axis is horizontal, then fit it into the view.
    xy = pos[["X", "Y"]].to_numpy(dtype=float)
    center = xy.mean(axis=0)
    _, _, vt = np.linalg.svd(xy - center, full_matrices=False)
    angle = np.arctan2(vt[0, 1], vt[0, 0])
    rot = np.array([[np.cos(-angle), -np.sin(-angle)], [np.sin(-angle), np.cos(-angle)]])

    r = (xy - center) @ rot.T
    r[:, 1] *= -1  # SVG y points down
    lo, hi = r.min(axis=0), r.max(axis=0)
    scale = min((VIEW_W - 2 * PAD) / (hi[0] - lo[0]), (VIEW_H - 2 * PAD) / (hi[1] - lo[1]))
    offset = np.array([VIEW_W, VIEW_H]) / 2 - (lo + hi) / 2 * scale

    def project(x, y):
        p = np.atleast_2d((np.array([x, y], dtype=float).T - center) @ rot.T)
        p[:, 1] *= -1
        return p * scale + offset

    return project


def corner_payload(corners, project, lap_len):
    # each corner: its point on the track, a label spot pushed off to the side, and its % of the lap
    out = []
    for _, c in corners.iterrows():
        on = project(c["X"], c["Y"])[0]
        a = np.radians(c["Angle"])
        off = project(c["X"] + 500 * np.cos(a), c["Y"] + 500 * np.sin(a))[0] - on
        lab = on + off / (np.linalg.norm(off) or 1) * 23
        out.append({"name": f"{int(c['Number'])}{c['Letter'] or ''}", "on": rounded(on, 1),
                    "label": rounded(lab, 1), "pct": round(float(c["Distance"]) / lap_len * 100, 2)})
    return out


def open_runs(flags):
    # (start, end) index pairs of consecutive True values
    edges = np.flatnonzero(np.diff(np.r_[0, flags.astype(int), 0]))
    return list(zip(edges[::2], edges[1::2] - 1))


def zone_paths(spans, ref_t, ref_pct, pos_t, pos_x, pos_y, project):
    """DRS zones from their lap % spans: each span becomes a stretch of the reference lap's racing line.
    spans is one list of (from %, to %) per zone; a zone over the start/finish line has two."""
    zones = []
    for n, segs in enumerate(spans, start=1):
        paths = []
        for p0, p1 in segs:
            t0, t1 = np.interp([p0, p1], ref_pct, ref_t)
            tt = np.r_[t0, pos_t[(pos_t > t0) & (pos_t < t1)], t1]
            pts = project(np.interp(tt, pos_t, pos_x), np.interp(tt, pos_t, pos_y))
            paths.append([rounded(p, 1) for p in pts])
        zones.append({"n": n, "pct": [[round(float(a), 2), round(float(b), 2)] for a, b in segs], "paths": paths})
    return zones


def drs_zones(tels, tel_ref, pos_ref, project, min_len_s=1.0):
    # DRS channel values 10/12/14 mean the flap is open. In qualifying drivers open it in
    # every zone, so the open stretches on a fastest lap trace out where the zones are.
    best = max(tels, key=lambda t: int((t["DRS"] >= 10).sum()))
    flags = (best["DRS"] >= 10).to_numpy()
    ts, pct = best["Time_s"].to_numpy(), best["Lap %"].to_numpy()
    runs = [(i, j) for i, j in open_runs(flags) if ts[j] - ts[i] >= min_len_s]
    if not runs:
        return []

    # a zone over the start/finish line shows up as one run at the start of the lap and one at the end
    spans = [[(pct[i], pct[j])] for i, j in runs]
    if len(runs) > 1 and runs[0][0] == 0 and runs[-1][1] == len(flags) - 1:
        spans = [spans[-1] + spans[0]] + spans[1:-1]
    return zone_paths(spans, tel_ref["Time_s"].to_numpy(), tel_ref["Lap %"].to_numpy(), pos_ref["Time_s"].to_numpy(),
                      pos_ref["X"], pos_ref["Y"], project)


def pct_spans(drs_pct):
    """Zones from (from %, to %) pairs in lap order. A zone over the start/finish line comes either as one pair
    running past 100 or as a pair ending at 100 plus one starting at 0; it becomes zone 1, as in drs_zones."""
    spans = [[(a, min(b, 100.0))] + ([(0.0, b - 100.0)] if b > 100 else []) for a, b in drs_pct]
    if len(spans) > 1 and spans[0][0][0] <= 0.5 and spans[-1][-1][1] >= 99.5:
        spans = [spans[-1] + spans[0]] + spans[1:-1]
    return sorted(spans, key=lambda zone: len(zone) == 1)


def driver_payload(code, tel, pos, info, project):
    # everything the browser needs to animate one car, as plain lists
    pts = project(pos["X"].to_numpy(), pos["Y"].to_numpy())
    return {
        "code": code, "team": info["team"], "color": info["color"], "lap": info["lap"],
        "dashed": info["dashed"],
        "tel": {"t": rounded(tel["Time_s"], 3), "pct": rounded(tel["Lap %"], 3),
                "speed": rounded(tel["Speed"], 1), "throttle": rounded(tel["Throttle"], 1),
                "gear": [int(g) for g in tel["nGear"]], "drs": [int(d >= 10) for d in tel["DRS"]]},
        "pos": {"t": rounded(pos["Time_s"], 3), "x": rounded(pts[:, 0], 2), "y": rounded(pts[:, 1], 2)},
    }


# ---------- committed view data ----------

@lru_cache(maxsize=None)
def circuit(race):
    """Corners in the circuit info's x/y frame (the same frame as OpenF1 positions), with Distance as lap %."""
    c = pd.read_csv(VIEWS_DIR / "circuits.csv", keep_default_na=False)
    c = c[c.race == race].rename(columns={"x": "X", "y": "Y", "number": "Number", "letter": "Letter",
                                          "angle": "Angle"})
    c["name"] = c.Number.astype(str) + c.Letter
    pct = pd.read_csv(RACE_DATA_DIR / f"{race}_corners.csv", dtype={"corner": str}).set_index("corner").pct
    return c.assign(Distance=c.name.map(pct)).dropna(subset=["Distance"]).reset_index(drop=True)


@lru_cache(maxsize=None)
def duels():
    return json.loads((VIEWS_DIR / "duels.json").read_text())


@lru_cache(maxsize=None)
def home_data():
    return json.loads((VIEWS_DIR / "home.json").read_text())


def combos():
    """(race, compound) pairs with paired stints, compound title-cased, in the order of the home data."""
    return [(v["race"], v["compound"].title()) for v in home_data()["combos"].values()]


def combo(race, compound):
    return home_data()["combos"][f"{race}_{compound.lower()}"]


def projector_for(pos):
    return make_projector(pd.DataFrame({"X": pos["x"], "Y": pos["y"]}))


def track_parts(race, ref):
    """Track outline, DRS zones and numbered corners drawn from one recorded lap ref (OpenF1 tel + pos lists)."""
    project = projector_for(ref["pos"])
    pts = project(ref["pos"]["x"], ref["pos"]["y"])
    zones = zone_paths(pct_spans(ref["drs_pct"]), np.array(ref["tel"]["t"]), np.array(ref["tel"]["pct"]),
                       np.array(ref["pos"]["t"]), ref["pos"]["x"], ref["pos"]["y"], project)
    return project, {"view": [VIEW_W, VIEW_H], "track": [rounded(p, 1) for p in pts], "drs": zones,
                     "corners": corner_payload(circuit(race), project, 100)}


def json_driver(d, project, color=None, dashed=False):
    """race.html driver from an OpenF1 lap already as lists (tel t/pct/speed/throttle/gear/drs, pos t/x/y)."""
    pts = project(d["pos"]["x"], d["pos"]["y"])
    return {"code": d["code"], "team": d["team"], "color": color or d["color"], "lap": d["lap_time"],
            "dashed": dashed, "tel": d["tel"],
            "pos": {"t": d["pos"]["t"], "x": rounded(pts[:, 0], 2), "y": rounded(pts[:, 1], 2)}}


def duel_payload(duel):
    """race.html payload for one curated duel: driver A (faster qualifier) draws the track and the DRS zones."""
    a, b = duel["drivers"]
    project, payload = track_parts(duel["race"], {**a, "drs_pct": duel["drs_pct"]})
    teammates = a["team"] == b["team"]
    payload["drivers"] = [json_driver(a, project),
                          json_driver(b, project, lighten(b["color"], 0.45) if teammates else None, teammates)]
    payload["title"] = f"{duel['segment']} laps"
    payload["place"] = duel["track"]
    return payload


# ---------- Home: pole, fresh and worn laps on one track ----------

def segment_clock(comp, which):
    """Seconds spent in each window on the pole lap (which='q'), the mean fresh lap or the mean worn lap."""
    return {s["name"]: s["q_s"] + (s[f"{which}_minus_q"] if which != "q" else 0) for s in comp["segments"]}


def lap_clock(comp, which, grid):
    """Time at each lap % of grid for the mean fresh or worn lap. Each window gets exactly its measured clock time
    (so the laps close on the recorded lap times); inside a window time follows distance over that lap's speed."""
    chart = comp["chart"]
    speed = np.interp((grid[1:] + grid[:-1]) / 2, chart["pct"], chart[which])
    dt = np.diff(grid) / speed
    mids = (grid[1:] + grid[:-1]) / 2
    clock = segment_clock(comp, which)
    for s in comp["segments"]:
        inside = np.zeros(len(mids), bool)
        for a, b in s["ranges"]:
            inside |= (mids >= a) & (mids < b)
        dt[inside] *= clock[s["name"]] / dt[inside].sum()
    return np.r_[0, np.cumsum(dt)]


def lap_grid(comp, step=0.25):
    edges = [x for s in comp["segments"] for r in s["ranges"] for x in r]
    return np.unique(np.round(np.r_[np.arange(0, 100 + step / 2, step), edges], 3))


def home_payload(race, compound, show_speed=True, show_loss=True):
    """home.html payload: the pole lap as recorded plus the mean fresh and worn race laps on the pole lap's line."""
    comp, pole = combo(race, compound), home_data()["poles"][race]
    project, payload = track_parts(race, {**pole, "lap_time": pole["lap"]})
    grid = lap_grid(comp)
    # positions along the pole lap's racing line, looked up by lap %
    pole_pct_at_pos = np.interp(pole["pos"]["t"], pole["tel"]["t"], pole["tel"]["pct"])
    xy = project(np.interp(grid, pole_pct_at_pos, pole["pos"]["x"]), np.interp(grid, pole_pct_at_pos, pole["pos"]["y"]))
    color = COMPOUND_COLORS[compound]

    def mean_car(which, code, label, shade, age):
        t = lap_clock(comp, which, grid)
        return {"code": code, "label": label, "team": "", "color": shade, "lap": round(float(t[-1]), 3),
                "dashed": which == "fresh", "side": FRESH_SIDE if which == "fresh" else WORN_SIDE, "age": age,
                "tel": {"t": rounded(t, 3), "pct": rounded(grid, 3),
                        "speed": rounded(np.interp(grid, comp["chart"]["pct"], comp["chart"][which]), 1)},
                "pos": {"t": rounded(t, 3), "x": rounded(xy[:, 0], 2), "y": rounded(xy[:, 1], 2)}}

    pole_car = json_driver({**pole, "lap_time": pole["lap"]}, project)
    pole_car.update(label=f"Pole lap: {pole['code']}, qualifying, new Softs", side=POLE_SIDE, age=None)
    fresh = mean_car("fresh", "FRESH", f"Mean fresh race lap: tires {comp['fresh_age']:.1f} laps old",
                     lighten(color, 0.55), comp["fresh_age"])
    worn = mean_car("worn", "WORN", f"Mean worn race lap: the same sets {comp['worn_age']:.1f} laps old",
                    color, comp["worn_age"])
    cum = np.array(worn["tel"]["t"]) - np.array(fresh["tel"]["t"])
    payload.update({
        "title": f"{compound} · {comp['n_pairs']} paired stints", "place": TRACK_NAMES[race],
        "drivers": [pole_car, fresh, worn], "showSpeed": show_speed, "showLoss": show_loss,
        "loss": {"color": color, "fuelCorrected": comp["lap_loss"], "ci": comp["lap_loss_ci"],
                 "series": [{"code": "CLOCK", "color": color, "live": True, "dashed": False,
                             "tel": {"pct": rounded(grid, 3), "s": rounded(cum, 3)}},
                            {"code": "FUEL-CORR", "color": "#8b919c", "dashed": True,
                             "tel": {"pct": [0, 100], "s": [comp["lap_loss"], comp["lap_loss"]]}}]},
    })
    return payload


def corner_tiles(comp):
    """Corner windows with their worn minus fresh clock seconds, 95% CI and Holm result."""
    return [{"name": s["name"], "s": s["loss_raw"], "lo": s["lo_raw"], "hi": s["hi_raw"], "sig": s["sig_raw"]}
            for s in comp["segments"] if s["kind"] == "corner"]


def model_in_ci(comp):
    lo, hi = comp["lap_loss_ci"]
    return lo <= comp["model_pred_compound"] <= hi
