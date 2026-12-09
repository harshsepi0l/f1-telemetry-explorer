"""Payloads for race.html, built from plain data with no Streamlit.

race.html takes {view, track, drs, corners, drivers, title?, place?}; each driver is
{code, team, color, lap, dashed, tel: {t, pct, speed, throttle, gear, drs}, pos: {t, x, y}} in map coordinates.
The committed inputs live in data/views/: circuits.csv (corner positions), duels.json and paired.json.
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


def pct_spans(drs_pct):
    """Zones from (from %, to %) pairs in lap order. A zone over the start/finish line comes either as one pair
    running past 100 or as a pair ending at 100 plus one starting at 0; it becomes zone 1, as in drs_zones."""
    spans = [[(a, min(b, 100.0))] + ([(0.0, b - 100.0)] if b > 100 else []) for a, b in drs_pct]
    if len(spans) > 1 and spans[0][0][0] <= 0.5 and spans[-1][-1][1] >= 99.5:
        spans = [spans[-1] + spans[0]] + spans[1:-1]
    return sorted(spans, key=lambda zone: len(zone) == 1)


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
def paired_data():
    """Paired fresh vs worn stints per race and compound (corner windows, CI, Holm) and each race's pole lap time."""
    return json.loads((VIEWS_DIR / "paired.json").read_text())


def combos():
    """(race, compound) pairs with paired stints, compound title-cased, in the order of the paired data."""
    return [(v["race"], v["compound"].title()) for v in paired_data()["combos"].values()]


def has_combo(race, compound):
    return f"{race}_{compound.lower()}" in paired_data()["combos"]


def combo(race, compound):
    return paired_data()["combos"][f"{race}_{compound.lower()}"]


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


DUEL_STATES = {"quali": "Qualifying", "early": "Early stint", "mid": "Mid stint", "late": "Late stint"}


def duel_state(duel, state):
    """One state of a duel in one shape: both laps, the lap gap (B minus A) and its corner windows. Qualifying is the
    grid-setting laps; Early, Mid and Late stint are race laps at the same tire age (rule in pipeline/duel_states.py)."""
    if state == "quali":
        keys = ("corner_sum", "straight_sum", "sector_gaps", "corner_deltas", "drivers")
        return {"gap": duel["q_gap"], **{k: duel[k] for k in keys}}
    s = duel["states"][state]
    return {**s, "drivers": [{**base, **lap} for base, lap in zip(duel["drivers"], s["drivers"])]}


def duel_payload(duel, state="quali"):
    """race.html payload for one curated duel in one state. Driver A's qualifying lap (A is the faster qualifier)
    draws the track and the DRS zones in every state, so only the cars change."""
    a, b = duel_state(duel, state)["drivers"]
    project, payload = track_parts(duel["race"], {**duel["drivers"][0], "drs_pct": duel["drs_pct"]})
    teammates = a["team"] == b["team"]
    payload["drivers"] = [json_driver(a, project),
                          json_driver(b, project, lighten(b["color"], 0.45) if teammates else None, teammates)]
    if state == "quali":
        payload["title"] = f"{duel['segment']} laps"
    else:
        payload["title"] = f"{DUEL_STATES[state]} laps · {a['compound'].title()}, tire age {a['age']}"
    payload["place"] = duel["track"]
    return payload


def corner_tiles(comp):
    """Corner windows with their worn minus fresh clock seconds, 95% CI and Holm result."""
    return [{"name": s["name"], "s": s["loss_raw"], "lo": s["lo_raw"], "hi": s["hi_raw"], "sig": s["sig_raw"]}
            for s in comp["segments"] if s["kind"] == "corner"]


def model_in_ci(comp):
    lo, hi = comp["lap_loss_ci"]
    return lo <= comp["model_pred_compound"] <= hi
