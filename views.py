"""Payloads for race.html, built from plain data with no Streamlit.

race.html takes {view, track, drs, corners, drivers, title?, place?, stint?}; each driver is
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


DROP_WORDS = {"slow": "slow lap", "pit_in": "pit lap", "pit_out": "out lap", "no_time": "no lap time",
              "no_lap": "no lap"}


def duel_payload(duel, state="quali"):
    """race.html payload for one curated duel in one state. Driver A's qualifying lap (A is the faster qualifier)
    draws the track and the DRS zones in every state, so only the cars change. Qualifying is one lap each; Early, Mid
    and Late open the stint replay (replay_parts) at that state's tire age."""
    a, b = duel_state(duel, state)["drivers"]
    project, payload = track_parts(duel["race"], {**duel["drivers"][0], "drs_pct": duel["drs_pct"]})
    teammates = a["team"] == b["team"]
    colors = [None, lighten(b["color"], 0.45) if teammates else None]
    if state == "quali":
        payload["drivers"] = [json_driver(a, project), json_driver(b, project, colors[1], teammates)]
        payload["title"] = f"{duel['segment']} laps"
    else:
        payload.update(replay_parts(duel, state, project, colors, teammates))
    payload["place"] = duel["track"]
    return payload


def next_pit(race, number, last, hi):
    """The stop that ends a driver's replay stint: the first pit after the run's last lap (a run step, with its race lap and
    tire age), with the stationary and pit lane seconds and the compound fitted. next is True when the car comes in on
    the lap right after the replay ends, the only case race.html drives it into the pit garage. None: runs to the flag."""
    pits = pd.read_csv(RACE_DATA_DIR / f"{race}_pits.csv")
    pits = pits[(pits.driver_number == number) & (pits.lap_number > last["lap"])].sort_values("lap_number")
    if pits.empty:
        return None
    p = pits.iloc[0]
    stints = pd.read_csv(RACE_DATA_DIR / f"{race}_stints.csv")
    after = stints[(stints.driver_number == number) & (stints.lap_start >= p.lap_number)].sort_values("lap_start")
    age = int(last["age"] + p.lap_number - last["lap"])
    return {"lap": int(p.lap_number), "age": age, "next": age == hi + 1, "stop": round(float(p.stop_duration), 1),
            "lane": round(float(p.lane_duration), 1), "compound": after.compound.iloc[0] if len(after) else None}


def replay_parts(duel, state, project, colors, teammates):
    """Stint replay: both drivers run every lap of duel["replay"] back to back at its official lap time. Inside a lap
    the car follows that driver's nearest recorded lap (the Early, Mid and Late laps, the lower age on a tie), its GPS
    path and timing scaled to the official time. Each driver gets refs (recorded laps: age, race_lap, lap time as
    lap, tel, pos) and run (per lap: age, race lap, official time, fuel-corrected time, ref index); lap is the run's
    total. stint holds the shared range, the skipped ages and both wear fits for the wear chart."""
    r = duel["replay"]
    lo, hi = r["range"]
    drivers, wear = [], []
    for i, base in enumerate(duel["drivers"]):
        recorded = {duel["states"][k]["drivers"][i]["lap"]: duel["states"][k]["drivers"][i] for k in ("early", "mid", "late")}
        recorded = sorted(recorded.values(), key=lambda lap: lap["age"])
        refs = []
        for lap in recorded:
            d = json_driver({**base, **lap}, project)
            refs.append({"age": lap["age"], "race_lap": lap["lap"], "lap": d["lap"], "tel": d["tel"], "pos": d["pos"]})
        run = [{"age": s["age"], "lap": s["lap"][i], "time": s["time"][i], "corr": s["corr"][i],
                "ref": min(range(len(refs)), key=lambda k: (abs(refs[k]["age"] - s["age"]), refs[k]["age"]))}
               for s in r["steps"]]
        first = refs[run[0]["ref"]]
        drivers.append({"code": base["code"], "team": base["team"], "color": colors[i] or base["color"],
                        "lap": round(sum(x["time"] for x in run), 3), "dashed": i == 1 and teammates,
                        "tel": first["tel"], "pos": first["pos"], "refs": refs, "run": run})
        stint = duel["states"]["early"]["drivers"][i]["stint"]
        w = next(s for s in duel["wear"][i]["stints"] if s["stint"] == stint)
        mean_age, mean_t = np.mean(w["age"]), np.mean(w["time"])
        ends = [lo, hi + 1]
        wear.append({"stint": stint, "slope": w["slope"],
                     "fit": {"age": ends, "time": [round(mean_t + w["slope"] * (x - mean_age), 3) for x in ends]},
                     "model": {"age": ends, "time": [round(mean_t + duel["model_tire_s_per_lap"] * (x - mean_age), 3)
                                                     for x in ends]}})
    codes = [d["code"] for d in duel["drivers"]]
    compound = r["compound"].title()
    stint = {"compound": compound, "range": [lo, hi], "start": duel["states"][state]["age"],
             "skipped": [{"age": s["age"], "text": ", ".join(f"{codes[j]} {DROP_WORDS.get(why, why)}" for j, why in s["drops"])}
                         for s in r["skipped"]],
             "model": duel["model_tire_s_per_lap"], "wear": wear,
             "pits": [next_pit(duel["race"], base["number"], dr["run"][-1], hi) for base, dr in zip(duel["drivers"], drivers)]}
    stint["fade"] = fade_parts(duel)
    return {"drivers": drivers, "title": f"Stint replay · {compound}, tire ages {lo} to {hi}", "stint": stint}


def fade_parts(duel):
    """Tire fade on the track: segs (name, kind), seg (the segment of each track point, from driver A's qualifying lap
    that draws the track) and laps (each driver's race laps from pipeline/fade.py)."""
    f, ref = duel["fade"], duel["drivers"][0]
    pct = np.interp(ref["pos"]["t"], ref["tel"]["t"], ref["tel"]["pct"])
    seg = [next((k for k, s in enumerate(f["segs"]) if any(a <= p <= b for a, b in s["ranges"])), len(f["segs"]) - 1)
           for p in pct]
    return {"segs": [{"name": s["name"], "kind": s["kind"]} for s in f["segs"]], "seg": seg, "laps": f["drivers"]}


def corner_tiles(comp):
    """Corner windows with their worn minus fresh clock seconds, 95% CI and Holm result."""
    return [{"name": s["name"], "s": s["loss_raw"], "lo": s["lo_raw"], "hi": s["hi_raw"], "sig": s["sig_raw"]}
            for s in comp["segments"] if s["kind"] == "corner"]


def model_in_ci(comp):
    """Compare the race-and-compound fit with the paired-loss interval."""
    lo, hi = comp["lap_loss_ci"]
    return lo <= comp["model_pred_compound"] <= hi


# Six-race qualifying speed: one row per driver's grid-setting lap (quali_speed.csv) and the clock time through
# each corner window and straight of that lap in lap order (quali_segments.csv), both from pipeline/speed.py.
SPEED_ORDER = ["bahrain", "barcelona", "spielberg", "hungary", "zandvoort", "monza"]   # calendar order
SPEED_SEED, SPEED_BOOT = 735, 4000


@lru_cache(maxsize=None)
def quali_speed():
    """Usable grid-setting laps only (no 2 s car-data gap, length within 3% of the track median)."""
    d = pd.read_csv(VIEWS_DIR / "quali_speed.csv")
    return d[d.ok].reset_index(drop=True)


@lru_cache(maxsize=None)
def quali_segments():
    s = pd.read_csv(VIEWS_DIR / "quali_segments.csv")
    return s.merge(quali_speed()[["race", "code"]], on=["race", "code"])


def r_ci(x, y):
    """Pearson r with a 95% Fisher z interval."""
    r = float(np.corrcoef(x, y)[0, 1])
    z, se = np.arctanh(r), 1 / np.sqrt(len(x) - 3)
    return r, float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se))


def corner_share(lap, corner):
    """Share of the lap-time spread that sits in the corner windows: cov(corner time, lap time) / var(lap time)."""
    lap, corner = np.asarray(lap), np.asarray(corner)
    return np.cov(lap, corner)[0, 1] / lap.var(ddof=1)


@lru_cache(maxsize=None)
def speed_tracks():
    """Per track: r of lap time with top speed and with mean corner minimum (95% CI), the corner windows' share of
    the grid spread (bootstrap over drivers), the corner windows' share of the lap, and P2 to the back's mean gap to
    pole split into corner windows and straights."""
    rng = np.random.default_rng(SPEED_SEED)
    rows = []
    for race in SPEED_ORDER:
        g = quali_speed()[quali_speed().race == race]
        idx = rng.integers(0, len(g), (SPEED_BOOT, len(g)))
        lap, corner = g.lap_time.to_numpy(), g.corner_time.to_numpy()
        boots = [corner_share(lap[i], corner[i]) for i in idx]
        back = g[g.pos > 1]
        row = {"race": race, "track": TRACK_NAMES[race], "n": len(g), "pole": g.loc[g.pos.idxmin(), "code"],
               "share": corner_share(lap, corner), "share_lo": np.percentile(boots, 2.5),
               "share_hi": np.percentile(boots, 97.5), "corner_frac": (g.corner_time / g.lap_time).mean(),
               "grid_gap": back.lap_gap.mean(), "grid_corner": back.corner_gap.mean(),
               "grid_straight": back.straight_gap.mean()}
        for key, col in (("top", "top_speed"), ("corner", "corner_min_mean")):
            row[f"r_{key}"], row[f"lo_{key}"], row[f"hi_{key}"] = r_ci(g[col], g.lap_time)
        rows.append(row)
    return pd.DataFrame(rows)


def segment_deltas(race, a, b):
    """Driver b minus driver a, seconds per corner window and straight, in lap order (positive: a was faster)."""
    s = quali_segments()
    s = s[s.race == race].pivot_table(index=["order", "seg", "kind"], columns="code", values="t").reset_index()
    return [{"name": r.seg, "kind": r.kind, "diff": float(getattr(r, b) - getattr(r, a))} for r in s.itertuples()]
