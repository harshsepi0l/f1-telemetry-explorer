"""Last step: write the committed view data (data/views/) from pipeline/out and the circuit info in data/raw."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUT = REPO / "data" / "views"
sys.path.insert(0, str(HERE)); sys.dont_write_bytecode = True
import core  # noqa: E402  (segments(race) gives each window's lap % ranges)


def rnd(o, n=3):
    if isinstance(o, float):
        return None if np.isnan(o) else round(o, n)
    if isinstance(o, dict):
        return {k: rnd(v, n) for k, v in o.items()}
    if isinstance(o, list):
        return [rnd(v, n) for v in o]
    return o


# circuits: MultiViewer corners (same x/y frame as OpenF1 location)
rows = []
for race in ["monza", "bahrain", "barcelona", "spielberg", "hungary", "zandvoort"]:
    c = json.loads((REPO / "data" / "raw" / race / "circuit.json").read_text())
    for k in c["corners"]:
        rows.append({"race": race, "number": k["number"], "letter": k.get("letter") or "",
                     "x": k["trackPosition"]["x"], "y": k["trackPosition"]["y"], "angle": k["angle"]})
pd.DataFrame(rows).to_csv(OUT / "circuits.csv", index=False)

races = json.loads((HERE / "out" / "races.json").read_text())
poles = json.loads((HERE / "out" / "duels.json").read_text())
paired = {"combos": {}, "poles": {}}
for key, v in races.items():
    ranges = {s["name"]: [[round(a, 3), round(b, 3)] for a, b in s["ranges"]] for s in core.segments(v["race"])}
    keep = {k: v[k] for k in ("race", "compound", "n_pairs", "fresh_age", "worn_age", "dage", "fresh_lapno",
                               "worn_lapno", "fresh_time", "worn_time", "lap_loss_raw", "fuel_gain", "lap_loss",
                               "lap_loss_ci", "corner_sum_raw", "straight_sum_raw", "model_tire_race",
                               "model_fuel_race", "model_tire_compound", "model_pred_race", "model_pred_compound",
                               "sig_corners_raw", "n_corners", "chart")}
    keep["segments"] = [{**{k: s[k] for k in ("name", "kind", "len_pct", "loss_raw", "lo_raw", "hi_raw", "sig_raw",
                                               "q_s", "fresh_minus_q", "worn_minus_q", "dsv_raw")},
                         "ranges": ranges[s["name"]]} for s in v["segments"]]
    q = v["quali"]
    keep["quali"] = {k: q[k] for k in ("lap", "fresh_gap", "worn_gap", "fuel_fresh", "fuel_worn", "tire_fresh",
                                       "tire_worn", "rest_fresh", "rest_worn", "apex_align_mean_pct")}
    paired["combos"][key] = rnd(keep)
for race, d in poles.items():
    p = d["drivers"][0]
    paired["poles"][race] = rnd({"code": p["code"], "name": p["name"], "lap": p["lap_time"]})
(OUT / "paired.json").write_text(json.dumps(paired, separators=(",", ":")))

duels = json.loads((HERE / "out" / "duels10.json").read_text())
fade = json.loads((HERE / "out" / "fade.json").read_text())  # pipeline/fade.py
keepd = []
for d in duels:
    x = {k: d[k] for k in ("id", "race", "track", "segment", "q_gap", "sector_gaps", "corner_sum", "straight_sum",
                           "teammates", "reversal", "flip", "grid", "finish", "classified", "why", "contrast",
                           "wear_diff", "z_wear", "fuel_s_per_lap", "model_tire_s_per_lap", "note", "drs_pct",
                           "corner_deltas")}
    x["drivers"] = [{k: dr[k] for k in ("code", "number", "name", "team", "color", "lap", "lap_time", "sectors",
                                        "tel", "pos")} for dr in d["drivers"]]
    x["wear"] = d["wear"]
    x["states"] = {k: {**{f: v[f] for f in v if f != "drivers"},
                       "drivers": [{f: lap[f] for f in ("lap", "lap_time", "sectors", "age", "compound", "stint", "corr",
                                                        "tel", "pos")} for lap in v["drivers"]]}
                   for k, v in d["states"].items()}
    x["replay"] = d["replay"]
    x["fade"] = fade[d["id"]]
    keepd.append(rnd(x, 4))
(OUT / "duels.json").write_text(json.dumps(keepd, separators=(",", ":")))
throttle = pd.read_csv(HERE / "out" / "throttle.csv").rename(columns={"worn_minus_fresh_m": "shift_m"})
throttle.round({"min_kmh": 1, "shift_m": 2, "lo": 2, "hi": 2, "p": 5, "p_holm": 5}).to_csv(OUT / "throttle_on.csv",
                                                                                         index=False)
pd.read_csv(HERE / "out" / "windows.csv").round(3).to_csv(OUT / "window_sensitivity.csv", index=False)
for f in OUT.iterdir():
    print(f.name, f.stat().st_size)
