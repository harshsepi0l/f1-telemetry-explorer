"""Pick 10 duels from out/candidates.csv. Rules (printed into out/selection.json):
eligible: quali gap 0.02 to 1.0 s in the common segment, both drivers classified or not (flip needs both), each driver
has >= 1 stint of >= 8 clean laps. contrast = percentile of |z_wear| + percentile of quali gap among eligible pairs.
Greedy with quotas, best contrast first: >= 4 teammate pairs, >= 3 reversals with |z_wear| >= 2, >= 2 race flips,
>= 1 per race, <= 2 per race, a driver at most twice.
"""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
c = pd.read_csv(HERE / "out" / "candidates.csv")
RULES = {"q_gap_min": 0.02, "q_gap_max": 1.0, "min_laps_stint": 8, "n": 10, "teammates_min": 4,
         "reversal_min": 3, "reversal_z": 2.0, "flip_min": 2, "per_race_max": 2, "per_driver_max": 2}
e = c[(c.q_gap >= RULES["q_gap_min"]) & (c.q_gap <= RULES["q_gap_max"]) & ~c.small_sample].copy()
# a lap whose cached car data has a gap of 2 s or more fails the Data tab's drop rule (out/lap_quality.csv)
lq = pd.read_csv(HERE / "out" / "lap_quality.csv")
bad_t = {(r.race, round(r.lap_time, 3)) for r in lq[lq.max_gap_s >= 2].itertuples()}
RULES["excluded_laps"] = lq[lq.max_gap_s >= 2].round(3).to_dict("records")
bad = [(r.race, round(r.qa, 3)) in bad_t or (r.race, round(r.qb, 3)) in bad_t for r in e.itertuples()]
e = e[~pd.Series(bad, index=e.index)].copy()
e["contrast"] = e.z_wear.abs().rank(pct=True) + e.q_gap.rank(pct=True)
e["strong_rev"] = (e.wear_diff > 0) & (e.z_wear.abs() >= RULES["reversal_z"])
e = e.sort_values("contrast", ascending=False)
races = list(dict.fromkeys(c.race))


def ok(row, picked):
    if any((p.race == row.race) and {p.a, p.b} == {row.a, row.b} for p in picked):
        return False
    if sum(p.race == row.race for p in picked) >= RULES["per_race_max"]:
        return False
    used = [d for p in picked for d in (p.a, p.b)]
    return used.count(row.a) < RULES["per_driver_max"] and used.count(row.b) < RULES["per_driver_max"]


reasons, picked = {}, []
# quotas first, each ranked by |z_wear| inside its group and kept only if the caps allow it
e["az"] = e.z_wear.abs()
QUOTAS = [("teammates (same car), faster qualifier wore faster", e.teammates & e.strong_rev, 2),
          ("teammates (same car), faster qualifier also wore slower", e.teammates & ~e.strong_rev & (e.az >= 2), 2),
          ("reversal: faster qualifier wore faster and finished behind", e.strong_rev & e.flip, 2),
          ("near-equal qualifying pace (< 0.10 s), different wear", (e.q_gap < 0.10) & (e.az >= 2), 1)]
RULES["quotas"] = [[w, k] for w, _, k in QUOTAS]
for why, mask, k in QUOTAS:
    n = 0
    for row in e[mask].sort_values("az", ascending=False).itertuples():
        if n >= k:
            break
        if ok(row, picked):
            picked.append(row)
            reasons[(row.race, row.a, row.b)] = why
            n += 1
for race in races:  # every race at least once
    if not any(p.race == race for p in picked):
        for row in e[e.race == race].itertuples():
            if ok(row, picked):
                picked.append(row)
                reasons[(row.race, row.a, row.b)] = "race coverage"
                break
for row in e.itertuples():  # fill on contrast
    if len(picked) >= RULES["n"]:
        break
    if ok(row, picked):
        picked.append(row)
        reasons[(row.race, row.a, row.b)] = "highest remaining contrast"

sel = pd.DataFrame(picked).drop(columns=["Index"])
sel["why"] = [reasons[(r.race, r.a, r.b)] for r in sel.itertuples()]
sel = sel.sort_values(["race", "q_gap"]).reset_index(drop=True)
counts = {"eligible": int(len(e)), "candidates": int(len(c)), "teammates": int(sel.teammates.sum()),
          "strong_reversals": int(sel.strong_rev.sum()), "flips": int(sel.flip.sum()),
          "races": sel.race.value_counts().to_dict()}
(HERE / "out" / "selection.json").write_text(json.dumps({"rules": RULES, "counts": counts,
                                                         "picks": sel.to_dict("records")}, default=str, indent=1))
pd.set_option("display.width", 250)
print(counts)
print(sel[["race", "a", "b", "teammates", "seg", "q_gap", "wear_a", "wear_b", "z_wear", "strong_rev", "flip",
           "grid_a", "grid_b", "finish_a", "finish_b", "contrast", "why"]].round(3).to_string())
