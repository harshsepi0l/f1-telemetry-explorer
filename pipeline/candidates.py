"""Duel candidates across all 6 races: every same-race driver pair with a common qualifying segment.
Speed: the pair's lap times in the latest qualifying segment both drivers set a time in (session_result Q3/Q2/Q1).
Wear: per driver per stint, OLS slope of fuel-corrected lap time on tire age over race_data.clean kept laps;
fuel correction uses the race's fuel s/lap from results/stint_split.csv (the linear model's lap-number term).
Driver wear = inverse-variance mean over stints with >= MIN_LAPS laps. Writes out/candidates.csv, out/stints.csv.
"""
import sys
sys.dont_write_bytecode = True
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import race_data  # noqa: E402

HERE = Path(__file__).resolve().parent
QRAW = P3 = REPO / "data" / "raw"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
MIN_LAPS = 8
SPLIT = pd.read_csv(REPO / "results/stint_split.csv").set_index("race")


def q_times(s):
    return [None if v.strip() in ("None", "nan", "") else float(v) for v in s.strip("[]").split(",")]


def stint_slopes(race):
    df = race_data.clean(race)
    df = df[race_data.kept(df)].copy()
    fuel = SPLIT.loc[race, "fuel s/lap"]
    df["corr"] = df.lap_time_s - fuel * df.lap_number
    rows = []
    for (dn, st), g in df.groupby(["driver", "stint_number"]):
        n = len(g)
        if n < 3 or g.tyre_age.nunique() < 3:
            continue
        lr = stats.linregress(g.tyre_age, g["corr"])
        tq = stats.t.ppf(0.975, n - 2)
        rows.append({"race": race, "driver": int(dn), "stint": int(st), "compound": g.compound.iloc[0], "n": n,
                     "age0": int(g.tyre_age.min()), "age1": int(g.tyre_age.max()),
                     "lap0": int(g.lap_number.min()), "lap1": int(g.lap_number.max()),
                     "slope": lr.slope, "se": lr.stderr, "lo": lr.slope - tq * lr.stderr,
                     "hi": lr.slope + tq * lr.stderr, "small": n < MIN_LAPS})
    return pd.DataFrame(rows), df, fuel


def driver_wear(st):
    big = st[~st.small]
    use = big if len(big) else st
    w = 1 / use.se.clip(lower=1e-3) ** 2
    m = (use.slope * w).sum() / w.sum()
    return m, np.sqrt(1 / w.sum()), int(len(big)), int(use.n.sum()), "/".join(use.compound.str[0])


if __name__ == "__main__":
    cands, allst = [], []
    for race in race_data.RACES:
        st, _, fuel = stint_slopes(race)
        allst.append(st)
        sr = pd.read_csv(QRAW / race / "quali" / "session_result.csv")
        drv = pd.read_csv(QRAW / race / "quali" / "drivers.csv").drop_duplicates("driver_number").set_index("driver_number")
        fin = pd.read_csv(P3 / race / "race" / "session_result.csv").set_index("driver_number")
        q = {int(r.driver_number): (int(r.position), q_times(r.duration)) for r in sr.itertuples() if pd.notna(r.position)}
        for a, b in combinations(sorted(q), 2):
            (pa, qa), (pb, qb) = q[a], q[b]
            seg = max((i for i in range(3) if qa[i] is not None and qb[i] is not None), default=None)
            sa, sb = st[st.driver == a], st[st.driver == b]
            if seg is None or sa.empty or sb.empty:
                continue
            if qa[seg] > qb[seg]:  # a = faster in the common segment
                a, b, pa, pb, qa, qb, sa, sb = b, a, pb, pa, qb, qa, sb, sa
            wa, sea, nba, la, ca = driver_wear(sa)
            wb, seb, nbb, lb, cb = driver_wear(sb)
            fa, fb = fin.loc[a], fin.loc[b]
            classified = not (fa.dnf or fa.dns or fa.dsq or fb.dnf or fb.dns or fb.dsq)
            d = wa - wb
            cands.append({
                "race": race, "a": drv.loc[a, "name_acronym"], "b": drv.loc[b, "name_acronym"], "a_no": a, "b_no": b,
                "team_a": drv.loc[a, "team_name"], "team_b": drv.loc[b, "team_name"],
                "teammates": drv.loc[a, "team_name"] == drv.loc[b, "team_name"],
                "seg": f"Q{seg + 1}", "qa": qa[seg], "qb": qb[seg], "q_gap": qb[seg] - qa[seg],
                "grid_a": pa, "grid_b": pb,
                "wear_a": wa, "wear_b": wb, "se_a": sea, "se_b": seb, "wear_diff": d, "z_wear": d / np.hypot(sea, seb),
                "stints8_a": nba, "stints8_b": nbb, "laps_a": la, "laps_b": lb, "cmp_a": ca, "cmp_b": cb,
                "small_sample": nba == 0 or nbb == 0,
                "finish_a": None if pd.isna(fa.position) else int(fa.position),
                "finish_b": None if pd.isna(fb.position) else int(fb.position), "classified": classified,
                "fuel": fuel, "model_tire": SPLIT.loc[race, "tire s/lap"],
            })
    c = pd.DataFrame(cands)
    c["reversal"] = (c.wear_diff > 0) & (c.z_wear.abs() >= 1)  # faster qualifier wore tires faster
    c["flip"] = c.classified & (c.finish_a > c.finish_b)  # race result reversed the qualifying order
    c.to_csv(OUT / "candidates.csv", index=False)
    pd.concat(allst).to_csv(OUT / "stints.csv", index=False)
    print(len(c), "candidates;", c.teammates.sum(), "teammate pairs;", c.reversal.sum(), "reversals;", c.flip.sum(), "flips;",
          c.small_sample.sum(), "small-sample")
    print(c.groupby("race").size().to_string())
