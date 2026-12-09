"""Seconds lost per corner, quali ceiling, sector check and throttle-on point (used by compute.py).
Reads the repo's race data and the cache in data/raw. Run on its own it prints a report for Bahrain and Monza.
"""
import sys
sys.dont_write_bytecode = True
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import corner_speed as cs  # noqa: E402
import race_data  # noqa: E402

HERE = Path(__file__).resolve().parent
RAW = REPO / "data" / "raw"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
FINE = np.round(np.arange(0, 100.0001, 0.05), 3)
BOOT = 4000
WIN = 2.0  # % of lap either side of a corner group's first/last corner and apex
QUALI = {"bahrain": ("bahrain_q_laps_81.csv", "bahrain_q_car_81_14.csv", 14),
         "monza": ("monza_q_laps_1.csv", "monza_q_car_1_17.csv", 17)}
SPLIT = pd.read_csv(REPO / "results/stint_split.csv").set_index("race")


def trace(car, row):
    """lap_trace from corner_speed, plus time and throttle, endpoints included (t=0 at pct 0, t=lap at pct 100)."""
    t = (pd.to_datetime(car.date, format="ISO8601") - pd.Timestamp(row.date_start)).dt.total_seconds().to_numpy()
    o = np.argsort(t, kind="stable")
    t, v, th = t[o], car.speed.to_numpy(float)[o], car.throttle.to_numpy(float)[o]
    dist = np.r_[0, np.cumsum((v[1:] + v[:-1]) / 2 / 3.6 * np.diff(t))]
    d0, d1 = np.interp([0, row.lap_duration], t, dist)
    inside = (t >= 0) & (t <= row.lap_duration)
    pct = (dist[inside] - d0) / (d1 - d0) * 100
    return {"pct": pct, "speed": v[inside], "throttle": th[inside], "t": t[inside], "lap": row.lap_duration,
            "length_m": d1 - d0,
            "tp": np.r_[0, pct, 100], "tt": np.r_[0, t[inside], row.lap_duration],
            "s1": row.duration_sector_1, "s2": row.duration_sector_2}


def race_traces(race, compound):
    laps = cs.lap_rows(race)
    ps = cs.load(race, "pairs")
    ps = ps[ps.compound == compound].reset_index(drop=True)
    tr = {}
    for p in ps.itertuples():
        for lap in (p.fresh_lap, p.worn_lap):
            tr[(p.driver, lap)] = trace(pd.read_csv(cs.raw_path(race, f"car_{p.driver}_{lap}.csv")), laps.loc[(p.driver, lap)])
    return ps, tr


def quali_trace(race):
    lap_file, car_file, lap = QUALI[race]
    laps = pd.read_csv(RAW / lap_file).set_index("lap_number")
    return trace(pd.read_csv(RAW / car_file), laps.loc[lap])


def segments(race):
    """Corner windows around each corner group, straights in between; the straight over the line wraps."""
    c = cs.load(race, "corners")
    g = c.groupby("group", sort=False).agg(lo=("pct", "min"), hi=("pct", "max"), apex=("apex", "first"),
                                          flat=("flat", "first")).reset_index()
    g["lo"] = np.minimum(g.lo, g.apex) - WIN
    g["hi"] = np.maximum(g.hi, g.apex) + WIN
    g = g.sort_values("apex").reset_index(drop=True)
    for i in range(len(g) - 1):  # split overlaps at the midpoint
        if g.hi[i] > g.lo[i + 1]:
            mid = (g.hi[i] + g.lo[i + 1]) / 2
            g.loc[i, "hi"], g.loc[i + 1, "lo"] = mid, mid
    rows = []
    for i, r in g.iterrows():
        rows.append({"name": f"T{r.group}", "kind": "corner", "ranges": [(r.lo, r.hi)], "apex": r.apex, "flat": r.flat})
        nxt = g.lo[i + 1] if i + 1 < len(g) else None
        if nxt is not None and nxt > r.hi + 1e-9:
            rows.append({"name": f"after T{r.group}", "kind": "straight", "ranges": [(r.hi, nxt)]})
    rows.append({"name": "main straight", "kind": "straight", "ranges": [(g.hi.iloc[-1], 100.0), (0.0, g.lo.iloc[0])]})
    return rows


def seg_time_ds_v(tr, ranges, L):
    """Method B: integrate dt = ds / v on a common distance axis (race median lap length L metres)."""
    v = np.interp(FINE, tr["pct"], tr["speed"]) / 3.6
    vm = (v[1:] + v[:-1]) / 2
    dt = L * 0.0005 / vm
    mids = (FINE[1:] + FINE[:-1]) / 2
    return sum(dt[(mids >= a) & (mids < b)].sum() for a, b in ranges)


def seg_time_clock(tr, ranges):
    """Method A: the timestamps themselves, time at each boundary interpolated on lap %."""
    return sum(np.interp(b, tr["tp"], tr["tt"]) - np.interp(a, tr["tp"], tr["tt"]) for a, b in ranges)


def boot_ci(x, rng):
    idx = rng.integers(0, len(x), (BOOT, len(x)))
    m = x[idx].mean(axis=1)
    return np.percentile(m, [2.5, 97.5])


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0
    for k, i in enumerate(order):
        run = max(run, (len(p) - k) * p[i])
        adj[i] = min(1, run)
    return adj


def medium_fit(race, compound):
    df = race_data.clean(race)
    df = df[race_data.kept(df) & (df.compound == compound)]
    reg = LinearRegression().fit(df[["tyre_age", "lap_number"]], df.rel_time)
    return reg.coef_[0], reg.coef_[1], df


def analyse(race, compound, quali=False, verbose=True):
    rng = np.random.default_rng(735)
    ps, tr = race_traces(race, compound)
    L = np.median([t["length_m"] for t in tr.values()])
    segs = segments(race)
    tire_pool, fuel_pool = SPLIT.loc[race, "tire s/lap"], SPLIT.loc[race, "fuel s/lap"]
    tire_c, fuel_c, kept = medium_fit(race, compound)
    n = len(ps)
    dlap = (ps.worn_lap - ps.fresh_lap).to_numpy(float)
    dage = (ps.worn_age - ps.fresh_age).to_numpy(float)
    fresh_lap = np.array([tr[(p.driver, p.fresh_lap)]["lap"] for p in ps.itertuples()])
    worn_lap = np.array([tr[(p.driver, p.worn_lap)]["lap"] for p in ps.itertuples()])
    fuel_gain = -fuel_pool * dlap  # seconds the worn lap gained from burnt fuel (positive)

    seg_rows = []
    F, W, FA, WA = [], [], [], []
    for s in segs:
        f = np.array([seg_time_ds_v(tr[(p.driver, p.fresh_lap)], s["ranges"], L) for p in ps.itertuples()])
        w = np.array([seg_time_ds_v(tr[(p.driver, p.worn_lap)], s["ranges"], L) for p in ps.itertuples()])
        fa = np.array([seg_time_clock(tr[(p.driver, p.fresh_lap)], s["ranges"]) for p in ps.itertuples()])
        wa = np.array([seg_time_clock(tr[(p.driver, p.worn_lap)], s["ranges"]) for p in ps.itertuples()])
        F.append(f); W.append(w); FA.append(fa); WA.append(wa)
    F, W, FA, WA = map(np.array, (F, W, FA, WA))  # segments x pairs
    share = FA / FA.sum(axis=0)  # fuel allotted by each segment's share of the fresh lap time
    raw_loss = WA - FA
    adj_loss = raw_loss + share * fuel_gain
    for k, s in enumerate(segs):
        x = adj_loss[k]
        lo, hi = boot_ci(x, rng)
        p = stats.ttest_1samp(x, 0).pvalue
        rlo, rhi = boot_ci(raw_loss[k], rng)
        row = {"name": s["name"], "kind": s["kind"], "len_pct": sum(b - a for a, b in s["ranges"]),
               "fresh_s": FA[k].mean(), "raw_loss": raw_loss[k].mean(), "raw_lo": rlo, "raw_hi": rhi,
               "loss": x.mean(), "lo": lo, "hi": hi, "p": p,
               "dsv_raw_loss": (W[k] - F[k]).mean(), "raw_p": stats.ttest_1samp(raw_loss[k], 0).pvalue}
        seg_rows.append(row)
    seg = pd.DataFrame(seg_rows)
    seg["p_holm_all"] = holm(seg.p)
    seg["p_holm_corners"] = np.nan
    cm = seg.kind == "corner"
    seg.loc[cm, "p_holm_corners"] = holm(seg.p[cm])
    seg["sig"] = seg.p_holm_corners.fillna(seg.p_holm_all) < 0.05
    seg["raw_p_holm_corners"] = np.nan
    seg.loc[cm, "raw_p_holm_corners"] = holm(seg.raw_p[cm])
    seg["raw_sig"] = seg.raw_p_holm_corners < 0.05

    # km/h at corners (same as app)
    kmh = cs.corner_stats(race, compound).set_index("group")
    seg["kmh"] = seg.name.map(lambda nm: kmh["mean"].get(nm[1:], np.nan) if nm.startswith("T") else np.nan)
    seg["kmh_lo"] = seg.name.map(lambda nm: kmh["lo"].get(nm[1:], np.nan) if nm.startswith("T") else np.nan)
    seg["kmh_hi"] = seg.name.map(lambda nm: kmh["hi"].get(nm[1:], np.nan) if nm.startswith("T") else np.nan)

    # closure
    clos = {
        "n_pairs": n, "L_m": L,
        "official_raw_lap_loss": (worn_lap - fresh_lap).mean(),
        "clock_segments_sum_raw": raw_loss.sum(axis=0).mean(),
        "dsv_segments_sum_raw": (W - F).sum(axis=0).mean(),
        "dsv_lap_fresh_minus_official": (F.sum(axis=0) - fresh_lap).mean(),
        "dsv_lap_worn_minus_official": (W.sum(axis=0) - worn_lap).mean(),
        "dsv_lap_abs_err_max": np.abs(np.r_[F.sum(axis=0) - fresh_lap, W.sum(axis=0) - worn_lap]).max(),
        "fuel_gain_mean": fuel_gain.mean(),
        "fuel_corrected_lap_loss": (worn_lap - fresh_lap + fuel_gain).mean(),
        "fuel_corrected_lap_loss_ci": list(boot_ci(worn_lap - fresh_lap + fuel_gain, rng)),
        "segments_sum_adj": adj_loss.sum(axis=0).mean(),
        "corner_sum_adj": adj_loss[cm.to_numpy()].sum(axis=0).mean(),
        "straight_sum_adj": adj_loss[~cm.to_numpy()].sum(axis=0).mean(),
        "corner_sum_raw": raw_loss[cm.to_numpy()].sum(axis=0).mean(),
        "straight_sum_raw": raw_loss[~cm.to_numpy()].sum(axis=0).mean(),
        "corner_share_of_lap_pct": seg[cm].len_pct.sum(),
        "mean_dage": dage.mean(), "mean_dlap": dlap.mean(),
        "model_pooled_tire": tire_pool, "model_pooled_fuel": fuel_pool,
        "model_pooled_pred": tire_pool * dage.mean(),
        "compound_fit_tire": tire_c, "compound_fit_fuel": fuel_c,
        "compound_fit_pred": tire_c * dage.mean(),
        "fresh_age_mean": ps.fresh_age.mean(), "worn_age_mean": ps.worn_age.mean(),
        "fresh_lapno_mean": ps.fresh_lap.mean(), "worn_lapno_mean": ps.worn_lap.mean(),
        "fresh_time_mean": fresh_lap.mean(), "worn_time_mean": worn_lap.mean(),
    }
    clos["corner_sum_adj_ci"] = list(boot_ci(adj_loss[cm.to_numpy()].sum(axis=0), rng))
    clos["straight_sum_adj_ci"] = list(boot_ci(adj_loss[~cm.to_numpy()].sum(axis=0), rng))

    # sector check: per-pair official sector diffs vs integrated diffs inside sector boundaries
    sb1 = np.median([np.interp(t["s1"], t["tt"], t["tp"]) for t in tr.values()])
    sb2 = np.median([np.interp(t["s1"] + t["s2"], t["tt"], t["tp"]) for t in tr.values()])
    sectors = [(0, sb1), (sb1, sb2), (sb2, 100)]
    laps = cs.lap_rows(race)
    sec = []
    for j, (a, b) in enumerate(sectors):
        col = f"duration_sector_{j + 1}"
        off = np.array([laps.loc[(p.driver, p.worn_lap)][col] - laps.loc[(p.driver, p.fresh_lap)][col] for p in ps.itertuples()])
        integ = np.array([seg_time_clock(tr[(p.driver, p.worn_lap)], [(a, b)]) - seg_time_clock(tr[(p.driver, p.fresh_lap)], [(a, b)])
                          for p in ps.itertuples()])
        fshare = np.array([seg_time_clock(tr[(p.driver, p.fresh_lap)], [(a, b)]) / tr[(p.driver, p.fresh_lap)]["lap"] for p in ps.itertuples()])
        # regression on all kept laps of this compound: sector time vs tyre_age + lap_number, driver-centred
        kl = kept.merge(laps.reset_index()[["driver_number", "lap_number", col]].rename(columns={"driver_number": "driver"}),
                        on=["driver", "lap_number"])
        kl = kl[kl[col].notna()]
        y = kl[col] - kl.groupby("driver")[col].transform("mean")
        reg = LinearRegression().fit(kl[["tyre_age", "lap_number"]], y)
        # which segments sit inside this sector (by midpoint of first range)
        inside = [k for k, s in enumerate(segs) if a <= (s["ranges"][0][0] + s["ranges"][0][1]) / 2 < b]
        sec.append({"sector": j + 1, "from_pct": a, "to_pct": b,
                    "official_raw": off.mean(), "official_raw_ci": list(boot_ci(off, rng)),
                    "integrated_raw": integ.mean(),
                    "official_fuel_adj": (off + fshare * fuel_gain).mean(),
                    "official_fuel_adj_ci": list(boot_ci(off + fshare * fuel_gain, rng)),
                    "reg_tire": reg.coef_[0], "reg_fuel": reg.coef_[1], "reg_pred": reg.coef_[0] * dage.mean(),
                    "segments": [segs[k]["name"] for k in inside],
                    "segments_adj_sum": adj_loss[inside].sum(axis=0).mean()})

    # throttle-on after slow corners (fresh mean min speed < 150)
    thr = []
    for k, s in enumerate(segs):
        if s["kind"] != "corner" or s["flat"]:
            continue
        mins_f = []
        d = []
        for p in ps.itertuples():
            vals = []
            for lap in (p.fresh_lap, p.worn_lap):
                t = tr[(p.driver, lap)]
                near = np.where(np.abs(t["pct"] - s["apex"]) <= 1.0)[0]
                if not len(near):
                    vals.append(np.nan); continue
                i0 = near[np.argmin(t["speed"][near])]
                after = np.where((np.arange(len(t["pct"])) > i0) & (t["throttle"] >= 99))[0]
                vals.append((t["pct"][after[0]] - t["pct"][i0]) / 100 * L if len(after) else np.nan)
                if lap == p.fresh_lap:
                    mins_f.append(t["speed"][i0])
            d.append(vals[1] - vals[0])
        d = np.array(d, float)
        d = d[~np.isnan(d)]
        if np.mean(mins_f) < 150 and len(d) > 5:
            lo, hi = boot_ci(d, rng)
            thr.append({"corner": s["name"], "min_kmh": np.mean(mins_f), "n": len(d), "worn_minus_fresh_m": d.mean(),
                        "lo": lo, "hi": hi, "p": stats.ttest_1samp(d, 0).pvalue})
    thr = pd.DataFrame(thr)
    if len(thr):
        thr["p_holm"] = holm(thr.p)

    # mean traces for the chart (0.5% grid)
    grid = np.round(np.arange(0, 100.001, 0.5), 2)
    fresh_mean = np.mean([np.interp(grid, tr[(p.driver, p.fresh_lap)]["pct"], tr[(p.driver, p.fresh_lap)]["speed"]) for p in ps.itertuples()], axis=0)
    worn_mean = np.mean([np.interp(grid, tr[(p.driver, p.worn_lap)]["pct"], tr[(p.driver, p.worn_lap)]["speed"]) for p in ps.itertuples()], axis=0)
    out = {"race": race, "compound": compound, "closure": clos, "segments": seg.to_dict("records"),
           "sectors": sec, "throttle": thr.to_dict("records"),
           "chart": {"pct": grid.tolist(), "fresh": np.round(fresh_mean, 1).tolist(), "worn": np.round(worn_mean, 1).tolist()},
           "corners": cs.load(race, "corners")[["corner", "pct", "group"]].to_dict("records")}

    if quali:
        q = quali_trace(race)
        qv = np.interp(grid, q["pct"], q["speed"])
        out["chart"]["quali"] = np.round(qv, 1).tolist()
        qrows = []
        for k, s in enumerate(segs):
            qs = seg_time_clock(q, s["ranges"])
            row = {"name": s["name"], "kind": s["kind"], "quali_s": qs,
                   "fresh_minus_q": FA[k].mean() - qs, "worn_minus_q": WA[k].mean() - qs}
            if s["kind"] == "corner":
                row["q_kmh"] = cs.corner_speed(q, s["apex"], s["flat"])
                row["fresh_kmh"] = np.mean([cs.corner_speed(tr[(p.driver, p.fresh_lap)], s["apex"], s["flat"]) for p in ps.itertuples()])
                row["worn_kmh"] = np.mean([cs.corner_speed(tr[(p.driver, p.worn_lap)], s["apex"], s["flat"]) for p in ps.itertuples()])
            qrows.append(row)
        total_laps = int(laps.reset_index().lap_number.max())
        fresh_gap = fresh_lap.mean() - q["lap"]
        fuel_fresh = -fuel_pool * (total_laps - ps.fresh_lap.mean())  # fuel on board vs end of race, s
        fuel_worn = -fuel_pool * (total_laps - ps.worn_lap.mean())
        tire_fresh = tire_c * ps.fresh_age.mean()
        tire_worn = tire_c * ps.worn_age.mean()
        # alignment check: quali slowest points vs race fresh slowest points
        qa = []
        for s in segs:
            if s["kind"] == "corner" and not s["flat"]:
                near = np.abs(grid - s["apex"]) <= 1.5
                qa.append(abs(grid[near][np.argmin(qv[near])] - grid[near][np.argmin(fresh_mean[near])]))
        out["quali"] = {"lap": q["lap"], "length_m": q["length_m"], "total_laps": total_laps,
                        "fresh_gap": fresh_gap, "worn_gap": worn_lap.mean() - q["lap"],
                        "fuel_fresh": fuel_fresh, "fuel_worn": fuel_worn,
                        "tire_fresh": tire_fresh, "tire_worn": tire_worn,
                        "rest_fresh": fresh_gap - fuel_fresh - tire_fresh,
                        "rest_worn": worn_lap.mean() - q["lap"] - fuel_worn - tire_worn,
                        "apex_align_max_pct": max(qa), "apex_align_mean_pct": float(np.mean(qa)),
                        "segments": qrows}
        # pole driver's own pairs, if any
        mine = ps[ps.driver == int(QUALI[race][1].split("_")[3])]
        out["quali"]["pole_driver_pairs"] = [{"fresh_lap": int(p.fresh_lap), "worn_lap": int(p.worn_lap),
                                              "fresh_time": p.fresh_time, "worn_time": p.worn_time} for p in mine.itertuples()]

    (OUT / f"{race}_{compound.lower()}.json").write_text(json.dumps(out, default=float, indent=1))
    if verbose:
        pd.set_option("display.width", 220)
        print(f"\n=== {race} {compound}  n={n}  L={L:.0f} m")
        print(seg[["name", "kind", "len_pct", "fresh_s", "raw_loss", "loss", "lo", "hi", "p", "p_holm_corners", "p_holm_all", "sig", "kmh", "kmh_lo", "kmh_hi", "dsv_raw_loss"]].round(3).to_string(index=False))
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in clos.items()}, default=lambda x: [round(float(i), 3) for i in x], indent=0))
        print(pd.DataFrame(sec).round(3).to_string(index=False))
        if len(thr):
            print(thr.round(3).to_string(index=False))
        if quali:
            qq = out["quali"]
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in qq.items() if k != "segments"})
            print(pd.DataFrame(qq["segments"]).round(3).to_string(index=False))
    return out


if __name__ == "__main__":
    import sys as _s
    if "--sens" in _s.argv:
        for w in (1.0, 2.0, 3.0):
            WIN = w
            for race in ("bahrain", "monza"):
                c = analyse(race, "MEDIUM", verbose=False)["closure"]
                print(f"WIN={w} {race}: corners raw {c['corner_sum_raw']:.3f} straights raw {c['straight_sum_raw']:.3f} corner share of lap {c['corner_share_of_lap_pct']:.1f}%")
        _s.exit()
    if "--all" in _s.argv:
        rows = []
        for race in race_data.RACES:
            o = analyse(race, "MEDIUM", verbose=False)
            c = o["closure"]
            seg = pd.DataFrame(o["segments"])
            top = seg[seg.kind == "corner"].sort_values("raw_loss", ascending=False).iloc[0]
            rows.append({"race": race, "n": c["n_pairs"], "dage": c["mean_dage"], "raw_lap": c["official_raw_lap_loss"],
                         "fuel_gain": c["fuel_gain_mean"], "adj_lap": c["fuel_corrected_lap_loss"],
                         "adj_lo": c["fuel_corrected_lap_loss_ci"][0], "adj_hi": c["fuel_corrected_lap_loss_ci"][1],
                         "per10": c["fuel_corrected_lap_loss"] / c["mean_dage"] * 10,
                         "model_pred": c["model_pooled_pred"], "model_tire": c["model_pooled_tire"],
                         "corner_raw": c["corner_sum_raw"], "straight_raw": c["straight_sum_raw"],
                         "raw_sig_corners": int(seg.raw_sig.sum()), "corners": int((seg.kind == "corner").sum()),
                         "top_corner": top["name"], "top_loss": top.raw_loss})
        t = pd.DataFrame(rows)
        print(t.round(3).to_string(index=False))
        t.to_json(OUT / "tracks.json", orient="records", indent=1)
        _s.exit()
    analyse("bahrain", "MEDIUM", quali=True)
    analyse("monza", "MEDIUM", quali=True)
