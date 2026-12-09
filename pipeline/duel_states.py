"""Race laps for each duel's tire-age states, Early, Mid and Late stint (used by build_duels.py).

Rule: of the two drivers' same-compound stints, the pair with the largest shared tire-age range (more laps breaks a
tie). Both drivers' laps in a state have the same tire age, and each is a race_data.clean kept lap whose car data is
usable: no gap of MAX_GAP_S or more, and an integrated length within MAX_LEN_OFF of the qualifying laps' (the
corner-speed view's lap rule). Early is the lowest shared age with a usable lap for both, Late the highest, and Mid
the usable age closest to halfway between them (a tie goes to the lower age). Two stretches of OpenF1 car data are
broken and get skipped this way: Monza car 23 reads 0 km/h until lap 11, Bahrain car 63 tops out at 151 km/h from lap 45.
OpenF1 car_data and location for every lap tried are cached in data/raw/<race>/race/.

replay() lists the laps the stint replay runs: every age of the shared range where both laps are kept laps, with their
official lap times. Ages where either lap was dropped (pit, slow lap from traffic or a safety car) are skipped and listed.
"""
import race_data
import pandas as pd

STATES = ("early", "mid", "late")
MAX_GAP_S = 2.0
MAX_LEN_OFF = 0.03


def shared_stints(st, na, nb):
    """(compound, stint of a, stint of b, lowest shared age, highest shared age) with the widest shared range."""
    best = None
    for a in st[st.driver == na].itertuples():
        for b in st[st.driver == nb].itertuples():
            if a.compound != b.compound:
                continue
            lo, hi = max(a.age0, b.age0), min(a.age1, b.age1)
            key = (hi - lo, a.n + b.n)
            if best is None or key > best[0]:
                best = (key, (a.compound, int(a.stint), int(b.stint), int(lo), int(hi)))
    assert best is not None and best[0][0] > 0, (na, nb)
    return best[1]


def fetch(race, dn, lap, row, get, raw):
    """OpenF1 car_data and location from 2 s before the lap to 2 s after it, cached as csv."""
    start = pd.Timestamp(row.date_start).tz_localize(None) - pd.Timedelta(seconds=2)
    end = start + pd.Timedelta(seconds=row.lap_duration + 4)
    files = {}
    for ep in ("car_data", "location"):
        files[ep] = raw / race / "race" / f"{ep}_{dn}_{lap}.csv"
        get(f"https://api.openf1.org/v1/{ep}?session_key={race_data.RACES[race]}&driver_number={dn}"
            f"&date>={start.isoformat()}&date<={end.isoformat()}&csv=true", files[ep])
    return files


def states(race, numbers, ref_len, st, laps, lap_payload, get, raw):
    """{state: {age, range, compound, drivers: [lap of a, lap of b]}} and each state's two traces for the corner
    windows. lap_payload(files, row) gives (trace, lap dict) the same way as for the qualifying laps."""
    compound, sa, sb, lo, hi = shared_stints(st, *numbers)
    rows = race_data.load_raw(race)[0].set_index(["driver_number", "lap_number"])
    stints = [laps[(laps.driver == dn) & (laps.stint_number == s)].set_index("tyre_age")
              for dn, s in zip(numbers, (sa, sb))]
    loaded = {}

    def usable(i, age):
        if age not in stints[i].index:
            return None
        c = stints[i].loc[age]
        dn, lap = numbers[i], int(c.lap_number)
        if (dn, lap) not in loaded:
            row = rows.loc[(dn, lap)]
            tr, d = lap_payload(fetch(race, dn, lap, row, get, raw), row)
            ok = d["max_gap_s"] < MAX_GAP_S and abs(tr["length_m"] / ref_len - 1) < MAX_LEN_OFF
            d.update(lap=lap, age=int(age), compound=c.compound, stint=int(c.stint_number), corr=float(c["corr"]))
            loaded[(dn, lap)] = (tr, d) if ok else None
        return loaded[(dn, lap)]

    def first(ages):
        for age in ages:
            a = usable(0, age)
            b = a and usable(1, age)
            if b:
                return age, [a, b]
        raise ValueError(f"no shared tire age with usable laps: {race} {numbers}")

    early = first(range(lo, hi + 1))
    late = first(range(hi, lo - 1, -1))
    half = (early[0] + late[0]) / 2
    mid = first(sorted(range(early[0], late[0] + 1), key=lambda a: (abs(a - half), a)))
    out, traces = {}, {}
    for key, (age, pair) in zip(STATES, (early, mid, late)):
        out[key] = {"age": int(age), "range": [lo, hi], "compound": compound, "drivers": [d for _, d in pair]}
        traces[key] = [tr for tr, _ in pair]
    return out, traces


def replay(race, numbers, st, laps):
    """{compound, range, steps: [{age, lap: [a, b], time: [a, b], corr: [a, b]}], skipped: [{age, drops: [[driver
    index, drop reason]]}]}: one step per shared tire age where both drivers' laps are kept, in age order."""
    compound, sa, sb, lo, hi = shared_stints(st, *numbers)
    clean = race_data.clean(race)
    steps, skipped = [], []
    for age in range(lo, hi + 1):
        rows = [laps[(laps.driver == dn) & (laps.stint_number == s) & (laps.tyre_age == age)]
                for dn, s in zip(numbers, (sa, sb))]
        if all(len(r) == 1 for r in rows):
            steps.append({"age": age, "lap": [int(r.lap_number.iloc[0]) for r in rows],
                          "time": [float(r.lap_time_s.iloc[0]) for r in rows],
                          "corr": [float(r["corr"].iloc[0]) for r in rows]})
            continue
        drops = []
        for i, (dn, s, r) in enumerate(zip(numbers, (sa, sb), rows)):
            if len(r) == 0:
                c = clean[(clean.driver == dn) & (clean.stint_number == s) & (clean.tyre_age == age)]
                drops.append([i, c.drop_reason.iloc[0] if len(c) else "no_lap"])
        skipped.append({"age": age, "drops": drops})
    return {"compound": compound, "range": [lo, hi], "steps": steps, "skipped": skipped}
