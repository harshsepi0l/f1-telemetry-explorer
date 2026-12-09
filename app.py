import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import fastf1
import altair as alt

import corner_speed
import degradation
import race_data

st.set_page_config(page_title="F1 Telemetry Explorer", layout="wide")
st.title("F1 Telemetry Explorer")
with st.expander("New to F1 data? Key terms"):
    st.markdown(
        "- **Lap %**: how far around the lap the car is, from 0 at the start line to 100 back at the line. "
        "Both laps are lined up on this, so the corners match.\n"
        "- **Sector**: the lap is split into three timed parts. Sector times show where the gap was made.\n"
        "- **DRS**: a flap in the rear wing that drivers can open on marked straights to cut drag and gain "
        "top speed. The green stretches on the map are the DRS zones.\n"
        "- **Compound**: the type of tire (Soft, Medium or Hard). Every qualifying fastest lap here was on Softs, "
        "so tires don't explain those gaps.\n"
        "- **Corner minimum speed**: the slowest point through a corner. A higher minimum means the driver "
        "carried more speed through it.\n"
        "- **Tire age**: how many laps a set of tires has done, including laps from earlier in the weekend if the "
        "set was used before.\n"
        "- **Stint**: the run of laps a driver does on one set of tires, between pit stops.\n"
        "- **Fuel correction**: cars burn fuel and get lighter, so laps get faster as the race goes on. The tire "
        "tab removes that trend so what is left is the effect of the tires."
    )

VIEW_W, VIEW_H, PAD = 800, 440, 40                      # track map coordinate space
ROOT = Path(__file__).parent
RACE_HTML = ROOT / "race.html"                          # animated race view + speed chart (HTML/JS)
STINT_HTML = ROOT / "stint.html"                        # modeled stint replay on the race track
CORNERS_HTML = ROOT / "corners.html"                    # mean speed around the lap on fresh vs worn tires
ASSETS_JS = [ROOT / "track_assets.js", ROOT / "speed_chart.js"]  # drawing code shared by both pages
CACHE_DIR = ROOT / "f1_cache"                           # parsed qualifying files shipped with the repo


@st.cache_resource
def load_session():
    fastf1.Cache.enable_cache(str(CACHE_DIR))
    session = fastf1.get_session(2025, "Italian Grand Prix", "Q")
    session.load()
    return session


@st.cache_resource
def load_corners(_session):
    # corner numbers + positions from FastF1's circuit info (empty if it can't be fetched)
    try:
        return _session.get_circuit_info().corners
    except Exception:
        return pd.DataFrame(columns=["X", "Y", "Number", "Letter", "Angle", "Distance"])


def page(html, payload):
    # fill a page template with the shared drawing code and its data
    assets = "\n".join(js.read_text() for js in ASSETS_JS)
    return html.read_text().replace("__ASSETS__", assets).replace("__DATA__", json.dumps(payload))


def team_color(res):
    return f"#{res['TeamColor']}" if isinstance(res["TeamColor"], str) and res["TeamColor"] else "#888888"


def get_fastest(session, laps, driver):
    lap = laps.pick_drivers(driver).pick_fastest()

    tel = lap.get_car_data().add_distance()
    tel["Lap %"] = tel["Distance"] / tel["Distance"].max() * 100
    tel["Time_s"] = tel["Time"].dt.total_seconds()

    pos = lap.get_pos_data()
    pos["Time_s"] = pos["Time"].dt.total_seconds()

    # team name + official team color straight from the F1 timing data
    res = session.results.set_index("Abbreviation").loc[driver]
    color = team_color(res)
    info = {
        "lap": lap["LapTime"].total_seconds(),
        "s1": lap["Sector1Time"].total_seconds(),
        "s2": lap["Sector2Time"].total_seconds(),
        "s3": lap["Sector3Time"].total_seconds(),
        "team": res["TeamName"],
        "color": color,
        "dashed": False,
    }
    return tel, pos, info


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


def rounded(values, nd):
    return [round(float(v), nd) for v in values]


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

    ref_t, ref_pct = tel_ref["Time_s"].to_numpy(), tel_ref["Lap %"].to_numpy()
    pos_t = pos_ref["Time_s"].to_numpy()
    zones = []
    for n, segs in enumerate(spans, start=1):
        paths = []
        for p0, p1 in segs:
            t0, t1 = np.interp([p0, p1], ref_pct, ref_t)
            tt = np.r_[t0, pos_t[(pos_t > t0) & (pos_t < t1)], t1]
            pts = project(np.interp(tt, pos_t, pos_ref["X"]), np.interp(tt, pos_t, pos_ref["Y"]))
            paths.append([rounded(p, 1) for p in pts])
        zones.append({"n": n, "pct": [[round(float(a), 2), round(float(b), 2)] for a, b in segs], "paths": paths})
    return zones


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


def driver_card(code, info):
    st.markdown(
        f'<div style="border:3px solid {info["color"]}; border-radius:10px; padding:12px 16px; margin-bottom:8px;">'
        f'<div style="font-size:28px; font-weight:700; color:{info["color"]};">{code}</div>'
        f'<div style="font-size:15px;">{info["team"]}</div>'
        f'<div style="font-size:14px; margin-top:6px;">'
        f'lap: <b>{info["lap"]:.3f} s</b></div></div>',
        unsafe_allow_html=True,
    )


TRACKS = {"monza": "Monza (Italy)", "bahrain": "Bahrain (Sakhir)", "barcelona": "Barcelona (Spain)",
          "spielberg": "Spielberg (Austria)", "hungary": "Hungary (Budapest)", "zandvoort": "Zandvoort (Netherlands)"}
COMPOUND_COLORS = {"Soft": "#E10600", "Medium": "#F2C200", "Hard": "#8C8C8C"}


@st.cache_data
def load_split():
    return pd.read_csv(ROOT / "results" / "stint_split.csv").set_index("race").round(3)


@st.cache_data
def race_curves(race):
    df = race_data.clean(race)
    curves = {}
    for name in COMPOUND_COLORS:
        result = degradation.tire_curve(df, name.upper())
        if result is not None:
            curves[name] = result
    return curves


MIN_PAIRS = 5        # fewest paired stints for the fresh vs worn speed view
MIN_SLOPE_LAPS = 5   # fewest kept laps for a driver's own wear slope in one stint


@st.cache_data
def paired_speed(race, compound):
    """Mean speed around the lap on the fresh and worn lap of each paired stint, corner changes with 95% ranges,
    and the fuel and lap time numbers for the summary, or None below MIN_PAIRS pairs."""
    code = compound.upper()
    pairs = corner_speed.load(race, "pairs")
    pairs = pairs[pairs.compound == code]
    if len(pairs) < MIN_PAIRS:
        return None
    speed = corner_speed.load(race, "speed")
    speed = speed[speed.compound == code]
    corners = corner_speed.load(race, "corners")
    color = COMPOUND_COLORS[compound]
    fuel = load_split().loc[race, "fuel s/lap"]
    laps_later = float((pairs.worn_lap - pairs.fresh_lap).mean())
    clock = float((pairs.worn_time - pairs.fresh_time).mean())

    def trace(col, label, shade, dashed):
        return {"code": col.upper(), "label": label, "color": shade, "dashed": dashed,
                "tel": {"pct": rounded(speed.pct, 2), "speed": rounded(speed[col], 1)}}

    return {
        "n": len(pairs),
        "drivers": [trace("fresh", f"Fresh: tires {pairs.fresh_age.mean():.1f} laps old on average",
                          lighten(color, 0.45), True),
                    trace("worn", f"Worn: the same sets {pairs.worn_age.mean():.1f} laps old", color, False)],
        "corners": [{"name": c, "pct": round(float(p), 2)} for c, p in zip(corners.corner, corners.pct)],
        "groups": [{"label": g.group, "mean": round(float(g.mean), 2), "lo": round(float(g.lo), 2),
                    "hi": round(float(g.hi), 2), "n": int(g.n), "flat": bool(g.flat),
                    "drop": bool(g.hi < 0), "gain": bool(g.lo > 0)}
                   for g in corner_speed.corner_stats(race, code).itertuples()],
        "lapsLater": round(laps_later, 1), "fuelGain": round(-fuel * laps_later, 2),
        "clock": round(clock, 2), "tireLoss": round(clock - fuel * laps_later, 2),
    }


def corner_sentences(data, compound):
    drops = sorted((g for g in data["groups"] if g["drop"]), key=lambda g: g["mean"])
    if drops:
        top = ", ".join(f"T{g['label']} ({-g['mean']:.0f} km/h, 95% CI {-g['hi']:.1f} to {-g['lo']:.1f})"
                        for g in drops[:3])
        where = (f"Worn {compound} tires cost the most speed at {top}. The other "
                 f"{len(data['groups']) - len(drops)} of {len(data['groups'])} corners show no clear loss.")
    else:
        where = f"No corner shows a clear loss of speed on worn {compound} tires here."
    gains = [f"T{g['label']}" for g in data["groups"] if g["gain"]]
    if gains:
        listed = gains[0] if len(gains) == 1 else ", ".join(gains[:-1]) + " and " + gains[-1]
        where += f" Speed went up at {listed}, probably because the worn lap carried less fuel."
    fuel = (f"Each worn lap came {data['lapsLater']:.0f} laps after its fresh lap on average, so it was about "
            f"{data['fuelGain']:.1f} s quicker from lighter fuel alone, so the fuel hides part of any tire loss. "
            f"On the clock the worn laps were {data['clock']:+.2f} s against the fresh ones, and "
            f"{data['tireLoss']:+.2f} s once the fuel effect is taken out.")
    return where, fuel


@st.cache_data
def wear_laps(race):
    # kept laps with the fitted fuel effect removed, as if every lap ran on the lap 1 fuel load
    df = race_data.clean(race)
    laps = df[race_data.kept(df)]
    return laps.assign(corrected=laps.lap_time_s - load_split().loc[race, "fuel s/lap"] * (laps.lap_number - 1))


def stint_slopes(laps):
    # each driver's own wear in each stint: slope of fuel-corrected lap time against tire age
    rows = []
    for (driver, stint), g in laps.groupby(["driver", "stint_number"]):
        slope = np.polyfit(g.tyre_age, g.corrected, 1)[0] if len(g) >= MIN_SLOPE_LAPS else np.nan
        rows.append({"driver": driver, "stint": int(stint), "compound": g.compound.iloc[0].title(),
                     "laps": len(g), "slope": slope})
    return pd.DataFrame(rows)


@st.cache_data
def race_drivers(race):
    return corner_speed.load(race, "drivers").set_index("driver_number")


def wear_panel(race):
    laps = wear_laps(race)
    drivers = race_drivers(race)
    nums = [n for n in drivers.index if n in set(laps.driver)]
    code = {n: drivers.loc[n, "name_acronym"] for n in nums}
    c1, c2 = st.columns(2)
    a = c1.selectbox("Driver A", nums, index=nums.index(81) if 81 in nums else 0, format_func=code.get,
                     key=f"wear_a_{race}")
    b = c2.selectbox("Driver B", nums, index=nums.index(4) if 4 in nums else 1, format_func=code.get,
                     key=f"wear_b_{race}")
    if a == b:
        st.warning("Pick two different drivers to compare tire wear.")
        return

    pair = laps[laps.driver.isin([a, b])]
    slopes = stint_slopes(pair)
    stints = sorted(slopes.stint.unique())
    label = {n: f"{n} · " + "/".join(dict.fromkeys(slopes[slopes.stint == n].compound)) for n in stints}
    busiest = int(slopes.groupby("stint").laps.sum().idxmax())
    stint = st.radio("Stint", stints, index=stints.index(busiest), format_func=label.get, horizontal=True,
                     key=f"wear_stint_{race}_{a}_{b}")

    colors = {n: f"#{drivers.loc[n, 'team_colour']}" for n in (a, b)}
    if drivers.loc[a, "team_name"] == drivers.loc[b, "team_name"]:
        colors[b] = lighten(colors[b], 0.45)
    tire = load_split().loc[race, "tire s/lap"]
    shown = pair[pair.stint_number == stint].assign(who=lambda d: d.driver.map(code))
    # the model's slope drawn through each driver's stint (level = that stint's mean after removing the slope)
    model = pd.concat([pd.DataFrame({"who": code[n], "tyre_age": [g.tyre_age.min(), g.tyre_age.max()]})
                       .assign(time=lambda m: (g.corrected - tire * g.tyre_age).mean() + tire * m.tyre_age)
                       for n, g in shown.groupby("driver")])
    color = alt.Color("who:N", title=None, scale=alt.Scale(domain=[code[a], code[b]], range=[colors[a], colors[b]]))
    dash = alt.StrokeDash("who:N", legend=None, scale=alt.Scale(domain=[code[a], code[b]], range=[[1, 0], [5, 3]]))
    x = alt.X("tyre_age:Q", title="Tire age (laps)")
    y_title = "Lap time, fuel effect removed (s)"
    laps_line = alt.Chart(shown).mark_line(point=True, strokeWidth=1.8).encode(
        x, alt.Y("corrected:Q", title=y_title, scale=alt.Scale(zero=False)),
        color, dash, tooltip=["who", "lap_number", "tyre_age", alt.Tooltip("corrected:Q", format=".3f")])
    model_line = alt.Chart(model).mark_line(strokeWidth=6, opacity=0.35).encode(
        x, alt.Y("time:Q", title=y_title), color)
    st.altair_chart(model_line + laps_line, width="stretch")

    mine = slopes[slopes.stint == stint].set_index("driver").slope
    m1, m2, m3 = st.columns(3)
    for col, n in ((m1, a), (m2, b)):
        value = mine.get(n, np.nan)
        col.metric(f"{code[n]} wear, stint {stint}", "too few laps" if np.isnan(value) else f"{value:.3f} s per lap")
    m3.metric(f"Model, {TRACKS[race]}, all drivers", f"{tire:.3f} s per lap")

    table = pd.DataFrame({"Stint": stints})
    for n in (a, b):
        own = slopes[slopes.driver == n].set_index("stint")
        table[f"{code[n]} tire"] = table.Stint.map(own.compound)
        table[f"{code[n]} s per lap"] = table.Stint.map(own.slope.round(3))
    st.dataframe(table, hide_index=True)
    fuel = load_split().loc[race, "fuel s/lap"]
    st.write(f"Each lap time has the fitted fuel effect taken out ({-fuel:.3f} s per lap at {TRACKS[race]}), so a "
             f"rising line is the tires. The thick faint lines are the fitted model's {tire:.3f} s per lap drawn "
             "through each driver's stint. Green-flag laps only: laps under the safety car, in and out laps and "
             "laps over 3% off the driver's median are left out.")


STINT_LAPS = [15, 25, 35]
GAP_MAX = 45  # gap chart top in seconds when zoomed out, above the largest modeled gap in any race


@st.cache_data
def stint_payload(race, compound):
    # lap k of a stint = base lap + wear at tire age k, with wear measured from age 1 on the fitted curve
    _, curve = race_curves(race)[compound]
    max_age = int(curve.tyre_age.max())
    options = sorted({min(n, max_age) for n in STINT_LAPS})
    ages = np.arange(1, options[-1] + 1)
    wear = np.interp(ages, curve.tyre_age, curve.time_s) - np.interp(1, curve.tyre_age, curve.time_s)

    pts, ref = race_data.load_track(race)
    xy = make_projector(pts.rename(columns={"x": "X", "y": "Y"}))(pts.x, pts.y)
    # speed in km/h over +-3 samples (OpenF1 x and y are in tenths of a meter), spaces the race view's trail dots
    dist = np.r_[0, np.cumsum(np.hypot(np.diff(pts.x), np.diff(pts.y)))] / 10
    i = np.arange(len(dist))
    lo, hi = np.clip(i - 3, 0, len(i) - 1), np.clip(i + 3, 0, len(i) - 1)
    speed = (dist[hi] - dist[lo]) / (pts.t.to_numpy()[hi] - pts.t.to_numpy()[lo]) * 3.6
    # the modeled car wears its real team livery, looked up the same way as in the qualifying race view
    res = load_session().results.set_index("DriverNumber").loc[str(ref["driver"])]
    return {
        "race": TRACKS[race], "compound": compound, "color": COMPOUND_COLORS[compound],
        "code": res["Abbreviation"], "team": res["TeamName"],
        "teamColor": team_color(res), "teamColor2": lighten(team_color(res), 0.45),
        "driver": ref["driver"], "lap": ref["lap"], "base": ref["duration"],
        "laps": rounded(ref["duration"] + wear, 4),
        "lapOptions": options, "defaultLaps": min(25, options[-1]), "gapMax": GAP_MAX,
        "track": {"t": rounded(np.r_[pts.t / ref["duration"], 1], 5),
                  "x": rounded(np.r_[xy[:, 0], xy[0, 0]], 1), "y": rounded(np.r_[xy[:, 1], xy[0, 1]], 1),
                  "speed": rounded(np.r_[speed, speed[0]], 1)},
    }


def tire_tab():
    st.write("How much slower does a lap get as the tires wear? Lap time against tire age from OpenF1 lap data "
             "for six 2025 races, with the fuel effect removed.")
    c1, c2 = st.columns(2)
    race = c1.selectbox("Race", list(TRACKS), format_func=TRACKS.get)
    curves = race_curves(race)
    names = list(curves)
    compound = c2.selectbox("Compound", names, index=names.index("Medium") if "Medium" in names else 0)

    points, curve = curves[compound]
    color = alt.Color("compound:N", scale=alt.Scale(domain=list(COMPOUND_COLORS),
                                                    range=list(COMPOUND_COLORS.values())), legend=None)
    x = alt.X("tyre_age:Q", title="Tire age (laps)")
    # same y range for every race so a flat Monza and a steep Bahrain look different
    y = alt.Y("time_s:Q", title="Lap time vs average (s)", scale=alt.Scale(domain=[-3, 3]))
    dots = alt.Chart(points.assign(compound=compound)).mark_circle(size=20, opacity=0.5, clip=True).encode(x, y, color)
    line = alt.Chart(curve.assign(compound=compound)).mark_line(strokeWidth=4, clip=True).encode(x, y, color)
    st.subheader(f"{compound} tires at {TRACKS[race]}")
    st.altair_chart(dots + line, width="stretch")

    split = load_split()
    tire, fuel = split.loc[race, "tire s/lap"], split.loc[race, "fuel s/lap"]
    st.write(f"Across all compounds at {TRACKS[race]}, a lap gets about {tire:.3f} s slower per lap of tire age "
             f"once fuel burn (about {-fuel:.3f} s faster per lap) is removed.")

    st.subheader("Speed around the lap, fresh vs worn tires")
    speed = paired_speed(race, compound)
    if speed is None:
        st.write(f"Fewer than {MIN_PAIRS} stints on {compound} tires here have both a fresh lap and a worn lap.")
    else:
        st.write(f"Each of the {speed['n']} {compound} stints gives two laps on the same set: its first clean lap "
                 f"while the tires were at most {corner_speed.FRESH_MAX_AGE} laps old, and its last clean lap at least "
                 f"{corner_speed.MIN_SPAN} laps later. The lines are the mean speed of those laps (OpenF1 car data).")
        components.html(page(CORNERS_HTML, speed), height=460)
        for line in corner_sentences(speed, compound):
            st.write(line)

    st.subheader("Tire wear, driver against driver")
    wear_panel(race)

    st.subheader("Watch the wear on track")
    st.write(f"A {compound} car runs a stint on worn tires against the same car on lap-1 tires, with each lap "
             "slowed by the fitted curve above. Press Play or drag the bar.")
    components.html(page(STINT_HTML, stint_payload(race, compound)), height=910)

    st.subheader("Tire wear by track")
    table = pd.DataFrame({
        "Race": [TRACKS[r] for r in split.index],
        "Tire s/lap": split["tire s/lap"].values,
        "Fuel s/lap": split["fuel s/lap"].values,
        "Baseline MAE (s)": split["baseline MAE"].values,
        "Linear MAE (s)": split["linear MAE"].values,
    })
    bars = alt.Chart(table.assign(selected=table["Race"] == TRACKS[race])).mark_bar().encode(
        alt.X("Tire s/lap:Q", title="Time lost per lap of tire age (s)", axis=alt.Axis(tickCount=6)),
        alt.Y("Race:N", sort="-x", title=None, axis=alt.Axis(labelLimit=0, labelFontSize=13)),
        color=alt.condition("datum.selected", alt.value("#E10600"), alt.value("#C8C8C8")),
    ).properties(height=240)
    st.altair_chart(bars, width="stretch")
    st.dataframe(table, hide_index=True, column_config={
        c: st.column_config.NumberColumn(format="%.3f") for c in table.columns[1:]})
    st.info("Keep in mind: this is one season and six dry races, and lap times also move with traffic and the "
            "track getting faster as rubber goes down. On held-out stints a straight line predicts as well as "
            "any curve at this data size, so there is no evidence that wear speeds up late in a stint. The "
            "numbers differ a lot by track, and one model does not transfer from one track to another.")


def qualifying_tab():
    st.write("Where on the lap does one driver gain time over another in qualifying, and does it come from "
             "straight-line speed or corner speed? Pick two drivers to compare their fastest laps.")
    st.caption("Data: official F1 timing and car telemetry through FastF1, 2025 Italian Grand Prix qualifying at "
               "Monza, one fastest lap for each of the 20 drivers.")

    session = load_session()
    laps = session.laps
    drivers = list(session.results["Abbreviation"])

    c1, c2 = st.columns(2)
    driver1 = c1.selectbox("Driver 1", drivers, index=0)
    driver2 = c2.selectbox("Driver 2", drivers, index=1)
    if driver1 == driver2:
        st.warning("Pick two different drivers.")
        return

    tel1, pos1, info1 = get_fastest(session, laps, driver1)
    tel2, pos2, info2 = get_fastest(session, laps, driver2)

    # teammates share a team color, so driver 2 gets a lighter shade and a dashed chart line
    if info1["team"] == info2["team"]:
        info2["color"] = lighten(info2["color"], 0.45)
        info2["dashed"] = True

    left, right = st.columns(2)
    with left:
        driver_card(driver1, info1)
    with right:
        driver_card(driver2, info2)

    # ---- race view + speed chart, animated in the browser (see race.html) ----
    st.subheader("Race around Monza")
    st.write("Both fastest laps on the real circuit layout, looping. Green stretches are DRS zones (worked out from "
             "where the drivers opened DRS), corners are numbered, and the dots on the speed chart follow the cars. "
             "Hover the chart for both drivers' telemetry at any point, or click it to jump there.")

    project = make_projector(pos1)  # driver 1's racing line draws the track; both cars share it
    track_pts = project(pos1["X"].to_numpy(), pos1["Y"].to_numpy())
    payload = {
        "view": [VIEW_W, VIEW_H],
        "track": [rounded(p, 1) for p in track_pts],
        "drs": drs_zones([tel1, tel2], tel1, pos1, project),
        "corners": corner_payload(load_corners(session), project, tel1["Distance"].max()),
        "drivers": [driver_payload(driver1, tel1, pos1, info1, project),
                    driver_payload(driver2, tel2, pos2, info2, project)],
    }
    components.html(page(RACE_HTML, payload), height=890)
    st.info("Keep in mind: this is one fastest qualifying lap per driver, so a gap can come from setup, fuel load or "
            "a tow, not just the driver. Car data arrives about every 0.2 to 0.3 seconds, so corner minimum speeds "
            "are approximate. The app shows where time was gained, not why.")

    # ---- times ----
    st.subheader("Lap and sector times (s)")
    st.dataframe(pd.DataFrame(
        {d: [i["lap"], i["s1"], i["s2"], i["s3"]] for d, i in [(driver1, info1), (driver2, info2)]},
        index=["Lap", "Sector 1", "Sector 2", "Sector 3"],
    ))


qualifying, tires = st.tabs(["Qualifying lap", "Tire degradation"])
with qualifying:
    qualifying_tab()
with tires:
    tire_tab()
