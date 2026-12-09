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
import views
from views import (VIEW_W, VIEW_H, COMPOUND_COLORS, corner_payload, driver_payload, drs_zones, lighten,
                   make_projector, rounded)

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
        "tab removes that trend so what is left is the effect of the tires.\n"
        "- **Paired stint**: one set of tires seen twice in a race: its first clean lap while at most 5 laps old "
        "(fresh) and its last clean lap at least 10 laps of tire age later (worn).\n"
        "- **Corner window**: the stretch of lap from 2% of the lap before a corner group to 2% after it. The rest "
        "of the lap is straights.\n"
        "- **Clock loss**: worn minus fresh lap time as recorded. It still contains the fuel the worn lap no longer "
        "carries, so it understates the tire loss.\n"
        "- **Fuel-corrected loss**: clock loss plus the race model's fuel term (seconds per lap times the laps "
        "between the two laps).\n"
        "- **95% CI**: the range that holds the middle 95% of 4,000 bootstrap means, resampling whole stints.\n"
        "- **Holm**: a correction for testing many corners at once. A corner passes when its Holm-adjusted p-value "
        "is below 0.05."
    )

ROOT = Path(__file__).parent
RACE_HTML = ROOT / "race.html"                          # animated two-driver lap view + speed chart (HTML/JS)
HOME_HTML = ROOT / "home.html"                          # pole, fresh and worn laps on one track
STINT_HTML = ROOT / "stint.html"                        # modeled stint replay on the race track
CORNERS_HTML = ROOT / "corners.html"                    # mean speed around the lap on fresh vs worn tires
ASSETS_JS = [ROOT / "track_assets.js", ROOT / "speed_chart.js"]  # drawing code shared by every page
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

    st.subheader("Paired corner losses, seconds")
    st.write("Worn minus fresh lap, seconds on the clock per corner window, with the 95% stint-bootstrap CI as the "
             "bar. Colored dots pass Holm.")
    paired_corner_losses(race, compound)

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
    st.subheader("Per-track summary, all race and compound combinations")
    st.dataframe(combo_table(), hide_index=True)
    st.info("Keep in mind: this is one season and six dry races, and lap times also move with traffic and the "
            "track getting faster as rubber goes down. On held-out stints a straight line predicts as well as "
            "any curve at this data size, so there is no evidence that wear speeds up late in a stint. The "
            "numbers differ a lot by track, and one model does not transfer from one track to another.")


def monza_view():
    st.subheader("Monza qualifying, any two drivers")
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


def signed(x, nd=3):
    return f"{x:+.{nd}f}"


def tiles(items):
    """A row of small cards: each item is (title, value, detail, accent color or None)."""
    cards = "".join(
        f'<div style="flex:1 1 130px; max-width:190px; border:1px solid {accent or "#3a3f48"}; border-radius:8px; '
        f'padding:6px 10px;"><div style="font-size:12px; color:#8b919c;">{title}</div>'
        f'<div style="font-size:18px; font-weight:700; color:{accent or "inherit"};">{value}</div>'
        f'<div style="font-size:11px; color:#8b919c;">{detail}</div></div>'
        for title, value, detail, accent in items)
    st.markdown(f'<div style="display:flex; flex-wrap:wrap; gap:8px; margin:4px 0 12px;">{cards}</div>',
                unsafe_allow_html=True)


def lap_line(comp, compound):
    lo, hi = comp["lap_loss_ci"]
    inside = "inside" if views.model_in_ci(comp) else "outside"
    return (f"Whole lap, worn minus fresh: clock {signed(comp['lap_loss_raw'])} s (corner windows "
            f"{signed(comp['corner_sum_raw'])} s, straights {signed(comp['straight_sum_raw'])} s). Fuel-corrected "
            f"{signed(comp['lap_loss'])} s, 95% CI {lo:.3f} to {hi:.3f}. The {compound} model predicts "
            f"{comp['model_pred_compound']:.3f} s over {comp['dage']:.1f} laps of tire age, {inside} the CI. "
            f"{comp['sig_corners_raw']} of {comp['n_corners']} corner windows pass Holm.")


def pole_line(comp, race):
    q, pole = comp["quali"], views.home_data()["poles"][race]
    return (f"Grip ceiling: the pole lap ({pole['code']}, {pole['lap']:.3f} s on new Softs at low fuel) is "
            f"{q['fresh_gap']:.2f} s quicker than the mean fresh race lap and {q['worn_gap']:.2f} s quicker than "
            f"the mean worn lap. Fuel ({q['fuel_fresh']:.2f} s) and tire age ({q['tire_fresh']:.2f} s) explain "
            f"{q['fuel_fresh'] + q['tire_fresh']:.2f} s of the fresh gap. The other {q['rest_fresh']:.2f} s (engine "
            "mode, new Softs, a different mix of drivers) can't be split with this data.")


def home_tab():
    st.subheader("Where on the lap do worn tires cost time?")
    st.write("Tire age lowers corner speed, the lower corner speed costs seconds in each corner, and those seconds "
             "add up to the lap time. The three cars replay the pole lap (the grip ceiling), the mean fresh race "
             "lap and the mean worn race lap at their recorded lap times. Fresh and worn come from paired stints: "
             "the same set of tires seen early and late in its stint.")
    st.caption("Data: OpenF1 laps, stints and car data for six dry 2025 races; pole laps from OpenF1 qualifying. "
               "The fresh and worn cars run on the pole lap's racing line, with each corner window taking exactly "
               "its measured time.")
    pairs = views.combos()
    races = list(dict.fromkeys(r for r, _ in pairs))
    c1, c2 = st.columns(2)
    race = c1.selectbox("Race", races, index=races.index("bahrain"), format_func=TRACKS.get, key="home_race")
    names = [c for r, c in pairs if r == race]
    compound = c2.selectbox("Compound (paired stints)", names, index=names.index("Medium") if "Medium" in names else 0,
                            key="home_compound")
    t1, t2 = st.columns(2)
    show_speed = t1.toggle("Speed chart: pole, fresh, worn", value=True, key="home_speed")
    show_loss = t2.toggle("Tire degradation chart", value=True, key="home_loss")
    comp = views.combo(race, compound)
    height = 600 + 268 * show_speed + 300 * show_loss
    components.html(page(HOME_HTML, views.home_payload(race, compound, show_speed, show_loss)), height=height)

    st.write(lap_line(comp, compound))
    st.markdown("**Seconds lost per corner window, worn minus fresh (clock)**")
    tiles([(c["name"], f"{signed(c['s'])} s",
            f"95% CI {c['lo']:+.2f} to {c['hi']:+.2f} · {'passes Holm' if c['sig'] else 'not significant'}",
            COMPOUND_COLORS[compound] if c["sig"] and c["s"] > 0 else None) for c in views.corner_tiles(comp)])
    st.caption("Timestamp method: each window's time comes from each lap's own timestamps, so the windows add up "
               "exactly to the lap difference. Window: 2% of the lap either side of each corner group. 95% CI from "
               "4,000 bootstrap resamples of whole stints; p-values Holm-adjusted across corners.")
    if show_loss:
        tire_curve_chart(race, compound, comp)
    st.write(pole_line(comp, race))
    st.caption("Definitions. Clock loss: worn minus fresh lap time as recorded, so it still contains the fuel the worn "
               "lap no longer carries. Fuel-corrected loss: clock loss plus the race model's fuel term (lap-number "
               "coefficient times laps between the two laps). The pole lap is one driver on new Softs at low fuel; it "
               "bounds grip, it is not a like-for-like comparison.")


def tire_curve_chart(race, compound, comp):
    """The fitted tire curve with the fresh and worn laps' mean tire ages marked."""
    points, curve = race_curves(race)[compound]
    color = COMPOUND_COLORS[compound]
    x = alt.X("tyre_age:Q", title="Tire age (laps)")
    y = alt.Y("time_s:Q", title="Lap time vs average, fuel removed (s)", scale=alt.Scale(domain=[-3, 3]))
    dots = alt.Chart(points).mark_circle(size=16, opacity=0.35, clip=True, color=color).encode(x, y)
    line = alt.Chart(curve).mark_line(strokeWidth=4, clip=True, color=color).encode(x, y)
    ages = pd.DataFrame({"tyre_age": [comp["fresh_age"], comp["worn_age"]],
                         "car": ["fresh lap", "worn lap"]})
    ages["time_s"] = np.interp(ages.tyre_age, curve.tyre_age, curve.time_s)
    marks = alt.Chart(ages).mark_point(size=160, filled=True, color="#ffffff", stroke=color, strokeWidth=2).encode(
        x, y, tooltip=["car", alt.Tooltip("tyre_age:Q", format=".1f")])
    labels = alt.Chart(ages).mark_text(dy=-14, color="#d0d4da").encode(x, y, text="car")
    st.markdown(f"**Tire curve, {compound} at {TRACKS[race]}, with the two cars' tire ages**")
    st.altair_chart((dots + line + marks + labels).properties(height=260), width="stretch")


DUEL_RULES = ("Chosen by rule from 1,029 same-race driver pairs across the six races (939 eligible). Speed: both "
              "drivers' laps from the latest qualifying segment they both set a time in. Wear: per stint, the OLS "
              "slope of fuel-corrected lap time on tire age; a driver's wear is the inverse-variance mean of stints "
              "with 8 or more clean laps. Driver A is the faster qualifier.")
DUEL_SELECTION = ("Eligible: qualifying gap 0.02 to 1.0 s in the common segment, each driver has at least one stint of "
                  "8 or more clean laps, and neither lap has a car-data gap of 2 s or more (this removed 4 Zandvoort "
                  "Q3 laps). Contrast = percentile of |z| for the wear difference + percentile of the qualifying gap. "
                  "Quotas were filled first, best |z| first: 2 teammate pairs where the faster qualifier wore faster, "
                  "2 teammate pairs where the faster qualifier also wore slower, 2 reversals where the faster "
                  "qualifier wore faster (|z| at least 2.0) and finished behind, 1 pair under 0.10 s apart in "
                  "qualifying. Then every race at least once, at most 2 per race and 2 per driver, the rest by "
                  "contrast. Teammates share a car, so their gap isolates the driver.")


def finish(pos):
    return "DNF" if pos is None else f"P{int(pos)}"


def duel_tags(d):
    return (["teammates"] if d["teammates"] else []) + (["reversal"] if d["reversal"] else []) + \
        (["result flipped"] if d["flip"] else []) + (["near-equal pace"] if d["q_gap"] < 0.1 else [])


def duel_sentence(d):
    a, b = d["drivers"]
    wa, wb = d["wear"][0]["wear"], d["wear"][1]["wear"]
    return (f"Qualifying ({d['segment']}, the latest segment both set a time in): {a['code']} was {d['q_gap']:.3f} s "
            f"faster than {b['code']}; {b['code']} minus {a['code']} is {signed(d['corner_sum'])} s in the corner "
            f"windows and {signed(d['straight_sum'])} s on the straights. Race wear (fuel-corrected OLS slope, "
            f"inverse-variance mean of stints with 8 or more laps): {a['code']} {wa:.3f} s/lap, {b['code']} "
            f"{wb:.3f} s/lap, difference {signed(wa - wb)} s/lap (z = {d['z_wear']:+.1f}); {d['track']} race model "
            f"{d['model_tire_s_per_lap']:.3f} s/lap. Race result: {a['code']} {finish(d['finish'][0])}, {b['code']} "
            f"{finish(d['finish'][1])}.")


def duel_wear_chart(d):
    a, b = d["drivers"]
    colors = [a["color"], lighten(b["color"], 0.45) if d["teammates"] else b["color"]]
    rows, lines = [], []
    for k, (dr, w) in enumerate(zip((a, b), d["wear"])):
        for s in w["stints"]:
            key = f"{dr['code']} stint {s['stint']}"
            rows += [{"who": dr["code"], "stint": key, "tyre_age": x, "time": y, "lap": n, "small": s["small"]}
                     for x, y, n in zip(s["age"], s["time"], s["lap"])]
            mean_age, mean_t = np.mean(s["age"]), np.mean(s["time"])
            for kind, slope in (("stint fit", s["slope"]), ("race model", d["model_tire_s_per_lap"])):
                lines += [{"who": dr["code"], "stint": key, "kind": kind, "small": s["small"], "tyre_age": x,
                           "time": mean_t + slope * (x - mean_age)} for x in (min(s["age"]), max(s["age"]))]
    codes = [a["code"], b["code"]]
    color = alt.Color("who:N", title=None, scale=alt.Scale(domain=codes, range=colors))
    x = alt.X("tyre_age:Q", title="Tire age (laps)")
    y = alt.Y("time:Q", title="Lap time, fuel effect removed (s)", scale=alt.Scale(zero=False))
    opacity = alt.condition("datum.small", alt.value(0.3), alt.value(0.9))
    dots = alt.Chart(pd.DataFrame(rows)).mark_circle(size=28).encode(
        x, y, color, opacity=opacity, tooltip=["who", "stint", "lap", "tyre_age", alt.Tooltip("time:Q", format=".3f")])
    fit = pd.DataFrame(lines)
    own = alt.Chart(fit[fit.kind == "stint fit"]).mark_line(strokeWidth=2.4).encode(
        x, y, color, alt.Detail("stint:N"),
        alt.StrokeDash("who:N", legend=None, scale=alt.Scale(domain=codes, range=[[1, 0], [6, 4]])), opacity=opacity)
    model = alt.Chart(fit[fit.kind == "race model"]).mark_line(strokeWidth=1.4, strokeDash=[2, 3],
                                                                color="#9aa0aa").encode(x, y, alt.Detail("stint:N"))
    st.altair_chart((dots + own + model).properties(height=300), width="stretch")
    table = pd.DataFrame([{"Driver": dr["code"], "Stint": s["stint"], "Tire": s["compound"].title(),
                           "Laps": f"{s['lap'][0]} to {s['lap'][-1]}", "n": s["n"], "s/lap": round(s["slope"], 3),
                           "95% CI": f"{s['lo']:+.3f} to {s['hi']:+.3f}",
                           "Flag": "under 8 laps, not in the driver mean" if s["small"] else ""}
                          for dr, w in zip((a, b), d["wear"]) for s in w["stints"]])
    st.dataframe(table, hide_index=True)
    st.caption(f"Each line is one stint's OLS fit, solid for {a['code']} and dashed for {b['code']}; faded stints have "
               f"under 8 laps. Gray dotted: the {d['track']} race model's {d['model_tire_s_per_lap']:.3f} s/lap drawn "
               f"through each stint. Fuel effect removed at {-d['fuel_s_per_lap']:.3f} s per lap.")


def duel_table(ds):
    return pd.DataFrame([{
        "Duel (A vs B)": f"{d['track']}: {d['drivers'][0]['code']} vs {d['drivers'][1]['code']}",
        "Segment": d["segment"], "Quali gap s": d["q_gap"],
        "A wear s/lap": round(d["wear"][0]["wear"], 3), "B wear s/lap": round(d["wear"][1]["wear"], 3),
        "A minus B": round(d["wear_diff"], 3), "z": round(d["z_wear"], 1),
        "Quali pos": f"P{d['grid'][0]} / P{d['grid'][1]}",
        "Finish": f"{finish(d['finish'][0])} / {finish(d['finish'][1])}",
        "Contrast": round(d["contrast"], 2), "Reason": d["why"]} for d in ds])


def duels_tab():
    st.subheader("Ten duels: qualifying speed against race tire wear")
    st.write(DUEL_RULES)
    ds = views.duels()
    label = {i: f"{d['track']}: {d['drivers'][0]['code']} vs {d['drivers'][1]['code']} "
                f"({d['segment']}, {d['q_gap']:.3f} s)" + "".join(" · " + tag for tag in duel_tags(d))
             for i, d in enumerate(ds)}
    i = st.selectbox("Duel", list(label), format_func=label.get, key="duel")
    d = ds[i]
    a, b = d["drivers"]
    st.write(duel_sentence(d))
    st.caption(f"Picked for: {d['why']}." + (f" {d['note']}" if d["note"] else ""))
    payload = views.duel_payload(d)
    components.html(page(RACE_HTML, payload), height=890)

    st.markdown(f"**Time difference per corner window, {b['code']} minus {a['code']} (s)**")
    color_a, color_b = [dr["color"] for dr in payload["drivers"]]
    tiles([(c["name"], f"{signed(c['diff'])} s", f"{a['code'] if c['diff'] > 0 else b['code']} faster",
            color_a if c["diff"] > 0 else color_b)
           for c in d["corner_deltas"] if c["kind"] == "corner"])
    sectors = ", ".join(f"S{k} {signed(g)} s" for k, g in enumerate(d["sector_gaps"], start=1))
    st.write(f"Clock time through each corner window (2% of the lap either side) on each driver's own timestamps. "
             f"Corner windows {signed(d['corner_sum'])} s and straights {signed(d['straight_sum'])} s make up the "
             f"official lap gap of {d['q_gap']:.3f} s (within rounding). Official sectors, {b['code']} minus {a['code']}: "
             f"{sectors}. Positive means {a['code']} was faster.")

    st.markdown("**Race tire wear per stint, fuel removed**")
    duel_wear_chart(d)
    wa, wb = d["wear"][0], d["wear"][1]
    st.write(f"Driver wear: {a['code']} {wa['wear']:.3f} s/lap (SE {wa['se']:.3f}), {b['code']} {wb['wear']:.3f} "
             f"s/lap (SE {wb['se']:.3f}), difference {signed(d['wear_diff'])} s/lap, z = {d['z_wear']:+.1f}.")

    st.subheader("How the ten were chosen")
    st.write(DUEL_SELECTION)
    st.dataframe(duel_table(ds), hide_index=True)

    monza_view()


def combo_table():
    rows = []
    for v in views.home_data()["combos"].values():
        lo, hi = v["lap_loss_ci"]
        rows.append({"Race": views.TRACK_NAMES[v["race"]], "Compound": v["compound"].title(), "Pairs": v["n_pairs"],
                     "Tire age gap (laps)": v["dage"], "Clock loss s": v["lap_loss_raw"],
                     "Fuel-corrected s": v["lap_loss"], "95% CI": f"{lo:.2f} to {hi:.2f}",
                     "Model s": v["model_pred_compound"],
                     "Model vs CI": "inside" if views.model_in_ci(v) else "outside",
                     "Corners, Holm": f"{v['sig_corners_raw']} of {v['n_corners']}"})
    return pd.DataFrame(rows)


def paired_corner_losses(race, compound):
    key = f"{race}_{compound.lower()}"
    if key not in views.home_data()["combos"]:
        st.write(f"Fewer than {MIN_PAIRS} paired stints on {compound} tires here.")
        return
    comp = views.combo(race, compound)
    df = pd.DataFrame(views.corner_tiles(comp)).assign(holm=lambda t: np.where(t.sig, "passes Holm", "not significant"))
    y = alt.Y("name:N", sort=None, title=None, axis=alt.Axis(labelOverlap=False, labelFontSize=12))
    bars = alt.Chart(df).mark_rule(strokeWidth=3, color="#9aa0aa").encode(alt.X("lo:Q", title="Worn minus fresh, clock seconds"), alt.X2("hi:Q"), y)
    dots = alt.Chart(df).mark_point(filled=True, size=70).encode(
        alt.X("s:Q"), y, alt.Color("holm:N", title=None, scale=alt.Scale(domain=["passes Holm", "not significant"],
                                                                           range=[COMPOUND_COLORS[compound], "#8c8c8c"])),
        tooltip=["name", alt.Tooltip("s:Q", format="+.3f"), alt.Tooltip("lo:Q", format="+.3f"),
                 alt.Tooltip("hi:Q", format="+.3f"), "holm"])
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#666").encode(x="x:Q")
    st.altair_chart((zero + bars + dots).properties(height=30 * len(df) + 50), width="stretch")
    st.write(lap_line(comp, compound))


def data_tab():
    st.subheader("Data and preparation")
    st.markdown("**Sources**")
    st.write("OpenF1 (no login) for six dry 2025 races: laps, stints, pit stops, car data (speed, throttle, about 3.7 "
             "samples a second) and positions. Pole laps come from OpenF1 qualifying sessions, and the session "
             "result names the pole lap. Corner positions come from the MultiViewer circuit API. The Monza "
             "any-two-drivers view reads the FastF1 cache saved in the repo.")
    st.markdown("**One observation**")
    st.write("For the tire model, one row is one lap by one driver. For the corner view, one row is one stint: its "
             "first clean lap while the tires are at most 5 laps old, and its last clean lap at least 10 laps of tire "
             "age later.")
    rows = []
    for race in race_data.RACES:
        laps, stints, pits = race_data.load_raw(race)
        df = race_data.clean(race)
        rows.append({"Race": views.TRACK_NAMES[race], "Raw laps": len(laps), "Stints": len(stints),
                     "Pit stops": len(pits), "Clean laps": int(race_data.kept(df).sum()),
                     "Slow laps dropped": int((df.drop_reason == "slow").sum()),
                     "Paired stints": len(corner_speed.load(race, "pairs"))})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.markdown("**Cleaning**")
    st.write("A lap is dropped for the first rule it breaks: no stint, lap 1, pit out, pit in, no time, or more than "
             "3% slower than the driver's median. Most of Zandvoort's 218 slow laps sit under its three safety cars "
             "and one virtual safety car, which race control confirms. Silverstone was dropped because it was wet, "
             "and Spielberg replaced it.")
    st.markdown("**Speed traces**")
    st.write("Lap distance comes from integrating speed over time between the timing lines, so every lap runs from "
             "0 to 100%. It agrees with the GPS positions within 0.5%. A lap is dropped if its length is more than "
             "3% off the median or its data has a 2 s gap. That removed 2 laps. The pole lap sits on the same axis: "
             "its slowest points match the race laps within 0.1% of the lap on average.")
    st.markdown("**Missing values**")
    st.write("DistanceToDriverAhead is empty for 1,198 rows of the Monza qualifying data. They are all SAI and ANT, "
             "on whole laps, and the column is not used.")


def analysis_tab():
    st.subheader("Analysis and modeling")
    st.write("Lap time relative to the driver's average is modeled from compound, tire age and lap number. Lap number "
             "stands in for fuel burn. Splits hold out whole stints and never single laps. The polynomial degree and "
             "RBF size are chosen on a validation set, and the test set is used once (seed 735).")
    split = pd.read_csv(ROOT / "results" / "stint_split.csv")
    st.markdown("**Held-out stint MAE (s)**")
    st.dataframe(pd.DataFrame({
        "Race": split.race.map(views.TRACK_NAMES), "Baseline": split["baseline MAE"].round(3),
        "Linear": split["linear MAE"].round(3),
        "Poly (degree)": [f"{m:.3f} ({d})" for m, d in zip(split["poly MAE"], split["poly degree"])],
        "RBF (M)": [f"{m:.3f} ({k})" for m, k in zip(split["RBF MAE"], split["RBF M"])],
        "Tire s/lap": split["tire s/lap"].round(3), "Fuel s/lap": split["fuel s/lap"].round(3)}), hide_index=True)
    st.write("Linear beats the compound-average baseline at every track. Polynomial and RBF gaps to linear are within "
             "seed noise over 20 seeds, where linear MAE alone varies by 0.023 to 0.059 s. So there is no evidence "
             "that wear speeds up late in a stint. Dropping lap number shrinks Bahrain's tire slope from 0.105 to "
             "0.001 s/lap, so the fuel term is essential.")
    loro = pd.read_csv(ROOT / "results" / "leave_one_race_out.csv")
    st.markdown("**Leave one race out (s)**")
    st.dataframe(pd.DataFrame({"Held-out race": loro.race.map(views.TRACK_NAMES), "Test laps": loro["test laps"],
                               "Baseline MAE": loro["baseline MAE"].round(3), "Linear MAE": loro["linear MAE"].round(3),
                               "Poly MAE (degree 4)": loro["poly MAE"].round(3)}), hide_index=True)
    st.write(f"Linear MAE on a race the model never saw is {loro['linear MAE'].min():.2f} to "
             f"{loro['linear MAE'].max():.2f} s, against {split['linear MAE'].min():.2f} to "
             f"{split['linear MAE'].max():.2f} s within a race. Tracks differ in slope, so the Home tab uses "
             "per-race fits.")
    bah = views.combo("bahrain", "Medium")
    dsv = sum(s["dsv_raw"] for s in bah["segments"])
    st.markdown("**Corner losses, Bahrain Medium**")
    st.write(f"Per pair, the clock time through each corner window (2% of the lap either side) on the worn lap minus "
             f"the fresh lap. The window times add up to the official lap difference of {bah['lap_loss_raw']:.2f} s. "
             f"Integrating distance over speed instead gives {dsv:.2f} s, because sampling at 3.7 Hz misjudges time "
             "in slow corners. 95% intervals come from resampling stints 4,000 times, and p-values are "
             "Holm-corrected across corners.")


def failure_cases():
    out = []
    for v in views.home_data()["combos"].values():
        if not views.model_in_ci(v):
            lo, hi = v["lap_loss_ci"]
            out.append(f"{views.TRACK_NAMES[v['race']]} {v['compound'].title()}: model {v['model_pred_compound']:.2f} s "
                       f"over {v['dage']:.1f} laps of tire age, paired laps {signed(v['lap_loss'], 2)} s (95% CI "
                       f"{lo:.2f} to {hi:.2f}), n = {v['n_pairs']} pairs.")
    return out


def limitations_tab():
    st.subheader("Limitations")
    cases = failure_cases()
    st.markdown("**Failure cases: the model falls outside the paired CI**")
    st.write(f"In {len(cases)} of {len(views.combos())} race and compound combinations the compound model's predicted "
             "loss (slope times the tire-age gap) lies outside the 95% CI of the fuel-corrected paired loss.")
    for line in cases:
        st.write(line)
    st.markdown("**Fuel and tires move together**")
    st.write("Tire age and lap number are correlated 0.72 to 0.80 at Bahrain. The worn lap of a pair comes 14 to 29 "
             "laps later, worth 1.0 to 1.7 s of fuel. Per-corner seconds are on the clock, so they understate the "
             "tire loss. Fuel is added back once for the whole lap, because spreading it by time share puts it in "
             "the wrong place.")
    st.markdown("**The pole lap is not a like-for-like ceiling**")
    q = views.combo("bahrain", "Medium")["quali"]
    st.write(f"It is one driver on new Softs with little fuel and a qualifying engine mode. The race lines average "
             f"many drivers on Mediums. Fuel and tire age explain only {q['fuel_fresh'] + q['tire_fresh']:.1f} of the "
             f"{q['fresh_gap']:.1f} s gap at Bahrain. The rest can't be split with this data.")
    st.markdown("**Small samples**")
    st.write("One season, six dry races, 7 to 25 paired stints per race and compound. Zandvoort's Medium paired laps "
             "show no tire loss, against 0.50 s from the model, likely because of its safety cars.")
    st.markdown("**Sampling and windows**")
    st.write("Car data arrives about every 0.27 s, so a corner minimum speed can miss the true minimum. The corner "
             "window is 2% of the lap either side of each corner. At 1% or 3%, corners carry 0.89 or 1.12 of "
             "Bahrain's 1.11 s.")
    st.markdown("**What drivers choose**")
    st.write("Worn laps reach full throttle 12 to 17 m later after five slow Bahrain corners. That can be lost grip or a "
             "driver saving the tires, and the data can't tell them apart. Traffic and a tow also move single laps.")
    st.markdown("**Models don't transfer**")
    st.write("A straight line predicts as well as any curve at this data size. A model trained on five tracks does "
             "worse on the sixth: 0.44 to 0.64 s, against 0.33 to 0.45 s within a race.")


TABS = {"Home": home_tab, "Duels": duels_tab, "Tire analysis": tire_tab, "Data & preparation": data_tab,
        "Analysis & modeling": analysis_tab, "Limitations": limitations_tab}
for tab, render in zip(st.tabs(list(TABS)), TABS.values()):
    with tab:
        render()
