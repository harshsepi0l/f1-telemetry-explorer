import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import altair as alt

import corner_speed
import degradation
import race_data
import views
from views import lighten

st.set_page_config(page_title="F1 Telemetry Explorer", layout="wide")
# Streamlit leaves about 160 px of blank space under every tab by default
st.markdown("<style>[data-testid=stMainBlockContainer] { padding-bottom: 2rem; padding-left: 3rem; padding-right: 3rem; }</style>", unsafe_allow_html=True)
st.title("F1 Telemetry Explorer")
with st.expander("New to F1 data? Key terms"):
    st.markdown(
        "- **Lap %**: how far round the lap the car is, 0 at the start line to 100 back at the line. "
        "Laps are lined up on this, so corners match.\n"
        "- **Sector**: one of three timed parts of a lap.\n"
        "- **DRS**: a rear wing flap that opens on marked straights to add top speed. Green map stretches are DRS zones.\n"
        "- **Compound**: the tire type (Soft, Medium or Hard). Every fastest qualifying lap here was on Softs, "
        "so tires don't explain those gaps.\n"
        "- **Corner minimum speed**: the slowest point through a corner. Higher means more speed carried through it.\n"
        "- **Tire age**: laps a set of tires has done, including any from earlier in the weekend.\n"
        "- **Stint**: laps on one set of tires, between pit stops.\n"
        "- **Fuel correction**: cars get lighter as they burn fuel, so laps speed up through a race. "
        "The tire model removes that trend.\n"
        "- **Paired stint**: one set of tires used twice. A clean lap 5 laps old or less (fresh), and one at least "
        "10 laps older (worn).\n"
        "- **Corner window**: 2% of the lap before a corner group to 2% after it. The rest is straights.\n"
        "- **Clock loss**: worn minus fresh lap time. It still includes fuel the worn lap no longer carries, so it "
        "understates the tire loss.\n"
        "- **Fuel-corrected loss**: clock loss plus the race model's fuel term.\n"
        "- **95% CI**: the middle 95% of 4,000 bootstrap means, resampling whole stints.\n"
        "- **Holm**: a correction for testing many corners. A corner passes if its adjusted p-value is below 0.05."
    )

ROOT = Path(__file__).parent
RACE_HTML = ROOT / "race.html"                          # animated two-driver lap view + speed chart (HTML/JS)
ASSETS_JS = [ROOT / "track_assets.js", ROOT / "speed_chart.js"]  # drawing code shared by every page


def page(html, payload):
    # fill a page template with the shared drawing code and its data
    assets = "\n".join(js.read_text() for js in ASSETS_JS)
    return html.read_text().replace("__ASSETS__", assets).replace("__DATA__", json.dumps(payload))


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


DUEL_RULES = ("Chosen by rule from 1,029 same-race driver pairs across six races (939 eligible). Speed: both "
              "drivers' laps from the latest qualifying segment they both timed. Wear: per stint, the slope of "
              "fuel-corrected lap time against tire age, averaged over each driver's stints with 8 or more clean "
              "laps. Driver A is the faster qualifier.")
DUEL_SELECTION = ("Eligible: qualifying gap of 0.02 to 1.0 s, 8 or more clean laps in a stint for each driver, and no "
                  "car-data gap of 2 s or more. Contrast = percentile of |z| + percentile of the qualifying gap. Quotas "
                  "first, best |z| first: 2 teammate pairs where the faster qualifier wore faster, 2 where it wore slower, "
                  "2 reversals (|z| at least 2.0) where it wore faster but finished behind, and 1 pair under 0.10 s apart. "
                  "Then every race at least once, at most 2 per race and per driver, and the rest by contrast. Teammates "
                  "share a car, so their gap isolates the driver.")


STATE_RULES = ("Qualifying shows each driver's grid-setting lap. Early, Mid and Late open a stint replay: both drivers "
               "run every clean lap of their shared same-compound stints at the same tire ages, back to back at official "
               "lap times. Each car follows that driver's nearest recorded lap, scaled to the official time. Ages where "
               "either lap is a pit or slow lap (over 3% off the median) are skipped and listed under the track. Early is "
               "the lowest shared age with usable car data, Late the highest, and Mid the closest to halfway.")


def finish(pos):
    return "DNF" if pos is None else f"P{int(pos)}"


def duel_tags(d):
    return (["teammates"] if d["teammates"] else []) + (["reversal"] if d["reversal"] else []) + \
        (["result flipped"] if d["flip"] else []) + (["near-equal pace"] if d["q_gap"] < 0.1 else [])


def duel_pair(d):
    return f"{d['track']}: {d['drivers'][0]['code']} vs {d['drivers'][1]['code']}"


def duel_label(d):
    return (f"{duel_pair(d)} ({d['segment']}, {d['q_gap']:.3f} s)"
            + "".join(" · " + tag for tag in duel_tags(d)))


def pick_duel(key, label=duel_label):
    ds = views.duels()
    default = [d["id"] for d in ds].index(DEFAULT_DUEL)
    i = st.selectbox("Duel", range(len(ds)), index=default, format_func=lambda k: label(ds[k]), key=key)
    return ds[i]


def duel_wear_chart(d):
    """Each driver's fuel-corrected race laps against tire age with one OLS line per stint. The two stints the Duels
    replay uses are drawn in full color, the others faded."""
    a, b = d["drivers"]
    colors = [a["color"], lighten(b["color"], 0.45) if d["teammates"] else b["color"]]
    state_laps = d["states"]["early"]["drivers"]
    rows, lines = [], []
    for dr, w, lap in zip((a, b), d["wear"], state_laps):
        for s in w["stints"]:
            key = f"{dr['code']} stint {s['stint']}"
            used = s["stint"] == lap["stint"]
            rows += [{"who": dr["code"], "stint": key, "tyre_age": x, "time": y, "lap": n, "used": used}
                     for x, y, n in zip(s["age"], s["time"], s["lap"])]
            mean_age, mean_t = np.mean(s["age"]), np.mean(s["time"])
            for kind, slope in (("stint fit", s["slope"]), ("race model", d["model_tire_s_per_lap"])):
                lines += [{"who": dr["code"], "stint": key, "kind": kind, "used": used, "tyre_age": x,
                           "time": mean_t + slope * (x - mean_age)} for x in (min(s["age"]), max(s["age"]))]
    codes = [a["code"], b["code"]]
    color = alt.Color("who:N", title=None, scale=alt.Scale(domain=codes, range=colors))
    x = alt.X("tyre_age:Q", title="Tire age (laps)")
    y = alt.Y("time:Q", title="Lap time, fuel effect removed (s)", scale=alt.Scale(zero=False))
    opacity = alt.condition("datum.used", alt.value(0.9), alt.value(0.25))
    dots = alt.Chart(pd.DataFrame(rows)).mark_circle(size=28).encode(
        x, y, color, opacity=opacity, tooltip=["who", "stint", "lap", "tyre_age", alt.Tooltip("time:Q", format=".3f")])
    fit = pd.DataFrame(lines)
    own = alt.Chart(fit[fit.kind == "stint fit"]).mark_line(strokeWidth=2.4).encode(
        x, y, color, alt.Detail("stint:N"),
        alt.StrokeDash("who:N", legend=None, scale=alt.Scale(domain=codes, range=[[1, 0], [6, 4]])), opacity=opacity)
    model = alt.Chart(fit[fit.kind == "race model"]).mark_line(strokeWidth=1.4, strokeDash=[2, 3],
                                                                color="#9aa0aa").encode(x, y, alt.Detail("stint:N"))
    st.altair_chart((dots + own + model).properties(height=320), width="stretch")
    compound = d["states"]["early"]["compound"].title()
    st.caption(f"Each line is one stint's fit: solid for {a['code']}, dashed for {b['code']}. Full color marks the "
               f"{compound} stints the replay uses ({a['code']} stint {state_laps[0]['stint']}, {b['code']} "
               f"stint {state_laps[1]['stint']}). Faded lines are other stints. Gray dotted: the {d['track']} race "
               f"model's {d['model_tire_s_per_lap']:.3f} s/lap. Fuel effect removed at "
               f"{-d['fuel_s_per_lap']:.3f} s per lap.")
    wa, wb = d["wear"][0], d["wear"][1]
    st.write(f"Driver wear: {a['code']} {wa['wear']:.3f} s/lap (SE {wa['se']:.3f}), {b['code']} {wb['wear']:.3f} "
             f"s/lap (SE {wb['se']:.3f}), difference {signed(d['wear_diff'])} s/lap, z = {d['z_wear']:+.1f}.")
    table = pd.DataFrame([{"Driver": dr["code"], "Stint": s["stint"], "Tire": s["compound"].title(),
                           "Laps": f"{s['lap'][0]} to {s['lap'][-1]}", "n": s["n"], "s/lap": round(s["slope"], 3),
                           "95% CI": f"{s['lo']:+.3f} to {s['hi']:+.3f}",
                           "Flag": "under 8 laps, left out of the driver mean" if s["small"] else ""}
                          for dr, w in zip((a, b), d["wear"]) for s in w["stints"]])
    st.dataframe(table, hide_index=True)


DEFAULT_DUEL = "barcelona-ver-hul"


def top_corners(deltas, n=2):
    big = sorted((c for c in deltas if c["kind"] == "corner"), key=lambda c: -abs(c["diff"]))[:n]
    return " and ".join(f"{c['name']} {signed(c['diff'])} s" for c in big)


def quali_sentence(d):
    """The evaluator line for Qualifying: both lap times, the gap, and where it was made."""
    s = views.duel_state(d, "quali")
    a, b = s["drivers"]
    gap = s["gap"]
    faster = a["code"] if gap > 0 else b["code"]
    return (f"Qualifying ({d['segment']}): {a['code']} {a['lap_time']:.3f} s, {b['code']} {b['lap_time']:.3f} s, so "
            f"{faster} was {abs(gap):.3f} s faster. The corner windows ({signed(s['corner_sum'])} s) and straights "
            f"({signed(s['straight_sum'])} s) add up to that gap. Biggest corner differences, {b['code']} "
            f"minus {a['code']}: {top_corners(s['corner_deltas'])}.")


def replay_sentence(d):
    """The evaluator line for the stint replay: clock gap over the shared laps and the gap with fuel removed."""
    a, b = d["drivers"]
    steps = d["replay"]["steps"]
    clock = [sum(s["time"][i] for s in steps) for i in (0, 1)]
    corr = sum(s["corr"][1] - s["corr"][0] for s in steps)
    laps = [f"race laps {steps[0]['lap'][i]} to {steps[-1]['lap'][i]}" for i in (0, 1)]
    ahead = a["code"] if clock[1] > clock[0] else b["code"]
    return ("The two cars were never on track together. Each replays its own stint, lined up by tire age. "
            f"Over the {len(steps)} shared laps, {a['code']} took {clock[0]:.3f} s and {b['code']} {clock[1]:.3f} s, so "
            f"{ahead} finishes the stint {abs(clock[1] - clock[0]):.3f} s ahead on the clock. {a['code']} ran these "
            f"tire ages on {laps[0]} and {b['code']} on {laps[1]}, so the clock gap includes fuel. With "
            f"fuel removed, {a['code'] if corr > 0 else b['code']} is {abs(corr):.3f} s faster over the stint.")


def duels_tab():
    d = pick_duel("duel", label=duel_pair)
    state = st.segmented_control("Replay mode", list(views.DUEL_STATES), default="quali", required=True,
                                 format_func=views.DUEL_STATES.__getitem__, key="duel_state",
                                 label_visibility="collapsed")
    payload = views.duel_payload(d, state)
    payload["displayTitle"] = f"Qualifying · {d['segment']}" if state == "quali" else "Stint replay"
    # A narrow frame stacks the charts below the map and scrolls inside.
    components.html(page(RACE_HTML, payload), height=676 if state == "quali" else 788, scrolling=True)

    with st.expander("Replay details"):
        if state == "quali":
            st.write(quali_sentence(d))
            st.caption("Click the speed chart to jump to that point of the lap. Green on the map marks DRS zones.")
        else:
            stint = payload["stint"]
            st.write(replay_sentence(d))
            st.caption("Each replay lap uses its official time and follows a recorded lap from that driver. "
                       "Green DRS means open. A green outline means the car is in a zone with the flap closed.")
            st.markdown("**Tire fade.** The map shows time lost since the first measured lap on the same tires. "
                        "The bars show corner losses. Stripes mark pit laps. S, M and H mark tire changes.")
            st.markdown("**Charts.** Click a chart to jump in the replay. The tire wear chart shows fuel-corrected "
                        "lap time by tire age. Solid lines show each driver's fit. The gray dotted line shows the "
                        f"race model ({stint['model']:.3f} s per lap).")
            if stint["skipped"]:
                skipped = ", ".join(f"age {s['age']} ({s['text']})" for s in stint["skipped"])
                st.caption(f"Skipped tire ages: {skipped}.")
        st.caption("Duel selection is in Data & preparation. Tire wear and qualifying analysis are in Analysis & modeling.")


def data_tab():
    st.subheader("Data and preparation")
    st.markdown("**Sources**")
    st.write("OpenF1 (no login) for six dry 2025 races: laps, stints, pit stops, car data (speed, throttle, about 3.7 "
             "samples a second) and positions. Pole laps come from OpenF1 qualifying. Corner positions come from the "
             "MultiViewer circuit API.")
    st.markdown("**One observation**")
    st.write("Tire model: one row is one lap by one driver. Paired fresh vs worn: one row is one stint, from its first "
             "clean lap (5 laps old or less) to its last (10 or more laps older). Speed analysis: one row is one "
             "driver's grid-setting qualifying lap.")
    rows, dropped = [], 0
    for race in race_data.RACES:
        dropped += len(corner_speed.pairs(race)) - len(corner_speed.load(race, "pairs"))
        laps, stints, pits = race_data.load_raw(race)
        df = race_data.clean(race)
        rows.append({"Race": views.TRACK_NAMES[race], "Raw laps": len(laps), "Stints": len(stints),
                     "Pit stops": len(pits), "Clean laps": int(race_data.kept(df).sum()),
                     "Slow laps dropped": int((df.drop_reason == "slow").sum()),
                     "Paired stints": len(corner_speed.load(race, "pairs"))})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.markdown("**Cleaning**")
    zandvoort_slow = next(r["Slow laps dropped"] for r in rows if r["Race"] == "Zandvoort")
    st.write("A lap is dropped for the first rule it breaks: no stint, lap 1, pit out or in, no time, or "
             f"3% or more slower than the driver's median. Most of Zandvoort's {zandvoort_slow} slow laps overlap "
             "a safety car or virtual safety car period. Spielberg replaced Silverstone because Silverstone was wet.")
    align = np.mean([c["quali"]["apex_align_mean_pct"] for c in views.paired_data()["combos"].values()])
    st.markdown("**Speed traces**")
    st.write("Lap distance is speed added up over time between the timing lines, so every lap runs from 0 to 100%. "
             "A lap is dropped if its length is more than "
             f"3% off the median or has a 2 s data gap. That removed {dropped} paired stints. The pole lap's slowest "
             f"points match race laps within {align:.1f}% on average.")
    st.markdown("**Missing values**")
    st.write("DistanceToDriverAhead is empty for 1,198 rows of the Monza qualifying data, all SAI and ANT on whole "
             "laps. The column is not used. speed_analysis.ipynb counts them from the FastF1 cache.")
    st.markdown("**Duels: how the ten were chosen**")
    st.write(DUEL_RULES)
    st.write(DUEL_SELECTION)
    st.markdown("\n".join(f"- {duel_label(d)}: picked for {d['why']}." + (f" {d['note']}" if d["note"] else "")
                          for d in views.duels()))
    st.caption("The full table (wear, z, contrast, grid, finish) is in tire_degradation.ipynb.")
    st.markdown("**Duels: the tire-age laps**")
    st.write(STATE_RULES)


CORNER_BLUE, STRAIGHT_ORANGE, INK, GRAY = "#2a6fdb", "#e07b00", "#31333f", "#9aa0a6"
COMPOUND_COLORS = {"SOFT": "#E10600", "MEDIUM": "#F2C200", "HARD": "#8C8C8C"}
SPEED_MEASURES = {"top": "Top speed", "corner": "Mean corner minimum speed"}
SPEED_PARTS = {"corner": "Corner windows", "straight": "Straights"}
SECTIONS = {"speed": "Speed analysis", "tire": "Tire degradation"}


def part_color():
    return alt.Color("part:N", title=None, sort=list(SPEED_PARTS.values()), legend=alt.Legend(orient="top", labelLimit=0),
                     scale=alt.Scale(domain=list(SPEED_PARTS.values()), range=[CORNER_BLUE, STRAIGHT_ORANGE]))


def zero_rule(field):
    return alt.Chart(pd.DataFrame({field: [0]})).mark_rule(color=GRAY).encode(alt.X(f"{field}:Q"))


def forest_chart(t):
    tracks = [f"{r.track} (n = {r.n})" for r in t.itertuples()]
    df = pd.DataFrame([{"track": label, "measure": name, "r": getattr(r, f"r_{k}"), "lo": getattr(r, f"lo_{k}"),
                        "hi": getattr(r, f"hi_{k}")}
                       for label, r in zip(tracks, t.itertuples()) for k, name in SPEED_MEASURES.items()])
    y = alt.Y("track:N", sort=tracks, title=None)
    off = alt.YOffset("measure:N", sort=list(SPEED_MEASURES.values()))
    color = alt.Color("measure:N", title=None, legend=alt.Legend(orient="top", labelLimit=0),
                      scale=alt.Scale(domain=list(SPEED_MEASURES.values()), range=[STRAIGHT_ORANGE, CORNER_BLUE]))
    x = alt.X("r:Q", scale=alt.Scale(domain=[-1, 1]),
              title="Correlation with lap time (below 0: faster laps go with higher speed)")
    base = alt.Chart(df)
    ci = base.mark_rule(strokeWidth=3, opacity=0.5).encode(alt.X("lo:Q"), alt.X2("hi:Q"), y, off, color)
    tip = ["track", "measure", alt.Tooltip("r:Q", format="+.2f"), alt.Tooltip("lo:Q", format="+.2f"),
           alt.Tooltip("hi:Q", format="+.2f")]
    dots = base.mark_circle(size=90, opacity=1).encode(x, y, off, color, tooltip=tip)
    labels = base.mark_text(dy=-9, fontSize=11).encode(x, y, off, text=alt.Text("r:Q", format="+.2f"))
    st.altair_chart((zero_rule("r") + ci + dots + labels).properties(height=420), width="stretch")


def gap_chart(g, pole):
    labels = [f"P{r.pos} {r.code}" for r in g.itertuples()]
    long = pd.DataFrame([{"driver": label, "part": name, "s": getattr(r, f"{k}_gap"), "lap gap": r.lap_gap}
                         for label, r in zip(labels, g.itertuples()) for k, name in SPEED_PARTS.items()])
    y = alt.Y("driver:N", sort=labels, title=None)
    tip = ["driver", "part", alt.Tooltip("s:Q", format="+.3f"), alt.Tooltip("lap gap:Q", format="+.3f")]
    bars = alt.Chart(long).mark_bar().encode(alt.X("s:Q", title=f"Seconds behind {pole}'s pole lap"), y,
                                             part_color(), tooltip=tip)
    laps = pd.DataFrame({"driver": labels, "lap gap": g.lap_gap.to_numpy()})
    gap = alt.Chart(laps).mark_point(shape="diamond", filled=True, color=INK, size=60).encode(
        alt.X("lap gap:Q"), y, tooltip=["driver", alt.Tooltip("lap gap:Q", format="+.3f")])
    st.altair_chart((zero_rule("s") + bars + gap).properties(height=24 * len(g) + 60), width="stretch")


def tracks_chart(t):
    long = pd.DataFrame([{"track": r.track, "part": name, "s": getattr(r, f"grid_{k}")}
                         for r in t.itertuples() for k, name in SPEED_PARTS.items()])
    note = pd.DataFrame({"track": t.track, "end": t[["grid_gap", "grid_corner"]].max(axis=1),
                         "text": [f"corners {r.share:.0%} of grid spread [{r.share_lo:.0%}, {r.share_hi:.0%}], "
                                  f"{r.corner_frac:.0%} of lap time" for r in t.itertuples()]})
    y = alt.Y("track:N", sort=list(t.track), title=None)
    x_max = 2.2 * t[["grid_gap", "grid_corner"]].max(axis=1).max()
    bars = alt.Chart(long).mark_bar().encode(
        alt.X("s:Q", title="Mean gap to pole, P2 to the back (s)",
              scale=alt.Scale(domain=[min(0, long.s.min()), x_max], nice=False)), y,
                                             part_color(), tooltip=["track", "part", alt.Tooltip("s:Q", format=".3f")])
    text = alt.Chart(note).mark_text(align="left", dx=6, fontSize=11).encode(alt.X("end:Q"), y, text="text:N")
    st.altair_chart((zero_rule("s") + bars + text).properties(height=260), width="stretch")


def listed(names):
    names = list(names)
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def count_of(k, n):
    return f"all {n}" if k == n else f"{k} of {n}"


def pick_track(key):
    return st.selectbox("Track", views.SPEED_ORDER, format_func=views.TRACK_NAMES.get, key=key)


def speed_section():
    t = views.speed_tracks()
    laps = views.quali_speed()
    every = pd.read_csv(views.VIEWS_DIR / "quali_speed.csv")
    st.markdown("#### Where is the time gained: straight-line speed or corner speed?")
    st.info("Full analysis, figures and code: speed_analysis.ipynb in the repository "
            "(https://github.com/harshsepi0l/f1-telemetry-explorer).")
    top_zero = int(((t.lo_top < 0) & (t.hi_top > 0)).sum())
    st.write(f"At {count_of(int((t.hi_corner < 0).sum()), len(t))} tracks the drivers who carry more speed through the "
             f"corners set the faster qualifying laps (r from {t.r_corner.max():+.2f} to {t.r_corner.min():+.2f}). Top speed shows no "
             f"consistent link: r runs from {t.r_top.min():+.2f} to {t.r_top.max():+.2f}, and its interval includes "
             f"zero at {top_zero} of {len(t)} tracks. Corners hold {t.share.min():.0%} to {t.share.max():.0%} of the "
             f"grid's lap-time spread but take {t.corner_frac.min():.0%} to {t.corner_frac.max():.0%} of the lap. " + "".join(
                 f"{r.track} is above 100%: there slower drivers were quicker on the straights, so the corners hold "
                 "more than the whole spread. "
                 for r in t[t.share > 1].itertuples()) +
             f"These are associations across "
             f"{t.n.min()} to {t.n.max()} cars per track. Teammates share a car.")
    kept = every.groupby("race").ok.agg(["size", "sum"])
    drops = "; ".join(f"{views.TRACK_NAMES[race]} keeps {k['sum']} of {k['size']} laps" for race, k in kept.iterrows()
                      if k['sum'] < k['size'])
    st.caption("Data: each driver's grid-setting qualifying lap with car data, "
               f"2025 {', '.join(t.track)}. Corner windows are 2% of the lap either side of each corner group, timed on "
               "each lap's own clock, so they plus straights equal lap time. Mean corner minimum is the slowest speed at "
               "each corner not taken flat out, averaged. A lap is dropped if its car data has a 2 s gap or its length "
               f"is more than 3% off the track median: {drops}.")

    st.markdown("**1. Lap time vs top speed and corner speed, per track**")
    forest_chart(t)
    other_way = t[t.lo_top > 0]
    st.caption("Pearson r, 95% interval, one point per usable lap." + "".join(
        f" {r.track}'s top speed runs the other way ({r.r_top:+.2f} [{r.lo_top:+.2f}, {r.hi_top:+.2f}]): cars "
        "with higher top speed set slower laps there." for r in other_way.itertuples()))

    st.markdown("**2. Gap to pole, corners and straights, per driver**")
    race = pick_track("speed_track")
    g = laps[(laps.race == race) & (laps.pos > 1)].sort_values("pos")
    pole = t.set_index("race").loc[race, "pole"]
    gap_chart(g, pole)
    quicker = g[g.straight_gap < 0]
    corner_led = int((g.corner_gap > g.straight_gap).sum())
    st.write((f"{listed(quicker.code)} were faster than {pole} on the straights but lost more in the corners. "
              if len(quicker) else "") +
             f"For {corner_led} of the {len(g)} drivers behind {pole}, corners hold more of the gap than straights.")

    st.markdown("**3. Six tracks side by side**")
    tracks_chart(t)
    flat = t.loc[t.corner_frac.idxmin()]
    st.caption(f"Bars: mean gap to pole from P2 to the back, split into corners and straights. Share of grid spread is "
               f"the part of lap-time variation from corner time, bootstrapped {views.SPEED_BOOT:,} times. It goes "
               f"above the whole spread when straights go the other way. "
               f"{flat.track} has the most straight ({1 - flat.corner_frac:.0%} of the lap) and still makes "
               f"{flat.share:.0%} of its spread in the corners.")

    st.markdown("**4. Where on the lap, any two drivers**")
    cols = st.columns(3)
    with cols[0]:
        race = pick_track("pair_track")
    g = laps[laps.race == race].sort_values("pos")
    codes = list(g.code)
    label = {r.code: f"{r.code} (P{r.pos})" for r in g.itertuples()}
    with cols[1]:
        a = st.selectbox("Driver A", codes, index=0, format_func=label.get, key=f"pair_a_{race}")
    with cols[2]:
        b = st.selectbox("Driver B", codes, index=1, format_func=label.get, key=f"pair_b_{race}")
    if a == b:
        st.info("Pick two different drivers.")
        return
    ra, rb = g.set_index("code").loc[a], g.set_index("code").loc[b]
    color_a, color_b = ra.color, lighten(rb.color, 0.45) if ra.team == rb.team else rb.color
    deltas = views.segment_deltas(race, a, b)
    corner = sum(x["diff"] for x in deltas if x["kind"] == "corner")
    straight = sum(x["diff"] for x in deltas if x["kind"] == "straight")
    st.markdown(f"**Time difference per corner window and straight in lap order, {b} minus {a} (s)**")
    tiles([(x["name"], f"{signed(x['diff'])} s", f"{a if x['diff'] > 0 else b} faster",
            color_a if x["diff"] > 0 else color_b) for x in deltas])
    st.write(f"Corner windows {signed(corner)} s + straights {signed(straight)} s = lap gap "
             f"{signed(rb.lap_time - ra.lap_time)} s ({b} minus {a}; positive means {a} was faster). Biggest corner "
             f"differences: {top_corners(deltas)}.")


@st.cache_data
def tire_curves(race):
    df = race_data.clean(race)
    points, curves = [], []
    for compound in COMPOUND_COLORS:
        result = degradation.tire_curve(df, compound)
        if result is not None:
            points.append(result[0].assign(compound=compound.title()))
            curves.append(result[1].assign(compound=compound.title()))
    return pd.concat(points), pd.concat(curves)


def tire_curve_chart(race):
    points, curves = tire_curves(race)
    names = [c.title() for c in COMPOUND_COLORS]
    color = alt.Color("compound:N", title=None, legend=alt.Legend(orient="top", labelLimit=0),
                      scale=alt.Scale(domain=names, range=list(COMPOUND_COLORS.values())))
    x = alt.X("tyre_age:Q", title="Tire age (laps)")
    y = alt.Y("time_s:Q", title="Lap time vs compound mean, fuel removed (s)", scale=alt.Scale(domain=[-3, 3]))
    dots = alt.Chart(points).mark_circle(size=12, opacity=0.3, clip=True).encode(x, y, color)
    line = alt.Chart(curves).mark_line(strokeWidth=3).encode(x, y, color)
    st.altair_chart((dots + line).properties(height=320), width="stretch")


def per_track_chart(split):
    terms = {"tire s/lap": "Tire (slower per lap of tire age)", "fuel s/lap": "Fuel (faster per lap of race)"}
    long = pd.DataFrame([{"track": views.TRACK_NAMES[r["race"]], "term": name, "s": r[k]}
                         for r in split.to_dict("records") for k, name in terms.items()])
    order = list(split.sort_values("tire s/lap").race.map(views.TRACK_NAMES))
    y = alt.Y("track:N", sort=order, title=None)
    bars = alt.Chart(long).mark_bar().encode(
        alt.X("s:Q", title="Seconds per lap"), y, alt.YOffset("term:N"),
        alt.Color("term:N", title=None, legend=alt.Legend(orient="top", labelLimit=0),
                  scale=alt.Scale(domain=list(terms.values()), range=["#E10600", "#4A7BD0"])),
        tooltip=["track", "term", alt.Tooltip("s:Q", format="+.3f")])
    st.altair_chart((zero_rule("s") + bars).properties(height=300), width="stretch")


def mae_chart(split):
    models = {"baseline MAE": "Baseline", "linear MAE": "Linear", "poly MAE": "Polynomial", "RBF MAE": "RBF"}
    long = pd.DataFrame([{"track": views.TRACK_NAMES[r["race"]], "model": name, "mae": r[k],
                          "scored": r["scored laps"], "held_out": r["held-out laps"]}
                         for r in split.to_dict("records") for k, name in models.items()])
    chart = alt.Chart(long).mark_bar().encode(
        alt.X("track:N", title=None, sort=list(split.race.map(views.TRACK_NAMES))),
        alt.XOffset("model:N", sort=list(models.values())), alt.Y("mae:Q", title="MAE on held-out stints (s)"),
        alt.Color("model:N", title=None, sort=list(models.values()), legend=alt.Legend(orient="top", labelLimit=0),
                  scale=alt.Scale(domain=list(models.values()), range=["#BBBBBB", "#E10600", "#4A7BD0", "#2E9E5B"])),
        tooltip=["track", "model", alt.Tooltip("mae:Q", format=".3f"),
                 alt.Tooltip("scored:Q", title="Scored laps"), alt.Tooltip("held_out:Q", title="Held-out laps")])
    st.altair_chart(chart.properties(height=300), width="stretch")


def interval_chart(df, label, value, title, color):
    """Points with a gray 95% interval rule, one row per label."""
    y = alt.Y(f"{label}:N", sort=list(df[label]), title=None)
    ci = alt.Chart(df).mark_rule(strokeWidth=4, color="#c9ccd3").encode(alt.X("lo:Q"), alt.X2("hi:Q"), y)
    dots = alt.Chart(df).mark_circle(size=90, opacity=1).encode(
        alt.X(f"{value}:Q", title=title), y, color=color,
        tooltip=[label, alt.Tooltip(f"{value}:Q", format="+.3f"), alt.Tooltip("lo:Q", format="+.3f"),
                 alt.Tooltip("hi:Q", format="+.3f")])
    return zero_rule(value) + ci + dots


def corner_loss_chart(comp):
    df = pd.DataFrame(views.corner_tiles(comp)).rename(columns={"name": "corner"})
    df["Holm"] = np.where(df.sig, "passes Holm", "not significant")
    color = alt.Color("Holm:N", title=None, legend=alt.Legend(orient="top", labelLimit=0),
                      scale=alt.Scale(domain=["passes Holm", "not significant"], range=["#E10600", "#666666"]))
    chart = interval_chart(df.drop(columns="sig"), "corner", "s", "Worn minus fresh, clock seconds", color)
    st.altair_chart(chart.properties(height=34 * len(df) + 90), width="stretch")
    return df


def model_ci_chart():
    rows = []
    for race, compound in views.combos():
        c = views.combo(race, compound)
        lo, hi = c["lap_loss_ci"]
        rows.append({"combo": f"{views.TRACK_NAMES[race]} {compound}", "s": c["lap_loss"], "lo": lo, "hi": hi,
                     "model": c["model_pred_compound"],
                     "Model": "model inside the CI" if views.model_in_ci(c) else "model outside the CI"})
    df = pd.DataFrame(rows)
    chart = interval_chart(df[["combo", "s", "lo", "hi"]], "combo", "s",
                           "Worn minus fresh lap time, fuel-corrected (s)", alt.value(INK))
    model = alt.Chart(df).mark_point(shape="diamond", filled=True, size=90, opacity=1).encode(
        alt.X("model:Q"), alt.Y("combo:N", sort=list(df.combo)),
        alt.Color("Model:N", title=None, legend=alt.Legend(orient="top", labelLimit=0),
                  scale=alt.Scale(domain=["model inside the CI", "model outside the CI"], range=["#2E9E5B", "#E10600"])),
        tooltip=["combo", alt.Tooltip("model:Q", title="Race and compound fit", format="+.3f"), "Model"])
    st.altair_chart((chart + model).properties(height=34 * len(df) + 90), width="stretch")
    return df


def tire_section():
    split = pd.read_csv(ROOT / "results" / "stint_split.csv")
    st.markdown("#### How much slower does a lap get as the tires age?")
    st.info(NOTEBOOK_POINTER)
    slow, fast = split.loc[split["tire s/lap"].idxmin()], split.loc[split["tire s/lap"].idxmax()]
    st.write(f"At {count_of(int((split['tire s/lap'] > 0).sum()), len(split))} races a lap gets slower with tire age, from "
             f"{slow['tire s/lap']:.3f} s per lap of tire age at {views.TRACK_NAMES[slow.race]} to "
             f"{fast['tire s/lap']:.3f} s at {views.TRACK_NAMES[fast.race]}, while burning fuel makes each lap "
             f"{-split['fuel s/lap'].max():.3f} to {-split['fuel s/lap'].min():.3f} s faster. A linear model beats the "
             f"compound-average baseline at "
             f"{count_of(int((split['linear MAE'] < split['baseline MAE']).sum()), len(split))} tracks.")
    st.write("The models use compound, tire age and lap number. Lap number stands in for fuel burn and can also "
             "capture other changes during a race. The tire and fuel slopes are descriptive fits.")

    st.markdown("**1. Tire curve per race and compound**")
    race = st.selectbox("Race", list(race_data.RACES), format_func=views.TRACK_NAMES.get, key="tire_race")
    tire_curve_chart(race)
    st.caption(f"Each point is one kept lap, fuel-corrected and relative to its compound's mean. Lines are fitted "
               f"curves, for compounds with at least {degradation.MIN_STINTS} stints.")

    st.markdown("**2. Tire and fuel per lap, per track**")
    per_track_chart(split)
    bahrain = split.set_index("race").loc["bahrain"]
    st.write(f"Dropping lap number shrinks Bahrain's tire slope from {bahrain['tire s/lap']:.3f} to "
             f"{bahrain['tire s/lap without lap number']:.3f} s/lap, so the fuel term matters.")

    st.markdown("**3. Models compared on held-out stints**")
    mae_chart(split)
    st.write(f"We hold out whole stints (seed {degradation.SEED}). Each driver's reference time comes from the fit "
             f"laps. The chart scores {split['scored laps'].sum():,} of {split['held-out laps'].sum():,} held-out "
             "laps, all from drivers with a reference time. A separate validation split selects the curve settings.")
    noise = pd.read_csv(ROOT / "results" / "seed_noise.csv")
    sd = noise.groupby("race")["linear MAE"].std()
    gaps = noise[["poly MAE", "RBF MAE"]].sub(noise["linear MAE"], axis="index")
    max_gap = gaps.groupby(noise.race).mean().abs().to_numpy().max()
    st.write(f"Across {noise.seed.nunique()} splits, the largest absolute mean gap between a curve and linear at "
             f"any track is {max_gap:.3f} s. Linear MAE has a standard deviation of {sd.min():.3f} to {sd.max():.3f} s "
             "across splits. The test shows little average benefit from the curves.")
    loro = pd.read_csv(ROOT / "results" / "leave_one_race_out.csv")
    loro_wins = int((loro["linear MAE"] < loro["baseline MAE"]).sum())
    st.write(f"For a held-out race, the first kept lap for each driver supplies the reference time and is excluded "
             f"from scoring. Linear MAE after calibration is {loro['linear MAE'].min():.2f} to "
             f"{loro['linear MAE'].max():.2f} s and beats baseline at {count_of(loro_wins, len(loro))} tracks.")

    st.markdown("**4. Where the worn lap loses time**")
    names = {f"{r}_{c}": f"{views.TRACK_NAMES[r]} {c} ({views.combo(r, c)['n_pairs']} paired stints)"
             for r, c in views.combos()}
    key = st.selectbox("Race and compound", list(names), index=list(names).index("bahrain_Medium"),
                       format_func=names.get, key="tire_combo")
    comp = views.combo(*key.split("_"))
    tiles_df = corner_loss_chart(comp)
    big = tiles_df.reindex(tiles_df.s.abs().sort_values(ascending=False).index).head(2)
    dsv = sum(s["dsv_raw"] for s in comp["segments"])
    st.write(f"{int(tiles_df.sig.sum())} of {len(tiles_df)} corner windows pass Holm. " + " and ".join(
        f"{r.corner} {signed(r.s)} s [{r.lo:+.3f}, {r.hi:+.3f}]" for r in big.itertuples()) +
        f" are the largest. Each value is the clock time through a corner window, worn lap minus fresh lap. The "
        f"windows add up to the official lap difference of {comp['lap_loss_raw']:.2f} s. Integrating distance over "
        f"speed gives {dsv:.2f} s, since 3.7 Hz sampling misjudges slow corners. Intervals come from 4,000 stint "
        "resamples, and p-values are Holm-corrected. These are clock seconds, so fuel is still in them.")

    st.markdown("**5. How do the fits compare with the paired laps?**")
    combos = model_ci_chart()
    missed = combos[combos.Model == "model outside the CI"]
    st.write(f"Separate fits for each race and compound fall inside the paired interval in "
             f"{len(combos) - len(missed)} of {len(combos)} combinations. Misses: {listed(missed.combo)}.")
    st.caption("The fits and pairs draw on the same race data. The bootstrap varies the pairs while holding the "
               "estimated fuel effect fixed.")

    st.markdown("**6. Driver vs driver: race wear of the ten duels**")
    duel_wear_chart(pick_duel("tire_duel"))


def analysis_tab():
    st.subheader("Analysis and modeling")
    section = st.segmented_control("Section", list(SECTIONS), default="speed", required=True,
                                   format_func=SECTIONS.get, key="analysis_section")
    if section == "speed":
        speed_section()
    else:
        tire_section()


NOTEBOOK_POINTER = ("Full analysis, figures and code: tire_degradation.ipynb in the repository "
                    "(https://github.com/harshsepi0l/f1-telemetry-explorer).")


def bahrain_age_lap_corr():
    df = race_data.clean("bahrain")
    df = df[race_data.kept(df)]
    return df.groupby("compound").apply(lambda g: g.tyre_age.corr(g.lap_number), include_groups=False)


def throttle_sentence():
    t = pd.read_csv(views.VIEWS_DIR / "throttle_on.csv")
    t = t[(t.race == "bahrain") & (t.compound == "MEDIUM") & (t.p_holm < 0.05)]
    return (f"On Bahrain Mediums, worn laps reach full throttle {t.shift_m.min():.1f} to {t.shift_m.max():.1f} m later "
            f"after {len(t)} slow corners ({', '.join(t.corner)}; Holm-adjusted p below 0.05).")


def failure_cases():
    out = []
    for v in views.paired_data()["combos"].values():
        if not views.model_in_ci(v):
            lo, hi = v["lap_loss_ci"]
            out.append(f"{views.TRACK_NAMES[v['race']]} {v['compound'].title()}: model {v['model_pred_compound']:.2f} s "
                       f"over {v['dage']:.1f} laps of tire age, paired laps {signed(v['lap_loss'], 2)} s (95% CI "
                       f"{lo:.2f} to {hi:.2f}), n = {v['n_pairs']} pairs.")
    return out


def limitations_tab():
    st.subheader("Limitations")
    st.info(NOTEBOOK_POINTER)
    cases = failure_cases()
    st.markdown("**Failure cases: the model falls outside the paired CI**")
    st.write(f"In {len(cases)} of {len(views.combos())} race and compound combinations, the separate fit's predicted "
             "loss falls outside the 95% CI of the fuel-corrected paired loss.")
    for line in cases:
        st.write(line)
    st.markdown("**The duel replay is not the real race**")
    st.write("In Early, Mid and Late, the two cars were never on track together. Each replays its own stint, lined up "
             "by tire age, often many race laps apart. The gap on screen is the difference between the two stints, not "
             "a real on-track gap, and it includes fuel.")
    st.markdown("**Fuel and tires move together**")
    r = bahrain_age_lap_corr()
    combos = views.paired_data()["combos"].values()
    gaps = [c["worn_lapno"] - c["fresh_lapno"] for c in combos]
    fuel = [c["fuel_gain"] for c in combos]
    st.write(f"Tire age and lap number are correlated {r.min():.2f} to {r.max():.2f} at Bahrain (per compound, kept "
             f"laps). On average, the worn lap of a pair comes {min(gaps):.0f} to {max(gaps):.0f} laps later, worth "
             f"{min(fuel):.2f} to {max(fuel):.2f} s of fuel. Corner seconds are on the clock, so they understate tire "
             "loss. The paired analysis adds fuel back once per lap. The replay uses a time-share estimate to show "
             "where the loss may have occurred.")
    st.markdown("**The pole lap is not a like-for-like ceiling**")
    q = views.combo("bahrain", "Medium")["quali"]
    st.write(f"It is one driver on new Softs, with little fuel and a qualifying engine mode. The race lines average "
             f"many drivers on Mediums. Fuel and tire age explain only {q['fuel_fresh'] + q['tire_fresh']:.1f} of the "
             f"{q['fresh_gap']:.1f} s gap at Bahrain. This data can't split the rest.")
    st.markdown("**Small samples**")
    n = [c["n_pairs"] for c in views.paired_data()["combos"].values()]
    zm = views.combo("zandvoort", "Medium")
    st.write(f"One season, six dry races, {min(n)} to {max(n)} paired stints per race and compound. Zandvoort's Medium "
             f"paired laps show no tire loss ({signed(zm['lap_loss'], 2)} s), against {zm['model_pred_compound']:.2f} s "
             "from the fit. Safety cars may affect which laps qualify for pairs.")
    st.markdown("**Sampling and windows**")
    w = pd.read_csv(views.VIEWS_DIR / "window_sensitivity.csv").set_index("window_pct")
    st.write("Car data arrives about every 0.27 s, so a corner minimum speed can miss the true minimum. The corner "
             f"window is 2% of the lap either side. At 1% or 3%, corners carry "
             f"{w.corner_sum_raw[1.0]:.2f} or {w.corner_sum_raw[3.0]:.2f} of Bahrain's {w.lap_loss_raw[2.0]:.2f} s "
             "Medium clock loss.")
    st.markdown("**What drivers choose**")
    st.write(throttle_sentence() + " This could be lost grip or saved tires, and the data can't tell them apart. "
             "Traffic and a tow also move single laps.")
    st.markdown("**Limits of model evaluation**")
    st.write("Both tests filter slow laps using each driver's full-race median. Within each race, the test covers "
             "drivers with training laps. The held-out race test uses a separate first-lap calibration for each driver. "
             "The two error ranges measure different setups.")


def home_findings():
    """The Home tab's four findings, every number computed from the committed tables."""
    t, laps = views.speed_tracks(), views.quali_speed()
    monza = laps[laps.race == "monza"].sort_values("pos")
    pole, p2 = monza.iloc[0], monza.iloc[1]
    split = pd.read_csv(ROOT / "results" / "stint_split.csv")
    slow, fast = split.loc[split["tire s/lap"].idxmin()], split.loc[split["tire s/lap"].idxmax()]
    beats = count_of(int((split["linear MAE"] < split["baseline MAE"]).sum()), len(split))
    bahrain = views.combo("bahrain", "Medium")
    combos = [views.combo(*c) for c in views.combos()]
    inside = sum(views.model_in_ci(c) for c in combos)
    top_zero = int(((t.lo_top < 0) & (t.hi_top > 0)).sum())
    return [
        f"**Speed, one lap at Monza.** At the 2025 Italian GP, {pole.code} took pole from {p2.code} by "
        f"{p2.lap_time - pole.lap_time:.3f} s. {pole.code} won on the straights (speed trap {pole.trap:.0f} vs "
        f"{p2.trap:.0f} km/h). {p2.code} was {-p2.corner_gap:.3f} s quicker through the corner windows.",
        f"**Speed, across six grids.** Drivers who carry more speed through the corners set the faster qualifying "
        f"laps at {count_of(int((t.hi_corner < 0).sum()), len(t))} tracks (r from {t.r_corner.max():+.2f} to {t.r_corner.min():+.2f}). "
        f"Top speed shows no consistent link: its interval includes zero at {top_zero} of {len(t)} tracks. Corner "
        f"windows hold {t.share.min():.0%} to {t.share.max():.0%} of the lap-time spread but take "
        f"{t.corner_frac.min():.0%} to {t.corner_frac.max():.0%} of the lap.",
        f"**Tires.** Each lap of tire age makes a lap {slow['tire s/lap']:.3f} s ({views.TRACK_NAMES[slow.race]}) to "
        f"{fast['tire s/lap']:.3f} s ({views.TRACK_NAMES[fast.race]}) slower. Burning fuel makes each lap "
        f"{-split['fuel s/lap'].max():.3f} to {-split['fuel s/lap'].min():.3f} s faster. A straight line beats the "
        f"compound-average baseline at {beats} tracks on held-out stints. Curved models yielded similar average "
        "errors across repeated splits.",
        f"**Where worn tires cost time.** At Bahrain on Mediums, {bahrain['corner_sum_raw']:.2f} of the "
        f"{bahrain['lap_loss_raw']:.2f} s clock loss is in the corner windows. Separate race and compound fits "
        f"fall inside the paired interval in {inside} of "
        f"{len(combos)} race and compound combinations. The other {len(combos) - inside} are the failure cases in "
        "Limitations.",
    ]


TAB_GUIDE = """| Tab | What it answers | How to use it |
|---|---|---|
| **Duels** | Where two real drivers gain or lose time, in qualifying and as tires wear. | Pick a duel, then Qualifying or a stint point. Press Play, or drag the slider. |
| **Analysis & modeling: Speed analysis** | Whether corner or top speed goes with faster qualifying laps, and any two drivers corner by corner. | Pick a track, or a track and two drivers. Hover a chart for exact values. |
| **Analysis & modeling: Tire degradation** | How much a lap slows per lap of tire age, and which model predicts it best. | Use the control at the top of the tab. Pick a race, a compound, or a duel. |
| **Data & preparation** | Where the data comes from, what one row is, and which laps were removed. | Read top to bottom. |
| **Limitations** | Where the model is wrong, and what the data can't separate. | Read before drawing conclusions from the other tabs. |"""


def home_tab():
    st.subheader("Where is an F1 lap won, and what do worn tires cost?")
    st.write("Broadcasts show who was fastest, rarely where on the lap or why. This app uses the cars' own telemetry "
             "(speed, throttle, gear, position) from six dry 2025 Grands Prix: "
             f"{', '.join(views.TRACK_NAMES[r] for r in views.SPEED_ORDER[:-1])} and "
             f"{views.TRACK_NAMES[views.SPEED_ORDER[-1]]}. It shows where qualifying gaps come from, how much time "
             "tires cost per lap, and how two real drivers compare.")
    st.write("**Who it's for:** F1 fans and students who want more than lap times, without raw car data. No code "
             "needed. DRS, stint and fuel correction are explained under \"New to F1 data? Key terms\" above.")
    st.markdown("##### The three questions")
    questions = [("Speed · qualifying", "Is qualifying time won on the straights or through the corners?"),
                 ("Tires · race", "How much slower does a lap get as tires age, and does the loss grow late in a stint?"),
                 ("Duels · both", "For two real drivers, where does the qualifying gap come from, and how does it change "
                  "over a race stint?")]
    for col, (label, text) in zip(st.columns(len(questions)), questions):
        with col.container(border=True):
            st.caption(label.upper())
            st.write(text)
    st.markdown("##### What the data shows")
    st.markdown("\n".join(f"- {line}" for line in home_findings()))
    st.markdown("##### New features")
    st.markdown("- Six dry 2025 races with race laps, stints, pit stops and car data.\n"
                "- Corner speed vs top speed on every grid, with a confidence interval per track.\n"
                "- A tire model tested against simpler and curved models on held-out stints and races.\n"
                "- Fresh vs worn laps on the same tires, corner by corner.\n"
                "- Ten driver duels, replayed in qualifying and in a race stint.")
    st.info("**New here?** Open **Duels**, keep the Barcelona duel and press **Play**. Then pick **Late stint** to "
            "watch the same two drivers on worn tires.")
    st.markdown("##### What each tab does")
    st.markdown(TAB_GUIDE)
    st.caption("Data: OpenF1, MultiViewer circuit maps for corner positions, and FastF1 for Monza qualifying. Full analysis "
               "and code: speed_analysis.ipynb and tire_degradation.ipynb in the repository "
               "(https://github.com/harshsepi0l/f1-telemetry-explorer). The README explains how to rebuild everything.")


TABS = {"Home": home_tab, "Duels": duels_tab, "Data & preparation": data_tab,
        "Analysis & modeling": analysis_tab, "Limitations": limitations_tab}
for tab, render in zip(st.tabs(list(TABS)), TABS.values()):
    with tab:
        render()
