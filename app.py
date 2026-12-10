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
        "- **Fuel correction**: cars burn fuel and get lighter, so laps get faster as the race goes on. The tire degradation "
        "analysis removes that trend so what is left is the effect of the tires.\n"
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


STATE_RULES = ("Qualifying shows each driver's grid-setting lap in the latest qualifying segment both set a time in. "
               "Early, Mid and Late open a stint replay: both drivers run every clean lap of their shared "
               "same-compound stints at the same tire ages, back to back at the official lap times, with a lap counter "
               "and each driver's tire age. Inside a lap the car follows that driver's nearest recorded lap (Early, Mid "
               "or Late), scaled to the official time; the speed chart shows that recorded lap. Ages where either lap "
               "is a pit lap or a slow lap (3% over the driver's median: traffic or a safety car) are skipped and "
               "listed under the track. Early is the lowest shared age where both laps have usable car data (no gap "
               "of 2 s or more, lap length within 3%), Late the highest, Mid the one closest to halfway.")


def finish(pos):
    return "DNF" if pos is None else f"P{int(pos)}"


def duel_tags(d):
    return (["teammates"] if d["teammates"] else []) + (["reversal"] if d["reversal"] else []) + \
        (["result flipped"] if d["flip"] else []) + (["near-equal pace"] if d["q_gap"] < 0.1 else [])


def duel_label(d):
    return (f"{d['track']}: {d['drivers'][0]['code']} vs {d['drivers'][1]['code']} ({d['segment']}, {d['q_gap']:.3f} s)"
            + "".join(" · " + tag for tag in duel_tags(d)))


def pick_duel(key):
    ds = views.duels()
    default = [d["id"] for d in ds].index(DEFAULT_DUEL)
    i = st.selectbox("Duel", range(len(ds)), index=default, format_func=lambda k: duel_label(ds[k]), key=key)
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
    st.caption(f"Each line is one stint's OLS fit, solid for {a['code']} and dashed for {b['code']}. Full color: the "
               f"{compound} stints the Duels replay uses ({a['code']} stint {state_laps[0]['stint']}, {b['code']} "
               f"stint {state_laps[1]['stint']}); faded: the other stints. Gray dotted: the {d['track']} race model's "
               f"{d['model_tire_s_per_lap']:.3f} s/lap drawn through each stint. Fuel effect removed at "
               f"{-d['fuel_s_per_lap']:.3f} s per lap.")
    wa, wb = d["wear"][0], d["wear"][1]
    st.write(f"Driver wear: {a['code']} {wa['wear']:.3f} s/lap (SE {wa['se']:.3f}), {b['code']} {wb['wear']:.3f} "
             f"s/lap (SE {wb['se']:.3f}), difference {signed(d['wear_diff'])} s/lap, z = {d['z_wear']:+.1f}.")
    table = pd.DataFrame([{"Driver": dr["code"], "Stint": s["stint"], "Tire": s["compound"].title(),
                           "Laps": f"{s['lap'][0]} to {s['lap'][-1]}", "n": s["n"], "s/lap": round(s["slope"], 3),
                           "95% CI": f"{s['lo']:+.3f} to {s['hi']:+.3f}",
                           "Flag": "under 8 laps, not in the driver mean" if s["small"] else ""}
                          for dr, w in zip((a, b), d["wear"]) for s in w["stints"]])
    st.dataframe(table, hide_index=True)


DEFAULT_DUEL = "barcelona-ver-hul"


def top_corners(deltas, n=2):
    big = sorted((c for c in deltas if c["kind"] == "corner"), key=lambda c: -abs(c["diff"]))[:n]
    return " and ".join(f"{c['name']} {signed(c['diff'])} s" for c in big)


def state_button(d, state):
    if state == "quali":
        return f"Qualifying · {d['segment']}, new Softs"
    s = d["states"][state]
    return f"{views.DUEL_STATES[state]} · {s['compound'].title()}, age {s['age']}"


def quali_sentence(d):
    """The evaluator line for Qualifying: both lap times, the gap, and where it was made."""
    s = views.duel_state(d, "quali")
    a, b = s["drivers"]
    gap = s["gap"]
    faster = a["code"] if gap > 0 else b["code"]
    return (f"Qualifying ({d['segment']}): {a['code']} {a['lap_time']:.3f} s, {b['code']} {b['lap_time']:.3f} s, so "
            f"{faster} was {abs(gap):.3f} s faster. The corner windows ({signed(s['corner_sum'])} s) and straights "
            f"({signed(s['straight_sum'])} s) add up to that gap. The biggest corner-window differences, {b['code']} "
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
            f"tire ages on {laps[0]} and {b['code']} on {laps[1]}, so the clock gap includes the fuel difference. With "
            f"fuel removed, {a['code'] if corr > 0 else b['code']} is {abs(corr):.3f} s faster over the stint.")


def duels_tab():
    st.subheader("Duels: qualifying speed and race tire wear")
    d = pick_duel("duel")
    state = st.segmented_control("Tire age", list(views.DUEL_STATES), default="quali", required=True,
                                 format_func=lambda k: state_button(d, k), key="duel_state")
    st.write(quali_sentence(d) if state == "quali" else replay_sentence(d))
    # tallest race.html content over the ten duels at 1280 to 1600 px windows, plus 10 px;
    # a frame under 1000 px stacks the columns and scrolls inside
    components.html(page(RACE_HTML, views.duel_payload(d, state)), height=676 if state == "quali" else 788,
                    scrolling=True)
    st.caption("How the ten duels and the tire-age laps were chosen: Data & preparation. Each pair's race wear: "
               "Analysis & modeling, Tire degradation. Any two drivers' qualifying laps, corner by corner: Analysis & "
               "modeling, Speed analysis.")


def data_tab():
    st.subheader("Data and preparation")
    st.markdown("**Sources**")
    st.write("OpenF1 (no login) for six dry 2025 races: laps, stints, pit stops, car data (speed, throttle, about 3.7 "
             "samples a second) and positions. Pole laps come from OpenF1 qualifying sessions, and the session "
             "result names the pole lap. Corner positions come from the MultiViewer circuit API.")
    st.markdown("**One observation**")
    st.write("For the tire model, one row is one lap by one driver. For the paired fresh vs worn comparison, one row "
             "is one stint: its first clean lap while the tires are at most 5 laps old, and its last clean lap at least "
             "10 laps of tire age later. For the speed analysis, one row is one driver's grid-setting qualifying lap.")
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
    st.write("A lap is dropped for the first rule it breaks: no stint, lap 1, pit out, pit in, no time, or more than "
             "3% slower than the driver's median. Most of Zandvoort's 218 slow laps sit under its three safety cars "
             "and one virtual safety car, which race control confirms. Silverstone was dropped because it was wet, "
             "and Spielberg replaced it.")
    align = np.mean([c["quali"]["apex_align_mean_pct"] for c in views.paired_data()["combos"].values()])
    st.markdown("**Speed traces**")
    st.write("Lap distance comes from integrating speed over time between the timing lines, so every lap runs from "
             "0 to 100%. A lap is dropped if its length is more than "
             f"3% off the median or its data has a 2 s gap. That removed {dropped} paired stints. The pole lap sits on "
             f"the same axis: its slowest points match the race laps within {align:.1f}% of the lap on average.")
    st.markdown("**Missing values**")
    st.write("DistanceToDriverAhead is empty for 1,198 rows of the Monza qualifying data. They are all SAI and ANT, "
             "on whole laps, and the column is not used. speed_analysis.ipynb counts them from the FastF1 cache.")
    st.markdown("**Duels: how the ten were chosen**")
    st.write(DUEL_RULES)
    st.write(DUEL_SELECTION)
    st.markdown("\n".join(f"- {duel_label(d)}: picked for {d['why']}." + (f" {d['note']}" if d["note"] else "")
                          for d in views.duels()))
    st.caption("The full selection table (wear, z, contrast, grid and finish) is in tire_degradation.ipynb.")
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
              title="Correlation with qualifying lap time (negative: faster laps go with higher speed)")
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
    st.markdown("#### Where on the lap is the time gained, and is it straight-line speed or corner speed?")
    st.info("Full analysis, figures and code: speed_analysis.ipynb in the repository "
            "(https://github.com/harshsepi0l/f1-telemetry-explorer).")
    top_zero = int(((t.lo_top < 0) & (t.hi_top > 0)).sum())
    st.write(f"At {count_of(int((t.hi_corner < 0).sum()), len(t))} tracks the drivers who carry more speed through the "
             f"corners set the faster qualifying laps (r from {t.r_corner.max():+.2f} to {t.r_corner.min():+.2f}). Top "
             f"speed shows no consistent link: r runs from {t.r_top.min():+.2f} to {t.r_top.max():+.2f}, and its "
             f"interval includes zero at {top_zero} of {len(t)} tracks. The corner windows hold {t.share.min():.0%} to "
             f"{t.share.max():.0%} of the spread in lap times across the grid, while they take "
             f"{t.corner_frac.min():.0%} to {t.corner_frac.max():.0%} of the lap. " + "".join(
                 f"{r.track} is above 100% because its straights run the other way: the drivers with slower laps "
                 "were slightly quicker on the straights, so the corners hold more than the whole spread. "
                 for r in t[t.share > 1].itertuples()) +
             f"These are associations across "
             f"{t.n.min()} to {t.n.max()} cars per track, and teammates share a car.")
    kept = every.groupby("race").ok.agg(["size", "sum"])
    drops = "; ".join(f"{views.TRACK_NAMES[race]} keeps {k['sum']} of {k['size']} laps" for race, k in kept.iterrows()
                      if k['sum'] < k['size'])
    st.caption("Data: every driver's grid-setting qualifying lap (the time from the last segment they ran, Q3, Q2 or "
               "Q1, as the OpenF1 session result gives it) with its OpenF1 car data, 2025 "
               f"{', '.join(t.track)}. Corner windows are 2% of the lap either side of each corner group, timed on "
               "each lap's own clock, so corner windows plus straights equal the lap time. Mean corner minimum is the "
               "slowest speed at each corner that is not taken flat out, averaged. A lap is dropped if its car data "
               f"has a gap of 2 s or more or its length is more than 3% off the track median: {drops}.")

    st.markdown("**1. Lap time against top speed and corner speed, per track**")
    forest_chart(t)
    other_way = t[t.lo_top > 0]
    st.caption("Pearson r with a 95% Fisher interval, one point per usable lap." + "".join(
        f" {r.track}'s top speed runs the other way ({r.r_top:+.2f} [{r.lo_top:+.2f}, {r.hi_top:+.2f}]): the cars "
        "with the higher top speed set the slower laps there." for r in other_way.itertuples()))

    st.markdown("**2. Each driver's gap to pole, corners and straights**")
    race = pick_track("speed_track")
    g = laps[(laps.race == race) & (laps.pos > 1)].sort_values("pos")
    pole = t.set_index("race").loc[race, "pole"]
    gap_chart(g, pole)
    quicker = g[g.straight_gap < 0]
    corner_led = int((g.corner_gap > g.straight_gap).sum())
    st.write((f"{listed(quicker.code)} were faster than {pole} on the straights and lost more than that in the "
              "corner windows. " if len(quicker) else "") +
             f"For {corner_led} of the {len(g)} drivers behind {pole}, the corner windows hold more of the gap than "
             "the straights.")

    st.markdown("**3. Six tracks at once**")
    tracks_chart(t)
    flat = t.loc[t.corner_frac.idxmin()]
    st.caption(f"Bars: mean gap to pole of P2 to the back, split into corner windows and straights. Share of grid "
               f"spread is the covariance of corner-window time with lap time divided by the variance of lap time, "
               f"bootstrapped over drivers {views.SPEED_BOOT:,} times; it goes above the whole spread when the "
               f"straights go the other way. {flat.track} has the most straight ({1 - flat.corner_frac:.0%} of the lap "
               f"outside the corner windows) and still makes {flat.share:.0%} of its spread in the corners.")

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
             f"{signed(rb.lap_time - ra.lap_time)} s ({b} minus {a}; positive means {a} was faster). The biggest "
             f"corner-window differences: {top_corners(deltas)}.")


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
    long = pd.DataFrame([{"track": views.TRACK_NAMES[r["race"]], "model": name, "mae": r[k]}
                         for r in split.to_dict("records") for k, name in models.items()])
    chart = alt.Chart(long).mark_bar().encode(
        alt.X("track:N", title=None, sort=list(split.race.map(views.TRACK_NAMES))),
        alt.XOffset("model:N", sort=list(models.values())), alt.Y("mae:Q", title="MAE on held-out stints (s)"),
        alt.Color("model:N", title=None, sort=list(models.values()), legend=alt.Legend(orient="top", labelLimit=0),
                  scale=alt.Scale(domain=list(models.values()), range=["#BBBBBB", "#E10600", "#4A7BD0", "#2E9E5B"])),
        tooltip=["track", "model", alt.Tooltip("mae:Q", format=".3f")])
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
        tooltip=["combo", alt.Tooltip("model:Q", format="+.3f"), "Model"])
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
    st.write("Lap time relative to the driver's average is modeled from compound, tire age and lap number. Lap number "
             "stands in for fuel burn. Splits hold out whole stints and never single laps. The polynomial degree and "
             "RBF size are chosen on a validation set, and the test set is used once (seed 735).")

    st.markdown("**1. Tire curve per race and compound**")
    race = st.selectbox("Race", list(race_data.RACES), format_func=views.TRACK_NAMES.get, key="tire_race")
    tire_curve_chart(race)
    st.caption(f"Each point is one kept lap, fuel-corrected and relative to its compound's mean. Lines are the fitted "
               f"curves, drawn for compounds with at least {degradation.MIN_STINTS} stints.")

    st.markdown("**2. Tire and fuel per lap, per track**")
    per_track_chart(split)
    bahrain = split.set_index("race").loc["bahrain"]
    st.write(f"Dropping lap number shrinks Bahrain's tire slope from {bahrain['tire s/lap']:.3f} to "
             f"{bahrain['tire s/lap without lap number']:.3f} s/lap, so the fuel term is essential.")

    st.markdown("**3. Model comparison, held-out stints**")
    mae_chart(split)
    sd = pd.read_csv(ROOT / "results" / "seed_noise.csv").groupby("race")["linear MAE"].std()
    st.write("Polynomial and RBF gaps to linear are within "
             f"seed noise over 20 seeds, where linear MAE alone has a standard deviation of {sd.min():.3f} to "
             f"{sd.max():.3f} s. So there is no evidence that wear speeds up late in a stint.")
    loro = pd.read_csv(ROOT / "results" / "leave_one_race_out.csv")
    st.write(f"Linear MAE on a race the model never saw is {loro['linear MAE'].min():.2f} to "
             f"{loro['linear MAE'].max():.2f} s, against {split['linear MAE'].min():.2f} to "
             f"{split['linear MAE'].max():.2f} s within a race. Tracks differ in slope, so each race gets its own fit.")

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
        f" are the largest. Per pair, the clock time through each corner window (2% of the lap either side) on the "
        f"worn lap minus the fresh lap. The window times add up to the official lap difference of "
        f"{comp['lap_loss_raw']:.2f} s. Integrating distance over speed instead gives {dsv:.2f} s, because sampling "
        "at 3.7 Hz misjudges time in slow corners. 95% intervals come from resampling stints 4,000 times, and "
        "p-values are Holm-corrected across corners. Clock seconds, so fuel is still in them.")

    st.markdown("**5. Does the model predict the paired loss?**")
    combos = model_ci_chart()
    missed = combos[combos.Model == "model outside the CI"]
    st.write(f"The model's prediction is inside the paired interval in {len(combos) - len(missed)} of {len(combos)} "
             f"race and compound combinations. Misses: {listed(missed.combo)}. Limitations has the numbers.")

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
    st.write(f"In {len(cases)} of {len(views.combos())} race and compound combinations the compound model's predicted "
             "loss (slope times the tire-age gap) lies outside the 95% CI of the fuel-corrected paired loss.")
    for line in cases:
        st.write(line)
    st.markdown("**The duel replay is not the real race**")
    st.write("In Early, Mid and Late, the two cars were never on track together. Each replays its own stint, lined up "
             "by tire age, often many race laps apart. The gap on screen is the difference between the two stints, not "
             "an on-track gap, and it includes the fuel difference between those race laps.")
    st.markdown("**Fuel and tires move together**")
    r = bahrain_age_lap_corr()
    combos = views.paired_data()["combos"].values()
    gaps = [c["worn_lapno"] - c["fresh_lapno"] for c in combos]
    fuel = [c["fuel_gain"] for c in combos]
    st.write(f"Tire age and lap number are correlated {r.min():.2f} to {r.max():.2f} at Bahrain (per compound, kept "
             f"laps). Averaged per race and compound, the worn lap of a pair comes {min(gaps):.0f} to {max(gaps):.0f} "
             f"laps later, worth {min(fuel):.2f} to {max(fuel):.2f} s of fuel. Per-corner seconds are on the clock, so they understate the "
             "tire loss. Fuel is added back once for the whole lap, because spreading it by time share puts it in "
             "the wrong place.")
    st.markdown("**The pole lap is not a like-for-like ceiling**")
    q = views.combo("bahrain", "Medium")["quali"]
    st.write(f"It is one driver on new Softs with little fuel and a qualifying engine mode. The race lines average "
             f"many drivers on Mediums. Fuel and tire age explain only {q['fuel_fresh'] + q['tire_fresh']:.1f} of the "
             f"{q['fresh_gap']:.1f} s gap at Bahrain. The rest can't be split with this data.")
    st.markdown("**Small samples**")
    n = [c["n_pairs"] for c in views.paired_data()["combos"].values()]
    zm = views.combo("zandvoort", "Medium")
    st.write(f"One season, six dry races, {min(n)} to {max(n)} paired stints per race and compound. Zandvoort's Medium "
             f"paired laps show no tire loss ({signed(zm['lap_loss'], 2)} s), against {zm['model_pred_compound']:.2f} s "
             "from the model, likely because of its safety cars.")
    st.markdown("**Sampling and windows**")
    w = pd.read_csv(views.VIEWS_DIR / "window_sensitivity.csv").set_index("window_pct")
    st.write("Car data arrives about every 0.27 s, so a corner minimum speed can miss the true minimum. The corner "
             f"window is 2% of the lap either side of each corner. At 1% or 3%, corners carry "
             f"{w.corner_sum_raw[1.0]:.2f} or {w.corner_sum_raw[3.0]:.2f} of Bahrain's {w.lap_loss_raw[2.0]:.2f} s "
             "Medium clock loss.")
    st.markdown("**What drivers choose**")
    st.write(throttle_sentence() + " That can be lost grip or a driver saving the tires, and the data can't tell them apart. Traffic and a tow also move single laps.")
    st.markdown("**Models don't transfer**")
    loro = pd.read_csv(ROOT / "results" / "leave_one_race_out.csv")["linear MAE"]
    split = pd.read_csv(ROOT / "results" / "stint_split.csv")["linear MAE"]
    st.write("A straight line predicts as well as any curve at this data size. A model trained on five tracks does "
             f"worse on the sixth: {loro.min():.2f} to {loro.max():.2f} s, against {split.min():.2f} to "
             f"{split.max():.2f} s within a race.")


def home_findings():
    """The Home tab's four findings, every number computed from the committed tables."""
    t, laps = views.speed_tracks(), views.quali_speed()
    monza = laps[laps.race == "monza"].sort_values("pos")
    pole, p2 = monza.iloc[0], monza.iloc[1]
    split = pd.read_csv(ROOT / "results" / "stint_split.csv")
    slow, fast = split.loc[split["tire s/lap"].idxmin()], split.loc[split["tire s/lap"].idxmax()]
    beats = count_of(int((split["linear MAE"] < split["baseline MAE"]).sum()), len(split))
    curved = int(((split["poly MAE"] < split["linear MAE"]) | (split["RBF MAE"] < split["linear MAE"])).sum())
    bahrain = views.combo("bahrain", "Medium")
    combos = [views.combo(*c) for c in views.combos()]
    inside = sum(views.model_in_ci(c) for c in combos)
    top_zero = int(((t.lo_top < 0) & (t.hi_top > 0)).sum())
    return [
        f"**Speed, the midterm lap.** At the 2025 Italian GP, {pole.code} took pole from {p2.code} by "
        f"{p2.lap_time - pole.lap_time:.3f} s. {pole.code} won it on the straights (speed trap {pole.trap:.0f} vs "
        f"{p2.trap:.0f} km/h), while {p2.code} was {-p2.corner_gap:.3f} s quicker through the corner windows.",
        f"**Speed, across six grids.** The drivers who carry more speed through the corners set the faster qualifying "
        f"laps at {count_of(int((t.hi_corner < 0).sum()), len(t))} tracks (r from {t.r_corner.max():+.2f} to "
        f"{t.r_corner.min():+.2f}). Top speed shows no consistent link: its interval includes zero at {top_zero} of "
        f"{len(t)} tracks. The corner windows hold {t.share.min():.0%} to {t.share.max():.0%} of the spread in lap "
        f"times while they take {t.corner_frac.min():.0%} to {t.corner_frac.max():.0%} of the lap.",
        f"**Tires.** A lap gets {slow['tire s/lap']:.3f} s ({views.TRACK_NAMES[slow.race]}) to "
        f"{fast['tire s/lap']:.3f} s ({views.TRACK_NAMES[fast.race]}) slower for each lap of tire age, while burning "
        f"fuel makes each lap {-split['fuel s/lap'].max():.3f} to {-split['fuel s/lap'].min():.3f} s faster. A "
        f"straight-line model beats the compound-average baseline at {beats} tracks, and a curved model beats the "
        f"straight line at only {curved}, so there is no evidence the loss speeds up late in a stint.",
        f"**Where worn tires cost time.** Comparing the same tire set fresh and worn, almost all of the loss is in the "
        f"corners: at Bahrain on Mediums, {bahrain['corner_sum_raw']:.2f} of the {bahrain['lap_loss_raw']:.2f} s clock "
        f"loss comes in the corner windows. The model's prediction falls inside the paired interval in {inside} of "
        f"{len(combos)} race and compound combinations. The other {len(combos) - inside} are the failure cases in "
        "Limitations.",
    ]


TAB_GUIDE = """| Tab | What it answers | How to use it |
|---|---|---|
| **Duels** | Where on the lap two real drivers gain or lose time, in qualifying and as their tires wear in the race. | Pick one of ten duels, then Qualifying or a point in the stint (Early, Mid, Late). Press Play. Drag the slider to move through the laps, or click the speed or tire chart to jump there. |
| **Analysis & modeling: Speed analysis** | Whether corner speed or top speed goes with faster qualifying laps at each track, each driver's gap to pole split into corners and straights, and any two drivers corner by corner. | Opens first in this tab. Pick a track, or a track and two drivers, from the menus. Hover a chart for exact values. |
| **Analysis & modeling: Tire degradation** | How much a lap slows per lap of tire age at each track, which model predicts it best on held-out stints, which corners lose the time, and each duel's race wear. | Switch to it with the control at the top of the tab. Pick a race, a race and compound, or a duel. |
| **Data & preparation** | Where the data comes from, what one row is, which laps were removed and why, and how the ten duels were chosen. | Read top to bottom. The table counts laps kept and dropped at each race. |
| **Limitations** | Where the model is wrong, and what the data can't separate (fuel and tires, grip and driver choice). | Read before drawing conclusions from the other tabs. |"""


def home_tab():
    st.subheader("Where is an F1 lap won, and what do worn tires cost?")
    st.write("Broadcasts show who was fastest, but rarely where on the lap or why. This app reads the cars' own telemetry "
             "(speed, throttle, gear and position several times a second) from six dry 2025 Grands Prix: "
             f"{', '.join(views.TRACK_NAMES[r] for r in views.SPEED_ORDER[:-1])} and "
             f"{views.TRACK_NAMES[views.SPEED_ORDER[-1]]}. It shows where qualifying gaps come from, how much time "
             "drivers lose per lap as their tires wear, and how both play out between two real drivers.")
    st.write("**Who it's for:** F1 fans and students who want to look past lap times but don't work with raw car data. "
             "No code is needed. Terms like DRS, stint and fuel correction are explained under \"New to F1 data? Key "
             "terms\" above.")
    st.markdown("##### The three questions")
    questions = [("Speed · qualifying", "Where on the lap is qualifying time won: top speed on the straights, or speed "
                  "carried through the corners?"),
                 ("Tires · race", "How much slower does a lap get for each lap the tires age, how does that differ by "
                  "compound and track, and does the loss speed up late in a stint?"),
                 ("Duels · both", "For two real drivers, where does the gap come from in qualifying, and how does it "
                  "change as both run the same tires through a race stint?")]
    for col, (label, text) in zip(st.columns(len(questions)), questions):
        with col.container(border=True):
            st.caption(label.upper())
            st.write(text)
    st.markdown("##### What the data shows")
    st.markdown("\n".join(f"- {line}" for line in home_findings()))
    st.markdown("##### From the midterm to the final")
    before, after = st.columns(2)
    with before.container(border=True):
        st.caption("MIDTERM")
        st.write("One session, the 2025 Italian GP qualifying, from FastF1. Each driver's fastest lap. Verstappen vs "
                 "Norris for pole, then top speed vs corner speed across the grid with Pearson and Spearman, laps lined "
                 "up on lap fraction.")
    with after.container(border=True):
        st.caption("ADDED FOR THE FINAL")
        st.write("Six dry races from OpenF1, with race laps, stints, pit stops and car data. Grid-setting laps, corner "
                 "windows timed on each lap's own clock so they add up to the lap time, and confidence intervals per "
                 "track. A tire model compared with a baseline, polynomial and RBF models on held-out stints and unseen "
                 "races. Fresh vs worn laps of the same tire set, with bootstrap intervals and a Holm correction. Ten "
                 "curated duels replayed through qualifying and a shared race stint, with pit stops.")
    st.info("**New here?** Open the **Duels** tab, keep the Barcelona duel and press **Play**. Then pick **Late stint** to "
            "watch the same two drivers on worn tires.")
    st.markdown("##### What each tab does")
    st.markdown(TAB_GUIDE)
    st.caption("Data: OpenF1 (laps, stints, pit stops, car data and positions), the MultiViewer circuit map for corner "
               "positions, and FastF1 for the midterm session. The full analysis and code are in speed_analysis.ipynb "
               "and tire_degradation.ipynb in the repository (https://github.com/harshsepi0l/f1-telemetry-explorer), "
               "and its README explains how to rebuild everything.")


TABS = {"Home": home_tab, "Duels": duels_tab, "Data & preparation": data_tab,
        "Analysis & modeling": analysis_tab, "Limitations": limitations_tab}
for tab, render in zip(st.tabs(list(TABS)), TABS.values()):
    with tab:
        render()
