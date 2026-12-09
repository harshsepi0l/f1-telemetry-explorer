import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import altair as alt

import corner_speed
import race_data
import views
from views import lighten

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
        "- **Fuel correction**: cars burn fuel and get lighter, so laps get faster as the race goes on. The Duels "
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


def duel_wear_chart(d, state):
    """Each driver's fuel-corrected race laps against tire age with one OLS line per stint. The two stints the tire-age
    states come from are drawn in full color, and in a stint state that state's two laps are circled."""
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
    chart = dots + own + model
    if state != "quali":
        picked = pd.DataFrame([{"who": dr["code"], "tyre_age": lap["age"], "time": lap["corr"], "lap": lap["lap"]}
                               for dr, lap in zip((a, b), d["states"][state]["drivers"])])
        chart += alt.Chart(picked).mark_point(shape="circle", filled=False, size=360, strokeWidth=3).encode(
            x, y, color, tooltip=["who", "lap", "tyre_age", alt.Tooltip("time:Q", format=".3f")])
    st.altair_chart(chart.properties(height=320), width="stretch")
    if state == "quali":
        st.info("Qualifying uses new Softs, no race lap, so it has no point on this chart. Pick Early, Mid or Late to "
                "replay the stint and circle that state's two laps.")
    compound = d["states"]["early"]["compound"].title()
    st.caption(f"Each line is one stint's OLS fit, solid for {a['code']} and dashed for {b['code']}. Full color: the "
               f"{compound} stints the tire-age states come from ({a['code']} stint {state_laps[0]['stint']}, "
               f"{b['code']} stint {state_laps[1]['stint']}); faded: the other stints. Gray dotted: the {d['track']} "
               f"race model's {d['model_tire_s_per_lap']:.3f} s/lap drawn through each stint. Circles: the selected "
               f"state's two laps. Fuel effect removed at {-d['fuel_s_per_lap']:.3f} s per lap.")
    table = pd.DataFrame([{"Driver": dr["code"], "Stint": s["stint"], "Tire": s["compound"].title(),
                           "Laps": f"{s['lap'][0]} to {s['lap'][-1]}", "n": s["n"], "s/lap": round(s["slope"], 3),
                           "95% CI": f"{s['lo']:+.3f} to {s['hi']:+.3f}",
                           "Flag": "under 8 laps, not in the driver mean" if s["small"] else ""}
                          for dr, w in zip((a, b), d["wear"]) for s in w["stints"]])
    st.dataframe(table, hide_index=True)


def duel_table(ds):
    return pd.DataFrame([{
        "Duel (A vs B)": f"{d['track']}: {d['drivers'][0]['code']} vs {d['drivers'][1]['code']}",
        "Segment": d["segment"], "Quali gap s": d["q_gap"],
        "A wear s/lap": round(d["wear"][0]["wear"], 3), "B wear s/lap": round(d["wear"][1]["wear"], 3),
        "A minus B": round(d["wear_diff"], 3), "z": round(d["z_wear"], 1),
        "Quali pos": f"P{d['grid'][0]} / P{d['grid'][1]}",
        "Finish": f"{finish(d['finish'][0])} / {finish(d['finish'][1])}",
        "Contrast": round(d["contrast"], 2), "Reason": d["why"]} for d in ds])


DEFAULT_DUEL = "barcelona-ver-hul"


def top_corners(deltas, n=2):
    big = sorted((c for c in deltas if c["kind"] == "corner"), key=lambda c: -abs(c["diff"]))[:n]
    return " and ".join(f"{c['name']} {signed(c['diff'])} s" for c in big)


def state_button(d, state):
    if state == "quali":
        return f"Qualifying · {d['segment']}, new Softs"
    s = d["states"][state]
    return f"{views.DUEL_STATES[state]} · {s['compound'].title()}, age {s['age']}"


def state_rule(d, state):
    if state == "quali":
        return (f"Each driver's grid-setting lap in the latest qualifying segment both set a time in "
                f"({d['segment']}).")
    s = d["states"][state]
    lo, hi = s["range"]
    return (f"Stint replay, opened at tire age {s['age']}: both drivers run every clean lap of their "
            f"{s['compound'].title()} stints at the shared tire ages {lo} to {hi}, back to back at the official lap "
            "times, with a lap counter and each driver's tire age. Inside a lap the car follows that driver's nearest "
            "recorded lap (Early, Mid or Late), scaled to the official time; the speed chart shows that recorded lap. "
            "Ages where either lap is a pit lap or a slow lap (3% over the driver's median: traffic or a safety car) "
            "are skipped and listed under the track. Early is the lowest shared age where both laps have usable car "
            "data (no gap of 2 s or more, lap length within 3%), Late the highest, Mid the one closest to halfway; "
            "the buttons in the replay jump between them.")


def state_sentence(d, state, s):
    """The evaluator line for one state: clock gap, fuel-corrected gap and where the time went."""
    a, b = s["drivers"]
    gap = s["gap"]
    faster = a["code"] if gap > 0 else b["code"]
    corners = f"The biggest corner-window differences, {b['code']} minus {a['code']}: {top_corners(s['corner_deltas'])}."
    if state == "quali":
        return (f"Qualifying ({d['segment']}): {a['code']} {a['lap_time']:.3f} s, {b['code']} {b['lap_time']:.3f} s, so "
                f"{faster} was {abs(gap):.3f} s faster. The corner windows ({signed(s['corner_sum'])} s) and straights "
                f"({signed(s['straight_sum'])} s) add up to that gap. {corners}")
    head = (f"{views.DUEL_STATES[state]}, {s['compound'].title()} tires at age {s['age']} for both: {a['code']}'s lap "
            f"{a['lap']} ({a['lap_time']:.3f} s) against {b['code']}'s lap {b['lap']} ({b['lap_time']:.3f} s), so "
            f"{faster} was {abs(gap):.3f} s faster on the clock.")
    if a["lap"] == b["lap"]:
        fuel = " Both laps are the same race lap, so they carried the same fuel and the fuel-corrected gap is the same."
    else:
        later, n, corr = a if a["lap"] > b["lap"] else b, abs(a["lap"] - b["lap"]), s["gap_corr"]
        fuel = (f" {later['code']}'s lap came {n} laps later, so it carried less fuel, worth "
                f"{abs(d['fuel_s_per_lap']) * n:.2f} s. Fuel-corrected, {a['code'] if corr > 0 else b['code']} was "
                f"{abs(corr):.3f} s faster.")
    return f"{head}{fuel} {corners}"


def replay_sentence(d):
    """The evaluator line for the stint replay: clock gap over the shared laps and the gap with fuel removed."""
    a, b = d["drivers"]
    steps = d["replay"]["steps"]
    clock = [sum(s["time"][i] for s in steps) for i in (0, 1)]
    corr = sum(s["corr"][1] - s["corr"][0] for s in steps)
    laps = [f"race laps {steps[0]['lap'][i]} to {steps[-1]['lap'][i]}" for i in (0, 1)]
    ahead = a["code"] if clock[1] > clock[0] else b["code"]
    return (f"Over the {len(steps)} shared laps, {a['code']} took {clock[0]:.3f} s and {b['code']} {clock[1]:.3f} s, so "
            f"{ahead} finishes the stint {abs(clock[1] - clock[0]):.3f} s ahead on the clock. {a['code']} ran these "
            f"tire ages on {laps[0]} and {b['code']} on {laps[1]}, so the clock gap includes the fuel difference. With "
            f"fuel removed, {a['code'] if corr > 0 else b['code']} is {abs(corr):.3f} s faster over the stint.")


def duels_tab():
    st.subheader("Duels: qualifying speed and race tire wear")
    st.write(DUEL_RULES)
    ds = views.duels()
    label = {i: f"{d['track']}: {d['drivers'][0]['code']} vs {d['drivers'][1]['code']} "
                f"({d['segment']}, {d['q_gap']:.3f} s)" + "".join(" · " + tag for tag in duel_tags(d))
             for i, d in enumerate(ds)}
    default = [d["id"] for d in ds].index(DEFAULT_DUEL)
    i = st.selectbox("Duel", list(label), index=default, format_func=label.get, key="duel")
    d = ds[i]
    a, b = d["drivers"]
    st.write(duel_sentence(d))
    st.caption(f"Picked for: {d['why']}." + (f" {d['note']}" if d["note"] else ""))

    state = st.segmented_control("Tire age", list(views.DUEL_STATES), default="quali", required=True,
                                 format_func=lambda k: state_button(d, k), key="duel_state")
    s = views.duel_state(d, state)
    st.caption(state_rule(d, state))
    if state != "quali":
        st.write(replay_sentence(d))
    st.write(state_sentence(d, state, s))
    payload = views.duel_payload(d, state)
    components.html(page(RACE_HTML, payload), height=890 if state == "quali" else 1240)

    with st.expander("All race stints of both drivers, fuel removed", expanded=state == "quali"):
        duel_wear_chart(d, state)
    wa, wb = d["wear"][0], d["wear"][1]
    st.write(f"Driver wear: {a['code']} {wa['wear']:.3f} s/lap (SE {wa['se']:.3f}), {b['code']} {wb['wear']:.3f} "
             f"s/lap (SE {wb['se']:.3f}), difference {signed(d['wear_diff'])} s/lap, z = {d['z_wear']:+.1f}.")

    st.markdown(f"**Time difference per corner window, {b['code']} minus {a['code']} (s)**")
    color_a, color_b = [dr["color"] for dr in payload["drivers"]]
    tiles([(c["name"], f"{signed(c['diff'])} s", f"{a['code'] if c['diff'] > 0 else b['code']} faster",
            color_a if c["diff"] > 0 else color_b)
           for c in s["corner_deltas"] if c["kind"] == "corner"])
    sectors = ""
    if None not in s["sector_gaps"]:
        sectors = (" Official sectors, " + f"{b['code']} minus {a['code']}: " +
                   ", ".join(f"S{k} {signed(g)} s" for k, g in enumerate(s["sector_gaps"], start=1)) + ".")
    st.write(f"Corner windows {signed(s['corner_sum'])} s + straights {signed(s['straight_sum'])} s = lap gap "
             f"{signed(s['gap'])} s. Clock time through each window (2% of the lap either side of the corner) on each "
             f"lap's own timestamps, so the windows and straights add up to the lap gap.{sectors} Positive means "
             f"{a['code']} was faster.")

    st.subheader("How the ten were chosen")
    st.write(DUEL_SELECTION)
    st.dataframe(duel_table(ds), hide_index=True)


def data_tab():
    st.subheader("Data and preparation")
    st.markdown("**Sources**")
    st.write("OpenF1 (no login) for six dry 2025 races: laps, stints, pit stops, car data (speed, throttle, about 3.7 "
             "samples a second) and positions. Pole laps come from OpenF1 qualifying sessions, and the session "
             "result names the pole lap. Corner positions come from the MultiViewer circuit API.")
    st.markdown("**One observation**")
    st.write("For the tire model, one row is one lap by one driver. For the paired fresh vs worn comparison, one row "
             "is one stint: its first clean lap while the tires are at most 5 laps old, and its last clean lap at least "
             "10 laps of tire age later.")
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
             "0 to 100%. A lap is dropped if its length is more than "
             "3% off the median or its data has a 2 s gap. That removed 2 laps. The pole lap sits on the same axis: "
             "its slowest points match the race laps within 0.1% of the lap on average.")
    st.markdown("**Missing values**")
    st.write("DistanceToDriverAhead is empty for 1,198 rows of the Monza qualifying data. They are all SAI and ANT, "
             "on whole laps, and the column is not used. analysis.ipynb counts them from the FastF1 cache.")


def analysis_tab():
    st.subheader("Analysis and modeling")
    st.info(NOTEBOOK_POINTER)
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
    sd = pd.read_csv(ROOT / "results" / "seed_noise.csv").groupby("race")["linear MAE"].std()
    st.write("Linear beats the compound-average baseline at every track. Polynomial and RBF gaps to linear are within "
             f"seed noise over 20 seeds, where linear MAE alone has a standard deviation of {sd.min():.3f} to "
             f"{sd.max():.3f} s. So there is no evidence "
             "that wear speeds up late in a stint. Dropping lap number shrinks Bahrain's tire slope from 0.105 to "
             "0.001 s/lap, so the fuel term is essential.")
    loro = pd.read_csv(ROOT / "results" / "leave_one_race_out.csv")
    st.markdown("**Leave one race out (s)**")
    st.dataframe(pd.DataFrame({"Held-out race": loro.race.map(views.TRACK_NAMES), "Test laps": loro["test laps"],
                               "Baseline MAE": loro["baseline MAE"].round(3), "Linear MAE": loro["linear MAE"].round(3),
                               "Poly MAE (degree 4)": loro["poly MAE"].round(3)}), hide_index=True)
    st.write(f"Linear MAE on a race the model never saw is {loro['linear MAE'].min():.2f} to "
             f"{loro['linear MAE'].max():.2f} s, against {split['linear MAE'].min():.2f} to "
             f"{split['linear MAE'].max():.2f} s within a race. Tracks differ in slope, so each race gets its own fit.")
    bah = views.combo("bahrain", "Medium")
    dsv = sum(s["dsv_raw"] for s in bah["segments"])
    st.markdown("**Corner losses, Bahrain Medium**")
    st.write(f"Per pair, the clock time through each corner window (2% of the lap either side) on the worn lap minus "
             f"the fresh lap. The window times add up to the official lap difference of {bah['lap_loss_raw']:.2f} s. "
             f"Integrating distance over speed instead gives {dsv:.2f} s, because sampling at 3.7 Hz misjudges time "
             "in slow corners. 95% intervals come from resampling stints 4,000 times, and p-values are "
             "Holm-corrected across corners.")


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
    st.markdown("**Fuel and tires move together**")
    r = bahrain_age_lap_corr()
    st.write(f"Tire age and lap number are correlated {r.min():.2f} to {r.max():.2f} at Bahrain (per compound, kept "
             "laps). The worn lap of a pair comes 14 to 29 "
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


TABS = {"Duels": duels_tab, "Data & preparation": data_tab,
        "Analysis & modeling": analysis_tab, "Limitations": limitations_tab}
for tab, render in zip(st.tabs(list(TABS)), TABS.values()):
    with tab:
        render()
