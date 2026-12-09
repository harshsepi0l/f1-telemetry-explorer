import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import corner_speed
import degradation
import race_data

APP = str(Path(__file__).resolve().parent.parent / "app.py")
DUELS, TIRES, DATA, ANALYSIS, LIMITS = range(5)


def run_app():
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    return at


def frame(at, marker, tab=TIRES):
    return next(f.proto.srcdoc for f in at.tabs[tab].get("iframe") if marker in f.proto.srcdoc)


def frame_data(at, marker, tab=TIRES):
    return json.loads(frame(at, marker, tab).split("const DATA = ", 1)[1].split(";\n", 1)[0])


def stint_data(at):
    return frame_data(at, 'id="lapBtns"')


def corner_data(at):
    return frame_data(at, 'id="strip"')


def test_app_loads_from_shipped_cache():
    at = run_app()
    assert not at.exception
    assert at.title[0].value == "F1 Telemetry Explorer"
    assert [t.label for t in at.tabs] == ["Duels", "Tire analysis", "Data & preparation", "Analysis & modeling",
                                          "Limitations"]
    assert [s.label for s in at.tabs[DUELS].selectbox] == ["Duel"]
    assert at.expander[0].label == "New to F1 data? Key terms"
    assert "Lap %" in at.expander[0].markdown[0].value


def test_same_driver_shows_warning():
    at = run_app()
    tires = at.tabs[TIRES]
    assert [s.label for s in tires.selectbox] == ["Race", "Compound", "Driver A", "Driver B"]
    tires.selectbox[3].set_value(tires.selectbox[2].value).run()
    assert not at.exception
    assert at.tabs[TIRES].warning[0].value == "Pick two different drivers to compare tire wear."


def test_tire_tab_defaults_to_medium():
    at = run_app()
    tires = at.tabs[TIRES]
    race, compound = tires.selectbox[:2]
    assert race.value == "monza"
    assert compound.value == "Medium"
    assert any(i.value.startswith("Keep in mind") for i in tires.info)
    assert tires.dataframe[-2].value.shape == (6, 5)


def test_barcelona_offers_only_compounds_with_curves():
    at = run_app()
    at.tabs[TIRES].selectbox[0].set_value("barcelona").run()
    assert not at.exception
    compound = at.tabs[TIRES].selectbox[1]
    assert compound.options == ["Soft", "Medium"]
    assert compound.value == "Medium"


def test_switching_race_updates_sentence():
    at = run_app()
    at.tabs[TIRES].selectbox[0].set_value("bahrain").run()
    assert not at.exception
    assert any("Bahrain (Sakhir)" in m.value and "0.105 s slower" in m.value for m in at.tabs[TIRES].markdown)
    at.tabs[TIRES].selectbox[1].set_value("Hard").run()
    assert not at.exception
    assert "Hard tires at Bahrain (Sakhir)" in [h.value for h in at.tabs[TIRES].subheader]


def test_stint_gap_is_the_sum_of_curve_differences():
    at = run_app()
    for race, expected in [("monza", 4.8), ("bahrain", 30.8)]:
        at.tabs[TIRES].selectbox[0].set_value(race).run()
        assert not at.exception
        data = stint_data(at)
        _, curve = degradation.tire_curve(race_data.clean(race), "MEDIUM")
        wear = np.interp(np.arange(1, 26), curve.tyre_age, curve.time_s) - np.interp(1, curve.tyre_age, curve.time_s)
        gap = sum(data["laps"][:25]) - 25 * data["base"]
        assert abs(gap - wear.sum()) < 0.01
        assert abs(gap - expected) < 0.05


def test_stint_options_stay_inside_the_curve():
    at = run_app()
    for race in race_data.RACES:
        at.tabs[TIRES].selectbox[0].set_value(race).run()
        for compound in at.tabs[TIRES].selectbox[1].options:
            at.tabs[TIRES].selectbox[1].set_value(compound).run()
            assert not at.exception
            data = stint_data(at)
            _, curve = degradation.tire_curve(race_data.clean(race), compound.upper())
            assert max(data["lapOptions"]) <= curve.tyre_age.max()
            assert len(data["laps"]) == max(data["lapOptions"])
            assert data["defaultLaps"] in data["lapOptions"]
            assert data["lapOptions"] == sorted(set(data["lapOptions"]))


def test_both_views_draw_with_the_shared_assets():
    at = run_app()
    root = Path(APP).parent
    track, chart = (root / "track_assets.js").read_text(), (root / "speed_chart.js").read_text()
    pages = [frame(at, 'id="winLbl"', DUELS), frame(at, 'id="lapBtns"'), frame(at, 'id="strip"')]
    for html in pages:
        assert track in html and chart in html
        own = html.replace(track, "").replace(chart, "")
        assert "__ASSETS__" not in html
        assert "const LIVERIES" not in own and "function drawChart" not in own and "function seg" not in own
        assert "speedChart(" in own


def test_stint_draws_the_modeled_gap_with_the_shared_chart():
    at = run_app()
    root = Path(APP).parent
    html = frame(at, 'id="lapBtns"')
    for js in ("track_assets.js", "speed_chart.js"):
        html = html.replace((root / js).read_text(), "")
    assert 'speedChart(document.querySelector(".chartwrap"), [gapSeries]' in html and 'y:"gap"' in html
    assert 'id="spark"' not in html
    data = stint_data(at)
    assert "speed" not in data and set(data["track"]) == {"t", "x", "y", "speed"}


def test_corner_view_reports_paired_corner_changes_with_ranges():
    at = run_app()
    at.tabs[TIRES].selectbox[0].set_value("bahrain").run()
    assert not at.exception
    data = corner_data(at)
    pairs = corner_speed.load("bahrain", "pairs")
    n = int((pairs.compound == "MEDIUM").sum())
    assert data["n"] == n
    assert [c["name"] for c in data["corners"]][:3] == ["1", "2", "3"]
    assert all(0 < c["pct"] < 100 for c in data["corners"])
    assert [d["code"] for d in data["drivers"]] == ["FRESH", "WORN"]
    assert data["drivers"][0]["dashed"] and not data["drivers"][1]["dashed"]
    for g in data["groups"]:
        assert g["n"] == n and g["lo"] <= g["mean"] <= g["hi"]
        assert g["drop"] == (g["hi"] < 0)
    assert any(g["drop"] for g in data["groups"])
    text = [m.value for m in at.tabs[TIRES].markdown]
    assert any(t.startswith("Worn Medium tires cost the most speed at T") for t in text)
    assert any("quicker from lighter fuel alone" in t for t in text)


def test_wear_slopes_match_a_direct_fit():
    at = run_app()
    at.tabs[TIRES].selectbox[0].set_value("bahrain").run()
    assert not at.exception
    tires = at.tabs[TIRES]
    assert [s.value for s in tires.selectbox[2:]] == [81, 4]
    table = tires.dataframe[0].value.set_index("Stint")
    df = race_data.clean("bahrain")
    laps = df[race_data.kept(df)]
    fuel = pd.read_csv(Path(APP).parent / "results" / "stint_split.csv").set_index("race").round(3).loc[
        "bahrain", "fuel s/lap"]
    for driver, code in ((81, "PIA"), (4, "NOR")):
        for stint, g in laps[laps.driver == driver].groupby("stint_number"):
            corrected = g.lap_time_s - fuel * (g.lap_number - 1)
            slope = np.polyfit(g.tyre_age, corrected, 1)[0]
            assert table.loc[stint, f"{code} s per lap"] == round(slope, 3)
    assert any(m.label == "Model, Bahrain (Sakhir), all drivers" and m.value == "0.105 s per lap"
               for m in tires.metric)


def test_tire_tab_shows_paired_corner_losses():
    at = run_app()
    at.tabs[TIRES].selectbox[0].set_value("bahrain").run()
    assert not at.exception
    text = " ".join(m.value for m in at.tabs[TIRES].markdown)
    assert "Fuel-corrected +2.118 s, 95% CI 1.672 to 2.540" in text and "inside the CI" in text
    assert "Grip ceiling: the pole lap (PIA" in text
    assert "T13" in text and "passes Holm" in text


def test_duels_open_on_ver_vs_hul_qualifying():
    at = run_app()
    duels = at.tabs[DUELS]
    assert duels.selectbox[0].format_func(duels.selectbox[0].value).startswith("Barcelona: VER vs HUL")
    tire_age = at.segmented_control(key="duel_state")
    assert tire_age.value == "quali"
    assert tire_age.formatted_values == ["Qualifying · Q1, new Softs"]
    data = frame_data(at, 'id="winLbl"', DUELS)
    assert data["title"] == "Q1 laps" and [d["lap"] for d in data["drivers"]] == [72.798, 73.19]
    assert any(i.value.startswith("Qualifying uses new Softs, no race lap") for i in duels.info)
    text = " ".join(m.value for m in duels.markdown)
    assert "Race wear (fuel-corrected OLS slope" in text and "Corner windows +0.427 s + straights -0.035 s" in text
    assert duels.dataframe[1].value.shape[0] == 10


def test_tire_age_states_open_the_stint_replay_at_their_age():
    at = run_app()
    expected = {"early": (1, "Fuel-corrected, VER was 2.265 s faster"),
                "mid": (8, "Fuel-corrected, VER was 1.674 s faster"),
                "late": (16, "Fuel-corrected, VER was 0.388 s faster")}
    for state, (age, line) in expected.items():
        at.segmented_control(key="duel_state").set_value(state).run()
        assert not at.exception
        data = frame_data(at, 'id="winLbl"', DUELS)
        assert data["title"] == "Stint replay · Medium, tire ages 1 to 16"
        assert data["stint"]["start"] == age
        assert [[L["age"] for L in d["run"]] for d in data["drivers"]] == [list(range(1, 17))] * 2
        text = " ".join(m.value for m in at.tabs[DUELS].markdown)
        assert f"Medium tires at age {age} for both" in text and "VER's lap came 20 laps later" in text and line in text
        assert "Over the 16 shared laps" in text and "the clock gap includes the fuel difference" in text
        assert not any(i.value.startswith("Qualifying uses new Softs") for i in at.tabs[DUELS].info)


def test_every_duel_renders_in_every_state():
    at = run_app()
    box = at.tabs[DUELS].selectbox[0]
    for i in range(len(box.options)):
        at.tabs[DUELS].selectbox[0].set_value(i).run()
        for state in ("quali", "early", "mid", "late"):
            at.segmented_control(key="duel_state").set_value(state).run()
            assert not at.exception
            assert len(frame_data(at, 'id="winLbl"', DUELS)["drivers"]) == 2


def test_evaluator_tabs_show_their_tables():
    at = run_app()
    data = at.tabs[DATA].dataframe[0].value.set_index("Race")
    assert data.loc["Monza", "Raw laps"] == 976 and data.loc["Zandvoort", "Slow laps dropped"] == 218
    analysis = at.tabs[ANALYSIS]
    assert [d.value.shape[0] for d in analysis.dataframe] == [6, 6]
    limits = [m.value for m in at.tabs[LIMITS].markdown]
    assert any(m.startswith("In 4 of 14 race and compound combinations") for m in limits)
    for case in ("Monza Medium", "Spielberg Medium", "Hungary Hard", "Zandvoort Medium"):
        assert any(m.startswith(case + ": model") for m in limits)
    assert at.tabs[TIRES].dataframe[-1].value.shape == (14, 10)
