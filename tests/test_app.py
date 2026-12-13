import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
VIEWS = ROOT / "data" / "views"
APP = str(ROOT / "app.py")
HOME, DUELS, DATA, ANALYSIS, LIMITS = range(5)


def run_app():
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    return at


def frame(at, marker, tab=DUELS):
    return next(f.proto.srcdoc for f in at.tabs[tab].get("iframe") if marker in f.proto.srcdoc)


def frame_data(at, marker, tab=DUELS):
    return json.loads(frame(at, marker, tab).split("const DATA = ", 1)[1].split(";\n", 1)[0])


def test_app_loads_with_five_tabs():
    at = run_app()
    assert not at.exception
    assert at.title[0].value == "F1 Telemetry Explorer"
    assert [t.label for t in at.tabs] == ["Home", "Duels", "Data & preparation", "Analysis & modeling", "Limitations"]
    text = " ".join(m.value for m in at.markdown).lower()
    assert "tire tab" not in text and "tire analysis" not in text
    assert [s.label for s in at.tabs[DUELS].selectbox] == ["Duel"]
    assert at.expander[0].label == "New to F1 data? Key terms"
    assert "Lap %" in at.expander[0].markdown[0].value


def test_race_view_draws_with_the_shared_assets():
    at = run_app()
    root = Path(APP).parent
    track, chart = (root / "track_assets.js").read_text(), (root / "speed_chart.js").read_text()
    html = frame(at, 'id="winLbl"')
    assert track in html and chart in html and "__ASSETS__" not in html
    own = html.replace(track, "").replace(chart, "")
    assert "const LIVERIES" not in own and "function drawChart" not in own and "function seg" not in own
    assert "speedChart(" in own


def test_duels_open_on_ver_vs_hul_qualifying():
    at = run_app()
    duels = at.tabs[DUELS]
    assert duels.selectbox[0].format_func(duels.selectbox[0].value).startswith("Barcelona: VER vs HUL")
    tire_age = at.segmented_control(key="duel_state")
    assert tire_age.value == "quali"
    assert tire_age.formatted_values == ["Qualifying"]
    data = frame_data(at, 'id="winLbl"', DUELS)
    assert data["title"] == "Q1 laps" and [d["lap"] for d in data["drivers"]] == [72.798, 73.19]
    assert data["displayTitle"] == "Qualifying · Q1"
    text = " ".join(m.value for m in duels.expander[0].markdown)
    assert "The corner windows (+0.427 s) and straights (-0.035 s) add up to that gap" in text


def test_duels_hold_only_the_simulation():
    # wear chart, tiles, rules and the selection table moved to Analysis & modeling and Data & preparation
    duels = run_app().tabs[DUELS]
    assert len(duels.get("vega_lite_chart")) == 0 and len(duels.dataframe) == 0
    assert [item.label for item in duels.expander] == ["Replay details"]
    details = duels.expander[0]
    assert not details.proto.expanded
    assert list(duels.markdown) == list(details.markdown)
    assert list(duels.caption) == list(details.caption)
    text = details.markdown[0].value
    assert "Picked for" not in text and "Driver wear" not in text


def test_tire_age_states_open_the_stint_replay_at_their_age():
    at = run_app()
    for state, age in {"early": 1, "mid": 8, "late": 16}.items():
        at.segmented_control(key="duel_state").set_value(state).run()
        assert not at.exception
        data = frame_data(at, 'id="winLbl"', DUELS)
        assert data["title"] == "Stint replay · Medium, tire ages 1 to 16"
        assert data["displayTitle"] == "Stint replay"
        assert data["stint"]["start"] == age
        assert [[L["age"] for L in d["run"]] for d in data["drivers"]] == [list(range(1, 17))] * 2
        text = " ".join(m.value for m in at.tabs[DUELS].expander[0].markdown)
        assert text.startswith("The two cars were never on track together.") and "Over the 16 shared laps" in text
        assert "VER finishes the stint 41.978 s ahead" in text
        assert "With fuel removed, VER is 26.266 s faster over the stint." in text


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
    data_text = tab_text(at, DATA)
    assert "Chosen by rule from 1,029 same-race driver pairs" in data_text and "Early is the lowest shared age" in data_text
    assert data_text.count("picked for") == 10
    limits = [m.value for m in at.tabs[LIMITS].markdown]
    assert any(m.startswith("In 4 of 14 race and compound combinations") for m in limits)
    for case in ("Monza Medium", "Spielberg Medium", "Hungary Hard", "Zandvoort Medium"):
        assert any(m.startswith(case + ": model") for m in limits)


def tab_text(at, tab):
    return " ".join(m.value for m in at.tabs[tab].markdown) + " " + " ".join(m.value for m in at.tabs[tab].info)


def test_throttle_csv_holds_the_bahrain_medium_shift():
    t = pd.read_csv(VIEWS / "throttle_on.csv")
    assert list(t.columns) == ["race", "compound", "corner", "min_kmh", "n", "shift_m", "lo", "hi", "p", "p_holm"]
    assert ((t.lo <= t.shift_m) & (t.shift_m <= t.hi) & (t.p <= t.p_holm + 1e-5)).all()
    bah = t[(t.race == "bahrain") & (t.compound == "MEDIUM") & (t.p_holm < 0.05)]
    assert list(bah.corner) == ["T1-2", "T8", "T9-10", "T11", "T14-15"]
    assert (bah.shift_m.min(), bah.shift_m.max()) == (11.79, 16.81)


def test_limitations_numbers_come_from_the_committed_data():
    text = tab_text(run_app(), LIMITS)
    assert ("On Bahrain Mediums, worn laps reach full throttle 11.8 to 16.8 m later after 5 slow corners "
            "(T1-2, T8, T9-10, T11, T14-15; Holm-adjusted p below 0.05).") in text
    w = pd.read_csv(VIEWS / "window_sensitivity.csv").set_index("window_pct")
    assert (w.corner_sum_raw[1.0], w.corner_sum_raw[3.0], w.lap_loss_raw[2.0]) == (0.885, 1.12, 1.112)
    assert "At 1% or 3%, corners carry 0.89 or 1.12 of Bahrain's 1.11 s Medium clock loss." in text
    assert w.corner_sum_raw[2.0] + w.straight_sum_raw[2.0] == pytest.approx(w.lap_loss_raw[2.0], abs=0.001)
    assert "correlated 0.72 to 0.80 at Bahrain" in text
    assert "The two error ranges measure different setups." in text
    assert "tire_degradation.ipynb" in text


def tire_section():
    at = run_app()
    at.segmented_control(key="analysis_section").set_value("tire").run()
    assert not at.exception
    return at


def test_analysis_seed_noise_comes_from_the_seed_table():
    at = tire_section()
    noise = pd.read_csv(ROOT / "results" / "seed_noise.csv")
    assert noise.groupby("race").seed.nunique().eq(20).all()
    text = tab_text(at, ANALYSIS)
    split = pd.read_csv(ROOT / "results" / "stint_split.csv")
    sd = noise.groupby("race")["linear MAE"].std()
    assert f"standard deviation of {sd.min():.3f} to {sd.max():.3f} s" in text
    assert f"{split['scored laps'].sum():,} of {split['held-out laps'].sum():,} held-out laps" in text
    assert "tire_degradation.ipynb" in text
    assert "GPS" not in tab_text(at, DATA)


def test_missing_distance_count_matches_the_fastf1_cache():
    import f1_analysis as f1a
    tel = f1a.build_telemetry(f1a.get_laps(f1a.load_session(2025, "Italian Grand Prix", "Q")))
    gap = tel.DistanceToDriverAhead.isna()
    assert (gap.sum(), sorted(tel[gap].Driver.unique())) == (1198, ["ANT", "SAI"])
    text = tab_text(run_app(), DATA)
    assert f"empty for {gap.sum():,} rows" in text and "speed_analysis.ipynb counts them" in text


def test_analysis_opens_on_speed_with_numbers_from_the_speed_tables():
    import views
    at = run_app()
    assert at.segmented_control(key="analysis_section").value == "speed"
    analysis = at.tabs[ANALYSIS]
    assert len(analysis.get("vega_lite_chart")) == 3
    t = views.speed_tracks()
    text = tab_text(at, ANALYSIS)
    assert f"(r from {t.r_corner.max():+.2f} to {t.r_corner.min():+.2f})" in text
    assert "At all 6 tracks the drivers who carry more speed through the corners" in text
    assert "(r from -0.64 to -0.95)" in text and "r runs from -0.43 to +0.60" in text
    assert "speed_analysis.ipynb" in text and "Zandvoort keeps 15 of 19 laps" in " ".join(c.value for c in analysis.caption)
    assert "Corner windows +0.457 s + straights -0.289 s = lap gap +0.168 s (RUS minus PIA" in text


def test_any_two_drivers_tiles_follow_the_pick():
    at = run_app()
    at.selectbox(key="pair_track").set_value("monza").run()
    at.selectbox(key="pair_b_monza").set_value("LEC").run()
    text = tab_text(at, ANALYSIS)
    assert "Time difference per corner window and straight in lap order, LEC minus VER (s)" in text
    assert text.count("border-radius:8px") == len(__import__("views").segment_deltas("monza", "VER", "LEC"))


def test_tire_section_draws_the_charts_and_the_moved_wear_chart():
    at = tire_section()
    analysis = at.tabs[ANALYSIS]
    assert len(analysis.get("vega_lite_chart")) == 6
    text = tab_text(at, ANALYSIS)
    assert "from 0.010 s per lap of tire age at Monza to 0.105 s at Bahrain" in text
    assert "8 of 10 corner windows pass Holm" in text
    assert "inside the paired interval in 10 of 14" in text
    assert "Misses: Monza Medium, Spielberg Medium, Hungary Hard and Zandvoort Medium." in text
    assert "Driver wear: VER 0.166 s/lap" in text and analysis.dataframe[0].value.shape[0] > 0
    for race in ("bahrain", "monza"):
        at.selectbox(key="tire_race").set_value(race).run()
        assert not at.exception


def test_home_states_purpose_questions_and_computed_findings():
    text = tab_text(run_app(), HOME)
    assert "Who it's for:" in text and "What each tab does" in text
    assert "VER took pole from NOR by 0.077 s" in text and "speed trap 348 vs 345 km/h" in text
    assert "at all 6 tracks (r from -0.64 to -0.95)" in text
    assert "from 0.010 s (Monza) to" not in text and "0.010 s (Monza) to 0.105 s (Bahrain)" in text
    assert "inside the paired interval in 10 of 14" in text
    for tab in ["Duels", "Speed analysis", "Tire degradation", "Data & preparation", "Limitations"]:
        assert tab in text
