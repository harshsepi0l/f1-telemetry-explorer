import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")
DUELS, DATA, ANALYSIS, LIMITS = range(4)


def run_app():
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    return at


def frame(at, marker, tab=DUELS):
    return next(f.proto.srcdoc for f in at.tabs[tab].get("iframe") if marker in f.proto.srcdoc)


def frame_data(at, marker, tab=DUELS):
    return json.loads(frame(at, marker, tab).split("const DATA = ", 1)[1].split(";\n", 1)[0])


def test_app_loads_with_four_tabs():
    at = run_app()
    assert not at.exception
    assert at.title[0].value == "F1 Telemetry Explorer"
    assert [t.label for t in at.tabs] == ["Duels", "Data & preparation", "Analysis & modeling", "Limitations"]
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
