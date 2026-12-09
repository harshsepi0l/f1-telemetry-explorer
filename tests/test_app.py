import json
import sys
from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import degradation
import race_data

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def run_app():
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    return at


def stint_data(at):
    html = at.tabs[1].get("iframe")[0].proto.srcdoc
    return json.loads(html.split("const DATA = ", 1)[1].split(";\n", 1)[0])


def test_app_loads_from_shipped_cache():
    at = run_app()
    assert not at.exception
    assert at.title[0].value == "F1 Telemetry Explorer"
    assert [t.label for t in at.tabs] == ["Qualifying lap", "Tire degradation"]
    qualifying = at.tabs[0]
    assert [s.label for s in qualifying.selectbox] == ["Driver 1", "Driver 2"]
    assert at.expander[0].label == "New to F1 data? Key terms"
    assert "Lap %" in at.expander[0].markdown[0].value
    assert any(i.value.startswith("Keep in mind") for i in qualifying.info)
    assert "Lap and sector times (s)" in [h.value for h in qualifying.subheader]
    times = qualifying.dataframe[0].value
    assert list(times.index) == ["Lap", "Sector 1", "Sector 2", "Sector 3"]
    assert times.shape[1] == 2


def test_same_driver_shows_warning():
    at = run_app()
    qualifying = at.tabs[0]
    qualifying.selectbox[1].set_value(qualifying.selectbox[0].value).run()
    assert not at.exception
    assert at.warning[0].value == "Pick two different drivers."
    assert [s.label for s in at.tabs[1].selectbox] == ["Race", "Compound"]


def test_tire_tab_defaults_to_medium():
    at = run_app()
    tires = at.tabs[1]
    race, compound = tires.selectbox
    assert race.value == "monza"
    assert compound.value == "Medium"
    assert any(i.value.startswith("Keep in mind") for i in tires.info)
    assert tires.dataframe[0].value.shape == (6, 5)


def test_barcelona_offers_only_compounds_with_curves():
    at = run_app()
    at.tabs[1].selectbox[0].set_value("barcelona").run()
    assert not at.exception
    compound = at.tabs[1].selectbox[1]
    assert compound.options == ["Soft", "Medium"]
    assert compound.value == "Medium"


def test_switching_race_updates_sentence():
    at = run_app()
    at.tabs[1].selectbox[0].set_value("bahrain").run()
    assert not at.exception
    assert any("Bahrain (Sakhir)" in m.value and "0.105 s slower" in m.value for m in at.tabs[1].markdown)
    at.tabs[1].selectbox[1].set_value("Hard").run()
    assert not at.exception
    assert "Hard tires at Bahrain (Sakhir)" in [h.value for h in at.tabs[1].subheader]


def test_stint_gap_is_the_sum_of_curve_differences():
    at = run_app()
    for race, expected in [("monza", 4.8), ("bahrain", 30.8)]:
        at.tabs[1].selectbox[0].set_value(race).run()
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
        at.tabs[1].selectbox[0].set_value(race).run()
        for compound in at.tabs[1].selectbox[1].options:
            at.tabs[1].selectbox[1].set_value(compound).run()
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
    for tab in at.tabs:
        html = tab.get("iframe")[0].proto.srcdoc
        assert track in html and chart in html
        own = html.replace(track, "").replace(chart, "")
        assert "__ASSETS__" not in html
        assert "const LIVERIES" not in own and "function drawChart" not in own and "function seg" not in own
        assert "speedChart(" in own


def test_stint_speed_chart_gets_two_recorded_laps():
    at = run_app()
    for race, compound, laps in [("bahrain", "Medium", (36, 57)), ("bahrain", "Hard", (29, 57))]:
        at.tabs[1].selectbox[0].set_value(race).run()
        at.tabs[1].selectbox[1].set_value(compound).run()
        assert not at.exception
        data = stint_data(at)
        fresh, worn = data["speed"]["drivers"]
        for trace in (fresh, worn):
            tel = trace["tel"]
            assert len({len(v) for v in tel.values()}) == 1 and len(tel["pct"]) > 200
            assert np.all(np.diff(tel["pct"]) >= 0) and 0 <= tel["pct"][0] < 2 and 98 < tel["pct"][-1] <= 100
            assert 250 < max(tel["speed"]) < 360 and min(tel["speed"]) > 40
        assert int(fresh["code"].split()[1]) < int(worn["code"].split()[1])
        assert f"lap {laps[0]} on tires" in data["speed"]["label"] and f"lap {laps[1]} on tires" in data["speed"]["label"]
        assert data["track"]["pct"][0] == 0 and data["track"]["pct"][-1] == 100
    assert data["speed"]["label"].startswith("Car 81 ran no Hard stint here, so these are car 31 OCO's laps.")
