from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def run_app():
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    return at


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
