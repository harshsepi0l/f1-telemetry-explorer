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
    assert [s.label for s in at.selectbox] == ["Driver 1", "Driver 2"]
    assert at.expander[0].label == "New to F1 data? Key terms"
    assert "Lap %" in at.expander[0].markdown[0].value
    assert any(i.value.startswith("Keep in mind") for i in at.info)
    assert "Lap and sector times (s)" in [h.value for h in at.subheader]
    times = at.dataframe[0].value
    assert list(times.index) == ["Lap", "Sector 1", "Sector 2", "Sector 3"]
    assert times.shape[1] == 2


def test_same_driver_shows_warning():
    at = run_app()
    at.selectbox[1].set_value(at.selectbox[0].value).run()
    assert not at.exception
    assert at.warning[0].value == "Pick two different drivers."
