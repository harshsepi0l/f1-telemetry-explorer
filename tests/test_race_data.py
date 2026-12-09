import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import race_data


def test_registry_has_six_races():
    assert list(race_data.RACES) == ["monza", "bahrain", "barcelona", "spielberg", "hungary", "zandvoort"]


def test_every_race_file_is_saved():
    for race in race_data.RACES:
        for name in ["laps", "stints", "pits", "track"]:
            assert race_data.path(race, name).stat().st_size > 0


def test_monza_raw_counts():
    laps, stints, pits = race_data.load_raw("monza")
    assert (len(laps), len(stints), len(pits)) == (976, 39, 19)


def test_fetch_skips_existing_files(monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("fetch hit the network")

    monkeypatch.setattr(urllib.request, "urlopen", no_network)
    race_data.fetch("monza")


def test_kept_laps_and_stints_match_homework():
    for race, expected in [("monza", (910, 37)), ("bahrain", (970, 61))]:
        kept = race_data.clean(race).query("drop_reason == ''")
        assert (len(kept), kept.stint.nunique()) == expected


def test_one_row_per_raw_lap_with_known_reason():
    df = race_data.clean("monza")
    assert len(df) == 976
    assert not df.duplicated(["driver", "lap_number"]).any()
    assert set(df.drop_reason) <= {""} | set(race_data.DROP_RULES)


def test_rel_time_only_on_kept_laps():
    df = race_data.clean("monza")
    assert (df.rel_time.isna() == (df.drop_reason != "")).all()
    assert df.groupby("driver").rel_time.mean().abs().max() < 1e-9


def test_every_race_has_a_reference_lap_outline():
    for race in race_data.RACES:
        pts, ref = race_data.load_track(race)
        assert 200 < len(pts) < 600
        assert pts.t.is_monotonic_increasing
        assert pts.t.max() <= ref["duration"]
        assert ref["driver"] == 81


def test_every_curve_compound_has_a_fresh_and_a_worn_lap_from_one_stint():
    for race in race_data.RACES:
        df = race_data.clean(race).set_index(["driver", "lap_number"])
        for compound in race_data.curve_compounds(race):
            (fresh, a), (worn, b) = race_data.load_speed(race, compound)
            rows = df.loc[[(fresh.driver_number, fresh.lap_number), (worn.driver_number, worn.lap_number)]]
            assert (rows.drop_reason == "").all() and (rows.compound == compound).all()
            assert rows.stint.nunique() == 1
            stint = df[(df.stint == rows.stint.iloc[0]) & (df.drop_reason == "")]
            assert (fresh.tyre_age, worn.tyre_age) == (stint.tyre_age.min(), stint.tyre_age.max())
            for lap, tel in [(fresh, a), (worn, b)]:
                assert tel.t.is_monotonic_increasing and tel.t.max() <= lap.lap_duration
                assert tel.pct.is_monotonic_increasing and tel.pct.iloc[-1] <= 100


def test_reference_lap_is_the_median_lap():
    assert race_data.load_track("bahrain")[1] == {"driver": 81, "lap": 2, "duration": 97.492}
    assert race_data.load_track("monza")[1] == {"driver": 81, "lap": 30, "duration": 82.92}
