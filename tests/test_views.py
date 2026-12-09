import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import views

COMBOS = views.combos()


def test_every_race_has_a_home_view():
    assert {race for race, _ in COMBOS} == set(views.TRACK_NAMES)
    assert len(COMBOS) == 14


@pytest.mark.parametrize("race,compound", COMBOS)
def test_home_cars_replay_the_recorded_lap_times(race, compound):
    comp, data = views.combo(race, compound), views.home_payload(race, compound)
    pole, fresh, worn = data["drivers"]
    assert pole["lap"] == pytest.approx(comp["quali"]["lap"], abs=0.002)
    assert fresh["lap"] == pytest.approx(comp["fresh_time"], abs=0.01)
    assert worn["lap"] == pytest.approx(comp["worn_time"], abs=0.01)
    for car in (fresh, worn):
        t = np.array(car["pos"]["t"])
        assert t[0] == 0 and np.all(np.diff(t) > 0)
        assert len(car["pos"]["x"]) == len(t) == len(car["tel"]["pct"])
    assert len({pole["side"], fresh["side"], worn["side"]}) == 3


@pytest.mark.parametrize("race,compound", COMBOS)
def test_home_loss_follows_the_lap_and_closes_on_the_clock_loss(race, compound):
    comp, data = views.combo(race, compound), views.home_payload(race, compound)
    clock = data["loss"]["series"][0]["tel"]
    assert clock["pct"][0] == 0 and clock["pct"][-1] == 100
    assert clock["s"][-1] == pytest.approx(comp["lap_loss_raw"], abs=0.01)
    # the cumulative loss at each corner window's end equals the windows' summed clock losses up to there
    first = next(s for s in comp["segments"] if s["kind"] == "corner")
    end = first["ranges"][0][1]
    start = first["ranges"][0][0]
    before = np.interp(start, clock["pct"], clock["s"])
    assert np.interp(end, clock["pct"], clock["s"]) - before == pytest.approx(first["loss_raw"], abs=0.01)
    assert data["loss"]["fuelCorrected"] == comp["lap_loss"]


def test_home_toggles_reach_the_page():
    on, off = views.home_payload("bahrain", "Medium"), views.home_payload("bahrain", "Medium", False, False)
    assert on["showSpeed"] and on["showLoss"] and not off["showSpeed"] and not off["showLoss"]


@pytest.mark.parametrize("race", list(views.TRACK_NAMES))
def test_home_track_has_numbered_corners_and_drs_zones(race):
    compound = next(c for r, c in COMBOS if r == race)
    data = views.home_payload(race, compound)
    assert [c["name"] for c in data["corners"]] == list(views.circuit(race).name)
    assert all(0 < c["pct"] < 100 for c in data["corners"])
    assert [z["n"] for z in data["drs"]] == list(range(1, len(data["drs"]) + 1))
    assert len(data["drs"]) >= 2
    # every zone is drawn as a stretch of track, zone 1 being the one over the start/finish line
    assert all(len(p) >= 2 for z in data["drs"] for p in z["paths"])
    assert data["drs"][0]["pct"][0][0] > 50 or data["drs"][0]["pct"][0][0] == 0


def test_pct_spans_join_zones_over_the_line_in_both_formats():
    assert views.pct_spans([[0.0, 10.75], [18.5, 25.75], [97.5, 100.0]]) == \
        [[(97.5, 100.0), (0.0, 10.75)], [(18.5, 25.75)]]
    assert views.pct_spans([[18.25, 24.75], [97.75, 110.75]]) == [[(97.75, 100.0), (0.0, 10.75)], [(18.25, 24.75)]]
    assert views.pct_spans([[0.0, 13.25], [53.0, 65.75]]) == [[(0.0, 13.25)], [(53.0, 65.75)]]


def test_ten_duels_cover_every_race():
    ds = views.duels()
    assert len(ds) == 10
    assert {d["race"] for d in ds} == set(views.TRACK_NAMES)


@pytest.mark.parametrize("duel", views.duels(), ids=lambda d: d["id"])
def test_duel_payload_is_a_two_driver_race_view(duel):
    data = views.duel_payload(duel)
    a, b = data["drivers"]
    assert data["place"] == duel["track"] and data["title"] == f"{duel['segment']} laps"
    assert b["lap"] - a["lap"] == pytest.approx(duel["q_gap"], abs=0.001)
    assert b["dashed"] == duel["teammates"] and (b["color"] != duel["drivers"][1]["color"]) == duel["teammates"]
    for dr in (a, b):
        assert set(dr["tel"]) == {"t", "pct", "speed", "throttle", "gear", "drs"}
        assert len(dr["pos"]["x"]) == len(dr["pos"]["t"])
    assert [c["name"] for c in data["corners"]] == list(views.circuit(duel["race"]).name)
    assert len(data["drs"]) >= 2
    # corner windows plus straights add up to the qualifying gap
    assert duel["corner_sum"] + duel["straight_sum"] == pytest.approx(duel["q_gap"], abs=0.01)
    corners = sum(c["diff"] for c in duel["corner_deltas"] if c["kind"] == "corner")
    assert corners == pytest.approx(duel["corner_sum"], abs=0.002)


def test_model_misses_the_paired_ci_in_four_combinations():
    missed = {(v["race"], v["compound"]) for v in views.home_data()["combos"].values() if not views.model_in_ci(v)}
    assert missed == {("monza", "MEDIUM"), ("spielberg", "MEDIUM"), ("hungary", "HARD"), ("zandvoort", "MEDIUM")}


@pytest.mark.parametrize("race,compound", COMBOS)
def test_corner_tiles_carry_their_interval(race, compound):
    tiles = views.corner_tiles(views.combo(race, compound))
    assert tiles and all(t["lo"] <= t["s"] <= t["hi"] for t in tiles)
