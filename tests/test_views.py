import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import race_data
import views

COMBOS = views.combos()


def test_every_race_has_paired_stints():
    assert {race for race, _ in COMBOS} == set(views.TRACK_NAMES)
    assert len(COMBOS) == 14
    assert ("bahrain", "Medium") in COMBOS and ("barcelona", "Hard") not in COMBOS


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
    assert all(0 < c["pct"] < 100 for c in data["corners"])
    assert [z["n"] for z in data["drs"]] == list(range(1, len(data["drs"]) + 1))
    assert len(data["drs"]) >= 2
    # every zone is drawn as a stretch of track, zone 1 being the one over the start/finish line
    assert all(len(p) >= 2 for z in data["drs"] for p in z["paths"])
    assert data["drs"][0]["pct"][0][0] > 50 or data["drs"][0]["pct"][0][0] == 0
    # corner windows plus straights add up to the qualifying gap
    assert duel["corner_sum"] + duel["straight_sum"] == pytest.approx(duel["q_gap"], abs=0.01)
    corners = sum(c["diff"] for c in duel["corner_deltas"] if c["kind"] == "corner")
    assert corners == pytest.approx(duel["corner_sum"], abs=0.002)


def test_model_misses_the_paired_ci_in_four_combinations():
    missed = {(v["race"], v["compound"]) for v in views.paired_data()["combos"].values() if not views.model_in_ci(v)}
    assert missed == {("monza", "MEDIUM"), ("spielberg", "MEDIUM"), ("hungary", "HARD"), ("zandvoort", "MEDIUM")}


@pytest.mark.parametrize("race,compound", COMBOS)
def test_corner_tiles_carry_their_interval(race, compound):
    tiles = views.corner_tiles(views.combo(race, compound))
    assert tiles and all(t["lo"] <= t["s"] <= t["hi"] for t in tiles)


STATES = [(d, s) for d in views.duels() for s in views.DUEL_STATES]


def test_every_duel_has_four_states_ending_on_qualifying_by_default():
    assert list(views.DUEL_STATES) == ["quali", "early", "mid", "late"]
    for duel in views.duels():
        assert list(duel["states"]) == ["early", "mid", "late"]
        assert views.duel_payload(duel) == views.duel_payload(duel, "quali")


@pytest.mark.parametrize("duel", views.duels(), ids=lambda d: d["id"])
def test_stint_states_put_both_drivers_on_the_same_tire_age(duel):
    df = race_data.clean(duel["race"]).set_index(["driver", "lap_number"])
    ages = []
    for state in ("early", "mid", "late"):
        s = views.duel_state(duel, state)
        a, b = s["drivers"]
        assert a["age"] == b["age"] == s["age"]
        assert a["compound"] == b["compound"] == s["compound"]
        lo, hi = s["range"]
        assert lo <= s["age"] <= hi
        for lap in (a, b):  # a kept race lap of that tire age, in the stint the state names
            row = df.loc[(lap["number"], lap["lap"])]
            assert row.drop_reason == "" and row.tyre_age == lap["age"] and row.stint_number == lap["stint"]
            assert row.lap_time_s == pytest.approx(lap["lap_time"], abs=0.001)
        ages.append(s["age"])
    assert ages[0] < ages[1] < ages[2]


@pytest.mark.parametrize("duel,state", STATES, ids=lambda x: x if isinstance(x, str) else x["id"])
def test_corner_windows_and_straights_add_up_to_the_lap_gap(duel, state):
    s = views.duel_state(duel, state)
    a, b = s["drivers"]
    assert s["gap"] == pytest.approx(b["lap_time"] - a["lap_time"], abs=0.002)
    assert s["corner_sum"] + s["straight_sum"] == pytest.approx(s["gap"], abs=0.005)
    assert sum(c["diff"] for c in s["corner_deltas"] if c["kind"] == "corner") == pytest.approx(s["corner_sum"], abs=0.002)


@pytest.mark.parametrize("duel,state", STATES, ids=lambda x: x if isinstance(x, str) else x["id"])
def test_each_state_swaps_only_the_cars(duel, state):
    quali, data = views.duel_payload(duel), views.duel_payload(duel, state)
    assert {k: v for k, v in data.items() if k not in ("drivers", "title", "stint")} == \
        {k: v for k, v in quali.items() if k not in ("drivers", "title")}
    assert [d["code"] for d in data["drivers"]] == [d["code"] for d in duel["drivers"]]
    assert [d["color"] for d in data["drivers"]] == [d["color"] for d in quali["drivers"]]
    refs = [dr for dr in data["drivers"]] if state == "quali" else [r for dr in data["drivers"] for r in dr["refs"]]
    for ref in refs:
        t = ref["pos"]["t"]
        assert len(ref["pos"]["x"]) == len(t) > 200 and t == sorted(t)
        assert 0 <= ref["tel"]["pct"][0] and ref["tel"]["pct"][-1] <= 100
    if state == "quali":
        s = views.duel_state(duel, state)
        assert [d["lap"] for d in data["drivers"]] == [d["lap_time"] for d in s["drivers"]] and "stint" not in data


@pytest.mark.parametrize("duel,state", [(d, s) for d, s in STATES if s != "quali"],
                         ids=lambda x: x if isinstance(x, str) else x["id"])
def test_stint_replay_payload_runs_the_replay_laps(duel, state):
    data = views.duel_payload(duel, state)
    r, st = duel["replay"], data["stint"]
    lo, hi = r["range"]
    assert data["title"] == f"Stint replay · {r['compound'].title()}, tire ages {lo} to {hi}"
    assert st["start"] == duel["states"][state]["age"]
    assert [s["age"] for s in st["skipped"]] == [s["age"] for s in r["skipped"]]
    for i, dr in enumerate(data["drivers"]):
        assert [L["age"] for L in dr["run"]] == [s["age"] for s in r["steps"]]
        assert [L["time"] for L in dr["run"]] == [s["time"][i] for s in r["steps"]]
        # the replay clock for this driver is the sum of its official lap times
        assert dr["lap"] == pytest.approx(sum(s["time"][i] for s in r["steps"]), abs=0.002)
        ref_ages = [ref["age"] for ref in dr["refs"]]
        assert ref_ages == sorted({duel["states"][k]["drivers"][i]["age"] for k in ("early", "mid", "late")})
        for L in dr["run"]:  # each lap is drawn from the recorded lap nearest in tire age
            assert abs(ref_ages[L["ref"]] - L["age"]) == min(abs(a - L["age"]) for a in ref_ages)
        w = st["wear"][i]
        assert w["fit"]["age"] == w["model"]["age"] == [lo, hi + 1]
        assert w["fit"]["time"][1] - w["fit"]["time"][0] == pytest.approx(w["slope"] * (hi + 1 - lo), abs=0.01)


@pytest.mark.parametrize("duel,state", [(d, s) for d, s in STATES if s != "quali"],
                         ids=lambda x: x if isinstance(x, str) else x["id"])
def test_stint_laps_join_into_one_paged_speed_axis(duel, state):
    # race.html plots lap k of the run at k * 100 + % of lap from the recorded lap it is drawn from, so every
    # lap's trace has to cover the lap once, in order, for the chart to page laps 1..N without overlaps
    data = views.duel_payload(duel, state)
    for dr in data["drivers"]:
        x = [k * 100 + p for k, L in enumerate(dr["run"]) for p in dr["refs"][L["ref"]]["tel"]["pct"]]
        assert all(b > a for a, b in zip(x, x[1:]))
        assert 0 <= x[0] < 2 and len(dr["run"]) * 100 - 2 < x[-1] <= len(dr["run"]) * 100
        for ref in dr["refs"]:
            n = len(ref["tel"]["pct"])
            assert all(len(ref["tel"][k]) == n for k in ("speed", "throttle", "gear"))
            assert len(ref["tel"]["drs"]) in (0, n)


@pytest.mark.parametrize("duel", views.duels(), ids=lambda d: d["id"])
def test_stint_replay_runs_kept_laps_of_the_shared_stint(duel):
    r = duel["replay"]
    df = race_data.clean(duel["race"]).set_index(["driver", "lap_number"])
    lo, hi = r["range"]
    ages = [s["age"] for s in r["steps"]]
    assert ages == sorted(set(ages)) and len(ages) >= 15
    # every age of the shared range is either run or skipped with a drop reason
    assert sorted(ages + [s["age"] for s in r["skipped"]]) == list(range(lo, hi + 1))
    for sk in r["skipped"]:
        assert sk["drops"] and all(why for _, why in sk["drops"])
    early = views.duel_state(duel, "early")
    for i, dr in enumerate(duel["drivers"]):
        stint = early["drivers"][i]["stint"]
        wear = next(s for s in duel["wear"][i]["stints"] if s["stint"] == stint)
        corr = dict(zip(wear["age"], wear["time"]))
        for s in r["steps"]:
            row = df.loc[(dr["number"], s["lap"][i])]
            assert row.drop_reason == "" and row.tyre_age == s["age"] and row.stint_number == stint
            assert row.compound == r["compound"] == early["compound"]
            assert row.lap_time_s == pytest.approx(s["time"][i], abs=0.001)
            assert corr[s["age"]] == pytest.approx(s["corr"][i], abs=0.001)
    # the Early, Mid and Late recorded laps are laps of the replay
    for state in ("early", "mid", "late"):
        st = views.duel_state(duel, state)
        step = next(s for s in r["steps"] if s["age"] == st["age"])
        assert step["lap"] == [d["lap"] for d in st["drivers"]]


def test_replay_marks_the_stop_right_after_the_run():
    pits = {d["id"]: views.duel_payload(d, "late")["stint"]["pits"] for d in views.duels()}
    ver, hul = pits["barcelona-ver-hul"]
    assert ver == {"lap": 47, "age": 17, "next": True, "stop": 2.4, "lane": 21.8, "compound": "SOFT"}
    assert hul["next"] is False and hul["age"] == 35          # stays out past the replay: no garage visit
    assert pits["hungary-lec-nor"] == [None, None]            # both run to the flag
    assert sorted(i for i, p in pits.items() if any(x and x["next"] for x in p)) == [
        "barcelona-alb-sai", "barcelona-ver-hul", "spielberg-rus-gas", "zandvoort-nor-tsu"]


@pytest.mark.parametrize("duel", views.duels(), ids=lambda d: d["id"])
def test_tire_fade_covers_the_track_and_every_race_lap(duel):
    data = views.duel_payload(duel, "mid")
    fade = data["stint"]["fade"]
    assert len(fade["seg"]) == len(data["track"]) and set(fade["seg"]) <= set(range(len(fade["segs"])))
    assert len(set(fade["seg"])) >= len(fade["segs"]) - 1  # a straight shorter than the point spacing gets none
    clean = race_data.clean(duel["race"])
    for i, (dr, laps) in enumerate(zip(data["drivers"], fade["laps"])):
        mine = clean[(clean.driver == duel["drivers"][i]["number"]) & clean.stint_number.notna()].sort_values("lap_number")
        assert [e["lap"] for e in laps] == mine.lap_number.tolist()
        for e in laps:
            assert ("loss" in e) == (e["why"] == "") and len(e.get("loss", fade["segs"])) == len(fade["segs"])
        first = {}
        for e in laps:  # the first measured lap on each set of tires is the zero
            if "loss" in e and first.setdefault(e["stint"], e["lap"]) == e["lap"]:
                assert e["loss"] == [0] * len(fade["segs"])
        # the replay runs kept laps, so a run lap is unmeasured only when its car data is broken (duel_states.py)
        run = {r["lap"] for r in dr["run"]}
        assert {e["why"] for e in laps if e["lap"] in run and "loss" not in e} <= {"bad_data"}
