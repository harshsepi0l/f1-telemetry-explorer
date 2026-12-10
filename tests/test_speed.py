import numpy as np
import pandas as pd
import pytest
from scipy import stats

import views

ALL = pd.read_csv(views.VIEWS_DIR / "quali_speed.csv")
SEGS = pd.read_csv(views.VIEWS_DIR / "quali_segments.csv")


def test_each_track_keeps_its_usable_grid_setting_laps():
    assert (ALL.grid_time - ALL.lap_time).abs().max() <= 0.002
    median = ALL.groupby("race").length_m.transform("median")
    usable = ((ALL.length_m / median - 1).abs() <= 0.03) & (ALL.max_gap_s < 2)
    assert (usable == ALL.ok).all()
    n = ALL.groupby("race").ok.agg(["size", "sum"])
    assert n.loc["zandvoort"].tolist() == [19, 15]
    assert (n.drop("zandvoort")["sum"] == 20).all()
    assert ALL[ALL.pos == 1].ok.all()


def test_corner_windows_and_straights_add_up_to_each_lap():
    assert np.allclose(ALL.corner_time + ALL.straight_time, ALL.lap_time, atol=1e-3)
    by_kind = SEGS.pivot_table(index=["race", "code"], columns="kind", values="t", aggfunc="sum")
    d = ALL.set_index(["race", "code"])
    assert np.allclose(by_kind.loc[d.index, "corner"], d.corner_time, atol=1e-3)
    assert np.allclose(by_kind.loc[d.index, "straight"], d.straight_time, atol=1e-3)
    pole = ALL[ALL.pos == 1].set_index("race")
    assert np.allclose(ALL.lap_gap, ALL.lap_time - ALL.race.map(pole.lap_time), atol=1e-3)


def test_forest_plot_r_values_come_from_the_laps():
    t = views.speed_tracks().set_index("race")
    for race, g in views.quali_speed().groupby("race"):
        for key, col in (("top", "top_speed"), ("corner", "corner_min_mean")):
            r = stats.pearsonr(g[col], g.lap_time).statistic
            assert t.loc[race, f"r_{key}"] == pytest.approx(r)
            assert t.loc[race, f"lo_{key}"] < r < t.loc[race, f"hi_{key}"]
        assert t.loc[race, "n"] == len(g)
    assert (t.hi_corner < 0).all()
    assert t.r_corner.round(2).tolist() == [-0.91, -0.95, -0.86, -0.64, -0.86, -0.71]


def test_any_pair_deltas_add_up_to_their_lap_gap():
    d = views.quali_speed().set_index(["race", "code"])
    for race, a, b in (("bahrain", "PIA", "RUS"), ("monza", "VER", "NOR"), ("hungary", "LEC", "PIA")):
        deltas = views.segment_deltas(race, a, b)
        assert [x["name"] for x in deltas][-1] == "main straight"
        gap = d.loc[(race, b), "lap_time"] - d.loc[(race, a), "lap_time"]
        assert sum(x["diff"] for x in deltas) == pytest.approx(gap, abs=1e-3)
