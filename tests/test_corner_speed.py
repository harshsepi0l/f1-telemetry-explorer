import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import corner_speed
import race_data


@pytest.mark.parametrize("race", list(race_data.RACES))
def test_pairs_are_a_fresh_and_a_worn_kept_lap_of_one_stint(race):
    pairs = corner_speed.load(race, "pairs")
    assert len(pairs) >= 20
    assert (pairs.fresh_age <= corner_speed.FRESH_MAX_AGE).all()
    assert (pairs.worn_age - pairs.fresh_age >= corner_speed.MIN_SPAN).all()
    df = race_data.clean(race).set_index(["driver", "lap_number"])
    for p in pairs.itertuples():
        fresh, worn = df.loc[(p.driver, p.fresh_lap)], df.loc[(p.driver, p.worn_lap)]
        assert fresh.drop_reason == "" and worn.drop_reason == ""
        assert fresh.stint == worn.stint == p.stint
        assert fresh.compound == worn.compound == p.compound
        assert (fresh.tyre_age, worn.tyre_age) == (p.fresh_age, p.worn_age)
    # built pairs are the rule's pairs, less any lap whose car data failed the quality check
    assert set(pairs.stint) <= set(corner_speed.pairs(race).stint)


@pytest.mark.parametrize("race", list(race_data.RACES))
def test_corner_stats_are_paired_t_intervals(race):
    pairs = corner_speed.load(race, "pairs")
    mins = corner_speed.load(race, "corner_min").merge(pairs[["stint", "compound"]], on="stint")
    for compound in pairs.compound.unique():
        table = corner_speed.corner_stats(race, compound)
        assert list(table.apex) == sorted(table.apex)
        assert set(table.group) == set(corner_speed.load(race, "corners").group)
        for g in table.itertuples():
            m = mins[(mins.compound == compound) & (mins.group == g.group)]
            ci = stats.ttest_rel(m.worn, m.fresh).confidence_interval()
            assert g.n == (pairs.compound == compound).sum() == len(m)
            assert g.mean == pytest.approx((m.worn - m.fresh).mean())
            assert (g.lo, g.hi) == pytest.approx((ci.low, ci.high))


def test_speed_traces_cover_the_lap_for_each_compound_with_pairs():
    for race in race_data.RACES:
        speed = corner_speed.load(race, "speed")
        assert set(speed.compound) == set(corner_speed.load(race, "pairs").compound)
        for _, trace in speed.groupby("compound"):
            assert list(trace.pct) == list(corner_speed.GRID)
            assert trace[["fresh", "worn"]].min().min() > 50 and trace[["fresh", "worn"]].max().max() < 360


def test_corners_sit_on_the_reference_lap():
    for race in race_data.RACES:
        corners = corner_speed.load(race, "corners")
        assert corners.pct.is_monotonic_increasing and corners.pct.between(0, 100).all()
        assert (np.abs(corners.apex - corners.pct) <= corner_speed.APEX_REACH + 0.01).all()
