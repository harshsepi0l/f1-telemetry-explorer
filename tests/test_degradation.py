import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import degradation
import race_data


def test_reproduces_hw08_single_split():
    for race, expected in [("monza", (0.553, 0.326)), ("bahrain", (0.698, 0.369))]:
        df = degradation.prepare(race_data.clean(race))
        np.random.seed(735)
        test_stints = np.random.choice(df.stint.unique(), size=df.stint.nunique() // 4, replace=False)
        train, test = df[~df.stint.isin(test_stints)], df[df.stint.isin(test_stints)]
        scores = (degradation.mae(degradation.Baseline(), train, test),
                  degradation.mae(degradation.Poly(1), train, test))
        assert tuple(round(s, 3) for s in scores) == expected
        row = degradation.stint_split(df)
        assert (round(row["baseline MAE"], 3), round(row["linear MAE"], 3)) == expected


def test_baseline_predicts_a_compound_missing_from_training():
    df = degradation.prepare(race_data.clean("barcelona"))
    model = degradation.Baseline().fit(df[df.compound != "HARD"])
    assert not np.isnan(model.predict(df[df.compound == "HARD"])).any()


def test_results_have_one_row_per_race_in_order():
    for name in ["stint_split.csv", "leave_one_race_out.csv"]:
        table = pd.read_csv(degradation.RESULTS_DIR / name)
        assert list(table.race) == list(race_data.RACES)


def test_rerun_writes_identical_results(tmp_path):
    degradation.write(tmp_path)
    for name in ["stint_split.csv", "leave_one_race_out.csv", "seed_noise.csv"]:
        assert (tmp_path / name).read_bytes() == (degradation.RESULTS_DIR / name).read_bytes()


def test_tire_curve_needs_eight_stints():
    assert degradation.tire_curve(race_data.clean("barcelona"), "HARD") is None
    points, curve = degradation.tire_curve(race_data.clean("bahrain"), "MEDIUM")
    assert len(points) == (degradation.prepare(race_data.clean("bahrain")).compound == "MEDIUM").sum()
    assert abs(points.time_s.mean()) < 1e-9
    assert curve.tyre_age.is_monotonic_increasing
    assert curve.time_s.iloc[-1] > curve.time_s.iloc[0]
