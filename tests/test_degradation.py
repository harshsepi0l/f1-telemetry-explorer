import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import degradation
import race_data


def test_within_race_evaluation_uses_fit_driver_means():
    df = degradation.prepare(race_data.clean("monza"))
    train, val, test = degradation.split(df)
    fit = pd.concat([train, val])
    mean_by_driver = fit.groupby("driver").lap_time_s.mean()
    known_test = test[test.driver.isin(mean_by_driver.index)]
    fit_centered = fit.assign(rel_time=fit.lap_time_s - fit.driver.map(mean_by_driver))
    expected = np.abs(known_test.lap_time_s - known_test.driver.map(mean_by_driver)
                      - degradation.Poly().fit(fit_centered).predict(known_test)).mean()
    row = degradation.stint_split(df)
    assert np.isclose(row["linear MAE"], expected)
    assert row["scored laps"] == len(known_test) < row["held-out laps"] == len(test)
    assert (round(row["tire s/lap"], 4), round(row["fuel s/lap"], 4)) == (0.01, -0.0595)


def test_race_calibration_excludes_each_drivers_first_lap():
    laps = pd.DataFrame({"driver": [4, 1, 1, 4, 1], "lap_number": [8, 3, 2, 4, 5],
                         "lap_time_s": [79.0, 78.0, 81.0, 82.0, 80.0],
                         "rel_time": [1000.0] * 5})
    scored = degradation.first_lap_reference(laps)
    assert list(zip(scored.driver, scored.lap_number, scored.rel_time)) == [
        (1, 3, -3.0), (1, 5, -1.0), (4, 8, -3.0),
    ]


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
