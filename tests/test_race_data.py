import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import race_data


def test_registry_has_six_races():
    assert list(race_data.RACES) == ["monza", "bahrain", "barcelona", "spielberg", "hungary", "zandvoort"]


def test_every_race_file_is_saved():
    for race in race_data.RACES:
        for name in ["laps", "stints", "pits"]:
            assert race_data.path(race, name).stat().st_size > 0


def test_monza_raw_counts():
    laps, stints, pits = race_data.load_raw("monza")
    assert (len(laps), len(stints), len(pits)) == (976, 39, 19)


def test_fetch_skips_existing_files(monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("fetch hit the network")

    monkeypatch.setattr(urllib.request, "urlopen", no_network)
    race_data.fetch("monza")
