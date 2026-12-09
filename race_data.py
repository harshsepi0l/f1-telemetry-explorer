"""Download raw OpenF1 laps, stints and pit stops for the six 2025 races in RACES."""
import os
import time
import urllib.request
from pathlib import Path

import pandas as pd

RACES = {"monza": 9912, "bahrain": 10014, "barcelona": 9971,
         "spielberg": 9955, "hungary": 9928, "zandvoort": 9920}
ENDPOINTS = {"laps": "laps", "stints": "stints", "pit": "pits"}
DATA_DIR = Path(__file__).resolve().parent / "data" / "races"


def path(race, name):
    return DATA_DIR / f"{race}_{name}.csv"


def fetch(race):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for endpoint, name in ENDPOINTS.items():
        out = path(race, name)
        if out.exists() and out.stat().st_size > 0:
            continue
        url = f"https://api.openf1.org/v1/{endpoint}?session_key={RACES[race]}&csv=true"
        with urllib.request.urlopen(url, timeout=60) as resp:
            body = resp.read()
            if resp.status != 200 or not body:
                raise RuntimeError(f"{url} returned status {resp.status} with {len(body)} bytes")
        tmp = out.with_suffix(".tmp")
        tmp.write_bytes(body)
        os.replace(tmp, out)
        time.sleep(0.4)


def load_raw(race):
    return tuple(pd.read_csv(path(race, name)) for name in ENDPOINTS.values())


if __name__ == "__main__":
    rows = []
    for race, key in RACES.items():
        fetch(race)
        laps, stints, pits = load_raw(race)
        rows.append({"race": race, "session_key": key, "laps": len(laps),
                     "stints": len(stints), "pits": len(pits)})
    print(pd.DataFrame(rows).to_string(index=False))
