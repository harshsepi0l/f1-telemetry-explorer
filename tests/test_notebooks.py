import json
import re
import shutil
from pathlib import Path

import pytest
import requests

ROOT = Path(__file__).resolve().parent.parent


def cells(name):
    return json.loads((ROOT / name).read_text())["cells"]


def test_midterm_notebook_is_renamed_and_every_reference_follows():
    assert not (ROOT / "analysis.ipynb").exists()
    stale = re.compile(r"(?<![\w_])analysis\.ipynb")
    for f in ["README.md", "app.py", "tests/prose_numbers.txt", "CLAUDE.md"]:
        assert not stale.search((ROOT / f).read_text()), f
    disclosure = (ROOT / "AI_USE_DISCLOSURE.md").read_text()
    assert "speed_analysis.ipynb" in disclosure


def test_speed_notebook_keeps_the_midterm_and_adds_six_races_with_outputs():
    nb = cells("speed_analysis.ipynb")
    headings = [c["source"] if isinstance(c["source"], str) else "".join(c["source"])
                for c in nb if c["cell_type"] == "markdown"]
    assert any(h.startswith("## 5. Q2: Across the grid") for h in headings)
    assert any(h.startswith("## 7. Six races") for h in headings)
    assert any(h.startswith("## 10. Midterm (Monza, FastF1) vs six-race Monza") for h in headings)
    code = [c for c in nb if c["cell_type"] == "code"]
    assert all(c["execution_count"] for c in code) and all(c["outputs"] for c in code[1:])
    assert not any(o["output_type"] == "error" for c in code for o in c["outputs"])


def test_tire_notebook_has_the_full_duel_selection_table():
    src = "".join("".join(c["source"]) for c in cells("tire_degradation.ipynb") if c["cell_type"] == "code")
    for column in ('"contrast"', '"quali pos"', '"reason"'):
        assert column in src


def test_monza_qualifying_uses_committed_data_offline(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    import f1_analysis

    shutil.copytree(ROOT / "f1_cache" / "2025", tmp_path / "2025")
    monkeypatch.setattr(f1_analysis, "CACHE_DIR", str(tmp_path))

    def reject_request(self, request, *args, **kwargs):
        pytest.fail(f"Unexpected HTTP request: {request.url}")

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reject_request)
    session = f1_analysis.load_session()
    lap = session.laps.pick_fastest()
    assert lap["Driver"] == "VER"
    assert lap["LapTime"].total_seconds() == pytest.approx(78.792)

    corners = f1_analysis.key_corners(session, lap.get_telemetry()["Distance"].max())
    assert corners["Number"].tolist() == [1, 4, 6, 7, 8, 11]
    assert corners["Distance"].tolist() == pytest.approx(
        [882.386, 2100.374, 2515.154, 2834.664, 3894.017, 5176.957], abs=0.001
    )
