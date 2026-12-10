import json
import re
from pathlib import Path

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
