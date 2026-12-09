"""Repo rules that past agents broke. See CLAUDE.md for the rule table."""
import ast
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHARED = ["track_assets.js", "speed_chart.js"]
DEF = re.compile(r"^(?:function\s+(\w+)\s*\(|const\s+([A-Z_][A-Z0-9_]*)\s*=)", re.M)

# numbers written into app prose: decimals, numbers with a unit, and thousands
NUMBER = re.compile(r"\d+\.\d+|\b\d+ ?(?:s|m|ms|km/h|laps?|%)(?![a-z])|\b\d{1,3}(?:,\d{3})+\b")
ALLOWLIST = ROOT / "tests" / "prose_numbers.txt"


def shared_names():
    names = {}
    for f in SHARED:
        for m in DEF.finditer((ROOT / f).read_text()):
            names[m.group(1) or m.group(2)] = f
    return names


def redefinitions(text, names):
    found = [m.group(1) or m.group(2) for m in DEF.finditer(text)]
    return sorted(n for n in found if n in names)


def test_shared_drawing_is_defined_once():
    # cars, track, corners, DRS and the speed chart live in track_assets.js / speed_chart.js;
    # a page that defines its own copy drifts from the race view (472509b stint.html did)
    names = shared_names()
    bad = {}
    for f in sorted(ROOT.glob("*.html")) + sorted(p for p in ROOT.glob("*.js") if p.name not in SHARED):
        dup = redefinitions(f.read_text(), names)
        if dup:
            bad[f.name] = dup
    assert not bad, (f"{bad} redefine shared drawing code. Call the function from "
                     f"{' / '.join(SHARED)} (inlined by app.page) instead of copying it.")


def prose_numbers(src):
    counts = Counter()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) > 20:
            counts.update(NUMBER.findall(node.value))
    return counts


def allowed():
    counts = Counter()
    for line in ALLOWLIST.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            number, n = [x.strip() for x in line.split("|")[:2]]
            counts[number] += int(n)
    return counts


def test_app_prose_adds_no_typed_numbers():
    # a number in app.py prose must be computed from committed data (f-string from a CSV/JSON value).
    # Typed-in numbers copied from mocks went stale twice (the 12 to 17 m throttle claim, the 0.5% GPS claim).
    extra = prose_numbers((ROOT / "app.py").read_text()) - allowed()
    assert not extra, (f"app.py prose has typed-in numbers {dict(extra)}. Compute them from data/views/ or "
                       f"results/ and format them in, or add a line to {ALLOWLIST.name} with a reason, an "
                       f"expiry date and who approved it.")
