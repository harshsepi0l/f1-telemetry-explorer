"""Commit messages on a branch: a short title only, no AI attribution. See CLAUDE.md."""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAX_TITLE = 64
ATTRIBUTION = re.compile(r"co-authored-by|claude|anthropic|generated with", re.I)


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def branch_messages():
    # the branch's own commits; CI checks out with fetch-depth 0 so origin/main is there
    base = git("merge-base", "HEAD", "origin/main")
    if base.returncode:
        return []
    log = git("log", "--no-merges", "--format=%h%x00%B%x01", f"{base.stdout.strip()}..HEAD").stdout
    return [tuple(entry.strip().split("\0", 1)) for entry in log.split("\1") if entry.strip()]


def problems(message):
    title, _, body = message.strip().partition("\n")
    found = []
    if len(title) > MAX_TITLE:
        found.append(f"title is {len(title)} characters, keep it to {MAX_TITLE}")
    if title.endswith("."):
        found.append("title ends with a period")
    if body.strip():
        found.append("has a body, use a title only")
    if ATTRIBUTION.search(message):
        found.append("names an AI or a co-author")
    return found


def test_branch_commits_have_short_titles_and_no_attribution():
    bad = {sha: problems(msg) for sha, msg in branch_messages() if problems(msg)}
    assert not bad, (f"{bad}. Reword with `git commit --amend` or `git rebase` before pushing: a short imperative "
                     "title, no body, no Co-Authored-By line.")


def test_rule_catches_past_messages():
    # real titles from this repo's history (b36d3ab, a369411) and the attribution line agents get told to add
    assert problems("Ship the Italian GP qualifying cache so Cloud does not call the F1 API.")
    assert problems("Put the two cars on separate lanes and move corner labels off the track.")
    assert problems("Add pit garage\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>")
    assert not problems("Add a pit garage for drivers who stop after the replay")
