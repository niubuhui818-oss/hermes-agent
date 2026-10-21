"""Pending-proposal channel — a dry-run must preview the plan, not report a silent no-op.

`_reconcile_classification` is fed `removed = before - after`, i.e. skills that actually
disappeared. Under `--dry-run` the fork never calls `skill_manage`, so nothing disappears,
`removed` is empty, and every consolidation claim the model made was silently dropped: the
run reported "0 consolidated" while the model had in fact named a full merge plan.

`_propose_pending` recovers those claims for reporting. Proposals are informational — they are
never written to disk and never routed through the archive path.
"""

import json

import pytest


@pytest.fixture
def curator_env(tmp_path, monkeypatch):
    from pathlib import Path as _Path
    home = tmp_path / ".hermes"
    (home / "skills").mkdir(parents=True)
    (home / "logs").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(_Path, "home", lambda: tmp_path)

    import importlib
    import hermes_constants
    importlib.reload(hermes_constants)
    from agent import curator
    importlib.reload(curator)
    return curator


YAML_BLOCK = """## Summary
text

## Structured summary (required)
```yaml
consolidations:
  - from: foo
    into: umbrella-a
    reason: shares the probe control rule
  - from: bar
    into: umbrella-a
    reason: same premarket pipeline
prunings:
  - name: stale-thing
    reason: unused since spring
```
"""


def test_propose_pending_recovers_dry_run_claims(curator_env):
    """The bug: model named 2 merges, classifier saw none. Both must come back."""
    out = curator_env._propose_pending(curator_env._parse_structured_summary(YAML_BLOCK), {"foo", "bar", "other"})
    assert [p["name"] for p in out] == ["foo", "bar"]
    assert out[0]["into"] == "umbrella-a"
    assert out[0]["reason"] == "shares the probe control rule"


def test_propose_pending_drops_claims_for_absent_skills(curator_env):
    """A claim about a skill that isn't in the library is stale, not pending work."""
    out = curator_env._propose_pending(
        curator_env._parse_structured_summary(YAML_BLOCK), {"other", "bar"}  # 'foo' gone
    )
    assert [p["name"] for p in out] == ["bar"]


def test_propose_pending_ignores_prunings(curator_env):
    """Prunings have no umbrella to preview; the executed-classification path owns them."""
    out = curator_env._propose_pending(curator_env._parse_structured_summary(YAML_BLOCK), {"foo", "bar", "stale-thing"})
    assert "stale-thing" not in [p["name"] for p in out]


def test_propose_pending_dedupes_repeated_source(curator_env):
    block = {"consolidations": [{"from": "foo", "into": "a"}, {"from": "foo", "into": "b"}], "prunings": []}
    out = curator_env._propose_pending(block, {"foo"})
    assert len(out) == 1
    assert out[0]["into"] == "a", "first claim wins"


def test_propose_pending_is_empty_without_yaml(curator_env):
    assert curator_env._propose_pending(curator_env._parse_structured_summary("no block here"), {"foo"}) == []


def test_propose_pending_tolerates_missing_fields(curator_env):
    block = {"consolidations": [{"from": "foo"}, {"into": "a"}, {"from": "", "into": "b"}, "junk"], "prunings": []}
    assert curator_env._propose_pending(block, {"foo"}) == []


def test_proposed_entries_carry_name_for_report_rendering(curator_env):
    """The REPORT.md renderer keys off `name`; a proposal without it would render as ``None``."""
    out = curator_env._propose_pending(curator_env._parse_structured_summary(YAML_BLOCK), {"foo", "bar"})
    for p in out:
        assert p["name"] and p["into"]
        assert curator_env._proposed_lines(p)  # renders without raising


def test_report_markdown_shows_proposals(curator_env):
    payload = {
        "duration_seconds": 596, "model": "agnes-3.0-flash", "provider": "custom",
        "counts": {"before": 55, "after": 55, "delta": 0, "tool_calls_total": 35,
                   "consolidated_this_run": 0, "proposed_this_run": 2, "proposed_unread_this_run": 1},
        "proposed": [{"name": "foo", "into": "umbrella-a", "reason": "same rule"}],
        "proposed_unread": [{"name": "guessed", "into": "umbrella-a", "reason": "sounds similar"}],
    }
    md = curator_env._render_report_markdown(payload)
    assert "Proposed — read and verified" in md
    assert "`foo` → `umbrella-a`" in md
    assert "held back" in md
    assert "`guessed`" in md


def test_proposals_are_gated_by_read_before_merge(curator_env):
    """A proposal for a skill the fork never opened is blind name-clustering → held back."""
    proposed_all = curator_env._propose_pending(curator_env._parse_structured_summary(YAML_BLOCK), {"foo", "bar"})
    names = [p["name"] for p in proposed_all]
    # 'foo' read, 'bar' never opened
    calls = [{"name": "skill_view", "arguments": json.dumps({"name": "foo"})}]
    read = curator_env._read_before_merge_gate(names, calls)
    kept = [p["name"] for p in proposed_all if p["name"] in read]
    held = [p["name"] for p in proposed_all if p["name"] not in read]
    assert kept == ["foo"]
    assert held == ["bar"]