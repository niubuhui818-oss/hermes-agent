"""Read-before-merge gate — the anti-blind-merge guard (issue #96973).

Failure mode this pins down: the consolidation pass used to be *told* to cluster
skills by shared prefix / domain keyword, and a flash-tier model would read a
handful of umbrella files and then rule on every candidate by name alone. The
pipeline now derives the set of skills the fork actually opened from the call log
(``skill_view`` / direct file reads) and holds back any removal that has no read
receipt — neither a merge nor a prune is accepted on an unread skill's word.
"""

import json

import pytest


@pytest.fixture
def curator_env(tmp_path, monkeypatch):
    """Hermetic HERMES_HOME so the guard can resolve real skill paths."""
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


@pytest.fixture
def curator_env_with_cron(curator_env):
    """A HERMES_HOME with one curator-managed skill present on disk."""
    import json as _json
    from pathlib import Path as _Path
    d = _Path(str(__import__("os").environ["HERMES_HOME"])) / "skills" / "system-audit"
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text("---\nname: system-audit\ndescription: x\n---\nbody\n")
    usage = _Path(str(__import__("os").environ["HERMES_HOME"])) / "skills" / ".curator_usage.json"
    usage.write_text(_json.dumps({"system-audit": {"created_by": "agent", "state": "active"}}))
    return curator_env


def _view(name):
    return {"name": "skill_view", "arguments": json.dumps({"name": name})}


def test_read_before_merge_gate_accepts_skill_view(curator_env):
    assert "foo" in curator_env._read_before_merge_gate(["foo"], [_view("foo")])


def test_read_before_merge_gate_accepts_direct_file_read(curator_env):
    """A fork that dumped SKILL.md with read_file has read it just as much."""
    calls = [{"name": "read_file", "arguments": json.dumps({"path": "/skills/foo/SKILL.md"})}]
    assert "foo" in curator_env._read_before_merge_gate(["foo"], calls)


def test_read_before_merge_gate_rejects_name_only_claim(curator_env):
    """A skill_manage create on an umbrella is NOT a read of the source skill."""
    calls = [{
        "name": "skill_manage",
        "arguments": json.dumps({"action": "create", "name": "umbrella", "content": "absorbed foo"}),
    }]
    assert "foo" not in curator_env._read_before_merge_gate(["foo"], calls)


def test_gate_normalizes_underscores_and_md_suffix(curator_env):
    calls = [{"name": "read_file", "arguments": json.dumps({"path": "/skills/my_skill/SKILL.md"})}]
    read = curator_env._read_before_merge_gate(["my-skill"], calls)
    assert {"my_skill", "my-skill"} <= read


def test_unread_skill_is_held_back_not_merged(curator_env):
    """The core regression: model claims a merge it never read → unverified, not consolidated."""
    out = curator_env._reconcile_classification(
        removed=["foo"],
        heuristic={"consolidated": [], "pruned": []},
        model_block={
            "consolidations": [{"from": "foo", "into": "umbrella", "reason": "same prefix"}],
            "prunings": [],
        },
        destinations={"umbrella"},
        absorbed_declarations={"foo": {"into": "umbrella", "declared": True}},
        tool_calls_for_gate=[],  # never read `foo`
    )
    assert out["consolidated"] == []
    assert out["pruned"] == []
    assert [e["name"] for e in out["unverified"]] == ["foo"]
    assert "not read" in out["unverified"][0]["block"]


def test_read_skill_is_merged_normally(curator_env):
    """The gate must not break the legitimate path: read the source, then consolidate."""
    out = curator_env._reconcile_classification(
        removed=["foo"],
        heuristic={"consolidated": [], "pruned": []},
        model_block={
            "consolidations": [{"from": "foo", "into": "umbrella", "reason": "shares the probe control rule"}],
            "prunings": [],
        },
        destinations={"umbrella"},
        absorbed_declarations={"foo": {"into": "umbrella", "declared": True}},
        tool_calls_for_gate=[_view("foo")],
    )
    assert [e["name"] for e in out["consolidated"]] == ["foo"]
    assert out["unverified"] == []


def test_unread_prune_is_also_held_back(curator_env):
    """A blind prune is as destructive as a blind merge — neither is accepted unread."""
    out = curator_env._reconcile_classification(
        removed=["foo"],
        heuristic={"consolidated": [], "pruned": []},
        model_block={"consolidations": [], "prunings": [{"name": "foo", "reason": "looks unused"}]},
        destinations=set(),
        absorbed_declarations={"foo": {"into": "", "declared": True}},
        tool_calls_for_gate=[],
    )
    assert out["pruned"] == []
    assert [e["name"] for e in out["unverified"]] == ["foo"]


def test_gate_ignores_malformed_arguments(curator_env):
    """Tolerant of junk in the call log — never raises on a bad record."""
    calls = [
        {"name": "skill_view", "arguments": "not-json"},
        {"name": "skill_view"},
        {"name": "skill_view", "arguments": {"name": "foo"}},
    ]
    assert "foo" in curator_env._read_before_merge_gate(["foo"], calls)


# ---------------------------------------------------------------------------
# Pre-flight guard: archiving is a delete, so the read-before-WRITE guard never
# fired for it. `_curator_read_before_delete_guard` closes that hole — it runs
# before the archive actually happens, unlike the post-hoc classification gate.
# ---------------------------------------------------------------------------


def test_read_before_delete_guard_blocks_unread_archive(curator_env_with_cron):
    from tools import skill_manager_tool as smt
    from tools.skill_provenance import set_current_write_origin
    guards = smt._curator_read_before_delete_guard

    token = set_current_write_origin("background_review")
    try:
        refusal = guards("system-audit", "system-audit-umbrella")
        assert refusal is not None, "unread archive must be refused in a review fork"
        assert "not been loaded" in refusal.get("error", "")
    finally:
        from tools.skill_provenance import reset_current_write_origin
        reset_current_write_origin(token)


def test_read_before_delete_guard_allows_read_archive(curator_env_with_cron):
    from tools import skill_manager_guards as g
    from tools import skill_manager_tool as smt
    from tools.skill_provenance import set_current_write_origin

    name = "system-audit"
    from tools import skill_manager_tool as _smt
    path = _smt._find_skill(name)["path"]
    token = set_current_write_origin("background_review")
    try:
        g.mark_background_review_skill_read(path)
        assert smt._curator_read_before_delete_guard(name, "umbrella") is None
    finally:
        from tools.skill_provenance import reset_current_write_origin
        reset_current_write_origin(token)


def test_read_before_delete_guard_is_inert_in_foreground(curator_env_with_cron):
    """User-driven deletes are never gated — the guard targets the unattended fork only."""
    from tools import skill_manager_tool as smt
    assert smt._curator_read_before_delete_guard("system-audit", "umbrella") is None