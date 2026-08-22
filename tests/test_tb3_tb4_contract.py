# tests/test_tb3_tb4_contract.py
"""
Contract tests for the TB3+TB4 freeze (ECOSYSTEM_INTEGRATION_PLAN.md 附录 U):
intent payload, dual-scope quality judgments (v2), scope_fingerprint, and
the U.5 risk-tier/escalation rules.

Two layers on purpose:
  - Unit tests against _risk_tier_for_step() directly for the four
    escalation rules — full pipeline runs can't reliably force a specific
    confidence value or NaN-growth ratio without being as complex as the
    planner itself, and U.10#5 asks for one positive/negative example per
    rule, not an end-to-end proof of the planner's behavior.
  - Integration tests through the real MCP tools for the wiring that only
    exists at that layer: scope_fingerprint consistency across tools, and
    the U.4.2 v2≡v1 equivalence requirement (which is meaningless as a
    unit test — it's specifically a claim about the public tool response).

Tests run synchronously via asyncio.run(), matching test_mcp_tools.py.
"""
from __future__ import annotations

import asyncio
from pathlib import Path

import pandas as pd
import pytest

from mcp_server.mcp_app import _risk_tier_for_step, _scope_fingerprint


def _run(coro):
    return asyncio.run(coro)


def _make_dirty_csv(tmp_path: Path) -> str:
    df = pd.DataFrame({
        "Name": ["Alice", "Bob", "Carol", "Bob", None],
        "Age": [25, 30, 28, 30, 999],
        "Score": [88.5, 92.0, None, 92.0, 76.3],
    })
    path = tmp_path / "dirty.csv"
    df.to_csv(path, index=False)
    return str(path)


def _make_clean_csv(tmp_path: Path) -> str:
    df = pd.DataFrame({
        "name": ["alice", "bob", "carol"],
        "age": [25, 30, 28],
        "score": [88.5, 92.0, 76.3],
    })
    path = tmp_path / "clean.csv"
    df.to_csv(path, index=False)
    return str(path)


def _make_diluted_csv(tmp_path: Path) -> str:
    """20 rows, 4 columns: `revenue` is 30% null (well over the 10%
    trigger), but diluted by three fully-clean columns down to a 7.5%
    table-wide average — under the 'all' scope's own threshold (mean =
    0.30/4 columns). Only the 'required' scope (revenue alone) should
    catch it. `id` is unique so duplicate_row_ratio stays 0 in both
    scopes (it's a table-level metric per U.4.1, identical either way).
    This is the exact dilution failure mode TB4's dual-scope design
    (U.4.1/P.3.1) exists to fix."""
    df = pd.DataFrame({
        "id": list(range(1, 21)),
        "revenue": [None] * 6 + list(range(100, 114)),
        "region": ["east", "west"] * 10,
        "segment": ["a", "b"] * 10,
    })
    path = tmp_path / "diluted.csv"
    df.to_csv(path, index=False)
    return str(path)


def _intent_for(tmp_path_csv: str, columns: list) -> dict:
    return {
        "intent_contract_version": "1",
        "dataset_path": tmp_path_csv,
        "detected_issues": [],
        "analysis": {
            "query_type": "diagnostic",
            "resolution_status": "full",
            "resolved_columns": [{"name": c, "role": "metric", "matched_from": c, "match": "exact"} for c in columns],
            "unresolved_mentions": [],
        },
        "column_scope": {"columns": columns, "profiling": "restrict", "mutation": "advisory"},
        "glossary": [],
    }


def _import_tools():
    from mcp_server.mcp_app import profile_dataset, clean_dataset, validate_quality
    return profile_dataset, clean_dataset, validate_quality


# ===========================================================================
# U.4.2 — v2 must be byte-for-byte v1 when intent is absent (hard requirement)
# ===========================================================================

class TestV2EqualsV1WhenIntentAbsent:

    def test_profile_dataset_dirty(self, tmp_path):
        profile_dataset, *_ = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(profile_dataset(csv))
        assert result["has_critical_issues"] is True
        assert result["critical_basis"]["scope_hit"] == ["all", "required"]
        assert result["critical_basis"]["dimensions"]["all"] == result["critical_basis"]["dimensions"]["required"]
        assert "scope_coverage" not in result["critical_basis"]

    def test_profile_dataset_clean(self, tmp_path):
        profile_dataset, *_ = _import_tools()
        csv = _make_clean_csv(tmp_path)
        result = _run(profile_dataset(csv))
        assert result["has_critical_issues"] is False
        assert result["critical_basis"]["scope_hit"] == []

    def test_validate_quality_passed_matches_profile(self, tmp_path):
        """passed must equal NOT has_critical_issues from the same call shape,
        with no intent on either side — B.0/U.4.1 complement, v2 dressing."""
        profile_dataset, _, validate_quality = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        p = _run(profile_dataset(csv))
        v = _run(validate_quality(csv))
        assert v["passed"] == (not p["has_critical_issues"])
        assert v["critical_basis"]["dimensions"] == p["critical_basis"]["dimensions"]


# ===========================================================================
# U.4.1/P.3.1 — dual scope catches what the diluted 'all' average misses
# ===========================================================================

class TestDualScopeDilution:

    def test_required_scope_catches_diluted_column(self, tmp_path):
        profile_dataset, *_ = _import_tools()
        csv = _make_diluted_csv(tmp_path)

        no_intent = _run(profile_dataset(csv))
        assert "missing" not in no_intent["critical_basis"]["dimensions"]["all"], (
            "fixture must actually dilute below the all-scope threshold, "
            "otherwise this test proves nothing"
        )

        with_intent = _run(profile_dataset(csv, intent=_intent_for(csv, ["revenue"])))
        assert with_intent["has_critical_issues"] is True
        assert "missing" in with_intent["critical_basis"]["dimensions"]["required"]
        assert with_intent["critical_basis"]["scope_hit"] == ["required"]
        assert with_intent["critical_basis"]["details"]["required.missing.mean_null_ratio"] > 0.25

    def test_scope_coverage_reports_full(self, tmp_path):
        profile_dataset, *_ = _import_tools()
        csv = _make_diluted_csv(tmp_path)
        result = _run(profile_dataset(csv, intent=_intent_for(csv, ["revenue"])))
        assert result["critical_basis"]["scope_coverage"]["status"] == "full"
        assert result["critical_basis"]["scope_coverage"]["resolved"] == 1


# ===========================================================================
# U.3 — scope_fingerprint
# ===========================================================================

class TestScopeFingerprint:

    def test_deterministic_for_same_columns_any_order(self):
        assert _scope_fingerprint(["b", "a"]) == _scope_fingerprint(["a", "b"])

    def test_differs_for_different_columns(self):
        assert _scope_fingerprint(["a"]) != _scope_fingerprint(["a", "b"])

    def test_absent_scope_is_a_fixed_constant(self):
        assert _scope_fingerprint([]) == _scope_fingerprint([])
        assert len(_scope_fingerprint([])) == 16

    def test_consistent_across_all_three_tools_same_intent(self, tmp_path):
        profile_dataset, clean_dataset, validate_quality = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        intent = _intent_for(csv, ["Age"])

        p = _run(profile_dataset(csv, intent=intent))
        v = _run(validate_quality(csv, intent=intent))
        c = _run(clean_dataset(csv, planner_mode="rule", intent=intent))

        assert p["scope_fingerprint"] == v["scope_fingerprint"] == c["scope_fingerprint"]

    def test_no_intent_gives_the_absent_constant(self, tmp_path):
        profile_dataset, *_ = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(profile_dataset(csv))
        assert result["scope_fingerprint"] == _scope_fingerprint([])


# ===========================================================================
# U.5 — escalation rules, one positive + one negative each, unit-level
# against _risk_tier_for_step() directly (see module docstring for why).
# ===========================================================================

class TestEscalationRules:

    def _diff(self, *, rows_before=100, cols_before=5, rows_removed=0,
              cells_changed=0, rows_modified=0, mean_null_before=0.0, mean_null_after=0.0):
        return {
            "row_count": {"before": rows_before, "after": rows_before - rows_removed},
            "col_count": {"before": cols_before, "after": cols_before},
            "missing_ratio_avg": {"before": mean_null_before, "after": mean_null_after},
            "changes": {
                "rows_removed": rows_removed,
                "rows_modified": rows_modified,
                "cells_changed": cells_changed,
            },
        }

    # --- default tiers (no escalation) ---

    def test_safe_tool_never_lossy(self):
        r = _risk_tier_for_step(
            tool="normalize_schema", params={}, diff=None, diff_path=None,
            scope_columns=["revenue"], confidence=0.9, step_status="succeeded", skip_reason=None,
        )
        assert r["risk_tier"] == "safe"
        assert r["lossy"] is False
        assert r["escalated_by"] == []

    def test_lossy_tool_default_tier_with_no_triggers(self):
        r = _risk_tier_for_step(
            tool="handle_missing", params={}, diff=self._diff(),
            diff_path="diffs/x.json", scope_columns=[], confidence=0.9,
            step_status="succeeded", skip_reason=None,
        )
        assert r["risk_tier"] == "lossy_reversible"
        assert r["lossy"] is True
        assert r["reversible"] is True
        assert r["rollback_ref"] == "diffs/x.json"
        assert r["escalated_by"] == []

    # --- rule 1: scope_hit discloses, does NOT block alone ---

    def test_rule1_scope_hit_discloses_but_does_not_block(self):
        r = _risk_tier_for_step(
            tool="handle_missing", params={}, diff=self._diff(cells_changed=3, rows_modified=3),
            diff_path=None, scope_columns=["revenue"], confidence=0.9,
            step_status="succeeded", skip_reason=None,
        )
        assert "scope_hit" in r["escalated_by"]
        assert r["risk_tier"] == "lossy_reversible", "rule 1 alone must not block — this is the R.2 deadlock fix"

    def test_rule1_no_scope_configured_means_no_hit(self):
        r = _risk_tier_for_step(
            tool="handle_missing", params={}, diff=self._diff(),
            diff_path=None, scope_columns=[], confidence=0.9,
            step_status="succeeded", skip_reason=None,
        )
        assert "scope_hit" not in r["escalated_by"]

    # --- rule 2: impact over threshold blocks ---

    def test_rule2_rows_removed_over_threshold_escalates(self):
        r = _risk_tier_for_step(
            tool="deduplicate", params={}, diff=self._diff(rows_before=100, rows_removed=15),
            diff_path=None, scope_columns=[], confidence=0.9,
            step_status="succeeded", skip_reason=None,
        )
        assert r["risk_tier"] == "high_risk"
        assert "impact_threshold" in r["escalated_by"]

    def test_rule2_cells_changed_under_threshold_does_not_escalate(self):
        r = _risk_tier_for_step(
            tool="handle_outliers", params={}, diff=self._diff(rows_before=100, cols_before=5, cells_changed=10),
            diff_path=None, scope_columns=[], confidence=0.9,
            step_status="succeeded", skip_reason=None,
        )
        # 10 / (100*5) = 2% << 20% threshold
        assert r["risk_tier"] == "lossy_reversible"
        assert "impact_threshold" not in r["escalated_by"]

    def test_rule2_wins_over_rule1_when_both_hit(self):
        """U.5: '规则 1 与规则 2 同时命中时按规则 2 拦下'."""
        r = _risk_tier_for_step(
            tool="deduplicate", params={}, diff=self._diff(rows_before=100, rows_removed=20),
            diff_path=None, scope_columns=["revenue"], confidence=0.9,
            step_status="succeeded", skip_reason=None,
        )
        assert r["risk_tier"] == "high_risk"
        assert "scope_hit" in r["escalated_by"]
        assert "impact_threshold" in r["escalated_by"]

    # --- rule 3: coerce_types NaN growth blocks ---

    def test_rule3_coerce_types_nan_growth_escalates(self):
        r = _risk_tier_for_step(
            tool="coerce_types", params={}, diff=self._diff(mean_null_before=0.02, mean_null_after=0.10),
            diff_path=None, scope_columns=[], confidence=0.9,
            step_status="succeeded", skip_reason=None,
        )
        assert r["risk_tier"] == "high_risk"
        assert "nan_threshold" in r["escalated_by"]

    def test_rule3_small_nan_growth_does_not_escalate(self):
        r = _risk_tier_for_step(
            tool="coerce_types", params={}, diff=self._diff(mean_null_before=0.02, mean_null_after=0.04),
            diff_path=None, scope_columns=[], confidence=0.9,
            step_status="succeeded", skip_reason=None,
        )
        assert r["risk_tier"] == "lossy_reversible"
        assert "nan_threshold" not in r["escalated_by"]

    def test_rule3_only_applies_to_coerce_types(self):
        """Same NaN growth on a different lossy tool must not trigger rule 3 —
        it's not the tool that silently produces NaN from parse failures."""
        r = _risk_tier_for_step(
            tool="handle_missing", params={}, diff=self._diff(mean_null_before=0.02, mean_null_after=0.10),
            diff_path=None, scope_columns=[], confidence=0.9,
            step_status="succeeded", skip_reason=None,
        )
        assert "nan_threshold" not in r["escalated_by"]

    # --- rule 4: confidence gate (already implemented upstream in
    # agent/executor.py — this checks lineage correctly reflects it) ---

    def test_rule4_confidence_gate_skip_escalates(self):
        r = _risk_tier_for_step(
            tool="handle_missing", params={}, diff=None, diff_path=None,
            scope_columns=[], confidence=0.3, step_status="skipped",
            skip_reason="Confidence gate: 0.300 < 0.700 (risk=medium)",
        )
        assert r["risk_tier"] == "high_risk"
        assert "confidence_gate" in r["escalated_by"]
        # 附录 CF.5 widened impact with rows_added + column-level keys
        # (additive per U.11). Still an exact-equality assertion: a step that
        # never ran must report zero on every key, not just the U.6 three.
        assert r["impact"] == {
            "rows_removed": 0, "rows_modified": 0, "cells_changed": 0,
            "rows_added": 0, "columns_changed": 0,
            "columns_added": [], "columns_removed": [],
        }

    def test_rule4_unrelated_skip_reason_does_not_escalate(self):
        r = _risk_tier_for_step(
            tool="handle_missing", params={}, diff=None, diff_path=None,
            scope_columns=[], confidence=0.9, step_status="skipped",
            skip_reason="Dependencies not satisfied",
        )
        assert r["risk_tier"] == "lossy_reversible"
        assert "confidence_gate" not in r["escalated_by"]


# ===========================================================================
# U.5/U.6 — end-to-end: the R.2 deadlock scenario must NOT reproduce
# ===========================================================================

class TestNoDeadlockOnScopedImputation:

    def test_scoped_column_with_missing_values_still_gets_cleaned(self, tmp_path):
        """The exact failure mode R.2 rewrote P.4.1 to avoid: a column that
        triggered cleaning (via has_critical_issues) must not be the column
        that then gets blocked from being cleaned, or the round can never
        converge (回环在结构上无法修复自己的触发原因)."""
        _, clean_dataset, _ = _import_tools()
        csv = _make_diluted_csv(tmp_path)
        intent = _intent_for(csv, ["revenue"])

        result = _run(clean_dataset(csv, planner_mode="rule", intent=intent))
        assert "error" not in result, result

        steps = result["execution_plan"]["steps"]
        missing_step = next((s for s in steps if s["mcp_tool"] == "handle_missing"), None)
        assert missing_step is not None, "handle_missing must have been planned for a 45%-null column"
        assert missing_step["risk_tier"] != "high_risk", (
            "revenue was in column_scope AND triggered cleaning — if handling "
            "it got blocked, the round can never fix the reason it triggered"
        )
        assert missing_step["impact"]["cells_changed"] > 0, "it must have actually run, not just been planned"
