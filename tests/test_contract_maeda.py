# tests/test_contract_maeda.py
"""
Contract tests for the MAEDA-facing surface added in C3/C5
(ECOSYSTEM_INTEGRATION_PLAN.md): run_id/artifact_root, absolute paths,
content hashes, execution_plan, the health tool, and error propagation.

test_mcp_tools.py already covers the base four-tool response shapes and
has_critical_issues/passed semantics (附录 B) — not duplicated here.

Tests run synchronously via asyncio.run(), same convention as test_mcp_tools.py.
"""
from __future__ import annotations

import asyncio
import hashlib
import re
from pathlib import Path

import pandas as pd
import pytest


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


def _sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def _import_tools():
    from mcp_server.mcp_app import (
        profile_dataset,
        get_cleaning_plan,
        clean_dataset,
        validate_quality,
        health,
    )
    return profile_dataset, get_cleaning_plan, clean_dataset, validate_quality, health


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


# ===========================================================================
# health tool (C5, 定案 #6)
# ===========================================================================

class TestHealth:
    def test_returns_required_keys(self):
        *_, health = _import_tools()
        result = _run(health())
        for key in (
            "status", "quality_contract_version", "planner_modes_available",
            "planner_mode_default", "llm_model", "llm_key_present", "supported_formats",
        ):
            assert key in result, f"Missing key: {key}"

    def test_status_ok(self):
        *_, health = _import_tools()
        result = _run(health())
        assert result["status"] == "ok"

    def test_rule_always_available(self):
        """rule mode has no external dependency -- must always be listed."""
        *_, health = _import_tools()
        result = _run(health())
        assert "rule" in result["planner_modes_available"]

    def test_quality_contract_version_matches_profile_dataset(self, tmp_path):
        profile_dataset, _, _, _, health = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        health_result = _run(health())
        profile_result = _run(profile_dataset(csv))
        assert health_result["quality_contract_version"] == profile_result["quality_contract_version"]

    def test_llm_key_present_is_boolean_not_the_key(self):
        """Must never leak the actual key value, only presence."""
        *_, health = _import_tools()
        result = _run(health())
        assert isinstance(result["llm_key_present"], bool)

    def test_supported_formats_includes_csv_family(self):
        *_, health = _import_tools()
        result = _run(health())
        for ext in (".csv", ".xlsx", ".json", ".parquet"):
            assert ext in result["supported_formats"] or ext == ".csv"  # .csv is pass-through, not in _READERS


# ===========================================================================
# run_id / artifact_root contract (C3, 定案 #16)
# ===========================================================================

class TestRunIdContract:
    def test_clean_dataset_honors_explicit_run_id(self, tmp_path):
        *_, clean_dataset, _, _ = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        artifact_root = str(tmp_path / "custom_root")
        result = _run(clean_dataset(csv, run_id="explicit_run_abc", artifact_root=artifact_root))
        assert "error" not in result, result
        assert result["run_root"] == str((Path(artifact_root) / "explicit_run_abc").resolve())

    def test_profile_dataset_honors_explicit_run_id(self, tmp_path):
        profile_dataset, *_ = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        artifact_root = str(tmp_path / "custom_root")
        result = _run(profile_dataset(csv, run_id="prof_run_xyz", artifact_root=artifact_root))
        assert "error" not in result, result
        run_dir = Path(artifact_root) / "prof_run_xyz"
        assert run_dir.exists()

    def test_run_id_auto_generated_when_omitted(self, tmp_path):
        """Existing callers (CLI, tests) that never pass run_id must keep working."""
        *_, clean_dataset, _, _ = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(clean_dataset(csv))
        assert "error" not in result, result
        assert Path(result["run_root"]).is_absolute()

    @pytest.mark.parametrize("bad_run_id", ["../../etc", "..", "a/b", "a\\b", "a/../b", ""])
    def test_path_traversal_run_id_rejected(self, tmp_path, bad_run_id):
        """定案 #16: run_id must be a safe slug -- rejected, not sanitized.
        Empty string is excluded from the reject set (means "auto-generate"),
        included here only to document that it's the one falsy exception."""
        if bad_run_id == "":
            pytest.skip("empty run_id means 'auto-generate', not a rejection case")
        *_, clean_dataset, _, _ = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(clean_dataset(csv, run_id=bad_run_id))
        assert result.get("error") is True
        assert result.get("error_type") == "InvalidRunIdError"

    def test_valid_run_id_characters_accepted(self, tmp_path):
        *_, clean_dataset, _, _ = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(clean_dataset(csv, run_id="Run-ID_123"))
        assert "error" not in result, result


# ===========================================================================
# Absolute paths (fixes F1)
# ===========================================================================

class TestAbsolutePaths:
    def test_clean_dataset_cleaned_path_is_absolute(self, tmp_path):
        *_, clean_dataset, _, _ = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(clean_dataset(csv))
        assert result["cleaned_path"], "expected a non-empty cleaned_path"
        assert Path(result["cleaned_path"]).is_absolute()

    def test_clean_dataset_run_root_is_absolute(self, tmp_path):
        *_, clean_dataset, _, _ = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(clean_dataset(csv))
        assert Path(result["run_root"]).is_absolute()

    def test_get_cleaning_plan_plan_path_is_absolute(self, tmp_path):
        _, get_cleaning_plan, *_ = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(get_cleaning_plan(csv))
        assert Path(result["plan_path"]).is_absolute()


# ===========================================================================
# Content hashes (定案 #16 -- MAEDA self-hashes today, but the server should
# eventually carry this; testing what already exists)
# ===========================================================================

class TestContentHashes:
    def test_input_and_output_sha256_present_and_well_formed(self, tmp_path):
        *_, clean_dataset, _, _ = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(clean_dataset(csv))
        assert _SHA256_RE.match(result["input_sha256"]), result["input_sha256"]
        assert _SHA256_RE.match(result["output_sha256"]), result["output_sha256"]

    def test_output_sha256_matches_actual_file_content(self, tmp_path):
        *_, clean_dataset, _, _ = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(clean_dataset(csv))
        assert result["output_sha256"] == _sha256_of(result["cleaned_path"])

    def test_output_bytes_matches_actual_file_size(self, tmp_path):
        *_, clean_dataset, _, _ = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(clean_dataset(csv))
        assert result["output_bytes"] == Path(result["cleaned_path"]).stat().st_size


# ===========================================================================
# execution_plan (C3, #17 target state)
# ===========================================================================

class TestExecutionPlan:
    def test_execution_plan_present_with_required_keys(self, tmp_path):
        *_, clean_dataset, _, _ = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(clean_dataset(csv))
        plan = result["execution_plan"]
        for key in ("plan_id", "planner_mode_requested", "planner_mode_used",
                    "planner_fallback_reason", "steps"):
            assert key in plan, f"Missing execution_plan key: {key}"

    def test_default_planner_mode_is_rule_not_llm(self, tmp_path):
        """clean_dataset's own default is planner_mode='rule' -- must not
        silently try llm when the caller didn't ask for it."""
        *_, clean_dataset, _, _ = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(clean_dataset(csv))
        assert result["execution_plan"]["planner_mode_requested"] == "rule"
        assert result["execution_plan"]["planner_mode_used"] == "rule"
        assert result["execution_plan"]["planner_fallback_reason"] is None

    def test_execution_plan_steps_have_expected_shape(self, tmp_path):
        *_, clean_dataset, _, _ = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(clean_dataset(csv))
        steps = result["execution_plan"]["steps"]
        assert len(steps) > 0
        for step in steps:
            for key in ("step_id", "mcp_tool", "rationale", "risk_level", "confidence", "mutates_dataset"):
                assert key in step, f"Missing step key: {key}"

    def test_execution_plan_not_filtered_to_mutating_tools(self, tmp_path):
        """Unlike changes_summary/executed_steps, execution_plan is the full
        audit trail -- non-mutating steps (profiling, reporting) belong in it."""
        *_, clean_dataset, _, _ = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(clean_dataset(csv))
        steps = result["execution_plan"]["steps"]
        assert any(not s["mutates_dataset"] for s in steps), (
            "expected at least one non-mutating step (e.g. extract_patterns/"
            "generate_report) in the full plan"
        )


# ===========================================================================
# Idempotency (附录 D.2: a real experiment, not a formality -- 附录 B.4 stop
# condition #2 depends on repeated runs of an already-clean input producing
# byte-identical output)
# ===========================================================================

class TestIdempotency:
    def test_repeated_clean_on_already_clean_input_is_stable(self, tmp_path):
        *_, clean_dataset, _, _ = _import_tools()
        clean_csv = _make_clean_csv(tmp_path)

        first = _run(clean_dataset(clean_csv, run_id="idem_round_1"))
        assert "error" not in first, first
        second = _run(clean_dataset(first["cleaned_path"], run_id="idem_round_2"))
        assert "error" not in second, second

        assert first["output_sha256"] == second["input_sha256"], (
            "round 2's input should be exactly round 1's output"
        )
        assert second["output_sha256"] == second["input_sha256"], (
            "cleaning an already-clean file must be a no-op at the content level"
        )


# ===========================================================================
# Internal error propagation (all four MAEDA tools must return the error
# envelope, not crash, when something inside blows up unexpectedly)
# ===========================================================================

class TestInternalErrorPropagation:
    def test_profile_dataset_propagates_internal_error(self, tmp_path, monkeypatch):
        profile_dataset, *_ = _import_tools()
        csv = _make_dirty_csv(tmp_path)

        import mcp_server.tools.profiling as profiling_mod
        def _boom(*a, **kw):
            raise RuntimeError("simulated internal failure")
        monkeypatch.setattr(profiling_mod, "run", _boom)

        result = _run(profile_dataset(csv))
        assert result.get("error") is True
        assert result.get("error_type") == "RuntimeError"

    def test_validate_quality_propagates_internal_error(self, tmp_path, monkeypatch):
        *_, validate_quality, _ = _import_tools()
        csv = _make_dirty_csv(tmp_path)

        import mcp_server.tools.profiling as profiling_mod
        def _boom(*a, **kw):
            raise RuntimeError("simulated internal failure")
        monkeypatch.setattr(profiling_mod, "run", _boom)

        result = _run(validate_quality(csv))
        assert result.get("error") is True
        assert result.get("error_type") == "RuntimeError"

    def test_get_cleaning_plan_propagates_internal_error(self, tmp_path, monkeypatch):
        _, get_cleaning_plan, _, _, _ = _import_tools()
        csv = _make_dirty_csv(tmp_path)

        import mcp_server.tools.profiling as profiling_mod
        def _boom(*a, **kw):
            raise RuntimeError("simulated internal failure")
        monkeypatch.setattr(profiling_mod, "run", _boom)

        result = _run(get_cleaning_plan(csv))
        assert result.get("error") is True
        assert result.get("error_type") == "RuntimeError"

    def test_clean_dataset_propagates_internal_error(self, tmp_path, monkeypatch):
        *_, clean_dataset, _, _ = _import_tools()
        csv = _make_dirty_csv(tmp_path)

        import agent.runner as runner_mod
        def _boom(*a, **kw):
            raise RuntimeError("simulated internal failure")
        monkeypatch.setattr(runner_mod, "run_two_stage", _boom)

        result = _run(clean_dataset(csv))
        assert result.get("error") is True
        assert result.get("error_type") == "RuntimeError"


# ===========================================================================
# Data errors (controlled, not internal-error-shaped)
# ===========================================================================

class TestDataErrors:
    def test_unsupported_format_returns_controlled_error(self, tmp_path):
        """A .parquet extension routes to a real binary-format reader
        (unlike unknown extensions, which fall through to being read as
        permissive CSV text) -- garbage bytes must fail parsing there and
        come back as a controlled error, not a crash."""
        profile_dataset, *_ = _import_tools()
        bad = tmp_path / "data.parquet"
        bad.write_bytes(b"\x00\x01\x02not a real parquet file\xff\xfe")
        result = _run(profile_dataset(str(bad)))
        assert result.get("error") is True

    def test_directory_instead_of_file_returns_controlled_error(self, tmp_path):
        profile_dataset, *_ = _import_tools()
        a_directory = tmp_path / "not_a_file"
        a_directory.mkdir()
        result = _run(profile_dataset(str(a_directory)))
        assert result.get("error") is True

    def test_clean_dataset_nonexistent_file(self, tmp_path):
        *_, clean_dataset, _, _ = _import_tools()
        result = _run(clean_dataset(str(tmp_path / "does_not_exist.csv")))
        assert result.get("error") is True

    def test_validate_quality_nonexistent_file(self, tmp_path):
        *_, validate_quality, _ = _import_tools()
        result = _run(validate_quality(str(tmp_path / "does_not_exist.csv")))
        assert result.get("error") is True


# ===========================================================================
# Atomic writes (mcp_server/tools/_utils.py)
# ===========================================================================

class TestAtomicWrites:
    def test_write_csv_leaves_no_temp_file_on_success(self, tmp_path):
        from mcp_server.tools._utils import write_csv
        df = pd.DataFrame({"a": [1, 2]})
        out = tmp_path / "out.csv"
        write_csv(df, out)
        assert out.exists()
        assert list(tmp_path.glob(".*.tmp")) == []

    def test_write_json_leaves_no_temp_file_on_success(self, tmp_path):
        from mcp_server.tools._utils import write_json
        out = tmp_path / "out.json"
        write_json({"a": 1}, out)
        assert out.exists()
        assert list(tmp_path.glob(".*.tmp")) == []

    def test_failed_write_does_not_leave_partial_output(self, tmp_path):
        """If the write function raises partway through, the real output
        path must not exist (readers must never see a half-written file)."""
        from mcp_server.tools._utils import _atomic_replace
        out = tmp_path / "out.txt"

        def _boom(tmp_path_arg):
            tmp_path_arg.write_text("partial")
            raise RuntimeError("simulated write failure")

        with pytest.raises(RuntimeError):
            _atomic_replace(out, _boom)
        assert not out.exists()
        assert list(tmp_path.glob(".*.tmp")) == []


# ===========================================================================
# needs_review top-level field (附录 B.3 forward-compat)
# ===========================================================================

class TestNeedsReview:
    def test_needs_review_present_and_boolean(self, tmp_path):
        *_, clean_dataset, _, _ = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(clean_dataset(csv))
        assert isinstance(result["needs_review"], bool)

    def test_needs_review_false_for_ordinary_clean(self, tmp_path):
        """No skill in this codebase raises needs_review today (that's TB4
        risk-tiering, not yet built) -- an ordinary run must not claim it."""
        *_, clean_dataset, _, _ = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(clean_dataset(csv))
        assert result["needs_review"] is False
