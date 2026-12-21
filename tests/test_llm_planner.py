# tests/test_llm_planner.py

import json
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

from agent.contracts.plan import validate_plan, AVAILABLE_TOOLS, VALID_DATASET_REF_PATTERN
from agent.llm_provider import LLMProvider
from agent.llm_planner import LLMPlanner
from agent.skill_registry import SkillRegistry


# =========================================================
# Fixtures
# =========================================================

@pytest.fixture
def skill_registry():
    return SkillRegistry.load_default()


@pytest.fixture
def sample_profiling_report():
    return {
        "row_count": 500,
        "column_count": 8,
        "columns": [
            {"name": "id", "inferred_type": "int", "null_ratio": 0.0, "unique_ratio": 1.0},
            {"name": "name", "inferred_type": "str", "null_ratio": 0.05, "unique_ratio": 0.9},
            {"name": "email", "inferred_type": "str", "null_ratio": 0.12, "unique_ratio": 0.85},
            {"name": "age", "inferred_type": "int", "null_ratio": 0.03, "unique_ratio": 0.15},
        ],
        "issues_detected": ["missing_values", "possible_duplicates"],
        "duplicates": {"duplicate_row_ratio": 0.04},
        "outliers": {"outlier_row_ratio": 0.0},
    }


@pytest.fixture
def sample_intent():
    return {
        "dataset_path": "demo_data/test.csv",
        "detected_issues": ["missing_values", "possible_duplicates"],
    }


@pytest.fixture
def sample_constraints():
    return {
        "min_confidence_to_execute": 0.70,
        "min_confidence_by_tool": {
            "extract_patterns": 0.20,
            "compute_metrics": 0.20,
            "generate_report": 0.20,
        },
    }


VALID_LLM_PLAN_JSON = json.dumps({
    "intent": {
        "dataset_path": "demo_data/test.csv",
        "detected_issues": ["missing_values", "possible_duplicates"],
    },
    "steps": [
        {
            "step_id": "step_01_pattern_extraction",
            "skill_name": "Dirty Pattern Extraction",
            "mcp_tool": "extract_patterns",
            "depends_on": [],
            "inputs": {"dataset_ref": "v0_raw", "requires": []},
            "params": {},
            "expected_outputs": [],
            "effects": {
                "mutates_dataset": False,
                "produces_new_dataset_version": False,
                "new_dataset_ref": None,
                "produces_diff": False,
                "reversible": "not_applicable",
            },
            "decision": {
                "why": "Extract patterns from profiling data",
                "signals": ["profiling_available"],
                "risk_level": "low",
                "assumptions": [],
                "confidence": 0.90,
            },
            "guards": {
                "preconditions": [],
                "postconditions": [],
                "on_guard_fail": "continue_with_warning",
            },
        },
        {
            "step_id": "step_02_handle_missing",
            "skill_name": "Missing Value Handling",
            "mcp_tool": "handle_missing",
            "depends_on": ["step_01_pattern_extraction"],
            "inputs": {"dataset_ref": "v0_raw", "requires": []},
            "params": {"strategy": {"numeric": "median", "categorical": "mode"}},
            "expected_outputs": [],
            "effects": {
                "mutates_dataset": True,
                "produces_new_dataset_version": True,
                "new_dataset_ref": "v1",
                "produces_diff": True,
                "reversible": "reversible_with_diff",
            },
            "decision": {
                "why": "12% missing in email column",
                "signals": ["missing_values"],
                "risk_level": "medium",
                "assumptions": [],
                "confidence": 0.78,
            },
            "guards": {
                "preconditions": [],
                "postconditions": [],
                "on_guard_fail": "halt",
            },
        },
        {
            "step_id": "step_03_deduplicate",
            "skill_name": "Deduplication",
            "mcp_tool": "deduplicate",
            "depends_on": ["step_02_handle_missing"],
            "inputs": {"dataset_ref": "current", "requires": []},
            "params": {},
            "expected_outputs": [],
            "effects": {
                "mutates_dataset": True,
                "produces_new_dataset_version": True,
                "new_dataset_ref": "v2",
                "produces_diff": True,
                "reversible": "reversible_with_diff",
            },
            "decision": {
                "why": "4% duplicate rows detected",
                "signals": ["duplicates"],
                "risk_level": "high",
                "assumptions": [],
                "confidence": 0.65,
            },
            "guards": {
                "preconditions": [],
                "postconditions": [],
                "on_guard_fail": "halt",
            },
        },
        {
            "step_id": "step_04_compute_metrics",
            "skill_name": "Quality Metrics",
            "mcp_tool": "compute_metrics",
            "depends_on": ["step_03_deduplicate"],
            "inputs": {"dataset_ref": "current", "requires": []},
            "params": {},
            "expected_outputs": [],
            "effects": {
                "mutates_dataset": False,
                "produces_new_dataset_version": False,
                "new_dataset_ref": None,
                "produces_diff": False,
                "reversible": "not_applicable",
            },
            "decision": {
                "why": "Quantify cleaning impact",
                "signals": ["end_of_cleaning"],
                "risk_level": "low",
                "assumptions": [],
                "confidence": 0.95,
            },
            "guards": {
                "preconditions": [],
                "postconditions": [],
                "on_guard_fail": "continue_with_warning",
            },
        },
        {
            "step_id": "step_05_generate_report",
            "skill_name": "Cleaning Report",
            "mcp_tool": "generate_report",
            "depends_on": ["step_04_compute_metrics"],
            "inputs": {"dataset_ref": "current", "requires": []},
            "params": {},
            "expected_outputs": [],
            "effects": {
                "mutates_dataset": False,
                "produces_new_dataset_version": False,
                "new_dataset_ref": None,
                "produces_diff": False,
                "reversible": "not_applicable",
            },
            "decision": {
                "why": "Generate final cleaning report",
                "signals": ["final_step"],
                "risk_level": "low",
                "assumptions": [],
                "confidence": 0.95,
            },
            "guards": {
                "preconditions": [],
                "postconditions": [],
                "on_guard_fail": "continue_with_warning",
            },
        },
    ],
})


# =========================================================
# Tests: LLMProvider
# =========================================================

class TestLLMProvider:
    def test_extract_json_raw(self):
        text = '{"key": "value"}'
        result = LLMProvider._extract_json(text)
        assert result == {"key": "value"}

    def test_extract_json_from_code_fence(self):
        text = 'Here is the plan:\n```json\n{"key": "value"}\n```\nDone.'
        result = LLMProvider._extract_json(text)
        assert result == {"key": "value"}

    def test_extract_json_from_fence_no_lang(self):
        text = '```\n{"key": 123}\n```'
        result = LLMProvider._extract_json(text)
        assert result == {"key": 123}

    def test_extract_json_embedded(self):
        text = 'Some text before {"a": 1, "b": 2} some text after'
        result = LLMProvider._extract_json(text)
        assert result == {"a": 1, "b": 2}

    def test_extract_json_fails_on_garbage(self):
        with pytest.raises(ValueError, match="Could not extract JSON"):
            LLMProvider._extract_json("no json here at all")


# =========================================================
# Tests: LLMPlanner._postprocess_plan
# =========================================================

class TestPostprocessPlan:
    def _make_planner(self, skill_registry):
        mock_llm = MagicMock()
        return LLMPlanner(skill_registry, llm_provider=mock_llm)

    def test_fills_missing_intent(self, skill_registry):
        planner = self._make_planner(skill_registry)
        raw = {"steps": []}
        result = planner._postprocess_plan(
            raw,
            dataset_path="test.csv",
            intent={"dataset_path": "test.csv", "detected_issues": []},
            global_constraints={},
            artifacts_base_dir="/tmp",
        )
        assert "intent" in result
        assert result["intent"]["dataset_path"] == "test.csv"

    def test_fills_missing_step_fields(self, skill_registry):
        planner = self._make_planner(skill_registry)
        raw = {
            "intent": {"dataset_path": "test.csv", "detected_issues": []},
            "steps": [
                {
                    "step_id": "test_step",
                    "mcp_tool": "extract_patterns",
                }
            ],
        }
        result = planner._postprocess_plan(
            raw,
            dataset_path="test.csv",
            intent={"dataset_path": "test.csv", "detected_issues": []},
            global_constraints={},
            artifacts_base_dir="/tmp",
        )
        step = result["steps"][0]
        assert "inputs" in step
        assert "dataset_ref" in step["inputs"]
        assert "params" in step
        assert "effects" in step
        assert "guards" in step
        assert "decision" in step

    def test_preserves_existing_fields(self, skill_registry):
        planner = self._make_planner(skill_registry)
        raw = {
            "intent": {"dataset_path": "my.csv", "detected_issues": ["dup"]},
            "steps": [
                {
                    "step_id": "s1",
                    "mcp_tool": "deduplicate",
                    "inputs": {"dataset_ref": "v0_raw", "requires": []},
                    "params": {"subset": ["id"]},
                    "effects": {
                        "produces_new_dataset_version": True,
                        "produces_diff": True,
                    },
                    "guards": {"on_guard_fail": "rollback_and_halt"},
                    "decision": {
                        "why": "custom reason",
                        "confidence": 0.55,
                        "risk_level": "high",
                    },
                }
            ],
        }
        result = planner._postprocess_plan(
            raw,
            dataset_path="my.csv",
            intent={"dataset_path": "my.csv", "detected_issues": ["dup"]},
            global_constraints={},
            artifacts_base_dir="/tmp",
        )
        step = result["steps"][0]
        assert step["params"] == {"subset": ["id"]}
        assert step["decision"]["why"] == "custom reason"
        assert step["decision"]["confidence"] == 0.55
        # every step reads the current version (execution contract "2", H5)
        assert step["inputs"]["dataset_ref"] == "current"

    def test_adds_plan_metadata(self, skill_registry):
        planner = self._make_planner(skill_registry)
        raw = {
            "intent": {"dataset_path": "t.csv", "detected_issues": []},
            "steps": [],
        }
        result = planner._postprocess_plan(
            raw,
            dataset_path="t.csv",
            intent={"dataset_path": "t.csv", "detected_issues": []},
            global_constraints={"min_confidence_to_execute": 0.7},
            artifacts_base_dir="/tmp/artifacts",
        )
        assert "plan_id" in result
        assert result["plan_id"].startswith("plan_")
        assert "created_at" in result
        assert "global_constraints" in result
        assert "artifacts" in result


# =========================================================
# Tests: LLMPlanner.build_plan fallback
# =========================================================

class TestLLMPlannerFallback:
    def test_fallback_on_llm_failure(
        self, skill_registry, sample_profiling_report, sample_intent, sample_constraints
    ):
        """When LLM raises, build_plan returns rule-based plan instead of crashing."""
        mock_llm = MagicMock()
        mock_llm.generate_json.side_effect = RuntimeError("API down")

        planner = LLMPlanner(skill_registry, llm_provider=mock_llm, max_retries=0)
        plan = planner.build_plan(
            dataset_path="demo_data/test.csv",
            profiling_report=sample_profiling_report,
            intent=sample_intent,
            global_constraints=sample_constraints,
            artifacts_base_dir="/tmp/art",
            include_profiling_step=False,
        )

        # Should succeed with rule-based fallback
        assert "steps" in plan
        assert len(plan["steps"]) > 0
        assert "rule-based" in plan.get("plan_notes", "").lower() or "fallback" in plan.get("plan_notes", "").lower()

    def test_success_with_valid_llm_response(
        self, skill_registry, sample_profiling_report, sample_intent, sample_constraints
    ):
        """When LLM returns valid plan JSON, it should be used directly."""
        mock_llm = MagicMock()
        mock_llm.generate_json.return_value = json.loads(VALID_LLM_PLAN_JSON)

        planner = LLMPlanner(skill_registry, llm_provider=mock_llm, max_retries=0)
        plan = planner.build_plan(
            dataset_path="demo_data/test.csv",
            profiling_report=sample_profiling_report,
            intent=sample_intent,
            global_constraints=sample_constraints,
            artifacts_base_dir="/tmp/art",
            include_profiling_step=False,
        )

        assert len(plan["steps"]) == 5
        assert plan["steps"][0]["mcp_tool"] == "extract_patterns"
        assert plan["steps"][1]["mcp_tool"] == "handle_missing"
        assert "LLM" in plan.get("plan_notes", "")

    def test_valid_llm_plan_passes_contract_validation(self):
        """The sample LLM plan JSON should pass validate_plan()."""
        plan = json.loads(VALID_LLM_PLAN_JSON)
        validate_plan(plan)  # Should not raise


# =========================================================
# Tests: Skill Catalog
# =========================================================

class TestSkillCatalog:
    def test_skill_catalog_includes_all_tools(self, skill_registry):
        mock_llm = MagicMock()
        planner = LLMPlanner(skill_registry, llm_provider=mock_llm)
        catalog = planner._get_skill_catalog()

        # Catalog should mention key tools
        for tool in ["normalize_schema", "handle_missing", "deduplicate", "handle_outliers"]:
            assert tool in catalog, f"Skill catalog missing tool: {tool}"

    def test_skill_catalog_is_cached(self, skill_registry):
        mock_llm = MagicMock()
        planner = LLMPlanner(skill_registry, llm_provider=mock_llm)
        c1 = planner._get_skill_catalog()
        c2 = planner._get_skill_catalog()
        assert c1 is c2  # Same object (cached)


# =========================================================
# Tests: Dataset ref validation (regex)
# =========================================================

class TestDatasetRefPattern:
    @pytest.mark.parametrize("ref", [
        "current", "initial", "raw", "v0", "v0_raw",
        "v1", "v2", "v3", "v4", "v5", "v10", "v99",
        "v4_raw", "v10_raw",
    ])
    def test_valid_refs(self, ref):
        assert VALID_DATASET_REF_PATTERN.match(ref)

    @pytest.mark.parametrize("ref", [
        "v", "vX", "latest", "v-1", "v0raw", "v_0",
        "", "  ", "v0 ", "V1",
    ])
    def test_invalid_refs(self, ref):
        assert not VALID_DATASET_REF_PATTERN.match(ref)


# =========================================================
# Tests: Truncation
# =========================================================

class TestTruncation:
    def test_truncate_large_report(self, skill_registry):
        mock_llm = MagicMock()
        planner = LLMPlanner(skill_registry, llm_provider=mock_llm)

        report = {
            "row_count": 1000,
            "columns": [{"name": f"col_{i}", "null_ratio": 0.0} for i in range(80)],
        }
        truncated = planner._truncate_profiling_report(report)
        assert len(truncated["columns"]) == 50
        assert "_note" in truncated

    def test_no_truncation_for_small_report(self, skill_registry):
        mock_llm = MagicMock()
        planner = LLMPlanner(skill_registry, llm_provider=mock_llm)

        report = {"row_count": 100, "columns": [{"name": "a"}]}
        truncated = planner._truncate_profiling_report(report)
        assert len(truncated["columns"]) == 1
        assert "_note" not in truncated

    def test_scope_columns_survive_truncation_past_budget(self, skill_registry):
        """附录 U.8: a column named in intent.column_scope must survive
        even if it falls past the positional budget — this is the whole
        point of the relevance-first rewrite (was a silent drop before)."""
        mock_llm = MagicMock()
        planner = LLMPlanner(skill_registry, llm_provider=mock_llm)

        report = {
            "row_count": 1000,
            "columns": [{"name": f"col_{i}", "null_ratio": 0.0} for i in range(80)] + [
                {"name": "revenue", "null_ratio": 0.4}
            ],  # revenue is column 81 — past the old columns[:50] cutoff
        }
        intent = {"column_scope": {"columns": ["revenue"]}}
        truncated = planner._truncate_profiling_report(report, intent)
        names = [c["name"] for c in truncated["columns"]]
        assert "revenue" in names
        assert len(truncated["columns"]) == 50
        assert "_note" in truncated

    def test_no_intent_keeps_plain_positional_truncation(self, skill_registry):
        """Without intent, behavior must be unchanged from before U.8."""
        mock_llm = MagicMock()
        planner = LLMPlanner(skill_registry, llm_provider=mock_llm)

        report = {
            "row_count": 1000,
            "columns": [{"name": f"col_{i}", "null_ratio": 0.0} for i in range(80)] + [
                {"name": "revenue", "null_ratio": 0.4}
            ],
        }
        truncated = planner._truncate_profiling_report(report)
        names = [c["name"] for c in truncated["columns"]]
        assert "revenue" not in names
        assert names == [f"col_{i}" for i in range(50)]


# =========================================================
# Tests: Dataset ref chain fix
# =========================================================

class TestFixDatasetRefChain:
    def test_fixes_v0_raw_after_mutation(self):
        """Steps after a mutating step should NOT reference v0_raw."""
        steps = [
            {
                "step_id": "s1",
                "mcp_tool": "normalize_schema",
                "inputs": {"dataset_ref": "v0_raw"},
                "effects": {"produces_new_dataset_version": True, "new_dataset_ref": "v1"},
            },
            {
                "step_id": "s2",
                "mcp_tool": "handle_missing",
                "inputs": {"dataset_ref": "v0_raw"},  # BUG: should be current
                "effects": {"produces_new_dataset_version": True, "new_dataset_ref": "v2"},
            },
            {
                "step_id": "s3",
                "mcp_tool": "compute_metrics",
                "inputs": {"dataset_ref": "v0_raw"},  # BUG: should be current
                "effects": {"produces_new_dataset_version": False},
            },
        ]
        LLMPlanner._fix_dataset_ref_chain(steps)

        # s1 stays as v0_raw (first step, no prior mutation)
        assert steps[0]["inputs"]["dataset_ref"] == "v0_raw"
        # s2 should be fixed to current
        assert steps[1]["inputs"]["dataset_ref"] == "current"
        # s3 should be fixed to current
        assert steps[2]["inputs"]["dataset_ref"] == "current"

    def test_preserves_correct_refs(self):
        """Steps that already use 'current' should not be changed."""
        steps = [
            {
                "step_id": "s1",
                "mcp_tool": "normalize_schema",
                "inputs": {"dataset_ref": "v0_raw"},
                "effects": {"produces_new_dataset_version": True, "new_dataset_ref": "v1"},
            },
            {
                "step_id": "s2",
                "mcp_tool": "handle_missing",
                "inputs": {"dataset_ref": "current"},  # correct
                "effects": {"produces_new_dataset_version": True, "new_dataset_ref": "v2"},
            },
            {
                "step_id": "s3",
                "mcp_tool": "compute_metrics",
                "inputs": {"dataset_ref": "current"},  # correct
                "effects": {"produces_new_dataset_version": False},
            },
        ]
        LLMPlanner._fix_dataset_ref_chain(steps)

        assert steps[0]["inputs"]["dataset_ref"] == "v0_raw"
        assert steps[1]["inputs"]["dataset_ref"] == "current"
        assert steps[2]["inputs"]["dataset_ref"] == "current"

    def test_no_mutation_no_fix(self):
        """If no mutating steps, v0_raw should be preserved."""
        steps = [
            {
                "step_id": "s1",
                "mcp_tool": "extract_patterns",
                "inputs": {"dataset_ref": "v0_raw"},
                "effects": {"produces_new_dataset_version": False},
            },
            {
                "step_id": "s2",
                "mcp_tool": "compute_metrics",
                "inputs": {"dataset_ref": "v0_raw"},
                "effects": {"produces_new_dataset_version": False},
            },
        ]
        LLMPlanner._fix_dataset_ref_chain(steps)

        assert steps[0]["inputs"]["dataset_ref"] == "v0_raw"
        assert steps[1]["inputs"]["dataset_ref"] == "v0_raw"


# =========================================================
# 附录 CS.2 条件 2 / CT.3 / CV.3 — glossary_coverage guidance
# =========================================================

class TestGlossaryCoverageGuidance:
    """MAEDA's `glossary_coverage` reaches this planner's prompt whether or not
    anything explains it (`_build_user_prompt` dumps the whole intent). CU.1
    measured it as non-constant across 阶段 4 (2 of 6 data sources resolve to
    "absent"), so the prompt now states what the field means and what it must
    not change. Offline only — asserting template text, never an LLM call."""

    def _prompt(self, planner, sample_profiling_report, sample_constraints, intent):
        return planner._build_user_prompt(
            dataset_path="demo_data/test.csv",
            profiling_report=sample_profiling_report,
            intent=intent,
            global_constraints=sample_constraints,
            include_profiling_step=True,
        )

    @pytest.fixture
    def planner(self, skill_registry):
        return LLMPlanner(skill_registry)

    @pytest.mark.parametrize("coverage", ["full", "partial", "absent"])
    def test_guidance_is_emitted_for_every_value(
        self, planner, sample_profiling_report, sample_constraints, sample_intent, coverage
    ):
        """Gated on the KEY, not on the value: 阶段 4 runs 87 `full` and 13
        `absent` cases (CU.1) and every one of them must see the same
        instruction text, otherwise the prompt itself becomes a second
        covariate that tracks the first."""
        intent = {**sample_intent, "glossary_coverage": coverage}
        prompt = self._prompt(planner, sample_profiling_report, sample_constraints, intent)
        assert "## Reading `glossary_coverage`" in prompt
        # the three things CS.2 条件 2 requires the text to cover
        assert '"absent": no curated definition is available' in prompt
        assert "do not state a business definition you inferred from its name" in prompt
        assert "MUST NOT affect which steps you include" in prompt

    def test_no_guidance_when_the_caller_never_sends_the_field(
        self, planner, sample_profiling_report, sample_constraints, sample_intent
    ):
        prompt = self._prompt(planner, sample_profiling_report, sample_constraints, sample_intent)
        assert "glossary_coverage" not in prompt

    def test_guidance_sits_between_the_intent_and_the_constraints(
        self, planner, sample_profiling_report, sample_constraints, sample_intent
    ):
        """Placement is load-bearing: the note has to be readable next to the
        value it explains, and it must not land inside the numbered Critical
        Rules, where every neighbour is a rule about what to PUT IN the plan."""
        intent = {**sample_intent, "glossary_coverage": "absent"}
        prompt = self._prompt(planner, sample_profiling_report, sample_constraints, intent)
        assert (
            prompt.index("## Intent")
            < prompt.index("## Reading `glossary_coverage`")
            < prompt.index("## Global Constraints")
        )

    def test_the_existing_user_prompt_sections_are_untouched(
        self, planner, sample_profiling_report, sample_constraints, sample_intent
    ):
        intent = {**sample_intent, "glossary_coverage": "absent"}
        with_field = self._prompt(planner, sample_profiling_report, sample_constraints, intent)
        without = self._prompt(planner, sample_profiling_report, sample_constraints, sample_intent)
        for section in ("## Dataset", "## Profiling Report", "## Intent",
                        "## Global Constraints", "## Configuration"):
            assert section in with_field and section in without
        # removing the added block reproduces the old prompt verbatim
        def shown(value):  # the prompt's copy carries base names only (S14)
            return {**value, "dataset_path": Path(value["dataset_path"]).name}

        sample_intent, intent = shown(sample_intent), shown(intent)
        head, _, tail = with_field.partition(planner._GLOSSARY_COVERAGE_GUIDANCE)
        assert head + tail == without.replace(
            json.dumps(sample_intent, indent=2, ensure_ascii=False),
            json.dumps(intent, indent=2, ensure_ascii=False),
        )

    def test_the_system_prompt_did_not_gain_a_rule(self, planner):
        """The 19 Critical Rules are numbered and cross-referenced (rules 13
        and 14 by name, in the new text). Adding a 20th would renumber nothing
        but would put a 'do not let this change the plan' instruction in a list
        where every other entry changes the plan."""
        system = planner._build_system_prompt()
        assert "glossary" not in system.lower()
        assert "19. For normalize_dates params:" in system
        assert "13. For handle_missing params" in system
        assert "14. For handle_outliers params" in system

    def test_the_guidance_defers_to_the_skip_column_rules(self, planner):
        """Rules 13/14 tell the model to read column NAMES to decide
        skip_columns. A flat 'never infer meaning from column names' would
        quietly cancel them — the safest heuristics in the prompt."""
        assert "does not weaken Critical Rules 13 and 14" in planner._GLOSSARY_COVERAGE_GUIDANCE
