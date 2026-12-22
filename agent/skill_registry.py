# agent/skill_registry.py

from __future__ import annotations

from typing import Any, Dict, Optional


class SkillRegistry:
    """
    Registry of planner-usable skills.

    NOTE:
    - "tools" are executable implementations in mcp_server/tools/.
    - "skills" are planner-facing templates that reference a tool + default inputs/effects.
    """

    def __init__(self, skills: Optional[Dict[str, Dict[str, Any]]] = None):
        self.skills: Dict[str, Dict[str, Any]] = skills or {}

    # =========================
    # Factory
    # =========================
    @classmethod
    def load_default(cls) -> "SkillRegistry":
        skills: Dict[str, Dict[str, Any]] = {
            # ---- core ----
            "profile": {
                "mcp_tool": "profile_dataset",
                "inputs": {"dataset_ref": "current"},
                "effects": {
                    "produces_new_dataset_version": False,
                    "produces_diff": False,
                },
            },

            # ---- transforms (mutate dataset) ----
            "normalize_schema": {
                "mcp_tool": "normalize_schema",
                "inputs": {"dataset_ref": "current"},
                "effects": {"produces_new_dataset_version": True, "produces_diff": True},
            },
            "handle_missing": {
                "mcp_tool": "handle_missing",
                "inputs": {"dataset_ref": "current"},
                "effects": {"produces_new_dataset_version": True, "produces_diff": True},
            },
            "repair_magnitude": {
                "mcp_tool": "repair_magnitude",
                "inputs": {"dataset_ref": "current"},
                "effects": {"produces_new_dataset_version": True, "produces_diff": True},
            },
            "deduplicate": {
                "mcp_tool": "deduplicate",
                "inputs": {"dataset_ref": "current"},
                "effects": {"produces_new_dataset_version": True, "produces_diff": True},
            },
            "handle_outliers": {
                "mcp_tool": "handle_outliers",
                "inputs": {"dataset_ref": "current"},
                "effects": {"produces_new_dataset_version": True, "produces_diff": True},
            },
            "clean_strings": {
                "mcp_tool": "clean_strings",
                "inputs": {"dataset_ref": "current"},
                "effects": {"produces_new_dataset_version": True, "produces_diff": True},
            },
            "coerce_types": {
                "mcp_tool": "coerce_types",
                "inputs": {"dataset_ref": "current"},
                "effects": {"produces_new_dataset_version": True, "produces_diff": True},
            },
            "normalize_dates": {
                "mcp_tool": "normalize_dates",
                "inputs": {"dataset_ref": "current"},
                "effects": {"produces_new_dataset_version": True, "produces_diff": True},
            },

            # ---- analysis / reporting (no dataset mutation) ----
            "extract_patterns": {
                "mcp_tool": "extract_patterns",
                "inputs": {"dataset_ref": "current"},
                "effects": {"produces_new_dataset_version": False, "produces_diff": False},
            },
            "validate_data": {
                "mcp_tool": "validate_data",
                "inputs": {"dataset_ref": "current"},
                "effects": {"produces_new_dataset_version": False, "produces_diff": False},
            },
            "compute_metrics": {
                "mcp_tool": "compute_metrics",
                "inputs": {"dataset_ref": "current"},
                "effects": {"produces_new_dataset_version": False, "produces_diff": False},
            },
            "generate_report": {
                "mcp_tool": "generate_report",
                "inputs": {"dataset_ref": "current"},
                "effects": {"produces_new_dataset_version": False, "produces_diff": False},
            },

            # ---- optional safety tool ----
            "rollback": {
                "mcp_tool": "rollback",
                "inputs": {"dataset_ref": "current"},
                "effects": {"produces_new_dataset_version": False, "produces_diff": False},
            },
        }

        return cls(skills)

    # =========================
    # Query APIs
    # =========================
    def list_skills(self):
        return list(self.skills.keys())

    def get_skill(self, name: str):
        return self.skills.get(name)
