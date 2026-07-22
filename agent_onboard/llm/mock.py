"""
Mock LLM — deterministic stand-in so the whole agent loop is testable without a key.

It simulates a realistic reasoning session:
  1. reads a source excerpt of an ambiguous handler to confirm a permission,
  2. then submits a full resolution (root choice, permission confirmations,
     L3 resolution notes, human-field proposals, open questions).

It reads the evidence bundle to make its scripted answers track the real repo,
so the end-to-end output is meaningful, not canned.
"""
from __future__ import annotations
import json
from .base import BaseLLM, LLMResult


class MockLLM(BaseLLM):
    def __init__(self):
        self.step = 0

    def converse(self, system, messages, tools):
        self.step += 1
        evidence = json.loads(messages[0]["content"])
        tools_found = evidence.get("ast", {}).get("tools", [])
        orch = evidence.get("ast", {}).get("orchestration", {})
        model = evidence.get("ast", {}).get("model", {})

        # STEP 1 — inspect one defaulted-write tool's handler to justify the call
        defaulted = next((t for t in tools_found
                          if "defaulting to write" in (t.get("permission_evidence") or "")), None)
        if self.step == 1 and defaulted:
            return LLMResult(tool_calls=[{"name": "find_symbol",
                                          "args": {"name": defaulted.get("handler") or defaulted["name"]}}])
        if self.step == 2 and defaulted:
            return LLMResult(tool_calls=[{"name": "read_source_excerpt",
                                          "args": {"path": "src/customer_service/tools/log_interaction.py",
                                                   "start_line": 1, "end_line": 30}}])

        # FINAL — submit a full resolution grounded in the evidence
        entry_cands = orch.get("entry_point_candidates") or [orch.get("entry_point")]
        model_val = (model.get("model_primary") or {}).get("value")
        model_tier = (model.get("model_primary") or {}).get("tier")

        permissions = []
        for t in tools_found:
            name = t["name"]
            ev = t.get("permission_evidence", "")
            if t["tool_permission"] == "write":
                rationale = f"handler shows a mutating/persisting call ({ev.split('mutating call:')[-1].strip()[:40]})" \
                            if "mutating" in ev else "name and handler indicate a state change"
                rec = "write"
            else:
                rationale = "handler performs lookups only, no persistence observed"
                rec = "read"
            permissions.append({"tool": name, "llm_recommendation": rec,
                                "confidence": "high" if "mutating" in ev or "HTTP" in ev else "medium",
                                "rationale": rationale, "still_requires_human_verification": True})

        resolution = {
            "entry_point": {
                "chosen": entry_cands[0] if entry_cands else None,
                "confidence": "high" if len(entry_cands) == 1 else "medium",
                "rationale": ("single coordinator candidate; other prompts are its sub-agents"
                              if len(entry_cands) == 1 else
                              "multiple candidates — chose by naming/traffic; confirm with owner"),
                "alternatives": entry_cands[1:],
            },
            "model_resolution": {
                "value": model_val,
                "action": ("confirm against telemetry — source shows a default that production may override"
                           if model_tier and model_tier.startswith("L") and model_tier != "L1"
                           else "literal in source, no telemetry check needed"),
            },
            "tool_permissions": permissions,
            "proposed_human_fields": {
                "use_case_category": {"value": "customer_support",
                                      "confidence": "high",
                                      "rationale": "prompts describe support/refund/shipping/account handling",
                                      "source": "llm_inference"},
                "risk_tier_hint": {"value": "medium-high",
                                   "confidence": "medium",
                                   "rationale": "performs financial writes (refunds) — elevate for review",
                                   "source": "llm_inference"},
            },
            "open_questions_for_human": [
                "Confirm production model via telemetry — source default may be overridden.",
                "process_refund performs financial writes; confirm whether a human approval gate exists or is required.",
                "Confirm COORDINATOR is the deployed entry point (no manifest was found in the repo).",
            ],
        }
        return LLMResult(tool_calls=[{"name": "submit_resolution", "args": {"resolution": resolution}}])
