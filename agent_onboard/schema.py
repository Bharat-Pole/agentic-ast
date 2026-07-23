"""
Builds the final canonical spec.

Layering rule (the whole point of the architecture):
  - Deterministic FACTS (L1/L2/L3 + source) are authoritative and never overwritten.
  - LLM RESOLUTIONS sit in a parallel block, tagged source="llm_inference", as
    proposals with confidence + rationale. They resolve ambiguity; they never
    silently replace a fact, and they never self-certify (verified_flag stays false).
  - A human verifies everything in `open_questions` and every tool permission.
"""
from __future__ import annotations
import hashlib
import json as _json


def build_canonical(evidence: dict, resolution: dict, meta: dict) -> dict:
    ast = evidence["ast"]
    cfg = evidence["config"]
    res = resolution or {}

    # prompts deduped by content hash: repos with dead agent copies repeat the
    # same multi-KB instructions verbatim — store the text once, list every
    # agent/location sharing it. A dead copy whose prompt DIFFERS from the live
    # one shows up as a separate entry, which is evidence, not noise.
    prompts, by_hash = [], {}
    for a in ast.get("agents", []):
        sp = a["fields"].get("system_prompt_ref")
        if not sp:
            continue
        raw = sp if isinstance(sp, str) else _json.dumps(sp, sort_keys=True, default=str)
        h = hashlib.sha256(raw.encode()).hexdigest()[:12]
        if h in by_hash:
            by_hash[h]["shared_by"].append(
                {"agent": a["name"], "location": a.get("location"),
                 "reachable": a.get("reachable", True)})
            continue
        entry = {"agent": a["name"], "system_prompt_ref": sp, "sha256_12": h,
                 "shared_by": [{"agent": a["name"], "location": a.get("location"),
                                "reachable": a.get("reachable", True)}],
                 "provenance": ast["provenance"].get(f"agents.{a['name']}.system_prompt_ref")}
        by_hash[h] = entry
        prompts.append(entry)

    tools_out = []
    rec_by_tool = {p["tool"]: p for p in res.get("tool_permissions", [])}
    for t in ast.get("tools", []):
        rec = rec_by_tool.get(t["name"], {})
        tools_out.append({
            "name": t["name"],
            "tool_permission_detected": t["tool_permission"],   # deterministic
            "llm_recommendation": rec.get("llm_recommendation"),
            "llm_confidence": rec.get("confidence"),
            "llm_rationale": rec.get("rationale"),
            "verified_flag": False,                              # human still verifies
            "detection_evidence": t.get("permission_evidence"),
            "schema": t.get("schema"),
            "handler": t.get("handler"),
            "registered_at": t.get("registered_at"),
        })

    entry = res.get("entry_point", {})
    model_block = ast.get("model", {})
    model_res = res.get("model_resolution", {})

    return {
        "_meta": {
            "generated_by": "agent_onboard",
            "llm_backend": meta.get("llm_backend"),
            "framework": ast.get("source_framework"),
            "detection_evidence": ast.get("detection_evidence"),
            "git": meta.get("git"),
            "module_count": ast.get("module_count"),
            "resolution_validation": meta.get("resolution_validation"),
            "boundary_note": "LLM reasoned over deterministic evidence; it did not parse "
                             "code or view raw secrets. All permissions and open questions "
                             "require human verification.",
        },

        # ---- canonical groups (populated as far as static + reasoning allow) ----
        "identity": {
            "agent_name": {"value": entry.get("chosen"), "source": "ast+llm"},
            "use_case_category": res.get("proposed_human_fields", {}).get("use_case_category"),
        },
        "lifecycle_risk": {
            "risk_tier_hint": res.get("proposed_human_fields", {}).get("risk_tier_hint"),
            "lifecycle_status": {"value": "sandbox", "source": "system_default"},
        },
        "model": {
            "model_primary": model_block.get("model_primary"),
            "resolution": model_res,
            "generation": {k: v for k, v in model_block.items() if k != "model_primary"},
        },
        "prompt_instruction": {"prompts": prompts},
        "tooling_mcp": {"tools": tools_out},
        "orchestration": {
            "orchestration_type": ast.get("orchestration", {}).get("orchestration_type"),
            "entry_point": {
                "chosen": entry.get("chosen"),
                "confidence": entry.get("confidence"),
                "rationale": entry.get("rationale"),
                "alternatives": entry.get("alternatives", []),
                "candidates_detected": ast.get("orchestration", {}).get("entry_point_candidates", []),
            },
            "sub_agents": ast.get("orchestration", {}).get("sub_agents", []),
            "graph": ast.get("graph", {}),
        },
        "config_surface": {
            "reads": cfg.get("config_reads", []),
            "env_example_keys": cfg.get("env_example_keys", []),
            "required_unresolved": list(dict.fromkeys(cfg.get("required_unresolved", []))),
        },
        "security_findings": {
            "secrets": cfg.get("secret_findings", []),   # already redacted
        },

        # ---- provenance + governance ----
        "provenance": ast.get("provenance", {}),
        "build_blockers": {
            **ast.get("build_blockers", {}),
            "required_config_unresolved": list(dict.fromkeys(cfg.get("required_unresolved", []))),
            "hardcoded_credentials": list(dict.fromkeys(
                s["identifier"] for s in cfg.get("secret_findings", []))),
        },
        "open_questions_for_human": res.get("open_questions_for_human", []),
    }
