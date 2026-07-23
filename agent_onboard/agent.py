"""
The onboarding agent.

Flow:
  1. Run deterministic tools -> an evidence bundle (facts, tiers, sources, redacted config).
  2. Hand the evidence to the LLM and let it call read-only tools to resolve ambiguity.
  3. When it submits a resolution, deterministically merge into the canonical spec.

The LLM never parses code and never sees raw secrets. It reasons over evidence and
proposes; humans verify. Parsing and redaction stay deterministic and auditable.
"""
from __future__ import annotations
import json
from pathlib import Path

from .tools import ast_discovery, config_scan, repo_tools
from .schema import build_canonical

MAX_STEPS = 8

TOOL_DECLS = [
    {"name": "find_symbol",
     "description": "Locate where a function/class/variable is defined in the repo. Read-only.",
     "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}},
    {"name": "read_source_excerpt",
     "description": "Read specific lines of a source file (secret-redacted). Use to confirm a tool's "
                    "behaviour or resolve ambiguity. Read-only, bounded to 200 lines.",
     "parameters": {"type": "object", "properties": {
         "path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}},
         "required": ["path", "start_line", "end_line"]}},
    {"name": "submit_resolution",
     "description": "Submit the final resolution once you have enough evidence.",
     "parameters": {"type": "object", "properties": {"resolution": {"type": "object"}},
                    "required": ["resolution"]}},
]

SYSTEM_PROMPT = """You are an agent-onboarding analyst. You are given DETERMINISTIC EVIDENCE
extracted from a git repository by static analysis (an AST engine and a config scanner).
Your job is to RESOLVE the judgment calls the static pass could not, and produce a
resolution object.

Hard rules:
- Trust the deterministic facts (values with tier L1/L2/L3 and a source). Do not invent values.
- You may call read_source_excerpt and find_symbol to gather more evidence before deciding.
- For every tool, recommend read vs write WITH a rationale, but mark
  still_requires_human_verification: true — you never self-certify a permission.
- When a value is tier L3 (runtime-dependent, e.g. an env var), do not guess it;
  recommend confirming it against telemetry.
- If the entry point is ambiguous (multiple candidates), choose one, explain why,
  and list the alternatives.
- Add human-oriented proposals (use_case_category, risk hint) tagged as inference.
- List open_questions_for_human for anything you could not resolve with confidence.

When done, call submit_resolution with an object shaped like:
{
  "entry_point": {"chosen","confidence","rationale","alternatives"},
  "model_resolution": {"value","action"},
  "tool_permissions": [{"tool","llm_recommendation","confidence","rationale","still_requires_human_verification"}],
  "proposed_human_fields": {"use_case_category": {...}, "risk_tier_hint": {...}},
  "open_questions_for_human": ["..."]
}"""


def _gather_evidence(root: Path) -> dict:
    return {
        "ast": ast_discovery.discover(root),
        "config": config_scan.scan(root),
        "git": repo_tools.git_meta(root),
    }


def _validate_resolution(res, evidence) -> list:
    """Deterministic completeness check on a submitted resolution. Returns
    human-readable missing-field descriptions (empty = acceptable)."""
    if not isinstance(res, dict):
        return ["resolution object missing or not a dict"]
    problems = []
    ast_ev = evidence.get("ast", {})
    if ast_ev.get("agents") and not (res.get("entry_point") or {}).get("chosen"):
        problems.append("entry_point.chosen")
    tool_names = {t["name"] for t in ast_ev.get("tools", [])}
    covered = {p.get("tool") for p in res.get("tool_permissions", []) if isinstance(p, dict)}
    missing = sorted(tool_names - covered)
    if missing:
        problems.append("tool_permissions for: " + ", ".join(missing))
    if not res.get("open_questions_for_human"):
        problems.append("open_questions_for_human")
    return problems


def _dispatch(call: dict, root: Path):
    n, a = call["name"], call.get("args", {})
    if n == "find_symbol":
        return repo_tools.find_symbol(root, a["name"])
    if n == "read_source_excerpt":
        return repo_tools.read_source_excerpt(root, a["path"], a["start_line"], a["end_line"])
    return {"error": f"unknown tool {n}"}


def onboard(root: str, llm, verbose: bool = True) -> dict:
    root = Path(root)
    evidence = _gather_evidence(root)
    if verbose:
        ast = evidence["ast"]
        print(f"  [deterministic] framework={ast.get('source_framework')} "
              f"agents={len(ast.get('agents',[]))} tools={len(ast.get('tools',[]))} "
              f"secrets={len(evidence['config']['secret_findings'])}")

    # first message = the evidence bundle (LLM reads facts, never raw source)
    messages = [{"role": "user", "content": json.dumps(evidence, default=str)}]
    resolution = None
    validation = {"first_submission_missing": [], "retried": False}

    for step in range(MAX_STEPS):
        result = llm.converse(SYSTEM_PROMPT, messages, TOOL_DECLS)
        if not result.tool_calls:
            if verbose: print(f"  [llm] step {step+1}: text turn, no tool call — stopping")
            break
        for call in result.tool_calls:
            if call["name"] == "submit_resolution":
                candidate = call.get("args", {}).get("resolution")
                if not validation["retried"]:
                    problems = _validate_resolution(candidate, evidence)
                    if problems:
                        # one corrective round-trip; the second submission is
                        # accepted as-is (gaps stay visible in _meta)
                        validation["first_submission_missing"] = problems
                        validation["retried"] = True
                        messages.append({"role": "model_call", "name": call["name"],
                                         "args": call.get("args", {}),
                                         "thought_signature": call.get("thought_signature")})
                        messages.append({"role": "tool", "name": call["name"],
                                         "content": json.dumps({
                                             "error": "incomplete_resolution",
                                             "missing_fields": problems,
                                             "instruction": "Call submit_resolution again with a "
                                                 "COMPLETE object — keep everything you already "
                                                 "submitted and add the missing fields."})})
                        if verbose:
                            print(f"  [llm] step {step+1}: resolution incomplete "
                                  f"({'; '.join(problems)}) — requested one retry")
                        break
                resolution = candidate
                if verbose: print(f"  [llm] step {step+1}: submitted resolution")
                break
            out = _dispatch(call, root)
            if verbose:
                print(f"  [llm] step {step+1}: {call['name']}({json.dumps(call.get('args',{}))[:60]})")
            # thought_signature: opaque provider token (Gemini 3) that must be echoed
            # back verbatim when this call is replayed — carried through untouched.
            messages.append({"role": "model_call", "name": call["name"], "args": call.get("args", {}),
                             "thought_signature": call.get("thought_signature")})
            messages.append({"role": "tool", "name": call["name"],
                             "content": json.dumps(out, default=str)[:4000]})
        if resolution is not None:
            break

    if resolution is None:
        # steps exhausted without a submission — one final, explicit nudge to submit
        messages.append({"role": "user", "content":
                         "Evidence-gathering budget exhausted. Call submit_resolution NOW "
                         "with your best resolution from the evidence already gathered."})
        result = llm.converse(SYSTEM_PROMPT, messages, TOOL_DECLS)
        for call in result.tool_calls:
            if call["name"] == "submit_resolution":
                resolution = call.get("args", {}).get("resolution")
                if resolution is not None:
                    # nudge submissions are accepted unvalidated (degraded run) —
                    # record it so downstream sees WHY fields may be missing
                    validation["nudge_path"] = True
                    validation["first_submission_missing"] = _validate_resolution(
                        resolution, evidence)
                    if verbose:
                        print("  [llm] final: submitted resolution after nudge")
                break

    if resolution is None:
        resolution = {"open_questions_for_human": ["LLM did not submit a resolution; "
                                                   "deterministic evidence only."]}

    meta = {"llm_backend": type(llm).__name__, "git": evidence["git"],
            "resolution_validation": validation}
    return build_canonical(evidence, resolution, meta)
