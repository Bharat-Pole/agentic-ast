# agent_onboard

An agentic pipeline that traverses any Python agent repo and emits the canonical
onboarding spec — with L1/L2/L3 confidence tiers, source locations, and the judgment
calls resolved by an LLM (Gemini), for a human to verify.

## The architecture (why it's built this way)

```
        ┌─────────────────────────────────────────────┐
        │  LLM (Gemini)  — JUDGMENT                     │
        │  reasons over evidence, resolves ambiguity,   │
        │  recommends, proposes, asks — never certifies │
        └───────────────▲──────────────┬───────────────┘
                        │ evidence      │ read-only tool calls
                        │               ▼
        ┌───────────────┴──────────────────────────────┐
        │  DETERMINISTIC TOOLS — EYES                    │
        │  ast_discovery · config_scan · repo_tools      │
        │  exact, safe, auditable, NEVER execute target  │
        └───────────────────────────────────────────────┘
                        │
                        ▼
             canonical spec  +  human verification
```

The deterministic layer does all parsing and secret redaction. The LLM reasons over
what it produced. The LLM **never parses code and never sees raw secrets** — that keeps
extraction auditable. The LLM **never self-certifies** — every permission and open
question lands on a human.

## Run it

```bash
# Offline demo — no key needed. Uses a deterministic MockLLM to prove the loop.
python -m agent_onboard /path/to/agent/repo

# Real run — free Gemini tier
pip install -r requirements.txt
export GEMINI_API_KEY=...            # free key from aistudio.google.com
export GEMINI_MODEL=gemini-2.0-flash # optional; verify the current free model id
python -m agent_onboard /path/to/agent/repo --out spec.json
```

If `GEMINI_API_KEY` is unset it falls back to `MockLLM`, so the pipeline always runs.
Point it at ONE repo's root (it excludes tests, `site-packages`, `.venv`, `node_modules`).

## What it outputs

A canonical JSON spec with these groups: `identity`, `lifecycle_risk`, `model`,
`prompt_instruction`, `tooling_mcp`, `orchestration`, `config_surface`,
`security_findings`, plus `provenance`, `build_blockers`, and `open_questions_for_human`.

Every recovered value carries a **tier** and a **source**:

```json
"model_primary": {
  "value": "claude-sonnet-4-6", "tier": "L2",
  "value_source": "src/.../agent_loop.py:73 (default arg)",
  "gap_note": "default parameter — confirm production override via telemetry"
}
```

Deterministic facts and LLM judgment are kept **separate** so you can always see which
is which:

```json
"process_refund": {
  "tool_permission_detected": "write",        // deterministic
  "llm_recommendation": "write",              // judgment
  "llm_rationale": "handler calls commit_refund",
  "verified_flag": false                      // human still verifies
}
```

## How it works, step by step

1. `_gather_evidence` runs the deterministic tools → an evidence bundle
   (framework, agents, model, tools with detected permissions, config surface,
   redacted secrets, git metadata).
2. The bundle is handed to the LLM. The LLM may call `find_symbol` and
   `read_source_excerpt` (both read-only, secret-redacted) to gather more before deciding.
3. The LLM calls `submit_resolution` with: the chosen entry point + rationale,
   per-tool read/write recommendations, an L3 model-resolution note, human-field
   proposals, and open questions.
4. `build_canonical` merges deterministic facts (authoritative) with LLM resolutions
   (parallel, tagged `llm_inference`) into the final spec.

## Layout

```
agent_onboard/
  tools/
    ast_discovery.py   # framework-agnostic AST engine + discover()  [deterministic]
    profiles.json      # adk · langgraph · crewai · vertex-sdk · custom-loop
    config_scan.py     # config surface + secret detect/redact        [deterministic]
    repo_tools.py      # git_meta, read_source_excerpt, find_symbol    [deterministic, read-only]
  llm/
    base.py            # LLM interface
    gemini.py          # real Gemini backend (manual function calling)
    mock.py            # deterministic mock — runs the loop with no key
  schema.py            # canonical spec builder + fact/judgment merge
  agent.py             # the orchestration loop
  run.py               # CLI
```

## Honest caveats

- **The LLM loop is proven here with `MockLLM`, not Gemini** — this environment can't
  reach Google's API. The Gemini client is written to the current `google-generativeai`
  function-calling surface; verify the SDK import and free-tier model id before your
  first real run (both move).
- **Profiles carry illustrative framework signatures.** Verify constructor/import names
  against the target repo's actual SDK. `custom-loop` is tuned to the CCA repo's
  conventions; a different custom agent may need its markers adjusted (a profile edit).
- **Permission defaults to write when unsure** — deliberately. The LLM can upgrade a
  read to a recommendation, but a human makes the final call.
- **This produces a spec, not a certified agent.** Everything in `open_questions` and
  every tool permission requires human verification. That is the design, not a gap.
