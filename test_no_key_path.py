"""Throwaway check: with no API key resolvable, the CLI falls back to MockLLM and
still writes a complete spec. Simulates key removal via monkeypatch — config.py
itself is never modified. Run: python test_no_key_path.py"""
import json, sys
import agent_onboard.config as config

config.resolve_key = lambda: None          # simulate an empty config.py / no env key

out = r"C:\Users\bharat.sharma\Downloads\agent_onboard\spec_mock.json"
sys.argv = ["agent_onboard",
            r"C:\Users\bharat.sharma\Downloads\cca-exam-prep-customer-support-main",
            "--out", out]
from agent_onboard.run import main
main()

spec = json.loads(open(out).read())
required = ["_meta", "orchestration", "tooling_mcp", "build_blockers", "open_questions_for_human"]
missing = [k for k in required if k not in spec]
assert not missing, f"missing top-level keys: {missing}"
assert spec["_meta"]["framework"], "no framework"
assert spec["orchestration"]["entry_point"]["chosen"], "no entry point"
tools = spec["tooling_mcp"]["tools"]
assert tools and all("permission" in json.dumps(t) or "llm_recommendation" in json.dumps(t)
                     for t in tools), "tools missing permission info"
print("\nNO-KEY PATH OK — MockLLM fallback wrote a complete spec:", ", ".join(spec.keys()))
