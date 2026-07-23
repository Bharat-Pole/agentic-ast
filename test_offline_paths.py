"""Throwaway check: MockLLM end-to-end still works, and the exhausted-budget
nudge path submits a resolution. Run: python test_offline_paths.py"""
import json
from agent_onboard.agent import onboard, MAX_STEPS
from agent_onboard.llm import MockLLM
from agent_onboard.llm.base import BaseLLM, LLMResult

TARGET = r"C:\Users\bharat.sharma\Downloads\cca-exam-prep-customer-support-main"

# 1. MockLLM end-to-end
spec = onboard(TARGET, MockLLM(), verbose=False)
assert spec["orchestration"]["entry_point"]["chosen"], "mock: no entry point"
assert spec["tooling_mcp"]["tools"], "mock: no tools"
print("MockLLM e2e OK  entry_point =", spec["orchestration"]["entry_point"]["chosen"])


# 2. Stub that never submits until nudged — exercises the new finalization path
class NeverSubmits(BaseLLM):
    def __init__(self):
        self.calls = 0

    def converse(self, system, messages, tools):
        self.calls += 1
        if "budget exhausted" in messages[-1].get("content", ""):
            return LLMResult(tool_calls=[{"name": "submit_resolution", "args": {
                "resolution": {"entry_point": {"chosen": "stub", "confidence": "low",
                                               "rationale": "nudged", "alternatives": []}}}}])
        return LLMResult(tool_calls=[{"name": "find_symbol", "args": {"name": "main"}}])


stub = NeverSubmits()
spec2 = onboard(TARGET, stub, verbose=False)
assert stub.calls == MAX_STEPS + 1, f"expected {MAX_STEPS + 1} calls, got {stub.calls}"
assert spec2["orchestration"]["entry_point"]["chosen"] == "stub", "nudge resolution not merged"
print(f"Nudge path OK   {stub.calls} converse calls, entry_point = stub")


# 3. Stub whose first submission is incomplete — exercises validation + one retry
class IncompleteThenComplete(BaseLLM):
    def __init__(self):
        self.corrections = 0

    def converse(self, system, messages, tools):
        last = messages[-1]
        if last.get("role") == "tool" and "incomplete_resolution" in last.get("content", ""):
            self.corrections += 1
            full = {"entry_point": {"chosen": "fixed", "confidence": "low",
                                    "rationale": "retry", "alternatives": []},
                    "tool_permissions": [{"tool": t["name"], "llm_recommendation": "write",
                                          "confidence": "low", "rationale": "retry",
                                          "still_requires_human_verification": True}
                                         for t in json.loads(messages[0]["content"])["ast"]["tools"]],
                    "open_questions_for_human": ["retry path"]}
            return LLMResult(tool_calls=[{"name": "submit_resolution",
                                          "args": {"resolution": full}}])
        # first turn: submit with tool_permissions and open questions missing
        return LLMResult(tool_calls=[{"name": "submit_resolution", "args": {"resolution": {
            "entry_point": {"chosen": "incomplete", "confidence": "low",
                            "rationale": "first try", "alternatives": []}}}}])


stub3 = IncompleteThenComplete()
spec3 = onboard(TARGET, stub3, verbose=False)
assert stub3.corrections == 1, f"expected exactly 1 corrective message, got {stub3.corrections}"
assert spec3["orchestration"]["entry_point"]["chosen"] == "fixed", "retry resolution not merged"
assert spec3["_meta"]["resolution_validation"]["retried"] is True
assert spec3["_meta"]["resolution_validation"]["first_submission_missing"], "missing fields not recorded"
assert all(t.get("llm_recommendation") for t in spec3["tooling_mcp"]["tools"]), \
    "second submission's tool_permissions not merged"
print(f"Validation OK   1 corrective round-trip, entry_point = fixed, "
      f"missing = {spec3['_meta']['resolution_validation']['first_submission_missing']}")
