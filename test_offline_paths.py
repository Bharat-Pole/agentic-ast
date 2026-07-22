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
