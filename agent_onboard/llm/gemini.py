"""
Gemini client — the "free tier" backend.

Uses the google-genai unified SDK with manual function calling so the tool loop
stays explicit and auditable (no hidden automatic execution).

    pip install google-genai
    export GEMINI_API_KEY=...        # free key from aistudio.google.com

THOUGHT SIGNATURES: Gemini 3 models return an opaque `thought_signature` with
each function_call part and REQUIRE it to be echoed back verbatim when that
call is replayed in the history (the API 400s otherwise). We surface it as an
extra key on each tool_call dict; agent.py carries it through the neutral
message list untouched and we re-attach it when rebuilding the history.
See https://ai.google.dev/gemini-api/docs/thought-signatures
"""
from __future__ import annotations
import os, re, time
from .base import BaseLLM, LLMResult

# Documented bypass for replaying a function_call we have no real signature for
# (e.g. history synthesized by a non-Gemini backend). Normal turns always carry
# the real signature captured below.
_DUMMY_SIGNATURE = b"context_engineering_is_the_way_to_go"

# Free-tier quota is PER MODEL (20 req/day each). When the active model's daily
# bucket is empty, fall back to a same-family sibling with a fresh bucket.
# Override with GEMINI_FALLBACK_MODELS (comma-separated) or set "" to disable.
_FALLBACK_MODELS = ["gemini-3.1-flash-lite", "gemini-3.5-flash", "gemini-3-flash-preview"]


class GeminiLLM(BaseLLM):
    def __init__(self, model: str | None = None, api_key: str | None = None):
        from google import genai                       # imported lazily
        from google.genai import types
        self._types = types
        self._client = genai.Client(api_key=api_key or os.environ["GEMINI_API_KEY"])
        self.model_name = model or os.environ.get("GEMINI_MODEL", "gemini-3.6-flash")

    def _generate(self, **kwargs):
        """generate_content with resilience for the free tier:
        - 503 (model overloaded): retry with backoff.
        - 429 rate limit: retry, honoring the error's RetryInfo delay.
        - 429 DAILY quota exhausted: don't burn time retrying — fall back to a
          sibling model (quota buckets are per-model) and note the switch."""
        from google.genai import errors
        env = os.environ.get("GEMINI_FALLBACK_MODELS")
        fallbacks = ([m.strip() for m in env.split(",") if m.strip()]
                     if env is not None else _FALLBACK_MODELS)
        kwargs.pop("model", None)
        last_err = None
        for model in [self.model_name] + [m for m in fallbacks if m != self.model_name]:
            for attempt in range(4):
                try:
                    resp = self._client.models.generate_content(model=model, **kwargs)
                    if model != self.model_name:
                        print(f"  [gemini] daily quota exhausted on {self.model_name} — "
                              f"switched to {model} for the rest of this run")
                        self.model_name = model
                    return resp
                except errors.APIError as e:
                    last_err = e
                    code = getattr(e, "code", None)
                    if code == 429 and "PerDay" in str(e):
                        break                       # daily bucket empty → next model
                    if code not in (429, 503) or attempt == 3:
                        raise
                    m = re.search(r"retry in ([0-9.]+)s", str(e))
                    time.sleep(min(float(m.group(1)) if m else 15.0 * (attempt + 1), 60.0) + 2)
        raise last_err

    def selftest(self) -> str:
        """One trivial call. Prints the raw response shape so an SDK mismatch is obvious."""
        resp = self._generate(
            model=self.model_name, contents="Reply with the single word: ok")
        parts = resp.candidates[0].content.parts or []
        shapes = [sorted(k for k in ("text", "function_call")
                         if getattr(p, k, None) is not None) for p in parts]
        text = "".join(p.text or "" for p in parts)
        return f"model={self.model_name}  text={text!r}  part_fields={shapes}"

    def converse(self, system: str, messages: list, tools: list) -> LLMResult:
        t = self._types
        # rebuild the genai history from our neutral message list
        contents = []
        for m in messages:
            if m["role"] == "tool":
                contents.append(t.Content(role="user", parts=[t.Part(
                    function_response=t.FunctionResponse(
                        name=m["name"], response={"result": m["content"]}))]))
            elif m["role"] == "model_call":
                contents.append(t.Content(role="model", parts=[t.Part(
                    function_call=t.FunctionCall(name=m["name"], args=m.get("args") or {}),
                    thought_signature=m.get("thought_signature") or _DUMMY_SIGNATURE)]))
            else:
                role = "user" if m["role"] == "user" else "model"
                contents.append(t.Content(role=role, parts=[t.Part(text=m["content"])]))

        resp = self._generate(
            model=self.model_name, contents=contents,
            config=t.GenerateContentConfig(
                system_instruction=system,
                tools=[t.Tool(function_declarations=tools)]))

        calls, text = [], None
        for part in (resp.candidates[0].content.parts or []):
            fc = part.function_call
            if fc and fc.name:
                call = {"name": fc.name, "args": dict(fc.args or {})}
                if part.thought_signature:      # must be echoed on replay (Gemini 3)
                    call["thought_signature"] = part.thought_signature
                calls.append(call)
            elif part.text:
                text = (text or "") + part.text
        return LLMResult(tool_calls=calls, text=text)
