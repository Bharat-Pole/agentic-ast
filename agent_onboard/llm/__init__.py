from .base import BaseLLM, LLMResult
from .mock import MockLLM
__all__ = ["BaseLLM", "LLMResult", "MockLLM", "get_llm"]

def get_llm():
    """Gemini if a key is available (env var or config.py), else the offline MockLLM."""
    from ..config import resolve_key, resolve_model
    key = resolve_key()
    if key:
        from .gemini import GeminiLLM
        return GeminiLLM(model=resolve_model(), api_key=key)
    return MockLLM()
