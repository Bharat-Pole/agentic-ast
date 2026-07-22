"""Deterministic config surface + secret detection. Values are never stored — redacted."""
from __future__ import annotations
import ast, re, hashlib
from pathlib import Path

SECRET_NAME_HINTS = ("token", "secret", "password", "passwd", "api_key", "apikey",
                     "access_key", "private_key", "credential", "bearer")
KNOWN = [(r"sk-[A-Za-z0-9]{20,}", "OpenAI-style"), (r"AKIA[0-9A-Z]{16}", "AWS key"),
         (r"ghp_[A-Za-z0-9]{36}", "GitHub PAT"), (r"AIza[0-9A-Za-z\-_]{35}", "Google API key"),
         (r"ATATT[A-Za-z0-9]{20,}", "Atlassian token"), (r"-----BEGIN [A-Z ]*PRIVATE KEY", "private key")]


def _entropy(s):
    from math import log2
    if not s: return 0.0
    f = {c: s.count(c) / len(s) for c in set(s)}
    return -sum(p * log2(p) for p in f.values())


def _is_secret(name, val):
    for pat, label in KNOWN:
        if re.search(pat, val): return label
    nm = (name or "").lower()
    if any(h in nm for h in SECRET_NAME_HINTS) and len(val) >= 8:
        return f"secret-like name '{name}'"
    if len(val) >= 32 and _entropy(val) > 4.2 and " " not in val:
        return "high-entropy literal"
    return None


def _redact(v):
    return f"<REDACTED:{len(v)}chars:sha256#{hashlib.sha256(v.encode()).hexdigest()[:8]}>"


def scan(root: Path) -> dict:
    root = Path(root)
    reads, secrets, env_keys = [], [], []
    skip = ("__pycache__", "site-packages", ".venv", "node_modules")
    for p in root.rglob("*.py"):
        if any(k in str(p) for k in skip): continue
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        except (OSError, SyntaxError):
            continue
        rel = str(p.relative_to(root))
        for n in ast.walk(tree):
            if isinstance(n, ast.Call):
                nm = getattr(n.func, "attr", None) or getattr(n.func, "id", None)
                if nm == "getenv" and n.args and isinstance(n.args[0], ast.Constant):
                    d = n.args[1].value if len(n.args) > 1 and isinstance(n.args[1], ast.Constant) else None
                    reads.append({"key": n.args[0].value, "required": d is None,
                                  "default": d, "source": f"{rel}:{n.lineno}"})
            if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Attribute) \
               and n.value.attr == "environ" and isinstance(n.slice, ast.Constant):
                reads.append({"key": n.slice.value, "required": True, "default": None,
                              "source": f"{rel}:{n.lineno}"})
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant) \
               and isinstance(n.value.value, str):
                for t in n.targets:
                    if isinstance(t, ast.Name):
                        why = _is_secret(t.id, n.value.value)
                        if why:
                            secrets.append({"identifier": t.id, "reason": why,
                                            "value": _redact(n.value.value),
                                            "source": f"{rel}:{n.lineno}", "severity": "critical"})
    envf = root / ".env.example"
    if envf.exists():
        for line in envf.read_text(errors="replace").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                env_keys.append(line.split("=", 1)[0].strip())
    required = [r for r in reads if r["required"]]
    return {"config_reads": reads, "env_example_keys": env_keys,
            "secret_findings": secrets,
            "required_unresolved": [r["key"] for r in required]}
