"""Deterministic repo utilities the agent may call: git metadata, source excerpts, symbol lookup.
All read-only. Source excerpts are secret-redacted before they ever reach the LLM."""
from __future__ import annotations
import ast, re, subprocess
from pathlib import Path
from .config_scan import _is_secret, _redact


def git_meta(root: Path) -> dict:
    root = Path(root)
    def g(*args):
        try:
            return subprocess.check_output(["git", "-C", str(root), *args],
                                           stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:
            return None
    return {"commit_sha": g("rev-parse", "HEAD"),
            "branch": g("rev-parse", "--abbrev-ref", "HEAD"),
            "remote": g("config", "--get", "remote.origin.url"),
            "last_commit_date": g("log", "-1", "--format=%cI")}


def _redact_line(line: str) -> str:
    # redact any obvious inline secret before showing source to the LLM
    for m in re.finditer(r'["\']([A-Za-z0-9\-_]{16,})["\']', line):
        if _is_secret("", m.group(1)):
            line = line.replace(m.group(1), _redact(m.group(1)))
    return line


def read_source_excerpt(root: Path, path: str, start_line: int, end_line: int) -> str:
    """Return specific lines from a source file, secret-redacted. Read-only, bounded."""
    root = Path(root)
    target = (root / path).resolve()
    if root.resolve() not in target.parents and target != root.resolve():
        return "ERROR: path escapes repo root"
    if not target.exists():
        return f"ERROR: not found: {path}"
    start_line = max(1, int(start_line)); end_line = min(int(end_line), start_line + 200)
    try:
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as e:
        return f"ERROR: {e}"
    out = []
    for i in range(start_line - 1, min(end_line, len(lines))):
        out.append(f"{i+1:>4}  {_redact_line(lines[i])}")
    return "\n".join(out) or "(empty range)"


def find_symbol(root: Path, name: str) -> list:
    """Find where a function/class/assignment named `name` is defined. Read-only."""
    root = Path(root)
    hits, skip = [], ("__pycache__", "site-packages", ".venv", "node_modules", "/tests/", "\\tests\\")
    for p in root.rglob("*.py"):
        if any(k in str(p) for k in skip): continue
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        except (OSError, SyntaxError):
            continue
        rel = str(p.relative_to(root))
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name:
                hits.append({"path": rel, "line": n.lineno, "kind": "function"})
            elif isinstance(n, ast.ClassDef) and n.name == name:
                hits.append({"path": rel, "line": n.lineno, "kind": "class"})
            elif isinstance(n, ast.Assign):
                for t in n.targets:
                    if isinstance(t, ast.Name) and t.id == name:
                        hits.append({"path": rel, "line": n.lineno, "kind": "assignment"})
    return hits[:20]
