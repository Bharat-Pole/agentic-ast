"""Golden-corpus regression tests for the deterministic discovery layer.

For each corpus repo present on disk, runs discover() and deep-compares the
normalized output against a committed-locally snapshot in tests_golden/
(gitignored — snapshots embed corpus-derived strings that must not be pushed).

    python test_golden_corpus.py            # compare against snapshots
    python test_golden_corpus.py --update   # regenerate snapshots

A missing corpus repo is a SKIP, never a failure. A snapshot mismatch prints
the first differing JSON paths and exits 1.
"""
import json, re, sys
from pathlib import Path

from agent_onboard.tools.ast_discovery import discover

HERE = Path(__file__).parent
GOLDEN = HERE / "tests_golden"

CORPUS = {
    "hub_spoke": HERE / "Hub_Spoke_repo",
    "hr_nlp": HERE / "HR_NLP",
    "northwind": HERE / "northwind-support-agent",
    "cca": Path(r"C:\Users\bharat.sharma\Downloads\cca-exam-prep-customer-support-main"),
}

_ABS_PATH = re.compile(r"[A-Za-z]:\\")


def normalize(doc):
    doc = json.loads(json.dumps(doc, default=str, sort_keys=True))

    def guard(x, path="$"):
        if isinstance(x, dict):
            for k, v in x.items():
                guard(v, f"{path}.{k}")
        elif isinstance(x, list):
            for i, v in enumerate(x):
                guard(v, f"{path}[{i}]")
        elif isinstance(x, str):
            assert not _ABS_PATH.search(x), \
                f"absolute path leaked into discover() output at {path}: {x!r}"
    guard(doc)
    return doc


def diff_paths(a, b, path="$", out=None):
    """First ~20 JSON paths where a and b differ."""
    out = out if out is not None else []
    if len(out) >= 20:
        return out
    if type(a) is not type(b):
        out.append(f"{path}: type {type(a).__name__} != {type(b).__name__}")
    elif isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a:
                out.append(f"{path}.{k}: only in snapshot" if len(out) < 20 else None)
            elif k not in b:
                out.append(f"{path}.{k}: only in current")
            else:
                diff_paths(a[k], b[k], f"{path}.{k}", out)
    elif isinstance(a, list):
        if len(a) != len(b):
            out.append(f"{path}: list length {len(a)} != {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            diff_paths(x, y, f"{path}[{i}]", out)
    elif a != b:
        out.append(f"{path}: {a!r} != {b!r}")
    return [p for p in out if p][:20]


def main():
    update = "--update" in sys.argv
    GOLDEN.mkdir(exist_ok=True)
    failed = []
    for name, repo in CORPUS.items():
        if not repo.exists():
            print(f"SKIP {name} — repo not on disk: {repo}")
            continue
        current = normalize(discover(repo))
        snap_file = GOLDEN / f"{name}.json"
        if update or not snap_file.exists():
            snap_file.write_text(json.dumps(current, indent=2, sort_keys=True))
            print(f"WROTE {name} -> {snap_file.relative_to(HERE)} "
                  f"(fw={current.get('source_framework')}, agents={len(current.get('agents', []))}, "
                  f"tools={len(current.get('tools', []))})")
            continue
        snapshot = json.loads(snap_file.read_text())
        if current == snapshot:
            print(f"PASS  {name} (fw={current.get('source_framework')}, "
                  f"agents={len(current.get('agents', []))}, tools={len(current.get('tools', []))})")
        else:
            failed.append(name)
            print(f"FAIL  {name} — output differs from snapshot:")
            for p in diff_paths(snapshot, current):
                print(f"      {p}")
    if failed:
        print(f"\n{len(failed)} repo(s) diverged: {', '.join(failed)}")
        print("If the change is intended, rerun with --update and review the diff.")
        sys.exit(1)
    print("\nAll golden-corpus checks passed.")


if __name__ == "__main__":
    main()
