"""CLI: python -m agent_onboard <repo_path> [--out FILE] [--quiet]
        python -m agent_onboard --selftest        # verify Gemini SDK handshake"""
import sys, json, argparse
from pathlib import Path
from .agent import onboard
from .llm import get_llm

def _selftest():
    llm = get_llm()
    backend = type(llm).__name__
    if backend != "GeminiLLM":
        print("No API key found (env GEMINI_API_KEY or config.py).")
        print("Add your key, then rerun --selftest. Falling back to MockLLM otherwise.")
        return
    print(f"Calling {backend} once...")
    try:
        print("OK ->", llm.selftest())
        print("\nHandshake works. Run a repo:  python -m agent_onboard <path>")
    except Exception as e:
        import traceback
        print("FAILED — likely an SDK/response-shape mismatch:\n")
        traceback.print_exc()
        print("\nPaste this traceback back and the fix is ~a few lines in llm/gemini.py.")

def main():
    ap = argparse.ArgumentParser(prog="agent_onboard")
    ap.add_argument("repo", nargs="?", help="path to the agent's git repository")
    ap.add_argument("--out", default=None)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--selftest", action="store_true", help="verify the Gemini SDK handshake and exit")
    args = ap.parse_args()

    if args.selftest:
        _selftest(); return
    if not args.repo:
        ap.error("repo path required (or use --selftest)")

    root = Path(args.repo)
    if not root.exists():
        print(f"error: {root} does not exist"); sys.exit(1)

    llm = get_llm()
    backend = type(llm).__name__
    if not args.quiet:
        print(f"onboarding {root.name}  (LLM backend: {backend})")
        if backend == "MockLLM":
            print("  note: no key found — using deterministic MockLLM. Add your key in")
            print("        config.py or `export GEMINI_API_KEY=...` to use Gemini.\n")

    spec = onboard(root, llm, verbose=not args.quiet)
    out = Path(args.out) if args.out else root.parent / f"{root.name}_canonical.json"
    out.write_text(json.dumps(spec, indent=2, default=str))
    if not args.quiet:
        bb = spec["build_blockers"]
        print(f"\n  framework    : {spec['_meta']['framework']}")
        print(f"  entry point  : {spec['orchestration']['entry_point']['chosen']} "
              f"({spec['orchestration']['entry_point']['confidence']})")
        print(f"  tools        : {len(spec['tooling_mcp']['tools'])}")
        print(f"  blockers     : {len(bb['unverified_permissions'])} unverified perms, "
              f"{len(bb['write_tools'])} writes, {len(bb['hardcoded_credentials'])} hardcoded creds")
        print(f"  open Qs      : {len(spec['open_questions_for_human'])}")
    print(f"\n  -> {out}")

if __name__ == "__main__":
    main()
