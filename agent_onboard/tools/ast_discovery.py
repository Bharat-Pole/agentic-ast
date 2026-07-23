"""
AST Discovery Engine  (framework-agnostic)
==========================================

One engine. Zero framework knowledge. Everything framework-specific is a
profile in profiles.json that SELECTS a discovery strategy and supplies its
parameters. Adding a framework = adding a profile, not editing this file.

The engine implements a small library of strategies:

  agents:      constructor_call | builder | prompt_constant
  model:       from_agent_fields | function_default
  tools:       keyword_list | decorator_or_keyword | dispatch_dict
  schemas:     from_signature | pydantic_input
  permission:  function_walk | handler_walk        (shared write-signal logic)

Every recovered value carries a resolution tier (L1/L2/L3) and provenance.
Source is read, never executed.

Usage:
    python engine.py <repo_path>                 # auto-detect framework
    python engine.py <repo_path> --profile adk   # force a profile
"""
from __future__ import annotations
import ast, json, re, sys, fnmatch
from pathlib import Path

HERE = Path(__file__).parent
PROFILES = json.loads((HERE / "profiles.json").read_text(encoding="utf-8"))
SHARED = PROFILES["_shared"]


# ======================================================================= parse
class Mod:
    def __init__(self, path, tree, root):
        self.path, self.tree, self.root = path, tree, root
        self.rel = str(path.relative_to(root))
        self.constants, self.imports, self.import_lines = {}, {}, []
        self.env_consts, self.symtab = {}, {}     # symtab shared repo-wide by parse_repo
        for n in tree.body:
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant):
                for t in n.targets:
                    if isinstance(t, ast.Name):
                        self.constants[t.id] = (n.value.value, n.lineno)
            elif isinstance(n, ast.Assign) and len(n.targets) == 1 \
                    and isinstance(n.targets[0], ast.Name):
                ek = _env_read(n.value)           # X = os.getenv("KEY", default)
                if ek:
                    self.env_consts[n.targets[0].id] = (ek[0], ek[1], n.lineno)
        pkg = _module_dotted(self.rel)            # own package, for relative imports
        if not self.rel.replace("\\", "/").endswith("__init__.py"):
            pkg = pkg.rsplit(".", 1)[0] if "." in pkg else ""
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom):
                mod_str = n.module or ""
                if n.level:                       # relative -> absolute dotted
                    parts = pkg.split(".") if pkg else []
                    if n.level > 1:
                        parts = parts[: max(0, len(parts) - (n.level - 1))]
                    mod_str = ".".join(parts + ([mod_str] if mod_str else []))
                if not mod_str:
                    continue
                self.import_lines.append(mod_str)
                for a in n.names:
                    self.imports[a.asname or a.name] = mod_str
            elif isinstance(n, ast.Import):
                for a in n.names:
                    self.import_lines.append(a.name)
                    self.imports[a.asname or a.name.split(".")[0]] = a.name


def parse_repo(root: Path):
    skip = ("__pycache__", "site-packages", ".venv", "node_modules",
            "/tests/", "\\tests\\", "/test/", "\\test\\")
    mods = []
    for p in sorted(root.rglob("*.py")):
        s = str(p)
        if any(k in s for k in skip):
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(text, filename=str(p))
        except (OSError, SyntaxError):
            continue
        mods.append(Mod(p, tree, root))
    symtab = build_symbol_table(mods)
    for m in mods:
        m.symtab = symtab                 # shared ref; resolve() follows imports through it
    return mods


def cname(f):
    return f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else None)


def _env_read(node):
    """os.getenv("K", d) / os.environ["K"] / os.environ.get("K", d) -> (key, default) or None."""
    if isinstance(node, ast.Call):
        fn = cname(node.func)
        env_get = (fn == "get" and isinstance(node.func, ast.Attribute)
                   and (getattr(node.func.value, "attr", None) or
                        getattr(node.func.value, "id", None)) == "environ")
        if (fn == "getenv" or env_get) and node.args and isinstance(node.args[0], ast.Constant):
            default = node.args[1].value \
                if len(node.args) > 1 and isinstance(node.args[1], ast.Constant) else None
            return node.args[0].value, default
    if isinstance(node, ast.Subscript):
        base = getattr(node.value, "attr", None) or getattr(node.value, "id", None)
        if base == "environ" and isinstance(node.slice, ast.Constant):
            return node.slice.value, None
    return None


# ============================================================ repo symbol table
def _module_dotted(rel: str) -> str:
    d = rel.replace("\\", "/")
    d = d[:-3] if d.endswith(".py") else d
    d = d.replace("/", ".")
    return d[:-len(".__init__")] if d.endswith(".__init__") else d


def build_symbol_table(mods):
    """dotted module name -> Mod, plus unique-suffix aliases so src-layout
    repos ('src.pkg.mod') also resolve by their import name ('pkg.mod')."""
    index = {_module_dotted(m.rel): m for m in mods}
    suffixes = {}
    for dotted, m in list(index.items()):
        parts = dotted.split(".")
        for i in range(1, len(parts)):
            suffixes.setdefault(".".join(parts[i:]), []).append(m)
    for suf, ms in suffixes.items():
        if suf not in index and len(ms) == 1:
            index[suf] = ms[0]
    return index


def _lookup_symbol(mod, src_module, name, depth=0, seen=None):
    """Resolve an imported name to a constant / env-backed default defined in
    another repo module. Follows at most one re-export hop. None on miss."""
    seen = seen or set()
    if depth > 1 or (src_module, name) in seen:
        return None
    seen.add((src_module, name))
    tm = mod.symtab.get(src_module)
    if tm is None:
        return None
    if name in tm.constants:
        v, ln = tm.constants[name]
        return v, "L2", f"imported constant from {tm.rel}:{ln}"
    if name in tm.env_consts:
        key, default, ln = tm.env_consts[name]
        if default is not None:
            return default, "L2", f"env-backed: {key}, default from {tm.rel}:{ln} — confirm deployed value"
        return f"<env:{key}>", "L3", f"env-backed: {key} with no default ({tm.rel}:{ln}) — runtime value"
    if name in tm.imports:                        # re-export (e.g. package __init__)
        return _lookup_symbol(tm, tm.imports[name], name, depth + 1, seen)
    return None


# ============================================================ import graph
def build_import_graph(mods, index):
    """rel path -> set of rel paths it imports (repo-internal edges only)."""
    graph = {}
    for m in mods:
        edges = set()
        for ln in set(m.import_lines):
            tm = index.get(ln)
            if tm is not None and tm is not m:
                edges.add(tm.rel)
        for name, src in m.imports.items():       # `from pkg import name` -> pkg.name
            tm = index.get(f"{src}.{name}") or index.get(src)
            if tm is not None and tm is not m:
                edges.add(tm.rel)
        graph[m.rel] = edges
    return graph


_CONVENTIONAL_ENTRIES = {"main.py", "__main__.py", "app.py", "run.py", "run_api.py",
                         "server.py", "api.py", "cli.py", "manage.py", "streamlit_app.py"}


def entry_seeds(mods, prof):
    """Plausible process entry points: conventional entry filenames (profile's
    plus built-ins) at ANY depth — src-layouts keep main.py under src/ —
    repo-root scripts, and modules under serving dirs (api/, server/, ...)."""
    conv = _CONVENTIONAL_ENTRIES | set(prof.get("entry_point", {}).get("conventional_files", []))
    seeds = []
    for m in mods:
        rel = m.rel.replace("\\", "/")
        fname = rel.rsplit("/", 1)[-1]
        top = rel.split("/", 1)[0] if "/" in rel else ""
        if fname in conv or "/" not in rel or top in {"api", "app", "apps", "server", "routes"}:
            seeds.append(m.rel)
    return seeds


def reachable_set(graph, seeds):
    seen, stack = set(), [s for s in seeds if s in graph]
    while stack:
        cur = stack.pop()
        if cur not in seen:
            seen.add(cur)
            stack.extend(graph.get(cur, ()))
    return seen


def _fn_modules(mods, name):
    """ALL modules defining a function of this name — duplicated tool handlers
    (live + dead copies) must count as reachable if ANY defining copy is."""
    return [m.rel for m in mods
            if any(isinstance(fn, ast.FunctionDef) and fn.name == name
                   for fn in ast.walk(m.tree))]


def _default_probe(mod, leaf):
    """If exactly one module repo-wide defines DEFAULT_<LEAF> (or <LEAF>),
    surface it as candidate evidence in the gap note. Never changes value/tier."""
    all_mods = {id(m): m for m in mod.symtab.values()}.values()
    for cand in (f"DEFAULT_{leaf.upper()}", leaf.upper()):
        hits = [(m, m.constants[cand]) for m in all_mods if cand in m.constants]
        if len(hits) == 1:
            m, (v, ln) = hits[0]
            return f"; candidate default {v!r} at {m.rel}:{ln}"
        if hits:
            return None                           # ambiguous — say nothing
    return None


# =================================================================== resolution
def resolve(node, mod):
    """AST node -> (value, tier, gap). The resolution ladder."""
    src = f"{mod.rel}:{getattr(node,'lineno','?')}"
    if isinstance(node, ast.Constant):
        return node.value, "L1", None
    if isinstance(node, ast.Name):
        if node.id in mod.constants:
            v, ln = mod.constants[node.id]
            return v, "L2", None
        if node.id in mod.env_consts:
            key, default, ln = mod.env_consts[node.id]
            if default is not None:
                return default, "L2", f"env-backed: {key}, default at {mod.rel}:{ln} — confirm deployed value"
            return f"<env:{key}>", "L3", f"env-backed: {key} with no default ({mod.rel}:{ln}) — runtime value"
        if node.id in mod.imports:
            hit = _lookup_symbol(mod, mod.imports[node.id], node.id)
            if hit:
                return hit
            return f"<{node.id}>", "L2", f"defined in '{mod.imports[node.id]}' — cross-module"
        return f"<{node.id}>", "L3", "unresolved name"
    if isinstance(node, ast.Attribute):
        parts, cur = [node.attr], node.value      # flatten a.b.c leaf-first
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr); cur = cur.value
        root_name = cur.id if isinstance(cur, ast.Name) else None
        dotted = ".".join(([root_name] if root_name else ["expr"]) + list(reversed(parts)))
        leaf = node.attr
        if root_name and root_name in mod.imports:
            base = mod.imports[root_name]
            middle = list(reversed(parts))[:-1]   # attrs between root and leaf
            # `import a.b as x; x.LEAF` -> base+middle ; `from a import b; b.LEAF` -> base.root+middle
            for cand in (".".join([base] + middle), ".".join([base, root_name] + middle)):
                hit = _lookup_symbol(mod, cand, leaf)
                if hit:
                    return hit
        gap = "attribute on runtime object — confirm actual value"
        note = _default_probe(mod, leaf)
        return f"<{dotted}>", "L3", gap + (note or "")
    if isinstance(node, ast.JoinedStr):
        tmpl, slots = "", []
        for p in node.values:
            if isinstance(p, ast.Constant):
                tmpl += str(p.value)
            else:
                inner = p.value if isinstance(p, ast.FormattedValue) else p
                nm = inner.id if isinstance(inner, ast.Name) else "expr"
                tmpl += "{" + nm + "}"; slots.append(nm)
        return {"template": tmpl, "slots": slots}, "L2", "template with runtime slots — not rendered"
    if isinstance(node, ast.Subscript):
        base = node.value.id if isinstance(node.value, ast.Name) else "expr"
        key = node.slice.value if isinstance(node.slice, ast.Constant) else "?"
        return f"<{base}[{key}]>", "L3", "config/dict lookup at runtime — confirm actual value"
    if isinstance(node, ast.Call):
        fn = cname(node.func) or "?"
        return f"<runtime:{fn}>", "L3", f"runtime via {fn}() — confirm against telemetry"
    if isinstance(node, (ast.List, ast.Tuple)):
        return [resolve(e, mod)[0] for e in node.elts], "L1", None
    return f"<{type(node).__name__}>", "L3", "unhandled expression"


def prov(tier, src, gap=None):
    d = {"tier": tier, "value_source": src}
    if gap: d["gap_note"] = gap
    return d


def _name_list(val, m):
    """Element names of a List/Tuple literal. If val is a Name, follow the
    same-module assignment one hop. Returns (names, unresolved_gap_or_None)."""
    if isinstance(val, ast.Name):
        target = val.id
        for stmt in ast.walk(m.tree):
            tgt = None
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 \
                    and isinstance(stmt.targets[0], ast.Name):
                tgt = stmt.targets[0].id
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                tgt = stmt.target.id
            if tgt == target and stmt.value is not None:
                if isinstance(stmt.value, (ast.List, ast.Tuple)):
                    val = stmt.value
                break
        if isinstance(val, ast.Name):
            return [], f"<{target}> — list built dynamically, not a literal"
    if isinstance(val, (ast.List, ast.Tuple)):
        return [e.id for e in val.elts if isinstance(e, ast.Name)], None
    return [], None


# ================================================= STRATEGY: agent discovery
def agents_constructor_call(mods, sec):
    ctors = set(sec["constructors"])
    childk, toolk = set(sec.get("child_keywords", [])), set(sec.get("tool_keywords", []))
    fmap = sec.get("field_map", {})
    out = []
    for m in mods:
        for stmt in ast.walk(m.tree):
            tgt = val = None
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                tgt, val = stmt.targets[0].id, stmt.value
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                tgt, val = stmt.target.id, stmt.value
            if not (tgt and isinstance(val, ast.Call) and cname(val.func) in ctors):
                continue
            a = {"name": tgt, "constructor": cname(val.func),
                 "location": f"{m.rel}:{stmt.lineno}", "fields": {}, "children": [], "tools": [],
                 "_prov": {}}
            # positional model arg (Vertex: GenerativeModel("gemini-1.5-pro", ...))
            mpos = sec.get("model_positional")
            if mpos is not None and len(val.args) > mpos:
                v, tier, gap = resolve(val.args[mpos], m)
                a["fields"]["model_primary"] = v
                a["_prov"]["model_primary"] = prov(tier, f"{m.rel}:{stmt.lineno}", gap)
            for kw in val.keywords:
                if kw.arg in childk:
                    a["children"], _ = _name_list(kw.value, m)
                elif kw.arg in toolk:
                    a["tools"], unres = _name_list(kw.value, m)
                    if unres:
                        a["fields"]["tools_unresolved"] = unres
                        a["_prov"]["tools_unresolved"] = prov(
                            "L3", f"{m.rel}:{kw.value.lineno}",
                            "tools list built dynamically — enumerate via profile or human")
                else:
                    canon = fmap.get(kw.arg, kw.arg)
                    v, tier, gap = resolve(kw.value, m)
                    a["fields"][canon] = v
                    a["_prov"][canon] = prov(tier, f"{m.rel}:{kw.lineno}", gap)
            out.append(a)
    return out, [], None


def agents_prompt_constant(mods, sec):
    contains = sec.get("name_contains", "PROMPT")
    field = sec.get("field", "system_prompt_ref")
    out = []
    for m in mods:
        for node in m.tree.body:
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) \
               and isinstance(node.value.value, str):
                for t in node.targets:
                    if isinstance(t, ast.Name) and t.id.isupper() and contains in t.id:
                        txt = node.value.value
                        out.append({
                            "name": t.id, "constructor": "prompt_constant",
                            "location": f"{m.rel}:{node.lineno}",
                            "fields": {field: {"value": txt[:70].replace(chr(10), " ") + "…",
                                               "length_chars": len(txt)}},
                            "children": [], "tools": [],
                            "_prov": {field: prov("L1", f"{m.rel}:{node.lineno}")}})
    return out, [], None


def agents_builder(mods, sec):
    ctors = set(sec["constructors"])
    calls = sec.get("builder_calls", {})
    graph_vars, fields_by_var = set(), {}
    # find the StateGraph(...) construction to capture fields + var name
    agents = []
    for m in mods:
        for stmt in ast.walk(m.tree):
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                tgt = stmt.targets[0].id if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name) \
                      else (stmt.target.id if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) else None)
                val = stmt.value
                if tgt and isinstance(val, ast.Call) and cname(val.func) in ctors:
                    graph_vars.add(tgt)
                    a = {"name": tgt, "constructor": cname(val.func),
                         "location": f"{m.rel}:{stmt.lineno}", "fields": {}, "children": [], "tools": [], "_prov": {}}
                    for kw in val.keywords:
                        canon = sec.get("field_map", {}).get(kw.arg, kw.arg)
                        v, tier, gap = resolve(kw.value, m)
                        a["fields"][canon] = v
                        a["_prov"][canon] = prov(tier, f"{m.rel}:{kw.lineno}", gap)
                    agents.append(a)
    # walk builder calls -> graph nodes/edges/entry
    gnodes, edges, entry = [], [], None
    for m in mods:
        for c in ast.walk(m.tree):
            if not isinstance(c, ast.Call): continue
            meth = cname(c.func)
            if meth not in calls: continue
            if isinstance(c.func, ast.Attribute) and isinstance(c.func.value, ast.Name) \
               and c.func.value.id not in graph_vars:
                continue
            role = calls[meth]["role"]
            lit = [a.value for a in c.args if isinstance(a, ast.Constant)]
            if role == "node" and lit: gnodes.append(lit[0])
            elif role == "edge" and len(lit) >= 2:
                edges.append({"from": lit[0], "to": lit[1], "confidence": "static_certain"})
            elif role == "conditional_edge" and lit:
                for t in _router_targets(m, c):
                    edges.append({"from": lit[0], "to": t, "confidence": "static_possible"})
            elif role == "entry" and lit: entry = lit[0]
    for n in gnodes:
        agents.append({"name": n, "constructor": "graph_node", "location": "-",
                       "fields": {}, "children": [], "tools": [], "_prov": {}})
    return agents, edges, entry


def _router_targets(mod, call):
    fname = next((a.id for a in call.args[1:] if isinstance(a, ast.Name)), None)
    if not fname: return []
    for n in ast.walk(mod.tree):
        if isinstance(n, ast.FunctionDef) and n.name == fname:
            return [r.value.value for r in ast.walk(n)
                    if isinstance(r, ast.Return) and isinstance(r.value, ast.Constant)]
    return []


def agents_decorated_class(mods, sec):
    """Agents are classes marked by a metadata decorator (@agent(name=..., role=...))
    and/or registered via Registration-object constructor calls
    (agent_registry.register(AgentRegistration(name=..., agent_class=...)))."""
    decos = set(sec.get("decorators", []))
    reg_ctors = set(sec.get("registration_ctors", []))
    fmap = sec.get("field_map", {})
    init_fields = sec.get("init_call_fields", {})     # callee name -> canonical field
    out, seen = [], {}
    for m in mods:
        for cls in ast.walk(m.tree):
            if not isinstance(cls, ast.ClassDef):
                continue
            for d in cls.decorator_list:
                if not (isinstance(d, ast.Call) and cname(d.func) in decos):
                    continue
                a = {"name": cls.name, "constructor": f"@{cname(d.func)} class",
                     "location": f"{m.rel}:{cls.lineno}", "fields": {},
                     "children": [], "tools": [], "_prov": {}}
                for kw in d.keywords:
                    if kw.arg == "name" and isinstance(kw.value, ast.Constant):
                        a["name"] = kw.value.value
                    canon = fmap.get(kw.arg, kw.arg)
                    v, tier, gap = resolve(kw.value, m)
                    a["fields"][canon] = v
                    a["_prov"][canon] = prov(tier, f"{m.rel}:{kw.lineno}", gap)
                # constants passed to well-known calls in the class body
                # (e.g. PromptBuilder.build("coordinator.md") -> system_prompt_ref)
                for c in ast.walk(cls):
                    if isinstance(c, ast.Call) and cname(c.func) in init_fields \
                       and c.args and isinstance(c.args[0], ast.Constant):
                        canon = init_fields[cname(c.func)]
                        a["fields"].setdefault(canon, c.args[0].value)
                        a["_prov"].setdefault(canon, prov("L1", f"{m.rel}:{c.lineno}"))
                seen[a["name"]] = a
                out.append(a)
    # registration constructor calls confirm decorated agents or add undecorated ones
    for m in mods:
        for node in ast.walk(m.tree):
            if not (isinstance(node, ast.Call) and cname(node.func) in reg_ctors):
                continue
            kws = {kw.arg: kw.value for kw in node.keywords}
            nm = kws.get("name")
            if not isinstance(nm, ast.Constant):
                continue
            if nm.value in seen:
                seen[nm.value]["fields"].setdefault("registered_at", f"{m.rel}:{node.lineno}")
                continue
            a = {"name": nm.value, "constructor": cname(node.func),
                 "location": f"{m.rel}:{node.lineno}", "fields": {}, "children": [], "tools": [], "_prov": {}}
            for kw in node.keywords:
                if kw.arg != "name" and isinstance(kw.value, ast.Constant):
                    canon = fmap.get(kw.arg, kw.arg)
                    a["fields"][canon] = kw.value.value
                    a["_prov"][canon] = prov("L1", f"{m.rel}:{kw.lineno}")
            seen[a["name"]] = a
            out.append(a)
    return out, [], None


def agents_generic_sweep(mods, sec):
    """No-profile fallback: assigned calls to known LLM-SDK constructors
    (guarded by the paired SDK import actually appearing in that module) or to
    agent-looking constructor names (*Agent), plus large ALL_CAPS prompt
    constants. All emitted evidence is tagged generic_sweep (reduced confidence)."""
    fmap = {"model": "model_primary", "model_name": "model_primary", "id": "model_primary",
            "instruction": "system_prompt_ref", "instructions": "system_prompt_ref",
            "system": "system_prompt_ref", "system_prompt": "system_prompt_ref",
            "system_instruction": "system_prompt_ref", "name": "agent_name"}
    pats = sec.get("constructor_name_patterns", [])
    out = []
    for m in mods:
        active_ctors = set()
        for sig in sec.get("sdk_signatures", []):
            if any(ln.startswith(p) for ln in m.import_lines for p in sig["import_prefixes"]):
                active_ctors |= set(sig["constructors"])
        for stmt in ast.walk(m.tree):
            tgt = val = None
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 \
                    and isinstance(stmt.targets[0], ast.Name):
                tgt, val = stmt.targets[0].id, stmt.value
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                tgt, val = stmt.target.id, stmt.value
            if not (tgt and isinstance(val, ast.Call)):
                continue
            cn = cname(val.func)
            if not cn or (cn not in active_ctors
                          and not any(fnmatch.fnmatch(cn, p) for p in pats)):
                continue
            a = {"name": tgt, "constructor": cn, "location": f"{m.rel}:{stmt.lineno}",
                 "fields": {}, "children": [], "tools": [], "_prov": {},
                 "discovery_confidence": "generic_sweep"}
            for kw in val.keywords:
                if kw.arg == "tools":
                    a["tools"], unres = _name_list(kw.value, m)
                    if unres:
                        a["fields"]["tools_unresolved"] = unres
                    continue
                canon = fmap.get(kw.arg, kw.arg)
                v, tier, gap = resolve(kw.value, m)
                a["fields"][canon] = v
                a["_prov"][canon] = prov(tier, f"{m.rel}:{kw.lineno}", gap)
            out.append(a)
    # large ALL_CAPS string constants read as prompt-defined agents
    prompts, _, _ = agents_prompt_constant(mods, {"name_contains": "", "field": "system_prompt_ref"})
    minlen = sec.get("min_prompt_chars", 200)
    for p in prompts:
        if p["fields"]["system_prompt_ref"]["length_chars"] >= minlen:
            p["discovery_confidence"] = "generic_sweep"
            out.append(p)
    return out, [], None


AGENT_STRATEGIES = {"constructor_call": agents_constructor_call,
                    "prompt_constant": agents_prompt_constant,
                    "builder": agents_builder,
                    "decorated_class": agents_decorated_class,
                    "generic_sweep": agents_generic_sweep}


# ================================================= STRATEGY: model discovery
def model_from_agent_fields(mods, sec, agents):
    for a in agents:
        if "model_primary" in a["fields"]:
            return {"model_primary": {"value": a["fields"]["model_primary"],
                                      **a["_prov"].get("model_primary", {})}}
    return {}


def model_function_default(mods, sec, agents):
    funcs = set(sec["functions"]); pmap = sec["params"]; out = {}
    for m in mods:
        for fn in ast.walk(m.tree):
            if isinstance(fn, ast.FunctionDef) and fn.name in funcs:
                defaults = fn.args.defaults
                pos = fn.args.args[-len(defaults):] if defaults else []
                for a, d in zip(pos, defaults):
                    if a.arg in pmap and isinstance(d, ast.Constant):
                        canon = pmap[a.arg]
                        gap = "default parameter — confirm production override via telemetry" \
                              if canon == "model_primary" else None
                        out[canon] = {"value": d.value, **prov("L2", f"{m.rel}:{fn.lineno} (default arg)", gap)}
    return out


def model_constructor_keyword(mods, sec, agents):
    """Model named as a keyword arg of a wrapper constructor, e.g.
    GeminiModel(model_name=config["primary_model"]). Config-driven values
    resolve to L3 with a gap note — the value lives outside the code."""
    ctors = set(sec["constructors"]); key = sec.get("keyword", "model_name"); out = {}
    for m in mods:
        for node in ast.walk(m.tree):
            if isinstance(node, ast.Call) and cname(node.func) in ctors:
                for kw in node.keywords:
                    if kw.arg == key:
                        v, tier, gap = resolve(kw.value, m)
                        out.setdefault("model_primary",
                                       {"value": v, **prov(tier, f"{m.rel}:{kw.lineno}",
                                                           sec.get("gap_note") or gap)})
    return out


def model_generic(mods, sec, agents):
    """Agent fields first; else sweep any call keyword that names a model and
    whose resolved value looks like a model id (known family prefix)."""
    out = model_from_agent_fields(mods, sec, agents)
    if out:
        return out
    kws = set(sec.get("model_keywords", []))
    prefixes = tuple(sec.get("value_prefixes", []))
    for m in mods:
        for node in ast.walk(m.tree):
            if not isinstance(node, ast.Call):
                continue
            for kw in node.keywords:
                if kw.arg in kws:
                    v, tier, gap = resolve(kw.value, m)
                    if isinstance(v, str) and v.lower().startswith(prefixes):
                        return {"model_primary": {"value": v,
                                **prov(tier, f"{m.rel}:{kw.lineno}",
                                       (gap + "; " if gap else "") + "generic sweep — verify")}}
    return {}


MODEL_STRATEGIES = {"from_agent_fields": model_from_agent_fields,
                    "function_default": model_function_default,
                    "constructor_keyword": model_constructor_keyword,
                    "generic_model": model_generic}


# ================================================= STRATEGY: tool discovery
def tools_keyword_list(mods, sec, agents, prof):
    names = {t for a in agents for t in a["tools"]}
    return _build_tools(mods, names, prof, handler_of={})


def tools_decorator_or_keyword(mods, sec, agents, prof):
    names = {t for a in agents for t in a["tools"]}
    decos = set(sec.get("decorators", []))
    for m in mods:
        for fn in ast.walk(m.tree):
            if isinstance(fn, ast.FunctionDef):
                for d in fn.decorator_list:
                    if (cname(d) or getattr(d, "id", None)) in decos:
                        names.add(fn.name)
    for pat in sec.get("exclude_name_patterns", []):
        names = {n for n in names if not fnmatch.fnmatch(n, pat)}
    return _build_tools(mods, names, prof, handler_of={})


def tools_dispatch_dict(mods, sec, agents, prof):
    dict_names = set(sec["dict_names"]); handler_of = {}; reg = {}
    for m in mods:
        for node in ast.walk(m.tree):
            tgt = val = None
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                tgt, val = node.targets[0].id, node.value
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                tgt, val = node.target.id, node.value      # DISPATCH: dict[...] = {...}
            if tgt in dict_names and isinstance(val, ast.Dict):
                for k, v in zip(val.keys, val.values):
                    if isinstance(k, ast.Constant):
                        handler_of[k.value] = cname(v) or "?"
                        reg[k.value] = f"{m.rel}:{node.lineno}"
    return _build_tools(mods, set(handler_of), prof, handler_of, reg)


def tools_function_declaration(mods, sec, agents, prof):
    """Vertex: tools are FunctionDeclaration(name=..., parameters=...) constructions,
    usually nested inside Tool(function_declarations=[...])."""
    decl_ctor = sec.get("declaration_ctor", "FunctionDeclaration")
    handler_of, schemas_inline, reg = {}, {}, {}
    for m in mods:
        for node in ast.walk(m.tree):
            if isinstance(node, ast.Call) and cname(node.func) == decl_ctor:
                name = params = None
                for kw in node.keywords:
                    if kw.arg == "name" and isinstance(kw.value, ast.Constant):
                        name = kw.value.value
                    if kw.arg == "parameters":
                        params = _json_schema_props(kw.value)
                if name:
                    handler_of[name] = name          # impl fn usually shares the tool name
                    schemas_inline[name] = params or {}
                    reg[name] = f"{m.rel}:{node.lineno}"
    tools = _build_tools(mods, set(handler_of), prof, handler_of, reg)
    # prefer the schema declared inline in the FunctionDeclaration
    for t in tools:
        if schemas_inline.get(t["name"]):
            t["schema"] = {"type": "object", "properties": schemas_inline[t["name"]]}
    return tools


def _json_schema_props(node):
    """Read a literal {'type':'object','properties':{...}} dict node into props."""
    if not isinstance(node, ast.Dict):
        return {}
    for k, v in zip(node.keys, node.values):
        if isinstance(k, ast.Constant) and k.value == "properties" and isinstance(v, ast.Dict):
            out = {}
            for pk, pv in zip(v.keys, v.values):
                if isinstance(pk, ast.Constant):
                    typ = "string"
                    if isinstance(pv, ast.Dict):
                        for tk, tv in zip(pv.keys, pv.values):
                            if isinstance(tk, ast.Constant) and tk.value == "type" and isinstance(tv, ast.Constant):
                                typ = tv.value
                    out[pk.value] = {"type": typ}
            return out
    return {}


def tools_class_registration(mods, sec, agents, prof):
    """Tools are classes marked by @tool(name=..., permissions=[...]) and/or
    registered via ToolRegistration(name=..., permissions=[...], tool_class=...).
    Declared permission strings ("customer.read", "notification.send") are
    deterministic evidence for the read/write split; the invoke() body is
    walked for corroborating write signals. Schema comes from invoke()'s
    signature."""
    decos = set(sec.get("decorators", []))
    reg_ctors = set(sec.get("registration_ctors", []))
    method = sec.get("invoke_method", "invoke")
    info = {}                                       # name -> declared/cls/mod/reg
    for m in mods:
        for cls in ast.walk(m.tree):
            if not isinstance(cls, ast.ClassDef):
                continue
            for d in cls.decorator_list:
                if not (isinstance(d, ast.Call) and cname(d.func) in decos):
                    continue
                kws = {kw.arg: kw.value for kw in d.keywords}
                nm = kws.get("name")
                nm = nm.value if isinstance(nm, ast.Constant) else cls.name
                perms = [e.value for e in getattr(kws.get("permissions"), "elts", [])
                         if isinstance(e, ast.Constant)]
                info[nm] = {"declared": perms, "cls": cls, "mod": m,
                            "reg": f"{m.rel}:{cls.lineno}"}
        for node in ast.walk(m.tree):
            if not (isinstance(node, ast.Call) and cname(node.func) in reg_ctors):
                continue
            kws = {kw.arg: kw.value for kw in node.keywords}
            nm = kws.get("name")
            if not isinstance(nm, ast.Constant):
                continue
            e = info.setdefault(nm.value, {"declared": [], "cls": None, "mod": m, "reg": None})
            e["reg"] = e["reg"] or f"{m.rel}:{node.lineno}"
            perms = [x.value for x in getattr(kws.get("permissions"), "elts", [])
                     if isinstance(x, ast.Constant)]
            if perms and not e["declared"]:
                e["declared"] = perms

    P = SHARED["permission_signals"]
    read_ops = set(P.get("declared_read_ops", []))
    write_ops = set(P.get("declared_write_ops", []))
    out = []
    for name in sorted(info):
        e = info[name]; ev = []; perm = None
        ops = [p.rsplit(".", 1)[-1].lower() for p in e["declared"]]
        if e["declared"]:
            ev.append("declared permissions: " + ", ".join(e["declared"]))
            if any(o in write_ops for o in ops):
                perm = "write"; ev.append("declared op implies mutation")
            elif ops and all(o in read_ops for o in ops):
                perm = "read_unverified"
                ev.append("all declared ops are read-class — needs human verification")
        handler, props = None, {}
        if e["cls"] is not None:
            for fn in e["cls"].body:
                if isinstance(fn, ast.FunctionDef) and fn.name == method:
                    handler = f"{e['cls'].name}.{method}"
                    for a_ in fn.args.args:
                        if a_.arg == "self":
                            continue
                        t = "string"
                        if isinstance(a_.annotation, ast.Name):
                            t = {"str": "string", "int": "integer", "float": "number",
                                 "bool": "boolean"}.get(a_.annotation.id, "string")
                        props[a_.arg] = {"type": t}
                    writes, http, sqls, _ = _write_signals(fn, mods, prof["permission"].get("hop_into", []))
                    if writes:
                        perm = "write"; ev.append("mutating call: " + ", ".join(sorted(set(writes))))
                    if http:
                        perm = "write"; ev.append("HTTP write: " + ", ".join(sorted(set(http))))
                    if sqls:
                        perm = "write"; ev.append("SQL write: " + ", ".join(sorted(sqls)))
        if perm is None:
            perm = P["unknown_defaults_to"]
            ev.append("no clear signal, defaulting to write")
        out.append({"name": name, "tool_permission": perm, "verified_flag": False,
                    "permission_evidence": "; ".join(ev), "handler": handler,
                    "schema": {"type": "object", "properties": props},
                    "registered_at": e["reg"]})
    return out


def tools_generic_sweep(mods, sec, agents, prof):
    """No-profile fallback: agents' tools lists, functions with tool-ish
    decorators, and module collections holding >= min_collection_size
    references to repo-defined functions (dispatch dicts / tool lists)."""
    names = {t for a in agents for t in a["tools"]}
    repo_fns = {fn.name for m in mods for fn in ast.walk(m.tree)
                if isinstance(fn, ast.FunctionDef)}
    decos = set(sec.get("tool_decorators", []))
    minsize = sec.get("min_collection_size", 2)
    for m in mods:
        for fn in ast.walk(m.tree):
            if isinstance(fn, ast.FunctionDef):
                for d in fn.decorator_list:
                    if (cname(d) or getattr(d, "id", None)) in decos:
                        names.add(fn.name)
        for node in ast.walk(m.tree):
            val = None
            if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                    and isinstance(node.targets[0], ast.Name):
                val = node.value
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                val = node.value
            refs = []
            if isinstance(val, (ast.List, ast.Tuple)):
                refs = [e.id for e in val.elts if isinstance(e, ast.Name)]
            elif isinstance(val, ast.Dict):
                refs = [cname(v) for v in val.values if cname(v)]
            fn_refs = [r for r in refs if r in repo_fns]
            if len(fn_refs) >= minsize:
                names |= set(fn_refs)
    return _build_tools(mods, names, prof, handler_of={})


TOOL_STRATEGIES = {"keyword_list": tools_keyword_list,
                   "decorator_or_keyword": tools_decorator_or_keyword,
                   "dispatch_dict": tools_dispatch_dict,
                   "function_declaration": tools_function_declaration,
                   "class_registration": tools_class_registration,
                   "generic_sweep": tools_generic_sweep}


# ================================================= STRATEGY: schema discovery
def _schemas_from_signature(mods, names):
    out = {}
    for m in mods:
        for fn in ast.walk(m.tree):
            if isinstance(fn, ast.FunctionDef) and fn.name in names:
                props = {}
                for a in fn.args.args:
                    t = "string"
                    if isinstance(a.annotation, ast.Name):
                        t = {"str":"string","int":"integer","float":"number","bool":"boolean"}.get(a.annotation.id,"string")
                    if a.arg not in ("self", "services", "input_dict", "ctx"):
                        props[a.arg] = {"type": t}
                out[fn.name] = props
    return out


def _schemas_pydantic(mods, suffix):
    out = {}
    for m in mods:
        for cls in ast.walk(m.tree):
            if isinstance(cls, ast.ClassDef) and cls.name.endswith(suffix):
                props = {}
                for stmt in cls.body:
                    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                        typ = getattr(stmt.annotation, "id", "string")
                        props[stmt.target.id] = {"type": {"str":"string","float":"number",
                                                          "int":"integer","bool":"boolean"}.get(typ,"string")}
                base = cls.name[:-len(suffix)]
                snake = "".join("_"+c.lower() if c.isupper() else c for c in base).lstrip("_")
                out[snake] = props
    return out


# ================================================= STRATEGY: permission
# follower tokens + how many tokens after the keyword they may appear
# (SQL keeps them adjacent — INSERT INTO, DROP TABLE — except UPDATE <table> SET)
_SQL_FOLLOWERS = {"insert": (("into", "values"), 1), "update": (("set",), 6),
                  "delete": (("from",), 1), "merge": (("into",), 1),
                  "drop": (("table", "index", "view", "database"), 1),
                  "alter": (("table", "index", "view", "database"), 1),
                  "truncate": (("table", "index", "view", "database"), 1)}


def _sql_write_hit(s):
    """A string that IS a mutating SQL statement: anchored write keyword plus
    its follower token within SQL-typical distance ('DELETE FROM', 'UPDATE
    <table> SET'). Prose like 'Update only the fields...' or 'delete this
    file from the workspace' does not match."""
    kws = SHARED["permission_signals"].get("write_sql_keywords", [])
    if not kws:
        return None
    s = s.strip().lower()
    m = re.match(r"^(%s)\b" % "|".join(map(re.escape, kws)), s)
    if not m:
        return None
    followers, max_dist = _SQL_FOLLOWERS.get(m.group(1), ((), 0))
    tokens = re.findall(r"[a-z_][\w.]*", s[m.end():])[:max_dist]
    if any(f in tokens for f in followers):
        return m.group(1).upper()
    return None


def _write_signals(fn, mods, hop_into):
    P = SHARED["permission_signals"]; seen, sqls = set(), set()
    def scan(f):
        for n in ast.walk(f):
            if isinstance(n, ast.Call):
                seen.add((cname(n.func) or "").lower())
            elif isinstance(n, ast.Constant) and isinstance(n.value, str):
                hit = _sql_write_hit(n.value)
                if hit: sqls.add(hit)
            elif isinstance(n, ast.JoinedStr):     # f-string SQL: join the fragments
                txt = " ? ".join(p.value for p in n.values
                                 if isinstance(p, ast.Constant) and isinstance(p.value, str))
                hit = _sql_write_hit(txt)
                if hit: sqls.add(hit)
    scan(fn)
    for called in list(seen):
        if any(called.startswith(h) for h in hop_into):
            hf = _find_fn(mods, called)
            if hf: scan(hf)
    writes = [c for c in seen if any(c.startswith(x) for x in P["write_method_prefixes"])]
    http = [c for c in seen if c in P["write_http_verbs"]]
    return writes, http, sqls, seen


def _find_fn(mods, name):
    for m in mods:
        for fn in ast.walk(m.tree):
            if isinstance(fn, ast.FunctionDef) and fn.name == name:
                return fn
    return None


def classify_permission(tool, mods, prof, handler_of):
    P = SHARED["permission_signals"]
    strat = prof["permission"]["strategy"]
    hop = prof["permission"].get("hop_into", [])
    target = handler_of.get(tool, tool) if strat == "handler_walk" else tool
    fn = _find_fn(mods, target) or _find_fn(mods, f"handle_{tool}")
    ev = []
    # name signal
    if any(tool.startswith(x.rstrip("_")+"_") or tool.startswith(x) for x in P["write_method_prefixes"]):
        ev.append(f"name '{tool}' implies mutation")
    if any(tool.startswith(x) for x in P["read_method_prefixes"]):
        ev.append(f"name '{tool}' implies read")
    if fn:
        writes, http, sqls, _ = _write_signals(fn, mods, hop)
        if writes: ev.append("mutating call: " + ", ".join(sorted(set(writes))))
        if http: ev.append("HTTP write: " + ", ".join(sorted(set(http))))
        if sqls: ev.append("SQL write: " + ", ".join(sorted(sqls)))
        if writes or http or sqls:
            return "write", "; ".join(ev)
    if any("read" in e for e in ev) and not any("mutat" in e or "HTTP" in e for e in ev):
        return "read_unverified", "; ".join(ev) + " — no mutating call; needs human verification"
    return P["unknown_defaults_to"], "; ".join(ev) + " — no clear signal, defaulting to write"


def _build_tools(mods, names, prof, handler_of, reg=None):
    reg = reg or {}
    schema_strat = prof["schemas"]["strategy"]
    schemas = _schemas_pydantic(mods, prof["schemas"].get("suffix", "Input")) if schema_strat == "pydantic_input" \
              else _schemas_from_signature(mods, {handler_of.get(n, n) for n in names} | names)
    out = []
    for name in sorted(names):
        perm, ev = classify_permission(name, mods, prof, handler_of)
        props = schemas.get(name, {})
        out.append({"name": name, "tool_permission": perm, "verified_flag": False,
                    "permission_evidence": ev, "handler": handler_of.get(name),
                    "schema": {"type": "object", "properties": props},
                    "registered_at": reg.get(name)})
    return out


# ======================================================================= detect
def detect(mods, profiles):
    """Import signatures outweigh structure markers 3:1, and markers only count
    at MODULE level — function-local variables that happen to share a marker
    name (e.g. a local `tool_registry`) must not sway detection."""
    src_names = set()
    for m in mods:
        for n in m.tree.body:
            if isinstance(n, ast.FunctionDef):
                src_names.add(n.name)
            if isinstance(n, (ast.Assign, ast.AnnAssign)):
                for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                    if isinstance(t, ast.Name):
                        src_names.add(t.id)
    scores, evidence = {}, {}
    for name, prof in profiles.items():
        if name.startswith("_"): continue
        idf = prof["identify"]
        imp_hits = [f"import {ln}" for m in mods for ln in m.import_lines
                    if any(ln.startswith(s) for s in idf.get("import_signatures", []))]
        mk_hits = [f"marker {mk}" for mk in idf.get("structure_markers", []) if mk in src_names]
        if imp_hits or mk_hits:
            scores[name] = (3 * len(imp_hits) + len(mk_hits), len(imp_hits))
            evidence[name] = imp_hits + mk_hits
    if not scores: return None, []
    # ties: more imports wins; residual ties fall to profiles.json insertion order
    best = max(scores, key=lambda k: scores[k])
    return best, evidence[best]


# ======================================================================= run
def run(root: Path, forced=None):
    print(f"\n{'='*74}\nAST DISCOVERY ENGINE  ·  {root.name}\n{'='*74}")
    mods = parse_repo(root)
    print(f"[1] parsed {len(mods)} source modules (deps/tests excluded, none executed)")
    if len(mods) > 400:
        print("    ! that is a lot of files — is this one repo, or a parent folder?")

    fw, ev = (forced, ["forced"]) if forced else detect(mods, PROFILES)
    if not fw:
        fw, ev = "_generic", ["no profile matched"]
        print("[2] framework: GENERIC MODE — no profile matched; heuristic sweep, reduced confidence")
    else:
        print(f"[2] framework: {fw}   ({', '.join(ev[:3])})")
    prof = PROFILES[fw]

    agents, edges, gentry = AGENT_STRATEGIES[prof["agents"]["strategy"]](mods, prof["agents"])
    print(f"[3] agents: {len(agents)}  (strategy: {prof['agents']['strategy']})")
    for a in agents[:8]:
        print(f"      {a['name']:<26} {a['constructor']:<16} {a['location']}")

    model = MODEL_STRATEGIES[prof["model"]["strategy"]](mods, prof["model"], agents)
    print(f"[4] model: {model.get('model_primary',{}).get('value','—')} "
          f"[{model.get('model_primary',{}).get('tier','?')}]")

    tools = TOOL_STRATEGIES[prof["tools"]["strategy"]](mods, prof["tools"], agents, prof)
    print(f"[5] tools: {len(tools)}  (strategy: {prof['tools']['strategy']})")
    for t in tools:
        flag = "!!" if t["tool_permission"] == "write" else "??"
        print(f"      {flag} {t['name']:<20} {t['tool_permission']:<16} {t['permission_evidence'][:60]}")

    # orchestration
    coord_key = prof.get("entry_point", {}).get("coordinator_name_contains")
    if coord_key:
        entry = next((a["name"] for a in agents if coord_key in a["name"]), None)
        subs = [a["name"] for a in agents if a["name"] != entry]
    else:
        indeg = {a["name"]: 0 for a in agents}
        for a in agents:
            for c in a["children"]:
                if c in indeg: indeg[c] += 1
        roots = [a["name"] for a in agents if indeg[a["name"]] == 0]
        entry = gentry or (roots[0] if roots else None)
        subs = [a["name"] for a in agents if a["name"] != entry]
    otype = "coordinator" if len(agents) > 1 else "single"
    print(f"[6] orchestration: {otype}  entry={entry}  sub_agents={len(subs)}")

    writes = [t["name"] for t in tools if t["tool_permission"] == "write"]
    unver = [t["name"] for t in tools]
    print(f"[7] build-blockers: {len(unver)} unverified permissions, {len(writes)} write tools")

    doc = {"source_framework": fw,
           "orchestration": {"orchestration_type": otype, "entry_point": entry, "sub_agents": subs},
           "agents": [{"name": a["name"], "location": a["location"],
                       "fields": a["fields"], "children": a["children"], "tools": a["tools"]} for a in agents],
           "model": model,
           "tools": tools,
           "graph": {"edges": edges},
           "provenance": {f"agents.{a['name']}.{k}": v for a in agents for k, v in a["_prov"].items()},
           "build_blockers": {"unverified_permissions": unver, "write_tools": writes}}
    out = root.parent / f"canonical_{fw}.json"
    out.write_text(json.dumps(doc, indent=2, default=str))
    print(f"[8] -> {out.name}\n")
    return doc


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        print("usage: python engine.py <repo_path> [--profile NAME]"); sys.exit(1)
    root = Path(args[0])
    forced = args[args.index("--profile")+1] if "--profile" in args else None
    run(root, forced)


# ===================================================== library entry point
def discover(root: "Path", forced=None) -> dict:
    """Deterministic discovery. Returns the canonical draft dict. No prints, no file write."""
    from pathlib import Path as _P
    root = _P(root)
    mods = parse_repo(root)
    fw, ev = (forced, ["forced"]) if forced else detect(mods, PROFILES)
    generic = False
    if not fw:
        fw, generic = "_generic", True
        ev = ["no profile matched — generic heuristic sweep at reduced confidence"]
    prof = PROFILES[fw]
    agents, edges, gentry = AGENT_STRATEGIES[prof["agents"]["strategy"]](mods, prof["agents"])
    model = MODEL_STRATEGIES[prof["model"]["strategy"]](mods, prof["model"], agents)
    tools = TOOL_STRATEGIES[prof["tools"]["strategy"]](mods, prof["tools"], agents, prof)

    # import-graph reachability: annotate + demote, never delete — dead copies
    # (old versions of an agent) stay visible but flagged for the LLM/human.
    index = mods[0].symtab if mods else {}
    graph = build_import_graph(mods, index)
    seeds = entry_seeds(mods, prof)
    reach = reachable_set(graph, seeds)
    for a in agents:
        a["reachable"] = (a.get("location") or "").rsplit(":", 1)[0] in reach
    # inconclusive valve: if the graph reaches NO agent (bad seeds, dynamic
    # imports), demoting everything would be pure noise — flag and stand down.
    inconclusive = bool(agents) and not any(a["reachable"] for a in agents)
    if inconclusive:
        for a in agents:
            a["reachable"] = True
    agents.sort(key=lambda a: not a["reachable"])          # stable: reachable first
    for t in tools:
        srcs = _fn_modules(mods, (t.get("handler") or t["name"]).rsplit(".", 1)[-1])
        if t.get("registered_at"):
            srcs.append(t["registered_at"].rsplit(":", 1)[0])
        t["reachable"] = True if inconclusive or not srcs else any(s in reach for s in srcs)

    coord_key = prof.get("entry_point", {}).get("coordinator_name_contains")
    if coord_key:
        entry = next((a["name"] for a in agents if coord_key in a["name"]), None)
    else:
        indeg = {a["name"]: 0 for a in agents}
        for a in agents:
            for c in a["children"]:
                if c in indeg: indeg[c] += 1
        roots = [a["name"] for a in agents if indeg[a["name"]] == 0]
        entry = gentry or (roots[0] if roots else None)
    subs = [a["name"] for a in agents if a["name"] != entry]
    otype = "coordinator" if len(agents) > 1 else "single"

    # root ambiguity signal for the agent to reason about
    if coord_key:
        root_candidates = [a["name"] for a in agents if coord_key in a["name"]]
    else:
        root_candidates = roots if not gentry else [gentry]
    root_candidates = list(dict.fromkeys(root_candidates))
    reach_by_name = {}
    for a in agents:
        reach_by_name[a["name"]] = reach_by_name.get(a["name"], False) or a["reachable"]
    root_candidates = [n for n in root_candidates if reach_by_name.get(n, True)] + \
                      [n for n in root_candidates if not reach_by_name.get(n, True)]
    unreachable_candidates = [n for n in root_candidates if not reach_by_name.get(n, True)]

    writes = [t["name"] for t in tools if t["tool_permission"] == "write"]
    unver = [t["name"] for t in tools]
    return {
        "source_framework": "generic" if generic else fw,
        "generic_mode": generic, "detection_evidence": ev[:4],
        "orchestration": {"orchestration_type": otype, "entry_point": entry,
                          "entry_point_candidates": root_candidates,
                          "unreachable_candidates": unreachable_candidates, "sub_agents": subs},
        "reachability": {"seeds": sorted(seeds), "reachable_module_count": len(reach),
                         "inconclusive": inconclusive},
        "agents": [{"name": a["name"], "location": a["location"], "fields": a["fields"],
                    "children": a["children"], "tools": a["tools"],
                    "reachable": a["reachable"],
                    **({"discovery_confidence": a["discovery_confidence"]}
                       if "discovery_confidence" in a else {})} for a in agents],
        "model": model, "tools": tools, "graph": {"edges": edges},
        "provenance": {f"agents.{a['name']}.{k}": v for a in agents for k, v in a["_prov"].items()},
        "build_blockers": {"unverified_permissions": unver, "write_tools": writes},
        "module_count": len(mods),
    }
