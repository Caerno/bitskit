"""Code graph of a Python package via ast. Nodes: module, class, function, method (qualified names);
edges: imports, defines, inherits, calls. A call is resolved when its target is a project definition reached through:
  name      — the import table in scope (module level, plus imports inside the function) with re-exports through package
              __init__ followed (a re-exported function wins over a same-named submodule), or a module-level name;
  module_attr — mod.f() where mod is an imported project module;
  self      — self./cls. method of the enclosing class or its project bases, in C3 method resolution order;
  typed     — obj.m() where obj is a parameter / local / self attribute annotated (or assigned from a class call or an annotated
              parameter) with a project class; containers resolve to the container (Repo[User] -> Repo), Optional/Annotated unwrap.
Names bound inside a function (parameters, assignments, loop and with targets, nested defs) shadow imports and module names:
a call through such a name is not resolved by spelling. Decorators and default values belong to the enclosing scope.
Nested classes are not nodes: their code is attributed to the enclosing definition, without self resolution.
Calls named like a project definition but on objects of external modules (subprocess.run, os.path.join) are 'external', not unresolved.
Imports only under `if TYPE_CHECKING:` give 'imports_typing' edges (no runtime dependency).
build(root, pkg) -> {'defs', 'edges', 'report'}. CLI: python -m bitskitten.codegraph <src_root> <package> <out.json>"""
import ast, json, os, sys, collections

BUILTIN_ATTRS = {a for t in (str, bytes, dict, list, set, tuple, int, float) for a in dir(t) if not a.startswith("_")}
WRAPPERS = {"Optional", "Annotated", "ClassVar", "Final", "Required", "NotRequired", "ReadOnly", "Type"}
FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef)


def _module_stmts(body):
    """module-level statements, including those inside module-level if / try / with blocks (not inside defs or classes)"""
    for n in body:
        yield n
        if isinstance(n, (ast.If, ast.Try, ast.With, ast.AsyncWith)) or type(n).__name__ == "TryStar":
            for f in ("body", "orelse", "finalbody"):
                yield from _module_stmts(getattr(n, f, []) or [])
            for h in getattr(n, "handlers", []) or []:
                yield from _module_stmts(h.body)


def _is_type_checking(test):
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING")


def _own_nodes(fn):
    """nodes of a function body, not descending into nested defs, classes and lambdas"""
    stack = list(fn.body)
    while stack:
        n = stack.pop(); yield n
        if not isinstance(n, FUNCS + (ast.ClassDef, ast.Lambda)):
            stack.extend(ast.iter_child_nodes(n))


def _bound(fn):
    """names bound in a function's own scope: parameters, assignment / loop / with / except / walrus targets, nested def and class
    names, minus `global` / `nonlocal` declarations. Imports are tracked separately (as an import overlay)."""
    a = fn.args
    out = {x.arg for x in a.args + a.kwonlyargs + a.posonlyargs} | {x.arg for x in (a.vararg, a.kwarg) if x}
    free = set()
    for n in _own_nodes(fn):
        if isinstance(n, FUNCS + (ast.ClassDef,)): out.add(n.name)
        elif isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)): out.add(n.id)
        elif isinstance(n, ast.ExceptHandler) and n.name: out.add(n.name)
        elif isinstance(n, (ast.Global, ast.Nonlocal)): free |= set(n.names)
    return out - free


def build(root, pkg):

    def modname(path):
        rel = os.path.relpath(path, root)[:-3].replace(os.sep, ".")
        return rel[:-9] if rel.endswith(".__init__") else rel

    def importable(path):  # pkg/a.b.py would collide with pkg/a/b.py: not an importable module, skipped
        return all(x.isidentifier() for x in os.path.relpath(path, root)[:-3].split(os.sep))

    files = sorted(os.path.join(d, f) for d, _, fs in os.walk(os.path.join(root, pkg)) for f in fs if f.endswith(".py"))
    trees, mods, failed = {}, {}, []
    rel = lambda p: os.path.relpath(p, root).replace(os.sep, "/")
    for p in files:
        if not importable(p):
            failed.append({"file": rel(p), "line": None, "error": "not an importable module name"}); continue
        try:
            with open(p, "rb") as fh: src = fh.read()  # bytes: the parser honours BOM and coding cookies
            trees[p] = ast.parse(src, filename=p); mods[p] = modname(p)
        except (SyntaxError, UnicodeDecodeError, ValueError, RecursionError, MemoryError) as e:  # reported, never silent
            failed.append({"file": rel(p), "line": getattr(e, "lineno", None), "error": f"{type(e).__name__}: {e}"[:200]})
    pkgs = {mods[p] for p in trees if p.endswith("__init__.py")}

    def import_table(m, nodes):
        """-> ({local name: project qualname}, {external local names}) for Import / ImportFrom nodes in module m"""
        imp, ext = {}, set()
        nodes = sorted(nodes, key=lambda n: n.lineno)  # a later import of a name wins
        for n in nodes:
            if isinstance(n, ast.Import):
                for a in n.names:
                    k = a.asname or (a.name if a.name.split(".")[0] == pkg else a.name.split(".")[0])
                    if a.name.split(".")[0] == pkg: imp[k] = a.name; ext.discard(k)
                    else: ext.add(k); imp.pop(k, None)
            elif isinstance(n, ast.ImportFrom):
                if n.level:
                    parts = m.split("."); keep = len(parts) - n.level + (1 if m in pkgs else 0)
                    src = ".".join(parts[:keep] + ([n.module] if n.module else [])) if keep >= 1 else None  # too deep: outside the package
                else:
                    src = n.module or ""
                for a in n.names:
                    k = a.asname or a.name
                    if src and src.split(".")[0] == pkg: imp[k] = f"{src}.{a.name}"; ext.discard(k)
                    else: ext.add(k); imp.pop(k, None)
        return imp, ext

    # pass 1: definitions (module level, including under if / try), class bodies, import tables
    defs, by_name, classes, bases_raw, imp_of, ext_of, imp_all, imp_full = {}, collections.defaultdict(set), {}, {}, {}, {}, {}, {}
    collisions, rets = [], {}
    for p, t in trees.items():
        m = mods[p]
        if m in defs: collisions.append(f"module {m} shadows {defs[m]['kind']} {m} ({defs[m]['file']})")
        defs[m] = {"kind": "module", "file": rel(p), "line": 1}
        for n in _module_stmts(t.body):
            if isinstance(n, FUNCS):
                q = f"{m}.{n.name}"; defs.setdefault(q, {"kind": "function", "file": rel(p), "line": n.lineno}); by_name[n.name].add(q)
                rets.setdefault(q, (m, n.returns))
            elif isinstance(n, ast.ClassDef):
                q = f"{m}.{n.name}"
                if q in classes: continue  # conditional redefinition: the first one is the node
                defs[q] = {"kind": "class", "file": rel(p), "line": n.lineno}; by_name[n.name].add(q)
                classes[q] = {}; bases_raw[q] = (m, n.bases)
                for b in n.body:
                    if isinstance(b, FUNCS):
                        mq = f"{q}.{b.name}"; defs.setdefault(mq, {"kind": "method", "file": rel(p), "line": b.lineno}); rets.setdefault(mq, (m, b.returns))
                        by_name[b.name].add(mq); classes[q].setdefault(b.name, mq)
        mod_imports = [n for n in _module_stmts(t.body) if isinstance(n, (ast.Import, ast.ImportFrom))]
        imp_full[m], ext_of[m] = import_table(m, mod_imports)
        # a module-level def or class after an import of the same name rebinds it (and the other way round)
        def_line = {}
        for n in _module_stmts(t.body):
            if isinstance(n, FUNCS + (ast.ClassDef,)): def_line[n.name] = max(def_line.get(n.name, 0), n.lineno)
        imp_line = {(a.asname or a.name.split(".")[0] if isinstance(n, ast.Import) else a.asname or a.name): n.lineno for n in mod_imports for a in n.names}
        imp_of[m] = {k: v for k, v in imp_full[m].items() if def_line.get(k, 0) < imp_line.get(k, 0)}
        typing_only = {id(x) for n in _module_stmts(t.body) if isinstance(n, ast.If) and _is_type_checking(n.test)
                       for x in ast.walk(n) if isinstance(x, (ast.Import, ast.ImportFrom))}
        every = [n for n in ast.walk(t) if isinstance(n, (ast.Import, ast.ImportFrom))]
        imp_all[m] = (import_table(m, [n for n in every if id(n) not in typing_only])[0],
                      import_table(m, [n for n in every if id(n) in typing_only])[0])  # imports edges: runtime, TYPE_CHECKING only

    def follow(q, depth=0):
        """resolve re-exports: pkg.sub.x where pkg.sub's import table maps x elsewhere; a re-export beats a same-named submodule"""
        if depth > 8: return None
        head, _, last = q.rpartition(".")
        re = imp_of.get(head, {}).get(last)
        if re and re != q and (q not in defs or defs[q]["kind"] == "module"):
            r = follow(re, depth + 1)
            if r: return r
        return q if q in defs else None

    def resolve_name(m, name, imp):
        if name in imp: return follow(imp[name])
        q = f"{m}.{name}"
        return q if q in defs else None

    bases = {}
    for q, (m, bl) in bases_raw.items():
        own = q.rsplit(".", 1)[1]
        bases[q] = [b for b in (resolve_name(m, x.id, imp_full[m] if x.id == own else imp_of[m]) if isinstance(x, ast.Name) else
                                follow(f"{imp_of[m].get(x.value.id, '')}.{x.attr}") if isinstance(x, ast.Attribute) and isinstance(x.value, ast.Name) else None
                                for x in bl) if b in classes and b != q]

    mro_memo = {}

    def mro(c, stack=()):
        """C3 linearisation over project bases; an inconsistent hierarchy falls back to depth-first order"""
        if c in mro_memo: return mro_memo[c]
        if c in stack: return [c]
        seqs = [list(mro(b, stack + (c,))) for b in bases.get(c, [])] + [list(bases.get(c, []))]
        res, seqs = [c], [s for s in seqs if s]
        while seqs:
            h = next((s[0] for s in seqs if not any(s[0] in t[1:] for t in seqs)), None)
            if h is None:
                res += [x for s in seqs for x in s if x not in res]; break
            res.append(h); seqs = [t for t in ([x for x in s if x != h] for s in seqs) if t]
        res = list(dict.fromkeys(res))
        if not stack: mro_memo[c] = res
        return res

    def method_of(cls, name):
        for k in mro(cls):
            if name in classes.get(k, {}): return classes[k][name]
        return None

    def ann_class(m, ann, imp):
        """annotation node -> project class qualname: X, mod.X, 'X', X | None, Optional[X], Annotated[X, ...], Repo[User] -> Repo"""
        if ann is None: return None
        if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
            try: ann = ast.parse(ann.value, mode="eval").body
            except (SyntaxError, ValueError): return None
        is_none = lambda x: isinstance(x, ast.Constant) and x.value is None
        if isinstance(ann, ast.BinOp) and isinstance(ann.op, ast.BitOr):
            sides = [x for x in (ann.left, ann.right) if not is_none(x)]
            return ann_class(m, sides[0], imp) if len(sides) == 1 else None  # A | B: ambiguous
        if isinstance(ann, ast.Subscript):
            head = ann.value.attr if isinstance(ann.value, ast.Attribute) else ann.value.id if isinstance(ann.value, ast.Name) else None
            sl = ann.slice
            if head in WRAPPERS:
                return ann_class(m, sl.elts[0] if isinstance(sl, ast.Tuple) and sl.elts else sl, imp)
            if head == "Union":
                el = [x for x in (sl.elts if isinstance(sl, ast.Tuple) else [sl]) if not is_none(x)]
                return ann_class(m, el[0], imp) if len(el) == 1 else None
            if head == "Literal": return None
            return ann_class(m, ann.value, imp)  # the container: List[User] -> list (not a project class), Repo[User] -> Repo
        if isinstance(ann, ast.Name):
            q = resolve_name(m, ann.id, imp); return q if q in classes else None
        if isinstance(ann, ast.Attribute) and isinstance(ann.value, ast.Name):
            q = follow(f"{imp.get(ann.value.id, '')}.{ann.attr}"); return q if q in classes else None
        return None

    def class_call(m, value, imp):
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
            c = resolve_name(m, value.func.id, imp)
            return c if c in classes else None
        return None

    # self attribute types per class: annotations (class level or self.x: T) win; else one assigned type, ambiguous ones dropped
    self_types = collections.defaultdict(dict)
    for p, t in trees.items():
        m = mods[p]; imp = imp_of[m]
        for n in _module_stmts(t.body):
            if not isinstance(n, ast.ClassDef): continue
            cq = f"{m}.{n.name}"; fixed, assigned = {}, collections.defaultdict(set)
            for b in n.body:
                if isinstance(b, ast.AnnAssign) and isinstance(b.target, ast.Name):
                    c = ann_class(m, b.annotation, imp)
                    if c: fixed.setdefault(b.target.id, c)
                if isinstance(b, FUNCS):
                    a = b.args; fi = {**imp, **import_table(m, [x for x in _own_nodes(b) if isinstance(x, (ast.Import, ast.ImportFrom))])[0]}
                    pt = {x.arg: ann_class(m, x.annotation, fi) for x in a.args + a.kwonlyargs + a.posonlyargs}
                    for s in ast.walk(b):
                        if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Attribute) and isinstance(s.target.value, ast.Name) and s.target.value.id == "self":
                            c = ann_class(m, s.annotation, fi)
                            if c: fixed.setdefault(s.target.attr, c)
                        if isinstance(s, ast.Assign):
                            c = pt.get(s.value.id) if isinstance(s.value, ast.Name) else class_call(m, s.value, fi)
                            for tg in s.targets:
                                if isinstance(tg, ast.Attribute) and isinstance(tg.value, ast.Name) and tg.value.id == "self":
                                    assigned[tg.attr].add(c)
            for k, v in assigned.items():
                if k not in fixed and len(v) == 1 and None not in v: self_types[cq][k] = v.pop()
            self_types[cq].update(fixed)

    # pass 2: edges
    edges = set(); stats = collections.Counter(); unres = collections.Counter(); unres_ex = collections.defaultdict(list)
    for p, t in trees.items():
        m = mods[p]
        runtime = set()
        for rel_, table in (("imports", imp_all[m][0]), ("imports_typing", imp_all[m][1])):
            for v in table.values():
                h = v if defs.get(v, {}).get("kind") == "module" else v.rpartition(".")[0]
                if defs.get(h, {}).get("kind") == "module" and h != m and h not in runtime:
                    edges.add((m, rel_, h))
                    if rel_ == "imports": runtime.add(h)

        def target(f, cls, local, scope):
            bound, imp, ext = scope
            if isinstance(f, ast.Name):
                if local.get(f.id):  # calling an instance
                    q = method_of(local[f.id], "__call__"); return (q, "typed") if q else (None, "typed_miss")
                if f.id in bound: return None, "local_callable"
                q = resolve_name(m, f.id, imp)
                return (q, "name") if q else (None, "external" if f.id in ext else "name_unknown")
            if not isinstance(f, ast.Attribute): return None, "other"
            v = f.value
            if isinstance(v, ast.Name):
                if v.id in ("self", "cls") and cls:
                    q = method_of(cls, f.attr)
                    return (q, "self") if q else (None, "self_dynamic")
                if local.get(v.id):
                    q = method_of(local[v.id], f.attr)
                    return (q, "typed") if q else (None, "typed_miss")
                if v.id in bound: return None, "untyped_param_or_local"
                if v.id in imp:
                    base = follow(imp[v.id]) or imp[v.id]
                    q = follow(f"{base}.{f.attr}") if base not in classes else method_of(base, f.attr)
                    return (q, "module_attr") if q else (None, "module_attr_unknown")
                if v.id in ext: return None, "external"
                return None, "untyped_param_or_local"
            root = v
            while isinstance(root, ast.Attribute): root = root.value
            if isinstance(root, ast.Name) and root.id in ext and root.id not in bound and root.id not in imp: return None, "external"
            if isinstance(v, ast.Attribute) and isinstance(v.value, ast.Name) and v.value.id == "self" and cls:
                c = self_types[cls].get(v.attr)
                if c:
                    q = method_of(c, f.attr)
                    return (q, "typed") if q else (None, "typed_miss")
                return None, "untyped_self_attr"
            if isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id == "super": return None, "super"
            return None, "expr_obj"

        module_scope = (frozenset(), imp_of[m], ext_of[m])

        def visit(node, qual, owner, cls, local, scope):
            for ch in ast.iter_child_nodes(node):
                local = handle(ch, qual, owner, cls, local, scope)

        def handle(ch, qual, owner, cls, local, scope):
            """qual: lexical qualified name of the enclosing scope; owner: nearest definition node (edges go from it)"""
            if isinstance(ch, ast.ClassDef):
                for d in ch.decorator_list + ch.bases + [k.value for k in ch.keywords]: handle(d, qual, owner, cls, local, scope)
                q = f"{m}.{ch.name}"
                if qual == m and q in classes and bases_raw[q][1] is ch.bases:  # the module-level class node
                    edges.add((m, "defines", q))
                    for b in bases.get(q, []): edges.add((q, "inherits", b))
                    for b in ch.body: handle(b, q, q, q, {}, module_scope)
                else:  # nested or conditional redefinition: attributed to the enclosing definition
                    for b in ch.body: handle(b, f"{qual}.{ch.name}", owner, None, {}, scope)
                return local
            if isinstance(ch, FUNCS):
                a = ch.args
                for d in ch.decorator_list + a.defaults + [x for x in a.kw_defaults if x]: handle(d, qual, owner, cls, local, scope)
                q = f"{qual}.{ch.name}"
                if q in defs and defs[q]["file"] == rel(p):  # @overload stubs, property setters: one node per name
                    edges.add((owner, "defines", q)); own = q
                else:
                    own = owner
                fimp, fext = import_table(m, [n for n in _own_nodes(ch) if isinstance(n, (ast.Import, ast.ImportFrom))])
                inner = (scope[0] | _bound(ch), {**scope[1], **fimp}, scope[2] | fext)
                loc = {x.arg: ann_class(m, x.annotation, inner[1]) for x in a.args + a.kwonlyargs + a.posonlyargs}
                for b in ch.body: loc = handle(b, q, own, cls, loc, inner)
                return local
            if isinstance(ch, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):  # own scope: its names shadow
                if isinstance(ch, ast.Lambda):
                    a = ch.args; names = {x.arg for x in a.args + a.kwonlyargs + a.posonlyargs} | {x.arg for x in (a.vararg, a.kwarg) if x}
                else:
                    names = {n.id for g in ch.generators for n in ast.walk(g.target) if isinstance(n, ast.Name)}
                visit(ch, qual, owner, cls, {k: v for k, v in local.items() if k not in names}, (scope[0] | names, scope[1], scope[2]))
                return local
            if isinstance(ch, ast.If):  # branches see their own types; after the if, a name keeps a type only if both agree
                local = handle(ch.test, qual, owner, cls, local, scope)
                t = ch.test
                narrow = {}
                if isinstance(t, ast.Call) and isinstance(t.func, ast.Name) and t.func.id == "isinstance" and len(t.args) == 2 \
                        and isinstance(t.args[0], ast.Name) and isinstance(t.args[1], (ast.Name, ast.Attribute)):
                    c = ann_class(m, t.args[1], scope[1])
                    if c: narrow[t.args[0].id] = c
                lb = {**local, **narrow}
                for b in ch.body: lb = handle(b, qual, owner, cls, lb, scope)
                lo = local
                for b in ch.orelse: lo = handle(b, qual, owner, cls, lo, scope)
                return {k: lb.get(k) if lb.get(k) == lo.get(k) else None for k in set(lb) | set(lo)}
            if isinstance(ch, (ast.For, ast.AsyncFor)):  # a loop variable loses any earlier type
                local = {**local, **{n.id: None for n in ast.walk(ch.target) if isinstance(n, ast.Name)}}
            if isinstance(ch, ast.AnnAssign) and isinstance(ch.target, ast.Name):
                local = {**local, ch.target.id: ann_class(m, ch.annotation, scope[1])}
            if isinstance(ch, ast.Assign):
                names = [tg.id for tg in ch.targets if isinstance(tg, ast.Name)]
                if names:  # x = A() or x = f() with `-> A` types x; any other value clears a stale type
                    c = class_call(m, ch.value, scope[1])
                    if c is None and isinstance(ch.value, ast.Call):
                        fq, _ = target(ch.value.func, cls, local, scope)
                        if fq in rets and rets[fq][1] is not None:
                            dm = rets[fq][0]; c = ann_class(dm, rets[fq][1], imp_of[dm])
                    local = {**local, **{n: c for n in names}}
            if isinstance(ch, ast.Call):
                f = ch.func
                last = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else None
                if isinstance(f, ast.Name) and f.id == "getattr": stats["getattr"] += 1
                alias = isinstance(f, ast.Name) and f.id in scope[1] and f.id not in scope[0] and scope[1][f.id].rsplit(".", 1)[-1] in by_name
                if last and (last in by_name or alias):  # aliased imports of project definitions count too
                    q, pat = target(f, cls, local, scope)
                    if pat == "external": stats["external"] += 1
                    else:
                        stats["named_like_project"] += 1
                        if q:
                            stats["resolved"] += 1; stats[f"by_{pat}"] += 1; edges.add((owner, "calls", q))
                        else:
                            unres[pat] += 1
                            if last in BUILTIN_ATTRS and pat in ("untyped_param_or_local", "expr_obj", "untyped_self_attr"): stats["builtin_like"] += 1
                            if len(unres_ex[pat]) < 8: unres_ex[pat].append(f"{rel(p)}:{ch.lineno} {ast.unparse(f)[:70]}")
            visit(ch, qual, owner, cls, local, scope)
            return local

        try:
            visit(t, m, m, None, {}, module_scope)
        except RecursionError as e:  # pathologically deep expression: this file's edges are partial, reported
            failed.append({"file": rel(p), "line": None, "error": f"RecursionError in graph walk (edges partial): {e}"[:200]})

    edges = sorted(e for e in edges if e[0] in defs and e[2] in defs)
    rep = {"files_total": len(files), "files_parsed": len(trees), "files_failed": failed,
           "parser_python": "%d.%d" % sys.version_info[:2], "files": len(trees), "defs": dict(collections.Counter(d["kind"] for d in defs.values())),
           "edges": dict(collections.Counter(e[1] for e in edges)),
           "calls_named_like_project": stats["named_like_project"], "external_name_collisions": stats["external"],
           "resolved": stats["resolved"], "resolved_share": round(stats["resolved"] / max(stats["named_like_project"], 1), 3),
           "resolved_by": {k[3:]: v for k, v in stats.items() if k.startswith("by_")},
           "unresolved_by_pattern": dict(unres.most_common()), "unresolved_examples": unres_ex,
           "unresolved_builtin_like": stats["builtin_like"],  # .get / .append / .format on objects of unknown type: most are str/dict/list
           "resolved_share_excl_builtin_like": round(stats["resolved"] / max(stats["named_like_project"] - stats["builtin_like"], 1), 3),
           "getattr_calls": stats["getattr"], "name_collisions": collisions}
    return {"defs": defs, "edges": edges, "report": rep}


if __name__ == "__main__":
    root, pkg, out = sys.argv[1:4]
    g = build(root, pkg)
    print(json.dumps(g["report"], ensure_ascii=False, indent=1))
    with open(out, "w", encoding="utf-8") as fh: json.dump(g, fh, ensure_ascii=False)
