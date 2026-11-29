"""Chunker and code graph — no model needed."""
from bitskitten.search import chunk
from bitskitten.codegraph import build

ntok = lambda s: len(s.split())


def test_short_record_is_one_chunk():
    assert chunk("заголовок\nкороткий текст", ntok) == ["заголовок\nкороткий текст"]


def test_long_record_keeps_text_and_title():
    text = "Заголовок\n\n" + "\n\n".join(f"абзац {i} " + "слово " * 40 for i in range(20))
    cs = chunk(text, ntok, limit=60)
    assert len(cs) > 1 and all(c.startswith("Заголовок") for c in cs)
    assert all(f"абзац {i}" in "\n".join(cs) for i in range(20))


def test_table_rows_get_header():
    text = "Цены\n\n| услуга | цена |\n|---|---|\n" + "\n".join(f"| у{i} | {i}00 |" for i in range(80))
    assert any("услуга: у5" in c for c in chunk(text, ntok, limit=40))


def test_codegraph(tmp_path):
    p = tmp_path / "pk"; p.mkdir()
    (p / "__init__.py").write_text("from .a import f\n")
    (p / "a.py").write_text("def f():\n    return 1\n\nclass A:\n    def m(self):\n        return f()\n    def n(self):\n        return self.m()\n")
    (p / "b.py").write_text("from pk import f\nimport subprocess\n\ndef g():\n    subprocess.run([])\n    return f()\n")
    g = build(str(tmp_path), "pk"); e = {tuple(x) for x in g["edges"]}
    assert ("pk.b.g", "calls", "pk.a.f") in e          # through the re-export in __init__
    assert ("pk.a.A.n", "calls", "pk.a.A.m") in e      # self.
    assert ("pk.a.A.m", "calls", "pk.a.f") in e
    assert g["report"]["resolved_share"] == 1.0


def test_codegraph_reports_unparsed(tmp_path):
    p = tmp_path / "pk"; p.mkdir()
    (p / "__init__.py").write_text("")
    (p / "ok.py").write_text("def f():\n    return 1\n")
    (p / "bad.py").write_text("def g(:\n")
    r = build(str(tmp_path), "pk")["report"]
    assert r["files_total"] == 3 and r["files_parsed"] == 2 and [x["file"] for x in r["files_failed"]] == ["pk/bad.py"]


def _pkg(tmp_path, files):
    p = tmp_path / "pk"; p.mkdir()
    for name, src in {"__init__.py": "", **files}.items():
        (p / name).write_text(src)
    g = build(str(tmp_path), "pk")
    return {tuple(x) for x in g["edges"]}, g


def test_codegraph_review_cases(tmp_path):
    e, g = _pkg(tmp_path, {
        "__init__.py": "from .search import search\n",
        "search.py": "def search(q):\n    return q\n",
        "a.py": "def run():\n    pass\n",
        "b.py": "def run():\n    pass\n",
        "user.py": ("from pk import search\nfrom pk.a import run\n\n"
                    "def f():\n    search('x')\n    run()\n\n"
                    "def g():\n    from pk.b import run\n    run()\n\n"
                    "def h(run):\n    run()\n"),
        "cls.py": ("class Base:\n    def m(self):\n        pass\n    def helper(self):\n        pass\n\n"
                   "class Left(Base):\n    pass\n\nclass Right(Base):\n    def m(self):\n        pass\n\n"
                   "class D(Left, Right):\n    def go(self):\n        self.m()\n\n"
                   "class Outer:\n    def run(self):\n        pass\n    def helper(self):\n        pass\n    class Inner:\n        def run(self):\n            self.helper()\n\n"
                   "class Repo:\n    def save(self):\n        pass\n\n"
                   "def use(r: 'Repo[Base]', items: 'list[Base]'):\n    r.save()\n\n"
                   "try:\n    import ujson\nexcept ImportError:\n    class Fallback:\n        def m(self):\n            pass\n"),
        "deep.py": "def x():\n    return 1\n\ndef y():\n    return " + " + ".join(["x()"] * 1500) + "\n",
    })
    assert ("pk.user.f", "calls", "pk.search.search") in e            # re-exported function beats the same-named submodule
    assert ("pk.user.f", "calls", "pk.a.run") in e and ("pk.user.f", "calls", "pk.b.run") not in e  # local import stays local
    assert ("pk.user.g", "calls", "pk.b.run") in e
    assert not any(s == "pk.user.h" for s, r, _ in e if r == "calls")  # parameter shadows the import
    assert ("pk.cls.D.go", "calls", "pk.cls.Right.m") in e            # C3 order, not depth-first
    assert ("pk.cls.Outer.run", "calls", "pk.cls.Outer.helper") not in e  # nested class code is not Outer.run's
    assert ("pk.cls.use", "calls", "pk.cls.Repo.save") in e           # container type, not its argument
    assert "pk.cls.Fallback" in g["defs"] and all(d in g["defs"] for s, _, d in e)  # conditional class is a node, no dangling edges
    assert g["report"]["files_parsed"] == g["report"]["files_total"]  # deep file: reported, graph of the rest kept
    assert any("deep" in f["file"] for f in g["report"]["files_failed"]) or ("pk.deep.y", "calls", "pk.deep.x") in e


def test_bm25_incremental_equals_fresh():
    import numpy as np
    from bitskitten.search.bm25 import BM25, tokens
    docs = [tokens(f"запись {i} про деплой и базы {'релиз' if i % 3 else 'откат'} номер {i % 7}") for i in range(40)]
    inc = BM25(docs[:10]); inc.add(docs[10:30]); inc.scores(tokens("деплой релиз")); inc.add(docs[30:]); inc.remove({0, 5, 33})
    fresh = BM25([d for i, d in enumerate(docs) if i not in {0, 5, 33}])
    for q in ["деплой релиз", "откат номер 3", "нет такого", "запись 39"]:
        assert np.array_equal(inc.scores(tokens(q)), fresh.scores(tokens(q)))


def test_long_title_small_window_terminates():
    for head in ("a " * 80, "x" * 500):
        cs = chunk(head + "\n" + "w " * 300, ntok, limit=40)
        assert cs and max(ntok(c) for c in cs) <= 40


def test_codegraph_order_narrowing_typing(tmp_path):
    e, g = _pkg(tmp_path, {
        "core.py": "class Base:\n    def ping(self):\n        pass\n\nclass Other:\n    def ping(self):\n        pass\n",
        "m.py": ("from typing import TYPE_CHECKING\nfrom pk.core import Base, Other\nimport os\n"
                 "if TYPE_CHECKING:\n    from pk.t import T\n\n"
                 "class Base(Base):\n    def go(self):\n        pass\n\nclass Kid(Base):\n    pass\n\n"
                 "def f(x: 'Base | Other', flag):\n    if isinstance(x, Other):\n        x.ping()\n    y = Kid() if flag else None\n    os.path.join('a', 'b')\n\n"
                 "def join():\n    pass\n"),
        "t.py": "class T:\n    pass\n",
    })
    assert ("pk.m.Base", "inherits", "pk.core.Base") in e and ("pk.m.Kid", "inherits", "pk.m.Base") in e  # later def rebinds the name
    assert ("pk.m.f", "calls", "pk.core.Other.ping") in e                    # isinstance narrows the union
    assert ("pk.m", "imports_typing", "pk.t") in e and ("pk.m", "imports", "pk.t") not in e
    assert ("pk.m.f", "calls", "pk.m.join") not in e and g["report"]["external_name_collisions"] >= 1  # os.path.join is external
