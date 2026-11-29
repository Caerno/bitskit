"""The light parts load without pandas, scikit-learn and matplotlib; a heavy part names its extra."""
import subprocess, sys, textwrap

BLOCK = textwrap.dedent('''
    import sys, importlib.abc
    HEAVY = {"pandas", "sklearn", "matplotlib", "seaborn", "jinja2", "scipy", "onnxruntime", "tokenizers", "yaml", "Stemmer"}
    class Block(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name.split(".")[0] in HEAVY:
                raise ModuleNotFoundError(f"No module named {name!r} (blocked)", name=name)
    sys.meta_path.insert(0, Block())
''')


def run(code):
    r = subprocess.run([sys.executable, "-c", BLOCK + textwrap.dedent(code)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_light_parts_without_heavy_dependencies():
    out = run('''
        import bitskitten
        from bitskitten import ThompsonScheduler, harmonic_score, number
        from bitskitten.qa import Scenario, Suite, check_run, item_agreement_rows
        s = ThompsonScheduler(["a", "b"], seed=0)
        s.update("a", True)
        assert s.rows()[0]["scenario"] in ("a", "b")
        assert harmonic_score([0, 1, 1], [0, 1, 1]) == 1.0
        from bitskitten.llm import MemoryTools, run_anthropic, run_openai
        from bitskitten.process import load, Run, run_process, examples_dir
        from bitskitten.search import Index, Memory, chunk, fetch_model
        from bitskitten.codegraph import build
        from bitskitten.nollm import Bot, Cards, as_delegate
        assert Cards([{"id": "r", "q": "Возврат товара", "a": "14 дней"}]).search("как вернуть товар")["results"][0]["id"] == "r"
        import os
        run = Run(load(os.path.join(examples_dir(), "answer-from-memory.bpmn")))
        assert run.status == "running" and run.active()
        print(sorted(m for m in sys.modules if m.split(".")[0] in ("pandas", "sklearn", "matplotlib", "onnxruntime", "tokenizers", "yaml", "Stemmer")))
    ''')
    assert out.strip() == "[]"


def test_heavy_part_names_its_extra():
    out = run('''
        for name, extra in (("NanFixer", "ml"), ("informer", "eda"), ("harmonic_scorer", "ml")):
            try:
                import bitskitten
                getattr(bitskitten, name)
            except ImportError as e:
                assert f"bitskitten[{extra}]" in str(e), str(e)
                print("ok", name)
            else:
                raise SystemExit(f"{name} imported with its dependency blocked")
        try:
            from bitskitten.search.encoder import Encoder
            Encoder("no-such-dir")
        except ImportError as e:
            assert "bitskitten[search]" in str(e), str(e); print("ok encoder")
        try:
            from bitskitten.nollm import Bot, examples_dir
            Bot.from_yaml(examples_dir() + "/support.yaml")
        except ImportError as e:
            assert "bitskitten[nollm]" in str(e), str(e); print("ok nollm")
        try:
            from bitskitten import ThompsonScheduler
            ThompsonScheduler(["a"]).report()
        except ImportError as e:
            assert "pandas" in str(e); print("ok report")
    ''')
    assert out.split() == ["ok", "NanFixer", "ok", "informer", "ok", "harmonic_scorer", "ok", "encoder", "ok", "nollm", "ok", "report"]
