"""Package risks from the review of 0.5-0.8 (stuff/Projects/bitskit/11, section 2). Run in both CI jobs: with every extra
and numpy only. Each test failed before its fix in the job where it is not skipped."""
import importlib.util, pydoc
import pytest
import bitskitten

HAVE_PANDAS = importlib.util.find_spec("pandas") is not None


def test_star_import_hasattr_and_help_work_with_any_extras():
    ns = {}
    exec("from bitskitten import *", ns)
    assert "ThompsonScheduler" in ns and "MemoryTools" in ns
    assert ("NanFixer" in dir(bitskitten)) == HAVE_PANDAS and not hasattr(bitskitten, "nope")
    assert "bitskitten" in pydoc.render_doc(bitskitten)


@pytest.mark.skipif(HAVE_PANDAS, reason="needs an environment without pandas")
def test_direct_submodule_import_names_the_extra():
    for mod, extra in (("classes", "ml"), ("output", "eda"), ("text", "eda")):
        with pytest.raises(ImportError, match=rf"bitskitten\[{extra}\]"):
            importlib.import_module(f"bitskitten.{mod}")
    with pytest.raises(ImportError, match=r"bitskitten\[ml\]"):
        bitskitten.NanFixer


def test_suite_result_report_as_before_and_built_once():
    from bitskitten.qa import SuiteResult
    r = SuiteResult([{"scenario": "a", "mean": 0.5}], [], None, 3)
    assert r.rows[0]["scenario"] == "a" and r.spent == 3
    if not HAVE_PANDAS: return
    import pandas as pd
    assert r.report is r.report
    df = pd.DataFrame([{"scenario": "b", "mean": 1.0}])
    old = SuiteResult(report=df, outcomes=[], failures=None, spent=1)
    assert old.report is df and old.rows == [{"scenario": "b", "mean": 1.0}]
    assert SuiteResult(df, [], None, 1).rows == old.rows


def test_state_and_log_lines_carry_format_v1():
    import os
    from bitskitten.process import load, Run, examples_dir
    from bitskitten.process.bpmn import ProcessError
    from bitskitten._sink import emit
    defs = load(os.path.join(examples_dir(), "answer-from-memory.bpmn"))
    st = Run(defs).state()
    assert st["v"] == 1
    old = dict(st); old.pop("v")
    assert Run.from_state(defs, old).state()["v"] == 1            # saved before versioning = v1
    with pytest.raises(ProcessError, match="v2"):
        Run.from_state(defs, dict(st, v=2))
    lines = []; emit(lines.append, {"type": "search"})
    assert lines[0]["v"] == 1 and lines[0]["type"] == "search"
