# Changelog

## 0.7.0 — 2026-11-29

`bitskitten.nollm` (`[nollm]`: PyYAML, PyStemmer): a bot with no LLM at run time, from a project that was never published
(nollmbot) — skills (reference cards, catalog matching, forms, phrases, reflective listening), a judge by priority lanes,
an emergency policy for LLM functions while the LLM is down, `Gateway` with an LLM bot, a cloud-function handler, five
example configs. Works without PyStemmer (cruder stems).

Shared contracts with the LLM side:
- `Cards`: the bot's reference behind the search interface of `search.Index` (`search` / `get` / `add` / `remove`), so
  `llm.MemoryTools` works over it with no model; `records()` gives `{id, text, meta}`.
- `as_delegate(bot)`: the bot as the executor of BPMN steps in `process.run_process`; what it cannot close goes on to
  the LLM agent or another delegate.
- `Bot(log=...)` / `Session(..., session=...)`: a `bot_turn` usage-log line per turn; `llm.report` shows bot turns,
  their actions and turns with the LLM down.

## 0.6.0 — 2026-11-29

Parts for LLM agents, from a package that was never published (memkitten). All of them work on numpy alone except
the encoder.

- `bitskitten.search` (`[search]`: onnxruntime, tokenizers): `Index` — hybrid ONNX encoder + BM25 search over records,
  chunks of long records, paging, abstain, `add` / `get` / `remove`, JSONL usage log. `fetch_model()` downloads the default
  encoder (rubert-mini-retriever by sergeyzh, MIT, ONNX int8) at a pinned revision, sha256-checked. See NOTICE.
- `bitskitten.llm`: `MemoryTools` (memory_search / memory_get / memory_remember for the Anthropic Messages API and
  OpenAI-compatible APIs), `run_anthropic`, `run_openai` loops over your own `send`; `python -m bitskitten.llm.report`.
- `bitskitten.process`: an agent walking a BPMN 2.0 process; `load`, `Run`, `run_process`, `ProcessTools`, `Toolbox`;
  two example processes (`examples_dir()`). `Run.status`, `Run.history`, `Run.ended`, `Run.run_id`.
- `bitskitten.codegraph`: a Python package's definitions and imports / defines / inherits / calls edges via `ast`.
- Formats you store: `Run.state()` and every log line carry `"v": 1`; `Run.from_state` refuses another version
  (a state without `v` is read as v1).

## 0.5.0 — 2026-11-29

Heavy dependencies move to extras; each part loads them only when used.

**Install changes (breaking).** `pip install bitskitten` now brings numpy only.
- `bitskitten[ml]` — pandas, scikit-learn: `NanFixer`, `Digitalize`, `Encoder`, `FeatureTrans`, `SlowPolyLinearReg`, `harmonic_scorer`.
- `bitskitten[eda]` — pandas, matplotlib, seaborn, jinja2: `informer`, `imperfection`, `multicolumn`, plots, `text_imperfection`.
- `bitskitten[all]` — both.

Who installed bitskitten for the encoders or plots adds `[ml]` / `[eda]`; without it the import fails with the line to install.

**Lazy imports.** `import bitskitten` loads no pandas, scikit-learn or matplotlib; `from bitskitten import NanFixer` loads
scikit-learn at that moment. `bitskitten.qa` and `bitskitten.bandit` work with numpy alone (34 MB instead of 210 MB at import).

**Reports as lists of dicts (breaking).**
- `ThompsonScheduler.run()` returns `rows()` — a list of dicts, worst scenario first — instead of a DataFrame.
  `report()` still gives the DataFrame (needs pandas).
- `SuiteResult.rows` — the same for `Suite.run`; `SuiteResult.report` stays a DataFrame (needs pandas).
- `item_agreement_rows()` next to `item_agreement()`.

**Other.**
- `harmonic_score` counts the confusion matrix with numpy (`metrics.confusion`), no scikit-learn needed; checked against
  `sklearn.metrics.confusion_matrix` in tests.
- CI: a numpy-only job and a test that imports the light parts with pandas, scikit-learn and matplotlib blocked.

## 0.4.0 — 2026-10-25

`ThompsonScheduler` for flaky suites; `qa` subpackage: scenarios, judge-free checks, simulated users, checklist judge
with calibration, `Suite` runner. Drop-in zip includes them.

## 0.3.0 — 2026-10-24

`NanFixer` / `Digitalize` learn at fit and pass `check_estimator`; `harmonic_score` / `harmonic_scorer`; `text_imperfection`.
