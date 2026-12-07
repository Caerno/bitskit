# Changelog

## 0.9.0 — 2026-12-07

Agent memory as a server: a store for records and one for facts, tools with rights over them, MCP.

- `facts.Facts`: facts with a time window (subject - predicate - object, valid from/to) on SQLite; `query(as_of=)`,
  `invalidate`, `timeline`, `stats`. All SQL is in `SQLiteFacts`; `Facts(store=)` takes another.
- `search.Memory`: `records(where=, limit=)` (newest first, no query), `count(by=, where=)`, `similar(text)` (the
  closest records, and which of them are copies of the text). The schema and the ranking are unchanged.
- `search.Memory(store=)`: all of its SQL moved to `search.sqlite_store.SQLiteStore` (same schema, same answers);
  `examples/postgres_store.py` shows Memory and Facts on PostgreSQL.
- `llm.MemoryTools(rights=)` over a store: scope/kind filters and `limit`, recent records, overview, duplicate check,
  supersedes, statuses, deletion; `max_chars=`. Without `rights=` nothing changes. `llm.FactTools`.
- `mcp_server`: memory, facts and BPMN processes as an MCP server on stdio, with rights, a registry of scopes and kinds
  and a queue folder it takes records from; one server per store (where there is flock). New extra `[mcp]` (Python >= 3.10).

## 0.8.3 — 2026-11-29

The risks from the review of 0.5–0.8 (each fix with a test that failed before, where it is a behaviour):
- Package: `from bitskitten import *`, `dir()` and `help(bitskitten)` work with any set of extras (names whose extra is
  missing are left out); `import bitskitten.classes` / `.output` / `.text` without the extra names it, as the package
  names do. `SuiteResult(report=df)` works again (0.4.0 signature) and `.report` is built once.
- `nollm.as_delegate` closes a step only with a real answer — a reference card, a catalog or a finished form (also one a
  policy started); not a partial answer, small talk, reflective listening. The form id goes to the run data as
  `nollm_form`, so a process's own `form` is not overwritten.
- `nollm.Cards`: "don't know" where the bot asks which card is meant; answers rendered as the bot says them (first
  variant, persona templates) instead of raw lists and `{g:…}`.
- `nollm.Gateway`: one `bot_turn` line per reply (it wrote two when the LLM failed) and `session=`.
- `nollm.handler` reads the old `NOLLMBOT_CONF` with a DeprecationWarning instead of silently ignoring it; a relative
  `switch_file` of a packaged example config is looked for in the current directory, not in site-packages.
- The drop-in zip holds a `bitskitten/` folder with LICENSE and NOTICE (`download/build_zip.sh`); its modules still work
  alone with that folder on `sys.path`. README: offline install needs `--no-build-isolation`; the "clone in a folder named
  bitskitten" note was wrong (the tests import the installed package). BPMN examples: `exporter="bitskitten examples"`.
- CI: a failed model download fails the job (it used to skip the search tests silently); `tests/test_qa.py` runs without
  pandas; new jobs install each extra alone and run the drop-in zip without pip; the `"v": 1` state and log format is tested.

## 0.8.2 — 2026-11-29

More fixes from the review of 0.5–0.8, each with a test that failed before:
- `metrics.confusion` / `harmonic_score` refuse what sklearn refuses again (0.5.0 dropped sklearn and its checks): one-hot
  or 2-D input, probabilities as predictions, NaN or None, empty input, numbers against strings, `labels` none of which
  is in `y_true`. On valid input the matrix equals sklearn's (3 000 random cases).
- Flat drop-in (`metrics.py`, `bandit.py`, `_deps.py` side by side, `import metrics`): `harmonic_scorer` and
  `ThompsonScheduler.report()` work again.
- `qa.simulate` keeps `state`, `slots` and `signals` of any step object with `text` — a `nollm.Session` turn was turned
  into the string `"Step(text=...)"`.
- `nollm.Cards.add`: plain text is the card's question as well as its answer, so a record saved by an LLM through
  `MemoryTools` is found by its own words; `add` returns the ids.
- `nollm.as_delegate`: the step summary is the bot's answer without the emergency banner or a greeting (new
  `Step.body`); the outcome is matched case-insensitively, and a step with boundary events (timer, error) takes its one
  normal outcome.
- A bot with `llm.mode: none` no longer marks its turns `llm_down`.
- `llm.report`: "emergency policy applied" counts the turns a policy answered (`_policy`, `emergency:<fn>`,
  `closed:<fn>`), not the banner; non-string signals do not crash it; searches whose engine does not count tokens
  (`nollm.Cards`) are left out of the token sum instead of counting as 0.

## 0.8.1 — 2026-11-29

Fixes from the review of 0.5–0.8, `search.Memory` first (each with a test that failed before):
- `forget(where=)` / `search(where=)` with a meta key a record lacks matched every record (`{"typo": None}` wiped the
  store); now a missing key never matches. `forget("ab")` deleted records `a` and `b`: one id may be a string.
- `add`: exact-duplicate check agreed with what is written (a duplicate of a record the batch replaces or supersedes,
  of an archived one, or under a replaced id); `supersedes` works in any batch order and must exist; a record cannot
  supersede itself; the same id twice in a batch — the last wins; replacing a record keeps its status and
  `superseded_by` unless the new one sets a status; ids are strings everywhere (`0`, `1`).
- Thread safety: every read takes the lock; a failed COMMIT rolls back and leaves the store usable.
- The model profile also holds the dimension, `dense_text` and the chunker version; `rebuild=True` writes vectors and
  profile in one transaction. A foreign SQLite file or a newer schema is refused before anything is created; a failed
  open closes the file.
- Keys: NFC-normalised, `_` is a word character. Search log lines carry `tokens_returned`; a log line the store cannot
  write (file locked by another process) is a warning, not a failed search. A second `Memory` on the same file no longer
  crashes `search`.
- `MemoryTools` "remember" over `Memory`: answers with the id the store kept, and does not overwrite a known record
  (status, kind, keys).

## 0.8.0 — 2026-11-29

- `search.Memory`: a knowledge store on one SQLite file over the ranking of `Index` — record fields `kind`, `scope`,
  `status`, `supersedes` / `superseded_by`, `keys`, `source`, `author`, `happened_at`, `recorded_at`, `meta`; exact keys
  first; `where=` and `status=` filter before ranking; exact duplicates return the existing id; vectors stored with the
  model id, so reopening does not re-encode and another model needs `rebuild=True`; `forget` with `secure_delete`; the
  store keeps its own usage log and forgets lines that showed a forgotten record. Same search interface: `MemoryTools(mem)`.
- `Index.search(..., allow=)`: only these ids take part — normalisation, top and "don't know" are computed over them.
  `Index.encode` / `Index.insert`: `add` in two steps, so a store keeps the encoded form. With `allow=None` the ranking is
  byte-for-byte the old one.
- `nollm.Cards.search` checks `page` like `Index` (an int 1..2).

**Fixed.** `nollm.as_delegate` closed a BPMN step with the canned text of an emergency policy (`_policy`,
`emergency:<function>`, e.g. "can't answer now" while the LLM is down); such a step now goes on to the next executor.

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
