# bitskitten

A small toolbox of things I kept re-typing: quick dataset reports, a few plots and
sklearn-compatible encoders for EDA notebooks; and for LLM agents and bots — memory search on CPU,
memory as tools, an agent walking a BPMN process, a bot with no LLM for the same jobs, and a regression
harness for both (scenario suites, checklist judge, Thompson-sampling scheduler).

Nothing here is a framework. Each helper is one function or one class you can read in a minute.

## Install

```bash
pip install bitskitten            # numpy only: bot regression harness, test scheduler, LLM tools, BPMN agent, metric
pip install 'bitskitten[ml]'      # + pandas, scikit-learn: encoders, NanFixer, harmonic_scorer
pip install 'bitskitten[eda]'     # + pandas, matplotlib, seaborn: reports and plots
pip install 'bitskitten[search]'  # + onnxruntime, tokenizers: memory search for agents
pip install 'bitskitten[nollm]'   # + PyYAML, PyStemmer: a bot with no LLM, configured by YAML
pip install 'bitskitten[mcp]'     # + the MCP SDK (Python >= 3.10) and search: memory, facts, processes as an MCP server
pip install 'bitskitten[all]'     # everything
```

Each part loads its dependencies only when you use it: `import bitskitten` costs numpy,
not pandas and scikit-learn. A name whose extra is missing fails with the line to install (an ImportError, also from
`hasattr`); `from bitskitten import *` and `dir()` take only the names the installed extras allow.

The latest commit: `pip install git+https://github.com/Caerno/bitskit.git`.
On Kaggle / Colab the same lines work in a cell (`!pip install ...`).
For a kernel with no internet, add
[the archive GitHub builds for every commit](https://github.com/Caerno/bitskit/archive/refs/heads/main.zip)
as a dataset and install it from disk:

```bash
pip install --no-deps --no-build-isolation /kaggle/input/<your-dataset>/bitskit-main.zip
```

(`--no-build-isolation` builds with the setuptools already installed, ≥ 77, instead of downloading one.) Without pip at all:
unpack [`download/bitskitten.zip`](download/bitskitten.zip) next to your notebook — it holds a `bitskitten/` folder,
so `import bitskitten` works from there; the modules inside also work alone (`import metrics` with that folder on `sys.path`).

Requires Python ≥ 3.9 and numpy; the rest comes with the extras above.

## Quick start

```python
import pandas as pd
from bitskitten import informer, informer_print, imperfection, text_imperfection, NanFixer, Digitalize

df = pd.concat([train, test])          # test rows have no target -> NaN

informer_print(informer(df, "Survived"))
#   Features:       12
#   Observations:   891/418
#   train dataset:  68.0%
#   classes:        0: 61.6%, 1: 38.4%

imperfection(df)                       # what is missing and how varied it is
```

`imperfection` returns a frame sorted by NA share — share of missing values, number of
unique values, dtype and the values themselves. By default it shows non-numeric columns
only; `numeric=True` adds the rest, `no_nan=True` keeps only columns that actually have gaps.
`informer` switches to `describe()` of the target when it has more than `max_classes` distinct
values (regression).

`text_imperfection(texts)` is the same look at a corpus: one row per defect — empty, too short,
control characters, not NFKC-normalized, URL, HTML tag, base64-like run, repeated character or
word, Cyrillic and Latin mixed inside a word, few letters, exact duplicate — with share, count
and a few offending examples. Rows with zero hits are hidden (`no_clean=False` shows them).

## Encoders

Both are `TransformerMixin` + `BaseEstimator` and pass `check_estimator`: statistics are
learned at `fit` and applied at `transform`, so the test set never leaks into its own filling,
a batch that lacks a category still comes out with the same columns, `get_feature_names_out`,
`set_output(transform="pandas")`, `check_is_fitted`, `clone` and grid search all work.
A frame in gives a frame out; an array in gives an array out (or a frame with `set_output`).

```python
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier

pipe = Pipeline([
    ("nan", NanFixer()),               # fill the gaps
    ("dig", Digitalize()),             # make everything numeric
    ("clf", RandomForestClassifier()),
])

grid = GridSearchCV(pipe, {
    "nan__lim":    [0.1, 0.225, 0.5],
    "nan__method": ["mean", "median"],
    "dig__mode":   ["raw", "cut", "qcut"],
    "dig__ncut":   [5, 10],
})
```

**`NanFixer(lim=0.225, method="mean", filler="U", random_state=None)`** — picks a filling
strategy per column at `fit` time, measures it on the fit data, applies it at `transform`:

| column | condition (on the fit data) | fill |
|---|---|---|
| numeric | NA share ≤ `lim` | `method` (`mean`/`median`) of the fit data |
| numeric | NA share > `lim` | draws from N(mean, std) of the fit data, clipped to its range |
| object | one value dominates (>25%) | that mode |
| object | otherwise | the `filler` string |

Columns of any other dtype pass through untouched. The plan is in `plan_` after `fit`.

**`Digitalize(alim=10, mode="raw", ncut=5)`** — turns a mixed frame into a numeric one:

| column | condition (on the fit data) | result |
|---|---|---|
| numeric | < 3 unique values | as is |
| any | < `alim` unique values | one-hot over the categories seen at fit: `col_value`; an unseen value → all zeros |
| numeric | `mode="cut"` / `"qcut"` | `col_cut5` / `col_qcut5`: `ncut` equal-spaced / equal-sized bins with edges from the fit data; out-of-range values go to the edge bins |
| numeric | `mode="raw"` | as is |
| non-numeric | ≥ `alim` unique values | `col_top5`: frequency rank from the fit data (most frequent → 1, the tail and unseen values → `ncut`) |

Output column names are `get_feature_names_out()`; up to 0.2 they were `pd.get_dummies`
prefixes (`col[:5]_value`) and depended on the batch.

**`FeatureTrans(series)`** is the shared kit both encoders are built from, and it is
iterable: it yields every transformation that makes sense for that column's dtype —
handy when you want to throw candidate features at a selector.

```python
candidates = pd.concat(list(FeatureTrans(df["Fare"])), axis=1)
# Fare_count, Fare_freqn, Fare_top5..., Fare_cut5..., Fare_qcut5..., Fare_sqrt, Fare_log2, Fare_pow2 ...
```

Its pieces are static methods you can also call directly: `count`, `freq`, `top`,
`cut`, `qcut`, `math`, `bilabel`, `fuzzy_mean`, `robust`, `fill`.

## Metric

```python
from bitskitten import harmonic_score, harmonic_scorer

harmonic_score(y_true, y_pred)                      # 1.0 perfect, 0.0 if any class is lost
cross_val_score(clf, X, y, scoring=harmonic_scorer)
GridSearchCV(pipe, grid, scoring=harmonic_scorer)
```

`harmonic_score` is the harmonic mean of every per-class precision and every per-class
recall — a class-agnostic generalization of F1 for when no class is "the positive one".
A class that is never predicted or never recovered pulls it to 0. `harmonic_from_confusion(conf)`
returns `(score, precision[], recall[])` from a ready confusion matrix.

## Test scheduler for flaky suites

```python
from bitskitten.bandit import ThompsonScheduler

sched = ThompsonScheduler(["happy_path", "reschedule", "angry_user"],
                          threshold=0.9, seed=0)
rows = sched.run(run_scenario, budget=80)     # run_scenario(name) -> bool
# one dict per scenario, worst first: runs, passes, mean, 95 % interval, pass^3, verdict
print(sched.report())                          # the same as a DataFrame, needs pandas
```

For suites where one run of a scenario is a coin flip (LLM bots, anything
stochastic). Each scenario carries a Beta posterior over its pass rate; the next
run goes to the scenario most likely to fail (Thompson sampling), scenarios whose
interval has cleared or missed the threshold are retired, and the loop stops when
nothing is left to learn or the budget is out. `pass_power(alpha, beta, k)` is the
tau-bench pass^k with the posterior integrated out; `width=` retires scenarios that
sit on the threshold once their interval is narrow enough; `min_runs=` (default 3)
stops a single failure from deciding a verdict.

## Regression testing for dialogue agents

```python
from bitskitten.qa import Suite, Judge, Checklist, ScriptedUser, TopicClassifier, BotStep, format_report

suite = Suite(scenarios,                                   # Scenario.from_dict(...) per YAML entry
              new_bot=lambda sc: MyBot(),                  # bot(text) -> str | BotStep(text, state, slots, signals)
              new_user=lambda sc, seed: ScriptedUser(classify, asks, facts=sc.facts, seed=seed),
              gates={"collecting_states": {"collecting_date"}},
              judge=Judge(model, Checklist.from_dicts(items)))   # model(prompt) -> str, any provider
result = suite.run(budget=80, threshold=0.9, max_runs=40)
print(result.rows)                      # per scenario: runs, mean, 95 % interval, pass^3, verdict
                                        # result.report: the same as a DataFrame, needs pandas
print(format_report(result.failures))   # failed runs grouped by what failed
```

For bots where one run is a coin flip. Per run, cheapest first: the outcome
against the scenario and trace invariants (stuck in a state, the same reply
verbatim, invalid slot value, a number not in the allowed set, a scripted user's
record of re-asks) need no model; the judge is called only on runs that pass
them. The next run goes where a failure is most likely (Thompson sampling);
decided scenarios retire, the loop stops when nothing is left to learn.

- **Users.** `ScriptedUser` reacts to what the bot said (markers you supply),
  hands out facts and records `repeated_ask` / `unexpected_ask` instead of
  quietly answering them. `MarkovUsers` varies wording from real utterances at
  zero model cost. `CallableUser` wraps any model.
- **Judge.** Repeated judging merges binary items by majority, not by mean.
  `item_agreement_rows(judged, human)` gives per-item kappa against your own labels
  (`item_agreement` — the same as a DataFrame)
  — check it before trusting an item; `pick_threshold` picks the score cut.
- **Cost of a verdict.** Proving "passes at least 90 %" at 95 % takes 35 clean
  runs in a row; that is the threshold's price, not the scheduler's. A scenario
  sitting right at the threshold cannot be decided cheaply — cap it with `max_runs`.
- `validate_scenarios(entries, Vocabulary(...))` checks a scenario file and flags
  absolute dates that will expire.

## Memory search for agents

```bash
pip install 'bitskitten[search]'     # onnxruntime, tokenizers; no torch, no GPU
```

```python
from bitskitten.search import Index, fetch_model
ix = Index([{"id": "1", "text": "Deploys run on Tuesday and Friday"}], model_dir=fetch_model(), log="usage.jsonl")
page1 = ix.search("when do we deploy")              # {"results", "abstain", "has_more", "page", "query_id", ...}
page2 = ix.search("when do we deploy", page=2, query_id=page1["query_id"])
ix.add([{"id": "2", "text": "...", "meta": {...}}]); ix.get("2"); ix.remove(["2"])
```

- **Hybrid ranking**: ONNX sentence encoder + BM25 (word forms and 5-character prefixes), each min-max normalised over its
  top-100, 0.4 / 0.6. `abstain` is set when the best match is too weak: the agent can say "not in memory".
- **Chunking** of long records by block form (prose, code fences, markdown tables as "Column: value" rows); a record is
  ranked whole, a long one is shown by its best chunk with the record title.
- **Paging**: one ranking of 10 per query; page 1 = places 1–5, page 2 = 6–10 without re-searching.
- **Usage log**: one JSON line per call (query, ids shown, tokens returned, ms), `"v": 1`.
- **Model**: `fetch_model()` downloads [rubert-mini-retriever](https://huggingface.co/caerno/rubert-mini-retriever-onnx-int8)
  (by sergeyzh, MIT; ONNX int8, 25 MB, Russian and English) once, at a pinned revision, each file checked by sha256;
  `$BITSKITTEN_CACHE` or `~/.cache/bitskitten`. Any directory with `tokenizer.json` and an ONNX file with inputs
  `ids`, `mask` works as `model_dir`.

## Memory store

`Index` lives in the process. `Memory` keeps records in one SQLite file, with the fields a memory needs, and ranks them
the same way (the same scores and order as `Index` on the same records):

```python
from bitskitten.search import Memory, fetch_model
mem = Memory("memory.db", model_dir=fetch_model())
[old] = mem.add([{"text": "Deploys run on Tuesday and Friday", "kind": "procedure", "scope": "ops", "keys": ["DEPLOY-1"]}])
mem.search("when do we deploy", where={"scope": "ops"})       # where=: record fields and top-level meta keys
mem.search("DEPLOY-1")                                         # an exact key comes first, above any score
mem.add([{"text": "Deploys run on Wednesday", "supersedes": old}])   # the old one leaves the search; get(old) shows its successor
mem.forget([old])                                              # gone for good
```

| Field | |
|---|---|
| `id` | yours or a uuid; the same id replaces the record and keeps its status unless the new one sets it (no history: keep one with `supersedes`) |
| `text` | what is searched and shown; not empty |
| `kind` | `event` · `state` · `decision` · `procedure` · `hypothesis` · `note` (default) — an open vocabulary |
| `scope` | project, team, client; `where={"scope": ...}` |
| `status` | `active` · `check` (for `state` that may be stale) · `superseded` · `archived`; search sees `active` and `check` unless `status=` says otherwise |
| `supersedes` / `superseded_by` | explicit replacement only, nothing is superseded automatically |
| `keys` | exact keys (`BUG-245`, a file path); matched case- and space-insensitively on word boundaries (letters, digits and `_` are word characters) |
| `source`, `author`, `happened_at` | where it came from, who wrote it, when it happened; `recorded_at` is set by the store |
| `meta` | anything else (JSON) |

- **Accepted** = committed: searchable at once, survives a restart; a failed check raises, nothing is half-written.
- **Exact duplicates**: the same text (case and spaces aside) in the same scope as an active record adds nothing — `add`
  returns the existing id and adds the new keys to it; within one batch the last record of an id wins. `add` does not look
  for near-duplicates; `similar(text)` does, when asked.
- **Without a query:** `records(where=, limit=)` gives the newest records, `count(by="scope", where=)` counts them.
- **Is it already there?** `similar(text)` gives the closest records and says of each whether it is a `copy`: the whole
  record is this text (case, spaces, ё, the style of quotes and dashes and the final full stop aside). `overlap` (words in
  common) and `similarity` (cosine) only rank: both stay high when one number or one decisive word changes, so nothing is
  refused or dropped on them.
- **Vectors** are stored with the model (sha256 of the ONNX file), its dimension, `dense_text` and the chunker version:
  reopening does not re-encode; a file built with another of these refuses to open until `rebuild=True`, which swaps
  vectors and settings in one transaction. A file that is not a store, or a newer schema, is refused untouched.
- **One writer process per file.** Threads may share a `Memory`; a second `Memory` on the same file does not see the
  first one's records in its ranking.
- **`forget`** deletes the record, its chunks, vectors and keys, links to it, and the store's own log lines that showed it;
  SQLite `secure_delete` overwrites the freed bytes. It cannot reach a log you write elsewhere (`log=`), backups or copies
  of the file; `log_query_text=False` keeps query text out of every log.
- **Another storage:** `Memory(store=)` takes an object with the methods of `search.sqlite_store.SQLiteStore`; ranking stays
  in Python. [examples/postgres_store.py](examples/postgres_store.py) does it for PostgreSQL (memory and facts, needs
  `psycopg`, not a dependency of bitskitten). There `forget` deletes rows only: PostgreSQL has no `secure_delete`, so the
  bytes stay until the space is reused, and in the WAL and backups.

## Facts with a time window

```python
from bitskitten.facts import Facts                    # standard library only
facts = Facts("facts.db")                             # a file of its own, next to the memory
facts.add("billing", "runs on", "postgres 14", valid_from="2025-01-10")
facts.invalidate("billing", "runs on", "postgres 14", ended="2026-03-01")
facts.add("billing", "runs on", "postgres 16", valid_from="2026-03-01")
facts.query("billing")                                # both, "current" says which one holds
facts.query("billing", as_of="2025-06-01")            # only what held then
facts.timeline("billing"); facts.stats()
```

A fact is subject - predicate - object with a window it was true in; nothing is deleted when it stops being true. Names
match without case, a space and `_` are the same. Dates are ISO strings compared as strings, so give full ones; both ends of a window count (on the day of a
change `as_of` sees both facts); "current" means that no end is recorded. All SQL is in `SQLiteFacts`: `Facts(store=)` takes another object with
the same methods.

## Memory as LLM tools

```python
from bitskitten.llm import MemoryTools, run_anthropic
import anthropic
client = anthropic.Anthropic()
send = lambda m, t: client.messages.create(model="claude-haiku-5-5", max_tokens=4000, messages=m, tools=t).to_dict()
answer, trace = run_anthropic(send, [{"role": "user", "content": "how do we deploy?"}], MemoryTools(ix, writable=True))
# OpenAI-compatible: send = lambda m, t: openai_client.chat.completions.create(model=..., messages=m, tools=t).model_dump()
#                    answer, trace = run_openai(send, messages, MemoryTools(ix))
```

`memory_search` / `memory_get` / `memory_remember` are defined once and rendered for the Anthropic Messages API and for
OpenAI-compatible chat completions. `call(name, args)` never raises into the loop. The loops take your own
`send(messages, tools)`: no SDK, keys or network code in `bitskitten.llm` (the only download in the package is `fetch_model`). One `MemoryTools` per conversation: a record
already shown there is not sent again. `MemoryTools.stats` counts calls, records shown and the provider's tokens; every
turn adds a `turn` line to the usage log:

```bash
python -m bitskitten.llm.report usage.jsonl --by session --price 0.10 0.50
```

Results are framed as data, not instructions. The frame is formatting of untrusted text, not a defence against prompt
injection.

Over a `Memory`, `rights=` gives the whole set: `MemoryTools(mem, rights=("read", "write", "delete"))` adds scope and kind
filters to search, `memory_recent`, `memory_overview`, `memory_check_duplicate` (read), `memory_set_status` and
supersedes (write), `memory_forget` (delete). `memory_remember` answers a copy as already known.
`FactTools(facts, rights=("read", "write"))` is the same for facts: `fact_query`, `fact_timeline`, `fact_stats`,
`fact_add`, `fact_invalidate`.

## MCP server

```bash
python -m bitskitten.mcp_server --db memory.db --facts facts.db --rights read,write,delete,process \
    --process processes/ --registry scopes.json --queue queue/ --duplicate-at 0.9
```

The tools above over stdio, plus `process_start` / `process_status` / `process_complete` for the BPMN files given
(run states are kept as JSON). One server process writes the store: a second one on the same `--db` refuses to start
(where the system has flock, so not on Windows; `<db>.lock` names the holder), so put one proxy for stdio servers in front of it when several clients share it. Hooks and scripts that must not wait for a model drop JSON files into `--queue`
(`{"args": {"wing", "room", "content", "added_by"}, "queued_at"}`; write under a dot name and rename); the server stores
them whatever `--rights` says, and what it cannot take moves to `queue/rejected/` byte for byte, the reason next to it. `--registry` (`{"kinds": [...], "scopes": {name: {"aliases", "kinds"}}}`)
makes a new record name a registered scope and kind. The queue stores what it is given and marks a record that is a copy,
or shares `--duplicate-at` of its words with one of its scope (shown as
`close to <id> (compare: a number or "not" may differ)`). `--abstain-below` depends on
the model: check it on your own records. The server has no authentication: it is for stdio and a loopback proxy.

## Agent on a BPMN process

```python
from bitskitten.process import load, Run, run_process, examples_dir
from bitskitten.llm import MemoryTools, run_anthropic
run = Run(load(f"{examples_dir()}/answer-from-memory.bpmn"), data={"question": "..."}, log="usage.jsonl")
human = lambda step, run: ("done", input(step["name"] + ": ")) if step["lane"] == "User" else None
tools = lambda step: [MemoryTools(ix)] if step["tools"] and "memory_search" in step["tools"] else []
run_process(send, run, run_anthropic, tools=tools, delegate=human)   # -> "completed"
run.status, run.history, run.ended       # "stuck" / "max_steps" leave it running: call run_process again
```

The code walks a BPMN 2.0 process (Camunda Modeler, bpmn.io); the model only picks each step's outcome.
- **Outcomes** of a step = branches of the exclusive gateway(s) after it (flow name, or the value of a
  `=var = "value"` condition) plus its boundary events. A chosen branch sets its variable, so later gateways on it
  route by themselves.
- **Brief**: `run.brief(step)` = general and step instructions, outcomes with where each leads, what was done, the
  route in short. Instructions: `documentation`, or extension property `instruction` = `file.md` / `file.md#Heading`.
  Extension property `tools` says which tools a step gets.
- **State** is plain JSON (`run.state()`, `Run.from_state`, `"v": 1`) for LangGraph or any other host.
  `delegate(step, run)` hands a step to a human or a service.
- **Scopes follow BPMN**: an error end leaves by an error boundary or error event subprocess, else goes up the call
  stack (uncaught: `failed`); terminate ends its own scope; a parallel join waits for every incoming flow (stuck:
  `deadlock`); call activities resolve across loaded files.
- **Supported profile**: all task types; exclusive and parallel gateways; start, end (incl. error and terminate),
  intermediate, boundary and link events; embedded and event subprocesses, call activities; conditions only of the form
  `=var = "value"`. Inclusive, complex and event-based gateways, multi-instance, compensation and transactions fail at
  load. Timers do not tick: they are outcomes the agent or host reports. Checked on 1,131 Camunda 8 schemas.

## A bot with no LLM

```bash
pip install 'bitskitten[nollm]'      # PyYAML for configs, PyStemmer for better stems (optional: a cruder stemmer without it)
```

```python
from bitskitten.nollm import Bot, Session, examples_dir
bot = Bot.from_yaml(f"{examples_dir()}/support.yaml")
step = bot.turn("как вернуть товар?", state=None)        # step.text, step.action, step.slots
step = bot.turn("хочу оставить заявку", step.memory, llm_up=False)   # the LLM is down: emergency policy
```

```bash
python -m bitskitten.nollm.chat support.yaml --down    # talk to it; /down /up drop and raise the LLM
```

The domain (support, sales, HR, info desk, a psychologist's front desk) is one YAML; five made-up examples ship in
`examples_dir()`. Skills propose a move, a judge picks one by priority lanes (critical > control > the answer to the
question in focus > normal > small > fallback), state is JSON kept by the caller.
- **Skills**: `faq` (cards "question → answer": BM25 on stems + character n-grams, answers on two signals, else asks
  which card or passes), `catalog` (conditions from the reply — values, "up to 80 thousand", "not …", "A or B" — the
  most informative question next, and what blocks a match when nothing fits), `form` (steps with typed slots, `when:`
  branches, skip, cancel), `phrases` (intents; a crisis phrase overrides everything), `reflect` (reflective listening).
- **LLM down**: by the caller (`llm_up=False`), by config, by a switch file next to it (for a packaged example config:
  in the current directory), or by a circuit breaker
  (N failures in a row → cooldown). `emergency:` says what each LLM function does then: serve, close, hand off, a text
  or a form. `Gateway(bot, llm_fn)` joins it with an LLM bot: the bot first, or the LLM first and the bot as a fallback;
  `gw(text, state, session=...)` logs one `bot_turn` per reply.
- **Entry point** for a cloud function or HTTP: `bitskitten.nollm.handler.handler`, config in `$BITSKITTEN_NOLLM_CONF`.

The same work as the LLM side, done another way — and wired to it:
- `Cards.from_skill(bot.skill["faq"])` puts the bot's reference behind the search interface of `bitskitten.search.Index`:
  `MemoryTools(cards)` gives an LLM agent the same knowledge with no ONNX model; `cards.records()` are `{id, text, meta}`
  records for `Index`.
- `run_process(..., delegate=as_delegate(bot))`: BPMN steps marked with extension property `executor = nollm` are done
  by the bot with no LLM call: an answer from a reference card or catalog, or a finished form (its slots go to the run
  data, the form id as `nollm_form`). The step summary is the answer without the banner or a greeting. What it cannot
  close — asks back, hands off, answers only part of the question, small talk, reflective listening, an emergency-policy
  text, no outcome — goes to the LLM agent.
- `Session(bot)` is a bot for `bitskitten.qa`: the same scenarios test the LLM agent and the bot.
- `Bot(conf, log="usage.jsonl")` writes a `bot_turn` line per turn; `python -m bitskitten.llm.report` counts them next to
  searches, LLM turns and process steps.

## Code graph

```bash
python -m bitskitten.codegraph <src_root> <package> graph.json
```

Modules, classes, functions, methods and the imports / defines / inherits / calls edges of a Python package via `ast`,
with calls resolved through import tables, re-exports, `self` / bases and annotations. `build(root, pkg)` returns
`{"defs", "edges", "report"}`.

## Plots

```python
from bitskitten import plot_conf_map, plot_some_scatters

hm, precision, recall = plot_conf_map(confusion_matrix(y_true, y_pred), title="RF")
```

`plot_conf_map` draws the confusion matrix as shares, with a precision row, a recall
column and — in the corner — `harmonic_score`. Returns `(harmonic_mean, precision, recall)`;
`blind=True` computes without drawing.

`plot_some_scatters(X, y)` — pairwise scatter plots of every column combination, coloured by `y`.

`multicolumn(series, cols=5)` folds a long series into several columns so a wide
`df.sample().T` fits on one screen.

## Image compression demo

`img_squeeze` reduces the dimensionality of an RGBA image by unrolling channels into a
flat 2D matrix, running any sklearn decomposition on it and rebuilding the picture:

```python
from sklearn.decomposition import PCA
from bitskitten import img_framaker

img_framaker(img, 20, PCA)   # image restored from 20 components
```

## Estimator from scratch

`SlowPolyLinearReg(gener=[0, 1], norm=None, alpha=None)` — linear regression written on
numpy/pandas, with polynomial and non-linear feature generation (`0` = intercept,
integers = powers, `"sqrt"`/`"cbrt"`/`"log2"`/`"ln"`/`"log10"`), optional normalization
(`"minmax"`, `"std"`, `"max"`, `"mean"`) and L2 regularization. Closed-form solution,
so it warns you about singular and ill-conditioned matrices instead of hiding them
(and falls back to the least-norm solution rather than giving up).
It exists to show the mechanics, not to compete with `sklearn.linear_model`.

The default `gener=[0, 1]` is the plain intercept + x. Drop the `0` only if you
really want the line forced through the origin.

```python
model = SlowPolyLinearReg(gener=[0, 1, 2], norm="std", alpha=0.01)
model.fit(X, y)
model.score(X, y)   # R²
```

## Input

`number("How many? ", t=int, op=">=", limit=0)` — keeps asking until the answer parses
and satisfies the condition.

## Development

```bash
pip install '.[all,test]'
pytest            # BITSKITTEN_MODEL=<model dir> for the search tests, e.g. $(python -c "from bitskitten.search import fetch_model; print(fetch_model())")
```

The repo root *is* the package (flat layout): the tests import the installed `bitskitten`, not the checkout, so
reinstall after a change (`pip install '.[all,test]'`); CI does the same.

The drop-in zip is built from the git index (committed or staged files), so no `__pycache__` gets in:
`download/build_zip.sh`.
