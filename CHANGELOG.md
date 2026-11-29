# Changelog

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
