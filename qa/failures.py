"""Group failed runs by what failed, so triage sees ten defects, not a hundred runs.

A judge (LLM or human) scores a checklist per run: item_id -> {"score": 0|1}.
The *signature* of a failed run is the sorted set of items that scored 0; runs
with the same signature are the same defect. The application maps items to
defect classes (`item_class`) and ranks classes (`priority`) so each group gets
one label — hallucination before tone, say.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from .scenario import Run

__all__ = ["FailureGroup", "FailureReport", "classify_items", "group_failures", "format_report"]


def classify_items(items: Dict[str, Any], item_class: Optional[Dict[str, str]] = None,
                   priority: Optional[List[str]] = None) -> Tuple[str, str]:
    """(signature, defect_class) for one run's checklist; ("pass", "pass") if
    nothing scored 0. Class = first class in `priority` present among the
    failed items; unknown items fall into "unknown"."""
    failed = sorted(i for i, d in (items or {}).items()
                    if isinstance(d, dict) and d.get("score", 1) == 0)
    if not failed:
        return "pass", "pass"
    item_class = item_class or {}
    classes = {item_class.get(i, "unknown") for i in failed}
    order = list(priority or []) + ["unknown"]
    for c in order:
        if c in classes:
            return "|".join(failed), c
    # classes outside the priority list: deterministic pick
    return "|".join(failed), sorted(classes)[0]


@dataclass
class FailureGroup:
    signature: str
    defect_class: str
    count: int = 0
    scenarios: Set[str] = field(default_factory=set)
    run_ids: List[str] = field(default_factory=list)
    examples: List[str] = field(default_factory=list)
    scores: List[float] = field(default_factory=list)

    @property
    def avg_score(self) -> float:
        return sum(self.scores) / len(self.scores) if self.scores else 0.0


@dataclass
class FailureReport:
    total: int = 0
    passing: int = 0
    failing: int = 0
    errors: int = 0
    nonverdict: int = 0     # aborted / unscored: no quality signal, not a defect
    groups: List[FailureGroup] = field(default_factory=list)   # by count, desc

    def by_class(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for g in self.groups:
            out[g.defect_class] = out.get(g.defect_class, 0) + g.count
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def group_failures(runs: Iterable[Run], item_class: Optional[Dict[str, str]] = None,
                   priority: Optional[List[str]] = None) -> FailureReport:
    """Classify each run and group by signature. Runs with status "error" form
    their own group; "aborted"/"unscored" are counted but not grouped."""
    rep = FailureReport()
    groups: Dict[str, FailureGroup] = {}

    def grp(sig: str, cls: str) -> FailureGroup:
        if sig not in groups:
            groups[sig] = FailureGroup(signature=sig, defect_class=cls)
        return groups[sig]

    for r in runs:
        rep.total += 1
        rid = r.run_id or "?"
        if r.status in ("aborted", "unscored"):
            rep.nonverdict += 1
            continue
        if r.status == "error" or r.items is None:
            rep.errors += 1
            g = grp("__error__", "error")
            g.count += 1
            g.scenarios.add(r.scenario_id)
            g.run_ids.append(rid)
            continue
        sig, cls = classify_items(r.items, item_class, priority)
        if cls == "pass":
            rep.passing += 1
            continue
        rep.failing += 1
        g = grp(sig, cls)
        g.count += 1
        g.scenarios.add(r.scenario_id)
        g.run_ids.append(rid)
        if r.score is not None:
            g.scores.append(float(r.score))
        for issue in (r.critical_issues or [])[:2]:
            if issue not in g.examples:
                g.examples.append(issue)

    rep.groups = sorted(groups.values(), key=lambda g: -g.count)
    return rep


def format_report(rep: FailureReport, top: int = 20) -> str:
    lines = [
        "Failure report",
        f"  runs: {rep.total}  passing: {rep.passing}  failing: {rep.failing}"
        f"  errors: {rep.errors}  no verdict: {rep.nonverdict}",
    ]
    if not rep.groups:
        lines.append("  no failure groups")
        return "\n".join(lines)
    lines.append("  by class:")
    for cls, n in rep.by_class().items():
        pct = 100 * n / rep.failing if rep.failing else 0
        lines.append(f"    {cls:<20} {n:>4}  ({pct:.0f}%)")
    lines.append(f"  groups (top {top}):")
    lines.append(f"  {'signature':<40} {'class':<16} {'N':>4} {'score':>6}  scenarios")
    for g in rep.groups[:top]:
        sig = g.signature if len(g.signature) <= 40 else g.signature[:38] + ".."
        sc = ", ".join(sorted(g.scenarios)[:3])
        if len(g.scenarios) > 3:
            sc += f" +{len(g.scenarios) - 3}"
        lines.append(f"  {sig:<40} {g.defect_class:<16} {g.count:>4} {g.avg_score:>6.2f}  {sc}")
        for ex in g.examples[:1]:
            lines.append(f"    -> {ex[:80]}")
    return "\n".join(lines)
