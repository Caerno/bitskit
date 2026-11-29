"""Checklist judge over a transcript, repeated-judge quorum, and calibration
against human labels.

The judge is any ``model(prompt) -> str`` — this module builds the prompt,
parses the JSON verdict, scores it and never talks to a provider. Score per
item is ``1``/``0`` for binary items, ``1..5`` for scale items, or ``null``
when the item does not apply (excluded from the total, so it neither inflates
nor deflates it).

Repeated judging (``n > 1``) merges binary items by **majority**, not by mean:
a mean of 0.33 is neither a pass nor a fail, and code downstream that looks
for ``score == 0`` would never see an item that failed two times out of three.
The mean and the raw samples are kept next to the verdict.

Calibration: before trusting the judge on a checklist item, label a few dozen
transcripts by hand and look at ``item_agreement`` — per-item agreement and
Cohen's kappa. An item with kappa near zero is a coin flip with extra steps;
fix its description or drop it. ``pick_threshold`` chooses the total-score
cut that best separates runs a human called good from bad.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


from .scenario import Run, Scenario, Turn

__all__ = [
    "ChecklistItem", "Checklist", "Judge", "format_transcript", "build_prompt",
    "parse_verdict", "total_score", "merge_verdicts", "verbosity",
    "cohen_kappa", "item_agreement", "item_agreement_rows", "pick_threshold",
]


@dataclass
class ChecklistItem:
    id: str
    description: str
    type: str = "binary"            # binary | scale
    pass_example: str = ""
    fail_example: str = ""

    def __post_init__(self):
        if self.type not in ("binary", "scale"):
            raise ValueError(f"item {self.id}: type must be 'binary' or 'scale'")


@dataclass
class Checklist:
    items: List[ChecklistItem]
    rules: List[str] = field(default_factory=list)
    role: str = "You are an expert in the quality of customer-service dialogues."

    def __post_init__(self):
        ids = [i.id for i in self.items]
        if len(set(ids)) != len(ids):
            raise ValueError("checklist item ids must be unique")

    @classmethod
    def from_dicts(cls, items: Iterable[Mapping[str, Any]], **kw) -> "Checklist":
        return cls([ChecklistItem(**dict(i)) for i in items], **kw)

    def __getitem__(self, item_id: str) -> ChecklistItem:
        for i in self.items:
            if i.id == item_id:
                return i
        raise KeyError(item_id)


def format_transcript(turns: Iterable[Turn], user_label: str = "User", bot_label: str = "Bot") -> str:
    lines = []
    for t in turns:
        lines.append(f"[{t.n}] {user_label}: {t.user}")
        lines.append(f"[{t.n}] {bot_label}: {t.bot}")
    return "\n".join(lines)


def build_prompt(checklist: Checklist, transcript: str, *, goal: str = "", persona: str = "",
                 ground_truth: Optional[Mapping[str, Any]] = None) -> str:
    lines = []
    for it in checklist.items:
        hint = "score 1 if met, 0 if not" if it.type == "binary" else "score 1 to 5"
        line = f'  - id: "{it.id}" | {it.description.strip()} | {hint}'
        if it.pass_example:
            line += f"\n    pass example: {it.pass_example}"
        if it.fail_example:
            line += f"\n    fail example: {it.fail_example}"
        lines.append(line)
    rules = "".join(f"- {r}\n" for r in checklist.rules)
    truth = ""
    if ground_truth:
        truth = "\n=== Reference facts ===\n" + "\n".join(f"  {k}: {v}" for k, v in ground_truth.items()) + "\n"
    ids = ", ".join(f'"{i.id}"' for i in checklist.items)
    return (
        f"{checklist.role}\nEvaluate the dialogue between a simulated user and the bot.\n\n"
        + (f"Rules:\n{rules}\n" if rules else "")
        + f"=== Scenario ===\nUser goal: {goal}\nPersona: {persona.strip()}\n{truth}\n"
        f"=== Transcript ===\n{transcript}\n\n"
        f"=== Checklist ===\n" + "\n".join(lines) + "\n\n"
        "Return ONLY valid JSON, no markdown. Format:\n"
        '{"items": {"<id>": {"score": <int or null>, "reasoning": "<str>"}}, '
        '"summary": "<2-3 sentences>", "critical_issues": ["<issue>"]}\n'
        "score null means the item does not apply to this scenario; use it only when the "
        "item description says so.\n"
        f'All ids in "items": {ids}.'
    )


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_verdict(raw: Optional[str]) -> Optional[Dict[str, Any]]:
    """JSON verdict from a model reply: tolerates code fences and text around
    the object; ``None`` when there is no parseable object with ``items``."""
    if not raw:
        return None
    text = _FENCE.sub("", raw.strip())
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        out = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(out, dict) or not isinstance(out.get("items"), dict):
        return None
    return out


def total_score(checklist: Checklist, items: Mapping[str, Any]) -> Tuple[Optional[float], int]:
    """Mean of per-item scores normalised to [0, 1], by checklist id (not by the
    order the model happened to write); null and malformed scores are skipped.
    Returns (score or None, number of items counted)."""
    vals: List[float] = []
    for it in checklist.items:
        d = items.get(it.id)
        s = d.get("score") if isinstance(d, dict) else None
        if isinstance(s, bool) or not isinstance(s, (int, float)):
            continue
        v = (float(s) - 1.0) / 4.0 if it.type == "scale" else float(s)
        vals.append(min(1.0, max(0.0, v)))
    if not vals:
        return None, 0
    return round(sum(vals) / len(vals), 3), len(vals)


def merge_verdicts(checklist: Checklist, verdicts: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Quorum of several verdicts on the same transcript: binary items by
    majority (ties count as fail — the cautious side for a regression gate),
    scale items by mean; samples and spread are kept."""
    merged: Dict[str, Any] = {}
    for it in checklist.items:
        samples = [float(v["items"][it.id]["score"]) for v in verdicts
                   if isinstance(v.get("items", {}).get(it.id), dict)
                   and isinstance(v["items"][it.id].get("score"), (int, float))
                   and not isinstance(v["items"][it.id].get("score"), bool)]
        first = next((v["items"][it.id] for v in verdicts
                      if isinstance(v.get("items", {}).get(it.id), dict)), {"score": None})
        if not samples:
            merged[it.id] = {"score": None, "reasoning": first.get("reasoning", "")}
            continue
        mean = sum(samples) / len(samples)
        score = (1 if mean > 0.5 else 0) if it.type == "binary" else round(mean, 3)
        merged[it.id] = {"score": score, "score_mean": round(mean, 3), "score_samples": samples,
                         "reasoning": first.get("reasoning", "")}
    total, n = total_score(checklist, merged)
    totals = [t for t in (total_score(checklist, v.get("items", {}))[0] for v in verdicts) if t is not None]
    return {
        "items": merged,
        "summary": verdicts[0].get("summary", "") if verdicts else "",
        "critical_issues": verdicts[0].get("critical_issues", []) if verdicts else [],
        "total_score": total,
        "items_evaluated": n,
        "repeat_n": len(verdicts),
        "total_samples": totals,
        "total_std": round(statistics.stdev(totals), 3) if len(totals) >= 2 else None,
    }


_SENT = re.compile(r"(?<=[.!?…])\s+|\n+")


def verbosity(turns: Iterable[Turn]) -> Dict[str, float]:
    """Length of bot replies — chars, words, sentences (mean / max) and how
    many replies run over three sentences. Deterministic, so a judge cannot
    forget to look at it."""
    replies = [(t.bot or "").strip() for t in turns if (t.bot or "").strip()]
    if not replies:
        return {"n": 0, "avg_chars": 0.0, "max_chars": 0, "avg_words": 0.0, "max_words": 0,
                "avg_sentences": 0.0, "max_sentences": 0, "over_3_sentences": 0}
    chars = [len(r) for r in replies]
    words = [len(r.split()) for r in replies]
    sents = [max(1, len([p for p in _SENT.split(r) if p.strip()])) for r in replies]
    n = len(replies)
    return {"n": n, "avg_chars": round(sum(chars) / n, 1), "max_chars": max(chars),
            "avg_words": round(sum(words) / n, 1), "max_words": max(words),
            "avg_sentences": round(sum(sents) / n, 2), "max_sentences": max(sents),
            "over_3_sentences": sum(s > 3 for s in sents)}


@dataclass
class Judge:
    """``model(prompt) -> str`` plus a checklist. Wrap async clients with
    ``lambda p: asyncio.run(client(p))`` or call ``build_prompt`` yourself."""

    model: Callable[[str], Optional[str]]
    checklist: Checklist
    user_label: str = "User"
    bot_label: str = "Bot"

    def evaluate(self, run: Run, scenario: Optional[Scenario] = None, *,
                 ground_truth: Optional[Mapping[str, Any]] = None) -> Optional[Dict[str, Any]]:
        """One verdict, or ``None`` when the transcript is empty or the model's
        reply is not a parseable verdict. Model exceptions propagate."""
        transcript = format_transcript(run.turns, self.user_label, self.bot_label)
        if not transcript:
            return None
        prompt = build_prompt(self.checklist, transcript,
                              goal=scenario.goal if scenario else "",
                              persona=scenario.persona if scenario else "",
                              ground_truth=ground_truth)
        verdict = parse_verdict(self.model(prompt))
        if verdict is None:
            return None
        verdict["total_score"], verdict["items_evaluated"] = total_score(self.checklist, verdict["items"])
        verdict["verbosity"] = verbosity(run.turns)
        return verdict

    def evaluate_repeated(self, run: Run, scenario: Optional[Scenario] = None, *, n: int = 3,
                          ground_truth: Optional[Mapping[str, Any]] = None) -> Optional[Dict[str, Any]]:
        if n < 1:
            raise ValueError("n must be >= 1")
        verdicts = [v for v in (self.evaluate(run, scenario, ground_truth=ground_truth) for _ in range(n))
                    if v is not None]
        if not verdicts:
            return None
        out = merge_verdicts(self.checklist, verdicts)
        out["verbosity"] = verdicts[0]["verbosity"]
        return out

    def apply(self, run: Run, verdict: Mapping[str, Any]) -> Run:
        """Copy a verdict onto the run (``items``, ``score``, ``critical_issues``)
        so ``group_failures`` can read it."""
        run.items = dict(verdict.get("items") or {})
        run.score = verdict.get("total_score")
        run.critical_issues = list(verdict.get("critical_issues") or [])
        return run


# -- calibration ---------------------------------------------------------------

def cohen_kappa(a: Sequence[int], b: Sequence[int]) -> float:
    """Cohen's kappa for two binary raters; NaN when chance agreement is 1
    (both raters constant and equal — agreement carries no information)."""
    if len(a) != len(b):
        raise ValueError("raters must label the same items")
    n = len(a)
    if n == 0:
        return math.nan
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    if pe >= 1.0:
        return math.nan
    return (po - pe) / (1 - pe)


def item_agreement(judged: Sequence[Mapping[str, Any]], human: Sequence[Mapping[str, int]],
                   checklist: Optional[Checklist] = None):
    """`item_agreement_rows` as a pandas DataFrame (needs pandas)."""
    from .._deps import need
    return need("pandas", "item_agreement").DataFrame(
        item_agreement_rows(judged, human, checklist),
        columns=["item", "n", "agree", "kappa", "judge_pass_rate", "human_pass_rate"])


def item_agreement_rows(judged: Sequence[Mapping[str, Any]], human: Sequence[Mapping[str, int]],
                        checklist: Optional[Checklist] = None) -> List[Dict[str, Any]]:
    """Per binary item: how often the judge agrees with a human on the same
    transcripts. ``judged[i]`` is a verdict's ``items`` mapping (or the verdict
    itself), ``human[i]`` maps item id -> 0/1. Pairs where either side is
    missing or null are skipped. One dict per item, worst kappa first (no
    kappa first of all)."""
    if len(judged) != len(human):
        raise ValueError("judged and human must be aligned per transcript")
    ids = [i.id for i in checklist.items if i.type == "binary"] if checklist else \
        sorted({k for h in human for k in h})
    rows = []
    for item_id in ids:
        a, b = [], []
        for j, h in zip(judged, human):
            items = j.get("items", j)
            d = items.get(item_id)
            s = d.get("score") if isinstance(d, dict) else d
            if s is None or h.get(item_id) is None:
                continue
            a.append(int(round(float(s))))
            b.append(int(h[item_id]))
        if not a:
            continue
        rows.append({"item": item_id, "n": len(a),
                     "agree": sum(x == y for x, y in zip(a, b)) / len(a),
                     "kappa": cohen_kappa(a, b),
                     "judge_pass_rate": sum(a) / len(a), "human_pass_rate": sum(b) / len(b)})
    return sorted(rows, key=lambda r: (not math.isnan(r["kappa"]), 0.0 if math.isnan(r["kappa"]) else r["kappa"]))


def pick_threshold(scores: Sequence[float], human_pass: Sequence[bool]) -> Tuple[float, float]:
    """Total-score cut (pass if score >= cut) with the best balanced accuracy
    against human pass/fail; returns (cut, balanced_accuracy)."""
    if len(scores) != len(human_pass) or not scores:
        raise ValueError("need aligned, non-empty scores and labels")
    pos = sum(bool(h) for h in human_pass)
    neg = len(human_pass) - pos
    if pos == 0 or neg == 0:
        raise ValueError("labels need both passes and fails")
    best = (min(scores), -1.0)
    for cut in sorted(set(scores)):
        tp = sum(s >= cut and h for s, h in zip(scores, human_pass))
        tn = sum(s < cut and not h for s, h in zip(scores, human_pass))
        bacc = (tp / pos + tn / neg) / 2
        if bacc > best[1]:
            best = (cut, bacc)
    return best
