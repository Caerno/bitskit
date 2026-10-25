"""Simulated users: scripted, Markov and any callable (an LLM, a human, a replay).

All three share one method, ``next_message(bot_reply) -> (text, observed)``:
``text`` is the user's next line or ``None`` when the user is done, ``observed``
goes into ``Turn.observed``. Only the scripted user fills ``observed``; the
others return ``{}``, which keeps ``check_script_adherence`` a no-op for them.

ScriptedUser — deterministic, reacts to what the bot actually *said*:
    Keying on the bot's internal state would mask bugs — the bot can ask the
    wrong or a repeated question within one state, and a state-keyed user would
    answer it away. So the user classifies the reply text by markers and hands
    out the matching fact. Matching alone also masks ("re-asked X after I gave
    it" gets answered silently), so the user keeps a ledger and records
    deviations — ``repeated_ask:<slot>``, ``unexpected_ask:<slot>``,
    ``empty_fact:<slot>``, ``unmatched_bot_reply`` — while still answering, so
    the dialogue moves and the deviation survives as a judge-free violation.
    On a reply it cannot classify it repeats its last line instead of volunteering
    an unrelated fact: a stuck bot then loops on identical replies and
    ``check_no_progress_loop`` fires cleanly instead of a polluted slot hiding it.

MarkovUsers — word-level Markov chains per group of real utterances: varied
    phrasing at zero model cost. ``sample()`` returns ``None`` when a group is
    missing or too sparse; ``MarkovUser`` then hands the turn to its fallback.

CallableUser — wraps ``fn(history) -> str | None``; history is a list of
    ``("user" | "bot", text)``. Plug any model client in without this package
    knowing about providers.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

__all__ = [
    "TopicClassifier", "ScriptedUser", "MarkovChain", "MarkovUsers", "MarkovUser",
    "CallableUser", "tokenize", "detokenize",
]

Reply = Tuple[Optional[str], Dict]


# -- scripted ----------------------------------------------------------------

@dataclass
class TopicClassifier:
    """Priority-ordered substring match of a bot reply to a topic.

    markers  : topic -> lowercase substrings that identify it.
    priority : resolution order; the first topic with a matching marker wins.
        Put terminal and confirmation topics first, and field questions above
        yes/no invitations: "What date would you like to book?" is a question
        about the date even though it contains "would you like to book".
    """

    markers: Mapping[str, Sequence[str]]
    priority: Sequence[str] = ()

    def __post_init__(self):
        order = list(self.priority) + [t for t in self.markers if t not in self.priority]
        missing = [t for t in order if t not in self.markers]
        if missing:
            raise ValueError(f"topics in priority without markers: {missing}")
        self._order = order

    def __call__(self, text: str) -> str:
        low = (text or "").lower()
        if not low.strip():
            return "unknown"
        for topic in self._order:
            if any(m.lower() in low for m in self.markers[topic]):
                return topic
        return "unknown"


_INTENT_REPLIES = {"confirm": "Yes, that's right", "cancel": "No, please cancel it", "correct": "No"}


@dataclass
class ScriptedUser:
    """Deterministic, marker-reactive user with an expectation ledger.

    classify       : TopicClassifier for the application's bot.
    asks           : topic -> slot it asks for ("ask_card" -> "card_no").
    facts          : slot -> value the user knows.
    expected_asks  : slots the bot should ask, in order; drives
                     ``unexpected_ask`` and the fallback "volunteer next fact".
    done_topics    : topics after which the user stops (confirmed, cancelled).
    confirm_topics : topics answered by the intent reply (a confirmation card).
    replies        : fixed replies for other topics ("invite": "Yes, please");
                     ``{slot}`` placeholders are filled from ``facts``.
    intent         : key into ``intent_replies`` for confirm topics.
    templates      : slot -> surface forms with ``{v}`` for the fact, used when
                     ``phrasing="varied"``; the fact stays the same, only the
                     wording varies, seeded per run and turn.
    """

    classify: TopicClassifier
    asks: Mapping[str, str]
    facts: Mapping[str, str] = field(default_factory=dict)
    expected_asks: Sequence[str] = ()
    done_topics: Set[str] = field(default_factory=set)
    confirm_topics: Set[str] = field(default_factory=set)
    replies: Mapping[str, str] = field(default_factory=dict)
    intent: str = "confirm"
    intent_replies: Mapping[str, str] = field(default_factory=lambda: dict(_INTENT_REPLIES))
    phrasing: str = "literal"
    templates: Mapping[str, Sequence[str]] = field(default_factory=dict)
    seed: int = 0

    def __post_init__(self):
        if self.phrasing not in ("literal", "varied"):
            raise ValueError("phrasing must be 'literal' or 'varied'")
        if self.intent not in self.intent_replies:
            raise ValueError(f"no reply for intent {self.intent!r}")
        self._answered: Set[str] = set()
        self._turn = 0
        self._last: Optional[str] = None

    def _phrase(self, kind: str, value: str) -> str:
        opts = self.templates.get(kind) if self.phrasing == "varied" else None
        if not opts:
            return value
        rng = random.Random(self.seed * 100 + self._turn)
        return rng.choice(list(opts)).replace("{v}", value).strip()

    def _fill(self, text: str) -> str:
        return re.sub(r"\{(\w+)\}", lambda m: str(self.facts.get(m.group(1), m.group(0))), text)

    def next_message(self, bot_reply: str) -> Reply:
        self._turn += 1
        topic = self.classify(bot_reply)
        deviations: List[str] = []
        answered: Optional[str] = None
        msg: Optional[str] = None

        if topic in self.done_topics:
            return None, {"topic": topic, "answered": None, "deviations": []}

        if topic in self.confirm_topics:
            answered = "confirm"
            msg = self._phrase("confirm", self.intent_replies[self.intent])
        elif topic in self.asks:
            slot = self.asks[topic]
            fact = self.facts.get(slot, "")
            if not fact:
                deviations.append(f"empty_fact:{slot}")   # scenario config error
            else:
                if slot in self._answered:
                    deviations.append(f"repeated_ask:{slot}")
                if self.expected_asks and slot not in self.expected_asks:
                    deviations.append(f"unexpected_ask:{slot}")
                self._answered.add(slot)
                answered = slot
                msg = self._phrase(slot, fact)
        elif topic in self.replies:
            msg = self._fill(self.replies[topic])
        else:
            deviations.append("unmatched_bot_reply")

        if msg is None:
            if self._last is not None:
                msg = self._last                 # let a stuck bot loop visibly
            else:
                nxt = next((s for s in self.expected_asks
                            if s not in self._answered and self.facts.get(s)), None)
                if nxt is not None:
                    self._answered.add(nxt)
                    answered = nxt
                    msg = self._phrase(nxt, self.facts[nxt])
                else:
                    return None, {"topic": topic, "answered": None, "deviations": deviations}

        self._last = msg
        return msg, {"topic": topic, "answered": answered, "deviations": deviations}


# -- Markov ------------------------------------------------------------------

_BOS, _EOS, _NL = "<BOS>", "<EOS>", "<NL>"
_CLOSE = set(".,!?;:)»")
_OPEN = set("(«")


def tokenize(text: str) -> List[str]:
    """Words and punctuation as separate tokens; newlines kept as a token."""
    return re.findall(r"<NL>|\w+|[^\w\s]", text.replace("\n", " <NL> "), flags=re.UNICODE)


def detokenize(tokens: Iterable[str]) -> str:
    out = ""
    for tok in tokens:
        if tok in (_BOS, _EOS):
            continue
        if tok == _NL:
            out = out.rstrip(" ") + "\n"
        elif tok in _CLOSE:
            out = out.rstrip(" ") + tok + " "
        elif tok in _OPEN:
            out += tok
        else:
            out += tok + " "
    return "\n".join(line.strip() for line in out.split("\n")).strip()


@dataclass
class MarkovChain:
    """Word-level n-gram generator."""

    order: int = 2
    transitions: Dict[Tuple[str, ...], List[str]] = field(default_factory=dict)

    def train(self, corpus: Iterable[str]) -> "MarkovChain":
        for sentence in corpus:
            toks = [_BOS] * self.order + tokenize(sentence) + [_EOS]
            for i in range(len(toks) - self.order):
                self.transitions.setdefault(tuple(toks[i:i + self.order]), []).append(toks[i + self.order])
        return self

    def sample(self, *, max_tokens: int = 80, seed: Optional[int] = None) -> str:
        rng = random.Random(seed)
        ctx = (_BOS,) * self.order
        out: List[str] = []
        for _ in range(max_tokens):
            choices = self.transitions.get(ctx)
            if not choices:
                break
            nxt = rng.choice(choices)
            if nxt == _EOS:
                break
            out.append(nxt)
            ctx = (*ctx[1:], nxt)
        return detokenize(out)


@dataclass
class MarkovUsers:
    """One chain per group of utterances (a scenario, "real", a persona).

    Groups with fewer than ``min_per_group`` utterances get no chain:
    ``sample()`` returns ``None`` for them, the signal to fall back.
    """

    chains: Dict[str, MarkovChain] = field(default_factory=dict)
    sizes: Dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_texts(cls, by_group: Mapping[str, Sequence[str]], *,
                   min_per_group: int = 20, order: int = 2) -> "MarkovUsers":
        eng = cls()
        for group, texts in by_group.items():
            texts = [t.strip() for t in texts if t and t.strip()]
            eng.sizes[group] = len(texts)
            if len(texts) >= min_per_group:
                eng.chains[group] = MarkovChain(order=order).train(texts)
        return eng

    @classmethod
    def from_jsonl(cls, path: Union[str, Path], *, text_key: str = "text",
                   group_key: str = "group", **kw) -> "MarkovUsers":
        """Rows ``{"text": ..., "group": ...}``; a missing file gives an empty
        engine (every sample falls back) rather than an error."""
        path = Path(path)
        by_group: Dict[str, List[str]] = {}
        if path.exists():
            with path.open(encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    t, g = (row.get(text_key) or "").strip(), row.get(group_key)
                    if t and g:
                        by_group.setdefault(g, []).append(t)
        return cls.from_texts(by_group, **kw)

    @property
    def groups(self) -> List[str]:
        return sorted(self.chains)

    def sample(self, group: str, *, seed: Optional[int] = None, retries: int = 5) -> Optional[str]:
        chain = self.chains.get(group)
        if chain is None:
            return None
        for attempt in range(retries):
            text = chain.sample(seed=None if seed is None else seed + attempt).strip()
            if len(text) >= 2:
                return text
        return None


@dataclass
class CallableUser:
    """Any ``fn(history) -> str | None`` as a user; history is
    ``[("user" | "bot", text), ...]`` including the bot reply just received."""

    fn: Callable[[List[Tuple[str, str]]], Optional[str]]
    history: List[Tuple[str, str]] = field(default_factory=list)

    def start(self, initial_message: str) -> None:
        self.history.append(("user", initial_message))

    def next_message(self, bot_reply: str) -> Reply:
        self.history.append(("bot", bot_reply))
        text = self.fn(list(self.history))
        if text is not None:
            self.history.append(("user", text))
        return text, {}


@dataclass
class MarkovUser:
    """Markov phrasing for ``group``; turns the chain cannot produce go to
    ``fallback`` (typically a CallableUser around an LLM)."""

    engine: MarkovUsers
    group: str
    fallback: Optional[object] = None
    seed: int = 0
    max_turns: int = 50

    def __post_init__(self):
        self._turn = 0

    def next_message(self, bot_reply: str) -> Reply:
        self._turn += 1
        if self._turn > self.max_turns:
            return None, {}
        text = self.engine.sample(self.group, seed=self.seed * 1000 + self._turn)
        if text is not None:
            if isinstance(self.fallback, CallableUser):   # keep its history whole
                self.fallback.history += [("bot", bot_reply), ("user", text)]
            return text, {}
        if self.fallback is None:
            raise LookupError(f"no Markov chain for group {self.group!r} and no fallback")
        return self.fallback.next_message(bot_reply)
