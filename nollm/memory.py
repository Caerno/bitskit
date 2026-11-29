"""Reference cards of the no-LLM bot behind the search interface of bitskitten.search.Index:
search(query, page) -> {results, abstain, has_more, page}, get(id), add(records), remove(ids), log_event(rec).
So `bitskitten.llm.MemoryTools(Cards(...))` gives an LLM agent the bot's reference without the ONNX model, and one set of
records ({id, text, meta}) serves both: `Index(Cards(...).records(), model_dir=...)` is the same knowledge, searched densely.

    cards = Cards.from_skill(bot.skill["faq"])          # or Cards([{"id", "q", "a", "aliases"?, ...}, ...])
    cards.search("как вернуть товар")                    # abstain: the bot's own rule (two signals, not one)
"""
import time
import uuid

from .._sink import emit
from .lexical import Index as Lexical
from .nlg import Renderer
from .skills.faq import FIELDS

PAGE = 5  # places per page, 2 pages per ranking, as in bitskitten.search.Index


def card_text(card, render=None):
    """question and answer; the answer rendered as the bot says it (its first variant, templates filled)"""
    q, a = str(card.get("q") or ""), (render or Renderer()).fill(card.get("a") or "")
    return "\n".join(x for x in (q, a if a != q else "") if x)


class Cards:
    def __init__(self, cards, fields=None, glossary=None, answer_cover=0.6, agree_cover=0.4, log=None, max_options=3, render=None):
        """cards: [{id, q, a, aliases?, tags?, ...}] as in a faq skill; log: a JSONL path or a callable (search lines).
        render: the bot's nollm.nlg.Renderer (persona, templates); default: the default one."""
        self.fields, self.glossary = dict(fields or FIELDS), glossary
        self.answer_cover, self.agree_cover, self.log = float(answer_cover), float(agree_cover), log
        self.max_options, self.render = int(max_options), render or Renderer()
        self.cards = []
        for i, c in enumerate(cards):
            c = dict(c); c.setdefault("id", f"c{i}"); c["id"] = str(c["id"]); self.cards.append(c)
        self._build()

    @classmethod
    def from_skill(cls, skill, log=None):
        """the cards of a faq skill of a Bot (bot.skill[<id>]), with its fields, glossary and thresholds"""
        return cls(skill.cards, skill.conf.get("fields"), skill.conf.get("glossary"), skill.answer_cover, skill.agree_cover, log,
                   skill.max_options, skill.bot.render)

    def _build(self):
        if len({c["id"] for c in self.cards}) != len(self.cards): raise ValueError("card ids must be unique")
        self.by_id = {c["id"]: c for c in self.cards}
        self.ix = Lexical(self.cards, self.fields, ["q", "aliases"], self.glossary)

    def records(self):
        """the cards as knowledge records {id, text, meta}"""
        return [self.get(c["id"]) for c in self.cards]

    def search(self, query, page=1, session=None, query_id=None, **_):
        t0 = time.time()
        if isinstance(page, bool) or not isinstance(page, int) or not 1 <= page <= 2:
            raise ValueError(f"page must be an int 1..2, got {page!r}")
        _, res = self.ix.query(str(query or ""), 2 * PAGE)
        top = res[0] if res else None
        confident = bool(top) and (top["cover"] >= self.answer_cover or (top["agree"] and top["cover"] >= self.agree_cover))
        close = [r for r in res[1:self.max_options] if r["cover"] >= max(top["cover"] - 0.01, 0.34)] if top else []
        if close and not top["agree"]: confident = False  # the bot would ask which card is meant
        lo = (page - 1) * PAGE
        out = {"query_id": query_id or uuid.uuid4().hex[:12], "page": page, "abstain": not confident,
               "has_more": len(res) > lo + PAGE,
               "results": [{"pos": lo + n + 1, "id": self.cards[r["i"]]["id"], "text": card_text(self.cards[r["i"]], self.render),
                            "cover": round(r["cover"], 3), "agree": r["agree"]} for n, r in enumerate(res[lo:lo + PAGE])]}
        self.log_event({"type": "search", "engine": "nollm", "session": session, "query": query, "query_id": out["query_id"],
                        "page": page, "results": [[r["pos"], r["id"]] for r in out["results"]], "abstain": out["abstain"],
                        "ms": round(1000 * (time.time() - t0), 1)})
        return out

    def get(self, id):
        c = self.by_id.get(str(id))
        if c is None: return None
        return {"id": c["id"], "text": card_text(c, self.render), "meta": {k: v for k, v in c.items() if k not in ("id",)}}

    def add(self, records):
        """upsert {id, text, meta?}: meta with q / a keeps the card's fields; plain text becomes both the question (what
        is searched) and the answer. Returns the ids."""
        out = []
        for r in records:
            c = dict(r.get("meta") or {}); c["id"] = str(r["id"]); out.append(c["id"])
            if "q" not in c and "a" not in c: c["q"] = c["a"] = str(r.get("text") or "")
            self.cards = [x for x in self.cards if x["id"] != c["id"]] + [c]
        self._build()
        return out

    def remove(self, ids):
        ids = {str(i) for i in ids}
        self.cards = [c for c in self.cards if c["id"] not in ids]
        self._build()

    def log_event(self, rec):
        emit(self.log, rec)
