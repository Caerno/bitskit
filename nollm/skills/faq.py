"""Справочник (вариант Б): карточки «вопрос → ответ», поиск, ответ / уточнение между близкими / пас.

cards: [{id, q, aliases: [...], tags: [...], a, function?, on_llm_down?}]   или cards_file: faq.yaml|.jsonl
answer_cover: 0.6   — доля основ вопроса, найденных в первой карточке, чтобы отвечать сразу
agree_cover: 0.4    — то же, если оба поисковика (слова и n-граммы) согласны в первой карточке
Уверенность — два сигнала, не один: одно совпавшее слово ответа не даёт."""
from ..lexical import Index
from ..text import ordinal
from .base import Skill

FIELDS = {"q": 3.0, "aliases": 2.0, "tags": 1.0, "a": 0.3}


class FaqSkill(Skill):
    type = "faq"

    def __init__(self, conf, bot):
        super().__init__(conf, bot)
        self.cards = bot.load_items(conf, "cards")
        for i, c in enumerate(self.cards):
            c.setdefault("id", f"c{i}")
        self.by_id = {c["id"]: c for c in self.cards}
        self.index = Index(self.cards, conf.get("fields", FIELDS), ["q", "aliases"], conf.get("glossary"))
        self.answer_cover = float(conf.get("answer_cover", 0.6))
        self.agree_cover = float(conf.get("agree_cover", 0.4))
        self.max_options = int(conf.get("max_options", 3))

    def sane(self, sst):
        sst = sst if isinstance(sst, dict) else {}
        opts = sst.get("options")
        if not (isinstance(opts, list) and all(o in self.by_id for o in opts[:5])):
            sst.pop("options", None)
        else:
            sst["options"] = opts[:5]
        return sst

    def answer(self, ctx, card, score, focus_answer=False):
        return self.P(text=ctx.fill(card.get("a", "")), score=score, key=card["id"], act="answer",
                      function=card.get("function", self.id), state={}, focus_answer=focus_answer,
                      lane=self.bot.lanes["active"] if focus_answer else self.lane)

    def propose(self, ctx, sst):
        opts = sst.get("options")
        if opts and ctx.focus == self.id:  # ответ на «уточните, о чём речь»
            k = ordinal(ctx.text)
            if k:
                k = k - 1 if k > 0 else len(opts) - 1
                if 0 <= k < len(opts):
                    return self.answer(ctx, self.by_id[opts[k]], 1.0, True)
            q, res = self.index.query(ctx.text, 5)
            res = [r for r in res if self.cards[r["i"]]["id"] in opts]
            if res and res[0]["cover"] > 0:
                return self.answer(ctx, self.cards[res[0]["i"]], 0.95, True)
        if not ctx.content:
            return None
        q, res = self.index.query(ctx.text, 5)
        if not res:
            return None
        top = res[0]
        card = self.cards[top["i"]]
        confident = top["cover"] >= self.answer_cover or (top["agree"] and top["cover"] >= self.agree_cover)
        close = [r for r in res[1:self.max_options] if r["cover"] >= max(top["cover"] - 0.01, 0.34)]
        if close and not top["agree"]:  # две-три карточки одинаково хороши — спросить, какая
            ids = [card["id"]] + [self.cards[r["i"]]["id"] for r in close]
            lines = "\n".join(f"{n}. {self.by_id[i]['q']}" for n, i in enumerate(ids, 1))
            return self.P(text=ctx.say("clarify") + "\n" + lines, score=0.7, act="ask", key="clarify",
                          state={"options": ids}, focus=True)
        score = min(1.0, top["cover"] + (0.15 if top["agree"] else 0))
        if not confident:
            score = min(score, 0.45)
        return self.answer(ctx, card, score)

    def resume(self, ctx, sst):
        return None
