"""Намерения по фразам-триггерам: приветствие, «позовите человека», стоп-фразы (кризис), темы, которые ведёт LLM.

intents:
  greet: {phrases: [привет, здравствуйте], reply: "Здравствуйте!", prefix: true}
  human: {phrases: [оператор, живой человек], act: handoff}
  crisis: {phrases: [...], re: ["не хочу жить"], reply: "...", stop: true, lane: critical}
  consult: {phrases: [...], act: llm}          # функция LLM: в аварийном режиме — политика emergency
Фраза сравнивается по основам («позовите оператора» = «позвать оператор»), re — по нормализованному тексту."""
import re

from ..text import find_phrase, phrase_stems, words
from .base import Skill, lane_of


class PhrasesSkill(Skill):
    type = "phrases"

    def __init__(self, conf, bot):
        super().__init__(conf, bot)
        self.intents = {}
        for name, it in (conf.get("intents") or {}).items():
            it = dict(it)
            it["_ph"] = [phrase_stems(p) for p in it.get("phrases", [])]
            it["_re"] = [re.compile(r) for r in it.get("re", [])]
            self.intents[name] = it

    def match(self, ctx, only_prefix=False):
        best = None
        for name, it in self.intents.items():
            if only_prefix and not it.get("prefix"):
                continue
            for ph in it["_ph"]:
                i = find_phrase(ctx.st, ph) if ph else -1
                if i >= 0 and (best is None or len(ph) > best[1]):
                    best = (name, len(ph), i)
            for rx in it["_re"]:
                if rx.search(ctx.norm):
                    best = (name, 99, -1)
        return best

    def split_prefix(self, ctx):
        """Приветствие и т. п. (prefix: true) в реплике: (ход-приставка, остаток текста без этих слов) или None.
        Остаток видят остальные навыки — «добрый день» не уходит в поиск как «день»."""
        m = self.match(ctx, only_prefix=True)
        if not m or m[2] < 0:
            return None
        name, n, i = m
        ws = words(ctx.text)
        rest = " ".join(ws[:i] + ws[i + n:])
        if rest and "?" in ctx.text:
            rest += "?"
        return self._proposal(ctx, {}, name, n), rest

    def propose(self, ctx, sst):
        m = self.match(ctx)
        return self._proposal(ctx, sst, m[0], m[1]) if m else None

    def _proposal(self, ctx, sst, name, n):
        it = self.intents[name]
        content = max(len(ctx.content), 1)
        cover = min(1.0, n / content) if n < 99 else 1.0
        act = it.get("act", "answer")
        score = max(0.6, cover) if (act != "answer" or it.get("stop")) else cover
        return self.P(text=ctx.fill(it.get("reply", "")), score=score, act=act, key=name,
                      function=it.get("function", name), lane=lane_of(it.get("lane"), "normal") if "lane" in it else self.lane,
                      prefix=bool(it.get("prefix")), stop=bool(it.get("stop")), state=sst,
                      chain=(it["form"], {}) if it.get("form") else None)
