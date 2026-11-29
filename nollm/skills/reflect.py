"""Отражающее слушание (как ELIZA): правило «шаблон → ответ с подстановкой» с заменой местоимений.
Последняя линия для свободного разговора, когда LLM нет. Правила и ответы — в конфиге.

rules:
  - match: "я (?:чувствую|ощущаю) (.+)"
    replies: ["Как давно {p:ты чувствуешь|вы чувствуете} {1}?"]
generic: ["{p:Расскажи|Расскажите} подробнее."]"""
import re

from .base import Skill

SWAP_FORMAL = {"я": "вы", "мне": "вам", "меня": "вас", "мной": "вами", "мой": "ваш", "моя": "ваша", "мое": "ваше",
               "мои": "ваши", "моего": "вашего", "моей": "вашей", "моих": "ваших", "мою": "вашу", "моему": "вашему",
               "вы": "я", "вам": "мне", "вас": "меня", "ваш": "мой", "ваша": "моя"}
SWAP_INFORMAL = {"я": "ты", "мне": "тебе", "меня": "тебя", "мной": "тобой", "мой": "твой", "моя": "твоя",
                 "мое": "твоё", "мои": "твои", "моего": "твоего", "моей": "твоей", "моих": "твоих", "мою": "твою",
                 "моему": "твоему", "ты": "я", "тебе": "мне", "тебя": "меня", "твой": "мой", "твоя": "моя"}


class ReflectSkill(Skill):
    type = "reflect"

    def __init__(self, conf, bot):
        conf.setdefault("lane", "fallback")
        conf.setdefault("min_score", 0.2)
        super().__init__(conf, bot)
        self.rules = [(re.compile(r["match"]), r["replies"]) for r in conf.get("rules", [])]
        self.generic = conf.get("generic") or []

    def swap(self, s):
        table = SWAP_FORMAL if self.bot.render.formal else SWAP_INFORMAL
        return " ".join(table.get(w, w) for w in s.split())

    def propose(self, ctx, sst):
        n = int(sst.get("n", 0))
        for rx, replies in self.rules:
            m = rx.search(ctx.norm)
            if m:
                groups = {str(i + 1): self.swap(g.strip(" .,!?")) for i, g in enumerate(m.groups()) if g}
                tpl = replies[n % len(replies)]
                return self.P(text=ctx.fill(tpl, **groups), score=0.55, key="rule", state={"n": n + 1})
        if self.generic and len(ctx.content) >= 1:
            return self.P(text=ctx.fill(self.generic[n % len(self.generic)]), score=0.3, key="generic",
                          state={"n": n + 1})
        return None
