"""Сценарии-формы: шаги со слотами, проверка ответа, ветки по условиям, итог (заявка, отклик, обращение).

forms:
  lead:
    title: заявке                  # «Вернёмся к заявке»
    start: [оставить заявку, ...]  # фразы-триггеры
    on_llm_down: serve             # serve | close | handoff  (аварийная политика этой формы)
    steps:
      - {slot: name, type: name, ask: "Как к вам обращаться?"}
      - {slot: phone, type: phone, ask: "Ваш телефон?"}
      - {slot: budget, type: number, ask: "Бюджет?", optional: true}
      - {slot: urgent, type: yesno, ask: "Срочно?", when: "budget >= 100000"}
      - {slot: plan, type: choice, ask: "Какой вариант?", options: {basic: [базовый], pro: [расширенный]}}
    done: "Спасибо, {name}! Перезвоним на {phone}."
    done_act: done                 # done | handoff (передать заявку человеку)
Типы: text, name, phone, email, contact (телефон или почта), number, choice, yesno, date.
Телефон и почту форма забирает из любой реплики, даже если спрашивала другое."""
import re

from ..text import (STEM, basic, email, find_phrase, numbers, ordinal, phone, phrase_stems, words, yes_no)
from .base import Skill

CANCEL = ["отмена", "отменить", "передумал", "передумала", "не надо", "стоп", "хватит", "отменить заявку"]
SKIP = ["пропустить", "пропусти", "не хочу говорить", "не скажу", "без этого", "дальше", "не важно", "нет", "нету", "не знаю"]
WHAT = {"name": "имя", "phone": "номер телефона", "email": "адрес почты", "contact": "телефон или почту",
        "number": "число", "choice": "один из вариантов", "yesno": "«да» или «нет»", "date": "дату", "text": "ответ"}
DATE_RE = re.compile(r"\d{1,2}[./]\d{1,2}|\b\d{1,2} (январ|феврал|март|апрел|ма[яй]|июн|июл|август|сентябр|октябр|"
                     r"ноябр|декабр)|сегодня|завтра|послезавтра|понедельник|вторник|сред[ауы]|четверг|пятниц|суббот|"
                     r"воскресен|недел|месяц")
COND_RE = re.compile(r"^\s*(\w+)\s*(==|!=|>=|<=|>|<|in)\s*(.+?)\s*$")


def cond_ok(expr, slots):
    """Условие шага: «budget >= 100000», «plan == pro», «city in [москва, спб]». Нет слота — ложь."""
    if not expr:
        return True
    m = COND_RE.match(str(expr))
    if not m:
        return False
    k, op, v = m.groups()
    if k not in slots:
        return False
    x = slots[k]
    if op == "in":
        return str(x) in [s.strip() for s in v.strip("[]").split(",")]
    try:
        a, b = float(x), float(v)
    except (TypeError, ValueError):
        a, b = str(x), v.strip("'\"")
        if op in ("==", "!="):
            return (a == b) == (op == "==")
        return False
    return {"==": a == b, "!=": a != b, ">=": a >= b, "<=": a <= b, ">": a > b, "<": a < b}[op]


class FormSkill(Skill):
    type = "form"

    def __init__(self, conf, bot):
        super().__init__(conf, bot)
        self.forms = conf.get("forms") or {}
        self.start_ph = {fid: [phrase_stems(p) for p in f.get("start", [])] for fid, f in self.forms.items()}
        self.cancel_ph = [phrase_stems(p) for p in conf.get("cancel", CANCEL)]
        self.skip_ph = [phrase_stems(p) for p in conf.get("skip", SKIP)]

    # ---- состояние: {"form": id, "slots": {...}, "step": slot, "fails": n}
    def sane(self, sst):
        sst = sst if isinstance(sst, dict) else {}
        if sst.get("form") not in self.forms:
            return {}
        slots = sst.get("slots") if isinstance(sst.get("slots"), dict) else {}
        names = {s["slot"] for s in self.forms[sst["form"]]["steps"]}
        sst["slots"] = {k: (v[:300] if isinstance(v, str) else v) for k, v in slots.items()
                        if k in names and isinstance(v, (str, int, float, bool))}
        skipped = slots.get("_skipped")
        if isinstance(skipped, list):
            sst["slots"]["_skipped"] = [x for x in skipped[:20] if x in names]
        extra = sst.get("extra") if isinstance(sst.get("extra"), dict) else {}
        sst["extra"] = {str(k)[:40]: (v[:300] if isinstance(v, str) else v) for k, v in list(extra.items())[:10]
                        if isinstance(v, (str, int, float, bool))}
        sst["fails"] = int(sst.get("fails", 0)) if str(sst.get("fails", 0)).isdigit() else 0
        if sst.get("step") not in names:
            sst["step"] = None
        return sst

    def _has(self, ctx, phrases):
        return any(p and find_phrase(ctx.st, p) >= 0 for p in phrases)

    def next_step(self, form, slots, skipped=()):
        for s in form["steps"]:
            if s["slot"] not in slots and s["slot"] not in skipped and cond_ok(s.get("when"), slots):
                return s
        return None

    def parse(self, step, text):
        """Значение слота из реплики или None."""
        t, typ = text.strip(), step.get("type", "text")
        if typ == "phone":
            return phone(t)
        if typ == "email":
            return email(t)
        if typ == "contact":
            return phone(t) or email(t)
        if typ == "number":
            ns = numbers(t)
            return ns[0][0] if ns else None
        if typ == "yesno":
            yn = yes_no(t)
            return None if yn is None else yn == "yes"
        if typ == "choice":
            opts = step.get("options") or {}
            k = ordinal(t)
            keys = list(opts)
            if k and len(words(t)) <= 3:
                k = k - 1 if k > 0 else len(keys) - 1
                if 0 <= k < len(keys):
                    return keys[k]
            st = STEM(words(t))
            for key, al in opts.items():
                for p in [key] + list(al or []):
                    if find_phrase(st, phrase_stems(str(p))) >= 0:
                        return key
            return None
        if typ == "date":
            return t[:100] if DATE_RE.search(basic(t)) else None
        if typ == "name":
            ws = re.findall(r"[A-Za-zА-Яа-яЁё-]+", t)
            ws = [w for w in ws if w.lower() not in ("меня", "зовут", "я", "это", "мое", "моё", "имя")]
            if not ws or len(ws) > 3 or re.search(r"\d", t):
                return None
            return " ".join(w[:1].upper() + w[1:] for w in ws)
        return t[:300] if len(basic(t)) >= 2 else None

    def ask(self, ctx, form, step, slots):
        q = step.get("ask", "")
        if step.get("type") == "choice" and step.get("show_options", True):
            labels = [str((v or [k])[0]) for k, v in (step.get("options") or {}).items()]
            q += "\n" + "\n".join(f"{i}. {lab}" for i, lab in enumerate(labels, 1))
        return ctx.fill(q, **slots)

    def grab(self, form, slots, text):
        """Телефон и почта — из любой реплики в любой свободный слот своего типа."""
        for s in form["steps"]:
            if s["slot"] not in slots and s.get("type") in ("phone", "email", "contact"):
                v = self.parse(s, text)
                if v is not None:
                    slots[s["slot"]] = v

    def advance(self, ctx, fid, slots, prefix="", extra=None):
        form = self.forms[fid]
        extra = dict(extra or {})
        skipped = set(slots.pop("_skipped", []))
        nxt = self.next_step(form, slots, skipped)
        if nxt is None:
            clean = dict(extra)
            clean.update({k: v for k, v in slots.items() if not k.startswith("_")})
            text = ctx.fill(form.get("done", "Готово."), **clean)
            return self.P(text=(prefix + " " + text).strip(), score=1.0, act=form.get("done_act", "done"), key=fid,
                          function=fid, state={}, slots={"form": fid, **clean}, signals=[f"form_done:{fid}"])
        slots["_skipped"] = sorted(skipped)
        return self.P(text=(prefix + " " + self.ask(ctx, form, nxt, slots)).strip(), score=1.0, act="ask",
                      key=fid, function=fid, focus=True, state={"form": fid, "slots": slots, "step": nxt["slot"],
                                                                "fails": 0, "extra": extra})

    def start(self, ctx, fid, prefill=None):
        form = self.forms[fid]
        names = {s["slot"] for s in form["steps"]}
        prefill = dict(prefill or {})
        slots = {k: v for k, v in prefill.items() if k in names}
        extra = {k: v for k, v in prefill.items() if k not in names}  # не шаг формы, но едет в итог (выбранный вариант)
        self.grab(form, slots, ctx.text)
        return self.advance(ctx, fid, slots, ctx.fill(form.get("intro", ""), **prefill), extra)

    def propose(self, ctx, sst):
        fid = sst.get("form")
        if fid and ctx.focus == self.id:
            return self.answer(ctx, sst)
        for f, phs in self.start_ph.items():
            if self._has(ctx, phs):
                p = self.start(ctx, f)
                p.score, p.lane = 0.85, self.lane
                return p
        return None

    def answer(self, ctx, sst):
        fid, form = sst["form"], self.forms[sst["form"]]
        slots = dict(sst.get("slots") or {})
        step = next((s for s in form["steps"] if s["slot"] == sst.get("step")), None)
        lane = self.bot.lanes["active"]
        typ = step.get("type", "text") if step else None
        if self._has(ctx, self.cancel_ph) and typ != "yesno" and (typ != "text" or len(ctx.content) <= 3):
            return self.P(text=ctx.say("form_cancel"), score=1.0, act="answer", key="cancel", function=fid,
                          state={}, lane=self.bot.lanes["control"], signals=[f"form_cancel:{fid}"])
        if step is None:
            return self.advance(ctx, fid, slots, "", sst.get("extra"))
        if step.get("optional") and self._has(ctx, self.skip_ph) and len(ctx.content) <= 3:
            slots["_skipped"] = sorted(set(slots.get("_skipped", [])) | {step["slot"]})
            p = self.advance(ctx, fid, slots, ctx.say("form_skip"), sst.get("extra"))
            p.lane, p.focus_answer = lane, True
            return p
        self.grab(form, slots, ctx.text)
        v = slots.get(step["slot"])
        if v is None:
            v = self.parse(step, ctx.text)
        if v is not None:
            slots[step["slot"]] = v
            p = self.advance(ctx, fid, slots, "", sst.get("extra"))
            p.lane, p.focus_answer = lane, True
            typ = step.get("type", "text")  # свободный текст, имя и дата в форме вопроса — можно перебить вопросом
            p.score = 0.5 if typ == "text" or (ctx.is_q and typ in ("name", "date")) else 1.0
            return p
        fails = int(sst.get("fails", 0)) + 1
        if fails >= int(form.get("max_fails", 3)):
            if step.get("optional"):
                slots["_skipped"] = sorted(set(slots.get("_skipped", [])) | {step["slot"]})
                p = self.advance(ctx, fid, slots, ctx.say("form_skip"), sst.get("extra"))
                p.lane, p.focus_answer = lane, True
                return p
            return self.P(text=ctx.say("handoff"), score=0.9, act="handoff", key="fails", function=fid,
                          state={}, lane=lane, focus_answer=True, slots={"form": fid, **slots, "_incomplete": True})
        text = ctx.say("form_invalid", what=step.get("what", WHAT.get(step.get("type", "text"), "ответ")),
                       ask=self.ask(ctx, form, step, slots))
        return self.P(text=text, score=0.6, act="ask", key=fid, function=fid, focus=True, focus_answer=True,
                      lane=lane, state={"form": fid, "slots": slots, "step": step["slot"], "fails": fails,
                             "extra": sst.get("extra") or {}})

    def resume(self, ctx, sst):
        fid = sst.get("form")
        step = sst.get("step")
        if not fid or not step:
            return None
        form = self.forms[fid]
        s = next((x for x in form["steps"] if x["slot"] == step), None)
        if not s:
            return None
        return ctx.say("resume", title=form.get("title", fid), ask=self.ask(ctx, form, s, sst.get("slots") or {}))
