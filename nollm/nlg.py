"""Сборка фразы из смысла: ключ реплики + значения → текст в голосе персоны (род, «ты/вы»), с согласованием числа.

Мини-разметка в шаблонах (YAML или DEFAULTS):
  {g:понял|поняла|поняло}      — род персоны (m|f|n)
  {p:тебе|вам}                 — обращение (formal: false|true)
  {n|вариант|варианта|вариантов} — число из значения n и согласованное слово
  {n#подходит|подходят}         — только слово, согласованное с n (1 / 2–4 / 5+; две формы = ед./мн.)
  {name}                       — значение
Шаблон-список — берётся по номеру хода (_rot), чтобы не повторять одну фразу подряд."""
import re

DEFAULTS = {
    "unknown": "Не {g:понял|поняла} вопрос. {p:Переформулируй|Переформулируйте}, пожалуйста, или {p:напиши|напишите} «оператор».",
    "unknown_part": "На остальное не {g:нашёл|нашла} ответа — {p:уточни|уточните}, пожалуйста.",
    "handoff": "Передаю разговор сотруднику — {p:тебе|вам} ответят здесь же.",
    "closed": "Эта функция сейчас временно недоступна. {p:Попробуй|Попробуйте} позже или {p:напиши|напишите} «оператор».",
    "banner": "Сейчас я работаю в упрощённом режиме: отвечаю на частые вопросы и принимаю заявки.",
    "irritation": "Похоже, я отвечаю не то. Позвать сотрудника?",
    "clarify": "{p:Уточни|Уточните}, пожалуйста, о чём речь:",
    "resume": "Вернёмся к {title}. {ask}",
    "form_cancel": "Хорошо, отменяю. Если что — {p:пиши|пишите}.",
    "form_invalid": "Не похоже на {what}. {ask}",
    "form_skip": "Хорошо, пропустим.",
    "cat_offer": "{n#Подходит|Подходят} {n|вариант|варианта|вариантов}:",
    "cat_offer_first": "Под условия {n#подходит|подходят} {n|вариант|варианта|вариантов}, вот первые:",
    "cat_none": "Нет вариантов, где одновременно {what}.",
    "cat_relax": "Если убрать «{what}», {n#найдётся|найдутся} {n|вариант|варианта|вариантов}. Убрать?",
    "cat_picked": "Выбран вариант: {item}.",
    "cat_reset": "Хорошо, начнём подбор заново.",
    "yes_no": "{p:Ответь|Ответьте}, пожалуйста, «да» или «нет».",
}


def plural(n, f1, f2, f5):
    n = abs(int(n))
    n10, n100 = n % 10, n % 100
    return f1 if n10 == 1 and n100 != 11 else f2 if 2 <= n10 <= 4 and not 12 <= n100 <= 14 else f5


class Renderer:
    def __init__(self, texts=None, persona=None):
        self.texts = dict(DEFAULTS)
        self.texts.update(texts or {})
        p = persona or {}
        self.gender = {"m": 0, "f": 1, "n": 2}.get(str(p.get("gender", "f"))[:1], 1)
        self.formal = bool(p.get("formal", True))

    def fill(self, tpl, _rot=0, **kw):
        if isinstance(tpl, (list, tuple)):
            tpl = tpl[_rot % len(tpl)] if tpl else ""
        if not tpl:
            return ""

        def g(m):
            alts = m.group(1).split("|")
            return alts[min(self.gender, len(alts) - 1)]

        def p(m):
            alts = m.group(1).split("|")
            return alts[1 if self.formal and len(alts) > 1 else 0]

        def num(m):
            key, forms = m.group(1), m.group(2).split("|")
            v = kw.get(key, 0)
            return f"{v} {plural(v, *(forms + forms[-1:] * 3)[:3])}"

        def agree(m):
            v, forms = kw.get(m.group(1), 0), m.group(2).split("|")
            if len(forms) == 2:
                forms = [forms[0], forms[1], forms[1]]
            return plural(v, *(forms + forms[-1:] * 3)[:3])

        s = re.sub(r"\{g:([^{}]*)\}", g, str(tpl))
        s = re.sub(r"\{(\w+)#([^{}]*)\}", agree, s)
        s = re.sub(r"\{p:([^{}]*)\}", p, s)
        s = re.sub(r"\{(\w+)\|([^{}]*)\}", num, s)
        return re.sub(r"\{(\w+)\}", lambda m: str(kw.get(m.group(1), m.group(0))), s)

    def say(self, key, _rot=0, **kw):
        return self.fill(self.texts.get(key, key), _rot, **kw)
