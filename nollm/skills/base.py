"""Контракт навыка. Навык видит реплику и СВОЮ копию состояния, предлагает ход (Proposal) или пас (None).
Решает судья; состояние навыка меняется только если выбрали его ход."""
from dataclasses import dataclass, field
from typing import Optional

LANES = {"critical": 100, "control": 90, "active": 80, "normal": 50, "small": 30, "fallback": 10}


def lane_of(v, default="normal"):
    if isinstance(v, (int, float)):
        return int(v)
    return LANES.get(v or default, LANES[default])


@dataclass
class Proposal:
    skill: str
    text: str = ""
    score: float = 0.0            # уверенность навыка 0..1
    lane: int = 50
    act: str = "answer"           # answer | ask | offer | handoff | llm | close | done
    key: Optional[str] = None     # что именно (id карточки, интента, формы) — журнал и повторы
    function: Optional[str] = None  # имя функции для аварийной политики; по умолчанию id навыка
    state: Optional[dict] = None  # новое состояние навыка
    focus: bool = False           # навык задал вопрос и ждёт ответа
    focus_answer: bool = False    # это ответ на вопрос этого навыка
    prefix: bool = False          # приклеивается перед ответом другого навыка (приветствие)
    stop: bool = False            # больше никто не отвечает (кризис)
    chain: Optional[tuple] = None  # (form_id, prefill) — после хода начать форму
    slots: dict = field(default_factory=dict)
    signals: list = field(default_factory=list)


class Ctx:
    """Всё о текущем ходе, что нужно навыкам."""

    def __init__(self, text, llm_up, turn, focus, render, segments_n=1):
        from ..text import stems, is_question, basic
        self.text = text
        self.norm = basic(text)
        self.st = stems(text, drop_stop=False)     # для фраз-триггеров
        self.content = stems(text)                # без служебных слов
        self.is_q = is_question(text)
        self.llm_up = llm_up
        self.turn = turn
        self.focus = focus
        self.segments_n = segments_n
        self.render = render

    def say(self, key, **kw):
        return self.render.say(key, self.turn, **kw)

    def fill(self, tpl, **kw):
        return self.render.fill(tpl, self.turn, **kw)


class Skill:
    type = "base"

    def __init__(self, conf, bot):
        self.conf = conf
        self.id = conf["id"]
        self.lane = lane_of(conf.get("lane"))
        self.min_score = float(conf.get("min_score", 0.5))
        self.when = conf.get("when", "always")          # always | llm_up | llm_down
        self.disabled = bool(conf.get("disabled", False))  # рубильник функции целиком
        self.on_llm_down = conf.get("on_llm_down", "serve")
        self.bot = bot

    def active(self, llm_up):
        if self.disabled:
            return False
        return self.when == "always" or (self.when == "llm_up") == bool(llm_up)

    def propose(self, ctx, sst) -> Optional[Proposal]:
        raise NotImplementedError

    def resume(self, ctx, sst) -> Optional[str]:
        """Навык держит фокус, а ответил другой: напомнить свой вопрос."""
        return None

    def sane(self, sst):
        return sst if isinstance(sst, dict) else {}

    def P(self, **kw):
        kw.setdefault("lane", self.lane)
        return Proposal(skill=self.id, **kw)
