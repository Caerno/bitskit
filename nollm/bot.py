"""Бот без LLM в рантайме: навыки предлагают ход, судья выбирает, аварийная политика решает, что делать с функциями
LLM, когда она лежит. Состояние — JSON у вызывающего (бот без памяти между вызовами).

    bot = Bot.from_yaml("support.yaml")              # examples: bitskitten/nollm/examples/
    step = bot.turn("привет, как вернуть товар?", state=None)          # step.text, step.action, step.memory
    step = bot.turn("хочу оставить заявку", step.memory, llm_up=False)  # явный аварийный режим

Действия (step.action): answer | ask | offer | done | handoff (к человеку) | close (функция закрыта) |
llm (передать реплику LLM-боту — только когда LLM жива)."""
import copy
import json
import os
import time
from dataclasses import dataclass, field

from .._sink import emit
from .judge import Trained, choose
from .nlg import Renderer
from .skills.base import LANES, Ctx, Proposal
from .skills.catalog import CatalogSkill
from .skills.faq import FaqSkill
from .skills.form import FormSkill
from .skills.phrases import PhrasesSkill
from .skills.reflect import ReflectSkill
from .text import basic, segments, words, yes_no

TYPES = {s.type: s for s in (PhrasesSkill, FaqSkill, CatalogSkill, FormSkill, ReflectSkill)}
ACT_RANK = {"handoff": 6, "close": 5, "llm": 4, "ask": 3, "offer": 3, "done": 2, "answer": 1}
MAX_STATE = 64_000


@dataclass
class Step:
    text: str
    action: str = "answer"
    memory: dict = field(default_factory=dict)   # отдать в следующий turn()
    slots: dict = field(default_factory=dict)    # итог формы / выбранный вариант
    signals: list = field(default_factory=list)  # навыки, аварийный режим, form_done:<id> …
    body: str = None  # text без префиксов (баннер аварийного режима, приветствие); None = весь text

    @property
    def state(self):  # совместимость с bitskitten.qa.BotStep (там state — имя состояния)
        return self.action


class Health:
    """Размыкатель: N сбоев LLM подряд → считаем её лежащей cooldown секунд. Память процесса (у облачной функции —
    у экземпляра); общий для всех рубильник — файл switch_file или llm.mode в конфиге."""

    def __init__(self, failures=3, cooldown=60):
        self.failures, self.cooldown = int(failures), float(cooldown)
        self.n, self.open_until = 0, 0.0

    def ok(self, now=None):
        return (now or time.time()) >= self.open_until

    def report(self, ok, now=None):
        if ok:
            self.n = 0
            return
        self.n += 1
        if self.n >= self.failures:
            self.open_until = (now or time.time()) + self.cooldown
            self.n = 0


def _norm_policy(p, default="serve"):
    if p is None:
        return {"action": default}
    if isinstance(p, str):
        return {"action": p}
    return dict(p)


class Bot:
    def __init__(self, conf, base_dir=".", use_trained=True, log=None):
        self.conf = conf
        self.log = log  # JSONL path or callable: one "bot_turn" line per turn (python -m bitskitten.llm.report counts them)
        self.base_dir = base_dir
        b = conf.get("bot") or {}
        self.name = b.get("name", "bot")
        self.render = Renderer(conf.get("texts"), b.get("persona"))
        self.max_chars = int(b.get("max_chars", 1000))
        self.max_events = int(b.get("max_events", 40))
        self.lanes = dict(LANES)
        self.lanes.update(conf.get("lanes") or {})
        j = conf.get("judge") or {}
        self.interrupt_score = float(j.get("interrupt_score", 0.75))
        self.llm = dict(conf.get("llm") or {})
        self.llm.setdefault("mode", "auto")     # auto | up | down | none (LLM нет вовсе)
        self.llm.setdefault("order", "cascade")  # cascade: сначала мы | llm_first: сначала LLM
        c = self.llm.get("circuit") or {}
        self.health = Health(c.get("failures", 3), c.get("cooldown_s", 60))
        self.em = conf.get("emergency") or {}
        self.skills = []
        for s in conf.get("skills") or []:
            if s.get("type") not in TYPES:
                raise ValueError(f"неизвестный тип навыка: {s.get('type')!r} (есть: {', '.join(TYPES)})")
            self.skills.append(TYPES[s["type"]](dict(s), self))
        self.skill = {s.id: s for s in self.skills}
        if len(self.skill) != len(self.skills):
            raise ValueError("id навыков должны быть разными")
        self.forms = next((s for s in self.skills if s.type == "form"), None)
        self.trained = None
        if use_trained and j.get("weights"):
            path = os.path.join(base_dir, j["weights"])
            if os.path.exists(path):
                self.trained = Trained(path, j.get("threshold", 0.5))
        self._check()

    def _check(self):
        """Ссылки на формы из политик и навыков должны существовать — иначе ошибка на загрузке, а не в разговоре."""
        refs = []
        for pol in [self.em.get("unknown")] + list((self.em.get("functions") or {}).values()):
            p = _norm_policy(pol)
            if p.get("action") == "form":
                refs.append(p.get("form"))
        for s in self.skills:
            if s.conf.get("then_form"):
                refs.append(s.conf["then_form"])
            for it in (s.conf.get("intents") or {}).values():
                if it.get("form"):
                    refs.append(it["form"])
        known = set(self.forms.forms) if self.forms else set()
        bad = [r for r in refs if r not in known]
        if bad:
            raise ValueError(f"ссылка на несуществующую форму: {bad}")

    @classmethod
    def from_yaml(cls, path, **kw):
        from .._deps import need
        yaml = need("yaml", "Bot.from_yaml")
        with open(path, encoding="utf-8") as fh:
            conf = yaml.safe_load(fh)
        return cls(conf, base_dir=os.path.dirname(os.path.abspath(path)), **kw)

    def load_items(self, conf, key):
        if conf.get(key) is not None:
            return [dict(x) for x in conf[key]]
        path = conf.get(key + "_file")
        if not path:
            return []
        path = os.path.join(self.base_dir, path)
        with open(path, encoding="utf-8") as fh:
            if path.endswith(".jsonl"):
                return [json.loads(x) for x in fh if x.strip()]
            if path.endswith(".json"):
                return json.load(fh)
            from .._deps import need
            return need("yaml", "a YAML items file").safe_load(fh)

    # ---- LLM жива?
    def switch_path(self, sw):
        """a relative switch_file is next to the config; for a config inside the installed package (the examples) it is in
        the current directory, since site-packages is no place for an operator's flag"""
        if os.path.isabs(sw): return sw
        pkg = os.path.dirname(os.path.abspath(__file__))
        inside = os.path.commonpath([pkg, os.path.abspath(self.base_dir)]) == pkg
        return os.path.join(os.getcwd() if inside else self.base_dir, sw)

    def llm_status(self, llm_up=None):
        if llm_up is not None:
            return bool(llm_up)
        mode = self.llm["mode"]
        if mode in ("up", "down", "none"):
            return mode == "up"
        sw = self.llm.get("switch_file")
        if sw and os.path.exists(self.switch_path(sw)):
            return False
        return self.health.ok()

    # ---- состояние (от клиента — недоверенное)
    def sane(self, state):
        if isinstance(state, (str, bytes)):
            if len(state) > MAX_STATE:
                state = None
            else:
                try:
                    state = json.loads(state)
                except Exception:  # noqa: BLE001 — любое кривое состояние = новый разговор
                    state = None
        try:
            if not isinstance(state, dict) or len(json.dumps(state, ensure_ascii=False)) > MAX_STATE:
                state = {}
        except Exception:  # noqa: BLE001 — циклы, глубина, не-JSON
            state = {}
        n = state.get("n")
        st = {"n": n if isinstance(n, int) and 0 <= n < 10**6 else 0,
              "focus": state.get("focus") if state.get("focus") in self.skill else None,
              "last": state.get("last")[:200] if isinstance(state.get("last"), str) else "",
              "unk": state.get("unk") if isinstance(state.get("unk"), int) and 0 <= state.get("unk") < 100 else 0,
              "pending": state.get("pending") if state.get("pending") in ("handoff",) else None,
              "banner": bool(state.get("banner")), "sk": {}, "ev": []}
        sk = state.get("sk") if isinstance(state.get("sk"), dict) else {}
        for s in self.skills:
            try:
                st["sk"][s.id] = s.sane(copy.deepcopy(sk.get(s.id)) if isinstance(sk.get(s.id), dict) else {})
            except Exception:  # noqa: BLE001
                st["sk"][s.id] = {}
        ev = state.get("ev") if isinstance(state.get("ev"), list) else []
        st["ev"] = [e for e in ev[-self.max_events:] if isinstance(e, list) and len(e) == 4
                    and all(isinstance(x, (str, int, type(None))) for x in e)]
        return st

    # ---- ход
    def _ctx(self, text, st, up, nseg=1):
        return Ctx(text, up, st["n"], st["focus"], self.render, nseg)

    def _propose(self, ctx, st):
        out = []
        for s in self.skills:
            if not s.active(ctx.llm_up):
                continue
            try:
                p = s.propose(ctx, copy.deepcopy(st["sk"].get(s.id, {})))
            except Exception:  # noqa: BLE001 — сломанный навык (кривые данные) молчит, бот отвечает остальными
                p = None
            if p is not None:
                out.append(p)
        return out

    def critical(self, text, state=None):
        """Есть ли в реплике ход критической полосы (кризис) — шлюз проверяет это до LLM."""
        return any(p.stop or p.lane >= self.lanes["critical"] for p, _ in self.candidates(text, state, True)
                   if p.score >= self.skill[p.skill].min_score)

    def candidates(self, text, state=None, llm_up=None):
        st = self.sane(state)
        ctx = self._ctx((text or "")[:self.max_chars], st, self.llm_status(llm_up))
        return [(p, ctx) for p in self._propose(ctx, st)]

    def _policy_for(self, p, up):
        fn = p.function or p.skill
        funcs = self.em.get("functions") or {}
        if p.act == "llm":
            if up:
                return None
            return _norm_policy(funcs.get(fn) or self.em.get("llm_functions"), "close")
        if up:
            return None
        pol = funcs.get(fn)
        if pol is None and self.forms and fn in self.forms.forms:
            pol = self.forms.forms[fn].get("on_llm_down")
        if pol is None and p.skill in self.skill:
            pol = self.skill[p.skill].on_llm_down
        pol = _norm_policy(pol)
        return None if pol["action"] == "serve" else pol

    def _terminal(self, pol, ctx, st, fn):
        """Исход по политике: close | handoff | text | form."""
        a = pol.get("action", "close")
        text = ctx.fill(pol["text"]) if pol.get("text") else ""
        if a == "form" and self.forms and pol.get("form") in self.forms.forms:
            p = self.forms.start(ctx, pol["form"])
            p.text = (text + "\n" + p.text).strip() if text else p.text
            p.function = pol["form"]
            p.signals = p.signals + ["emergency:" + fn]
            return p
        if a == "handoff":
            return Proposal(skill="_policy", text=text or ctx.say("handoff"), act="handoff", key=fn, score=1.0,
                            signals=["emergency:" + fn])
        if a == "text":
            return Proposal(skill="_policy", text=text or ctx.say("unknown"), act="answer", key=fn, score=1.0,
                            signals=["emergency:" + fn])
        return Proposal(skill="_policy", text=text or ctx.say("closed"), act="close", key=fn, score=1.0,
                        signals=["closed:" + fn])

    def _apply(self, st, p, ctx):
        """Ход выбран: состояние навыка, фокус, цепочка в форму, журнал. Возвращает список ходов (с цепочкой)."""
        out = [p]
        if p.skill in self.skill:
            if p.state is not None:
                st["sk"][p.skill] = p.state
            if p.focus:
                st["focus"] = p.skill
            elif st["focus"] == p.skill:
                st["focus"] = None
        if p.chain and self.forms:
            fid, prefill = p.chain
            q = self.forms.start(self._ctx(ctx.text, st, ctx.llm_up), fid, prefill)
            pol = self._policy_for(q, ctx.llm_up)
            if pol is not None:
                q = self._terminal(pol, ctx, st, fid)
            out += self._apply(st, q, ctx)
        st["ev"].append([st["n"], p.act, p.skill, (p.key or "")[:60]])
        return out

    def _decide(self, ctx, st):
        """(ход, приставка). Приставка (приветствие) вырезается из реплики до того, как её увидят остальные."""
        pre = None
        for s in self.skills:
            if s.type == "phrases" and s.active(ctx.llm_up):
                r = s.split_prefix(ctx)
                if r:
                    pre, rest = r
                    if not words(rest):
                        return pre, None
                    ctx = self._ctx(rest, st, ctx.llm_up, ctx.segments_n)
                    break
        props = [p for p in self._propose(ctx, st) if not (pre and p.prefix)]
        return choose(props, ctx, self), pre

    def turn(self, text, state=None, llm_up=None, session=None):
        step = self._turn(text, state, llm_up)
        self.log_turn(step, session)
        return step

    def log_turn(self, step, session=None):
        """the bot_turn usage-log line of one reply (Gateway writes one per reply, whoever answered)"""
        if self.log:
            emit(self.log, {"type": "bot_turn", "bot": self.name, "session": session, "action": step.action,
                            "signals": [str(x) for x in step.signals], "slots": sorted(step.slots)})

    def _turn(self, text, state=None, llm_up=None):
        text = (text if isinstance(text, str) else "")[:self.max_chars]
        st = self.sane(state)
        up = self.llm_status(llm_up)
        st["n"] += 1
        norm = basic(text)
        ctx = self._ctx(text, st, up)
        parts, signals, slots = [], [], {}
        if not up and self.llm["mode"] != "none" and not st["banner"]:
            banner = self.em.get("banner", self.render.texts.get("banner"))
            if banner:
                parts.append(Proposal(skill="_banner", text=ctx.fill(banner), act="answer", prefix=True))
            st["banner"] = True
            signals.append("emergency")
        elif up:
            st["banner"] = False
        if not up and self.llm["mode"] != "none":
            signals.append("llm_down")

        # отложенный вопрос «позвать сотрудника?»
        if st["pending"] == "handoff":
            st["pending"] = None
            yn = yes_no(text)
            if yn == "yes":
                return self._finish(st, parts + [Proposal(skill="_irritation", text=ctx.say("handoff"),
                                                          act="handoff", key="irritation")], norm, signals, slots)

        chosen, prefix = self._decide(ctx, st)
        segs = segments(text)
        critical = chosen is not None and (chosen.stop or chosen.lane >= self.lanes["critical"])
        if len(segs) > 1 and st["focus"] is None and not critical:
            seg_out = self._by_segments(segs, st, up, whole_answered=chosen is not None)
            if seg_out is not None:
                st2, outs = seg_out
                st.clear()
                st.update(st2)
                return self._finish(st, parts + outs, norm, signals, slots)

        if chosen is None and prefix is not None:
            parts.append(prefix)
        if chosen is None:
            bot_answered = bool(st["ev"]) and st["ev"][-1][2] != "_cascade"  # повтор считаем, если отвечали мы
            if st["last"] == norm and norm and bot_answered or st["unk"] >= 1:
                st["unk"] = 0
                st["pending"] = "handoff"
                p = Proposal(skill="_irritation", text=ctx.say("irritation"), act="ask", key="irritation")
            elif up:
                p = Proposal(skill="_cascade", text="", act="llm", key="nobody")
            else:
                p = self._terminal(_norm_policy(self.em.get("unknown"), "text"), ctx, st, "unknown")
                st["unk"] += 1
            out = self._apply(st, p, ctx)
            return self._finish(st, parts + out, norm, signals, slots)
        st["unk"] = 0
        if chosen.prefix:  # только приветствие и т. п.
            return self._finish(st, parts + self._apply(st, chosen, ctx), norm, signals, slots)
        if prefix is not None:
            parts.append(prefix)
        focus_before = st["focus"]
        pol = self._policy_for(chosen, up)
        if pol is not None:
            chosen = self._terminal(pol, ctx, st, chosen.function or chosen.skill)
        out = self._apply(st, chosen, ctx)
        # перебили вопрос навыка, держащего фокус: напомнить его вопрос
        if focus_before and st["focus"] == focus_before and chosen.skill != focus_before \
                and chosen.act in ("answer", "done"):
            r = self.skill[focus_before].resume(ctx, st["sk"].get(focus_before, {}))
            if r:
                out.append(Proposal(skill=focus_before, text=r, act="ask", key="resume"))
        return self._finish(st, parts + out, norm, signals, slots)

    def _by_segments(self, segs, st, up, whole_answered=False):
        """Смешанная реплика: каждый кусок — свой ход. Годится, если хотя бы два куска получили разные ответы
        (или целиком никто не ответил, а куском — кто-то). Когда LLM жива, а кусок без ответа — вся реплика ей."""
        st2 = copy.deepcopy(st)
        outs, seen, missed = [], set(), 0
        for seg in segs[:6]:
            c = self._ctx(seg, st2, up, len(segs))
            p, pre = self._decide(c, st2)
            if pre is not None and (pre.skill, pre.key) not in seen:
                seen.add((pre.skill, pre.key))
                outs.append(pre)
            if p is None or p.act == "llm":
                missed += int(len(c.content) >= 1)
                continue
            k = (p.skill, p.key)
            if k in seen:
                continue
            seen.add(k)
            pol = self._policy_for(p, up)
            if pol is not None:
                p = self._terminal(pol, c, st2, p.function or p.skill)
            outs += self._apply(st2, p, c)
        real = [p for p in outs if not p.prefix]
        if not real or (whole_answered and len(real) < 2):
            return None
        if missed:
            if up:
                return None
            outs.append(Proposal(skill="_seg", text=self._ctx("", st2, up).say("unknown_part"), act="answer"))
        return st2, sorted(outs, key=lambda p: not p.prefix)

    def _finish(self, st, outs, norm, signals, slots):
        texts, act, sig = [], "answer", list(signals)
        for p in outs:
            if p.text:
                texts.append(p.text)
            if not p.prefix and ACT_RANK.get(p.act, 0) >= ACT_RANK.get(act, 0):
                act = p.act
            slots.update(p.slots or {})
            sig += [s for s in [p.skill] + list(p.signals or []) if s not in sig]
        if act == "llm":
            texts = [t for t in texts if t]  # префиксы (баннер не нужен — LLM жива) остаются, если есть
        st["last"] = norm[:200]
        st["ev"] = st["ev"][-self.max_events:]
        body = "\n".join(p.text for p in outs if p.text and not p.prefix).strip()
        return Step(text="\n".join(texts).strip(), action=act, memory=st, slots=slots, signals=sig, body=body)


class Session:
    """Держит состояние сам: bot = Session(Bot.from_yaml(...)); bot("привет") — для bitskitten.qa и чата."""

    def __init__(self, bot, llm_up=None, session=None):
        self.bot, self.memory, self.llm_up, self.session = bot, None, llm_up, session

    def __call__(self, text):
        step = self.bot.turn(text, self.memory, self.llm_up, self.session)
        self.memory = step.memory
        return step
