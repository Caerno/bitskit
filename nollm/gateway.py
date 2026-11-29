"""Шлюз «LLM-бот + бот без LLM»: кто отвечает и что делать, когда LLM не отвечает.

    gw = Gateway(Bot.from_yaml("support.yaml"), llm_fn=my_llm, timeout=8)
    step = gw("как вернуть товар?", memory)     # step.action == "llm_answer", если ответила LLM

llm_fn(text, memory) -> str; исключение, таймаут или пустой ответ = сбой (идёт в счётчик размыкателя).
Порядок — llm.order в конфиге:
  cascade   — сначала бот без LLM; чего он не берёт (action == "llm") — LLM; LLM упала — аварийная политика;
  llm_first — сначала LLM; упала или размыкатель открыт — бот без LLM в аварийном режиме.
Ход критической полосы (кризис) отвечает бот без LLM при любом порядке."""
import concurrent.futures as cf

from .bot import Step


class Gateway:
    def __init__(self, bot, llm_fn, timeout=None):
        self.bot, self.llm_fn = bot, llm_fn
        self.timeout = float(timeout or bot.llm.get("timeout_s", 8))
        self.pool = cf.ThreadPoolExecutor(max_workers=4)

    def _llm(self, text, memory):
        fut = self.pool.submit(self.llm_fn, text, memory)
        try:
            r = fut.result(timeout=self.timeout)
            ok = isinstance(r, str) and r.strip() != ""
        except Exception:  # noqa: BLE001 — любой сбой LLM = сбой
            r, ok = None, False
        self.bot.health.report(ok)
        return r if ok else None

    def __call__(self, text, memory=None, session=None):
        """one reply and one bot_turn log line, whoever answered"""
        step = self._reply(text, memory)
        self.bot.log_turn(step, session)
        return step

    def _reply(self, text, memory):
        up = self.bot.llm_status()
        if up and self.bot.llm["order"] == "llm_first" and not self.bot.critical(text, memory):
            r = self._llm(text, memory)
            if r is not None:
                st = self.bot.sane(memory)
                st["n"] += 1
                st["ev"].append([st["n"], "llm_answer", "_llm", ""])
                return Step(text=r, action="llm_answer", memory=st, signals=["_llm"])
            up = False
        step = self.bot._turn(text, memory, llm_up=up)
        if step.action != "llm":
            return step
        r = self._llm(text, memory)
        if r is not None:
            return Step(text=(step.text + "\n" + r).strip() if step.text else r, action="llm_answer",
                        memory=step.memory, slots=step.slots, signals=step.signals + ["_llm"])
        return self.bot._turn(text, memory, llm_up=False)  # тот же ход заново, уже в аварийном режиме
