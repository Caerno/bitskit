"""Поговорить с ботом в терминале.
    python -m bitskitten.nollm.chat support.yaml            # LLM по конфигу (auto)
    python -m bitskitten.nollm.chat support.yaml --down     # аварийный режим: LLM лежит
Команды: /down, /up — переключить LLM; /state — показать состояние; /new — новый разговор."""
import json
import os
import sys

from .bot import Bot


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print(__doc__)
        return 2
    path = argv[0]
    if not os.path.exists(path):  # a bare name of a shipped example: support.yaml, sales.yaml, info.yaml, hr.yaml, psychologist.yaml
        path = os.path.join(os.path.dirname(__file__), "examples", path)
    bot = Bot.from_yaml(path)
    llm_up = False if "--down" in argv else (True if "--up" in argv else None)
    memory = None
    print(f"[{bot.name}] LLM: {'по конфигу' if llm_up is None else ('жива' if llm_up else 'лежит')}. /down /up /state /new")
    for line in sys.stdin:
        line = line.rstrip("\n")
        if line == "/down":
            llm_up = False
            continue
        if line == "/up":
            llm_up = True
            continue
        if line == "/new":
            memory = None
            continue
        if line == "/state":
            print(json.dumps(memory, ensure_ascii=False, indent=1))
            continue
        step = bot.turn(line, memory, llm_up)
        memory = step.memory
        print(f"< {step.text or '(передать LLM)'}\n  [{step.action}] {' '.join(step.signals)}"
              + (f" slots={step.slots}" if step.slots else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
