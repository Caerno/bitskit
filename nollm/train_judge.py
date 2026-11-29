"""Обучить судью на разметке: python -m bitskitten.nollm.train_judge x.yaml labels.jsonl -o w.json
Формат разметки и признаки — bitskitten/nollm/judge.py."""
import argparse
import json
import sys

from .bot import Bot
from .judge import train


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bitskitten.nollm.train_judge")
    ap.add_argument("conf")
    ap.add_argument("labels")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args(argv)
    bot = Bot.from_yaml(a.conf, use_trained=False)
    with open(a.labels, encoding="utf-8") as fh:
        rows = [json.loads(x) for x in fh if x.strip()]
    model = train(bot, rows)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(model, fh, ensure_ascii=False, indent=1)
    print(f"обучено: {model['n_rows']} ходов, {model['n_candidates']} кандидатов → {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
