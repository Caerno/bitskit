"""Судья-диспетчер (вариант В). По умолчанию — полосы приоритета; если в конфиге есть веса обученного судьи —
логистическая регрессия по признакам кандидатов. Обучение — stdlib, на разметке «какой навык должен был ответить».

Разметка (jsonl): {"turns": ["привет", "хочу оставить заявку"], "gold": "forms"}   # gold: id навыка или "none"
Признаки кандидата: навык, тип, полоса, уверенность, вопрос ли реплика, держит ли навык фокус, перебивает ли чужой.

    python -m bitskitten.nollm.train_judge support.yaml labels.jsonl -o support.judge.json
"""
import json
import math


def features(p, ctx, skill_type):
    f = {"bias": 1.0, "score": p.score, f"skill={p.skill}": 1.0, f"type={skill_type}": 1.0,
         f"lane={p.lane}": 1.0, f"act={p.act}": 1.0}
    if ctx.is_q:
        f["is_q"] = 1.0
        f[f"is_q*type={skill_type}"] = 1.0
    if ctx.focus and ctx.focus == p.skill:
        f["focus_own"] = 1.0
    elif ctx.focus:
        f["focus_other"] = 1.0
    if p.focus_answer:
        f["focus_answer"] = 1.0
    return f


def sigmoid(z):
    return 1 / (1 + math.exp(-max(-30, min(30, z))))


class Trained:
    def __init__(self, path, threshold=0.5):
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        self.w = d["w"]
        self.threshold = float(d.get("threshold", threshold))

    def prob(self, feats):
        return sigmoid(sum(self.w.get(k, 0.0) * v for k, v in feats.items()))


def choose_lanes(props, ctx, bot):
    """Полосы: критичное → ответ на вопрос держащего фокус (если не перебит уверенным вопросом) → лучший по
    (полоса, уверенность) среди прошедших порог навыка."""
    ok = [p for p in props if p.score >= bot.skill[p.skill].min_score]
    if not ok:
        return None
    crit = [p for p in ok if p.stop or p.lane >= bot.lanes["critical"]]
    if crit:
        return max(crit, key=lambda p: (p.lane, p.score))
    own = next((p for p in ok if p.skill == ctx.focus and p.focus_answer), None)
    others = [p for p in ok if p.skill != ctx.focus and not p.prefix]
    if own is not None:
        rival = max(others, key=lambda p: (p.lane, p.score), default=None)
        if rival and rival.lane >= bot.lanes["control"]:
            return rival
        if rival and ctx.is_q and own.score < 0.9 and rival.score >= bot.interrupt_score:
            return rival
        if own.score >= 0.5:
            return own
    return max(ok, key=lambda p: (p.lane, p.score, not p.prefix))


def choose(props, ctx, bot):
    if bot.trained is None:
        return choose_lanes(props, ctx, bot)
    crit = [p for p in props if p.stop or p.lane >= bot.lanes["critical"]]
    if crit:
        return max(crit, key=lambda p: (p.lane, p.score))
    scored = [(bot.trained.prob(features(p, ctx, bot.skill[p.skill].type)), p) for p in props if not p.prefix]
    best = max(scored, key=lambda x: x[0], default=(0, None))
    if best[1] is not None and best[0] >= bot.trained.threshold:
        return best[1]
    pre = [p for p in props if p.prefix and p.score >= bot.skill[p.skill].min_score]
    return pre[0] if pre else None


def train(bot, rows, epochs=200, lr=0.3, l2=1e-3):
    """rows: [{"turns": [...], "gold": skill_id|"none"}]. Последний ход — размеченный, предыдущие задают состояние."""
    data = []
    for r in rows:
        state = None
        for t in r["turns"][:-1]:
            state = bot.turn(t, state).memory
        for p, ctx in bot.candidates(r["turns"][-1], state):
            data.append((features(p, ctx, bot.skill[p.skill].type), 1.0 if p.skill == r["gold"] else 0.0))
    w = {}
    for _ in range(epochs):
        for f, y in data:
            g = sigmoid(sum(w.get(k, 0.0) * v for k, v in f.items())) - y
            for k, v in f.items():
                w[k] = w.get(k, 0.0) - lr * (g * v + l2 * w.get(k, 0.0))
    return {"w": w, "threshold": 0.5, "n_rows": len(rows), "n_candidates": len(data)}
