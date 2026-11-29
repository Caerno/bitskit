"""Подборщик (вариант А): каталог вариантов с атрибутами; условия из реплик сужают список.
Мало вариантов — предложить; много — спросить атрибут с наибольшим выигрышем информации × вероятность ответа;
ноль — найти наименьший набор несовместных условий (QuickXPlain) и предложить снять одно.

title: подбор
triggers: [подобрать, подберите, какие есть]
attributes:
  city:  {type: enum, ask: "В каком городе?", answerability: 0.95,
          values: {msk: {name: Москва, aliases: [мск]}, spb: {name: Санкт-Петербург, aliases: [спб, питер]}}}
  price: {type: number, ask: "Какой бюджет?", cues: [руб, бюджет, стоит, цена], default_number: true, name: цена}
items: [{id: a1, name: ..., city: msk, price: 90000}, ...]     # или items_file
item_text: "{name} — {price} ₽"
show: 3
then_form: lead            # выбранный вариант → начать форму (prefill item=название)
Значение атрибута у варианта может быть списком (несколько значений)."""
import collections
import math

from ..text import STEM, find_phrase, neg_at, numbers, ordinal, phrase_stems, words, yes_no
from .base import Skill

DONT_CARE = ["не важно", "неважно", "без разницы", "любой", "любая", "любое", "все равно", "не принципиально"]
RESET = ["заново", "сначала", "сбросить", "начать сначала", "другой подбор"]


def holds(item, cond):
    attr, op, val, neg = cond
    x = item.get(attr)
    if op == "eq":
        ok = val in x if isinstance(x, list) else x == val
    elif op == "in":
        ok = bool(set(x) & set(val)) if isinstance(x, list) else x in val
    elif x is None:
        ok = False
    elif op == "le":
        ok = float(x) <= float(val)
    elif op == "ge":
        ok = float(x) >= float(val)
    else:
        ok = False
    return ok != bool(neg)


def filt(items, conds):
    return [it for it in items if all(holds(it, c) for c in conds)]


def quickxplain(items, conds):
    """Минимальный набор условий, вместе невыполнимый (Junker 2004)."""
    def consistent(cs):
        return any(all(holds(it, c) for c in cs) for it in items)
    if consistent(conds) or not conds:
        return []

    def qx(b, d, cs):
        if d and not consistent(b):
            return []
        if len(cs) == 1:
            return cs
        k = len(cs) // 2
        c1, c2 = cs[:k], cs[k:]
        d2 = qx(b + c1, c1, c2)
        d1 = qx(b + d2, d2, c1)
        return d1 + d2
    return qx([], [], conds)


def entropy(counter):
    n = sum(counter.values())
    return -sum(v / n * math.log2(v / n) for v in counter.values() if v)


class CatalogSkill(Skill):
    type = "catalog"

    def __init__(self, conf, bot):
        super().__init__(conf, bot)
        self.items = bot.load_items(conf, "items")
        for i, it in enumerate(self.items):
            it.setdefault("id", f"i{i}")
        self.attrs = conf.get("attributes") or {}
        self.triggers = [phrase_stems(p) for p in conf.get("triggers", [])]
        self.dont_care = [phrase_stems(p) for p in conf.get("dont_care", DONT_CARE)]
        self.reset = [phrase_stems(p) for p in conf.get("reset", RESET)]
        self.show = int(conf.get("show", 3))
        self.vals = {}  # attr -> [(phrase_stems, value)]
        for a, spec in self.attrs.items():
            if spec.get("type", "enum") == "enum":
                L = []
                for v, vs in (spec.get("values") or {}).items():
                    vs = vs or {}
                    for p in [vs.get("name", v)] + list(vs.get("aliases", [])):
                        L.append((phrase_stems(str(p)), v))
                self.vals[a] = sorted(L, key=lambda x: -len(x[0]))
        self.cues = {a: [phrase_stems(c) for c in spec.get("cues", [])] for a, spec in self.attrs.items()
                     if spec.get("type") == "number"}
        self.default_num = next((a for a, s in self.attrs.items() if s.get("type") == "number" and s.get("default_number")),
                                None)

    def sane(self, sst):
        sst = sst if isinstance(sst, dict) else {}
        conds = []
        for c in (sst.get("conds") or [])[:20]:
            if isinstance(c, list) and len(c) == 4 and c[0] in self.attrs and self._valid(c[1], c[2]):
                conds.append([c[0], c[1], c[2], bool(c[3])])
        sst["conds"] = conds
        ids = {it["id"] for it in self.items}
        sst["offered"] = [i for i in (sst.get("offered") or [])[:10] if i in ids]
        sst["skip"] = [a for a in (sst.get("skip") or [])[:20] if a in self.attrs]
        if sst.get("asked") not in self.attrs:
            sst["asked"] = None
        rel = sst.get("relax")
        sst["relax"] = rel if isinstance(rel, list) and len(rel) == 4 and rel in conds else None
        return sst

    @staticmethod
    def _valid(op, v):
        scalar = (str, int, float)
        if op == "eq":
            return isinstance(v, scalar)
        if op == "in":
            return isinstance(v, list) and len(v) <= 20 and all(isinstance(x, scalar) for x in v)
        if op in ("le", "ge"):
            return isinstance(v, (int, float)) and not isinstance(v, bool)
        return False

    # ---- извлечение условий
    def extract(self, ctx):
        st, found = ctx.st, []
        for a, L in self.vals.items():
            used = set()
            for ph, v in L:
                i = find_phrase(st, ph)
                if i >= 0 and not used & set(range(i, i + len(ph))):
                    used |= set(range(i, i + len(ph)))
                    found.append([a, "eq", v, neg_at(st, i)])
        by = {}
        for c in found:  # «альфа или бета», «в субботу и воскресенье» — несколько значений одного атрибута = ИЛИ
            if not c[3]:
                by.setdefault(c[0], []).append(c)
        for a, cs in by.items():
            if len(cs) > 1:
                found = [c for c in found if c not in cs] + [[a, "in", sorted({c[2] for c in cs}), False]]
        nums = numbers(ctx.text)
        for val, bound, pos in nums:
            attr = None
            before = STEM(words(ctx.text[:pos]))[-3:]
            after = STEM(words(ctx.text[pos:]))[:4]
            for a, cues in self.cues.items():
                if any(find_phrase(before + after, c) >= 0 for c in cues if c):
                    attr = a
                    break
            attr = attr or self.default_num
            if attr:
                found.append([attr, bound if bound != "eq" else self.attrs[attr].get("bare", "le"), val, False])
        return found

    def _has(self, ctx, phrases):
        return any(p and find_phrase(ctx.st, p) >= 0 for p in phrases)

    def item_line(self, ctx, it):
        tpl = self.conf.get("item_text", "{name}")
        return ctx.fill(tpl, **{k: (self.value_name(k, v) if k in self.attrs else v) for k, v in it.items()})

    def value_name(self, a, v):
        vs = (self.attrs.get(a, {}).get("values") or {})
        if isinstance(v, list):
            return ", ".join(self.value_name(a, x) for x in v)
        return (vs.get(v) or {}).get("name", v) if isinstance(vs.get(v), dict) else v

    def cond_text(self, c):
        a, op, v, neg = c
        name = self.attrs[a].get("name", a)
        if op == "eq":
            return ("не " if neg else "") + str(self.value_name(a, v))
        if op == "in":
            return " или ".join(str(self.value_name(a, x)) for x in v)
        return f"{name} {'до' if op == 'le' else 'от'} {v}"

    # ---- ход
    def propose(self, ctx, sst):
        focus = ctx.focus == self.id
        sst = dict(sst)
        conds = [list(c) for c in sst.get("conds", [])]
        if focus and sst.get("offered"):  # выбор из предложенного
            k = ordinal(ctx.text)
            pick = None
            if k:
                k = k - 1 if k > 0 else len(sst["offered"]) - 1
                if 0 <= k < len(sst["offered"]):
                    pick = sst["offered"][k]
            else:
                st = set(STEM(words(ctx.text)))
                best = max(((len(st & set(STEM(words(it["name"])))), it["id"]) for it in self.items
                            if it["id"] in sst["offered"]), default=(0, None))
                if best[0] >= 1 and not self.extract(ctx):
                    pick = best[1]
            if pick:
                it = next(x for x in self.items if x["id"] == pick)
                p = self.P(text=ctx.say("cat_picked", item=self.item_line(ctx, it)), score=1.0, key=pick,
                           state={}, focus_answer=True, lane=self.bot.lanes["active"], slots={"item": it["id"]},
                           signals=[f"picked:{pick}"])
                if self.conf.get("then_form"):
                    p.chain = (self.conf["then_form"], {"item": it.get("name", pick)})
                return p
        if focus and sst.get("relax"):
            yn = yes_no(ctx.text)
            if yn == "yes":
                conds = [c for c in conds if c != sst["relax"]]
                return self.step(ctx, sst, conds, 1.0, answered=True)
            if yn == "no":
                return self.step(ctx, {}, [], 1.0, answered=True, prefix=ctx.say("cat_reset"))
        if self._has(ctx, self.reset) and (focus or conds):
            return self.step(ctx, {}, [], 0.9, prefix=ctx.say("cat_reset"))
        new = self.extract(ctx)
        trig = self._has(ctx, self.triggers)
        asked = sst.get("asked")
        if focus and asked and not new and self._has(ctx, self.dont_care):
            sst["skip"] = sorted(set(sst.get("skip", [])) | {asked})
            return self.step(ctx, sst, conds, 1.0, answered=True)
        if not (new or trig or focus):
            return None
        for c in new:  # условие на тот же атрибут заменяет старое (кроме «не …» по перечню)
            if c[1] in ("eq", "in") and not c[3] and self.attrs[c[0]].get("multi") is not True:
                conds = [x for x in conds if not (x[0] == c[0] and x[1] in ("eq", "in") and not x[3])]
            if c[1] in ("le", "ge"):
                conds = [x for x in conds if not (x[0] == c[0] and x[1] == c[1])]
            if c not in conds:
                conds.append(c)
        if focus and not new and not trig:
            # вопрос остался без ответа: не переспрашивать по кругу, но отдать ход другим навыкам
            if asked:
                sst["skip"] = sorted(set(sst.get("skip", [])) | {asked})
            p = self.step(ctx, sst, conds, 0.3, answered=True)
            return p
        score = 0.9 if new else 0.8
        return self.step(ctx, sst, conds, score, answered=focus and bool(new))

    def step(self, ctx, sst, conds, score, answered=False, prefix=""):
        sst = {"conds": conds, "skip": sst.get("skip", []), "offered": [], "asked": None, "relax": None}
        hit = filt(self.items, conds)
        lane = self.bot.lanes["active"] if answered else self.lane
        pre = (prefix + " ") if prefix else ""
        if not hit:
            conflict = quickxplain(self.items, conds) or conds
            msg = ctx.say("cat_none", what=", ".join(self.cond_text(c) for c in conflict))
            best = max(((len(filt(self.items, [x for x in conds if x is not c])), c) for c in conflict),
                       key=lambda x: x[0], default=(0, None))
            if best[0]:
                msg += " " + ctx.say("cat_relax", what=self.cond_text(best[1]), n=best[0])
                sst["relax"] = best[1]
            return self.P(text=pre + msg, score=score, act="ask", key="none", state=sst, focus=True,
                          lane=lane, focus_answer=answered)
        if len(hit) <= self.show:
            sst["offered"] = [it["id"] for it in hit]
            lines = "\n".join(f"{i}. {self.item_line(ctx, it)}" for i, it in enumerate(hit, 1))
            return self.P(text=pre + ctx.say("cat_offer", n=len(hit)) + "\n" + lines, score=score, act="offer",
                          key="offer", state=sst, focus=True, lane=lane, focus_answer=answered)
        known = {c[0] for c in conds}
        cand = [a for a, s in self.attrs.items() if s.get("ask") and a not in known and a not in sst["skip"]]
        best = None
        for a in cand:
            spec = self.attrs[a]
            if spec.get("type") == "number":
                vals = collections.Counter(None if it.get(a) is None else round(float(it[a]), -3) for it in hit)
            else:
                vals = collections.Counter(tuple(it[a]) if isinstance(it.get(a), list) else it.get(a) for it in hit)
            h = entropy(vals)
            u = h * float(spec.get("answerability", 0.8)) - float(spec.get("cost", 0))
            if h > 0 and (best is None or u > best[1]):
                best = (a, u)
        if best is None:
            sst["offered"] = [it["id"] for it in hit[:self.show]]
            lines = "\n".join(f"{i}. {self.item_line(ctx, it)}" for i, it in enumerate(hit[:self.show], 1))
            return self.P(text=pre + ctx.say("cat_offer_first", n=len(hit)) + "\n" + lines, score=score,
                          act="offer", key="offer", state=sst, focus=True, lane=lane, focus_answer=answered)
        sst["asked"] = best[0]
        spec = self.attrs[best[0]]
        q = ctx.fill(spec["ask"], n=len(hit))
        if spec.get("type", "enum") == "enum" and spec.get("show_values", True):
            present = []
            for it in hit:
                for v in (it.get(best[0]) if isinstance(it.get(best[0]), list) else [it.get(best[0])]):
                    if v is not None and v not in present:
                        present.append(v)
            q += " (" + ", ".join(str(self.value_name(best[0], v)) for v in present[:6]) + ")"
        return self.P(text=pre + q, score=score, act="ask", key="ask:" + best[0], state=sst, focus=True, lane=lane,
                      focus_answer=answered)

    def resume(self, ctx, sst):
        a = sst.get("asked")
        if a and self.attrs.get(a, {}).get("ask"):
            return ctx.say("resume", title=self.conf.get("title", "подбору"), ask=ctx.fill(self.attrs[a]["ask"]))
        return None
