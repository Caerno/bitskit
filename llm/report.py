"""Usage statistics from the index usage log (JSONL lines written by Index.search and MemoryTools turns).

    python -m bitskitten.llm.report usage.jsonl [more.jsonl] [--by session] [--since 2026-11-29] [--price 0.10 0.50]

summary(records) -> dict; render(dict) -> text. --price: per 1M input and output tokens, any currency, for an estimate."""
import argparse, json, re, statistics
from collections import Counter, defaultdict


def load(paths):
    out = []
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try: out.append(json.loads(line))
                    except json.JSONDecodeError: pass
    return out


def _med(xs): return statistics.median(xs) if xs else None


def _signals(r): return [str(x) for x in r.get("signals") or [] if x is not None]


def summary(records, price=None):
    """records: log dicts. Search lines (type "search", or no type: older logs), "turn" lines (LLM turns with memory tools),
    "step" lines (process steps) and "bot_turn" lines (the no-LLM bot) are counted apart."""
    s = [r for r in records if r.get("type", "search") == "search"]
    t = [r for r in records if r.get("type") == "turn"]
    st = [r for r in records if r.get("type") == "step"]
    bt = [r for r in records if r.get("type") == "bot_turn"]
    seen, repeats = defaultdict(set), 0
    for r in s:  # the same query text twice in one session (page 2 of it is not a repeat)
        q = re.sub(r"\s+", " ", (r.get("query") or "").lower()).strip()
        if not q or r.get("page", 1) != 1: continue
        repeats += q in seen[r.get("session")]; seen[r.get("session")].add(q)
    tok = [r["tokens_returned"] for r in s if isinstance(r.get("tokens_returned"), (int, float))]  # engines that do not count: left out
    out = {"searches": len(s), "sessions": len({r.get("session") for r in s}),
           "page2": sum(r.get("page") == 2 for r in s), "abstain": sum(bool(r.get("abstain")) for r in s),
           "empty": sum(not r.get("results") for r in s), "repeated_query": repeats if any(r.get("query") for r in s) else None,
           "results_per_search": _med([len(r.get("results") or []) for r in s]),
           "tokens_returned_sum": sum(tok) if tok else None, "tokens_returned_median": _med(tok), "tokens_counted": len(tok), "ms_median": _med([r.get("ms") or 0 for r in s]),
           "top_ids": Counter(x[1] for r in s for x in (r.get("results") or [])[:1]).most_common(5)}
    if t:
        n = len(t); S = lambda k: sum(r.get(k) or 0 for r in t)
        out["turns"] = {"n": n, "answered": sum(bool(r.get("answered")) for r in t), "cited_any": sum(bool(r.get("cited")) for r in t),
                        "llm_steps": S("llm_steps"), "llm_in": S("llm_in"), "llm_out": S("llm_out"), "llm_cache_read": S("llm_cache_read"),
                        "tool_calls": S("tool_calls"), "errors": S("errors"), "searches": S("searches"), "gets": S("gets"),
                        "remembered": S("remembered"), "records_shown": S("records_shown"), "searches_refused": S("searches_refused"), "repeats_skipped": S("repeats_skipped"),
                        "chars_returned": S("chars_returned"), "searches_per_turn": round(S("searches") / n, 2),
                        "llm_in_per_turn": round(S("llm_in") / n), "llm_out_per_turn": round(S("llm_out") / n)}
        if price:
            out["turns"]["cost"] = round(S("llm_in") / 1e6 * price[0] + S("llm_out") / 1e6 * price[1], 4)
    # all LLM tokens: every "step" line, plus "turn" lines not inside a process step (those carry the run id; the step holds
    # their tokens). Older logs without run ids: a session with step tokens drops its turn lines.
    legacy = defaultdict(int)
    for r in st:
        if "run" not in r: legacy[r.get("session")] += (r.get("llm_in") or 0) + (r.get("llm_out") or 0)
    tt = [r for r in t if not r.get("run") and not legacy.get(r.get("session"))]
    tin = sum(r.get("llm_in") or 0 for r in st + tt); tout = sum(r.get("llm_out") or 0 for r in st + tt)
    if st or t:
        out["llm_total"] = {"in": tin, "out": tout}
        if price: out["llm_total"]["cost"] = round(tin / 1e6 * price[0] + tout / 1e6 * price[1], 4)
    if st:
        S = lambda k: sum(r.get(k) or 0 for r in st)
        out["steps"] = {"n": len(st), "by": dict(Counter(r.get("by") for r in st)),
                        "processes": len({r.get("run") or (r.get("session"), r.get("process")) for r in st}),
                        "repeated_in_run": sum(c - 1 for c in Counter((r.get("run") or r.get("session"), r.get("node")) for r in st).values() if c > 1),
                        "outcomes": Counter(f"{r.get('name')} → {r.get('outcome')}" for r in st).most_common(8),
                        "llm_in": S("llm_in"), "llm_out": S("llm_out"), "llm_steps": S("llm_steps")}
    if bt:
        out["bot"] = {"turns": len(bt), "sessions": len({r.get("session") for r in bt}),
                      "actions": dict(Counter(r.get("action") for r in bt).most_common()),
                      "llm_down_turns": sum("llm_down" in _signals(r) for r in bt),
                      # a policy answered instead of a skill (_policy, emergency:<fn>, closed:<fn>); the banner alone is not one
                      "emergency_turns": sum(any(x == "_policy" or x.startswith(("emergency:", "closed:")) for x in _signals(r)) for r in bt)}
    return out


def render(d, title=None):
    L = [title] if title else []
    L.append(f"searches {d['searches']} in {d['sessions']} sessions; page 2: {d['page2']}; \"don't know\": {d['abstain']}; "
             f"empty: {d['empty']}" + (f"; same query again: {d['repeated_query']}" if d["repeated_query"] is not None else ""))
    if d["searches"]:
        n, c = d["searches"], d.get("tokens_counted", d["searches"])
        tok = (f"{d['tokens_returned_median']} tokens (sum {d['tokens_returned_sum']}" + (f", counted in {c} of {n} searches" if c < n else "") + ")"
               if c else "tokens not logged")
        L.append(f"returned per search: median {d['results_per_search']} records, {tok}; median {d['ms_median']} ms")
    t = d.get("turns")
    if t:
        L.append(f"turns with memory tools {t['n']}: answered {t['answered']}, cited a shown record {t['cited_any']}; tool calls {t['tool_calls']} "
                 f"(errors {t['errors']}), searches per turn {t['searches_per_turn']}, gets {t['gets']}, remembered {t['remembered']}")
        L.append(f"records shown {t['records_shown']}, repeats not resent {t['repeats_skipped']}, second searches in one turn refused "
                 f"{t['searches_refused']}, {t['chars_returned']} chars to the model")
        L.append(f"LLM in these turns: {t['llm_steps']} calls, in {t['llm_in']} (cache read {t['llm_cache_read']}), out {t['llm_out']} tokens; "
                 f"per turn in {t['llm_in_per_turn']}, out {t['llm_out_per_turn']}")
    lt = d.get("llm_total")
    if lt:
        L.append(f"LLM total: in {lt['in']}, out {lt['out']} tokens" + (f"; cost ≈ {lt['cost']}" if "cost" in lt else ""))
    s = d.get("steps")
    if s:
        L.append(f"process steps {s['n']} in {s['processes']} runs, by {s['by']}; same step again within a run: {s['repeated_in_run']}; "
                 f"LLM for steps: {s['llm_steps']} calls, in {s['llm_in']}, out {s['llm_out']}")
        L.append("  most frequent: " + "; ".join(f"{k} ×{v}" for k, v in s["outcomes"]))
    b = d.get("bot")
    if b:
        L.append(f"no-LLM bot turns {b['turns']} in {b['sessions']} sessions: {b['actions']}; with the LLM down {b['llm_down_turns']}, "
                 f"emergency policy applied in {b['emergency_turns']}")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("logs", nargs="+"); ap.add_argument("--by", choices=["session"]); ap.add_argument("--since")
    ap.add_argument("--price", nargs=2, type=float, metavar=("IN_PER_1M", "OUT_PER_1M"))
    a = ap.parse_args(argv)
    recs = [r for r in load(a.logs) if not a.since or (r.get("ts") or "") >= a.since]
    print(render(summary(recs, a.price), "all"))
    if a.by:
        groups = defaultdict(list)
        for r in recs: groups[r.get("session")].append(r)
        for k, g in sorted(groups.items(), key=lambda kv: str(kv[0])):
            print(); print(render(summary(g, a.price), f"session {k}"))


if __name__ == "__main__":
    main()
