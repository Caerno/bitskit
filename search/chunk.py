"""Chunker for agent-memory records. Form is decided per block, not per record (agent notes mix prose, code and tables);
markdown/TSV tables only; table rows rendered "Column: value" with the header; never cut mid-line; code fences kept whole when they fit;
a short record is one chunk; later chunks get the record's first line (title) as a prefix. Size = encoder window, counted in encoder tokens.

chunk(text, ntok, limit=254) -> list[str]; ntok(str) -> int (token count without special tokens)."""
import re
from itertools import zip_longest

HEAD = re.compile(r"^#{1,6}\s+\S")
FENCE = re.compile(r"^\s*```")
SENT = re.compile(r"(?<=[.!?;])\s+(?=\S)")


def _md_row(line):
    s = line.strip()
    return s.startswith("|") and "|" in s[1:]


def _cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _tsv(lines):
    """>= 3 lines of the same >= 2 tab-separated cells, none tab-indented (tab-indented code and logs are not tables)"""
    n = {len(x.split("\t")) for x in lines}
    return len(lines) >= 3 and len(n) == 1 and n.pop() >= 2 and not any(x.startswith("\t") or not x.strip() for x in lines)


def _blocks(text):
    """-> list of (kind, text): kind in head|code|table|para. Blank lines separate paragraphs; fences and tables are atomic."""
    lines = text.splitlines()
    out, buf, i = [], [], 0

    def flush():
        if buf and any(x.strip() for x in buf):
            out.append(("para", "\n".join(buf).strip()))
        buf.clear()

    while i < len(lines):
        ln = lines[i]
        if FENCE.match(ln):
            flush(); j = i + 1
            while j < len(lines) and not FENCE.match(lines[j]):
                j += 1
            out.append(("code", "\n".join(lines[i:j + 1]))); i = j + 1; continue
        if _md_row(ln) and i + 1 < len(lines) and _md_row(lines[i + 1]):
            flush(); j = i
            while j < len(lines) and _md_row(lines[j]):
                j += 1
            out.append(("table", "\n".join(lines[i:j]))); i = j; continue
        if "\t" in ln and _tsv(lines[i:i + 3]):
            flush(); j = i + 3
            while j < len(lines) and _tsv(lines[i:j + 1]):
                j += 1
            out.append(("table", "\n".join(lines[i:j]))); i = j; continue
        if HEAD.match(ln):
            flush(); out.append(("head", ln.strip())); i += 1; continue
        if not ln.strip():
            flush()
        else:
            buf.append(ln)
        i += 1
    flush()
    return out


def _table_rows(t):
    """markdown/TSV table -> ['Col: val; Col2: val2', ...]; separator rows dropped; a table without a label-like header -> its lines."""
    rows = [(_cells(x) if "|" in x else [c.strip() for c in x.split("\t")]) for x in t.splitlines()]
    if len(rows) > 1 and all(c and set(c) <= set("-: ") for c in rows[1]) and any("-" in c for c in rows[1]):
        rows.pop(1)  # only the row under the header can be the separator; a data row of dashes is data
    if len(rows) < 2:
        return [t]
    head, data = rows[0], rows[1:]
    out = []
    for r in data:
        pairs = [f"{h}: {v}" if h else v for h, v in zip_longest(head, r, fillvalue="") if v]  # cells past the header are kept
        if pairs:
            out.append("; ".join(pairs))
    return out or [t]


def _split_lines(text, ntok, limit):
    """over-long block -> pieces cut at line boundaries (an over-long line at sentence ends); one over-long sentence stays whole."""
    pieces = []  # (text, starts a new source line)
    for ln in text.splitlines():  # agent notes keep whole paragraphs on one line: split such a line at sentence ends, never inside a sentence
        first = True
        for s in (SENT.split(ln) if ntok(ln) > limit else [ln]):
            for w in (_split_words(s, ntok, limit) if ntok(s) > limit else [s]):  # no sentence ends (id lists, JSON, logs): at spaces
                pieces.append((w, first)); first = False
    out, cur = [], ""
    for w, new_line in pieces:  # pieces of one source line are joined back with a space, lines with a newline
        cand = (cur + ("\n" if new_line else " ") + w) if cur else w
        if cur and ntok(cand) > limit:
            out.append(cur); cur = w
        else:
            cur = cand
    if cur:
        out.append(cur)
    return out


def _split_words(s, ntok, limit):
    """last resort for a line without sentence ends: cut at spaces; a single over-long word is cut by characters"""
    out, cur, limit = [], "", max(limit, 1)
    for w in s.split(" "):
        while w and ntok(w) > limit:  # one huge token run (base64, minified JSON)
            k = len(w)
            while k > 1 and ntok(w[:k]) > limit: k = k * 3 // 4
            if cur: out.append(cur); cur = ""
            out.append(w[:k]); w = w[k:]
        cand = f"{cur} {w}" if cur else w
        if cur and ntok(cand) > limit:
            out.append(cur); cur = w
        else:
            cur = cand
    if cur: out.append(cur)
    return out


def chunk(text, ntok, limit=254):
    text = text.strip()
    if not text:
        return []
    if ntok(text) <= limit:
        return [text]
    title = text.splitlines()[0].strip()[:160]
    while ntok(title) > limit // 2 and " " in title:  # the prefix of later chunks takes at most half the window
        title = title.rsplit(" ", 1)[0]
    body = max(limit - ntok(title) - 1, 1)  # room for the title prefix
    units = []  # atomic pieces with their section heading
    for kind, b in _blocks(text):
        if kind == "head":
            units.append(b); continue
        if kind == "table":
            units.extend(r for row in _table_rows(b) for r in ([row] if ntok(row) <= body else _split_lines(row, ntok, body))); continue
        units.extend([b] if ntok(b) <= body else _split_lines(b, ntok, body))
    chunks, cur = [], ""
    for u in units:
        cand = f"{cur}\n\n{u}" if cur else u
        new_sec = HEAD.match(u) and cur and ntok(cur) > body // 2  # a heading opens a chunk unless the current one is small
        if cur and cur != title and (new_sec or ntok(cand) > body):  # never a chunk that is only the title
            chunks.append(cur); cur = u
        else:
            cur = cand
    if cur:
        chunks.append(cur)
    # self-containedness: later chunks start with the record title (not the metadata), if it fits
    out = [chunks[0]]
    for c in chunks[1:]:
        out.append(c if c.startswith(title) else f"{title}\n{c}")
    return out


if __name__ == "__main__":
    import sys
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(sys.argv[1]); tk.no_truncation(); tk.no_padding()
    nt = lambda s: len(tk.encode(s, add_special_tokens=False).ids)
    for c in chunk(open(sys.argv[2], encoding="utf-8").read(), nt):
        print(f"--- {nt(c)} tok\n{c}")
