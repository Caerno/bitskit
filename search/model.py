"""The default encoder: rubert-mini-retriever (author sergeyzh, MIT), exported to ONNX int8 — 25 MB, 312-d, Russian and
English. Downloaded once from Hugging Face at a pinned revision, every file checked by sha256. See NOTICE."""
import hashlib, os, tempfile, urllib.request

REPO = "caerno/rubert-mini-retriever-onnx-int8"
REVISION = "310efac2adcb65e59521b6898fc8e83ee061c1cc"
FILES = {
    "model_int8g.onnx": "dea7c2cfdd41aacfe81f35476ae8fa7cd277e03ff57d3d20656b1ddcbd97f7d8",
    "tokenizer.json": "0cd034217c56f7eae87ee4914d07de120dd0c9afb76598df1c920bbefa413919",
    "meta.json": "9b76a834fb714d7a102a3a893dca25b78f6349901a4b5a38c16585f62c9e0ff4",
}


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""): h.update(block)
    return h.hexdigest()


def fetch_model(dest=None):
    """-> a model directory for `Index(model_dir=...)`. Files already in place with the right sha256 are not downloaded again.
    dest: a folder; default $BITSKITTEN_CACHE or ~/.cache/bitskitten, then <repo name>/<revision>."""
    root = dest or os.path.join(os.environ.get("BITSKITTEN_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "bitskitten"),
                                REPO.split("/")[1], REVISION[:12])
    os.makedirs(root, exist_ok=True)
    for name, sha in FILES.items():
        path = os.path.join(root, name)
        if os.path.exists(path) and _sha256(path) == sha: continue
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
        fd, tmp = tempfile.mkstemp(dir=root, suffix=".part")
        try:
            with os.fdopen(fd, "wb") as out, urllib.request.urlopen(url, timeout=60) as r:
                while True:
                    block = r.read(1 << 20)
                    if not block: break
                    out.write(block)
            got = _sha256(tmp)
            if got != sha: raise OSError(f"{url}: sha256 {got}, expected {sha}")
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp): os.remove(tmp)
    return root
