"""Hybrid search over agent memory on CPU: an ONNX sentence encoder + BM25, long records cut into chunks, paged results
and an honest "nothing found" (abstain).

    from bitskitten.search import Index, fetch_model
    ix = Index([{"id": "1", "text": "..."}], model_dir=fetch_model())   # the model is downloaded once, ~25 MB
    ix.search("query")                          # places 1-5: {"results", "abstain", "has_more", "page"}
    ix.search("query", page=2, query_id=...)    # places 6-10
    ix.add([...]); ix.get(id); ix.remove([id])

`Memory("memory.db", model_dir=...)` keeps records on SQLite with kind, scope, status, keys and supersedes, same interface.

Needs `pip install 'bitskitten[search]'` (onnxruntime, tokenizers) for the encoder; BM25 and `chunk` by characters need numpy only.
"""
from .chunk import chunk
from .index import Index, strip_header
from .model import fetch_model
from .memory import Memory

__all__ = ["Index", "Memory", "chunk", "strip_header", "fetch_model"]
