"""ONNX sentence encoder: tokenizers + onnxruntime, no torch. The model directory holds tokenizer.json, the ONNX file
(two inputs: token ids and attention mask; output: sentence vector) and optionally meta.json with query/document prefixes ("qp", "dp"),
"pad_id", "inputs" (the two input names, else taken from the model in order). An output that is not unit-length is L2-normalised.
One tokenizer serves both counting and encoding: truncation and padding are done here, the way tokenizers would do them."""
import json, os
import numpy as np

FILES = ("model_int8g.onnx", "model.onnx")  # int8 (incl. token table) first, fp32 as the fallback


class Encoder:
    def __init__(self, model_dir, file=None, maxlen=256, threads=2):
        from .._deps import need
        ort = need("onnxruntime", "bitskitten.search.Encoder")
        Tokenizer = need("tokenizers", "bitskitten.search.Encoder").Tokenizer
        mp = os.path.join(model_dir, "meta.json")
        self.meta = json.load(open(mp, encoding="utf-8")) if os.path.exists(mp) else {}
        self.qp, self.dp = self.meta.get("qp", ""), self.meta.get("dp", "")
        self.maxlen, self.pad = maxlen, self.meta.get("pad_id", 0)
        self.tk = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json")); self.tk.no_truncation(); self.tk.no_padding()
        names = [file] if file else [f for f in FILES if os.path.exists(os.path.join(model_dir, f))]
        if not names: raise FileNotFoundError(f"no {' / '.join(FILES)} in {model_dir}")
        o = ort.SessionOptions(); o.intra_op_num_threads = threads; o.inter_op_num_threads = 1
        self.s = ort.InferenceSession(os.path.join(model_dir, names[0]), o, providers=["CPUExecutionProvider"])
        self.file = names[0]
        self.inputs = tuple(self.meta.get("inputs") or [i.name for i in self.s.get_inputs()][:2])
        v = self._run(["unit check"])[0]
        self.normalise = abs(float(np.linalg.norm(v)) - 1) > 1e-3

    def ntok(self, s):
        """token count without special tokens and without truncation"""
        return len(self.tk.encode(s, add_special_tokens=False).ids)

    def _ids(self, texts):
        out = []
        for e in self.tk.encode_batch(texts):  # special tokens added by the post-processor; truncation keeps the last one ([SEP])
            ids = e.ids
            out.append(ids if len(ids) <= self.maxlen else ids[:self.maxlen - 1] + ids[-1:])
        return out

    def _run(self, texts):
        seqs = self._ids(texts); n = max(len(x) for x in seqs)
        ids = np.array([x + [self.pad] * (n - len(x)) for x in seqs], dtype=np.int64)
        m = np.array([[1] * len(x) + [0] * (n - len(x)) for x in seqs], dtype=np.int64)
        return self.s.run(None, {self.inputs[0]: ids, self.inputs[1]: m})[0]

    def __call__(self, texts, prefix="", bs=8):
        if not texts:
            d = self.s.get_outputs()[0].shape[-1]
            return np.zeros((0, d if isinstance(d, int) else 0), np.float32)
        order = np.argsort([len(t) for t in texts]); inv = np.empty_like(order); inv[order] = np.arange(len(order))  # less padding
        tt = [prefix + texts[i] for i in order]
        out = np.vstack([self._run(tt[i:i + bs]) for i in range(0, len(tt), bs)])[inv].astype(np.float32)
        if self.normalise: out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-12
        return out
