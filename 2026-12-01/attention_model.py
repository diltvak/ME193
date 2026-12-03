"""Tiny single-head attention model (72 params) loaded from info.json.

Forward pass for a sequence of tokens t_0..t_n (t_0 is a continent, the rest colors):
    x_i    = emb[t_i] + pos[i]                     (2-D vectors)
    q      = Wq @ x_n          (query from the last token only)
    k_i    = Wk @ x_i,  v_i = Wv @ x_i
    a      = softmax(q . k_i / sqrt(2))            (attention over all tokens so far)
    h      = x_n + sum_i a_i v_i                   (residual + attention)
    logits = Wo @ h + bo                           (8 outputs: 7 colors + END)
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


class TinyAttention:
    def __init__(self, path=os.path.join(HERE, "info.json")):
        with open(path) as f:
            d = json.load(f)
        self.vocab = d["vocab"]
        self.emb = np.array(d["emb"])
        self.pos = np.array(d["pos"])
        self.Wq, self.Wk, self.Wv, self.Wo = (np.array(d[k]) for k in ("Wq", "Wk", "Wv", "Wo"))
        self.bo = np.array(d["bo"])
        self.outputs = self.vocab[: len(self.bo)]        # red..black, END
        self.starts = self.vocab[len(self.bo):]          # EUROPE, AFRICA, ...
        self.max_len = len(self.pos)
        self.info = {k: d.get(k) for k in ("params", "acc", "loss", "examples")}

    def forward(self, seq):
        """Return (probabilities over self.outputs, attention weights over seq)."""
        if not 1 <= len(seq) <= self.max_len:
            raise ValueError(f"sequence length must be 1..{self.max_len}")
        X = np.array([self.emb[self.vocab.index(t)] + self.pos[i] for i, t in enumerate(seq)])
        q = self.Wq @ X[-1]
        K = X @ self.Wk.T
        V = X @ self.Wv.T
        scores = K @ q / np.sqrt(X.shape[1])
        att = np.exp(scores - scores.max())
        att /= att.sum()
        h = X[-1] + att @ V
        logits = self.Wo @ h + self.bo
        p = np.exp(logits - logits.max())
        return p / p.sum(), att

    def predict(self, seq):
        p, _ = self.forward(seq)
        return self.outputs[int(np.argmax(p))]

    def generate(self, start):
        seq = [start]
        while len(seq) < self.max_len:
            nxt = self.predict(seq)
            if nxt == "END":
                break
            seq.append(nxt)
        return seq


if __name__ == "__main__":
    m = TinyAttention()
    for s in m.starts:
        print(" ".join(m.generate(s)))
