"""Prompts for CLIP: (emphasis:1.2), prompts longer than CLIP's 77 words, clip skip. Weights and long prompts work the way
they do in ComfyUI, so a prompt means the same here. The word list is OpenAI CLIP's (MIT licence, in configs)."""
import functools
import gzip
import os
import re

import torch

START, END, LENGTH = 49406, 49407, 77


@functools.lru_cache(1)
def tokenizer():
    from transformers import CLIPTokenizer
    with gzip.open(os.path.join(os.path.dirname(__file__), "configs", "clip_vocab.txt.gz"), "rt", encoding="utf-8") as f:
        merges = [tuple(line.split()) for line in f.read().split("\n")[1:49152 - 256 - 2 + 1]]
    shown = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    letters = [chr(c) for c in shown] + [chr(256 + i) for i in range(256 - len(shown))]
    words = letters + [c + "</w>" for c in letters] + ["".join(m) for m in merges] + ["<|startoftext|>", "<|endoftext|>"]
    return CLIPTokenizer(vocab={w: i for i, w in enumerate(words)}, merges=merges)


def weighted(text):
    """[(text, weight)]: (a) is 1.1 times stronger, ((a)) 1.21, (a:1.3) exactly 1.3; \\( and \\) are plain brackets."""
    text = text.replace("\\(", "\0").replace("\\)", "\1")
    out = []

    def walk(s, weight):
        at = 0
        while at < len(s):
            start = s.find("(", at)
            if start < 0:
                break
            depth, end = 0, start
            while end < len(s):
                depth += (s[end] == "(") - (s[end] == ")")
                if not depth:
                    break
                end += 1
            if depth:   # never closed: an ordinary character
                break
            out.append((s[at:start], weight))
            inner, w = s[start + 1:end], weight * 1.1
            m = re.fullmatch(r"(.+):\s*([+-]?(?:\d+\.?\d*|\.\d+))\s*", inner, re.S)
            walk(m[1] if m else inner, float(m[2]) if m else w)
            at = end + 1
        out.append((s[at:], weight))
    walk(text, 1.0)
    return [(s.replace("\0", "(").replace("\1", ")"), w) for s, w in out if s.strip()]


def chunks(text, pad):
    """The prompt as rows of 77 (word number, weight), never cutting a word in two."""
    rows, row = [], [(START, 1.0)]

    def close():
        row.append((END, 1.0))
        rows.append(row + [(pad, 1.0)] * (LENGTH - len(row)))
    for part, w in weighted(text):
        for word in part.replace("\n", " ").split(" "):
            if word.lower().startswith("embedding:"):
                raise ValueError(f'Kōbō\'s own engine can\'t use textual inversions yet: remove "{word}" from the prompt.')
            ids = tokenizer()(word, add_special_tokens=False)["input_ids"] if word else []
            big = len(ids) >= 8
            while ids:
                room = LENGTH - 1 - len(row)
                if len(ids) <= room:
                    row += [(i, w) for i in ids]
                    break
                if big:
                    row += [(i, w) for i in ids[:room]]
                    ids = ids[room:]
                close()
                row = [(START, 1.0)]
    close()
    return rows


def encode(model, text, pad, skip, norm):
    """(prompt vectors, pooled vector or None) from one CLIP model. skip: 1 is its last layer, 2 the one before."""
    rows = chunks(text, pad)
    weights = torch.tensor([[w for _, w in r] for r in rows])
    ids = [[i for i, _ in r] for r in rows]
    emphasis = bool((weights != 1).any())
    if emphasis:
        ids.append([START, END] + [pad] * (LENGTH - 2))
    core = getattr(model, "text_model", model)   # transformers 5.6 dropped this wrapper for CLIPTextModel
    got = {}
    hook = core.encoder.layers[-skip].register_forward_hook(lambda m, a, out: got.update(x=out[0] if isinstance(out, tuple) else out))
    try:
        out = model(torch.tensor(ids, device=core.embeddings.token_embedding.weight.device))
    finally:
        hook.remove()
    x = core.final_layer_norm(got["x"]) if norm else got["x"]
    if emphasis:   # towards or away from what an empty prompt gives
        x, empty = x[:-1], x[-1:]
        w = weights[..., None].to(x)
        x = torch.where(w == 1, x, (x - empty) * w + empty)
    pooled = getattr(out, "text_embeds", None)
    return x.reshape(1, -1, x.shape[-1]).float(), None if pooled is None else pooled[:1].float()
