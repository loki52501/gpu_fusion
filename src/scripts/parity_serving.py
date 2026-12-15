"""temperature=0 output parity between two servers (stock vs tuned).

Works co-located (both servers up) or sequentially: collect outputs from one
server, stop it, start the other, collect again, then compare offline.
"""
from __future__ import annotations

import concurrent.futures as cf

from common import DIRS, save_json
from server import completion

_TOPICS = ["the water cycle", "binary search", "photosynthesis", "the French Revolution",
           "TCP handshakes", "compound interest", "black holes", "garbage collection",
           "the immune system", "plate tectonics"]
_FORMS = ["Explain {t} in two sentences.", "Write a haiku about {t}.",
          "List three facts about {t}.", "What is a common misconception about {t}?",
          "Give a one-line definition of {t}."]


def prompts(n: int) -> list[str]:
    out = [f.format(t=t) for f in _FORMS for t in _TOPICS]
    out += [f"Q: What is {a} * {b}? A:" for a in range(11, 40) for b in (7, 13)]
    return out[:n]


def collect(port: int, model: str, n: int = 50, max_tokens: int = 64) -> list[dict]:
    ps = prompts(n)

    def one(p):
        r = completion(port, model, p, max_tokens=max_tokens, temperature=0.0)
        return {"prompt": p, "text": r["choices"][0]["text"]}

    with cf.ThreadPoolExecutor(8) as ex:
        return list(ex.map(one, ps))


def compare(a: list[dict], b: list[dict], label: str, min_exact: float = 0.9,
            meta: dict | None = None) -> dict:
    rows = []
    for x, y in zip(a, b):
        ta, tb = x["text"], y["text"]
        div = next((i for i, (u, v) in enumerate(zip(ta, tb)) if u != v), min(len(ta), len(tb)))
        rows.append({"prompt": x["prompt"], "exact": ta == tb, "first_divergence_char": None if ta == tb else div,
                     "a": ta, "b": tb})
    exact = sum(r["exact"] for r in rows) / max(1, len(rows))
    res = {"label": label, "n": len(rows), "exact_match_rate": exact, "min_exact_required": min_exact,
           "passed": exact >= min_exact, "rows": rows, "meta": meta or {}}
    save_json(DIRS["results"] / f"{label}.json", res)
    print(f"[{'PASS' if res['passed'] else 'FAIL'}] temperature=0 parity {label}: "
          f"{exact:.0%} exact ({sum(r['exact'] for r in rows)}/{len(rows)}), need >= {min_exact:.0%}")
    return res
