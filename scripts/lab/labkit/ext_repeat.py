"""`lab ext repeat <lane>`: does an answer depend on what the server did before? (R202)

Everything is asked twice or more with other work in between, and every token and every digit of the probabilities has to be the same:

- first: the first prompt after a start, asked four times more with a turn behind it, then a longer one the same way (R203)
- short: prompts of seven lengths, repeated between random prompts
- parked: a conversation that goes on from its slot, and again from the prompt cache after another prompt took the slot
- kinds: a schema, a grammar, a tool call, probabilities and several samplers, one after another, two rounds
- a pause: an answer after 1.5 s without work

All parts but the kinds run without drafts: the head of MTP sees another history when a prompt comes from the cache, drafts another number of
tokens, and a batch of another width rounds differently.

The long equal texts of the speed checks do not see such errors: R200 passed them while it wrote old bytes into parked prompts.
Exit code 1 when something differs. Only the standard library: runs as a tool of `lab ext`.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

TEXT = Path(__file__).resolve().parents[3] / "docs" / "RESULTS.md"
SHORT = (4, 8, 14, 20, 30, 60, 150)
PARKED = (6, 12, 25, 50, 120, 300, 900)
FIRST = (498, 1689)  # tokens

NO_DRAFTS = {"speculative.n_max": 100000, "speculative.n_min": 100000}  # no draft is ever long enough
STORY = "Write a short story about a lighthouse keeper and a storm."
SCHEMA = {"type": "object", "properties": {"name": {"type": "string"}, "year": {"type": "integer"},
                                           "tags": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 5}},
          "required": ["name", "year", "tags"]}
TOOLS = [{"type": "function", "function": {"name": "write_file", "description": "Write a file", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}}]
KINDS: dict[str, tuple[str, dict[str, Any]]] = {
    "schema": ("Describe a wooden sailing boat as JSON.", {"response_format": {"type": "json_schema", "json_schema": {"name": "b", "schema": SCHEMA}}}),
    "grammar": ("List five European cities with their population.", {"grammar": 'root ::= item+\nitem ::= "- " [a-zA-Z ]+ ": " [0-9]+ "\\n"\n'}),
    "tool": ("Create hello.py that prints the first 20 primes. Use the tool.", {"tools": TOOLS, "tool_choice": "required"}),
    "probabilities": (STORY, {"logprobs": True, "top_logprobs": 4}),
    "sampled": (STORY, {"temperature": 0.8, "top_k": 40, "min_p": 0.05, "seed": 11}),
    "all tokens": (STORY, {"temperature": 0.8, "top_k": 0, "seed": 12}),
    "mirostat": (STORY, {"temperature": 0.8, "mirostat": 2, "seed": 5}),
    "greedy": (STORY, {}),
}


def digest(answer: dict[str, Any]) -> list[Any]:
    """The tokens of an answer of /completion and the digits of their probabilities. A NaN comes as None."""
    return [answer.get("tokens") or answer.get("content"),
            [(x["id"], x["logprob"], [(y["id"], y["logprob"]) for y in x["top_logprobs"]]) for x in answer.get("completion_probabilities") or []]]


def first_difference(a: list[Any], b: list[Any]) -> str | None:
    """None: the same. Otherwise where two digests part and by how much."""
    if a == b:
        return None
    for i, (x, y) in enumerate(zip(a[1], b[1])):
        if x != y:
            known = dict(x[2])
            off = [abs(known[t] - p) for t, p in y[2] if p is not None and known.get(t) is not None]
            return f"token {i}, probabilities differ by up to {max(off, default=float('nan')):.1e}" if x[0] == y[0] else f"token {i} is another one"
    return "other tokens"


def has_nan(d: list[Any]) -> bool:
    return any(p is None for _, own, top in d[1] for p in (own, *(q for _, q in top)))


class Check:
    def __init__(self, url: str) -> None:
        self.url, self.bad, self.seen = url, 0, 0

    def post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(self.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.load(r)

    def complete(self, prompt: Any, n: int, **more: Any) -> dict[str, Any]:
        return self.post("/completion", {"prompt": prompt, "n_predict": n, "temperature": 0, "return_tokens": True, "cache_prompt": False,
                                         **NO_DRAFTS, **more})

    def result(self, name: str, a: Any, b: Any) -> None:
        self.seen += 1
        diff = "a NaN" if has_nan(a) or has_nan(b) else first_difference(a, b)
        if diff:
            self.bad += 1
            print(f"  {name}: {diff}", flush=True)


def first(c: Check, words: list[str], asks: int = 5) -> None:
    """Has to run before anything else. Prompts of the same shape again and again also show what a captured graph keeps."""
    def tokens(text: str) -> list[int]:
        return c.post("/tokenize", {"content": text})["tokens"]

    more = tokens(" And then " + " ".join(words[3000:3012]))
    for n in FIRST:
        base = tokens(" ".join(words[585:585 + 2 * n]))[:n]
        got = []
        for i in range(asks):
            start = c.complete(base, 4, cache_prompt=True, n_probs=8)
            if i % 2:
                c.complete(tokens(f"Between {i}: " + " ".join(words[2000 + 50 * i:2040 + 50 * i])), 4, cache_prompt=True)
            r = c.complete(base + start["tokens"] + more, 6, cache_prompt=True, n_probs=8)
            got.append((digest(start), r["timings"].get("cache_n"), digest(r)))
            c.complete(tokens(f"Other {i}: " + " ".join(words[1000 + 9 * i:1030 + 9 * i])), 2, cache_prompt=True)
            if i > 0:
                c.result(f"prompt of {len(base)} tokens, time {i + 1}", got[0][0], got[i][0])
                if got[0][1] == got[i][1]:
                    c.result(f"the turn after a prompt of {len(base)} tokens, time {i + 1}", got[0][2], got[i][2])


def short(c: Check, words: list[str], repeats: int) -> None:
    rnd, first = random.Random(1), {}
    for i in range(repeats):
        for k in SHORT:
            a = rnd.randrange(len(words) - 300)
            c.complete(" ".join(words[a:a + rnd.choice([10, 25, 80, 200])]), 6)
            r = c.complete(" ".join(words[500:500 + k]), 3, n_probs=8)
            d = digest(r)
            if i == 0:
                first[k] = d
            else:
                c.result(f"short prompt of {r['timings']['prompt_n']} tokens, repeat {i}", first[k], d)


def parked(c: Check, words: list[str], rounds: int) -> None:
    def tokens(text: str) -> list[int]:
        return c.post("/tokenize", {"content": text})["tokens"]

    for i, k in enumerate(PARKED * rounds):
        base = tokens(f"Case {i}. " + " ".join(words[400 + 37 * i:400 + 37 * i + k]))
        more = tokens(" And then " + " ".join(words[3000:3012]))
        got = {}
        for way in ("slot", "cache"):
            start = c.complete(base, 4, cache_prompt=True)
            if way == "cache":
                c.complete(tokens(f"Between {i}: " + " ".join(words[2000 + 50 * i:2040 + 50 * i])), 4, cache_prompt=True)
            r = c.complete(base + start["tokens"] + more, 6, cache_prompt=True, n_probs=8)
            got[way] = r["timings"].get("cache_n"), digest(r)
            c.complete(tokens(f"Other {i} {way}: " + " ".join(words[1000 + 9 * i:1030 + 9 * i])), 2, cache_prompt=True)
        # a slot may have to read the prompt again (a recurrent model without a checkpoint there): then there is nothing to compare
        if got["slot"][0] and got["slot"][0] == got["cache"][0]:
            c.result(f"parked prompt of {len(base)} tokens", got["slot"][1], got["cache"][1])


def kinds(c: Check, n: int) -> None:
    first = {}
    for i in range(2):
        for name, (text, more) in KINDS.items():
            if name == "grammar":  # a chat template may open with a reasoning block, which the grammar would forbid
                r = c.post("/completion", {"prompt": text, "n_predict": n, "temperature": 0, "return_tokens": True, "cache_prompt": False, **more})
                if i == 0:
                    first[name] = digest(r)
                else:
                    c.result(name, first[name], digest(r))
                continue
            r = c.post("/v1/chat/completions", {"messages": [{"role": "user", "content": text}], "max_tokens": n, "temperature": 0,
                                                "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}, **more})
            answer = r["choices"][0]
            for call in answer["message"].get("tool_calls") or []:
                call.pop("id", None)
            d = [json.dumps(answer, sort_keys=True), []]
            if i == 0:
                first[name] = d
            else:
                c.result(name, first[name], d)
        time.sleep(1.5)  # nobody waits for a draft that was launched ahead


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--repeats", type=int, default=6, help="of the short prompts")
    p.add_argument("--rounds", type=int, default=2, help="of the parked prompts")
    p.add_argument("--tokens", type=int, default=120, help="of the answers of all kinds")
    a = p.parse_args()
    words = TEXT.read_text(encoding="utf-8").split()
    c = Check(a.url)
    for name, part in (("first prompts", lambda: first(c, words)), ("short prompts", lambda: short(c, words, a.repeats)),
                       ("parked prompts", lambda: parked(c, words, a.rounds)), ("kinds of requests", lambda: kinds(c, a.tokens))):
        bad, seen, t0 = c.bad, c.seen, time.monotonic()
        try:
            part()
        except Exception as exc:  # the server is gone
            print(f"{name}: {type(exc).__name__}: {exc}", flush=True)
            return 1
        print(f"{name}: {c.bad - bad} of {c.seen - seen} differ, {time.monotonic() - t0:.0f} s", flush=True)
        if c.seen == seen:
            print(f"{name}: nothing was compared", flush=True)
            c.bad += 1
    return 1 if c.bad else 0


if __name__ == "__main__":
    sys.exit(main())
