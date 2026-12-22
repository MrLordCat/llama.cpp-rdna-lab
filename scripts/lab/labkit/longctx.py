"""Long-context agent session for `lab longctx` (R176): corpus, session, turns, grading, watchdog and verdict.

The session imitates an agent that read a large part of a repository with a file tool and keeps working:

1. fill: a system prompt, a task, then rounds of `assistant: read_file: <paths>` / `user: Tool result: <files>`
   filling the context to `ctx - reserve` tokens, with sealed RECORD lines (and rejected drafts of them) at fixed
   depths, then questions about the records;
2. turns: new tool results (the next files) with a short task, answered with a fixed number of tokens, plus recall
   questions mid-session and at the end, one of them about a fact first seen in an early turn.

The corpus is read from git at a pinned commit, so the text does not drift with the repository. Everything here
is pure (the HTTP calls and the token counter are passed in) so the unit tests need no server.
"""

from __future__ import annotations

import copy
import hashlib
import re
import statistics
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from . import paths

DEFAULTS: dict[str, Any] = {
    # context of the session: null keeps the lane's plan, "max" takes the model's context_length from the GGUF
    "ctx": None,
    # the KV cache type the bench is built on: the plan's -ctk and -ctv must both be this, else the run is refused;
    # "any" skips the check (e.g. an f16 comparison)
    "kv": "f8_e4m3",
    "corpus": {
        # a pushed commit of this repository; the text of the session is read from it, not from the work tree
        "commit": "0319531bac8144c9ef4b289cea69f43a31cd6d84",
        "dirs": ["ggml/src/ggml-cuda", "ggml/src/ggml-vulkan", "src", "tools/server", "common",
                 "ggml/src/ggml-cpu", "ggml/src", "ggml/include", "tools", "examples", "docs"],
        "exts": [".cu", ".cuh", ".cpp", ".c", ".h", ".hpp", ".inc", ".comp", ".glsl", ".py", ".md"],
        "max_file_bytes": 65536,
    },
    "fill": {
        # tokens left free after the fill; null: the turns' estimate plus a margin
        "reserve_tokens": None,
        "round_chars": 32000,
        "chars_per_token": 3.6,
    },
    "turns": {
        "count": 10,
        "tool_chars": 6000,
        "max_tokens": 128,
        "recall_at": 5,
        # false: the model's own answer (it runs past max_tokens for a step-by-step explanation). True gives fixed
        # lengths, but the text after the end token repeats itself, which inflates n-gram draft acceptance
        "ignore_eos": False,
    },
    "answer_max_tokens": 160,
    "recall_max_tokens": 48,
    "thinking": False,
    "seed": 42,
    "thresholds": {
        "fill_s": 300.0,
        "decode_tps": 40.0,
        "turn_prompt_s": 10.0,
        "spill_mib": 512,
        # shared growth counts as a spill only on a card whose dedicated use came this close to its size (the plan's
        # total_mib): below that it is pinned host memory the card maps, not paging
        "spill_near_full_mib": 1024,
    },
    "watchdog": {
        "fill_abort_factor": 2.0,
        "min_elapsed_s": 60.0,
        "no_progress_s": 240.0,
        "spill_abort_mib": 1024,
        "turn_timeout_s": 300.0,
    },
}

SYSTEM = ("You are a coding agent working in the llama.cpp repository. Tool results show the files you read; "
          "answer from them, briefly.")
TASK = ("Read the repository sources with the read_file tool, then answer questions about them. Some files "
        "contain RECORD comments: a sealed, final record is the valid one; a draft record is rejected and must "
        "be ignored.")

# (id, depth, sealed text, rejected draft text, question, expected answer)
RECORDS: tuple[tuple[int, float, str, str, str, str], ...] = (
    (1, 0.01, "the Kestrel decoder calibration constant is 7319", "the Kestrel decoder calibration constant was 2846",
     "What is the Kestrel decoder calibration constant?", "7319"),
    (2, 0.10, "the approved Orion fallback channel is vega-472", "the Orion fallback channel would have been rigel-829",
     "What is the approved Orion fallback channel?", "vega-472"),
    (3, 0.22, "the North Quay transfer is assigned to bay 41", "the North Quay transfer was requested for bay 17",
     "Which bay is the North Quay transfer assigned to?", "41"),
    (4, 0.35, "the Basalt cluster owner is Ilse Marrow", "the Basalt cluster owner was proposed as Tomas Venn",
     "Who is the owner of the Basalt cluster?", "Ilse Marrow"),
    (5, 0.50, "the Tern migration window opens in week 37", "the Tern migration window was planned for week 22",
     "In which week does the Tern migration window open?", "37"),
    (6, 0.65, "the Juniper release build flag is ZQ_FAST_LANE", "the Juniper release build flag was ZQ_SAFE_PATH",
     "What is the Juniper release build flag?", "ZQ_FAST_LANE"),
    (7, 0.80, "the Halcyon gateway listens on port 6143", "the Halcyon gateway was meant to listen on port 5521",
     "Which port does the Halcyon gateway listen on?", "6143"),
    (8, 0.95, "the Cobalt archive key is amber-88-delta", "the Cobalt archive key was amber-12-sigma",
     "What is the Cobalt archive key?", "amber-88-delta"),
)
DECOY_OFFSET = 0.45
# a fact first seen in the tool result of turn 2, asked in the last turn
SESSION_FACT = ("NOTE: the deployment token of the Larch service is LARCH-5521-Q.",
                "What is the deployment token of the Larch service?", "LARCH-5521-Q")
SESSION_FACT_TURN = 2
MID_RECALL_RECORD = 4
FINAL_RECALL_RECORD = 7


class ConfigError(ValueError):
    """A bad longctx block in a lane file or a bad override."""


def merge_config(*layers: Mapping[str, Any] | None) -> dict[str, Any]:
    """DEFAULTS deep-merged with each layer in turn; unknown keys are refused."""
    out = copy.deepcopy(DEFAULTS)

    def merge(dst: dict[str, Any], src: Mapping[str, Any], where: str) -> None:
        for key, value in src.items():
            if key not in dst:
                raise ConfigError(f"longctx{where}: unknown key {key!r}")
            if isinstance(dst[key], dict):
                if not isinstance(value, Mapping):
                    raise ConfigError(f"longctx{where}.{key} must be an object")
                merge(dst[key], value, f"{where}.{key}")
            else:
                dst[key] = copy.deepcopy(value)

    for layer in layers:
        if layer:
            merge(out, layer, "")
    ctx = out["ctx"]
    if ctx is not None and ctx != "max" and (not isinstance(ctx, int) or isinstance(ctx, bool) or ctx <= 0):
        raise ConfigError("longctx.ctx must be a positive int, \"max\" or null")
    if not isinstance(out["kv"], str) or not out["kv"].strip():
        raise ConfigError("longctx.kv must be a cache type name such as f8_e4m3, or \"any\"")
    turns = out["turns"]
    if not isinstance(turns["count"], int) or turns["count"] <= SESSION_FACT_TURN:
        raise ConfigError(f"longctx.turns.count must be an int > {SESSION_FACT_TURN} (turn {SESSION_FACT_TURN} "
                          "brings a fact the last turn asks for)")
    recall_at = turns["recall_at"]
    if not isinstance(recall_at, int) or not 0 <= recall_at < turns["count"] or recall_at == SESSION_FACT_TURN:
        raise ConfigError(f"longctx.turns.recall_at must be an int in [0, count), not {SESSION_FACT_TURN} "
                          "(0: no mid-session recall)")
    return out


def parse_overrides(items: Iterable[str]) -> dict[str, Any]:
    """`a.b=value` items as a nested dict; a value is JSON when it parses, else a string."""
    import json

    out: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise ConfigError(f"--config expects KEY=VALUE, got {item!r}")
        key, raw = item.split("=", 1)
        parts = [p for p in key.strip().split(".") if p]
        if not parts:
            raise ConfigError(f"--config has an empty key: {item!r}")
        try:
            value: Any = json.loads(raw)
        except ValueError:
            value = raw
        node = out
        for part in parts[:-1]:
            nxt = node.setdefault(part, {})
            if not isinstance(nxt, dict):
                raise ConfigError(f"--config {key}: {part} is already a value")
            node = nxt
        node[parts[-1]] = value
    return out


# --------------------------------------------------------------------------- corpus

@dataclass(frozen=True)
class FileDoc:
    path: str
    text: str


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return re.sub(r"\n{3,}", "\n\n", text).strip("\n") + "\n"


def select_paths(listing: Iterable[str], dirs: Sequence[str], exts: Iterable[str]) -> list[str]:
    """Paths under each dir in the given order (sorted within a dir), with a listed extension, each once."""
    ext_set = {e.lower() for e in exts}
    all_paths = sorted({p for p in listing if Path(p).suffix.lower() in ext_set}, key=str.lower)
    out: list[str] = []
    seen: set[str] = set()
    for d in dirs:
        prefix = d.rstrip("/") + "/"
        for p in all_paths:
            if p in seen or not p.startswith(prefix):
                continue
            if any(part.startswith("build") for part in p.split("/")[:-1]):
                continue
            seen.add(p)
            out.append(p)
    return out


def git_corpus(commit: str, dirs: Sequence[str], exts: Iterable[str], max_file_bytes: int,
               root: Path | None = None) -> list[FileDoc]:
    """The files of `dirs` at `commit`, read with one git cat-file process; binary or non-UTF-8 files skipped."""
    root = root or paths.ROOT
    ls = subprocess.run(["git", "ls-tree", "-r", "-z", "--name-only", commit, "--", *dirs],
                        cwd=str(root), capture_output=True, check=False)
    if ls.returncode != 0:
        raise ConfigError(f"git ls-tree {commit}: {ls.stderr.decode('utf-8', 'replace').strip()}")
    names = [n for n in ls.stdout.decode("utf-8", "replace").split("\0") if n]
    wanted = select_paths(names, dirs, exts)
    proc = subprocess.Popen(["git", "cat-file", "--batch"], cwd=str(root),
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    assert proc.stdin is not None and proc.stdout is not None
    docs: list[FileDoc] = []
    try:
        for path in wanted:
            proc.stdin.write(f"{commit}:{path}\n".encode("utf-8"))
            proc.stdin.flush()
            header = proc.stdout.readline().decode("utf-8", "replace").split()
            if len(header) < 3 or header[1] != "blob":
                continue
            size = int(header[2])
            data = proc.stdout.read(size)
            proc.stdout.read(1)  # the newline after the content
            if size > max_file_bytes or b"\0" in data:
                continue
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                continue
            docs.append(FileDoc(path, normalize_text(text)))
    finally:
        proc.stdin.close()
        proc.wait(timeout=60)
        proc.stdout.close()
    return docs


# --------------------------------------------------------------------------- session

def file_block(doc: FileDoc) -> str:
    return f"### FILE {doc.path}\n{doc.text}"


def take_files(docs: Sequence[FileDoc], start: int, target_chars: int, cut_last: bool = False
               ) -> tuple[list[FileDoc], int]:
    """Files from docs[start:] until their blocks reach target_chars; returns them and the next index.

    cut_last: the last file is cut at a line boundary so the blocks end near target_chars (a partial read).
    """
    out: list[FileDoc] = []
    total = 0
    i = start
    while i < len(docs) and total < target_chars:
        doc = docs[i]
        size = len(file_block(doc)) + 1
        room = target_chars - total
        if cut_last and size > room:
            body_room = room - len(file_block(FileDoc(doc.path, ""))) - 1
            cut = doc.text.rfind("\n", 0, max(0, body_room))
            if cut > 0:
                doc = FileDoc(doc.path, doc.text[: cut + 1])
                size = len(file_block(doc)) + 1
            elif out:
                break
        out.append(doc)
        total += size
        i += 1
    return out, i


def group_rounds(files: Sequence[FileDoc], round_chars: int) -> list[list[FileDoc]]:
    rounds: list[list[FileDoc]] = []
    cur: list[FileDoc] = []
    size = 0
    for doc in files:
        n = len(file_block(doc)) + 1
        if cur and size + n > round_chars:
            rounds.append(cur)
            cur, size = [], 0
        cur.append(doc)
        size += n
    if cur:
        rounds.append(cur)
    return rounds


def record_inserts(n_lines: int, records: Sequence[tuple[int, float, str, str, str, str]] = RECORDS
                   ) -> list[tuple[int, str]]:
    """(line index, RECORD line) for every sealed record and its rejected draft, by depth."""
    out: list[tuple[int, str]] = []
    for rid, depth, sealed, decoy, _q, _e in records:
        out.append((int(depth * n_lines), f"/* RECORD {rid} (sealed, final): {sealed}. */"))
        out.append((int(((depth + DECOY_OFFSET) % 1.0) * n_lines), f"/* RECORD {rid} (draft, rejected): {decoy}. */"))
    return out


def insert_lines(texts: list[str], inserts: Sequence[tuple[int, str]]) -> list[str]:
    """Insert lines at global line indices over the concatenation of texts (each text keeps its own lines)."""
    lines = [t.split("\n") for t in texts]
    # global index -> (text, line); never before the first line of a text, which is its FILE header
    for pos, line in sorted(inserts, key=lambda x: -x[0]):
        g = max(1, pos)
        for k, block in enumerate(lines):
            if g < len(block) or k == len(lines) - 1:
                block.insert(max(1, min(g, len(block))), line)
                break
            g -= len(block)
    return ["\n".join(block) for block in lines]


def tool_result(text: str) -> str:
    return "Tool result (read_file):\n" + text


def questions_message(records: Sequence[tuple[int, float, str, str, str, str]] = RECORDS) -> str:
    qs = "\n".join(f"{rid}. {q}" for rid, _d, _s, _c, q, _e in records)
    return ("Questions about the RECORD lines in the files above:\n" + qs +
            "\n\nAnswer with one line per question in the form `N: value`, nothing else.")


def build_fill(docs: Sequence[FileDoc], target_chars: int, round_chars: int) -> tuple[list[dict[str, str]], int]:
    """The fill messages for about target_chars of files, and the index of the first unused file."""
    files, next_index = take_files(docs, 0, target_chars, cut_last=True)
    if next_index >= len(docs):
        raise ConfigError(f"the corpus is too small for a fill of {target_chars} characters "
                          f"({len(docs)} files); add directories to longctx.corpus.dirs")
    rounds = group_rounds(files, round_chars)
    texts = ["\n".join(file_block(d) for d in r) for r in rounds]
    n_lines = sum(t.count("\n") + 1 for t in texts)
    texts = insert_lines(texts, record_inserts(n_lines))
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": TASK}]
    for r, text in zip(rounds, texts):
        messages.append({"role": "assistant", "content": "read_file: " + ", ".join(d.path for d in r)})
        messages.append({"role": "user", "content": tool_result(text)})
    messages.append({"role": "assistant", "content": "I have read the files."})
    messages.append({"role": "user", "content": questions_message()})
    return messages, next_index


def fit_fill(docs: Sequence[FileDoc], target_tokens: int, cfg: Mapping[str, Any],
             count_tokens: Callable[[list[dict[str, str]]], int], tries: int = 4
             ) -> tuple[list[dict[str, str]], int, int]:
    """Build the fill closest to target_tokens from below: (messages, next file index, tokens)."""
    fill = cfg["fill"]
    chars = int(target_tokens * float(fill["chars_per_token"]))
    best: tuple[list[dict[str, str]], int, int] | None = None
    for _ in range(tries):
        messages, nxt = build_fill(docs, chars, int(fill["round_chars"]))
        n = count_tokens(messages)
        if n <= target_tokens and (best is None or n > best[2]):
            best = (messages, nxt, n)
        if n <= target_tokens and target_tokens - n <= max(256, target_tokens // 400):
            break
        if n <= 0:
            break
        chars = int(chars * (target_tokens / n) * (0.998 if n > target_tokens else 1.0))
    if best is None:
        raise ConfigError(f"cannot fit a fill under {target_tokens} tokens")
    return best


# chat template tokens around one turn (role markers, the empty think block of the generation prompt)
TURN_OVERHEAD_TOKENS = 32
SESSION_MARGIN_TOKENS = 512


def reserve_tokens(cfg: Mapping[str, Any]) -> int:
    """Tokens kept free for the turns: the configured value, else their estimate plus answers and a margin.

    Code tokenizes at about 3 characters a token, denser than the fill estimate, so the estimate uses 3.
    """
    value = cfg["fill"]["reserve_tokens"]
    if value is not None:
        return int(value)
    turns = cfg["turns"]
    per_turn = turns["tool_chars"] / 3.0 + turns["max_tokens"] + TURN_OVERHEAD_TOKENS
    return int(turns["count"] * per_turn + cfg["answer_max_tokens"] + 2048)


def session_tokens(fill_tokens: int, turn_tokens: Sequence[int], turns: Sequence["Turn"],
                   cfg: Mapping[str, Any]) -> int:
    """Context the whole session needs: fill, its answer, every turn with its answer, and a margin."""
    need = fill_tokens + int(cfg["answer_max_tokens"]) + TURN_OVERHEAD_TOKENS + SESSION_MARGIN_TOKENS
    for n, turn in zip(turn_tokens, turns):
        need += n + turn.max_tokens + TURN_OVERHEAD_TOKENS
    return need


@dataclass(frozen=True)
class Turn:
    index: int          # 1-based
    kind: str           # tool | recall | final
    user: str
    max_tokens: int
    ignore_eos: bool
    expected: tuple[str, ...] = ()


def plan_turns(docs: Sequence[FileDoc], start: int, cfg: Mapping[str, Any]) -> list[Turn]:
    """The work turns after the fill: tool turns over the next files, a mid-session and a final recall."""
    t = cfg["turns"]
    count, recall_at = int(t["count"]), int(t["recall_at"])
    rec = {r[0]: r for r in RECORDS}
    out: list[Turn] = []
    i = start
    for k in range(1, count + 1):
        if k == count:
            q1, e1 = rec[FINAL_RECALL_RECORD][4], rec[FINAL_RECALL_RECORD][5]
            msg = (f"Two questions, answer each on its own line as `N: value`:\n1. {q1}\n2. {SESSION_FACT[1]}")
            out.append(Turn(k, "final", msg, int(cfg["recall_max_tokens"]) * 2, False, (e1, SESSION_FACT[2])))
            continue
        if recall_at and k == recall_at:
            q, e = rec[MID_RECALL_RECORD][4], rec[MID_RECALL_RECORD][5]
            out.append(Turn(k, "recall", f"Quick question: {q} Answer with the value only.",
                            int(cfg["recall_max_tokens"]), False, (e,)))
            continue
        files, i = take_files(docs, i, int(t["tool_chars"]))
        if not files:
            raise ConfigError("the corpus has no files left for the turns; add directories to longctx.corpus.dirs")
        text = "\n".join(file_block(d) for d in files)
        if len(text) > int(t["tool_chars"]):
            cut = text.rfind("\n", 0, int(t["tool_chars"]))
            text = text[: cut if cut > 0 else int(t["tool_chars"])] + "\n"
        if k == SESSION_FACT_TURN:
            lines = text.split("\n")
            lines.insert(min(len(lines), max(1, len(lines) // 2)), SESSION_FACT[0])
            text = "\n".join(lines)
        msg = tool_result(text) + "\nExplain step by step what this code does."
        out.append(Turn(k, "tool", msg, int(t["max_tokens"]), bool(t["ignore_eos"])))
    return out


@dataclass
class Session:
    fill: list[dict[str, str]]
    fill_tokens: int
    turns: list[Turn]
    turn_tokens: list[int]
    need_tokens: int
    target_tokens: int


def fit_session(docs: Sequence[FileDoc], ctx: int, cfg: Mapping[str, Any],
                count_messages: Callable[[list[dict[str, str]]], int],
                count_text: Callable[[str], int], tries: int = 3) -> Session:
    """The largest fill whose session (fill, answers, turns) still fits ctx tokens."""
    target = ctx - reserve_tokens(cfg)
    if target < 1024:
        raise ConfigError(f"context {ctx} leaves no room for a fill after {reserve_tokens(cfg)} reserved tokens")
    for _ in range(tries):
        fill, nxt, n_fill = fit_fill(docs, target, cfg, count_messages)
        turns = plan_turns(docs, nxt, cfg)
        turn_tokens = [count_text(t.user) for t in turns]
        need = session_tokens(n_fill, turn_tokens, turns, cfg)
        if need <= ctx:
            return Session(fill, n_fill, turns, turn_tokens, need, target)
        target -= need - ctx + 256
    raise ConfigError(f"cannot fit the session into {ctx} tokens (last need {need})")


# --------------------------------------------------------------------------- grading

ANSWER_RE = re.compile(r"^\s*\**\s*(\d+)\s*[:.)]\s*(.+)$")


def parse_numbered(text: str) -> dict[int, str]:
    got: dict[int, str] = {}
    for line in (text or "").splitlines():
        m = ANSWER_RE.match(line)
        if m:
            got.setdefault(int(m.group(1)), m.group(2).strip())
    return got


def grade_records(text: str) -> dict[int, bool]:
    got = parse_numbered(text)
    return {rid: rid in got and e.lower() in got[rid].lower() for rid, _d, _s, _c, _q, e in RECORDS}


def grade_turn(turn: Turn, text: str) -> list[bool]:
    """One bool per expected value. A final turn is graded per numbered line, a recall turn on the whole text."""
    if not turn.expected:
        return []
    if turn.kind == "final":
        got = parse_numbered(text)
        return [i + 1 in got and e.lower() in got[i + 1].lower() for i, e in enumerate(turn.expected)]
    return [e.lower() in (text or "").lower() for e in turn.expected]


def sha256(text: str | None) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- responses

def response_stats(resp: Mapping[str, Any]) -> dict[str, Any]:
    """Timings of a chat completion: new prompt tokens, cached tokens, prompt seconds, decode tokens and t/s."""
    t = resp.get("timings") or {}
    usage = resp.get("usage") or {}
    prompt_n = int(t.get("prompt_n") or 0)
    cache_n = int(t.get("cache_n") or 0)
    total = int(usage.get("prompt_tokens") or 0)
    # this server reports the tokens it processed as prompt_n; a build that counts the reused prefix in it too
    # gives prompt_n + cache_n above the prompt length
    new_n = prompt_n - cache_n if total and prompt_n + cache_n > total + 2 else prompt_n
    predicted_n = int(t.get("predicted_n") or 0)
    predicted_ms = float(t.get("predicted_ms") or 0.0)
    out = {
        "prompt_tokens": total or prompt_n + cache_n,
        "new_tokens": new_n,
        "cache_n": cache_n,
        "prompt_s": round(float(t.get("prompt_ms") or 0.0) / 1000.0, 3),
        "prompt_tps": round(float(t.get("prompt_per_second") or 0.0), 1),
        "predicted_n": predicted_n,
        "decode_tps": round(predicted_n / (predicted_ms / 1000.0), 2) if predicted_ms > 0 else None,
    }
    for key in ("draft_n", "draft_n_accepted"):
        if key in t:
            out[key] = int(t.get(key) or 0)
    return out


# --------------------------------------------------------------------------- watchdog

PROGRESS_RE = re.compile(r"prompt processing progress, n_tokens = (\d+).*?progress = ([0-9.]+)")


def last_progress(log_text: str) -> tuple[int, float] | None:
    """(n_tokens, fraction) of the last prompt progress line of a server log."""
    found = PROGRESS_RE.findall(log_text)
    if not found:
        return None
    n, frac = found[-1]
    return int(n), float(frac)


def fill_watchdog(elapsed: float, fraction: float | None, since_change: float, spill_mib: int,
                  cfg: Mapping[str, Any]) -> str | None:
    """Why the fill should be stopped now, or None. Projects the fill time from the progress fraction."""
    wd = cfg["watchdog"]
    limit = float(cfg["thresholds"]["fill_s"]) * float(wd["fill_abort_factor"])
    if spill_mib > int(wd["spill_abort_mib"]):
        return f"memory spill: shared memory grew {spill_mib} MiB on a card since load (WDDM paging)"
    if since_change > float(wd["no_progress_s"]):
        return f"no prompt progress for {since_change:.0f} s"
    if elapsed >= float(wd["min_elapsed_s"]) and fraction and fraction > 0:
        projected = elapsed / fraction
        if projected > limit:
            return f"fill too slow: {fraction:.1%} after {elapsed:.0f} s, projected {projected:.0f} s > {limit:.0f} s"
    if elapsed > limit:
        return f"fill took over {limit:.0f} s"
    return None


# --------------------------------------------------------------------------- verdict

def verdict(result: Mapping[str, Any], cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The threshold checks of a finished session; every check has ok, value and limit."""
    th = cfg["thresholds"]
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool | None, value: Any, limit: Any) -> None:
        checks.append({"check": name, "ok": ok, "value": value, "limit": limit})

    fill = result.get("fill") or {}
    fill_s = fill.get("prompt_s")
    add("fill time (s)", fill_s is not None and fill_s <= float(th["fill_s"]), fill_s, f"<= {th['fill_s']}")
    needles = fill.get("correct")
    add("records answered", needles == len(RECORDS), needles, f"= {len(RECORDS)}")
    turns = result.get("turns") or []
    recalls = [ok for t in turns for ok in (t.get("graded") or [])]
    add("recall answers", bool(recalls) and all(recalls), f"{sum(recalls)}/{len(recalls)}", "all")
    decodes = [t["decode_tps"] for t in turns if t.get("kind") == "tool" and t.get("decode_tps")]
    med = round(statistics.median(decodes), 2) if decodes else None
    add("decode, median of tool turns (t/s)", med is not None and med >= float(th["decode_tps"]), med,
        f">= {th['decode_tps']}")
    prompt_s = [t["prompt_s"] for t in turns if t.get("prompt_s") is not None]
    worst = max(prompt_s) if prompt_s else None
    add("slowest turn prompt (s)", worst is not None and worst <= float(th["turn_prompt_s"]), worst,
        f"<= {th['turn_prompt_s']}")
    misses = [t["index"] for t in turns if t.get("cache_miss")]
    add("prompt cache reused every turn", not misses, misses or "none", "no miss")
    mem = result.get("memory") or {}
    spill = mem.get("spill_mib", mem.get("max_shared_growth_mib"))
    add("memory spill (MiB)", spill is None or spill <= int(th["spill_mib"]),
        spill if spill is not None else "not measured", f"<= {th['spill_mib']}")
    return checks


def cache_miss(stats: Mapping[str, Any], previous_total: int) -> bool:
    """A turn re-processed far more than its own new text: the server did not reuse the session prefix."""
    new_n = int(stats.get("new_tokens") or 0)
    return previous_total > 0 and new_n > max(4096, previous_total // 10)
