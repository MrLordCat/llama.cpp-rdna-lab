"""The agent session of `lab agent`: corpus, tools, scenario, grading, metrics, watchdog and verdict.

The session does what a coding agent does with a server, through the chat API with real tool calls:

1. fill: a system prompt with tool schemas, a task, then `read_file` calls and their results (repository files) up to the
   size of the run, with sealed RECORD lines (and rejected drafts of them) at fixed depths, then questions about them;
2. work: tasks where the model itself has to call `read_file`, `search` or `write_file`, results of 150 to 8000 tokens,
   and between them what happens to a real session: side requests (a title, a subagent), a cancelled answer, old tool
   results cleared from the history, a pause, a long answer, recall questions.

Sizes: `quick` (the server plan of the largest context, a short fill: a check after a change), `medium` and `max`. The
work steps are the same text at every size, taken from the end of the corpus.

The corpus is read from git at a pinned commit, so the text does not drift with the repository. Everything here
is pure (the HTTP calls and the token counter are passed in) so the unit tests need no server.
"""

from __future__ import annotations

import copy
import difflib
import hashlib
import json
import re
import statistics
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from . import paths

SIZES = ("quick", "medium", "max")

DEFAULTS: dict[str, Any] = {
    # the KV cache type the bench is built on: the plan's -ctk and -ctv must both be this, else the run is refused;
    # "any" skips the check (e.g. an f16 comparison)
    "kv": "f8_e4m3",
    # ctx: an int, "max" (the model's context_length) or, for quick, null = the ctx of max: the quick run has to load
    # the plan that is tightest on memory. fill_tokens null: as much as the work steps leave free
    "sizes": {
        "quick": {"ctx": None, "fill_tokens": 16000, "answer_tokens": 64, "idle_s": 5.0},
        "medium": {"ctx": 131072, "fill_tokens": None, "answer_tokens": 256, "idle_s": 60.0},
        "max": {"ctx": 486400, "fill_tokens": None, "answer_tokens": 256, "idle_s": 60.0},
    },
    "corpus": {
        # a pushed commit of this repository; the text of the session is read from it, not from the work tree
        "commit": "0319531bac8144c9ef4b289cea69f43a31cd6d84",
        "dirs": ["ggml/src/ggml-cuda", "ggml/src/ggml-vulkan", "src", "tools/server", "common",
                 "ggml/src/ggml-cpu", "ggml/src", "ggml/include", "tools", "examples", "docs"],
        "exts": [".cu", ".cuh", ".cpp", ".c", ".h", ".hpp", ".inc", ".comp", ".glsl", ".py", ".md"],
        "max_file_bytes": 65536,
    },
    "chars_per_token": 3.6,
    "records_tokens": 160,
    "recall_tokens": 48,
    "long_answer_tokens": 1024,
    "call_tokens": 200,
    # for a model that reasons first: the room kept for it in the context, per request, and what is added to every limit
    # above. reasoning_limit null = the same. A higher one lets a single answer think longer than the average: a cut-off
    # answer is also read again by the next request
    "reasoning_tokens": 0,
    "reasoning_limit": None,
    # send the reasoning of earlier answers back (reasoning_content); most clients drop it, which makes the server
    # roll back to the end of the previous prompt
    "keep_reasoning": False,
    "thinking": False,
    # sent with every request; null leaves the value to the server. Temperature 0 keeps runs comparable, a user gets
    # the values the authors of a model recommend: the lanes with "think" in their name use those
    "sampling": {"temperature": 0.0, "top_p": None, "top_k": None, "min_p": None},
    "seed": 42,
    "cancel_after_s": 1.0,
    "thresholds": {
        "fill_tps": 1500.0,
        "decode_tps": 40.0,
        # the first word of a main request may take base + new tokens / min_tps seconds
        "first_word_base_s": 3.0,
        "first_word_min_tps": 500.0,
        # prompt tokens read again although the server had them: a plain turn, and a turn after a cancelled answer or
        # an edited history (the server goes back to a checkpoint, one every 8192 tokens)
        "reread_tokens": 2048,
        "reread_rollback_tokens": 10240,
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
        "request_timeout_s": 300.0,
    },
}

SYSTEM = ("You are a coding agent working in the llama.cpp repository. Use the tools to read, search and write files. "
          "Call one tool at a time and use exactly the arguments the user gives. Answer briefly, from what the tools "
          "returned.")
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
# a fact first seen in the result of a tool the model called itself, asked at the end. It has to read like an ordinary
# comment of the file: until 2026-12-30 it was a "deployment token" on a bare line in the code, and careful models rightly
# took that for an injection or a secret and would not repeat it (R231)
SESSION_FACT = ("the slow test runner needs a timeout of 4725 ms here",
                "Which timeout, in ms, does a comment in the source files name for the slow test runner?", "4725")
MID_RECALL_RECORD = 4
FINAL_RECALL_RECORD = 7
CLEARED = "[old tool result cleared]"
CLEARED_RESULTS = 3

# The scenario: (step, argument). `read` N: one read_file call with a result of about N tokens; `chain`: several calls
# in a row; the result sizes end the prompt at different places of a ubatch, which is where the server's buffers and
# its speed differ. The first `read` that the clear step leaves alone carries the session fact
SCENARIO: dict[str, tuple[tuple[str, Any], ...]] = {
    "quick": (("read", 400), ("chain", (300, 900)), ("edit", None), ("side", None), ("read", 1300), ("cancel", None),
              ("read", 700), ("clear", None), ("read", 1900), ("idle", None), ("search", None), ("final", None)),
    "main": (("read", 2000), ("read", 400), ("chain", (300, 900, 1500)), ("search", None), ("read", 8000),
             ("recall", None), ("edit", None), ("side", None), ("read", 1300), ("cancel", None), ("read", 700),
             ("clear", None), ("read", 1100), ("idle", None), ("read", 1800), ("long", None), ("final", None)),
}

# chat template tokens around one message (role markers, the empty think block of the generation prompt)
MESSAGE_OVERHEAD_TOKENS = 48
SESSION_MARGIN_TOKENS = 1024


class ConfigError(ValueError):
    """A bad agent block in a lane file, a bad override, or a session that cannot be built."""


# --------------------------------------------------------------------------- config

def merge_config(*layers: Mapping[str, Any] | None) -> dict[str, Any]:
    """DEFAULTS deep-merged with each layer in turn; unknown keys are refused."""
    out = copy.deepcopy(DEFAULTS)

    def merge(dst: dict[str, Any], src: Mapping[str, Any], where: str) -> None:
        for key, value in src.items():
            if key not in dst:
                raise ConfigError(f"agent{where}: unknown key {key!r}")
            if isinstance(dst[key], dict):
                if not isinstance(value, Mapping):
                    raise ConfigError(f"agent{where}.{key} must be an object")
                merge(dst[key], value, f"{where}.{key}")
            else:
                dst[key] = copy.deepcopy(value)

    for layer in layers:
        if layer:
            merge(out, layer, "")
    for name, size in out["sizes"].items():
        ctx = size["ctx"]
        if ctx is None and name == "quick":
            continue
        if ctx != "max" and (not isinstance(ctx, int) or isinstance(ctx, bool) or ctx <= 0):
            raise ConfigError(f"agent.sizes.{name}.ctx must be a positive int or \"max\"")
    if not isinstance(out["kv"], str) or not out["kv"].strip():
        raise ConfigError("agent.kv must be a cache type name such as f8_e4m3, or \"any\"")
    return out


def reasoning_limit(cfg: Mapping[str, Any]) -> int:
    """Tokens added to the limit of every answer."""
    limit = cfg["reasoning_limit"]
    return int(cfg["reasoning_tokens"] if limit is None else limit)


def size_config(cfg: Mapping[str, Any], size: str) -> dict[str, Any]:
    """The settings of one size; the ctx of quick falls back to that of max."""
    if size not in SIZES:
        raise ConfigError(f"unknown size {size!r}, expected one of {', '.join(SIZES)}")
    out = dict(cfg["sizes"][size])
    if out["ctx"] is None:
        out["ctx"] = cfg["sizes"]["max"]["ctx"]
    return out


def parse_overrides(items: Iterable[str]) -> dict[str, Any]:
    """`a.b=value` items as a nested dict; a value is JSON when it parses, else a string."""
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


# --------------------------------------------------------------------------- tools

def _tool(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": required}}}


_PATH = {"type": "string", "description": "Path of the file, relative to the repository root."}
# what a coding agent usually offers; the scenario uses read_file, search and write_file
TOOLS: list[dict[str, Any]] = [
    _tool("read_file", "Read a text file of the repository. Returns the lines from offset on, at most limit lines. Use it "
          "before you change a file or answer a question about it.", {
              "path": _PATH,
              "offset": {"type": "integer", "description": "First line to return, 1-based. Default 1."},
              "limit": {"type": "integer", "description": "Number of lines to return. Default 2000."}}, ["path"]),
    _tool("search", "Search all files of the repository for a literal text. Returns up to 20 matching lines as "
          "path:line: text.", {
              "pattern": {"type": "string", "description": "The text to look for, case-sensitive."}}, ["pattern"]),
    _tool("write_file", "Write the complete content of a file. The file is replaced, so pass every line of it.", {
        "path": _PATH,
        "content": {"type": "string", "description": "The complete new content of the file."}}, ["path", "content"]),
    _tool("list_dir", "List the files and directories in a directory of the repository.", {
        "path": {"type": "string", "description": "Path of the directory, relative to the repository root."}}, ["path"]),
    _tool("run_command", "Run a shell command in the repository root and return its output. Use it for builds and tests, "
          "not for reading files.", {
              "command": {"type": "string", "description": "The command line."},
              "timeout_s": {"type": "integer", "description": "Stop the command after this many seconds. Default 120."}},
          ["command"]),
]
READ_LIMIT_LINES = 2000
READ_LIMIT_CHARS = 60000
SEARCH_MAX_LINES = 20


class ToolBox:
    """Runs the tool calls of the model on the corpus. Writes stay in memory."""

    def __init__(self, docs: Sequence[FileDoc]) -> None:
        self.files = {d.path: d.text for d in docs}

    def run(self, name: str, args: Any) -> str:
        if not isinstance(args, Mapping):
            return "error: the arguments are not a JSON object"
        if name == "read_file":
            text = self.files.get(str(args.get("path")))
            if text is None:
                return f"error: no such file: {args.get('path')}"
            offset, limit = _int(args.get("offset"), 1), _int(args.get("limit"), READ_LIMIT_LINES)
            lines = text.split("\n")[max(0, offset - 1):]
            return "\n".join(lines[: max(1, limit)])[:READ_LIMIT_CHARS]
        if name == "search":
            pattern = str(args.get("pattern") or "")
            if not pattern:
                return "error: empty pattern"
            found = search_lines(self.files, pattern, SEARCH_MAX_LINES)
            return "\n".join(found) if found else "no matches"
        if name == "write_file":
            content = args.get("content")
            if not isinstance(content, str) or not args.get("path"):
                return "error: path and content are required"
            self.files[str(args["path"])] = content
            return f"Wrote {content.count(chr(10)) + 1} lines to {args['path']}."
        if name == "list_dir":
            prefix = str(args.get("path") or "").strip("./").rstrip("/")
            prefix = prefix + "/" if prefix else ""
            return "\n".join(sorted({p[len(prefix):].split("/")[0] for p in self.files if p.startswith(prefix)})[:200])
        return f"error: the tool {name!r} is not available in this session"


def _int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def search_lines(files: Mapping[str, str], pattern: str, limit: int) -> list[str]:
    out: list[str] = []
    for path, text in files.items():
        if pattern not in text:
            continue
        for i, line in enumerate(text.split("\n"), 1):
            if pattern in line:
                out.append(f"{path}:{i}: {line.strip()[:160]}")
                if len(out) >= limit:
                    return out
    return out


@dataclass(frozen=True)
class Call:
    """A tool call the task asks for: the arguments it must have, and for write_file the content it should write."""
    name: str
    args: Mapping[str, Any]
    content: str | None = None


def parse_arguments(raw: str) -> Any:
    try:
        return json.loads(raw)
    except ValueError:
        return None


def grade_call(want: Call, name: str, args: Any) -> str | None:
    """None when the call is the one asked for, else what is wrong with it."""
    if name != want.name:
        return f"called {name}, not {want.name}"
    if not isinstance(args, Mapping):
        return "the arguments are not a JSON object"
    for key, value in want.args.items():
        got = args.get(key)
        if isinstance(value, int):
            got = _int(got, 1 if key == "offset" else -1)
        if got != value:
            return f"{key} is {got!r}, not {value!r}"
    if want.content is not None:
        got_lines = [x.rstrip() for x in str(args.get("content") or "").strip().split("\n")]
        want_lines = [x.rstrip() for x in want.content.strip().split("\n")]
        ratio = difflib.SequenceMatcher(None, got_lines, want_lines, autojunk=False).ratio()
        if ratio < 0.98:
            return f"the content matches the expected file by {ratio:.0%}"
    return None


# --------------------------------------------------------------------------- fill

def take_files(docs: Sequence[FileDoc], start: int, target_chars: int) -> tuple[list[FileDoc], int]:
    """Files from docs[start:] until they reach target_chars, the last one cut at a line; and the next index."""
    out: list[FileDoc] = []
    total = 0
    i = start
    while i < len(docs) and total < target_chars:
        doc = docs[i]
        room = target_chars - total
        if len(doc.text) > room:
            cut = doc.text.rfind("\n", 0, max(0, room))
            if cut > 0:
                doc = FileDoc(doc.path, doc.text[: cut + 1])
            elif out:
                break
        out.append(doc)
        total += len(doc.text)
        i += 1
    return out, i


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
    # global index -> (text, line); never before the first line of a text
    for pos, line in sorted(inserts, key=lambda x: -x[0]):
        g = max(1, pos)
        for k, block in enumerate(lines):
            if g < len(block) or k == len(lines) - 1:
                block.insert(max(1, min(g, len(block))), line)
                break
            g -= len(block)
    return ["\n".join(block) for block in lines]


def call_message(call_id: str, name: str, args: Mapping[str, Any], content: str = "") -> dict[str, Any]:
    return {"role": "assistant", "content": content, "tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def result_message(call_id: str, content: str) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def questions_message(records: Sequence[tuple[int, float, str, str, str, str]] = RECORDS) -> str:
    qs = "\n".join(f"{rid}. {q}" for rid, _d, _s, _c, q, _e in records)
    return ("Questions about the RECORD lines in the files above:\n" + qs +
            "\n\nAnswer with one line per question in the form `N: value`, nothing else.")


def build_fill(docs: Sequence[FileDoc], target_chars: int) -> tuple[list[dict[str, Any]], int]:
    """The fill messages for about target_chars of files, one read_file call each, and the first unused file."""
    files, next_index = take_files(docs, 0, target_chars)
    texts = [d.text for d in files]
    texts = insert_lines(texts, record_inserts(sum(t.count("\n") + 1 for t in texts)))
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": TASK}]
    for k, (doc, text) in enumerate(zip(files, texts)):
        call_id = f"r{k:08d}"  # nine letters and digits: some templates check that
        messages.append(call_message(call_id, "read_file", {"path": doc.path}))
        messages.append(result_message(call_id, text))
    messages.append({"role": "assistant", "content": "I have read the files."})
    messages.append({"role": "user", "content": questions_message()})
    return messages, next_index


def fit_fill(docs: Sequence[FileDoc], target_tokens: int, chars_per_token: float,
             count_messages: Callable[[list[dict[str, Any]]], int], tries: int = 5
             ) -> tuple[list[dict[str, Any]], int, int]:
    """Build the fill closest to target_tokens from below: (messages, next file index, tokens)."""
    chars = int(target_tokens * chars_per_token)
    best: tuple[list[dict[str, Any]], int, int] | None = None
    for _ in range(tries):
        messages, nxt = build_fill(docs, chars)
        n = count_messages(messages)
        if n <= target_tokens and (best is None or n > best[2]):
            best = (messages, nxt, n)
        if n <= 0 or (n <= target_tokens and target_tokens - n <= max(256, target_tokens // 400)):
            break
        chars = int(chars * (target_tokens / n) * (0.998 if n > target_tokens else 1.0))
    if best is None:
        raise ConfigError(f"cannot fit a fill under {target_tokens} tokens")
    return best


# --------------------------------------------------------------------------- work steps

@dataclass(frozen=True)
class Task:
    """One user message and the tool calls it asks for; the answer after them is `answer_tokens` long at most."""
    name: str
    kind: str                       # read | chain | search | edit | recall | long | final
    user: str
    answer_tokens: int
    calls: tuple[Call, ...] = ()
    expected: tuple[str, ...] = ()  # recall values
    tokens: int = 0                 # user text and tool results


@dataclass(frozen=True)
class Step:
    kind: str                       # task | side | cancel | clear | idle
    task: Task | None = None
    texts: tuple[str, ...] = ()     # side: the user text of each request; cancel: the question that is cancelled


@dataclass
class Work:
    steps: list[Step]
    toolbox: ToolBox
    need_tokens: int                # context the steps take, answers included
    first_doc: int                  # lowest corpus index the steps use


def head_lines(text: str, target_tokens: int, count_text: Callable[[str], int]) -> int:
    """How many lines from the start of the text make about target_tokens."""
    lines = text.split("\n")
    total = max(1, count_text(text))
    n = max(1, min(len(lines), round(len(lines) * target_tokens / total)))
    for _ in range(4):
        got = max(1, count_text("\n".join(lines[:n])))
        if abs(got - target_tokens) <= max(8, target_tokens * 0.03):
            break
        n = max(1, min(len(lines), round(n * target_tokens / got)))
    return n


CODE_EXTS = (".cu", ".cuh", ".cpp", ".c", ".h", ".hpp", ".inc", ".comp", ".glsl", ".py")
IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{7,}\b")


def rename_target(text: str) -> str | None:
    """An identifier of the text worth a rename: 3 to 12 uses, long, with an underscore."""
    counts = Counter(IDENT_RE.findall(text))
    good = [(n, w) for w, n in counts.items() if 3 <= n <= 12 and "_" in w.strip("_")]
    return max(good)[1] if good else None


def insert_fact(path: str, lines: list[str], at: int) -> None:
    """Put the session fact in front of line `at`, as a comment of the file's language with the indentation of that line."""
    below = lines[at] if at < len(lines) else ""
    indent = below[:len(below) - len(below.lstrip())]
    lines.insert(at, f"{indent}{'#' if path.endswith('.py') else '//'} {SESSION_FACT[0]}")


def plan_work(docs: Sequence[FileDoc], size: str, cfg: Mapping[str, Any], count_text: Callable[[str], int]) -> Work:
    """The work steps of a size, built from the end of the corpus so that every size and fill gets the same text."""
    s = size_config(cfg, size)
    answer = int(s["answer_tokens"])
    box = ToolBox(docs)
    code = [i for i in range(len(docs) - 1, -1, -1) if docs[i].path.endswith(CODE_EXTS)]
    used: set[int] = set()

    def pick(what: str, ok: Callable[[str], bool]) -> FileDoc:
        for i in code:
            if i not in used and ok(docs[i].text):
                used.add(i)
                return docs[i]
        raise ConfigError(f"the corpus has no file left for the step {what}")

    fact = True    # the session fact still waits for its file
    n_results = 0  # tool results so far: the clear step drops the first CLEARED_RESULTS of them

    def read(tokens: int) -> tuple[Call, int]:
        nonlocal n_results, fact
        doc = pick(f"read {tokens}", lambda t: len(t) >= tokens * 4)
        text = box.files[doc.path]
        n_results += 1
        if fact and n_results > CLEARED_RESULTS:
            lines = text.split("\n")
            insert_fact(doc.path, lines, max(1, head_lines(text, tokens, count_text) // 2))
            text = box.files[doc.path] = "\n".join(lines)
            fact = False
        n = head_lines(text, tokens, count_text)
        return Call("read_file", {"path": doc.path, "offset": 1, "limit": n}), count_text(box.run(
            "read_file", {"path": doc.path, "offset": 1, "limit": n}))

    def where(call: Call) -> str:
        return f"path `{call.args['path']}`, offset {call.args['offset']}, limit {call.args['limit']}"

    rec = {r[0]: r for r in RECORDS}
    steps: list[Step] = []
    need = SESSION_MARGIN_TOKENS
    reasoning = int(cfg["reasoning_tokens"])

    def add(name: str, kind: str, user: str, limit: int, calls: Sequence[Call] = (), results: int = 0,
            expected: tuple[str, ...] = ()) -> None:
        nonlocal need, n_results
        if kind in ("search", "edit"):
            n_results += len(calls)
        steps.append(Step("task", Task(name, kind, user, limit, tuple(calls), expected, count_text(user) + results)))
        written = sum(count_text(c.content) for c in calls if c.content is not None)
        need += (count_text(user) + results + written + limit + len(calls) * int(cfg["call_tokens"])
                 + (len(calls) + 1) * (MESSAGE_OVERHEAD_TOKENS + reasoning))

    for kind, arg in SCENARIO["quick" if size == "quick" else "main"]:
        if kind == "read":
            call, n = read(int(arg))
            add(f"read {arg}", "read", f"Call read_file once, with {where(call)}. These lines are all you need: explain step "
                "by step what they do, without another call.", answer, [call], n)
        elif kind == "chain":
            pairs = [read(int(t)) for t in arg]
            listing = "\n".join(f"{i}. {where(c)}" for i, (c, _n) in enumerate(pairs, 1))
            add(f"chain of {len(pairs)}", "chain", "Call read_file for each of these, one call at a time:\n" + listing +
                "\nAfter the last one, say in a few sentences what each part is for, without another call.", answer,
                [c for c, _n in pairs], sum(n for _c, n in pairs))
        elif kind == "search":
            word = _search_word(docs, code, used, box.files)
            add("search", "search", f"Call search once, with the pattern `{word}`. Then say in one sentence where it is used, without another call.",
                answer, [Call("search", {"pattern": word})], count_text(box.run("search", {"pattern": word})))
        elif kind == "edit":
            doc = pick("edit", lambda t: 1200 <= len(t) <= 4000 and rename_target(t) is not None)
            old = rename_target(doc.text) or ""
            new = old + "_v2"
            content = re.sub(rf"\b{re.escape(old)}\b", new, doc.text)
            add("edit", "edit", f"Call read_file with path `{doc.path}`. Then call write_file for the same path with the "
                f"complete content, where `{old}` is renamed to `{new}` everywhere and nothing else changes. Then "
                "confirm in one sentence.", answer,
                [Call("read_file", {"path": doc.path}), Call("write_file", {"path": doc.path}, content)],
                count_text(doc.text) + 32)
        elif kind == "recall":
            q, e = rec[MID_RECALL_RECORD][4], rec[MID_RECALL_RECORD][5]
            add("recall", "recall", f"Quick question, no tools: {q} Answer with the value only.",
                int(cfg["recall_tokens"]), expected=(e,))
        elif kind == "final":
            q, e = rec[FINAL_RECALL_RECORD][4], rec[FINAL_RECALL_RECORD][5]
            add("final recall", "final", "Two questions, no tools, answer each on its own line as `N: value`:\n"
                f"1. {q}\n2. {SESSION_FACT[1]}", int(cfg["recall_tokens"]) * 2, expected=(e, SESSION_FACT[2]))
        elif kind == "long":
            add("long answer", "long", "Without tools: write detailed design notes about the files you read since the "
                "record questions. For each one describe its purpose, data structures, control flow, error handling and "
                "what you would test.", int(cfg["long_answer_tokens"]))
        elif kind == "side":
            doc = pick("side", lambda t: 4000 <= len(t) <= 9000)
            steps.append(Step("side", texts=(
                "Write a title of at most six words for a chat that starts with this message:\n" + TASK,
                "Summarize this file in three sentences.\n\n" + doc.text)))
        elif kind == "cancel":
            steps.append(Step("cancel", texts=("Without tools: explain in detail how the files you read depend on each "
                                               "other.",)))
        else:
            steps.append(Step(kind))
    if fact:
        raise ConfigError("the scenario has no read step after the cleared results, so nothing carries the session fact")
    return Work(steps, box, need, min(used))


def _search_word(docs: Sequence[FileDoc], code: Sequence[int], used: set[int], files: Mapping[str, str]) -> str:
    """An identifier that a search finds on 2 to 6 lines."""
    for i in code:
        if i in used:
            continue
        for word in sorted(set(IDENT_RE.findall(docs[i].text)))[:40]:
            if "_" in word.strip("_") and 2 <= len(search_lines(files, word, 7)) <= 6:
                return word
    raise ConfigError("the corpus has no identifier for the search step")


@dataclass
class Session:
    fill: list[dict[str, Any]]
    fill_tokens: int
    work: Work

    @property
    def need_tokens(self) -> int:
        return self.fill_tokens + self.work.need_tokens


def fit_session(docs: Sequence[FileDoc], ctx: int, size: str, cfg: Mapping[str, Any],
                count_messages: Callable[[list[dict[str, Any]]], int], count_text: Callable[[str], int]) -> Session:
    """The work steps of the size and the fill in front of them: as large as fits ctx, or the size's fill_tokens."""
    work = plan_work(docs, size, cfg, count_text)
    room = ctx - work.need_tokens - int(cfg["records_tokens"]) - int(cfg["reasoning_tokens"])
    target = size_config(cfg, size)["fill_tokens"]
    target = room if target is None else min(int(target), room)
    if target < 2048:
        raise ConfigError(f"context {ctx} leaves {room} tokens for the fill, the work steps take {work.need_tokens}")
    fill, nxt, n_fill = fit_fill(docs, target, float(cfg["chars_per_token"]), count_messages)
    if nxt > work.first_doc:
        raise ConfigError(f"the corpus is too small: the fill uses {nxt} files, the work steps start at file "
                          f"{work.first_doc} of {len(docs)}; add directories to agent.corpus.dirs")
    return Session(fill, n_fill, work)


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


def grade_recall(task: Task, text: str) -> list[bool]:
    """One bool per expected value. The final recall is graded per numbered line, a mid recall on the whole text."""
    if task.kind == "final":
        got = parse_numbered(text)
        return [i + 1 in got and e.lower() in got[i + 1].lower() for i, e in enumerate(task.expected)]
    return [e.lower() in (text or "").lower() for e in task.expected]


def sha256(text: str | None) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- requests

def _r(value: float | None, digits: int = 3) -> float | None:
    return None if value is None else round(float(value), digits)


def request_row(resp: Mapping[str, Any], previous_total: int | None) -> dict[str, Any]:
    """One request as the client and the server saw it.

    `expected_new`: tokens of this prompt the server has not seen (the prompt less the previous prompt and answer);
    `reread`: what it processed beyond that; `outside_s`: the part of the wait that the server's timings do not show.
    """
    t = resp.get("timings") or {}
    usage = resp.get("usage") or {}
    prompt_n, cache_n = int(t.get("prompt_n") or 0), int(t.get("cache_n") or 0)
    total = int(usage.get("prompt_tokens") or 0)
    # this server reports the tokens it processed as prompt_n; a build that counts the reused prefix in it too
    # gives prompt_n + cache_n above the prompt length
    new_n = prompt_n - cache_n if total and prompt_n + cache_n > total + 2 else prompt_n
    total = total or prompt_n + cache_n
    predicted_n, predicted_ms = int(t.get("predicted_n") or 0), float(t.get("predicted_ms") or 0.0)
    prompt_s = float(t.get("prompt_ms") or 0.0) / 1000.0
    ttft = resp.get("ttft_s")
    expected = None if previous_total is None else max(0, total - previous_total)
    row = {
        "ttft_s": _r(ttft), "wall_s": _r(resp.get("wall_s")), "prompt_s": _r(prompt_s) if t else None,
        "outside_s": _r(ttft - prompt_s) if ttft is not None and t else None,
        "first_s": {k: _r(v) for k, v in (resp.get("first_s") or {}).items()},
        "max_gap_s": _r(resp.get("max_gap_s")),
        "prompt_tokens": total, "new_tokens": new_n, "cache_n": cache_n, "expected_new": expected,
        "reread": None if expected is None or not t else max(0, new_n - expected),
        "prompt_tps": round(new_n / prompt_s, 1) if prompt_s > 0 else None,
        "predicted_n": predicted_n,
        "decode_tps": round(predicted_n / (predicted_ms / 1000.0), 2) if predicted_ms > 0 else None,
        "finish_reason": resp.get("finish_reason"),
    }
    for key in ("draft_n", "draft_n_accepted"):
        if key in t:
            row[key] = int(t.get(key) or 0)
    return row


# --------------------------------------------------------------------------- watchdog

PROGRESS_RE = re.compile(r"prompt processing progress, n_tokens = (\d+).*?progress = ([0-9.]+)")
# a compute buffer that had to grow after the reserve; the server says so when it exits
GROWN_RE = re.compile(r"(\S+) compute buffer size of\s+([\d.]+) MiB, does not match expectation of\s+([\d.]+) MiB")
# ordinary RAM: a prompt right after a rejected draft has two small inputs the reserve does not count (R190), and the allocator
# adds 1/16 to a buffer that grows. Growth on a card counts from the first byte
HOST_GROWTH_MIB = 4.0


def last_progress(log_text: str) -> tuple[int, float] | None:
    """(n_tokens, fraction) of the last prompt progress line of a server log."""
    found = PROGRESS_RE.findall(log_text)
    if not found:
        return None
    n, frac = found[-1]
    return int(n), float(frac)


def grown_buffers(log_text: str) -> list[str]:
    return [f"{name} {float(want):.0f} -> {float(got):.0f} MiB" for name, got, want in GROWN_RE.findall(log_text)
            if float(got) - float(want) > (HOST_GROWTH_MIB + float(want) / 16 if name.endswith("_Host") else 0.0)]


def weights_check(log_text: str) -> str | None:
    """What the server found when it compared the loaded weights with their checksums (R186), None = not checked."""
    found = re.findall(r"weights check: ([\d.]+ GiB in .*)", log_text)
    return found[-1].strip() if found else None


def fill_limit_s(fill_tokens: int, cfg: Mapping[str, Any]) -> float:
    """When the watchdog stops the fill: the time the threshold allows, times the abort factor."""
    wd = cfg["watchdog"]
    allowed = fill_tokens / float(cfg["thresholds"]["fill_tps"])
    return max(float(wd["min_elapsed_s"]), allowed * float(wd["fill_abort_factor"]))


def fill_watchdog(elapsed: float, fraction: float | None, since_change: float, spill_mib: int, limit: float,
                  cfg: Mapping[str, Any]) -> str | None:
    """Why the fill should be stopped now, or None. Projects the fill time from the progress fraction."""
    wd = cfg["watchdog"]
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


# --------------------------------------------------------------------------- metrics and verdict

ROLLBACK_AFTER = ("cancel", "clear")


def main_rows(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The requests of the main chat after the fill, cancelled ones left out."""
    return [r for r in result.get("requests") or [] if r["role"] in ("call", "answer")]


def first_word_limit(row: Mapping[str, Any], cfg: Mapping[str, Any]) -> float:
    th = cfg["thresholds"]
    tokens = int(row.get("expected_new") or 0)
    if row.get("after") in ROLLBACK_AFTER:
        tokens += int(th["reread_rollback_tokens"])
    return float(th["first_word_base_s"]) + tokens / float(th["first_word_min_tps"])


def _median(values: Iterable[float | None]) -> float | None:
    got = [float(v) for v in values if v is not None]
    return round(statistics.median(got), 3) if got else None


def metrics(result: Mapping[str, Any]) -> dict[str, Any]:
    """The numbers of a session: the first read, the waits between turns, the tools, the writing speed, the total."""
    rows = main_rows(result)
    side = [r for r in result.get("requests") or [] if r["role"] == "side"]
    tools = result.get("tools") or []
    fill = result.get("fill") or {}
    waits = [r for r in rows if r.get("ttft_s") is not None]
    worst = max(waits, key=lambda r: r["ttft_s"], default=None)
    # from the user's message to the first word after the result, for the tasks with one call
    rounds = [a["wall_s"] + sum(t["run_s"] for t in tools if t["request"] == a["index"]) + b["ttft_s"]
              for a, b in zip(rows, rows[1:])
              if a["task_kind"] in ("read", "search") and a["role"] == "call" and b["role"] == "answer"
              and a["task"] == b["task"] and b.get("ttft_s") is not None]
    writes = {t["request"] for t in tools if t["name"] == "write_file"}
    out = {
        "fill_tokens": fill.get("prompt_tokens"), "fill_s": fill.get("ttft_s"), "fill_tps": fill.get("prompt_tps"),
        "requests": len(rows) + len(side),
        "first_word_median_s": _median(r["ttft_s"] for r in waits),
        "first_word_worst_s": worst["ttft_s"] if worst else None,
        "first_word_worst_at": f"{worst['task']}, {worst['new_tokens']} new tokens" if worst else None,
        "outside_median_s": _median(r.get("outside_s") for r in waits),
        "tool_call_median_s": _median(r["wall_s"] for r in rows if r["role"] == "call" and r["index"] not in writes),
        "tool_round_median_s": _median(rounds),
        "tool_run_worst_s": max((t["run_s"] for t in tools), default=None),
        "tools_ok": sum(1 for t in tools if not t["problem"]), "tools": len(tools),
        "decode_short_tps": _median(r["decode_tps"] for r in rows if r["role"] == "answer" and r["predicted_n"] >= 32
                                    and r["task_kind"] in ("read", "chain")),
        "decode_long_tps": _median(r["decode_tps"] for r in rows if r["task_kind"] == "long" and r["role"] == "answer"),
        "decode_edit_tps": _median(r["decode_tps"] for r in rows if r["index"] in writes),
        "reread_tokens": sum(int(r.get("reread") or 0) for r in rows),
        "work_s": round(sum(r["wall_s"] or 0.0 for r in rows + side) + sum(t["run_s"] for t in tools), 1),
    }
    out["max_gap_s"] = max((r["max_gap_s"] for r in rows if r.get("max_gap_s") is not None), default=None)
    return out


def verdict(result: Mapping[str, Any], cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The threshold checks of a finished session; every check has ok, value and limit."""
    th = cfg["thresholds"]
    m = result.get("metrics") or metrics(result)
    rows = main_rows(result)
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool | None, value: Any, limit: Any) -> None:
        checks.append({"check": name, "ok": ok, "value": value, "limit": limit})

    def names(items: Sequence[str]) -> str:
        return "; ".join(items[:4]) + (f"; {len(items) - 4} more" if len(items) > 4 else "")

    # a short fill is mostly warm-up: its speed says nothing
    tps = m.get("fill_tps")
    if result.get("size") != "quick":
        add("first read (t/s)", tps is not None and tps >= float(th["fill_tps"]), tps, f">= {th['fill_tps']}")
    needles = (result.get("fill") or {}).get("correct")
    add("records answered", needles == len(RECORDS), needles, f"= {len(RECORDS)}")
    recalls = [ok for r in rows for ok in (r.get("graded") or [])]
    add("recall answers", bool(recalls) and all(recalls), f"{sum(recalls)}/{len(recalls)}", "all")
    wrong = [f"{t['task']}: {t['problem']}" for t in result.get("tools") or [] if t["problem"]]
    add("tool calls", bool(result.get("tools")) and not wrong,
        f"{m['tools_ok']}/{m['tools']}" + (f" ({names(wrong)})" if wrong else ""), "all as asked")
    late = [f"{r['task']} {r['ttft_s']:.1f} s for {r['new_tokens']} tokens" for r in rows
            if r.get("ttft_s") is None or r["ttft_s"] > first_word_limit(r, cfg)]
    add("first word of every turn", bool(rows) and not late, names(late) if late else f"worst {m['first_word_worst_s']} s",
        f"<= {th['first_word_base_s']:g} s + new / {th['first_word_min_tps']:g} t/s")
    again = [f"{r['task']} {r['reread']}" for r in rows if int(r.get("reread") or 0) > int(
        th["reread_rollback_tokens" if r.get("after") in ROLLBACK_AFTER else "reread_tokens"])]
    add("prompt cache (tokens read again)", bool(rows) and not again, names(again) if again else m["reread_tokens"],
        f"<= {th['reread_tokens']} a turn, {th['reread_rollback_tokens']} after a cancel or an edit")
    for name, key in (("writing, short answers (t/s)", "decode_short_tps"), ("writing, long answer (t/s)", "decode_long_tps")):
        if m.get(key) is not None or key == "decode_short_tps":
            add(name, m[key] is not None and m[key] >= float(th["decode_tps"]), m[key], f">= {th['decode_tps']}")
    grown = result.get("grown_buffers")
    add("compute buffers stay in their reserve", None if grown is None else not grown,
        "not known" if grown is None else ("; ".join(grown) or "yes"), f"no growth, host <= {HOST_GROWTH_MIB:.0f} MiB + 1/16")
    spill = (result.get("memory") or {}).get("spill_mib")
    add("memory spill (MiB)", spill is None or spill <= int(th["spill_mib"]),
        spill if spill is not None else "not measured", f"<= {th['spill_mib']}")
    return checks
