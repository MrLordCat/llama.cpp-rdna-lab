"""llama-server argv model: canonical flag names, parsing, edits and last-wins view.

Aliases follow common/arg.cpp. The parser consumes the next token as a flag's
value unless the flag is a known no-value switch or the next token looks like
another option (starts with '-' and is not a number).
"""

from __future__ import annotations

from typing import Iterable, Sequence

# Each tuple is (canonical, alias...); canonical follows the spelling the repo's
# serve plans and old bench2 commands use where there is a choice.
_ALIAS_GROUPS: tuple[tuple[str, ...], ...] = (
    ("-m", "--model"),
    ("-c", "--ctx-size"),
    ("-b", "--batch-size"),
    ("-ub", "--ubatch-size"),
    ("-fa", "--flash-attn"),
    ("-ctk", "--cache-type-k"),
    ("-ctv", "--cache-type-v"),
    ("-ngl", "--gpu-layers", "--n-gpu-layers"),
    ("-dev", "--device"),
    ("-sm", "--split-mode"),
    ("-ts", "--tensor-split"),
    ("-t", "--threads"),
    ("-np", "--parallel"),
    ("-ot", "--override-tensor"),
    ("--seed", "-s"),
    ("-fit", "--fit"),
    ("--cache-ram", "-cram"),
    ("--ctx-checkpoints", "-ctxcp", "--swa-checkpoints"),
    ("--host",),
    ("--port",),
    ("--spec-type",),
    ("--spec-draft-n-max",),
    ("--spec-ngram-v2-n-max",),
    ("--spec-ngram-v2-n-match",),
    ("--rpc",),
    ("--cont-batching", "-cb"),
    ("--no-cont-batching", "-nocb"),
    ("--kv-unified", "-kvu"),
    ("--no-kv-unified", "-no-kvu"),
    ("--no-kv-offload", "-nkvo"),
    ("--verbose", "-v", "--log-verbose"),
    ("--alias", "-a"),
    ("--embedding", "--embeddings"),
    ("--spec-draft-model", "-md", "--model-draft"),
    ("--jinja",),
    ("--no-jinja",),
    ("--no-warmup",),
    ("--log-prefix",),
    ("--log-timestamps",),
    ("--no-mmap",),
    ("--mlock",),
    ("--metrics",),
    ("--slots",),
    ("--no-slots",),
    ("--swa-full",),
    ("--no-webui",),
    ("--check-tensors",),
)

ALIASES: dict[str, str] = {}
for _group in _ALIAS_GROUPS:
    for _name in _group:
        ALIASES[_name] = _group[0]

NO_VALUE_FLAGS: frozenset[str] = frozenset(
    ALIASES.get(name, name)
    for name in (
        "--jinja",
        "--no-jinja",
        "--no-warmup",
        "--log-prefix",
        "--log-timestamps",
        "--log-disable",
        "--log-colors",
        "--no-mmap",
        "--mlock",
        "--metrics",
        "--slots",
        "--no-slots",
        "--verbose",
        "-v",
        "--log-verbose",
        "--cont-batching",
        "--no-cont-batching",
        "--kv-unified",
        "--no-kv-unified",
        "--no-kv-offload",
        "--swa-full",
        "--no-webui",
        "--check-tensors",
        "--embedding",
        "--embeddings",
        "--no-context-shift",
        "--no-perf",
        "--no-show-timings",
        "--no-display-prompt",
        "--no-op-offload",
        "--no-repack",
        "--no-direct-io",
        "--no-cache-prompt",
        "--no-cache-idle-slots",
        "--no-models-autoload",
        "--no-webui-mcp-proxy",
        "--no-spec-draft-backend-sampling",
        "--no-ppl",
        "--help",
        "--usage",
        "-h",
    )
)

# Known aliases without a canonical entry above are canonicalized to themselves.
def canonical(name: str) -> str:
    """Canonical spelling of a flag or alias; unknown flags are returned as-is."""
    return ALIASES.get(name, name)

def is_flag(token: str) -> bool:
    return token.startswith("-") and token != "-"

def _is_number(token: str) -> bool:
    text = token.strip()
    if not text:
        return False
    try:
        float(text)
    except ValueError:
        return False
    return True

def _takes_next(flag: str, nxt: str | None) -> bool:
    if nxt is None:
        return False
    if canonical(flag) in NO_VALUE_FLAGS:
        return False
    if is_flag(nxt) and not _is_number(nxt):
        # e.g. -t -1: a negative number is a value; another flag is not
        return False
    return True

def parse(args: Sequence[str]) -> list[tuple[str, str | None]]:
    """Parse argv tokens (without the binary) into (flag, value|None) pairs."""
    out: list[tuple[str, str | None]] = []
    i = 0
    n = len(args)
    while i < n:
        token = str(args[i])
        if not is_flag(token):
            raise ValueError(f"unexpected positional argument at index {i}: {token!r}")
        nxt = str(args[i + 1]) if i + 1 < n else None
        if _takes_next(token, nxt):
            out.append((canonical(token), nxt))
            i += 2
        else:
            out.append((canonical(token), None))
            i += 1
    return out

def to_list(pairs: Iterable[tuple[str, str | None]]) -> list[str]:
    """Flatten (flag, value) pairs back to argv tokens (None values are omitted)."""
    out: list[str] = []
    for flag, value in pairs:
        out.append(flag)
        if value is not None:
            out.append(str(value))
    return out

def _index_of(pairs: Sequence[tuple[str, str | None]], name: str) -> list[int]:
    key = canonical(name)
    return [i for i, (flag, _) in enumerate(pairs) if flag == key]

def has(pairs: Sequence[tuple[str, str | None]], name: str) -> bool:
    return bool(_index_of(pairs, name))

def get(pairs: Sequence[tuple[str, str | None]], name: str) -> str | None:
    """Value of the last occurrence (None when absent or when it is a switch)."""
    indices = _index_of(pairs, name)
    if not indices:
        return None
    return pairs[indices[-1]][1]

def set_value(
    pairs: Sequence[tuple[str, str | None]], name: str, value: str | None
) -> list[tuple[str, str | None]]:
    """Replace every occurrence with one flag (the first position or appended)."""
    key = canonical(name)
    out: list[tuple[str, str | None]] = []
    placed = False
    for flag, old_value in pairs:
        if flag == key:
            if not placed:
                out.append((key, None if value is None else str(value)))
                placed = True
            continue
        out.append((flag, old_value))
    if not placed:
        out.append((key, None if value is None else str(value)))
    return out

def remove(
    pairs: Sequence[tuple[str, str | None]], name: str
) -> list[tuple[str, str | None]]:
    key = canonical(name)
    return [(flag, value) for flag, value in pairs if flag != key]

def duplicates(args: Sequence[str]) -> list[str]:
    """Canonical flags that occur more than once in argv tokens."""
    counts: dict[str, int] = {}
    for flag, _ in parse(args):
        counts[flag] = counts.get(flag, 0) + 1
    return [flag for flag, count in counts.items() if count > 1]

def _apply_spec_type(current: list[str], value: str | None) -> list[str]:
    """common/arg.cpp --spec-type: comma list, additive; a 'none' resets."""
    names = [part.strip() for part in str(value or "").split(",") if part.strip()]
    if "none" in names:
        return ["none"]
    if current == ["none"]:
        current = []
    return current + names

def effective(args: Sequence[str]) -> dict[str, str | None]:
    """Effective server options after llama-server's parsing.

    Last value wins for every flag, except --spec-type, which accumulates like
    common/arg.cpp and is reported as a comma-joined list in order.
    """
    result: dict[str, str | None] = {}
    spec: list[str] = ["none"]
    for flag, value in parse(args):
        if flag == "--spec-type":
            spec = _apply_spec_type(spec, value)
            continue
        result[flag] = value
    if any(canonical(flag) == "--spec-type" for flag, _ in parse(args)):
        result["--spec-type"] = ",".join(spec)
    return result

# Short alias matching the prose names get/set/remove.
set = set_value
