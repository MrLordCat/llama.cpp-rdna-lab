"""Response comparison: text and logprob fingerprints, divergences and deltas."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any


def _message(resp: dict[str, Any]) -> dict[str, Any]:
    choices = resp.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return {}
    message = choices[0].get("message")
    return message if isinstance(message, dict) else {}


def text_of(resp: dict[str, Any]) -> str:
    """Visible answer text of the first choice ('' when missing)."""
    content = _message(resp).get("content")
    return content if isinstance(content, str) else ""


def response_sha256(resp: dict[str, Any]) -> str:
    """Fingerprint of check.py save(): sha256 of [content, reasoning_content]."""
    message = _message(resp)
    parts = [message.get("content"), message.get("reasoning_content")]
    data = json.dumps(parts, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def logprob_seq(resp: dict[str, Any]) -> list[tuple[str, float]]:
    """Chosen-token (token, logprob) sequence from choices[0].logprobs.content."""
    choices = resp.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return []
    logprobs = choices[0].get("logprobs") or {}
    content = logprobs.get("content") if isinstance(logprobs, dict) else None
    if not content:
        return []
    return [(entry["token"], entry["logprob"]) for entry in content]


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def nonfinite_logprobs(seq: list[tuple[str, Any]]) -> int:
    """Entries whose logprob is not a finite number (llama-server writes a NaN logprob as null)."""
    return sum(1 for _, logprob in seq if not _finite(logprob))


def logprob_sha256(seq: list[tuple[str, float]]) -> str:
    """Hash of the logprob sequence; json writes floats by repr, so 1e-7 changes it."""
    return hashlib.sha256(json.dumps(seq).encode("utf-8")).hexdigest()


def compare_logprobs(
    a_seq: list[tuple[str, float]], b_seq: list[tuple[str, float]]
) -> dict[str, Any]:
    """Compare two chosen-token sequences like zero_draft.py."""
    diffs = [
        index
        for index, (left, right) in enumerate(zip(a_seq, b_seq))
        if left != right
    ]
    first_diff = None
    if diffs:
        index = diffs[0]
        a_token, a_lp = a_seq[index]
        b_token, b_lp = b_seq[index]
        first_diff = (index, a_token, b_token, a_lp, b_lp)
    max_abs_dlogprob = max(
        (
            abs(left[1] - right[1])
            for left, right in zip(a_seq, b_seq)
            if left[0] == right[0] and _finite(left[1]) and _finite(right[1])
        ),
        default=0.0,
    )
    return {
        "equal": a_seq == b_seq,
        "n_a": len(a_seq),
        "n_b": len(b_seq),
        "n_diff_tokens": len(diffs),
        "first_diff": first_diff,
        "max_abs_dlogprob": max_abs_dlogprob,
    }


def _first_text_diff_char(a: str, b: str) -> int | None:
    if a == b:
        return None
    for index, (left, right) in enumerate(zip(a, b)):
        if left != right:
            return index
    return min(len(a), len(b))


def compare_responses(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Compare two chat-completion responses."""
    seq_a = logprob_seq(a)
    seq_b = logprob_seq(b)
    logprobs = compare_logprobs(seq_a, seq_b) if (seq_a or seq_b) else None
    sha_a = response_sha256(a)
    sha_b = response_sha256(b)
    return {
        "text_equal": sha_a == sha_b,
        "text_sha_a": sha_a,
        "text_sha_b": sha_b,
        "logprobs": logprobs,
        "first_text_diff_char": _first_text_diff_char(text_of(a), text_of(b)),
    }
