"""Run-time helpers for the bench2 context templates (record-questions, atlas-long).

Texts and facts come from the JSON templates in configs/lab/prompts/; this module performs the same
string assembly and answer grading as build_logs/d144-answer-check/close_split_k.py and check.py.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from . import prompts
from .compare import response_sha256

CONTEXT_MARKER = "## CONTEXT\n"
RESPONSE_MARKER = "\n## RESPONSE"


def split_bench2_prompt(prompt: str) -> tuple[str, str, str]:
    """Split a bench2 synthetic prompt into (head, body, tail).

    head ends with "## CONTEXT\\n"; body is the context text; tail starts with "\\n## RESPONSE" and runs to
    the end. head + body + tail == prompt. bench2's prompt template is coupled to these markers (trap 5).
    """
    if not isinstance(prompt, str):
        raise ValueError("prompt must be a string")
    start = prompt.find(CONTEXT_MARKER)
    if start < 0:
        raise ValueError(f"bench2 prompt has no {CONTEXT_MARKER!r} marker")
    body_start = start + len(CONTEXT_MARKER)
    end = prompt.rfind(RESPONSE_MARKER)
    if end < body_start:
        raise ValueError(f"bench2 prompt has no {RESPONSE_MARKER!r} marker after the context")
    return prompt[:body_start], prompt[body_start:end], prompt[end:]


def _template(name: str) -> dict[str, Any]:
    return prompts.load_template(name)


def _record_item(doc: dict[str, Any], name: str) -> dict[str, Any]:
    for item in doc["items"]:
        if item["id"] == name:
            return item
    raise KeyError(name)


def record_task(prompt: str, name: str) -> tuple[str, str]:
    """Same output as close_split_k.task(prompt, name)."""
    doc = _template("record-questions")
    item = _record_item(doc, name)
    _, body, _ = split_bench2_prompt(prompt)
    place = body.index("\n", len(body) // 2) if item["position"] == "middle" else 0
    text = (
        f"{doc['preamble']}\n\n{body[:place]}\n\n{item['fact']}\n\n{body[place:]}\n\n{item['decoy']}\n\n"
        f"{item['question']} {doc['reply_suffix']}"
    )
    return text, item["expected"]


ATLAS_EXPECTED: dict[str, Any] = _template("atlas-long")["expected"]


def atlas_question(prompt: str) -> str:
    """Same output as check.long_question(prompt)."""
    doc = _template("atlas-long")
    _, body, _ = split_bench2_prompt(prompt)
    marker = body.find("\n", len(body) // 2)
    return (
        f"{doc['preamble']}\n\n{doc['record']}\n\n{body[:marker]}\n\n{doc['ledger']}\n\n"
        f"{body[marker:]}\n\n{doc['draft']}\n\n{doc['question']}"
    )


def grade(text: str | None, expected: Any) -> bool | None:
    """Same correctness rule as the check.py save(): JSON for dict expected, stripped equality otherwise."""
    if isinstance(expected, dict):
        try:
            plain = (text or "").strip()
            fenced = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", plain, re.DOTALL)
            answer = json.loads(fenced.group(1) if fenced else plain)
            return answer == expected
        except json.JSONDecodeError:
            return False
    if expected is not None:
        return (text or "").strip() == expected
    return None


def answer_record(prompt: str, response: dict[str, Any], expected: Any = None) -> dict[str, Any]:
    """The record check.py save() writes for one answer (without the file write and print)."""
    choice = response["choices"][0]
    message = choice["message"]
    return {
        "prompt_chars": len(prompt),
        "prompt_start": prompt[:420],
        "prompt_end": prompt[-420:] if len(prompt) > 420 else None,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "message": message,
        "finish_reason": choice.get("finish_reason"),
        "timings": response.get("timings"),
        "expected": expected,
        "correct": grade(message.get("content"), expected),
        "response_sha256": response_sha256(response),
    }
