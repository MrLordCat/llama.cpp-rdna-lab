"""Chat-completions client for llama-server (options are sent only when not None)."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any


def build_payload(
    messages: list[dict[str, Any]] | None = None,
    prompt: str | None = None,
    *,
    system: str | None = None,
    max_tokens: int,
    temperature: float | None = 0.0,
    top_p: float | None = None,
    seed: int | None = None,
    cache_prompt: bool | None = None,
    ignore_eos: bool | None = None,
    logprobs: bool | None = False,
    top_logprobs: int | None = None,
    thinking: bool | None = None,
    thinking_budget: int | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a /v1/chat/completions payload; None omits a key, 0/False are kept (trap 1)."""
    if (messages is None) == (prompt is None):
        raise ValueError("exactly one of messages or prompt must be given")
    if messages is not None:
        if system is not None:
            raise ValueError("system is only valid with prompt")
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list")
        message_list = [dict(message) for message in messages]
    else:
        message_list = []
        if system is not None:
            message_list.append({"role": "system", "content": system})
        message_list.append({"role": "user", "content": prompt})
    payload: dict[str, Any] = {
        "model": "local-model",
        "messages": message_list,
        "max_tokens": max_tokens,
        "stream": False,
    }
    optional = (
        ("temperature", temperature),
        ("top_p", top_p),
        ("seed", seed),
        ("cache_prompt", cache_prompt),
        ("ignore_eos", ignore_eos),
        ("logprobs", logprobs),
        ("top_logprobs", top_logprobs),
    )
    for key, value in optional:
        if value is not None:
            payload[key] = value
    if thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": thinking}
    if thinking_budget is not None:
        payload["thinking_budget_tokens"] = thinking_budget
    if extra:
        payload.update(extra)
    return payload


def chat(
    host: str,
    port: int,
    messages: list[dict[str, Any]] | None = None,
    prompt: str | None = None,
    *,
    system: str | None = None,
    max_tokens: int,
    temperature: float | None = 0.0,
    top_p: float | None = None,
    seed: int | None = None,
    cache_prompt: bool | None = None,
    ignore_eos: bool | None = None,
    logprobs: bool | None = False,
    top_logprobs: int | None = None,
    thinking: bool | None = None,
    thinking_budget: int | None = None,
    extra: dict[str, Any] | None = None,
    timeout: float = 900.0,
) -> dict[str, Any]:
    """POST one non-streaming chat completion and return the parsed JSON response."""
    payload = build_payload(
        messages,
        prompt,
        system=system,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
        cache_prompt=cache_prompt,
        ignore_eos=ignore_eos,
        logprobs=logprobs,
        top_logprobs=top_logprobs,
        thinking=thinking,
        thinking_budget=thinking_budget,
        extra=extra,
    )
    request = urllib.request.Request(
        f"http://{host}:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def stream_chat(
    host: str,
    port: int,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int,
    tools: list[dict[str, Any]] | None = None,
    thinking: bool | None = None,
    seed: int | None = None,
    temperature: float | None = 0.0,
    sampling: dict[str, Any] | None = None,
    cancel_after: float | None = None,
    timeout: float = 900.0,
) -> dict[str, Any]:
    """POST one streamed chat completion and time it at the client, as an agent sees it.

    `sampling` holds more sampler fields of the request (top_p, top_k, min_p); None values are left out.

    Times are seconds from before the request is serialized: `ttft_s` to the first text, reasoning or tool call,
    `wall_s` to the end, `first_s` per kind (text, reasoning, tool). `cancel_after` closes the connection that many
    seconds after the first output. `timings` and `usage` are the server's own (absent after a cancel).
    """
    t0 = time.monotonic()
    payload = build_payload(messages, max_tokens=max_tokens, temperature=temperature, seed=seed, cache_prompt=True,
                            thinking=thinking, extra={"stream": True, "stream_options": {"include_usage": True},
                                                      **{k: v for k, v in (sampling or {}).items() if v is not None}})
    if tools:
        payload["tools"] = tools
    request = urllib.request.Request(f"http://{host}:{port}/v1/chat/completions",
                                     data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
    out: dict[str, Any] = {"content": "", "reasoning": "", "tool_calls": [], "finish_reason": None, "timings": {},
                           "usage": {}, "first_s": {}, "ttft_s": None, "max_gap_s": None, "cancelled": False}
    calls: dict[int, dict[str, Any]] = {}
    last: float | None = None
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code}: {exc.read(2000).decode('utf-8', 'replace')}") from exc
    with response:
        for raw in response:
            line = raw.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("error"):
                raise RuntimeError(f"stream error: {chunk['error']}")
            out["timings"] = chunk.get("timings") or out["timings"]
            out["usage"] = chunk.get("usage") or out["usage"]
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                out["finish_reason"] = choice.get("finish_reason") or out["finish_reason"]
                kinds = []
                if delta.get("content"):
                    out["content"] += delta["content"]
                    kinds.append("text")
                if delta.get("reasoning_content"):
                    out["reasoning"] += delta["reasoning_content"]
                    kinds.append("reasoning")
                for part in delta.get("tool_calls") or []:
                    call = calls.setdefault(int(part.get("index") or 0), {"id": "", "name": "", "arguments": ""})
                    function = part.get("function") or {}
                    call["id"] = part.get("id") or call["id"]
                    call["name"] += function.get("name") or ""
                    call["arguments"] += function.get("arguments") or ""
                    kinds.append("tool")
                if not kinds:
                    continue
                now = time.monotonic() - t0
                for kind in kinds:
                    out["first_s"].setdefault(kind, now)
                if out["ttft_s"] is None:
                    out["ttft_s"] = now
                elif last is not None:
                    out["max_gap_s"] = max(out["max_gap_s"] or 0.0, now - last)
                last = now
            if cancel_after is not None and out["ttft_s"] is not None \
                    and time.monotonic() - t0 > out["ttft_s"] + cancel_after:
                out["cancelled"] = True
                break
    out["wall_s"] = time.monotonic() - t0
    out["tool_calls"] = [calls[k] for k in sorted(calls)]
    return out


def extract_timings(resp: dict[str, Any]) -> dict[str, Any]:
    """Same keys and rounding as bench2.extract_timings."""
    t = resp.get("timings") or {}
    prompt_n = int(t.get("prompt_n") or 0)
    predicted_n = int(t.get("predicted_n") or 0)
    prompt_ms = float(t.get("prompt_ms") or 0.0)
    predicted_ms = float(t.get("predicted_ms") or 0.0)
    total_ms = float(t.get("total_ms") or 0.0)
    if total_ms <= 0 and (prompt_ms > 0 or predicted_ms > 0):
        total_ms = prompt_ms + predicted_ms
    cache_n = int(t.get("cache_n") or 0)
    # Server prompt_n counts the whole prompt even when KV reuse restored the
    # prefix; use the newly processed tokens for prefill TPS.
    new_n = max(0, prompt_n - cache_n)
    prefill_tps = (new_n / (prompt_ms / 1000.0)) if prompt_ms > 0 else 0.0
    decode_tps = (predicted_n / (predicted_ms / 1000.0)) if predicted_ms > 0 else 0.0
    aggregate_tps = (predicted_n / (total_ms / 1000.0)) if total_ms > 0 else 0.0
    return {
        "prompt_n": prompt_n,
        "cache_n": cache_n,
        "prompt_ms": prompt_ms,
        "prefill_tps": round(prefill_tps, 4),
        "predicted_n": predicted_n,
        "predicted_ms": predicted_ms,
        "decode_tps": round(decode_tps, 4),
        "total_ms": round(total_ms, 4),
        "aggregate_tps": round(aggregate_tps, 4),
        "ttft_ms": round(prompt_ms, 4),
        "draft_n": int(t.get("draft_n") or 0),
        "draft_n_accepted": int(t.get("draft_n_accepted") or 0),
    }


def message_of(resp: dict[str, Any]) -> dict[str, Any]:
    """First choice message (content, reasoning_content, ...) or {}."""
    choices = resp.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return {}
    message = choices[0].get("message")
    return message if isinstance(message, dict) else {}
