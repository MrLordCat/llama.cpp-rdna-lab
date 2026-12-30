# R226: thinking stays on with tools, and reasoning_effort reaches the model (2026-12-30)

## Status

| | |
| --- | --- |
| State | adopted, on by default |
| Best result | Qwen4 and Qwen3.8 think in agent sessions as well. Every model takes the `reasoning_effort` that a client sends |
| Cost | longer answers: 1.2 times the tokens for Qwen4 Q4 and 2.1 times for Qwen3.8 in small tasks with tools |
| Open question | how much the thinking improves larger agent tasks. Not measured |
| Next step | none |

Not a speed change. Measured on ROCm. Harness (git-ignored): `build_logs/serve-one-card/` (`effort.py`, `toolcheck.py`).

## 1. What was wrong

**Tools switched thinking off.** Since [D038](../major-topology/D038_P002_Q4_TOOL_CALL_THINKING_GUARD.md) (May 2026) the server rendered every request with tools with `enable_thinking=false`, unless the client named that
field itself. Few clients do. The rule was made for Qwen3.6 at 3 bits with a q4 KV cache, whose answers of 256 to 384 tokens ended before the tool call. Qwen4 and Qwen3.8 got it too, so they never thought in a coding agent.
NemoChonk and Muse Glimmer cannot switch thinking off and were not affected.

**`reasoning_effort` was ignored.** It is the usual field of OpenAI clients, and the model card of NemoChonk uses it in its example. The server only read `chat_template_kwargs`. NemoChonk therefore always worked at `high`,
while its published results are for `max`.

## 2. What changed

- The guard of D038 is off by default. `LLAMA_SERVER_TOOL_CALL_THINKING_GUARD=1` brings it back.
- `reasoning_effort`, or `reasoning.effort` of the Responses API, goes to the chat template. The templates know different levels and refuse all others, so the server tries every level once with a short chat and picks the nearest:
  the level itself, else the next higher one, else the next lower one (`common_chat_templates_reasoning_effort`). No list of models in the code.

| A client asks for | NemoChonk | Qwen4 | Qwen3.8 | Muse Glimmer |
| --- | --- | --- | --- | --- |
| `none` | low, it always thinks | no thinking | no thinking | low, it always thinks |
| `minimal`, `low` | low | low | low | low |
| `medium` | high | high | medium | medium |
| `high` | high | high | xhigh | high |
| `xhigh` | max | xhigh | xhigh | xhigh |
| `max` | **max** | xhigh | xhigh | xhigh |
| nothing | high | high | xhigh | xhigh |

- Another word gives an error 400 that names the levels.
- `chat_template_kwargs` of a request goes first, then `reasoning_effort`, then the settings of the server (`LLAMA_CHAT_TEMPLATE_KWARGS`).

## 3. Earlier thinking in the history

All four templates keep the thinking of earlier answers in the prompt, if the client sends it back as `reasoning_content`. The web page of the server does. `lab agent` does not (`keep_reasoning`).

## 4. Checks

- `test-chat` with a new case for the levels; the real templates of the four models through the CPU server (`effort.py`), the table above.
- Eight small tasks with five tools (read, search, list, write, replace), several steps each, the client says nothing about thinking, the server's own sampling (`toolcheck.py`):

| | Thinking, the new default | `enable_thinking=false`, as before |
| --- | ---: | ---: |
| Qwen4 Q4, two cards, 2 seeds | 16 of 16 right, 2,636 tokens | 16 of 16, 2,113 tokens |
| Qwen3.8 IQ4_XS, one card, 1 seed | 8 of 8 right, 1,736 tokens | 8 of 8, 841 tokens |

  No bad arguments, no markup in an answer, `tool_choice: required` works with thinking as well. These tasks only show that nothing breaks; they are too easy to show a gain in quality.
- `build-rocm`, `build-vulkan`, `build-cpu`. The quality gate was not run: no kernel, graph or draft changed, and its requests name `enable_thinking` themselves.
- The harness found that the CPU build crashes with IQ4 weights. That is older and in `DEFERRED.md`.
