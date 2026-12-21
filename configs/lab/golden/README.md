# Golden greedy hashes

`<model>_<backend>.json` files here are the quality gate's reference outputs for
the `default` server arm: for every prompt of the gate's prompt set
(`zero-draft`), the sha256 of the answer text and of the chosen-token logprob
sequence. They are created and updated on purpose, never by hand.

The gate writes them with:

```text
python -I scripts/lab/lab.py gate vulkan --update-golden --note "why"
```

`--update-golden` runs the checks and refuses to write the file unless every
other selected check of the model is `pass`, `report` or `missing` (a broken
build cannot become the reference); `--force` overrides that guard. `--note` is
required. The gate prints the command to use when the file is missing, and
treats a missing file as status `missing`, not as a failure. A response with a
`null` (NaN) logprob is an error and is never written into a golden file.

Current files: q38 and q4 for vulkan and rocm, first written on 2026-12-21
after the V175 fix.

## File schema

| Key | Meaning |
| --- | --- |
| `model` | model key of the gate config |
| `backend` | `vulkan` or `rocm` |
| `model_file` | file name of the configured model path (first shard for split GGUFs) |
| `model_path` | configured model path (repository-relative) |
| `model_bytes` | total bytes of the model shards |
| `binary_combined_sha256` | `sysinfo.binary_fingerprint` of `server_binary` (exe + DLLs) |
| `commit` | short commit of the fork, `-dirty` appended when the worktree was dirty |
| `dirty` | whether the worktree was dirty when the golden was written |
| `date` | local date (`YYYY-MM-DD`) of the update |
| `note` | why the golden was updated |
| `server_argv` | the golden arm's server argv without `--host`/`--port`, with the configured binary and model paths |
| `prompts` | `{item id: {"text_sha256", "logprob_sha256", "n_tokens"}}` |
| `history` | list of previous `{"date", "commit", "note"}` entries, oldest first |

`text_sha256` is `labkit.compare.response_sha256(response)`: the sha256 of the
JSON list `[content, reasoning_content]`. `logprob_sha256` is
`labkit.compare.logprob_sha256(logprob_seq(response))`, the sha256 of the JSON
list of `(token, logprob)` pairs. JSON floats are written by `repr`, so a change
of 1e-7 changes the hash. `n_tokens` is the number of entries in the logprob
sequence.

On an update the previous current `(date, commit, note)` entry is appended to
`history` before the new values are written. `commit`, `binary_combined_sha256`
and `model_bytes` are informational: the check compares only `prompts`.
