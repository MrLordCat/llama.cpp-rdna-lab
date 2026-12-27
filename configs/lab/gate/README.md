# Quality gate

`lab gate <vulkan|rocm>` runs a few server arms of one build per model, checks
bitwise invariants and golden hashes, checks that ngram-v2 at `-ub 32` answers
without errors, runs short KLD checks against cached upstream bases, and can run
narrow `test-backend-ops` ops. Files here are the data of the gate: `vulkan.json`
and `rocm.json` share the same checks; model-specific fusion lists and KLD shapes
are data too.

```text
python -I scripts/lab/lab.py gate vulkan --dry-run
python -I scripts/lab/lab.py gate vulkan --models q38
python -I scripts/lab/lab.py gate vulkan --only zero-draft,fusion
python -I scripts/lab/lab.py gate rocm --ops MUL_MAT,FLASH_ATTN_EXT
python -I scripts/lab/lab.py gate vulkan --models q38 --only golden --update-golden --note "why"
python -I scripts/lab/lab.py gate vulkan --report-only
python -I scripts/lab/lab.py kld-bases [--list|--delete NAME]
```

## Config schema

| Key | Meaning |
| --- | --- |
| `gate` | gate name (default: file name) |
| `backend` | `vulkan` or `rocm`; names the output folder `build_logs/lab/gate/<backend>/<UTC>/` and the golden file `<model>_<backend>.json` |
| `server_binary` | `llama-server` path relative to the repository root |
| `perplexity_impl` | `fork` or `rocm` (rule set of `labkit.kld.IMPL_RULES` for the fork KLD runs) |
| `devices` | `-dev` value for the server arms and the fork KLD runs |
| `fusion` | `{"disable_env", "skip_env"}` environment variables of the backend fusion switches |
| `server_args` | base server argv; `-m` and `-dev` are set from the model and `devices`, `--host`/`--port` come from the runner |
| `prompts` | prompt set id in `configs/lab/prompts/` (`zero-draft`: 4 prompts, greedy, 128 tokens, top-1 logprobs, no thinking) |
| `upstream_commit` | required prefix of the upstream checkout's `HEAD` for the cached KLD bases |
| `kld_data` | wikitext-2 file passed to `llama-perplexity` as `-f` |
| `models` | ordered object: model key -> `{path, fusion_not_bitwise, kld}` |
| `models.<m>.path` | GGUF path (first shard for split models) |
| `models.<m>.fusion_not_bitwise` | fusions known not to be bitwise; joined with `,` into `{fusion_not_bitwise}` |
| `models.<m>.kld.<which>` | KLD check parameters: `ctx`, `chunks`, `ub` (and optionally `b`, `dev`, `ts`, `kv`, `threads`, `env`, `extra`) plus thresholds `max_mean_kld` and `min_same_top_p` (number or `null`) |
| `arms` | list of `{name, args, env, set, remove}`: `args` are parsed as server flags, `set` replaces a flag value, `remove` drops a flag, `env` adds child variables |
| `checks` | list of `{name, kind, ...}`, see below |

Arm `env` values may use the placeholders `{skip_env}`, `{disable_env}` and
`{fusion_not_bitwise}`. When `fusion_not_bitwise` is empty the `{fusion_not_bitwise}`
entry is dropped, so `fusion_skip` has the default environment and the fusion
check compares `default` against `unfused` until the list is calibrated.

`--spec-type` is additive in `llama-server`; put it in arms, not in
`server_args`. The runner merges repeated `--spec-type` values into one flag and
refuses any other duplicate flag in a resolved arm argv.

Optional keys: `perplexity_binary` (override the fork `llama-perplexity`),
`upstream_binary` (override the upstream `llama-perplexity`), `upstream_dev`
(default `Vulkan1,Vulkan0`), `test_backend_ops` (default: `test-backend-ops.exe`
next to `server_binary`), `tbo_device` (default: first entry of `devices`), `ops`
(default ops for the `tbo` check; same effect as `--ops`), `kld_defaults` (default
KLD run fields for every model), `settle_s` (between arms, default 2 s),
`load_timeout_s`, `request_timeout_s`, `tbo_timeout_s` (default 300 s),
`min_free_ram_mib` (default 8192), and the folder overrides `out_dir`,
`golden_dir`, `base_dir`, `base_out_dir` (used by tests).

### Checks

| Kind | Config | Passes when |
| --- | --- | --- |
| `bitwise` | `a`, `b` (arm names) | chosen-token `(token, logprob)` sequences and text (content + reasoning_content sha256) of all prompts are identical; a mismatch lists per prompt the first diverging token index/tokens/logprobs, `n_diff_tokens` and max `|dlogprob|` |
| `golden` | `arm` (default `default`) | per-prompt `text_sha256` and `logprob_sha256` equal `configs/lab/golden/<model>_<backend>.json`; a missing file is status `missing`, not a failure |
| `no_error` | `arm`, `min_drafts` (default 1) | every prompt returns HTTP 200 with `choices`, no fatal server log line, and the sum of `timings.draft_n` over the prompts is >= `min_drafts`; the text may differ (first divergence vs `default` is reported for information) |
| `kld` | `which` (`prompt` / `decode`) | `llama-perplexity` exits 0, `mean_kld` (and `same_top_p` when checked) is finite, `mean_kld <= max_mean_kld` and `same_top_p >= min_same_top_p` when those are not `null`; both `null` gives status `report` |
| `tbo` | optional `ops`, `timeout` | for every op `test-backend-ops -m test -o <OP> -b <device>` exits 0 and prints an `OK` summary line; failing case lines are reported. Runs only when `--ops` or the config lists ops, and never without `-o` |

Statuses per check: `pass`, `fail`, `report`, `missing`, `error`, `skipped`.
`--report-only` (calibration) turns bitwise mismatches and missed thresholds into
`report`; non-finite KLD values, parse/HTTP errors and golden mismatches stay
failures. `--only` selects checks by name (comma separated); unknown names are
refused. `--models` selects model keys. Only the arms the selected checks need
are started.

## Golden files

`configs/lab/golden/<model>_<backend>.json` (see
[configs/lab/golden/README.md](../../golden/README.md)) holds the `default` arm's
per-prompt hashes. `--update-golden --note TEXT` runs all selected checks, refuses
to write unless every other check of the model is `pass`, `report` or `missing`
(`--force` overrides) and keeps the previous `(date, commit, note)` in `history`.

## KLD bases

Gate bases live in `build_logs/kld-base/gate/` as
`<model>-c<ctx>-n<chunks>-u<ub>.kld` with a sidecar `.json` of the same stem.
The upstream base runs with the check's own `ub`, so the base is like for like:
the fork's KLD then measures only the fork's difference, not upstream's own
ubatch-size effect (upstream `-ub 1` against an `-ub 64` base is already about
0.02 on Qwen4). Sidecar fields: `model`, `model_key`,
`model_bytes`, `shards` with `path`/`bytes`/`mtime_ns`, `model_sha256` of the
first shard, `data`, `data_sha256`, `ctx`, `chunks`, `ub`, `b`,
`upstream_binary`, `upstream_commit` = full `git rev-parse HEAD` of the upstream
checkout, `created`. The first shard and the data file are hashed once and
cached in the run database's `file_hashes` table.

`ensure_base` reuses the base when the sidecar matches the model path, shard
bytes/mtime, model sha256, data path/sha256, `ctx`, `chunks`, `ub` and upstream commit;
otherwise it removes the stale pair and runs the upstream binary in `base` mode
(creating the sidecar afterwards). It refuses when the upstream checkout `HEAD`
does not start with `upstream_commit`. `lab kld-bases` lists the gate bases with
their sizes; `--delete NAME` removes one base and its sidecar. The D171 matrix
bases in `build_logs/kld-base/*.kld` are separate and untouched.

## Output and records

`build_logs/lab/gate/<backend>/<UTC>/` holds `<model>/<arm>.server.log`,
`<model>/<arm>.responses.json`, `<model>/kld/<which>/`, `<model>/tbo-<op>.log`,
`gate.json` and `gate.md`. One `gate` record is written to the run database
(`kind=gate`, `name=<backend>`), and every base/KLD run keeps its own `kld`
record (`lane=gate-kldbase` for base runs, `lane=gate-<backend>` for KLD runs).

`gate.md` is printed at the end and is a single table:

```markdown
| Model | Check | Status | Value | Threshold | Details |
| --- | --- | --- | --- | --- | --- |
| q38 | zero-draft | pass | 4/4 prompts equal | all equal | all prompts bitwise equal |
| q38 | fusion | fail | 3/4 prompts equal | all equal | ru_list: logprobs differ at token 5: a=' x' (-0.123456) b=' y' (-0.234567), n_diff_tokens=12, max|dlogprob|=0.111111 |
| q38 | golden | missing | no golden file | all match | no golden file configs/lab/golden/q38_vulkan.json; create with: ... |
| q38 | prompt KLD | report | mean_kld=0.012345 same_top_p=95.432 kld_p999=0.456789 | report only | exit 0, 34.2s, base reused q38-c1024-n4-u64.kld, ... |
```

Exit codes: `0` every selected check is `pass`/`report`/`missing` (or `skipped`),
`1` a check failed or errored, `2` refused (preflight, config, selection,
upstream HEAD, a fork `llama-perplexity` more than 2 min older than
`llama-server` when a KLD check is selected), interrupted (fatal server log line or a new WHEA / Kernel-Power
41 / BugCheck / Display 4101 / amdkmdag event; the server is stopped gracefully)
or a gate-level error.

## Fusion lists (calibrated 2026-12-21)

A skip entry matches every fusion name it prefixes (`TOPK_MOE` covers all
`TOPK_MOE_*` variants). Each list was found with the zero-draft prompts: the
fused run with the list skipped is bitwise equal to the unfused run, and
skipping fewer names is not.

| Backend | Model | `fusion_not_bitwise` | Notes |
| --- | --- | --- | --- |
| Vulkan | q38 | `ADD_RMS` | `RMS_NORM_MUL` alone is bitwise |
| Vulkan | q4 | `TOPK_MOE` | `TOPK_QSA` alone is bitwise |
| ROCm | q38, q4 | `DENSE_PROMPT_*`, for q4 also `HC_PROMPT`, `MOE_PROMPT` | R196: f16 activations instead of 8 bits in prompt batches, on purpose. With their switches off the hashes from before R196 match, checked again for R197 |
| ROCm | q38 | `SILU_MUL`, `MMVQ_GLU` | `SILU_MUL` differs from the first prompt token, `MMVQ_GLU` from the first decode token; both stay non-bitwise with `GGML_CUDA_Q8_PRODUCE=0`, so the K9 q8_1 copy is not the cause |
| ROCm | q4 | `MMVQ_GLU`, `TOPK_MOE` | either one alone is not enough |
| ROCm | q4 | `MOE_DECODE`, `HC_SPLIT`, `GDN_ROWS_GATES` | R199: the same integers, the floats added in another order. With these three skipped the golden from before R199 matches |

The non-bitwise fusions round differently; they do not lose quality: ROCm q38 prompt KLD is 0.000470
fused and 0.000544 with `SILU_MUL` skipped or with fusion off.

The same configuration run twice is bitwise on both backends. ROCm trace
(`GGML_CUDA_FUSION_TRACE=1`): q38 applies `CONV_STATE`, `GDN_STATE_CPY`,
`MMVQ_BIAS`, `MMVQ_GLU`, `RMS_NORM_MUL`, `SIGMOID_MUL`, `SILU_MUL`,
`SOFTPLUS_MUL` and `SSM_CONV_SILU`; q4 applies `CONV_STATE`, `GDN_PROLOGUE`,
`GDN_STATE_CPY`, `HC_POST_GATE`, `HC_SPLIT`, `LI_GATHER`, `MMVQ_GLU`,
`MOE_TAIL_GATE_ADD`, `MOE_TAIL_SUM`, `MULTI_ADD`, `NORM_GATE`, `RMS_NORM_MUL`,
`ROUTER_GATE`, `SCALE_SIGMOID`, `SCALE_SILU`, `SIGMOID_MUL`, `SSM_CONV_SILU` and
`TOPK_MOE_EARLY_SOFTMAX_NORM`. A fusion left out of a list is checked bitwise by
every gate run; a fusion in a list is covered only by the KLD checks.

## Invariants

| Invariant | Kind | Where |
| --- | --- | --- |
| the same build and arguments run twice | bitwise | measured once per backend (2026-12-21); every gate arm relies on it |
| ngram-v2 with zero drafts (`--spec-ngram-v2-n-match 256`) vs no speculative decoding | bitwise | `zero-draft` |
| ROCm, Qwen4: each card computes half of the logits (`LLAMA_OUTPUT_HALVES=1`, R201) vs the whole matrix | bitwise | `zero-draft`: its second arm sets it, `v2_ub32` too |
| fused, with `fusion_not_bitwise` skipped, vs all fusion off | bitwise | `fusion` |
| greedy output of the default arm vs the committed hashes | bitwise | `golden` |
| another ubatch size (`-ub 64` prompt, `-ub 1` decode) vs upstream at the same size | KLD | `prompt KLD`, `decode KLD` |
| Vulkan vs ROCm | KLD | both gates measure against the same upstream bases |
| one card vs two | KLD | not in the gate (two cards only); D160 / R173 measured it |
| ngram-v2 at `-ub 32` (verify split across ubatches) | runs without errors | `ngram-v2 ub32`; its text may differ |

A logprob that is not a finite number (llama-server writes a NaN as `null`) fails `bitwise`
(also in `--report-only`), `no_error`, and `golden`, where it is an error and never written
into a golden file.

## Thresholds (calibrated 2026-12-21)

KLD is deterministic for a fixed build, so a threshold guards against code changes, not run noise.
Values at calibration (after V175):

| Model | Check | Vulkan | ROCm | `max_mean_kld` |
| --- | --- | --- | --- | --- |
| q38 | prompt (c1024, 4 chunks, ub64) | 0.000244 | 0.000470 | 0.001 |
| q38 | decode (c512, 2 chunks, ub1) | 0.000382 | 0.000384 | 0.001 |
| q4 | prompt | 0.020836 | 0.019824 | 0.025 |
| q4 | decode | 0.019373 | 0.014362 | 0.025 |

Qwen4 sits near 0.02 because upstream itself moves that much with the ubatch size (its `-ub 1`
against its `-ub 64` base). `min_same_top_p` stays `null`.

## Bugs brought back on purpose (2026-12-21)

Each fixed bug was reintroduced (patches in `build_logs/stage3/revert/`, git-ignored), the profile
rebuilt, the gate run, the patch reverted and the profile rebuilt again; the full gates then passed on
both backends (Vulkan 467 s, ROCm 502 s).

| Bug | Brought back with | Caught by |
| --- | --- | --- |
| Vulkan `SILU_MUL` shader before `c851dd694` | `silu_mul.patch` | Vulkan q38 `fusion`: 0/4 prompts equal, first difference at token 0 |
| ngram-v2 at `-ub 32` before the replay-depth clamp (`c851dd694`) | `ub32_clamp.patch` | Vulkan `ngram-v2 ub32`: HTTP 500 "Invalid input batch" on 3/4 (q38) and 2/4 (q4) prompts |
| MMQ partial sums | `GGML_CUDA_MMQ_SUM_UNQUANTIZED=1` | ROCm q38 `prompt KLD`: 0.001806 > 0.001 (0.000470 without it) |
| D149 mask NaN at small ubatches (`52721416d`) | `d149_mask.patch` | ROCm q38 `zero-draft`: NaN logprobs in 71 of 128 tokens of `ru_edit`; `llama-perplexity` does not hit this path (decode KLD 0.000408) |

The first calibration run also found a live bug: [V175](../../../docs/research/experiments/V175_qwen4_ple_multi_sequence.md),
Qwen4 PLE n-grams read the wrong history for every sequence but the first of a ubatch (decode KLD
0.394 -> 0.019).

## Reading a failure

- `zero-draft` fail: speculative decoding with `--spec-ngram-v2-n-match 256`
  changed the chosen tokens or logprobs against `default`; details give the first
  token, token counts and `max|dlogprob|`. Check `--spec-type` handling and the
  sampler. "non-finite logprobs (NaN)" means the model itself produced NaN (the
  D149 revert test looked like this): run the KLD checks and look at masks and
  small-ubatch paths.
- `fusion` fail: the model's `fusion_not_bitwise` list does not cover every
  fusion whose result differs from the unfused path, or a fusion changed
  numerically. On a backend whose list is still `[]`, the check compares
  `default` against `unfused`; calibrate the list from a mismatch report.
- `ngram-v2 ub32` fail: an HTTP error, missing choices, a fatal line or too few
  drafts (`min_drafts`); details show the status and body of the failed prompt.
- `golden` fail: the committed hashes changed; details show which prompts differ.
  Update on purpose with `--update-golden --note "why"` after the other checks
  pass.
- `prompt KLD` / `decode KLD` fail: `mean_kld` above the threshold, `same_top_p`
  below it, a non-finite value (for example NaN on ROCm decode), a missing
  metric, or the base was refused because the upstream checkout HEAD changed.
- `tbo` fail: details list the failing `test-backend-ops` case lines and the log
  path; a timeout means the op exceeded the per-op limit.
