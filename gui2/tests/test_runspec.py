from dataclasses import fields
from pathlib import Path

import pytest

from gui2.core.bench import BenchSpec, bench_commands, server_extra_tokens
from gui2.core.params import SCHEMA
from gui2.core.runspec import (
    DEFAULTS,
    RunSpec,
    env_var_problems,
    errors,
    mask_api_key,
    parse_env_vars,
    parse_rpc_endpoints,
    to_argv,
    validate,
)


def flag_value(argv: list[str], flag: str) -> str | None:
    return argv[argv.index(flag) + 1] if flag in argv else None


def test_schema_and_runspec_stay_in_sync():
    spec_fields = {field.name for field in fields(RunSpec)}
    schema_names = {param.name for param in SCHEMA}
    assert schema_names <= spec_fields
    # These three are not llama-server flags: they pick the binary, add
    # arguments, and set the child's environment.
    assert spec_fields - schema_names == {"build_dir", "extra_args", "env_vars"}


def test_env_vars_parse_lines_comments_and_reject_typos():
    env = parse_env_vars(
        "LLAMA_VK_MTP_KV_LAST_F16=0\n"
        "\n"
        "# a comment\n"
        "  LLAMA_MTP_DEVICE_HANDOFF = 0  \n"
        "not an assignment\n"
        "=missing-key\n"
    )
    assert env == {"LLAMA_VK_MTP_KV_LAST_F16": "0", "LLAMA_MTP_DEVICE_HANDOFF": "0"}
    assert env_var_problems("A=1\nnope\n") == ["line 2"]
    assert env_var_problems("# only a comment\n\n") == []


@pytest.mark.parametrize("spec_type", ["mtp", "ngram-mtp", "ngram-v2-mtp"])
def test_env_vars_are_reported_as_a_problem_and_do_not_touch_argv(spec_type):
    spec = RunSpec(model="m.gguf", spec_type=spec_type,
                   env_vars="LLAMA_VK_MTP_KV_LAST_F16=0")
    argv = to_argv(spec)
    assert "LLAMA_VK_MTP_KV_LAST_F16=0" not in argv
    notes = [problem.message for problem in validate(spec)]
    assert any("no f16 layer tail" in message for message in notes)
    kept = [problem.message for problem in validate(
        RunSpec(model="m.gguf", spec_type=spec_type, env_vars="LLAMA_VK_MTP_KV_LAST_F16=12"))]
    assert any("last 12 KV layer(s) in f16" in message for message in kept)
    warned = [problem.message for problem in validate(RunSpec(model="m.gguf", env_vars="oops"))]
    assert any("KEY=VALUE" in message for message in warned)


@pytest.mark.parametrize("spec_type", ["mtp", "ngram-mtp", "ngram-v2-mtp"])
def test_mtp_on_quantized_kv_says_the_tail_is_opt_in(spec_type):
    """The f16 tail is opt-in since E348: the note must not promise an automatic one."""
    spec = RunSpec(model="m.gguf", spec_type=spec_type,
                   cache_type_k="f8_e4m3", cache_type_v="f8_e4m3", flash_attn="on")
    notes = [problem.message for problem in validate(spec, backend="rocm")]
    assert any("opt-in" in message and "LLAMA_VK_MTP_KV_LAST_F16" in message for message in notes)
    assert not any("auto policy" in message for message in notes)
    # an explicit choice replaces the note
    chosen = [problem.message for problem in validate(
        RunSpec(model="m.gguf", spec_type=spec_type, cache_type_k="f8_e4m3", cache_type_v="f8_e4m3",
                flash_attn="on", env_vars="LLAMA_VK_MTP_KV_LAST_F16=8"), backend="rocm")]
    assert any("last 8 KV layer(s) in f16" in message for message in chosen)


def test_minimal_command_only_emits_non_default_flags():
    argv = to_argv(RunSpec(model="m.gguf"), binary="llama-server")
    assert argv[:3] == ["llama-server", "-m", "m.gguf"]
    # llama-server defaults stay implicit
    assert "--cache-type-k" not in argv
    assert "--flash-attn" not in argv
    assert "-fit" not in argv
    assert "--metrics" in argv


def test_kv_flash_and_fit_are_emitted_when_changed():
    argv = to_argv(RunSpec(model="m.gguf", cache_type_k="q4_0", cache_type_v="q4_0",
                           flash_attn="on", fit="off"))
    assert flag_value(argv, "--cache-type-k") == "q4_0"
    assert flag_value(argv, "--cache-type-v") == "q4_0"
    assert flag_value(argv, "--flash-attn") == "on"
    assert flag_value(argv, "-fit") == "off"


def test_mtp_expands_to_draft_mtp_with_draft_budget():
    argv = to_argv(RunSpec(model="m.gguf", spec_type="mtp", spec_draft_n_max=3))
    assert flag_value(argv, "--spec-type") == "draft-mtp"
    assert flag_value(argv, "--spec-draft-n-max") == "3"
    assert not any(token.startswith("--spec-ngram-mod-") for token in argv)


def test_ngram_mod_expands_to_the_measured_profile():
    argv = to_argv(RunSpec(model="m.gguf", spec_type="ngram-mod"))
    assert flag_value(argv, "--spec-type") == "ngram-mod"
    assert flag_value(argv, "--spec-ngram-mod-n-min") == "48"
    assert flag_value(argv, "--spec-ngram-mod-n-match") == "24"
    assert flag_value(argv, "--spec-ngram-mod-n-max") == "64"
    assert "--spec-draft-n-max" not in argv


def test_ngram_v2_is_the_default_and_uses_server_defaults():
    assert DEFAULTS.spec_type == "ngram-v2"
    argv = to_argv(RunSpec(model="m.gguf", ngram_n_min=50, ngram_n_match=25, ngram_n_max=70))
    assert flag_value(argv, "--spec-type") == "ngram-v2"
    assert [token for token in argv if token.startswith("--spec-")] == ["--spec-type"]


def test_ngram_v2_with_mtp_uses_the_mtp_budget_and_server_ngram_defaults():
    spec = RunSpec(model="m.gguf", spec_type="ngram-v2-mtp", spec_draft_n_max=2,
                   ngram_n_min=50, ngram_n_match=25, ngram_n_max=70)
    argv = to_argv(spec)
    assert flag_value(argv, "--spec-type") == "ngram-v2,draft-mtp"
    assert flag_value(argv, "--spec-draft-n-max") == "2"
    assert [token for token in argv if token.startswith("--spec-")] == [
        "--spec-type", "--spec-draft-n-max"]


@pytest.mark.parametrize("variable", ["LLAMA_VK_EXPERTS_HOST", "LLAMA_VK_EXPERTS_DISK"])
@pytest.mark.parametrize("draft_n", [2, 3])
def test_ngram_v2_with_mtp_caps_drafts_when_experts_are_offloaded(variable, draft_n):
    spec = RunSpec(model="m.gguf", spec_type="ngram-v2-mtp", spec_draft_n_max=draft_n,
                   env_vars=f"# comment\n{variable}=0")
    argv = to_argv(spec)
    assert flag_value(argv, "--spec-type") == "ngram-v2,draft-mtp"
    assert flag_value(argv, "--spec-draft-n-max") == str(draft_n)
    assert flag_value(argv, "--spec-ngram-v2-n-max") == str(draft_n)
    assert not any(token.startswith("--spec-ngram-mod-") for token in argv)
    assert "--spec-ngram-v2-n-max" not in to_argv(spec.with_values({"env_vars": f"# {variable}=1"}))


def test_combined_speculation_emits_both_modes_and_form_values():
    spec = RunSpec(model="m.gguf", spec_type="ngram-mtp", spec_draft_n_max=3,
                   ngram_n_min=50, ngram_n_match=25, ngram_n_max=70)
    argv = to_argv(spec)
    assert flag_value(argv, "--spec-type") == "ngram-mod,draft-mtp"
    assert flag_value(argv, "--spec-draft-n-max") == "3"
    assert flag_value(argv, "--spec-ngram-mod-n-min") == "50"
    assert flag_value(argv, "--spec-ngram-mod-n-match") == "25"
    assert flag_value(argv, "--spec-ngram-mod-n-max") == "70"


def test_combined_speculation_uses_measured_ngram_defaults():
    argv = to_argv(RunSpec(model="m.gguf", spec_type="ngram-mtp"))
    assert flag_value(argv, "--spec-draft-n-max") == "2"
    assert flag_value(argv, "--spec-ngram-mod-n-min") == "48"
    assert flag_value(argv, "--spec-ngram-mod-n-match") == "24"
    assert flag_value(argv, "--spec-ngram-mod-n-max") == "64"


@pytest.mark.parametrize("variable", ["LLAMA_VK_EXPERTS_HOST", "LLAMA_VK_EXPERTS_DISK"])
def test_ngram_alone_with_experts_in_ram_is_warned(variable):
    def warnings(spec_type):
        spec = RunSpec(model="m.gguf", spec_type=spec_type, env_vars=f"{variable}=29")
        return [p.message for p in validate(spec) if p.level == "warn" and "ngram with experts" in p.message]

    for spec_type in ("ngram-mod", "ngram-v2"):
        messages = warnings(spec_type)
        assert len(messages) == 1
        assert "None" in messages[0] and f"{spec_type} + MTP" in messages[0]
    for spec_type in ("ngram-mtp", "ngram-v2-mtp", "mtp", "none"):
        assert not warnings(spec_type)
    assert not [p for p in validate(RunSpec(model="m.gguf")) if "streams those experts" in p.message]


def test_rpc_is_emitted_before_dev():
    argv = to_argv(RunSpec(model="m.gguf", rpc_endpoints="10.0.0.5:50052, bad, 10.0.0.6:50052",
                           devices="ROCm1,ROCm0,RPC0,RPC1", split_mode="layer"))
    assert flag_value(argv, "--rpc") == "10.0.0.5:50052,10.0.0.6:50052"
    assert argv.index("--rpc") < argv.index("-dev")


def test_conversation_cache_replaces_the_checkpoint_knobs():
    argv = to_argv(RunSpec(model="m.gguf", conversation_cache=True))
    assert "--conversation-cache" in argv
    assert "--ctx-checkpoints" not in argv
    assert "--checkpoint-every-n-tokens" not in argv


def test_extra_arguments_win_over_generated_flags():
    spec = RunSpec(model="m.gguf", ctx_size=131072, gpu_layers=999,
                   extra_args="--ctx-size 8192 -ngl 40 --my-flag")
    argv = to_argv(spec)
    assert "-c" not in argv
    assert argv.count("-ngl") == 1
    assert flag_value(argv, "-ngl") == "40"
    assert flag_value(argv, "--ctx-size") == "8192"
    assert argv[-5:] == ["--ctx-size", "8192", "-ngl", "40", "--my-flag"]


def test_absence_flag_and_api_key_masking():
    argv = to_argv(RunSpec(model="m.gguf", mmproj_offload=False, api_key="secret"))
    assert "--no-mmproj-offload" in argv
    assert "secret" in argv
    assert "secret" not in mask_api_key(argv)


def test_api_key_masking_reaches_packed_arguments():
    packed = ["python", "bench.py", "--server-extra=-t 8 --api-key secret", "--api-key=secret"]
    masked = mask_api_key(packed)
    assert not any("secret" in token for token in masked)
    assert masked[2].startswith("--server-extra=-t 8 --api-key ")
    assert masked[3].startswith("--api-key=")


def test_with_values_coerces_form_input():
    spec = DEFAULTS.with_values({"ctx_size": "49152", "no_mmap": "on", "unknown": "x", "host": " 0.0.0.0 "})
    assert spec.ctx_size == 49152
    assert spec.no_mmap is True
    assert spec.host == "0.0.0.0"
    assert not hasattr(spec, "unknown")


def test_parse_rpc_endpoints_filters_junk():
    assert parse_rpc_endpoints("a:1, a:1, host:99999, nope, 10.0.0.2:50052") == ["a:1", "10.0.0.2:50052"]


def test_validation_blocks_impossible_runs(tmp_path: Path):
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x")

    spec = RunSpec(model=str(model), build_dir="build-vulkan", batch_size=128, ubatch_size=256)
    assert any("Ubatch" in problem.message for problem in errors(validate(spec)))

    fp8 = RunSpec(model=str(model), build_dir="build-cpu", cache_type_k="f8_e4m3", cache_type_v="f8_e4m3")
    messages = " ".join(problem.message for problem in errors(validate(fp8, backend="cpu")))
    assert "Vulkan or ROCm" in messages and "flash attention" in messages

    for spec_type in ("mtp", "ngram-mtp", "ngram-v2-mtp"):
        mtp = RunSpec(model=str(model), build_dir="build-rocm", spec_type=spec_type, parallel=4)
        assert any("--parallel 1" in problem.message for problem in errors(validate(mtp)))

    rpc = RunSpec(model=str(model), build_dir="build-rocm", rpc_endpoints="10.0.0.5:50052")
    assert any("GGML_RPC=OFF" in problem.message for problem in errors(validate(rpc, supports_rpc=False)))
    assert not errors(validate(rpc, supports_rpc=True))

    orphan = RunSpec(model=str(model), build_dir="build-rocm", devices="ROCm1,RPC0")
    assert any("RPC0" in problem.message for problem in errors(validate(orphan)))


@pytest.mark.parametrize("spec_type", ["mtp", "ngram-mtp", "ngram-v2-mtp"])
def test_validation_notes_do_not_block(tmp_path: Path, spec_type):
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x")
    spec = RunSpec(model=str(model), build_dir="build-vulkan", spec_type=spec_type,
                   cache_type_k="q8_0", cache_type_v="q8_0")
    problems = validate(spec, backend="vulkan")
    assert not errors(problems)
    # MTP on a quantized cache is a note, not a blocker; E348 made the f16 tail
    # opt-in on HIP only, Vulkan still adds it by itself
    assert any("automatically" in problem.message for problem in problems)
    assert not any("opt-in" in problem.message for problem in problems)
    # D161: with KV layers in host RAM the Vulkan build adds no tail
    host = spec.with_values({"env_vars": "LLAMA_VK_KV_HOST_LAYERS=10"})
    notes = [problem.message for problem in validate(host, backend="vulkan")]
    assert any("adds no f16 tail" in message for message in notes)


def test_bench_argv_reuses_the_server_command():
    """What was chosen on the Server page is what bench2 is told to measure."""
    spec = RunSpec(model="models/Q4.gguf", ctx_size=49152, batch_size=8192, ubatch_size=1024,
                   cache_type_k="q4_0", cache_type_v="q4_0", flash_attn="on", spec_type="mtp",
                   devices="Vulkan1,Vulkan0", split_mode="layer", tensor_split="1,1", no_mmap=True)
    bench = BenchSpec().seeded_from(spec)
    (name, argv), = bench_commands(spec, bench, "scripts/bench2.py",
                                   "build-vulkan/bin/llama-server.exe", backend="vk")

    # the settings bench2 owns arrive as its own options, not as server flags
    assert flag_value(argv, "--batch-size") == "8192"
    assert flag_value(argv, "--kv-k") == "q4_0" and flag_value(argv, "--kv-v") == "q4_0"
    assert flag_value(argv, "--spec") == "mtp"
    assert flag_value(argv, "--backend") == "vk"
    assert "--flash-attn" in argv
    # 49152 is level 2's context, so that is the level asked for
    assert flag_value(argv, "--level") == "2"
    # the folder says what it holds: the backend, the model, the level, the settings
    assert flag_value(argv, "--run-name") == name == "vk-q4-l2-b8192-u1024-q4_0-mtp-n2"
    # the cards are named rather than left to bench2's hardware profile
    assert flag_value(argv, "--dev") == "Vulkan1,Vulkan0"
    assert flag_value(argv, "--ts") == "1,1"

    extra = next(item for item in argv if item.startswith("--server-extra="))
    # bench2 owns these; forwarding them again would duplicate the flag
    assert "--ctx-size" not in extra and "-ngl" not in extra and "-m " not in extra
    assert "-dev " not in extra, "bench2 passes the devices itself"
    assert "--spec-type" not in extra, "bench2 appends its own, and the first one wins"
    assert "--no-mmap" in extra


def test_server_extra_drops_only_bench_owned_flags():
    tokens = server_extra_tokens(RunSpec(model="m.gguf", host="0.0.0.0", port=9000, no_mmap=True))
    assert "--host" not in tokens and "--port" not in tokens
    assert "--no-mmap" in tokens


@pytest.mark.parametrize("spec_type,expected", [("none", 0), ("mtp", 1), ("ngram-mod", 1),
                                                ("ngram-mtp", 1), ("ngram-v2", 1),
                                                ("ngram-v2-mtp", 1)])
def test_spec_type_emits_at_most_one_spec_flag(spec_type: str, expected: int):
    argv = to_argv(RunSpec(model="m.gguf", spec_type=spec_type))
    assert argv.count("--spec-type") == expected
    if spec_type == "none":
        assert not any(token.startswith("--spec-") for token in argv)


# -- the machine's own limits ----------------------------------------------


def test_the_thread_knobs_stay_silent_when_left_automatic():
    argv = to_argv(RunSpec(model="m.gguf"))
    # llama-server counts the physical cores and sizes its HTTP pool better
    # than a number typed into a box; saying nothing is how it is allowed to
    assert "-t" not in argv and "--threads-http" not in argv
    assert "-t" in to_argv(RunSpec(model="m.gguf", threads=6))


def test_thread_sliders_stop_at_this_machines_core_count():
    from gui2.core.machine import cores
    from gui2.core.params import BY_NAME, bounds

    for name in ("threads", "threads_http"):
        low, high, step = bounds(BY_NAME[name])
        assert (low, step) == (0, 1)
        assert high == cores().logical, "a slider must not offer threads that do not exist"


def test_the_http_thread_default_matches_what_llama_server_would_pick():
    import os

    from gui2.core.machine import auto_threads_http

    # server-http.cpp: max(n_parallel + 4, hardware_concurrency() - 1)
    assert auto_threads_http(1) == max(5, (os.cpu_count() or 1) - 1)
    assert auto_threads_http(64) == 68


@pytest.mark.parametrize("parallel,unified,ctx,expected", [
    (1, False, 131072, (131072, 131072)),
    (4, False, 131072, (131072, 32768)),
    (4, True, 131072, (131072, 131072)),   # one pool, whoever needs it uses it
    (3, False, 100000, (100608, 33536)),   # padded twice, so it no longer divides evenly
])
def test_parallel_slots_divide_the_context(parallel, unified, ctx, expected):
    from gui2.core.runspec import slot_context

    spec = RunSpec(model="m.gguf", parallel=parallel, kv_unified=unified, ctx_size=ctx)
    assert slot_context(spec) == expected


def test_a_context_split_between_slots_is_said_out_loud():
    notes = " ".join(problem.message for problem
                     in validate(RunSpec(model="m.gguf", parallel=4, ctx_size=131072)))
    assert "32K" in notes and "--kv-unified" in notes


def test_an_open_host_without_a_key_warns_but_still_starts():
    problems = validate(RunSpec(model="m.gguf", host="0.0.0.0"))
    warning = next(problem for problem in problems if problem.level == "warn")
    assert "API key" in warning.message
    # a server on the LAN is a decision, not a mistake: it must not be blocked
    assert warning not in errors(problems)
    assert not [problem for problem in validate(
        RunSpec(model="m.gguf", host="0.0.0.0", api_key="k")) if problem.level == "warn"]
