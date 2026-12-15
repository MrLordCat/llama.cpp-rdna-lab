"""The VRAM estimate, pinned to sizes real runs printed.

The reference is a Qwen3.8-27B run at 163 840 tokens, whose log reports

    llama_kv_cache: size = 8960.00 MiB (163840 cells, 16 layers, 1/1 seqs)
    llama_memory_recurrent: size = 149.63 MiB (65 layers, 1 seqs)

with the last twelve KV layers held in f16 and the rest in f8_e4m3. The whole
point of these tests is that a formula change has to keep matching that log.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from gui2.core.gguf import read_facts
from gui2.core.memory import (
    CONTEXT_PAD,
    MIB,
    capacity,
    context_for_budget,
    estimate,
    kv_bytes,
    layer_split,
    mtp_tail_bytes,
    mtp_tail_layers_for,
    state_bytes,
    weight_bytes,
)
from gui2.core.runspec import DEFAULTS
from gui2.tests.fixtures import QWEN35_27B, write_gguf

REFERENCE_CTX = 163840


def qwen35(tmp_path: Path, **kwargs) -> Path:
    return write_gguf(tmp_path / "qwen35.gguf", architecture="qwen35", layers=65,
                      context=262144, embedding=5120, hparams=QWEN35_27B, **kwargs)


def test_a_hybrid_model_gives_a_kv_cache_to_every_fourth_layer(tmp_path: Path):
    facts = read_facts(qwen35(tmp_path))

    # 65 blocks, one of them a NextN head; 64 main layers, every 4th keeps KV
    assert layer_split(facts) == (16, 48)


def test_the_kv_cache_is_the_size_the_run_reported(tmp_path: Path):
    facts = read_facts(qwen35(tmp_path))

    # the logged run held 12 of its 16 layers in f16 and 4 in f8_e4m3
    mixed = (12 * kv_bytes(facts, REFERENCE_CTX, "f16", "f16")
             + 4 * kv_bytes(facts, REFERENCE_CTX, "f8_e4m3", "f8_e4m3")) / 16
    assert round(mixed / MIB) == 8960
    assert round(kv_bytes(facts, REFERENCE_CTX) / MIB) == 10240


def test_the_recurrent_state_is_the_size_the_run_reported(tmp_path: Path):
    facts = read_facts(qwen35(tmp_path))

    assert round(state_bytes(facts, 1) / MIB, 2) == 149.62
    # it is per sequence and, unlike the KV cache, indifferent to the context
    assert state_bytes(facts, 4) == 4 * state_bytes(facts, 1)


def test_a_cheaper_cache_type_is_cheaper_in_proportion(tmp_path: Path):
    facts = read_facts(qwen35(tmp_path))
    full = kv_bytes(facts, 32768, "f16", "f16")

    assert kv_bytes(facts, 32768, "q8_0", "q8_0") / full == 34 / 64
    assert kv_bytes(facts, 32768, "q4_0", "q4_0") / full == 18 / 64
    # mixing the two is allowed, and lands in between
    assert full > kv_bytes(facts, 32768, "f16", "q8_0") > kv_bytes(facts, 32768, "q8_0", "q8_0")


def test_a_plain_model_caches_every_layer(tmp_path: Path):
    facts = read_facts(write_gguf(tmp_path / "plain.gguf", layers=32, embedding=4096,
                                  hparams={"attention.head_count": 32,
                                           "attention.head_count_kv": 8,
                                           "attention.key_length": 128,
                                           "attention.value_length": 128}))

    assert layer_split(facts) == (32, 0)
    assert state_bytes(facts) == 0
    # 32 layers x 4096 tokens x 8 heads x 128 wide x 2 bytes, K and V
    assert kv_bytes(facts, 4096) / MIB == 32 * 4096 * 8 * 128 * 2 * 2 / MIB


def test_a_partly_offloaded_model_only_pays_for_what_is_on_the_gpu(tmp_path: Path):
    facts = read_facts(qwen35(tmp_path, pad_to=66 * 1024 * 1024))

    assert weight_bytes(facts, True, 0) == facts.file_bytes
    # -ngl counts the output layer too, so 33 of 66 is half the file
    assert weight_bytes(facts, False, 33) == facts.file_bytes / 2
    assert weight_bytes(facts, False, 999) == facts.file_bytes


def test_the_context_that_fits_is_the_inverse_of_the_cache_size(tmp_path: Path):
    facts = read_facts(qwen35(tmp_path))
    room = kv_bytes(facts, 32768) / MIB

    assert context_for_budget(facts, room) == 32768
    assert context_for_budget(facts, room, "q8_0", "q8_0") > 32768
    assert context_for_budget(facts, 0) == 0


def test_the_estimate_adds_up_and_says_what_a_hybrid_model_costs(tmp_path: Path):
    facts = read_facts(qwen35(tmp_path, pad_to=4 * 1024 * 1024))
    spec = DEFAULTS.with_values({"ctx_size": 32768, "parallel": 2})

    report = estimate(spec, facts, devices=2)

    assert report.complete
    assert report.total_mib == sum(term.mib for term in report.terms)
    assert [term.label for term in report.terms] == [
        "Weights", "KV cache", "Recurrent state", "Compute buffers", "ngram-v2 buffers"]
    assert any("every 4th layer" in note for note in report.notes)


@pytest.mark.parametrize("spec_type,base_mode", [("ngram-v2", "none"), ("ngram-v2-mtp", "mtp")])
@pytest.mark.parametrize("devices", [1, 2])
def test_qwen4_v2_memory_is_priced_per_device(tmp_path: Path, spec_type, base_mode, devices):
    facts = read_facts(write_gguf(tmp_path / "qwen4.gguf", architecture="qwen4exp", layers=41,
                                  context=262144, embedding=2048, hparams=QWEN35_27B))
    spec = DEFAULTS.with_values({"spec_type": spec_type})
    report = estimate(spec, facts, devices=devices)
    base = estimate(spec.with_values({"spec_type": base_mode}), facts, devices=devices)
    term = next(term for term in report.terms if term.label == "ngram-v2 buffers")
    assert term.mib == 140 * devices
    assert report.total_mib == pytest.approx(base.total_mib + 140 * devices)
    assert "two-GPU Vulkan" in term.detail


def test_dense_v2_memory_is_priced_with_and_without_mtp(tmp_path: Path):
    facts = read_facts(qwen35(tmp_path))
    report = estimate(DEFAULTS, facts, devices=2)
    assert next(term.mib for term in report.terms if term.label == "ngram-v2 buffers") == 200
    # D171: the dense model drafts as long next to MTP, and its replay buffer costs more there
    combined = estimate(DEFAULTS.with_values({"spec_type": "ngram-v2-mtp"}), facts, devices=2)
    assert next(term.mib for term in combined.terms if term.label == "ngram-v2 buffers") == 400
    assert all("ngram-v2 GPU overhead is not estimated" not in note for note in combined.notes)
    cpu = estimate(DEFAULTS.with_values({"gpu_layers_all": False, "gpu_layers": 0}), facts, devices=2)
    assert all(term.label != "ngram-v2 buffers" for term in cpu.terms)


def test_without_a_model_the_estimate_says_so_instead_of_guessing():
    report = estimate(DEFAULTS, None)

    assert not report.complete
    assert report.total_mib == 0
    assert report.notes

@pytest.mark.parametrize("spec_type", ["mtp", "ngram-mtp", "ngram-v2-mtp"])
def test_the_opt_in_mtp_f16_tail_is_priced_once_it_is_set(tmp_path: Path, spec_type):
    facts = read_facts(qwen35(tmp_path))

    # the reference run: 12 of the 16 attention layers in f16, the rest f8_e4m3
    spec = DEFAULTS.with_values({
        "ctx_size": REFERENCE_CTX,
        "spec_type": spec_type,
        "cache_type_k": "f8_e4m3",
        "cache_type_v": "f8_e4m3",
        "env_vars": "LLAMA_VK_MTP_KV_LAST_F16=12\nLLAMA_MTP_DEVICE_HANDOFF=1",
    })

    report = estimate(spec, facts, devices=2)
    tail = next(term for term in report.terms if term.label == "MTP f16 KV tail")
    # 8960 MiB logged with the tail, 5120 MiB without it
    assert round(tail.mib) == 3840
    assert round(report.total_mib) == round(
        10240 - 5120 + 3840 + sum(term.mib for term in report.terms
                                  if term.label not in {"KV cache", "MTP f16 KV tail"}))
    assert any("f16 KV tail is priced" in note for note in report.notes)

@pytest.mark.parametrize("spec_type", ["mtp", "ngram-mtp", "ngram-v2-mtp"])
def test_the_tail_count_and_who_chose_it(tmp_path: Path, spec_type):
    """The layer count the build picks, and whether it or the run is responsible."""
    facts = read_facts(qwen35(tmp_path))
    base = {"spec_type": spec_type, "cache_type_k": "f8_e4m3", "cache_type_v": "f8_e4m3"}

    short = DEFAULTS.with_values({**base, "ctx_size": 49152, "build_dir": "build-vulkan-gcc16"})
    assert mtp_tail_layers_for(short, facts) == (8, True)

    long_ctx = short.with_values({"ctx_size": 98304})
    assert mtp_tail_layers_for(long_ctx, facts) == (12, True), "long f8 contexts take twelve"

    explicit = long_ctx.with_values({"env_vars": "LLAMA_VK_MTP_KV_LAST_F16=4"})
    assert mtp_tail_layers_for(explicit, facts) == (4, False), "an explicit count is not the build's"

    off = long_ctx.with_values({"env_vars": "LLAMA_VK_MTP_KV_LAST_F16=0"})
    assert mtp_tail_layers_for(off, facts) == (0, False)

    rocm = long_ctx.with_values({"build_dir": "build-rocm72"})
    assert mtp_tail_layers_for(rocm, facts) == (0, False), "HIP never gets a tail"

    # D161: no automatic tail while attention KV layers live in host RAM
    host = long_ctx.with_values({"env_vars": "LLAMA_VK_KV_HOST_LAYERS=10\nLLAMA_VK_KV_HOST_DIRECT=1"})
    assert mtp_tail_layers_for(host, facts) == (0, False)
    forced = host.with_values({"env_vars": "LLAMA_VK_KV_HOST_LAYERS=10\nLLAMA_VK_MTP_KV_LAST_F16=12"})
    assert mtp_tail_layers_for(forced, facts) == (12, False), "an explicit count still wins"
    for inactive in ("LLAMA_VK_KV_HOST_LAYERS=0", "LLAMA_VK_KV_HOST_LAYERS=10\nLLAMA_VK_KV_HOST_MODE=none",
                     "LLAMA_VK_KV_HOST_LAYERS=10\nLLAMA_KV_DEVICE=Vulkan0"):
        assert mtp_tail_layers_for(long_ctx.with_values({"env_vars": inactive}), facts) == (12, True), inactive

    # q8_0 is a quantized cache too, but never takes the long-context twelve
    q8 = short.with_values({"ctx_size": 131072, "cache_type_k": "q8_0", "cache_type_v": "q8_0"})
    assert mtp_tail_layers_for(q8, facts) == (8, True)

    plain = long_ctx.with_values({"cache_type_k": "f16", "cache_type_v": "f16"})
    assert mtp_tail_layers_for(plain, facts) == (0, False), "nothing to override on an f16 cache"

    no_mtp = long_ctx.with_values({"spec_type": "none"})
    assert mtp_tail_layers_for(no_mtp, facts) == (0, False)

    # D165 M1: the build drops the automatic tail for Qwen4 (qwen4exp); an explicit count still wins
    qwen4 = read_facts(write_gguf(tmp_path / "qwen4.gguf", architecture="qwen4exp", layers=41,
                                  context=262144, embedding=2048, hparams=QWEN35_27B))
    assert mtp_tail_layers_for(long_ctx, qwen4) == (0, False)
    assert mtp_tail_layers_for(explicit, qwen4) == (4, False)

@pytest.mark.parametrize("spec_type", ["mtp", "ngram-mtp", "ngram-v2-mtp"])
def test_the_vulkan_tail_is_automatic_but_rocm_stays_opt_in(tmp_path: Path, spec_type):
    facts = read_facts(qwen35(tmp_path))
    spec = DEFAULTS.with_values({"ctx_size": REFERENCE_CTX, "spec_type": spec_type,
                                 "cache_type_k": "f8_e4m3", "cache_type_v": "f8_e4m3",
                                 "build_dir": "build-vulkan-linux"})

    report = estimate(spec, facts, devices=2)

    tail = next(term for term in report.terms if term.label == "MTP f16 KV tail")
    assert round(tail.mib) == 3840
    assert any("automatic Vulkan" in note for note in report.notes)
    rocm = spec.with_values({"build_dir": "build-rocm-linux"})
    assert all(term.label != "MTP f16 KV tail"
               for term in estimate(rocm, facts, devices=2).terms)
    disabled = spec.with_values({"env_vars": "LLAMA_VK_MTP_KV_LAST_F16=0"})
    assert all(term.label != "MTP f16 KV tail"
               for term in estimate(disabled, facts, devices=2).terms)
    # an MTP run on an f16 cache has no delta to pay either
    f16_spec = DEFAULTS.with_values({"spec_type": spec_type, "env_vars": "LLAMA_VK_MTP_KV_LAST_F16=12"})
    assert mtp_tail_bytes(facts, REFERENCE_CTX, "f16", "f16", 12) == 0
    assert all(term.label != "MTP f16 KV tail"
               for term in estimate(f16_spec, facts, devices=2).terms)


def test_capacity_spends_what_the_weights_leave_and_no_more(tmp_path: Path):
    facts = read_facts(qwen35(tmp_path, pad_to=4 * MIB))
    room = 16304.0

    cap = capacity(facts, room)

    assert cap.known and cap.loads
    assert cap.spare_mib == room - cap.weights_mib - cap.fixed_mib
    # every token has a price, and the context is what the spare room buys
    assert cap.context * cap.per_token_mib <= cap.spare_mib
    assert (cap.context + CONTEXT_PAD) * cap.per_token_mib > cap.spare_mib
    assert cap.context % CONTEXT_PAD == 0, "llama.cpp pads the context to 256 tokens"


def test_capacity_never_promises_more_context_than_the_model_was_trained_for(tmp_path: Path):
    facts = read_facts(qwen35(tmp_path, pad_to=4 * MIB))

    cap = capacity(facts, 200_000.0)

    assert cap.whole and cap.context == facts.n_ctx_train
    # and the room the model cannot use is reported as still free
    assert round(cap.leftover_mib) == round(cap.spare_mib - cap.context * cap.per_token_mib)


def test_capacity_reports_a_model_that_cannot_load_rather_than_a_context_of_zero(tmp_path: Path):
    facts = read_facts(qwen35(tmp_path, pad_to=64 * MIB))

    cap = capacity(facts, 32.0)

    assert cap.known and not cap.loads and not cap.fits
    assert cap.spare_mib < 0


def test_capacity_of_an_unreadable_header_claims_nothing():
    cap = capacity(None, 16304.0)

    assert not cap.known and not cap.loads and cap.context == 0
