"""What a run will ask of the GPUs, before anything is started.

The point of this module is the question every OOM answers too late: will this
model, at this context, on these devices, actually load? Nothing here runs a
process or touches a driver -- the numbers come from the GGUF header and the
settings, using llama.cpp's own allocation rules.

The KV and recurrent-state formulas are the ones in `llama-kv-cache.cpp` and
`llama-hparams.cpp`, and they were checked against the sizes real runs printed:
Qwen3.8-27B at 163840 tokens reports `size = 8960.00 MiB (163840 cells, 16
layers)`, which is what `kv_bytes` returns for that header. The compute buffer
is the one term with no closed form, so it is a measured rule of thumb.
"""

from __future__ import annotations

from dataclasses import dataclass

from gui2.core.gguf import ModelFacts
from gui2.core.params import NGRAM_V2_TYPES, uses_mtp

MIB = 1024 * 1024
GIB = 1024 * MIB

#: llama_context rounds a context request up to this many tokens, so anything
#: between two multiples is charged the higher one (llama-context.cpp).
CONTEXT_PAD = 256

#: Bytes per KV element. The quantized types carry a scale per 32-value block,
#: which is why q8_0 is not exactly one byte per element.
KV_ELEMENT_BYTES: dict[str, float] = {
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 34 / 32,
    "q4_0": 18 / 32,
    "f8_e4m3": 1.0,
    "f8_e5m2": 1.0,
}

#: Graph buffers scale with the micro-batch and the embedding width. Measured
#: across runs at ubatch 512-1024 on 5120-wide models: one f32 copy of the
#: micro-batch per device, within a few MiB.
_COMPUTE_COPIES = 1.0


@dataclass(frozen=True, slots=True)
class Term:
    """One line of the estimate."""

    label: str
    mib: float
    detail: str = ""


@dataclass(frozen=True, slots=True)
class Estimate:
    terms: tuple[Term, ...] = ()
    notes: tuple[str, ...] = ()
    #: False when the header does not say enough to compute the KV cache
    complete: bool = True

    @property
    def total_mib(self) -> float:
        return sum(term.mib for term in self.terms)


def gib(mib: float) -> str:
    """A VRAM figure at the precision a person can act on.

    The tenth of a gigabyte stays: at the sizes this deals in, it is often the
    whole margin between fitting and not.
    """
    if mib >= 1024:
        return f"{mib / 1024:.1f} GiB"
    return f"{mib:.0f} MiB"


def element_bytes(cache_type: str) -> float:
    return KV_ELEMENT_BYTES.get(cache_type or "f16", 2.0)


def layer_split(facts: ModelFacts) -> tuple[int, int]:
    """Layers holding a KV cache, and layers holding a recurrent state.

    A hybrid model (`full_attention_interval`) gives full attention to every
    n-th layer only; the others run linear attention, whose state is a fixed
    size per sequence and does not grow with the context. The NextN/MTP blocks
    appended past the main stack are not part of the main pass.
    """
    total = facts.n_layers or 0
    main = max(0, total - facts.nextn_layers)
    interval = facts.full_attention_interval
    if interval > 1:
        attention = main // interval
        return attention, main - attention
    return total, 0


def kv_bytes(facts: ModelFacts, ctx: int, type_k: str = "f16", type_v: str = "f16") -> float:
    """Bytes the KV cache reserves at this context length."""
    attention, _recurrent = layer_split(facts)
    width_k, width_v = facts.n_embd_k_gqa, facts.n_embd_v_gqa
    if not attention or not width_k:
        return 0.0
    per_token = width_k * element_bytes(type_k) + width_v * element_bytes(type_v)
    return attention * max(0, ctx) * per_token


def _env_value(env_text: str, key: str) -> str | None:
    """The value of `key` in an Environment block, or ``None`` when unset."""
    for line in (env_text or "").splitlines():
        name, separator, value = line.partition("=")
        if separator and name.strip() == key:
            return value.strip()
    return None


def mtp_tail_layers(env_text: str) -> int | None:
    """Explicit ``LLAMA_VK_MTP_KV_LAST_F16``, or ``None`` when unset."""
    value = _env_value(env_text, "LLAMA_VK_MTP_KV_LAST_F16")
    if value is None:
        return None
    try:
        return max(0, int(value))
    except ValueError:
        return 0


def host_kv_active(env_text: str) -> bool:
    """Whether ``LLAMA_VK_KV_HOST_LAYERS`` puts attention KV layers in host RAM.

    The same test the build makes before it picks an MTP tail: a positive layer
    count, no ``LLAMA_VK_KV_HOST_MODE=none`` and no ``LLAMA_KV_DEVICE``.
    """
    try:
        layers = int(_env_value(env_text, "LLAMA_VK_KV_HOST_LAYERS") or 0)
    except ValueError:
        layers = 0
    return (layers > 0
            and _env_value(env_text, "LLAMA_VK_KV_HOST_MODE") != "none"
            and _env_value(env_text, "LLAMA_KV_DEVICE") is None)


def mtp_tail_layers_for(spec, facts: ModelFacts) -> tuple[int, bool]:
    """Layers the MTP f16 KV tail covers for this run, and who chose it.

    Vulkan picks the tail for you whenever the cache is quantized and the draft
    is MTP: 8 layers, or 12 once the context reaches 98304 - unless attention KV
    layers live in host RAM (``LLAMA_VK_KV_HOST_LAYERS``), where D161 measured
    the tail as doubled PCIe reads for no acceptance. An explicit
    ``LLAMA_VK_MTP_KV_LAST_F16`` - including ``0`` - always wins, and HIP never
    gets one because E348 measured the tail as pure cost there. The second
    value says whether the build, rather than the run, is what decided.
    """
    env_text = getattr(spec, "env_vars", "")
    explicit = mtp_tail_layers(env_text)
    if explicit is not None:
        return explicit, False
    build = str(getattr(spec, "build_dir", "")).lower()
    quantized = (spec.cache_type_k == spec.cache_type_v
                 and spec.cache_type_k in {"f8_e4m3", "q8_0"})
    # D165 M1: the KV cache drops the automatic tail for qwen4exp (faster and 1.2 GiB smaller without it)
    if (uses_mtp(spec.spec_type) and "vulkan" in build and quantized and not host_kv_active(env_text)
            and getattr(facts, "architecture", "") != "qwen4exp"):
        return (12 if spec.cache_type_k == "f8_e4m3" and spec.ctx_size >= 98304 else 8), True
    return 0, False

def mtp_tail_bytes(facts: ModelFacts, ctx: int, type_k: str, type_v: str,
                   layers: int) -> float:
    """What keeping the last `layers` KV layers in f16 adds on a quantized cache.

    The tail does not replace the quantized cache, it overrides it layer by
    layer, so the cost is the f16-minus-quantized delta on those layers. At
    ctx 163840 with 12 of 16 layers in f16 that is 3840 MiB - the difference
    between the 8960 MiB the Qwen3.8-27B reference run logged and the 5120 MiB
    a uniformly f8_e4m3 cache would have taken.
    """
    attention, _recurrent = layer_split(facts)
    count = min(max(0, int(layers)), attention)
    if not count or not facts.n_embd_k_gqa:
        return 0.0
    per_token = (facts.n_embd_k_gqa * max(0.0, 2.0 - element_bytes(type_k))
                 + facts.n_embd_v_gqa * max(0.0, 2.0 - element_bytes(type_v)))
    return count * max(0, ctx) * per_token

def state_bytes(facts: ModelFacts, sequences: int = 1) -> float:
    """Bytes the linear-attention layers reserve, one set per sequence."""
    _attention, recurrent = layer_split(facts)
    if not recurrent or not facts.ssm_state or not facts.ssm_inner:
        return 0.0
    conv = max(facts.ssm_conv - 1, 0) * (facts.ssm_inner + 2 * facts.ssm_group * facts.ssm_state)
    state = facts.ssm_state * facts.ssm_inner
    return recurrent * max(1, sequences) * (conv + state) * 4


def compute_bytes(facts: ModelFacts, ubatch: int, sequences: int = 1, devices: int = 1) -> float:
    """Graph and output buffers: small, but not zero at a large micro-batch."""
    if not facts.n_embd:
        return 0.0
    graph = max(1, devices) * max(1, ubatch) * facts.n_embd * 4 * _COMPUTE_COPIES
    logits = facts.n_vocab * 4 * max(1, sequences)
    return graph + logits


def weight_bytes(facts: ModelFacts, gpu_layers_all: bool, gpu_layers: int) -> float:
    """File bytes that end up on a GPU.

    Slightly high on purpose when everything is offloaded: llama.cpp keeps the
    token embedding in host memory, and erring towards "needs more" is the
    error that does not end in an OOM.
    """
    if not facts.file_bytes:
        return 0.0
    layers = facts.n_layers or 0
    if gpu_layers_all or not layers:
        return float(facts.file_bytes)
    return facts.file_bytes * min(max(gpu_layers, 0), layers + 1) / (layers + 1)


def estimate(spec, facts: ModelFacts | None, devices: int = 1,
             mmproj_bytes: int = 0) -> Estimate:
    """The VRAM bill for one RunSpec, itemised."""
    if facts is None or not facts.known:
        return Estimate(notes=("select a model to see what it will need",), complete=False)

    attention, recurrent = layer_split(facts)
    sequences = max(1, spec.parallel)
    terms = [
        Term("Weights", weight_bytes(facts, spec.gpu_layers_all, spec.gpu_layers) / MIB,
             "the whole file" if spec.gpu_layers_all
             else f"{spec.gpu_layers} of {facts.n_layers} layers"),
        Term("KV cache", kv_bytes(facts, spec.ctx_size, spec.cache_type_k, spec.cache_type_v) / MIB,
             f"{attention} attention layers × {spec.ctx_size:,} tokens".replace(",", " ")),
    ]
    state = state_bytes(facts, sequences) / MIB
    if state:
        terms.append(Term("Recurrent state", state,
                          f"{recurrent} linear-attention layers, fixed per sequence"))
    tail, auto_tail = mtp_tail_layers_for(spec, facts)
    tail_mib = 0.0
    if uses_mtp(spec.spec_type) and tail > 0:
        tail_mib = mtp_tail_bytes(facts, spec.ctx_size, spec.cache_type_k,
                                  spec.cache_type_v, tail) / MIB
        if tail_mib:
            terms.append(Term("MTP f16 KV tail", tail_mib,
                              f"last {tail} of {attention} attention layers in f16 "
                              f"(LLAMA_VK_MTP_KV_LAST_F16)"))
    if mmproj_bytes and spec.mmproj_offload:
        terms.append(Term("Vision projector", mmproj_bytes / MIB, "mmproj on the GPU"))
    terms.append(Term("Compute buffers",
                      compute_bytes(facts, spec.ubatch_size, sequences, devices) / MIB,
                      f"ubatch {spec.ubatch_size}"))
    ngram_v2_gpu = (spec.spec_type in NGRAM_V2_TYPES
                    and (spec.gpu_layers_all or spec.gpu_layers > 0))
    v2_per_device = 0
    if ngram_v2_gpu and facts.architecture == "qwen4exp":
        v2_per_device = 140
    elif ngram_v2_gpu and facts.architecture == "qwen35":
        # D171: qwen35 rolls long drafts back by replay too, so the recurrent buffer holds the inputs
        # of 64 pending tokens next to MTP as well (measured peaks +132 / +274 MiB there)
        v2_per_device = 200 if uses_mtp(spec.spec_type) else 100
    if v2_per_device:
        terms.append(Term("ngram-v2 buffers", v2_per_device * max(1, devices),
                          f"about {v2_per_device} MiB per device; estimated from two-GPU Vulkan runs"))

    notes: list[str] = []
    if ngram_v2_gpu and not v2_per_device:
        notes.append("ngram-v2 GPU overhead is not estimated for this model and mode")
    complete = True
    if not facts.n_embd_k_gqa:
        notes.append("this header does not state the attention shape, so the KV cache "
                     "is not in the total")
        complete = False
    if facts.full_attention_interval > 1:
        notes.append(f"hybrid model: only every {facts.full_attention_interval}th layer keeps a "
                     f"KV cache, which is why the context is cheaper here than usual")
    if facts.sliding_window and facts.full_attention_interval <= 1:
        notes.append(f"some layers of this model only keep a {facts.sliding_window}-token "
                     f"window, so the real KV cache will be smaller than shown")
    if uses_mtp(spec.spec_type):
        if tail_mib:
            notes.append("the automatic Vulkan MTP f16 KV tail is priced above; set "
                         "LLAMA_VK_MTP_KV_LAST_F16=0 to disable it"
                         if auto_tail else
                         "the MTP f16 KV tail is priced above: it buys acceptance and "
                         "costs memory; set LLAMA_VK_MTP_KV_LAST_F16=0 to remove it")
        else:
            notes.append("MTP adds a second, small context for the draft head, not counted here")
    return Estimate(terms=tuple(terms), notes=tuple(notes), complete=complete)


def kv_alternatives(facts: ModelFacts, ctx: int, chosen: str,
                    options: tuple[str, ...] = ("f16", "q8_0", "q4_0")) -> list[tuple[str, float]]:
    """The same KV cache at the other cache types, cheapest choice made visible."""
    return [(name, kv_bytes(facts, ctx, name, name) / MIB)
            for name in options if name != chosen]


def context_for_budget(facts: ModelFacts, room_mib: float,
                       type_k: str = "f16", type_v: str = "f16") -> int:
    """The longest context whose KV cache still fits in `room_mib`."""
    per_token = kv_bytes(facts, 1, type_k, type_v)
    if per_token <= 0 or room_mib <= 0:
        return 0
    return int(room_mib * MIB // per_token)


@dataclass(frozen=True, slots=True)
class Capacity:
    """What one model can be asked for on one pool of VRAM.

    `context` is the useful number: not what the model was trained for, but
    what is left to ask for once its weights are down. A model that loads and
    then has room for 8k of context is a different proposition from the same
    model on a bigger card, and the file size alone never says which you have.
    """

    room_mib: float = 0.0
    weights_mib: float = 0.0
    #: everything that does not grow with the context
    fixed_mib: float = 0.0
    per_token_mib: float = 0.0
    context: int = 0
    trained: int = 0
    known: bool = False

    @property
    def spare_mib(self) -> float:
        """VRAM left for context once the weights and fixed buffers are down."""
        return self.room_mib - self.weights_mib - self.fixed_mib

    @property
    def loads(self) -> bool:
        return self.known and self.spare_mib >= 0

    @property
    def fits(self) -> bool:
        """True when there is room for a context worth having."""
        return self.context >= CONTEXT_PAD

    @property
    def whole(self) -> bool:
        """True when the model, not the card, is what limits the context."""
        return self.trained > 0 and self.context >= self.trained

    @property
    def leftover_mib(self) -> float:
        """VRAM still unspent with the context at `context`."""
        return self.spare_mib - self.context * self.per_token_mib


def capacity(facts: ModelFacts | None, room_mib: float,
             type_k: str = "f16", type_v: str = "f16", ubatch: int = 512,
             parallel: int = 1, devices: int = 1) -> Capacity:
    """How much context `facts` can be given in `room_mib` of VRAM.

    Assumes every layer is offloaded, which is the only assumption that makes
    models comparable to each other: partial offload turns the question into
    one about the CPU as well.
    """
    if facts is None or not facts.known:
        return Capacity(room_mib=room_mib)

    weights = weight_bytes(facts, True, 0) / MIB
    fixed = (state_bytes(facts, parallel)
             + compute_bytes(facts, ubatch, parallel, devices)) / MIB
    per_token = kv_bytes(facts, 1, type_k, type_v) / MIB
    spare = room_mib - weights - fixed
    trained = facts.n_ctx_train or 0

    if per_token > 0 and spare > 0:
        affordable = int(spare / per_token) // CONTEXT_PAD * CONTEXT_PAD
    else:
        # no KV cache to price, so the context costs nothing we can see
        affordable = trained if spare > 0 else 0
    if trained:
        affordable = min(affordable, trained)

    return Capacity(room_mib=room_mib, weights_mib=weights, fixed_mib=fixed,
                    per_token_mib=per_token, context=affordable,
                    trained=trained, known=True)
