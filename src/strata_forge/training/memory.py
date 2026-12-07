"""Estimate a run's peak GPU memory from a model's metadata, before anything is downloaded.

The inputs are what a control plane can read without the weights: the model's ``config.json`` and
either its safetensors header (tensor name to dtype and shape) or the Hub's per-dtype parameter
counts. :func:`model_shape` reduces them to a :class:`ModelShape`; :func:`estimate_training_memory`
and :func:`estimate_inference_memory` turn a shape plus the run's settings into a
:class:`MemoryEstimate`.

An estimate is an explained figure, never a measurement. Every component carries the arithmetic it
came from, the estimate lists the assumptions it rests on, and an input the estimate cannot know
(a missing or out-of-bound config value, a quantized checkpoint, an architecture whose blocks the
formula does not describe, an optimizer or loss it does not model) makes that component, and so
the total, ``None`` with the reason in :attr:`MemoryEstimate.unknown`. A guess is never
substituted for an unknown.

The metadata comes from a repository someone else controls, so every size is bounded: at most
:data:`MAX_LAYERS` blocks, dimensions up to :data:`MAX_DIM`, counts and byte totals up to
:data:`MAX_COUNT`. A value past its bound is unknown, never a long computation or an overflow; the
work is proportional to the number of header entries, never to a claimed size. Names the metadata
supplies are reduced to word characters before they reach any text.

The training model follows how the installed transformers, TRL and peft train:

- **weights**: the floating-point parameters at the dtype the runner loads them in (the
  checkpoint's own for the TRL methods, float32 for ``seq_cls``); under QLoRA every linear layer
  inside the blocks at 4 bits plus its quantization constants, the rest at the load dtype (ORPO
  prepares a QLoRA model with peft's ``prepare_model_for_kbit_training``, which upcasts them).
- **adapter / gradients / optimizer**: LoRA weights, their gradients and two AdamW states in float32
  (peft keeps adapter weights in float32), except QLoRA under SFT, DPO and KTO, whose trainers cast
  the trainable weights to bf16; a full fine-tune keeps gradients and both AdamW states in the
  parameters' dtype.
- **reference_weights**: a second frozen copy of the model for DPO / KTO without an adapter.
- **activations**: per token and block, what an SDPA decoder or encoder block saves for backward,
  plus what each LoRA-adapted module saves again on the adapter's path; with gradient
  checkpointing, one input per block plus one block recomputed.
- **logits**: the loss's tensors over the vocabulary at the start of backward, per method.
- **runtime**: the CUDA context and library workspaces.

Pure: no network, no ``torch``, no device.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Annotated, Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from strata_forge.training.methods import pick_method
from strata_forge.training.peft import QLoRAConfig

if TYPE_CHECKING:
    from collections.abc import Iterable

__all__ = [
    "MAX_COUNT",
    "MAX_DIM",
    "MAX_LAYERS",
    "MAX_TARGET_MODULES",
    "LinearLayer",
    "MemoryComponent",
    "MemoryEstimate",
    "MemoryFit",
    "ModelShape",
    "TrainingSetup",
    "estimate_inference_memory",
    "estimate_training_memory",
    "model_shape",
]

type LoadDtype = Literal["float32", "float16", "bfloat16"]
type InferenceDtype = Literal["float32", "float16", "bfloat16", "checkpoint", "vllm_auto"]
type Precision = Literal["fp32", "fp16", "bf16"]
type Adapter = Literal["none", "lora", "qlora"]
type ComponentName = Literal[
    "weights",
    "reference_weights",
    "adapter",
    "gradients",
    "optimizer",
    "activations",
    "logits",
    "runtime",
]
type FitVerdict = Literal["fits", "may_not_fit", "weights_exceed_gpu", "unknown"]

#: The most blocks a model may claim before its layer count is unknown.
MAX_LAYERS = 4096
#: The largest width, head count or vocabulary a model may claim before it is unknown.
MAX_DIM = 1 << 20
#: The largest tensor size, parameter count or byte total the estimate works with.
MAX_COUNT = 1 << 53
#: The most header entries read; a longer header leaves the parameters unknown.
_MAX_TENSORS = 1 << 20
#: The most kinds of linear layer read from a header; past it the config's formula is used.
_MAX_LINEAR_KINDS = 4096
#: The most ``target_modules`` a setup names, and the longest name.
MAX_TARGET_MODULES = 64
_MAX_TARGET_LENGTH = 256

_LOAD_DTYPE_BYTES: dict[LoadDtype, int] = {"float32": 4, "float16": 2, "bfloat16": 2}
_SAFETENSORS_LOAD: dict[str, LoadDtype] = {"F32": "float32", "F16": "float16", "BF16": "bfloat16"}
_FLOAT_BITS = {"F64": 64, "F32": 32, "F16": 16, "BF16": 16}
_INTEGER_BITS = {
    "BOOL": 8,
    "U8": 8,
    "I8": 8,
    "U16": 16,
    "I16": 16,
    "U32": 32,
    "I32": 32,
    "U64": 64,
    "I64": 64,
}
#: Sub-byte and 8-bit float formats: a checkpoint storing weights in one is a quantized checkpoint.
_QUANTIZED_BITS = {"F8_E4M3": 8, "F8_E5M2": 8, "F8_E8M0": 8, "F6_E2M3": 6, "F6_E3M2": 6, "F4": 4}

#: Architectures whose blocks the activation formula describes: pre-norm or post-norm attention
#: plus MLP blocks that run attention through SDPA (no attention-score matrix kept). Anything else
#: (eager attention such as deberta-v2's, state-space or hybrid blocks, parallel blocks) is unknown.
_SDPA_BLOCK_TYPES = frozenset(
    {
        "llama",
        "mistral",
        "qwen2",
        "qwen3",
        "gemma",
        "phi3",
        "granite",
        "olmo2",
        "starcoder2",
        "gpt2",
        "bert",
        "roberta",
        "xlm-roberta",
    }
)
#: ``tie_word_embeddings`` when a config omits it: each model type's own config-class default, as
#: the locked transformers declares it. A type not listed has no known default.
_TIE_DEFAULTS: dict[str, bool] = {
    "llama": False,
    "mistral": False,
    "mixtral": False,
    "qwen2": False,
    "qwen2_moe": False,
    "qwen3": False,
    "phi": False,
    "phi3": False,
    "granite": False,
    "olmo": False,
    "olmo2": False,
    "gpt_neox": False,
    "gemma": True,
    "gemma2": True,
    "gemma3_text": True,
    "starcoder2": True,
    "gpt2": True,
    "bert": True,
    "roberta": True,
    "xlm-roberta": True,
    "deberta-v2": True,
}
#: Allow-listed blocks with dropout layers of their own: each keeps a one-byte mask over the
#: hidden values after attention and after the MLP.
_DROPOUT_BLOCK_TYPES = frozenset({"gpt2", "bert", "roberta", "xlm-roberta"})
#: Methods whose trainer casts a QLoRA model's trainable parameters to bf16 (QLoRA's recipe); ORPO
#: prepares the model with peft's kbit preparation instead and keeps them in float32.
_BF16_QLORA_ADAPTER_METHODS = frozenset({"sft", "dpo", "kto"})
#: Methods that score a second, frozen copy of the model. Held equal to the preference runner's own
#: set by a test.
_REFERENCE_METHODS = frozenset({"dpo", "kto"})
#: Sequences one batch row puts through the model with gradients. DPO and ORPO concatenate the
#: chosen and rejected completions; KTO's KL pass over mismatched pairs runs without gradients
#: before the policy pass, so it holds nothing at the peak.
_SEQUENCES_PER_ROW = {"sft": 1, "dpo": 2, "orpo": 2, "kto": 1, "seq_cls": 1}
#: Bytes per logit at the start of backward, (16-bit compute, float32 compute). Full
#: cross-entropy (SFT's ``nll`` and ``dft``): the logits, the float32 copy the loss reads, the
#: float32 log-softmax it keeps and that output's gradient. Preference methods: the logits, a
#: shifted copy and the per-row log-softmax outputs, then their gradients; the reference pass's
#: logits are transient and smaller than that.
_FULL_CE_BYTES = (14, 16)
_PREFERENCE_BYTES = (12, 16)
#: TRL's ``chunked_nll`` computes the head and the loss over this many tokens at a time.
_CHUNKED_CE_TOKENS = 256
#: Optimizer names (``optim``) the estimate models, with bytes per trainable parameter for its
#: states; ``None`` means "two states in the parameter's dtype" (AdamW).
_OPTIMIZER_STATE_BYTES: dict[str, int | None] = {
    "adamw_torch": None,
    "adamw_torch_fused": None,
    "adamw_hf": None,
    "adamw_bnb_8bit": 2,
    "adamw_8bit": 2,
    "paged_adamw_8bit": 2,
}
#: bitsandbytes 4-bit quantizes in blocks of 64 weights; double quantization stores each block's
#: scale in 8 bits plus one float32 per 256 blocks, plain quantization one float32 per block.
_NF4_BLOCK = 64
_NF4_SECOND_BLOCK = 256
#: The CUDA context, cuBLAS / cuDNN workspaces and kernels a training process holds.
_RUNTIME_BYTES = 1 << 30
_MIXTURE_KEYS = ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts")
_HEAD_NAMES = ("lm_head.weight", "embed_out.weight")
_NOT_BLOCK_LINEAR = ("embed", "lm_head", "wte", "wpe", "position", "shared")


class LinearLayer(BaseModel):
    """One kind of linear layer inside the blocks, and how many of it the model holds.

    ``module`` is the module's name with every layer index replaced by ``*``
    (``model.layers.*.self_attn.q_proj``); ``target_modules`` match it the way peft matches a full
    name. ``in_features`` / ``out_features`` follow ``nn.Linear``'s ``[out, in]`` weight; a GPT-2
    ``Conv1D`` stores the transpose, which no sum here depends on.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    module: str
    in_features: int = Field(ge=0, le=MAX_COUNT)
    out_features: int = Field(ge=0, le=MAX_COUNT)
    count: int = Field(default=1, ge=1, le=_MAX_TENSORS)


class ModelShape(BaseModel):
    """What the estimate knows about a model. ``None`` is an unknown, never a zero."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: The config's ``model_type``, reduced to word characters.
    model_type: str | None = None
    #: Floating-point parameters as the model holds them (a tied output head counted once).
    parameters: int | None = Field(default=None, ge=0, le=MAX_COUNT)
    #: The dtype the checkpoint loads in when no dtype is forced.
    load_dtype: LoadDtype | None = None
    #: Bytes of non-floating tensors (position ids, masks), held at their stored size.
    buffer_bytes: int = Field(default=0, ge=0, le=MAX_COUNT)
    #: Every tensor's stored bytes, for a quantized checkpoint's weights.
    stored_bytes: int | None = Field(default=None, ge=0, le=MAX_COUNT)
    #: Why the checkpoint counts as quantized, or ``None`` when it does not.
    quantized: str | None = None
    #: Parameters of an untied output head, which a classifier does not load (0 when tied).
    output_head_parameters: int | None = Field(default=None, ge=0, le=MAX_COUNT)
    hidden_size: int | None = Field(default=None, ge=1, le=MAX_DIM)
    num_layers: int | None = Field(default=None, ge=1, le=MAX_LAYERS)
    intermediate_size: int | None = Field(default=None, ge=1, le=MAX_DIM)
    attention_heads: int | None = Field(default=None, ge=1, le=MAX_DIM)
    kv_heads: int | None = Field(default=None, ge=1, le=MAX_DIM)
    head_dim: int | None = Field(default=None, ge=1, le=MAX_DIM)
    vocab_size: int | None = Field(default=None, ge=1, le=MAX_DIM)
    gated_mlp: bool | None = None
    mixture_of_experts: bool = False
    #: The linear layers inside the blocks, when a header listed them.
    linear_layers: tuple[LinearLayer, ...] | None = None
    #: Facts about the inputs every estimate over this shape repeats.
    notes: tuple[str, ...] = ()


class TrainingSetup(BaseModel):
    """The run settings that move memory."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    method: str
    adapter: Adapter = "lora"
    lora_r: int = Field(default=16, ge=1)
    lora_dropout: float = Field(default=0.05, ge=0.0, le=1.0)
    #: peft's ``target_modules``; ``None`` is peft's per-architecture default.
    target_modules: tuple[Annotated[str, Field(max_length=_MAX_TARGET_LENGTH)], ...] | None = Field(
        default=None, max_length=MAX_TARGET_MODULES
    )
    per_device_batch_size: int = Field(ge=1)
    #: ``None`` when the trainer does not truncate, so a sequence's length is unknown.
    max_length: int | None = Field(ge=1)
    #: The precision the trainer runs in (TRL turns ``bf16`` on unless ``fp16`` is set).
    precision: Precision = "bf16"
    gradient_checkpointing: bool
    precompute_ref_log_probs: bool = False
    #: The trainer's ``optim``; ``None`` is its default AdamW.
    optimizer: str | None = None
    #: SFT's ``loss_type``; ``None`` is its default ``nll``.
    loss_type: str | None = None
    use_liger_kernel: bool = False
    activation_offloading: bool = False

    @classmethod
    def from_config(
        cls,
        config: BaseModel,
        *,
        method: str,
        adapter: Adapter,
        lora_r: int = 16,
        lora_dropout: float = 0.05,
        target_modules: tuple[str, ...] | None = None,
    ) -> TrainingSetup:
        """Read the settings from a method's own config, as the trainer will receive them.

        A config with ``to_trl_kwargs`` is read through it, so ``extra_trainer_args`` (which win
        there) win here too, and the precision is the one TRL resolves: ``fp16`` when set, float32
        only when ``bf16`` is explicitly off, else ``bf16`` (TRL's default when neither is set).
        Activation checkpointing is on with ``gradient_checkpointing`` or FSDP's
        ``activation_checkpointing``, the two ways transformers turns it on.
        """
        render = getattr(config, "to_trl_kwargs", None)
        rendered = render() if callable(render) else None
        kwargs = _mapping(rendered)
        if kwargs is None:
            return cls.model_validate(
                {
                    "method": method,
                    "adapter": adapter,
                    "lora_r": lora_r,
                    "lora_dropout": lora_dropout,
                    "target_modules": target_modules,
                    "per_device_batch_size": getattr(config, "per_device_batch_size", None),
                    "max_length": getattr(config, "max_length", None),
                    "precision": getattr(config, "precision", "bf16"),
                    "gradient_checkpointing": bool(getattr(config, "gradient_checkpointing", 0)),
                }
            )
        if kwargs.get("fp16"):
            precision: Precision = "fp16"
        elif kwargs.get("bf16") is False:
            precision = "fp32"
        else:
            precision = "bf16"
        fsdp = _mapping(kwargs.get("fsdp_config")) or {}
        optimizer = kwargs.get("optim")
        loss_type = kwargs.get("loss_type")
        return cls.model_validate(
            {
                "method": method,
                "adapter": adapter,
                "lora_r": lora_r,
                "lora_dropout": lora_dropout,
                "target_modules": target_modules,
                "per_device_batch_size": kwargs.get("per_device_train_batch_size"),
                "max_length": kwargs.get("max_length"),
                "precision": precision,
                "gradient_checkpointing": bool(kwargs.get("gradient_checkpointing"))
                or fsdp.get("activation_checkpointing") is True,
                "precompute_ref_log_probs": bool(kwargs.get("precompute_ref_log_probs")),
                "optimizer": optimizer if isinstance(optimizer, str) else None,
                "loss_type": loss_type if isinstance(loss_type, str) else None,
                "use_liger_kernel": bool(kwargs.get("use_liger_kernel")),
                "activation_offloading": bool(kwargs.get("activation_offloading")),
            }
        )


class MemoryComponent(BaseModel):
    """One part of the estimate: its bytes (``None`` when unknown) and how they were reckoned."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: ComponentName
    bytes: int | None = Field(ge=0)
    basis: str


class MemoryFit(BaseModel):
    """An estimate held against one device's memory.

    ``weights_exceed_gpu`` is the one verdict that should stop a launch: the weights alone do not
    fit. ``may_not_fit`` warns; the rest of the estimate rests on assumptions a real run can beat.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    verdict: FitVerdict
    estimate_bytes: int | None
    weights_bytes: int | None
    gpu_bytes: int | None


class MemoryEstimate(BaseModel):
    """A run's estimated peak GPU memory on one device, with its breakdown and assumptions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["training", "inference"]
    #: The sum of the components, or ``None`` when any of them is unknown.
    total_bytes: int | None
    #: The bytes the model's weights alone hold (policy, reference and adapter).
    weights_bytes: int | None
    components: tuple[MemoryComponent, ...]
    assumptions: tuple[str, ...]
    #: Why a component is unknown; empty when the total is known.
    unknown: tuple[str, ...]

    def fit(self, gpu_bytes: int | None) -> MemoryFit:
        """Hold the estimate against one device's total memory."""
        if gpu_bytes is None or gpu_bytes <= 0:
            verdict: FitVerdict = "unknown"
        elif self.weights_bytes is not None and self.weights_bytes > gpu_bytes:
            verdict = "weights_exceed_gpu"
        elif self.total_bytes is None:
            verdict = "unknown"
        elif self.total_bytes > gpu_bytes:
            verdict = "may_not_fit"
        else:
            verdict = "fits"
        return MemoryFit(
            verdict=verdict,
            estimate_bytes=self.total_bytes,
            weights_bytes=self.weights_bytes,
            gpu_bytes=gpu_bytes if gpu_bytes is not None and gpu_bytes > 0 else None,
        )


# --- reading metadata -------------------------------------------------------------------------


def _mapping(value: object) -> Mapping[str, object] | None:
    """A JSON object, or ``None``."""
    return cast("Mapping[str, object]", value) if isinstance(value, Mapping) else None


def _label(value: object) -> str:
    """A repo-supplied name made safe to show: word characters, dots and dashes, at most 32."""
    if not isinstance(value, str):
        return ""
    return "".join(c for c in value[:256] if c.isascii() and (c.isalnum() or c in "_.-"))[:32]


def _count(value: object) -> int | None:
    """A non-negative integer from JSON within :data:`MAX_COUNT`, or ``None`` (``bool`` is not)."""
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= MAX_COUNT:
        return None
    return value


def _text_config(config: Mapping[str, object]) -> Mapping[str, object]:
    """The language model's own config: a multimodal config nests it under ``text_config``."""
    nested = _mapping(config.get("text_config"))
    if nested is not None and any(k in nested for k in ("hidden_size", "d_model")):
        return nested
    return config


def _dim(config: Mapping[str, object], notes: list[str], bound: int, *keys: str) -> int | None:
    """The first positive integer among ``keys`` within ``bound``; past the bound, unknown."""
    for key in keys:
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            continue
        if value > bound:
            notes.append(f"{key} is past the bound of {bound:,}, so it is unknown.")
            return None
        return value
    return None


def _absent(config: Mapping[str, object], *keys: str) -> bool:
    """No key holds a positive integer, so a value may be derived (one past its bound may not)."""
    return not any(
        isinstance(v, int) and not isinstance(v, bool) and v > 0
        for v in (config.get(key) for key in keys)
    )


def _config_dtype(config: Mapping[str, object]) -> LoadDtype | None:
    for source in (config, _text_config(config)):
        for key in ("dtype", "torch_dtype"):
            value = source.get(key)
            for dtype in _LOAD_DTYPE_BYTES:
                if value == dtype:
                    return dtype
    return None


def _config_quantized(config: Mapping[str, object]) -> str | None:
    for key in ("quantization_config", "quantization"):
        value = _mapping(config.get(key))
        if value is not None:
            method = _label(value.get("quant_method"))
            return f"{key} ({method})" if method else key
    return None


def _numel(name: str, shape: object) -> tuple[tuple[int, ...], int | None]:
    """A tensor's dimensions and element count; the count is ``None`` past :data:`MAX_COUNT`."""
    if not isinstance(shape, list | tuple):
        msg = f"safetensors header entry {_label(name)!r} has no dtype and shape"
        raise ValueError(msg)
    dims: list[int] = []
    total: int | None = 1
    for dim in cast("list[object] | tuple[object, ...]", shape):
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
            msg = f"safetensors header entry {_label(name)!r} has an invalid shape"
            raise ValueError(msg)
        if dim > MAX_COUNT:
            return tuple(dims), None
        dims.append(dim)
        total = None if total is None or total * dim > MAX_COUNT else total * dim
    return tuple(dims), total


def _is_block_linear(name: str, shape: tuple[int, ...], vocab: int | None) -> bool:
    if len(shape) != 2 or not name.endswith(".weight"):
        return False
    lowered = name.lower()
    if any(word in lowered for word in _NOT_BLOCK_LINEAR):
        return False
    return vocab is None or vocab not in shape


def _pattern(module: str) -> str:
    return ".".join("*" if part.isdigit() else part for part in module.split("."))


class _Reading:
    """What one pass over a header or a count table found."""

    def __init__(self) -> None:
        self.bits: dict[str, int] = {}
        self.head_parameters: int | None = None
        self.linear: tuple[LinearLayer, ...] | None = None
        self.gated: bool | None = None
        self.complete = True


def _read_header(
    header: Mapping[str, object], tie: bool | None, vocab: int | None, notes: list[str]
) -> _Reading:
    reading = _Reading()
    if len(header) > _MAX_TENSORS:
        notes.append(f"The header lists more than {_MAX_TENSORS:,} tensors, past the bound.")
        reading.complete = False
        return reading
    tensors: list[tuple[str, str, tuple[int, ...], int]] = []
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        fields = _mapping(entry) or {}
        dtype = fields.get("dtype")
        if not isinstance(dtype, str):
            msg = f"safetensors header entry {_label(name)!r} has no dtype and shape"
            raise ValueError(msg)
        dims, numel = _numel(name, fields.get("shape"))
        if numel is None:
            notes.append("A tensor in the header is past the size bound.")
            reading.complete = False
            return reading
        tensors.append((name, dtype, dims, numel))
    embedding_shapes = {dims for name, _, dims, _ in tensors if "embed" in name.lower()}
    head = 0
    counts: dict[str, int] = {}
    layers: dict[tuple[str, int, int], int] = {}
    for name, dtype, dims, numel in tensors:
        is_head = name.endswith(_HEAD_NAMES)
        if is_head and tie is True and dims in embedding_shapes:
            notes.append("The checkpoint stores its tied output head twice; it is held once.")
            continue
        if is_head and dtype in _FLOAT_BITS:
            head += numel
        counts[dtype] = counts.get(dtype, 0) + numel
        if dtype in _FLOAT_BITS and _is_block_linear(name, dims, vocab):
            key = (_pattern(name.removesuffix(".weight")), dims[1], dims[0])
            layers[key] = layers.get(key, 0) + 1
    reading.bits = counts
    reading.head_parameters = head
    if len(layers) > _MAX_LINEAR_KINDS:
        notes.append(
            f"The header lists more than {_MAX_LINEAR_KINDS:,} kinds of linear layer, past the "
            "bound; the config's formula stands in for them."
        )
        return reading
    reading.linear = tuple(
        LinearLayer(module=m, in_features=i, out_features=o, count=n)
        for (m, i, o), n in sorted(layers.items())
    )
    reading.gated = any("gate" in layer.module.rsplit(".", 1)[-1] for layer in reading.linear) or (
        any(layer.module.endswith((".w1", ".w3")) for layer in reading.linear)
    )
    return reading


def _read_counts(
    parameter_counts: Mapping[str, object],
    tie: bool | None,
    head_size: int | None,
    notes: list[str],
) -> _Reading:
    reading = _Reading()
    for dtype, value in parameter_counts.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            msg = f"parameter count for {_label(dtype)!r} is not a non-negative integer"
            raise ValueError(msg)
        count = _count(value)
        if count is None:
            notes.append("A parameter count is past the bound.")
            reading.complete = False
            return reading
        reading.bits[dtype] = count
    if tie is False:
        reading.head_parameters = head_size
    elif tie is True:
        reading.head_parameters = 0
        notes.append(
            "Parameter counts cannot show a tied output head stored twice; any such copy is "
            "counted."
        )
    else:
        notes.append(
            "Parameter counts cannot show whether an output head is stored; any is counted."
        )
    return reading


def _tie(config: Mapping[str, object], text: Mapping[str, object], notes: list[str]) -> bool | None:
    """Whether the output head is tied: the config's own value, else its model type's default.

    ``None`` when neither says, and then a head the checkpoint stores is counted as its own.
    """
    value = text.get("tie_word_embeddings", config.get("tie_word_embeddings"))
    if isinstance(value, bool):
        return value
    model_type = _label(text.get("model_type")) or _label(config.get("model_type"))
    default = _TIE_DEFAULTS.get(model_type)
    if default is None:
        notes.append(
            "tie_word_embeddings is absent and the model type has no known default; an output "
            "head the checkpoint stores is counted."
        )
    else:
        notes.append(
            f"tie_word_embeddings is absent; {model_type}'s default "
            f"({'tied' if default else 'untied'}) is taken."
        )
    return default


def model_shape(
    config: Mapping[str, object],
    *,
    header: Mapping[str, object] | None = None,
    parameter_counts: Mapping[str, object] | None = None,
) -> ModelShape:
    """Reduce a model's metadata to the shape the estimates read.

    Args:
        config: The model's ``config.json``.
        header: The safetensors header (merged across shards): tensor name to ``dtype`` and
            ``shape``. The most exact source: it names the linear layers and a stored tied head.
        parameter_counts: The Hub's per-dtype parameter counts (``safetensors.parameters``), when
            no header is at hand.

    Raises:
        ValueError: Both sources given, or a malformed header entry or count.
    """
    if header is not None and parameter_counts is not None:
        msg = "give a safetensors header or parameter counts, not both"
        raise ValueError(msg)
    text = _text_config(config)
    notes: list[str] = []
    hidden = _dim(text, notes, MAX_DIM, "hidden_size", "n_embd", "d_model")
    heads = _dim(text, notes, MAX_DIM, "num_attention_heads", "n_head")
    vocab = _dim(text, notes, MAX_DIM, "vocab_size") or _dim(config, notes, MAX_DIM, "vocab_size")
    tie = _tie(config, text, notes)

    reading = _Reading()
    if header is not None:
        reading = _read_header(header, tie, vocab, notes)
    elif parameter_counts is not None:
        head_size = vocab * hidden if vocab is not None and hidden is not None else None
        reading = _read_counts(parameter_counts, tie, head_size, notes)

    parameters: int | None = None
    stored: int | None = None
    buffers = 0
    quantized = _config_quantized(config)
    if reading.complete and reading.bits:
        floats = sum(n for d, n in reading.bits.items() if d in _FLOAT_BITS)
        stored_bits = 0
        unknown_dtypes: list[str] = []
        for dtype, n in reading.bits.items():
            if dtype in _FLOAT_BITS:
                stored_bits += n * _FLOAT_BITS[dtype]
            elif dtype in _INTEGER_BITS:
                buffers += n * _INTEGER_BITS[dtype] // 8
                stored_bits += n * _INTEGER_BITS[dtype]
            elif dtype in _QUANTIZED_BITS:
                stored_bits += n * _QUANTIZED_BITS[dtype]
                quantized = quantized or f"weights stored as {dtype}"
            else:
                unknown_dtypes.append(dtype)
        stored_bytes = -(-stored_bits // 8)
        if unknown_dtypes:
            named = ", ".join(sorted({_label(d) or "unnamed" for d in unknown_dtypes})[:3])
            notes.append(f"Unknown tensor dtypes in the checkpoint: {named}.")
        elif max(floats, stored_bytes) > MAX_COUNT:
            notes.append("The checkpoint's size is past the bound.")
        else:
            parameters, stored = floats, stored_bytes
            if quantized is None and stored and buffers * 100 > stored:
                quantized = "integer tensors hold packed weights"
    if stored is None:
        buffers = 0
    head_parameters = reading.head_parameters
    if head_parameters is not None and head_parameters > MAX_COUNT:
        head_parameters = None

    load_dtype = _config_dtype(config)
    if load_dtype is None:
        by_dtype: dict[LoadDtype, int] = {}
        for stored_dtype, n in reading.bits.items():
            as_loaded = _SAFETENSORS_LOAD.get(stored_dtype)
            if as_loaded is not None:
                by_dtype[as_loaded] = by_dtype.get(as_loaded, 0) + n
        if by_dtype:
            load_dtype = max(by_dtype, key=lambda d: by_dtype[d])

    gated = reading.gated
    if gated is None:
        activation = text.get("hidden_act", text.get("activation_function"))
        gated = True if isinstance(activation, str) and "glu" in activation.lower() else None
    mixture = any(
        isinstance(v, int) and not isinstance(v, bool) and v > 1
        for v in (text.get(key) for key in _MIXTURE_KEYS)
    )
    mlp_keys = ("intermediate_size", "n_inner", "ffn_dim", "d_ff")
    intermediate = _dim(text, notes, MAX_DIM, *mlp_keys)
    if _absent(text, *mlp_keys) and hidden is not None and text.get("model_type") == "gpt2":
        intermediate = 4 * hidden if 4 * hidden <= MAX_DIM else None
    kv_keys = ("num_key_value_heads", "num_kv_heads")
    kv = _dim(text, notes, MAX_DIM, *kv_keys)
    if _absent(text, *kv_keys) and heads is not None:
        kv = 1 if text.get("multi_query") is True else heads
    head_dim = _dim(text, notes, MAX_DIM, "head_dim")
    if (
        _absent(text, "head_dim")
        and hidden is not None
        and heads is not None
        and hidden % heads == 0
    ):
        head_dim = hidden // heads

    return ModelShape(
        model_type=_label(config.get("model_type")) or None,
        parameters=parameters,
        load_dtype=load_dtype,
        buffer_bytes=buffers,
        stored_bytes=stored,
        quantized=quantized,
        output_head_parameters=head_parameters,
        hidden_size=hidden,
        num_layers=_dim(text, notes, MAX_LAYERS, "num_hidden_layers", "n_layer", "num_layers"),
        intermediate_size=intermediate,
        attention_heads=heads,
        kv_heads=kv,
        head_dim=head_dim,
        vocab_size=vocab,
        gated_mlp=gated,
        mixture_of_experts=mixture,
        linear_layers=reading.linear,
        notes=tuple(dict.fromkeys(notes)),
    )


# --- estimating -------------------------------------------------------------------------------


class _Parts:
    """The components, assumptions and unknowns an estimate collects."""

    def __init__(self, notes: tuple[str, ...]) -> None:
        self.components: list[MemoryComponent] = []
        self.assumptions: list[str] = list(notes)
        self.unknown: list[str] = []

    def add(self, name: ComponentName, value: int | None, basis: str) -> None:
        if value is not None and value > MAX_COUNT:
            value, basis = None, f"past the bound of {MAX_COUNT:,} bytes"
        self.components.append(MemoryComponent(name=name, bytes=value, basis=basis))
        if value is None:
            self.unknown.append(f"{name}: {basis}")


def _formula_linear(shape: ModelShape, gated: bool) -> tuple[LinearLayer, ...] | None:
    """The block linear layers of a llama-style decoder, from the config alone."""
    h, layers, i = shape.hidden_size, shape.num_layers, shape.intermediate_size
    heads, kv, dim = shape.attention_heads, shape.kv_heads, shape.head_dim
    if h is None or layers is None or i is None or heads is None or kv is None or dim is None:
        return None
    q, kvd = heads * dim, kv * dim
    per_layer = [
        ("self_attn.q_proj", h, q),
        ("self_attn.k_proj", h, kvd),
        ("self_attn.v_proj", h, kvd),
        ("self_attn.o_proj", q, h),
        *([("mlp.gate_proj", h, i)] if gated else []),
        ("mlp.up_proj", h, i),
        ("mlp.down_proj", i, h),
    ]
    return tuple(
        LinearLayer(
            module=f"model.layers.*.{name}", in_features=fan_in, out_features=fan_out, count=layers
        )
        for name, fan_in, fan_out in per_layer
    )


def _block_linear(shape: ModelShape, gated: bool) -> tuple[LinearLayer, ...] | None:
    if shape.linear_layers is not None:
        return shape.linear_layers
    return _formula_linear(shape, gated)


def _targeted(layers: Iterable[LinearLayer], targets: tuple[str, ...]) -> list[LinearLayer]:
    """peft's ``target_modules`` match: a module's full name or a dotted suffix of it.

    A name and every dotted suffix of it end in the same component, so each target is checked
    only against the layers that share its last component.
    """
    by_last: dict[str, list[LinearLayer]] = {}
    for layer in layers:
        by_last.setdefault(layer.module.rsplit(".", 1)[-1], []).append(layer)
    hit: dict[int, LinearLayer] = {}
    for target in targets:
        for layer in by_last.get(target.rsplit(".", 1)[-1], ()):
            if layer.module == target or layer.module.endswith(f".{target}"):
                hit[id(layer)] = layer
    return list(hit.values())


def _adapted(
    shape: ModelShape, setup: TrainingSetup, gated: bool, parts: _Parts
) -> tuple[list[LinearLayer] | None, str]:
    """The linear layers the adapter wraps, or ``None`` with the reason."""
    layers = _block_linear(shape, gated)
    if layers is None:
        return None, "the model's linear layers are unknown"
    targets = setup.target_modules
    if targets is None or targets == ("all-linear",):
        if targets is None:
            parts.assumptions.append(
                "The adapter is counted on every linear layer in the blocks; peft's "
                "per-architecture default may adapt fewer, so this is an upper bound."
            )
        return list(layers), ""
    hit = _targeted(layers, targets)
    if not hit:
        return None, f"no linear layer matches target_modules {[_label(t) for t in targets]}"
    return hit, ""


def _optimizer_bytes(setup: TrainingSetup, param_bytes: int) -> tuple[int | None, str]:
    """Bytes of optimizer state per trainable parameter, or ``None`` when not modelled."""
    if setup.optimizer is None:
        return 2 * param_bytes, "AdamW"
    if setup.optimizer not in _OPTIMIZER_STATE_BYTES:
        return None, _label(setup.optimizer)
    per = _OPTIMIZER_STATE_BYTES[setup.optimizer]
    return (2 * param_bytes if per is None else per), setup.optimizer


def _four_bit_bytes(quant: int) -> int:
    """bitsandbytes NF4 storage for ``quant`` weights, constants included, in whole bytes."""
    blocks = -(-quant // _NF4_BLOCK)
    if QLoRAConfig().bnb_4bit_use_double_quant:
        constants = blocks + 4 * -(-blocks // _NF4_SECOND_BLOCK)
    else:
        constants = 4 * blocks
    return -(-quant // 2) + constants


def _adapter_bytes(setup: TrainingSetup, method: str) -> int:
    """Bytes per LoRA weight: float32 (peft's own), bf16 where the trainer casts QLoRA's."""
    if setup.adapter == "qlora" and method in _BF16_QLORA_ADAPTER_METHODS:
        return 2
    return 4


def _kbit_upcast(setup: TrainingSetup, method: str) -> bool:
    """ORPO prepares a QLoRA model with peft's kbit preparation, which upcasts to float32."""
    return method == "orpo" and setup.adapter == "qlora"


def _model_state(
    shape: ModelShape,
    setup: TrainingSetup,
    method: str,
    parts: _Parts,
    gated: bool,
    adapted: tuple[list[LinearLayer] | None, str],
) -> None:
    """Weights, reference weights, adapter, gradients and optimizer states."""
    seq_cls = method == "seq_cls"
    params = shape.parameters
    if params is not None and seq_cls and shape.output_head_parameters:
        params = max(params - shape.output_head_parameters, 0)
        parts.assumptions.append(
            f"A classifier does not load the {shape.output_head_parameters:,}-parameter "
            "output head."
        )
    load_dtype: LoadDtype | None = "float32" if seq_cls else shape.load_dtype
    if shape.quantized is not None:
        blocked = f"the checkpoint is quantized ({shape.quantized}); training is not estimated"
    elif params is None:
        blocked = "the model's parameter count is unknown"
    elif load_dtype is None:
        blocked = "the dtype the model loads in is unknown"
    else:
        blocked = ""
    if blocked or params is None or load_dtype is None:
        for name in ("weights", "gradients", "optimizer"):
            parts.add(name, None, blocked)
        return
    width = _LOAD_DTYPE_BYTES[load_dtype]

    if setup.adapter == "qlora":
        layers = _block_linear(shape, gated)
        if layers is None:
            parts.add("weights", None, "the linear layers QLoRA quantizes are unknown")
        else:
            quant = min(sum(x.in_features * x.out_features * x.count for x in layers), params)
            rest_width = width
            rest_dtype: str = load_dtype
            if _kbit_upcast(setup, method) and setup.precision != "bf16":
                rest_width, rest_dtype = 4, "float32 (upcast by ORPO's kbit preparation)"
            parts.add(
                "weights",
                _four_bit_bytes(quant) + (params - quant) * rest_width + shape.buffer_bytes,
                f"{quant:,} linear-layer parameters at 4 bits with their quantization "
                f"constants, {params - quant:,} more at {rest_dtype}",
            )
    else:
        parts.add(
            "weights",
            params * width + shape.buffer_bytes,
            f"{params:,} parameters x {width} bytes ({load_dtype})",
        )

    trainable: int | None
    if setup.adapter == "none":
        trainable, trainable_bytes, label = params, width, "parameter"
    else:
        layers_adapted, reason = adapted
        trainable_bytes, label = _adapter_bytes(setup, method), "LoRA parameter"
        if layers_adapted is None:
            trainable = None
            for name in ("adapter", "gradients", "optimizer"):
                parts.add(name, None, reason)
        else:
            trainable = sum(
                setup.lora_r * (x.in_features + x.out_features) * x.count for x in layers_adapted
            )
            kind = "float32" if trainable_bytes == 4 else "bf16, as the trainer casts QLoRA's"
            parts.add(
                "adapter",
                trainable * trainable_bytes,
                f"{trainable:,} LoRA parameters (rank {setup.lora_r}) in {kind}",
            )
    if trainable is not None:
        parts.add(
            "gradients",
            trainable * trainable_bytes,
            f"one {trainable_bytes}-byte gradient per {label}",
        )
        per, name = _optimizer_bytes(setup, trainable_bytes)
        if per is None:
            parts.add("optimizer", None, f"optimizer {name!r} is not modelled")
        else:
            parts.add(
                "optimizer",
                trainable * per,
                f"{name}: two states per {label}, {per} bytes in all",
            )

    if method in _REFERENCE_METHODS:
        if setup.adapter == "none" and not setup.precompute_ref_log_probs:
            parts.add(
                "reference_weights",
                params * width + shape.buffer_bytes,
                "a second, frozen copy of the model scores the reference",
            )
        elif setup.precompute_ref_log_probs:
            parts.add("reference_weights", 0, "the reference is scored up front, before training")
        else:
            parts.add("reference_weights", 0, "the reference pass disables the adapter")


def _block_dims(shape: ModelShape) -> tuple[int, int, int, int, int, int] | str:
    """``(hidden, layers, intermediate, heads, kv heads, head dim)``, or why they are unknown."""
    if shape.mixture_of_experts:
        return "mixture-of-experts blocks are not modelled"
    if shape.model_type not in _SDPA_BLOCK_TYPES:
        kind = repr(shape.model_type) if shape.model_type else "an unnamed model_type"
        return f"{kind} is not an architecture whose blocks the formula describes"
    h, layers, i = shape.hidden_size, shape.num_layers, shape.intermediate_size
    heads, kv, dim = shape.attention_heads, shape.kv_heads, shape.head_dim
    if h and layers and i and heads and kv and dim:
        return h, layers, i, heads, kv, dim
    named = (
        ("hidden_size", h),
        ("num_hidden_layers", layers),
        ("intermediate_size", i),
        ("num_attention_heads", heads),
        ("num_key_value_heads", kv),
        ("head_dim", dim),
    )
    return "the config does not give " + ", ".join(k for k, v in named if v is None)


def _activations(
    shape: ModelShape,
    setup: TrainingSetup,
    method: str,
    parts: _Parts,
    gated: bool,
    adapted: tuple[list[LinearLayer] | None, str],
    act_bytes: int,
    tokens: int,
    rows: str,
) -> None:
    dims = _block_dims(shape)
    if setup.activation_offloading:
        parts.add("activations", None, "activation offloading to the CPU is not modelled")
        return
    if isinstance(dims, str):
        parts.add("activations", None, dims)
        return
    h, layers, i, heads, kv, dim = dims
    upcast = _kbit_upcast(setup, method)
    resid_bytes = 4 if upcast else act_bytes
    projections = 2 * heads * dim + 2 * kv * dim + (4 if gated else 2) * i
    # Residual and normalised values; under ORPO's kbit preparation the float32 norms make them
    # float32, and autocast keeps its own 16-bit copy of the two that feed projections.
    block = 4 * h * resid_bytes + projections * act_bytes
    if upcast and act_bytes == 2:
        block += 2 * h * 2
        parts.assumptions.append(
            "ORPO's kbit preparation keeps the norms in float32, so the residual stream is "
            "float32 under bf16 autocast."
        )
    if shape.model_type in _DROPOUT_BLOCK_TYPES:
        block += 2 * h
        parts.assumptions.append(
            f"A {shape.model_type} block's two hidden dropout masks are counted (one byte per "
            "value); a trainer that turns dropout off holds less."
        )
    adapter_note = ""
    adapter_total = 0
    if setup.adapter != "none":
        layers_adapted = adapted[0]
        if layers_adapted is None:
            parts.add("activations", None, "the adapted layers are unknown")
            return
        # peft casts each adapted module's input to the adapter's dtype, applies its own dropout
        # and feeds lora_A, which saves its input; dropout adds a one-byte mask. A float32 adapter
        # under 16-bit autocast keeps its own 16-bit copy; a bf16 adapter on bf16 inputs needs
        # none, and neither does a float32 adapter on float32 inputs.
        own_copy = act_bytes == 2 and _adapter_bytes(setup, method) == 4
        without_dropout = act_bytes if own_copy else 0
        per_in = act_bytes + 1 if setup.lora_dropout > 0 else without_dropout
        adapter_total = sum(x.in_features * x.count for x in layers_adapted) * per_in
        adapter_note = f"; the adapter path {per_in} bytes per adapted input feature"
    if setup.gradient_checkpointing:
        per_token = layers * h * resid_bytes + block + adapter_total // layers
        how = f"checkpointing keeps {layers} block inputs of {h:,} and recomputes one block"
    else:
        per_token = layers * block + adapter_total
        how = f"{layers} blocks of {block:,} bytes"
    parts.add("activations", tokens * per_token, f"{rows}; {how} per token{adapter_note}")


def _logits(
    shape: ModelShape,
    setup: TrainingSetup,
    method: str,
    parts: _Parts,
    act_bytes: int,
    tokens: int,
    rows: str,
) -> None:
    if method == "seq_cls":
        parts.add("logits", 0, "a classifier's logits are a few labels per sequence")
        return
    vocab = shape.vocab_size
    if vocab is None:
        parts.add("logits", None, "the config does not give vocab_size")
        return
    wide = 0 if act_bytes == 2 else 1
    if method == "sft":
        if setup.use_liger_kernel:
            parts.add("logits", None, "the Liger kernel's fused loss is not modelled")
            return
        per = _FULL_CE_BYTES[wide]
        if setup.loss_type in (None, "nll", "dft"):
            parts.add(
                "logits",
                tokens * vocab * per,
                f"about {per} bytes per logit at the start of backward ({rows} x {vocab:,}): "
                "the logits, the float32 copy and log-softmax the cross-entropy keeps, and its "
                "gradient",
            )
        elif setup.loss_type == "chunked_nll":
            chunk = min(tokens, _CHUNKED_CE_TOKENS)
            parts.add(
                "logits",
                chunk * vocab * per,
                f"about {per} bytes per logit over one {chunk}-token chunk of the chunked loss",
            )
        else:
            parts.add("logits", None, f"loss_type {_label(setup.loss_type)!r} is not modelled")
        return
    per = _PREFERENCE_BYTES[wide]
    parts.add(
        "logits",
        tokens * vocab * per,
        f"about {per} bytes per logit at the start of backward ({rows} x {vocab:,}): the logits, "
        "a shifted copy, the per-row log-softmax and their gradients",
    )


def _batch_state(
    shape: ModelShape,
    setup: TrainingSetup,
    method: str,
    parts: _Parts,
    gated: bool,
    adapted: tuple[list[LinearLayer] | None, str],
) -> None:
    """Activations and logits over every token of one micro-batch at the maximum length."""
    weight_bytes = (
        4 if method == "seq_cls" else _LOAD_DTYPE_BYTES.get(shape.load_dtype or "bfloat16", 2)
    )
    narrow = setup.precision != "fp32" or weight_bytes != 4 or setup.adapter == "qlora"
    act_bytes = 2 if narrow else 4
    per_row = _SEQUENCES_PER_ROW.get(method)
    if per_row is None:
        parts.add("activations", None, f"not modelled for method {method!r}")
        parts.add("logits", None, f"not modelled for method {method!r}")
        return
    if setup.max_length is None:
        reason = "max_length is None, so sequences are not truncated and their length is unknown"
        parts.add("activations", None, reason)
        parts.add("logits", None, reason)
        return
    tokens = setup.per_device_batch_size * per_row * setup.max_length
    rows = f"{setup.per_device_batch_size} x {per_row} x {setup.max_length:,} tokens"
    if per_row > 1:
        parts.assumptions.append(
            f"{method.upper()} puts {per_row} sequences per batch row through the model."
        )
    parts.assumptions.append(
        f"Every sequence is padded to the maximum length ({setup.max_length:,} tokens), "
        "the worst case."
    )
    _activations(shape, setup, method, parts, gated, adapted, act_bytes, tokens, rows)
    _logits(shape, setup, method, parts, act_bytes, tokens, rows)


def estimate_training_memory(shape: ModelShape, setup: TrainingSetup) -> MemoryEstimate:
    """Estimate a training run's peak memory on one GPU.

    Raises:
        UnsupportedMethodError: The method is not in the registry, or is disabled.
    """
    method = pick_method(setup.method).name
    parts = _Parts(shape.notes)
    gated = shape.gated_mlp if shape.gated_mlp is not None else True
    if shape.gated_mlp is None:
        parts.assumptions.append(
            "The MLP is taken to be gated (three projections), the larger case."
        )
    adapted = _adapted(shape, setup, gated, parts) if setup.adapter != "none" else (None, "")
    _model_state(shape, setup, method, parts, gated, adapted)
    _batch_state(shape, setup, method, parts, gated, adapted)
    parts.add("runtime", _RUNTIME_BYTES, "CUDA context and library workspaces, taken as 1 GiB")
    parts.assumptions.extend(
        [
            "Attention runs through SDPA, which keeps no attention-score matrix.",
            "Gradient accumulation does not raise the peak: one micro-batch is resident at a time.",
            "One GPU holds the whole run; compare against one device's memory.",
            "Allocator fragmentation is not modelled.",
        ]
    )
    return _estimate("training", parts)


def estimate_inference_memory(shape: ModelShape, *, dtype: InferenceDtype) -> MemoryEstimate:
    """The memory a model's weights alone take on one GPU, for an inference run.

    ``dtype`` is the engine's dtype policy, which the caller must state: an explicit dtype the
    engine loads the weights in (a scoring engine's declared ``float32`` / ``bfloat16``),
    ``"checkpoint"`` for the checkpoint's own dtype, or ``"vllm_auto"`` for vLLM's ``auto``, which
    serves a float32 checkpoint at 16 bits. A quantized checkpoint is held at its stored size. The
    KV cache, activations and the runtime are not counted: a serving engine sizes its KV cache
    from whatever memory the weights leave.
    """
    parts = _Parts(shape.notes)
    load = shape.load_dtype if dtype in ("checkpoint", "vllm_auto") else dtype
    if shape.quantized is not None:
        if shape.stored_bytes is None:
            parts.add("weights", None, "the quantized checkpoint's stored size is unknown")
        else:
            parts.add(
                "weights",
                shape.stored_bytes,
                f"the checkpoint's stored bytes ({shape.quantized})",
            )
    elif shape.parameters is None:
        parts.add("weights", None, "the model's parameter count is unknown")
    elif load is None:
        parts.add("weights", None, "the dtype the model loads in is unknown")
    else:
        width = _LOAD_DTYPE_BYTES[load]
        why = f"({load})"
        if dtype == "vllm_auto" and load == "float32":
            width, why = 2, "(a float32 checkpoint, which vLLM's auto dtype serves at 16 bits)"
        parts.add(
            "weights",
            shape.parameters * width + shape.buffer_bytes,
            f"{shape.parameters:,} parameters x {width} bytes {why}",
        )
    parts.assumptions.extend(
        [
            "Only the weights are counted; the KV cache and activations take what is left.",
            "One GPU holds the whole model; compare against one device's memory.",
        ]
    )
    return _estimate("inference", parts)


def _estimate(kind: Literal["training", "inference"], parts: _Parts) -> MemoryEstimate:
    values = [c.bytes for c in parts.components]
    total = None if any(v is None for v in values) else sum(v or 0 for v in values)
    held = [
        c.bytes for c in parts.components if c.name in ("weights", "reference_weights", "adapter")
    ]
    weights = None if not held or any(v is None for v in held) else sum(v or 0 for v in held)
    if total is not None and total > MAX_COUNT:
        total = None
        parts.unknown.append(f"total: past the bound of {MAX_COUNT:,} bytes")
    return MemoryEstimate(
        kind=kind,
        total_bytes=total,
        weights_bytes=weights,
        components=tuple(parts.components),
        assumptions=tuple(dict.fromkeys(parts.assumptions)),
        unknown=tuple(dict.fromkeys(parts.unknown)),
    )
