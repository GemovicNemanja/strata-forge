"""Estimate a run's peak GPU memory from a model's metadata, before anything is downloaded.

The inputs are what a control plane can read without the weights: the model's ``config.json`` and
either its safetensors header (tensor name to dtype and shape) or the Hub's per-dtype parameter
counts. :func:`model_shape` reduces them to a :class:`ModelShape`; :func:`estimate_training_memory`
and :func:`estimate_inference_memory` turn a shape plus the run's settings into a
:class:`MemoryEstimate`.

An estimate is an explained figure, never a measurement. Every component carries the arithmetic it
came from, the estimate lists the assumptions it rests on, and an input the estimate cannot know
(a missing config key, a quantized checkpoint, a mixture-of-experts block, an optimizer it does not
model) makes that component, and so the total, ``None`` with the reason in
:attr:`MemoryEstimate.unknown`. A guess is never substituted for an unknown.

The training model, per component:

- **weights**: the floating-point parameters at the dtype the runner loads them in (the
  checkpoint's own for the TRL methods, float32 for ``seq_cls``); under QLoRA every linear layer
  inside the blocks at 4 bits plus its quantization constants, the rest at the load dtype.
- **adapter / gradients / optimizer**: LoRA weights, their gradients and two AdamW states in float32
  (peft keeps adapter weights in float32); a full fine-tune keeps gradients and both AdamW states in
  the parameters' dtype.
- **reference_weights**: a second frozen copy of the model for DPO / KTO without an adapter (with
  an adapter the reference pass disables it, and ``precompute_ref_log_probs`` keeps none).
- **activations**: per token and block, the tensors a decoder or encoder block saves for its
  backward pass under SDPA attention (no attention-score matrix); with gradient checkpointing, one
  input per block plus one block recomputed.
- **logits**: the output head's logits over the vocabulary, the float32 copy the loss reads and its
  gradient (a classifier's logits are a few labels per sequence and round to nothing).
- **runtime**: the CUDA context and library workspaces.

Pure: no network, no ``torch``, no device.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from strata_forge.training.methods import pick_method
from strata_forge.training.peft import QLoRAConfig

if TYPE_CHECKING:
    from collections.abc import Iterable

__all__ = [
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

_LOAD_DTYPE_BYTES: dict[LoadDtype, int] = {"float32": 4, "float16": 2, "bfloat16": 2}
_SAFETENSORS_FLOAT: dict[str, LoadDtype | None] = {
    "F64": None,
    "F32": "float32",
    "F16": "float16",
    "BF16": "bfloat16",
}
_FLOAT_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2}
_INTEGER_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "U16": 2,
    "I16": 2,
    "U32": 4,
    "I32": 4,
    "U64": 8,
    "I64": 8,
}
#: Sub-byte and 8-bit float formats: a checkpoint storing weights in one is a quantized checkpoint.
_QUANTIZED_FLOAT_BYTES = {
    "F8_E4M3": 1.0,
    "F8_E5M2": 1.0,
    "F8_E8M0": 1.0,
    "F6_E2M3": 0.75,
    "F6_E3M2": 0.75,
    "F4": 0.5,
}
#: Above this share of the stored bytes, integer tensors are packed weights rather than buffers.
_PACKED_INTEGER_SHARE = 0.01

#: Methods that score a second, frozen copy of the model. Held equal to the preference runner's own
#: set by a test.
_REFERENCE_METHODS = frozenset({"dpo", "kto"})
#: Sequences one batch row puts through the model. DPO and ORPO concatenate the chosen and rejected
#: completions; KTO scores each completion beside a mismatched pair for its KL term, counted as a
#: second sequence (the larger reading).
_SEQUENCES_PER_ROW = {"sft": 1, "dpo": 2, "orpo": 2, "kto": 2, "seq_cls": 1}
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
#: bitsandbytes 4-bit quantizes in blocks of 64 weights.
_NF4_BLOCK = 64
#: The CUDA context, cuBLAS / cuDNN workspaces and kernels a training process holds.
_RUNTIME_BYTES = 1 << 30
_MIXTURE_KEYS = ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts")
_HEAD_NAMES = ("lm_head.weight", "embed_out.weight")
_NOT_BLOCK_LINEAR = ("embed", "lm_head", "wte", "wpe", "position", "shared")


class LinearLayer(BaseModel):
    """One linear layer's weight inside the blocks, as the safetensors header records it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    module: str
    in_features: int = Field(ge=0)
    out_features: int = Field(ge=0)


class ModelShape(BaseModel):
    """What the estimate knows about a model. ``None`` is an unknown, never a zero."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: Floating-point parameters as the model holds them (a tied output head counted once).
    parameters: int | None = Field(default=None, ge=0)
    #: The dtype the checkpoint loads in when no dtype is forced.
    load_dtype: LoadDtype | None = None
    #: Bytes of non-floating tensors (position ids, masks), held at their stored size.
    buffer_bytes: int = Field(default=0, ge=0)
    #: Every tensor's stored bytes, for a quantized checkpoint's weights.
    stored_bytes: int | None = Field(default=None, ge=0)
    #: Why the checkpoint counts as quantized, or ``None`` when it does not.
    quantized: str | None = None
    #: Parameters of an untied output head, which a classifier does not load (0 when tied).
    output_head_parameters: int | None = Field(default=None, ge=0)
    hidden_size: int | None = Field(default=None, ge=1)
    num_layers: int | None = Field(default=None, ge=1)
    intermediate_size: int | None = Field(default=None, ge=1)
    attention_heads: int | None = Field(default=None, ge=1)
    kv_heads: int | None = Field(default=None, ge=1)
    head_dim: int | None = Field(default=None, ge=1)
    vocab_size: int | None = Field(default=None, ge=1)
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
    #: peft's ``target_modules``; ``None`` is peft's per-architecture default.
    target_modules: tuple[str, ...] | None = None
    per_device_batch_size: int = Field(ge=1)
    max_length: int = Field(ge=1)
    precision: Precision = "bf16"
    gradient_checkpointing: bool
    precompute_ref_log_probs: bool = False
    #: The trainer's ``optim``; ``None`` is its default AdamW.
    optimizer: str | None = None

    @classmethod
    def from_config(
        cls,
        config: BaseModel,
        *,
        method: str,
        adapter: Adapter,
        lora_r: int = 16,
        target_modules: tuple[str, ...] | None = None,
    ) -> TrainingSetup:
        """Read the settings from a method's own config, as the trainer will receive them.

        A config with ``to_trl_kwargs`` is read through it, so ``extra_trainer_args`` (which win
        there) win here too.
        """
        render = getattr(config, "to_trl_kwargs", None)
        rendered = render() if callable(render) else None
        kwargs: Mapping[str, object] = _mapping(rendered) or {}

        def setting(trl_key: str, field: str) -> object:
            return kwargs[trl_key] if trl_key in kwargs else getattr(config, field, None)

        batch = setting("per_device_train_batch_size", "per_device_batch_size")
        length = kwargs.get("max_length", getattr(config, "max_length", None))
        if length is None:
            length = getattr(config, "max_seq_length", None)
        checkpointing = setting("gradient_checkpointing", "gradient_checkpointing")
        if kwargs:
            precision: object = (
                "bf16" if kwargs.get("bf16") else "fp16" if kwargs.get("fp16") else "fp32"
            )
        else:
            precision = getattr(config, "precision", "bf16")
        optimizer = kwargs.get("optim")
        return cls.model_validate(
            {
                "method": method,
                "adapter": adapter,
                "lora_r": lora_r,
                "target_modules": target_modules,
                "per_device_batch_size": batch,
                "max_length": length,
                "precision": precision,
                "gradient_checkpointing": bool(checkpointing),
                "precompute_ref_log_probs": bool(kwargs.get("precompute_ref_log_probs")),
                "optimizer": optimizer if isinstance(optimizer, str) else None,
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


def _int(value: object) -> int | None:
    """A positive integer from JSON, or ``None`` (``bool`` is not a count)."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def _text_config(config: Mapping[str, object]) -> Mapping[str, object]:
    """The language model's own config: a multimodal config nests it under ``text_config``."""
    nested = _mapping(config.get("text_config"))
    if nested is not None and _first(nested, "hidden_size", "d_model") is not None:
        return nested
    return config


def _mapping(value: object) -> Mapping[str, object] | None:
    """A JSON object, or ``None``."""
    return cast("Mapping[str, object]", value) if isinstance(value, Mapping) else None


def _label(value: object) -> str:
    """A repo-supplied name made safe to show: word characters, dots and dashes, at most 32."""
    if not isinstance(value, str):
        return ""
    return "".join(c for c in value if c.isascii() and (c.isalnum() or c in "_.-"))[:32]


def _first(config: Mapping[str, object], *keys: str) -> int | None:
    for key in keys:
        value = _int(config.get(key))
        if value is not None:
            return value
    return None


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


def _tensors(header: Mapping[str, object]) -> list[tuple[str, str, tuple[int, ...]]]:
    """``(name, dtype, shape)`` for every tensor of a (merged) safetensors header."""
    out: list[tuple[str, str, tuple[int, ...]]] = []
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        fields = _mapping(entry) or {}
        dtype = fields.get("dtype")
        shape = fields.get("shape")
        if not isinstance(dtype, str) or not isinstance(shape, list | tuple):
            msg = f"safetensors header entry {name!r} has no dtype and shape"
            raise ValueError(msg)
        dims: list[int] = []
        for dim in cast("list[object] | tuple[object, ...]", shape):
            if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
                msg = f"safetensors header entry {name!r} has an invalid shape"
                raise ValueError(msg)
            dims.append(dim)
        out.append((name, dtype, tuple(dims)))
    return out


def _is_block_linear(name: str, shape: tuple[int, ...], vocab: int | None) -> bool:
    if len(shape) != 2 or not name.endswith(".weight"):
        return False
    lowered = name.lower()
    if any(word in lowered for word in _NOT_BLOCK_LINEAR):
        return False
    return vocab is None or vocab not in shape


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
    hidden = _first(text, "hidden_size", "n_embd", "d_model")
    heads = _first(text, "num_attention_heads", "n_head")
    vocab = _first(text, "vocab_size") or _first(config, "vocab_size")
    tie = text.get("tie_word_embeddings", config.get("tie_word_embeddings"))
    notes: list[str] = []

    counts: dict[str, float] = {}
    head_parameters: int | None = None
    linear: tuple[LinearLayer, ...] | None = None
    gated: bool | None = None
    if header is not None:
        tensors = _tensors(header)
        embedding_shapes = {
            shape for name, _, shape in tensors if "embed" in name.lower() or ".wte." in name
        }
        head_parameters = 0
        layers: list[LinearLayer] = []
        for name, dtype, shape in tensors:
            numel = math.prod(shape)
            is_head = name.endswith(_HEAD_NAMES)
            if is_head and tie is True and shape in embedding_shapes:
                notes.append("The checkpoint stores its tied output head twice; it is held once.")
                continue
            if is_head and dtype in _FLOAT_BYTES:
                head_parameters += numel
            counts[dtype] = counts.get(dtype, 0) + numel
            if dtype in _FLOAT_BYTES and _is_block_linear(name, shape, vocab):
                layers.append(
                    LinearLayer(
                        module=name.removesuffix(".weight"),
                        in_features=shape[1],
                        out_features=shape[0],
                    )
                )
        linear = tuple(layers)
        gated = any("gate" in layer.module.rsplit(".", 1)[-1] for layer in layers) or any(
            layer.module.endswith((".w1", ".w3")) for layer in layers
        )
    elif parameter_counts is not None:
        for dtype, count in parameter_counts.items():
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                msg = f"parameter count for {dtype!r} is not a non-negative integer"
                raise ValueError(msg)
            counts[dtype] = float(count)
        if tie is False and vocab is not None and hidden is not None:
            head_parameters = vocab * hidden
        elif tie is True:
            head_parameters = 0
            notes.append(
                "Parameter counts cannot show a tied output head stored twice; any such copy is "
                "counted."
            )

    parameters: int | None = None
    stored: int | None = None
    buffers = 0
    quantized = _config_quantized(config)
    if counts:
        parameters = int(sum(n for dtype, n in counts.items() if dtype in _FLOAT_BYTES))
        stored_bytes = 0.0
        unknown_dtypes: list[str] = []
        for dtype, n in counts.items():
            if dtype in _FLOAT_BYTES:
                stored_bytes += n * _FLOAT_BYTES[dtype]
            elif dtype in _INTEGER_BYTES:
                buffers += int(n * _INTEGER_BYTES[dtype])
                stored_bytes += n * _INTEGER_BYTES[dtype]
            elif dtype in _QUANTIZED_FLOAT_BYTES:
                stored_bytes += n * _QUANTIZED_FLOAT_BYTES[dtype]
                quantized = quantized or f"weights stored as {dtype}"
            else:
                unknown_dtypes.append(dtype)
        if unknown_dtypes:
            parameters = None
            named = ", ".join(sorted({_label(d) or "unnamed" for d in unknown_dtypes})[:3])
            notes.append(f"Unknown tensor dtypes in the checkpoint: {named}.")
        else:
            stored = math.ceil(stored_bytes)
            if quantized is None and stored and buffers / stored > _PACKED_INTEGER_SHARE:
                quantized = "integer tensors hold packed weights"

    load_dtype = _config_dtype(config)
    if load_dtype is None:
        floats: dict[LoadDtype, float] = {}
        for stored_dtype, n in counts.items():
            as_loaded = _SAFETENSORS_FLOAT.get(stored_dtype)
            if as_loaded is not None:
                floats[as_loaded] = floats.get(as_loaded, 0) + n
        if floats:
            load_dtype = max(floats, key=lambda d: floats[d])

    if gated is None:
        activation = text.get("hidden_act", text.get("activation_function"))
        gated = True if isinstance(activation, str) and "glu" in activation.lower() else None
    mixture = any(_int(text.get(key)) not in (None, 1) for key in _MIXTURE_KEYS)
    intermediate = _first(text, "intermediate_size", "n_inner", "ffn_dim", "d_ff")
    if intermediate is None and hidden is not None and text.get("model_type") == "gpt2":
        intermediate = 4 * hidden
    kv = _first(text, "num_key_value_heads", "num_kv_heads")
    if kv is None and heads is not None:
        kv = 1 if text.get("multi_query") is True else heads
    head_dim = _first(text, "head_dim")
    if head_dim is None and hidden is not None and heads is not None and hidden % heads == 0:
        head_dim = hidden // heads

    return ModelShape(
        parameters=parameters,
        load_dtype=load_dtype,
        buffer_bytes=buffers,
        stored_bytes=stored,
        quantized=quantized,
        output_head_parameters=head_parameters,
        hidden_size=hidden,
        num_layers=_first(text, "num_hidden_layers", "n_layer", "num_layers"),
        intermediate_size=intermediate,
        attention_heads=heads,
        kv_heads=kv,
        head_dim=head_dim,
        vocab_size=vocab,
        gated_mlp=gated,
        mixture_of_experts=mixture,
        linear_layers=linear,
        notes=tuple(dict.fromkeys(notes)),
    )


# --- estimating -------------------------------------------------------------------------------


def _formula_linear(shape: ModelShape, gated: bool) -> list[LinearLayer] | None:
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
    return [
        LinearLayer(module=f"model.layers.{n}.{name}", in_features=fan_in, out_features=fan_out)
        for n in range(layers)
        for name, fan_in, fan_out in per_layer
    ]


def _targeted(layers: Iterable[LinearLayer], targets: tuple[str, ...]) -> list[LinearLayer]:
    """peft's ``target_modules`` match: a module's full name or a dotted suffix of it."""
    return [
        layer
        for layer in layers
        if any(layer.module == t or layer.module.endswith(f".{t}") for t in targets)
    ]


class _Parts:
    """The components, assumptions and unknowns an estimate collects."""

    def __init__(self, notes: tuple[str, ...]) -> None:
        self.components: list[MemoryComponent] = []
        self.assumptions: list[str] = list(notes)
        self.unknown: list[str] = []

    def add(self, name: ComponentName, value: int | None, basis: str) -> None:
        self.components.append(MemoryComponent(name=name, bytes=value, basis=basis))
        if value is None:
            self.unknown.append(f"{name}: {basis}")


def _block_linear(shape: ModelShape, gated: bool) -> tuple[LinearLayer, ...] | None:
    if shape.linear_layers is not None:
        return shape.linear_layers
    formula = _formula_linear(shape, gated)
    return tuple(formula) if formula is not None else None


def _lora_parameters(
    shape: ModelShape, setup: TrainingSetup, gated: bool, parts: _Parts
) -> tuple[int | None, str]:
    """The adapter's parameter count, or ``None`` with the reason."""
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
        hit = list(layers)
    else:
        hit = _targeted(layers, targets)
        if not hit:
            return None, f"no linear layer matches target_modules {list(targets)}"
    return sum(setup.lora_r * (x.in_features + x.out_features) for x in hit), ""


def _optimizer_bytes(setup: TrainingSetup, param_bytes: int) -> tuple[int | None, str]:
    """Bytes of optimizer state per trainable parameter, or ``None`` when not modelled."""
    if setup.optimizer is None:
        return 2 * param_bytes, "AdamW"
    if setup.optimizer not in _OPTIMIZER_STATE_BYTES:
        return None, setup.optimizer
    per = _OPTIMIZER_STATE_BYTES[setup.optimizer]
    return (2 * param_bytes if per is None else per), setup.optimizer


def _model_state(
    shape: ModelShape, setup: TrainingSetup, method: str, parts: _Parts, gated: bool
) -> None:
    """Weights, reference weights, adapter, gradients and optimizer states."""
    seq_cls = method == "seq_cls"
    params = shape.parameters
    if params is not None and seq_cls and shape.output_head_parameters:
        params -= shape.output_head_parameters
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
            quant = min(sum(x.in_features * x.out_features for x in layers), params)
            constants = (1 + 4 / 256) if QLoRAConfig().bnb_4bit_use_double_quant else 4
            four_bit = math.ceil(quant / 2 + quant * constants / _NF4_BLOCK)
            parts.add(
                "weights",
                four_bit + (params - quant) * width + shape.buffer_bytes,
                f"{quant:,} linear-layer parameters at 4 bits with their quantization "
                f"constants, {params - quant:,} more at {load_dtype}",
            )
    else:
        parts.add(
            "weights",
            params * width + shape.buffer_bytes,
            f"{params:,} parameters x {width} bytes ({load_dtype})",
        )

    if setup.adapter == "none":
        trainable, trainable_bytes, label = params, width, "parameter"
    else:
        lora, reason = _lora_parameters(shape, setup, gated, parts)
        if lora is None:
            for name in ("adapter", "gradients", "optimizer"):
                parts.add(name, None, reason)
            trainable = None
        else:
            parts.add(
                "adapter",
                lora * 4,
                f"{lora:,} LoRA parameters (rank {setup.lora_r}) in float32",
            )
        trainable, trainable_bytes, label = lora, 4, "LoRA parameter"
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
    """``(hidden, layers, intermediate, heads, kv heads, head dim)``, or the missing keys."""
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


def _batch_state(
    shape: ModelShape, setup: TrainingSetup, method: str, parts: _Parts, gated: bool
) -> None:
    """Activations and logits over every token of one micro-batch at the maximum length."""
    seq_cls = method == "seq_cls"
    weight_bytes = 4 if seq_cls else _LOAD_DTYPE_BYTES.get(shape.load_dtype or "bfloat16", 2)
    narrow = setup.precision != "fp32" or weight_bytes != 4 or setup.adapter == "qlora"
    act_bytes = 2 if narrow else 4
    per_row = _SEQUENCES_PER_ROW.get(method)
    if per_row is None:
        parts.add("activations", None, f"not modelled for method {method!r}")
        parts.add("logits", None, f"not modelled for method {method!r}")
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
    dims = _block_dims(shape)
    if shape.mixture_of_experts:
        parts.add("activations", None, "mixture-of-experts blocks are not modelled")
    elif isinstance(dims, str):
        parts.add("activations", None, dims)
    else:
        h, layers, i, heads, kv, dim = dims
        block = 4 * h + 2 * heads * dim + 2 * kv * dim + (4 if gated else 2) * i
        if setup.gradient_checkpointing:
            per_token = layers * h + block
            how = f"checkpointing keeps {layers} block inputs of {h:,} and one block of {block:,}"
        else:
            per_token = layers * block
            how = f"{layers} blocks x {block:,} saved values"
        parts.add(
            "activations",
            tokens * per_token * act_bytes,
            f"{rows}; {how} per token; {act_bytes} bytes each",
        )
    if seq_cls:
        parts.add("logits", 0, "a classifier's logits are a few labels per sequence")
    elif shape.vocab_size is None:
        parts.add("logits", None, "the config does not give vocab_size")
    else:
        per_logit = act_bytes + 8 if act_bytes == 2 else 8
        parts.add(
            "logits",
            tokens * shape.vocab_size * per_logit,
            f"{rows} x {shape.vocab_size:,} vocabulary entries x {per_logit} bytes "
            "(the logits, the float32 copy the loss reads, its gradient)",
        )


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
    _model_state(shape, setup, method, parts, gated)
    _batch_state(shape, setup, method, parts, gated)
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


def estimate_inference_memory(
    shape: ModelShape, *, dtype: LoadDtype | None = None
) -> MemoryEstimate:
    """The memory a model's weights alone take on one GPU, for an inference run.

    ``dtype`` is the dtype the engine loads the weights in; ``None`` is the checkpoint's own. A
    quantized checkpoint is held at its stored size. The KV cache, activations and the runtime are
    not counted: a serving engine sizes its KV cache from whatever memory the weights leave.
    """
    parts = _Parts(shape.notes)
    load = dtype or shape.load_dtype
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
        parts.add(
            "weights",
            shape.parameters * width + shape.buffer_bytes,
            f"{shape.parameters:,} parameters x {width} bytes ({load})",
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
    return MemoryEstimate(
        kind=kind,
        total_bytes=total,
        weights_bytes=weights,
        components=tuple(parts.components),
        assumptions=tuple(dict.fromkeys(parts.assumptions)),
        unknown=tuple(dict.fromkeys(parts.unknown)),
    )
