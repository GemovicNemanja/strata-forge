"""Fine-tuning: SFT, preference tuning (DPO/ORPO/KTO/GRPO), sequence classification, and PEFT.

The public surface is:

- :class:`SFTConfig` / :class:`SFTRunner` / :class:`SFTRunResult`
- :class:`DPOConfig` / :class:`ORPOConfig` / :class:`KTOConfig` /
  :class:`GRPOConfig` / :class:`PreferenceRunner` /
  :class:`PreferenceRunResult`
- :class:`LoRAConfig` / :class:`QLoRAConfig`, and
  :func:`require_bitsandbytes` / :class:`MissingBitsAndBytesError`
  -- the up-front check that a QLoRA run can quantise its model.
- :func:`apply_chat_template` / :func:`conversation_to_dicts` /
  :func:`conversation_to_text`
- :func:`pack_sequences` / :class:`PackedSequence`
- :data:`METHODS` / :class:`MethodSpec` / :func:`pick_method` /
  :func:`enabled_methods` / :func:`check_format` /
  :class:`UnsupportedMethodError` — the method registry, for
  callers that drive training from a declaration rather than
  from Python.
- :data:`FORMATS` / :class:`FormatSpec` / :func:`pick_format` /
  :func:`validate_mapping` / :func:`build_training_rows` /
  :func:`sft_text_field` / :class:`DatasetFormatError` — the
  dataset-shape declaration those callers map columns with.
- :func:`model_shape` / :class:`ModelShape` / :class:`LinearLayer` / :class:`TrainingSetup` /
  :func:`estimate_training_memory` / :func:`estimate_inference_memory` /
  :class:`MemoryEstimate` / :class:`MemoryComponent` / :class:`MemoryFit`
  -- a run's peak GPU memory, estimated from the model's metadata
  with its breakdown and assumptions, before anything is downloaded.

Heavy ML dependencies (``torch``, ``transformers``, ``trl``,
``peft``, ``datasets``, ``bitsandbytes``) ride behind the ``[finetuning]`` extra
and are lazy-imported inside the runners' ``train`` methods, so
``import strata_forge.training`` works without them.
"""

from strata_forge.training.chat_template import (
    apply_chat_template,
    conversation_to_dicts,
    conversation_to_text,
)
from strata_forge.training.dataset_format import (
    FORMATS,
    DatasetFormat,
    DatasetFormatError,
    FormatSpec,
    build_training_rows,
    pick_format,
    sft_text_field,
    validate_mapping,
)
from strata_forge.training.loading import HubToken, model_load_kwargs, tokenizer_load_kwargs
from strata_forge.training.memory import (
    LinearLayer,
    MemoryComponent,
    MemoryEstimate,
    MemoryFit,
    ModelShape,
    TrainingSetup,
    estimate_inference_memory,
    estimate_training_memory,
    model_shape,
)
from strata_forge.training.methods import (
    METHODS,
    MethodName,
    MethodSpec,
    UnsupportedMethodError,
    check_format,
    enabled_methods,
    pick_method,
)
from strata_forge.training.packing import PackedSequence, pack_sequences
from strata_forge.training.peft import (
    LoRAConfig,
    MissingBitsAndBytesError,
    QLoRAConfig,
    require_bitsandbytes,
)
from strata_forge.training.preference import (
    AnyPreferenceConfig,
    DPOConfig,
    GRPOConfig,
    KTOConfig,
    ORPOConfig,
    PreferenceRunner,
    PreferenceRunResult,
)
from strata_forge.training.progress import (
    JsonlProgressWriter,
    ProgressEvent,
    trainer_callback,
)
from strata_forge.training.seq_cls import (
    PreflightError,
    SeqClsConfig,
    SeqClsResult,
    SeqClsRunner,
    Step0Error,
)
from strata_forge.training.sft import SFTConfig, SFTRunner, SFTRunResult

__all__ = [
    "FORMATS",
    "METHODS",
    "AnyPreferenceConfig",
    "DPOConfig",
    "DatasetFormat",
    "DatasetFormatError",
    "FormatSpec",
    "GRPOConfig",
    "HubToken",
    "JsonlProgressWriter",
    "KTOConfig",
    "LinearLayer",
    "LoRAConfig",
    "MemoryComponent",
    "MemoryEstimate",
    "MemoryFit",
    "MethodName",
    "MethodSpec",
    "MissingBitsAndBytesError",
    "ModelShape",
    "ORPOConfig",
    "PackedSequence",
    "PreferenceRunResult",
    "PreferenceRunner",
    "PreflightError",
    "ProgressEvent",
    "QLoRAConfig",
    "SFTConfig",
    "SFTRunResult",
    "SFTRunner",
    "SeqClsConfig",
    "SeqClsResult",
    "SeqClsRunner",
    "Step0Error",
    "TrainingSetup",
    "UnsupportedMethodError",
    "apply_chat_template",
    "build_training_rows",
    "check_format",
    "conversation_to_dicts",
    "conversation_to_text",
    "enabled_methods",
    "estimate_inference_memory",
    "estimate_training_memory",
    "model_load_kwargs",
    "model_shape",
    "pack_sequences",
    "pick_format",
    "pick_method",
    "require_bitsandbytes",
    "sft_text_field",
    "tokenizer_load_kwargs",
    "trainer_callback",
    "validate_mapping",
]
