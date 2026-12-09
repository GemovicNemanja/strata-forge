"""The memory estimate of a fine-tuning spec, read through the config the trainer receives."""

from __future__ import annotations

from typing import Any

import pytest

from strata_forge.pipelines import SPEC_VERSION
from strata_forge.pipelines import finetune_runner as fr
from strata_forge.pipelines._common import RunError
from strata_forge.training.memory import ModelShape, model_shape

_SHA = "a" * 40
_CONFIG: dict[str, Any] = {
    "model_type": "llama",
    "hidden_size": 8,
    "num_hidden_layers": 2,
    "intermediate_size": 16,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 4,
    "vocab_size": 10,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
}


def _model() -> ModelShape:
    return model_shape(_CONFIG, parameter_counts={"BF16": 2000})


def _spec(**overrides: Any) -> fr.FinetuneSpec:
    base: dict[str, Any] = {
        "engine_version": SPEC_VERSION,
        "method": "sft",
        "model_id": "org/model",
        "dataset_id": "org/ds",
        "split": "train",
        "dataset_format": "prompt_completion",
        "column_mapping": {"prompt": "question", "completion": "answer"},
    }
    return fr.FinetuneSpec.model_validate({**base, **overrides})


def _bytes(spec: fr.FinetuneSpec) -> dict[str, int | None]:
    return {c.name: c.bytes for c in fr.estimate_spec_memory(spec, _model()).components}


def test_the_sft_defaults_are_the_trainers() -> None:
    # SFTConfig's defaults: batch 1, 2,048 tokens, bf16, gradient checkpointing; LoRA rank 16 at
    # 0.05 dropout. Per token: 2 block inputs of 8 at 2 bytes, one 240-byte block, and one block's
    # adapter path (64 adapted input features at 3 bytes).
    values = _bytes(_spec())
    assert values["activations"] == 2048 * (2 * 8 * 2 + 240 + 64 * 3)
    assert values["logits"] == 2048 * 10 * 14
    assert values["adapter"] == 16 * 2 * (16 + 12 + 12 + 16 + 24 + 24 + 24) * 4


def test_hyperparams_and_the_adapter_rank_count() -> None:
    spec = _spec(
        hyperparams={"per_device_batch_size": 2, "max_seq_length": 64},
        lora={"r": 2, "target_modules": ["q_proj", "v_proj"]},
    )
    values = _bytes(spec)
    assert values["activations"] == 2 * 64 * (2 * 8 * 2 + 240 + 16 * 3)
    assert values["adapter"] == 2 * (16 + 12) * 2 * 4


def test_a_dpo_full_fine_tune_holds_a_reference_copy() -> None:
    spec = _spec(
        method="dpo",
        dataset_format="preference",
        column_mapping={"prompt": "p", "chosen": "c", "rejected": "r"},
        adapter="none",
        hyperparams={"max_length": 32},
    )
    values = _bytes(spec)
    assert values["reference_weights"] == values["weights"] == 4000
    assert values["activations"] == 2 * 32 * (2 * 8 * 2 + 240)


def test_a_classifier_spec() -> None:
    spec = _spec(
        method="seq_cls",
        dataset_format="nli_pair",
        column_mapping={"premises": "p", "hypothesis": "h", "label": "y"},
        adapter="none",
        model_revision=_SHA,
        dataset_commit_sha=_SHA,
        hyperparams={"labels": ["a", "b"], "per_device_batch_size": 4, "max_length": 16},
    )
    values = _bytes(spec)
    assert values["weights"] == (2000 - 80) * 4
    assert values["logits"] == 0
    assert values["activations"] == 4 * 16 * 2 * 120 * 2


def test_the_spec_lora_dropout_reaches_the_estimate() -> None:
    with_dropout = _bytes(_spec(lora={"dropout": 0.1}))["activations"]
    without = _bytes(_spec(lora={"dropout": 0.0}))["activations"]
    assert with_dropout is not None
    assert without is not None
    assert with_dropout - without == 2048 * 64


def test_an_untruncated_spec_has_no_activation_estimate() -> None:
    spec = _spec(hyperparams={"extra_trainer_args": {"max_length": None}})
    estimate = fr.estimate_spec_memory(spec, _model())
    assert estimate.total_bytes is None
    assert any(reason.startswith("activations: max_length is None") for reason in estimate.unknown)


def test_a_spec_check_spec_refuses_has_no_estimate() -> None:
    with pytest.raises(RunError, match="invalid hyperparams"):
        fr.estimate_spec_memory(_spec(hyperparams={"not_a_knob": 1}), _model())
