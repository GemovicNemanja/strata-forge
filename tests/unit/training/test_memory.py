"""The GPU memory estimate: metadata reduction, per-component arithmetic, unknowns and the fit."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

from strata_forge.training import LinearLayer, preference
from strata_forge.training.memory import (
    _REFERENCE_METHODS,  # pyright: ignore[reportPrivateUsage] - held equal to the runner's set
    MAX_COUNT,
    MAX_DIM,
    MAX_LAYERS,
    MAX_TARGET_MODULES,
    MemoryEstimate,
    ModelShape,
    TrainingSetup,
    estimate_inference_memory,
    estimate_training_memory,
    model_shape,
)
from strata_forge.training.methods import UnsupportedMethodError
from strata_forge.training.preference import DPOConfig
from strata_forge.training.seq_cls import SeqClsConfig
from strata_forge.training.sft import SFTConfig

_FIXTURES = json.loads(
    (Path(__file__).parent / "fixtures" / "memory_models.json").read_text(encoding="utf-8")
)["models"]
_GIB = 1 << 30

# A model small enough to work every component out by hand: 2 blocks, hidden 8, MLP 16, 2 query
# heads and 1 key/value head of width 4, a 10-entry vocabulary, an untied head, 2,000 bf16
# parameters. Per layer the q/k/v/o/gate/up/down projections are 8->8, 8->4, 8->4, 8->8, 8->16,
# 8->16 and 16->8.
_TINY_CONFIG: dict[str, Any] = {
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
    "hidden_act": "silu",
}

# Hand-worked values for the tiny model at 16-bit activations.
# A block saves 4h residual/norm values plus 2q + 2kv + 4i projection values, 2 bytes each:
# (32 + 16 + 8 + 64) x 2 = 240 bytes per token.
_BLOCK = 240
# Every linear layer adapted: input features per layer 8+8+8+8+8+8+16 = 64, over 2 layers 128; at
# 0.05 dropout each saves a 2-byte autocast copy and a 1-byte mask: 384 bytes per token.
_ADAPTER_PATH = 128 * 3
_LORA = 2 * 2 * (16 + 12 + 12 + 16 + 24 + 24 + 24)  # rank 2, 2 blocks: 512 parameters
# 1,152 linear-layer weights at 4 bits (576 bytes) with 18 one-byte block scales and one float32
# second-level scale, then the other 848 parameters at bfloat16.
_QLORA_WEIGHTS = 576 + 18 + 4 + 848 * 2


def _tiny(**config: Any) -> ModelShape:
    return model_shape({**_TINY_CONFIG, **config}, parameter_counts={"BF16": 2000})


def _setup(**overrides: Any) -> TrainingSetup:
    base: dict[str, Any] = {
        "method": "sft",
        "adapter": "lora",
        "lora_r": 2,
        "per_device_batch_size": 3,
        "max_length": 5,
        "gradient_checkpointing": False,
    }
    return TrainingSetup.model_validate({**base, **overrides})


def _bytes(estimate: MemoryEstimate) -> dict[str, int | None]:
    return {c.name: c.bytes for c in estimate.components}


def _fixture(repo: str) -> ModelShape:
    entry = _FIXTURES[repo]
    if "header" in entry:
        return model_shape(entry["config"], header=entry["header"])
    return model_shape(entry["config"], parameter_counts=entry["parameter_counts"])


class TestModelShape:
    """What the estimate reads from a config and a header or parameter counts."""

    @pytest.mark.parametrize(
        ("repo", "parameters", "load_dtype", "head", "gated", "linear", "quantized"),
        [
            # The header stores the tied head beside the embedding; it is held once, so the
            # parameters are the Hub total less one 151,936 x 1,024 copy.
            ("Qwen/Qwen3-0.6B", 751_632_384 - 155_582_464, "bfloat16", 0, True, 196, None),
            ("openai-community/gpt2", 137_022_720, "float32", 0, False, 48, None),
            ("FacebookAI/roberta-base", 124_697_433, "float32", 0, False, 72, None),
            ("meta-llama/Llama-2-7b-hf", 6_738_415_616, "float16", 131_072_000, None, None, None),
            (
                "TheBloke/Llama-2-7B-Chat-GPTQ",
                314_365_952,
                "float16",
                131_072_000,
                None,
                None,
                "quantization_config (gptq)",
            ),
        ],
    )
    def test_reads_the_fixture(
        self,
        repo: str,
        parameters: int,
        load_dtype: str,
        head: int,
        gated: bool | None,
        linear: int | None,
        quantized: str | None,
    ) -> None:
        shape = _fixture(repo)
        assert shape.parameters == parameters
        assert shape.load_dtype == load_dtype
        assert shape.output_head_parameters == head
        assert shape.gated_mlp is gated
        layers = shape.linear_layers
        assert (None if layers is None else sum(x.count for x in layers)) == linear
        assert shape.quantized == quantized

    def test_linear_layers_are_held_once_per_kind(self) -> None:
        layers = _fixture("Qwen/Qwen3-0.6B").linear_layers
        assert layers is not None
        assert len(layers) == 7
        assert (
            LinearLayer(
                module="model.layers.*.self_attn.q_proj",
                in_features=1024,
                out_features=2048,
                count=28,
            )
            in layers
        )

    def test_the_qwen_header_and_its_config_agree_on_the_dimensions(self) -> None:
        shape = _fixture("Qwen/Qwen3-0.6B")
        assert (shape.hidden_size, shape.num_layers, shape.intermediate_size) == (1024, 28, 3072)
        assert (shape.attention_heads, shape.kv_heads, shape.head_dim) == (16, 8, 128)
        assert shape.notes == (
            "The checkpoint stores its tied output head twice; it is held once.",
        )

    def test_gpt2_derives_its_mlp_width_and_heads(self) -> None:
        shape = _fixture("openai-community/gpt2")
        assert (shape.hidden_size, shape.num_layers, shape.intermediate_size) == (768, 12, 3072)
        assert (shape.attention_heads, shape.kv_heads, shape.head_dim) == (12, 12, 64)

    def test_packed_integer_weights_mark_a_checkpoint_quantized(self) -> None:
        entry = _FIXTURES["TheBloke/Llama-2-7B-Chat-GPTQ"]
        config = {k: v for k, v in entry["config"].items() if k != "quantization_config"}
        shape = model_shape(config, parameter_counts=entry["parameter_counts"])
        assert shape.quantized == "integer tensors hold packed weights"

    def test_an_eight_bit_float_dtype_marks_a_checkpoint_quantized(self) -> None:
        shape = model_shape(_TINY_CONFIG, parameter_counts={"F8_E4M3": 1000, "BF16": 10})
        assert shape.quantized == "weights stored as F8_E4M3"
        assert shape.stored_bytes == 1020

    def test_sub_byte_dtypes_are_counted_in_whole_bytes(self) -> None:
        shape = model_shape(_TINY_CONFIG, parameter_counts={"F6_E2M3": 3, "F4": 3})
        assert shape.stored_bytes == 4  # 18 + 12 bits, rounded up

    def test_an_unknown_dtype_leaves_the_parameters_unknown(self) -> None:
        shape = model_shape(_TINY_CONFIG, parameter_counts={"BF16": 10, "Q3_K": 5})
        assert shape.parameters is None
        assert "Unknown tensor dtypes in the checkpoint: Q3_K." in shape.notes

    def test_repo_supplied_names_are_made_safe_to_show(self) -> None:
        counts: dict[str, object] = {
            "BF16": 1,
            "<script>" + "x" * 100: 1,
            "Q4\n": 1,
            "A": 1,
            "B": 1,
        }
        shape = model_shape(_TINY_CONFIG, parameter_counts=counts)
        assert shape.notes == ("Unknown tensor dtypes in the checkpoint: A, B, Q4.",)
        config = {**_TINY_CONFIG, "quantization_config": {"quant_method": "gptq <b>" + "y" * 40}}
        quantized = model_shape(config, parameter_counts={"BF16": 1}).quantized
        assert quantized == "quantization_config (gptqb" + "y" * 27 + ")"
        typed = model_shape({**_TINY_CONFIG, "model_type": "lla<i>ma"}).model_type
        assert typed == "llaima"

    def test_a_malformed_header_names_its_tensor_safely(self) -> None:
        with pytest.raises(ValueError, match=r"entry 'scriptalert1script' has an invalid shape"):
            model_shape(
                _TINY_CONFIG,
                header={"<script>alert(1)</script>": {"dtype": "BF16", "shape": [-1]}},
            )

    def test_a_multimodal_config_reads_its_text_config(self) -> None:
        config = {"model_type": "llava", "text_config": dict(_TINY_CONFIG)}
        shape = model_shape(config, parameter_counts={"BF16": 2000})
        assert (shape.hidden_size, shape.num_layers, shape.load_dtype) == (8, 2, "bfloat16")

    def test_mixture_of_experts_is_recognised(self) -> None:
        assert _tiny(num_local_experts=8).mixture_of_experts
        assert not _tiny(num_experts=1).mixture_of_experts

    def test_without_a_dtype_the_majority_float_dtype_loads(self) -> None:
        config = {k: v for k, v in _TINY_CONFIG.items() if k != "torch_dtype"}
        shape = model_shape(config, parameter_counts={"F32": 10, "F16": 90, "I64": 4})
        assert shape.load_dtype == "float16"
        assert shape.buffer_bytes == 32

    @staticmethod
    def _both_heads(rows: int = 10, cols: int = 8) -> dict[str, object]:
        return {
            "model.embed_tokens.weight": {"dtype": "BF16", "shape": [rows, cols]},
            "lm_head.weight": {"dtype": "BF16", "shape": [rows, cols]},
        }

    def test_an_absent_tie_on_llama_is_untied_so_both_tensors_count(self) -> None:
        config = {k: v for k, v in _TINY_CONFIG.items() if k != "tie_word_embeddings"}
        shape = model_shape(config, header=self._both_heads(128_256, 4096))
        assert shape.parameters == 2 * 128_256 * 4096
        assert shape.output_head_parameters == 128_256 * 4096
        assert "tie_word_embeddings is absent; llama's default (untied) is taken." in shape.notes
        counted = model_shape(config, parameter_counts={"BF16": 160})
        assert counted.output_head_parameters == 80

    def test_an_absent_tie_on_gemma_is_tied_so_the_head_is_held_once(self) -> None:
        config = {k: v for k, v in _TINY_CONFIG.items() if k != "tie_word_embeddings"}
        config["model_type"] = "gemma"
        shape = model_shape(config, header=self._both_heads())
        assert shape.parameters == 80
        assert shape.output_head_parameters == 0
        assert "tie_word_embeddings is absent; gemma's default (tied) is taken." in shape.notes
        assert model_shape(config, parameter_counts={"BF16": 80}).output_head_parameters == 0

    def test_an_absent_tie_on_an_unknown_type_counts_both_tensors(self) -> None:
        config = {k: v for k, v in _TINY_CONFIG.items() if k != "tie_word_embeddings"}
        config["model_type"] = "made_up"
        shape = model_shape(config, header=self._both_heads())
        assert shape.parameters == 160
        assert shape.output_head_parameters == 80
        counted = model_shape(config, parameter_counts={"BF16": 160})
        assert counted.output_head_parameters is None
        assert any("no known default" in note for note in shape.notes)

    @pytest.mark.parametrize(
        ("model_type", "tied"),
        [
            ("llama", False),
            ("qwen3", False),
            ("mistral", False),
            ("starcoder2", True),
            ("gpt2", True),
        ],
    )
    def test_the_tie_defaults(self, model_type: str, tied: bool) -> None:
        config = {k: v for k, v in _TINY_CONFIG.items() if k != "tie_word_embeddings"}
        config["model_type"] = model_type
        shape = model_shape(config, header=self._both_heads())
        assert shape.parameters == (80 if tied else 160)

    @pytest.mark.parametrize(
        "header",
        [
            {"w": {"dtype": "BF16"}},
            {"w": {"dtype": "BF16", "shape": [2, -1]}},
            {"w": {"dtype": "BF16", "shape": [True]}},
            {"w": "not an entry"},
        ],
    )
    def test_a_malformed_header_is_refused(self, header: dict[str, object]) -> None:
        with pytest.raises(ValueError, match="safetensors header entry 'w'"):
            model_shape(_TINY_CONFIG, header=header)

    @pytest.mark.parametrize("count", [-1, True, 1.5, "7"])
    def test_a_malformed_count_is_refused(self, count: object) -> None:
        with pytest.raises(ValueError, match="parameter count"):
            model_shape(_TINY_CONFIG, parameter_counts={"BF16": count})

    def test_both_sources_are_refused(self) -> None:
        with pytest.raises(ValueError, match="not both"):
            model_shape(_TINY_CONFIG, header={}, parameter_counts={})

    def test_metadata_header_key_is_skipped(self) -> None:
        header = {"__metadata__": {"format": "pt"}, "w.weight": {"dtype": "F32", "shape": [3]}}
        assert model_shape(_TINY_CONFIG, header=header).parameters == 3


class TestBounds:
    """Untrusted metadata cannot make the estimate slow, overflow or confidently huge."""

    @pytest.mark.parametrize("adapter", ["lora", "qlora", "none"])
    def test_a_claimed_layer_count_past_the_bound_is_unknown_and_fast(self, adapter: str) -> None:
        start = time.perf_counter()
        shape = _tiny(num_hidden_layers=10**7)
        estimate = estimate_training_memory(shape, _setup(adapter=adapter))
        assert time.perf_counter() - start < 1.0
        assert shape.num_layers is None
        assert "num_hidden_layers is past the bound of 4,096, so it is unknown." in shape.notes
        assert estimate.total_bytes is None

    def test_the_layer_bound_is_inclusive(self) -> None:
        assert _tiny(num_hidden_layers=MAX_LAYERS).num_layers == MAX_LAYERS
        assert _tiny(num_hidden_layers=MAX_LAYERS + 1).num_layers is None

    def test_a_model_at_the_layer_bound_builds_no_per_layer_objects(self) -> None:
        shape = model_shape(
            {**_TINY_CONFIG, "num_hidden_layers": MAX_LAYERS},
            parameter_counts={"BF16": 10**9},
        )
        start = time.perf_counter()
        estimate = estimate_training_memory(shape, _setup(adapter="qlora"))
        assert time.perf_counter() - start < 1.0
        # SFT casts a QLoRA adapter to bf16: two bytes per LoRA weight.
        assert _bytes(estimate)["adapter"] == 2 * 2 * (16 + 12 + 12 + 16 + 24 + 24 + 24) * 2 * (
            MAX_LAYERS // 2
        )

    @pytest.mark.parametrize("key", ["hidden_size", "intermediate_size", "vocab_size", "head_dim"])
    def test_a_dimension_past_the_bound_is_unknown(self, key: str) -> None:
        shape = _tiny(**{key: 10**300})
        estimate = estimate_training_memory(shape, _setup())
        assert estimate.total_bytes is None
        assert f"{key} is past the bound of {MAX_DIM:,}, so it is unknown." in shape.notes
        assert all(c.bytes is None or c.bytes <= MAX_COUNT for c in estimate.components)

    def test_a_huge_parameter_count_is_unknown_not_an_overflow(self) -> None:
        shape = model_shape(_TINY_CONFIG, parameter_counts={"BF16": 10**400})
        assert shape.parameters is None
        assert "A parameter count is past the bound." in shape.notes
        assert estimate_inference_memory(shape, dtype="checkpoint").total_bytes is None

    def test_a_huge_sub_byte_tensor_is_unknown_not_an_overflow(self) -> None:
        header = {"w.weight": {"dtype": "F4", "shape": [10**200, 10**200]}}
        shape = model_shape(_TINY_CONFIG, header=header)
        assert shape.parameters is None
        assert shape.stored_bytes is None
        assert "A tensor in the header is past the size bound." in shape.notes

    def test_counts_whose_total_passes_the_bound_are_unknown(self) -> None:
        shape = model_shape(_TINY_CONFIG, parameter_counts={"F32": MAX_COUNT, "BF16": MAX_COUNT})
        assert shape.parameters is None
        assert "The checkpoint's size is past the bound." in shape.notes

    def test_a_huge_batch_is_unknown_not_a_huge_total(self) -> None:
        estimate = estimate_training_memory(_tiny(), _setup(per_device_batch_size=10**30))
        values = _bytes(estimate)
        assert values["activations"] is None
        assert values["logits"] is None
        assert estimate.total_bytes is None


class TestTargetBounds:
    """target_modules and the header's kinds of linear layer are bounded, and matching is linear."""

    @staticmethod
    def _kinds(n: int) -> dict[str, object]:
        # Every kind shares the last component "x", the worst case for matching by suffix.
        return {
            f"model.layers.0.block{k}.x.weight": {"dtype": "BF16", "shape": [8, 8]}
            for k in range(n)
        }

    def test_matching_at_the_bounds_is_fast(self) -> None:
        shape = model_shape(_TINY_CONFIG, header=self._kinds(4096))
        assert shape.linear_layers is not None
        assert len(shape.linear_layers) == 4096
        targets = tuple(f"block{k}.x" for k in range(MAX_TARGET_MODULES))
        start = time.perf_counter()
        estimate = estimate_training_memory(shape, _setup(target_modules=targets))
        assert time.perf_counter() - start < 1.0
        assert _bytes(estimate)["adapter"] == MAX_TARGET_MODULES * 2 * (8 + 8) * 4

    def test_a_layer_matched_by_two_targets_counts_once(self) -> None:
        estimate = estimate_training_memory(
            _tiny(), _setup(target_modules=["q_proj", "self_attn.q_proj"])
        )
        assert _bytes(estimate)["adapter"] == 2 * (8 + 8) * 2 * 4

    def test_past_the_kind_bound_the_config_formula_stands_in(self) -> None:
        shape = model_shape(_TINY_CONFIG, header=self._kinds(4097))
        assert shape.linear_layers is None
        assert any("kinds of linear layer, past the bound" in note for note in shape.notes)

    def test_too_many_or_too_long_targets_are_refused(self) -> None:
        with pytest.raises(ValueError, match="at most 64"):
            _setup(target_modules=[f"m{k}" for k in range(MAX_TARGET_MODULES + 1)])
        with pytest.raises(ValueError, match="at most 256"):
            _setup(target_modules=["x" * 257])

    def test_a_run_spec_refuses_them_too(self) -> None:
        from strata_forge.pipelines.finetune_runner import LoraSpec

        with pytest.raises(ValueError, match="at most 64"):
            LoraSpec(target_modules=tuple(f"m{k}" for k in range(MAX_TARGET_MODULES + 1)))
        with pytest.raises(ValueError, match="at most 256"):
            LoraSpec(target_modules=("x" * 257,))
        assert LoraSpec(target_modules=tuple(f"m{k}" for k in range(MAX_TARGET_MODULES)))


class TestTinyModelArithmetic:
    """Every component of the hand-worked model, to the byte."""

    @pytest.mark.parametrize(
        ("overrides", "expected"),
        [
            (
                {},
                {
                    "weights": 4000,
                    "adapter": _LORA * 4,
                    "gradients": _LORA * 4,
                    "optimizer": _LORA * 8,
                    "activations": 15 * (2 * _BLOCK + _ADAPTER_PATH),
                    "logits": 15 * 10 * 14,
                    "runtime": _GIB,
                },
            ),
            (
                {"gradient_checkpointing": True},
                {
                    "weights": 4000,
                    "adapter": 2048,
                    "gradients": 2048,
                    "optimizer": 4096,
                    "activations": 15 * (2 * 8 * 2 + _BLOCK + _ADAPTER_PATH // 2),
                    "logits": 2100,
                    "runtime": _GIB,
                },
            ),
            (
                {"lora_dropout": 0.0},
                {
                    "weights": 4000,
                    "adapter": 2048,
                    "gradients": 2048,
                    "optimizer": 4096,
                    "activations": 15 * (2 * _BLOCK + 128 * 2),
                    "logits": 2100,
                    "runtime": _GIB,
                },
            ),
            (
                {"adapter": "none"},
                {
                    "weights": 4000,
                    "gradients": 4000,
                    "optimizer": 8000,
                    "activations": 15 * 2 * _BLOCK,
                    "logits": 2100,
                    "runtime": _GIB,
                },
            ),
            (
                # SFT casts QLoRA's trainable weights to bf16: the adapter, its gradient and both
                # AdamW states at two bytes each; the adapter path keeps the bf16 dropout output.
                {"adapter": "qlora"},
                {
                    "weights": _QLORA_WEIGHTS,
                    "adapter": 1024,
                    "gradients": 1024,
                    "optimizer": 2048,
                    "activations": 15 * (2 * _BLOCK + _ADAPTER_PATH),
                    "logits": 2100,
                    "runtime": _GIB,
                },
            ),
            (
                # Without dropout a bf16 adapter on bf16 inputs saves nothing of its own.
                {"adapter": "qlora", "lora_dropout": 0.0},
                {
                    "weights": _QLORA_WEIGHTS,
                    "adapter": 1024,
                    "gradients": 1024,
                    "optimizer": 2048,
                    "activations": 15 * 2 * _BLOCK,
                    "logits": 2100,
                    "runtime": _GIB,
                },
            ),
            (
                {"method": "kto", "adapter": "qlora"},
                {
                    "weights": _QLORA_WEIGHTS,
                    "adapter": 1024,
                    "gradients": 1024,
                    "optimizer": 2048,
                    "reference_weights": 0,
                    "activations": 15 * (2 * _BLOCK + _ADAPTER_PATH),
                    "logits": 1800,
                    "runtime": _GIB,
                },
            ),
            (
                {"method": "dpo", "adapter": "none"},
                {
                    "weights": 4000,
                    "gradients": 4000,
                    "optimizer": 8000,
                    "reference_weights": 4000,
                    "activations": 30 * 2 * _BLOCK,
                    "logits": 30 * 10 * 12,
                    "runtime": _GIB,
                },
            ),
            (
                {"method": "dpo", "adapter": "none", "precompute_ref_log_probs": True},
                {
                    "weights": 4000,
                    "gradients": 4000,
                    "optimizer": 8000,
                    "reference_weights": 0,
                    "activations": 14400,
                    "logits": 3600,
                    "runtime": _GIB,
                },
            ),
            (
                # KTO's KL pass runs without gradients first: one sequence per row at the peak.
                {"method": "kto"},
                {
                    "weights": 4000,
                    "adapter": 2048,
                    "gradients": 2048,
                    "optimizer": 4096,
                    "reference_weights": 0,
                    "activations": 15 * (2 * _BLOCK + _ADAPTER_PATH),
                    "logits": 15 * 10 * 12,
                    "runtime": _GIB,
                },
            ),
            (
                {"method": "orpo", "adapter": "none"},
                {
                    "weights": 4000,
                    "gradients": 4000,
                    "optimizer": 8000,
                    "activations": 14400,
                    "logits": 3600,
                    "runtime": _GIB,
                },
            ),
            (
                # ORPO's kbit preparation keeps float32 norms: the 4h residual values at 4 bytes,
                # plus autocast's 16-bit copies of the two normed inputs.
                {"method": "orpo", "adapter": "qlora"},
                {
                    "weights": _QLORA_WEIGHTS,
                    "adapter": 2048,
                    "gradients": 2048,
                    "optimizer": 4096,
                    "activations": 30 * (2 * (128 + 176 + 32) + _ADAPTER_PATH),
                    "logits": 3600,
                    "runtime": _GIB,
                },
            ),
            (
                {"method": "orpo", "adapter": "qlora", "precision": "fp16"},
                {
                    "weights": 598 + 848 * 4,
                    "adapter": 2048,
                    "gradients": 2048,
                    "optimizer": 4096,
                    "activations": 30 * (2 * (128 + 176 + 32) + _ADAPTER_PATH),
                    "logits": 3600,
                    "runtime": _GIB,
                },
            ),
            (
                # float32 weights without the 80-parameter untied head; activations still bf16.
                {"method": "seq_cls", "adapter": "none"},
                {
                    "weights": 1920 * 4,
                    "gradients": 1920 * 4,
                    "optimizer": 1920 * 8,
                    "activations": 7200,
                    "logits": 0,
                    "runtime": _GIB,
                },
            ),
            (
                {"method": "seq_cls", "adapter": "none", "precision": "fp32"},
                {
                    "weights": 7680,
                    "gradients": 7680,
                    "optimizer": 15360,
                    "activations": 15 * 2 * 480,
                    "logits": 0,
                    "runtime": _GIB,
                },
            ),
            (
                {"optimizer": "paged_adamw_8bit", "adapter": "none"},
                {
                    "weights": 4000,
                    "gradients": 4000,
                    "optimizer": 2000 * 2,
                    "activations": 7200,
                    "logits": 2100,
                    "runtime": _GIB,
                },
            ),
            (
                {"target_modules": ["q_proj", "v_proj"]},
                {
                    "weights": 4000,
                    "adapter": 2 * (16 + 12) * 2 * 4,
                    "gradients": 448,
                    "optimizer": 896,
                    "activations": 15 * (2 * _BLOCK + 32 * 3),
                    "logits": 2100,
                    "runtime": _GIB,
                },
            ),
            (
                {"loss_type": "chunked_nll"},
                {
                    "weights": 4000,
                    "adapter": 2048,
                    "gradients": 2048,
                    "optimizer": 4096,
                    "activations": 12960,
                    "logits": 15 * 10 * 14,
                    "runtime": _GIB,
                },
            ),
        ],
    )
    def test_components(self, overrides: dict[str, Any], expected: dict[str, int]) -> None:
        estimate = estimate_training_memory(_tiny(), _setup(**overrides))
        assert _bytes(estimate) == expected
        assert estimate.total_bytes == sum(expected.values())
        assert estimate.unknown == ()
        held = ("weights", "reference_weights", "adapter")
        assert estimate.weights_bytes == sum(v for k, v in expected.items() if k in held)

    def test_the_chunked_loss_holds_one_chunk_of_logits(self) -> None:
        setup = _setup(loss_type="chunked_nll", per_device_batch_size=100, max_length=100)
        assert _bytes(estimate_training_memory(_tiny(), setup))["logits"] == 256 * 10 * 14

    def test_float32_logits(self) -> None:
        shape = _tiny(torch_dtype="float32")
        values = _bytes(estimate_training_memory(shape, _setup(adapter="none", precision="fp32")))
        assert values["logits"] == 15 * 10 * 16
        dpo = _setup(method="dpo", adapter="none", precision="fp32")
        assert _bytes(estimate_training_memory(shape, dpo))["logits"] == 30 * 10 * 16

    def test_activations_and_logits_scale_with_the_batch(self) -> None:
        one = _bytes(estimate_training_memory(_tiny(), _setup(per_device_batch_size=1)))
        four = _bytes(estimate_training_memory(_tiny(), _setup(per_device_batch_size=4)))
        for name in ("activations", "logits"):
            assert four[name] == 4 * (one[name] or 0)
        for name in ("weights", "adapter", "gradients", "optimizer", "runtime"):
            assert four[name] == one[name]

    def test_dropout_blocks_keep_their_masks(self) -> None:
        setup = _setup(adapter="none")
        plain = _bytes(estimate_training_memory(_tiny(), setup))["activations"]
        masked = estimate_training_memory(_tiny(model_type="gpt2"), setup)
        assert _bytes(masked)["activations"] == (plain or 0) + 15 * 2 * (2 * 8)
        assert any("dropout masks are counted" in a for a in masked.assumptions)

    def test_an_ungated_mlp_saves_half_the_mlp_values(self) -> None:
        header = {
            "layers.0.mlp.up.weight": {"dtype": "BF16", "shape": [16, 8]},
            "layers.0.mlp.down.weight": {"dtype": "BF16", "shape": [8, 16]},
        }
        shape = model_shape(_TINY_CONFIG, header=header)
        assert shape.gated_mlp is False
        acts = _bytes(estimate_training_memory(shape, _setup(adapter="none")))["activations"]
        assert acts == 15 * 2 * (_BLOCK - 2 * 16 * 2)

    def test_every_estimate_states_its_assumptions(self) -> None:
        estimate = estimate_training_memory(_tiny(), _setup(method="dpo"))
        assert "DPO puts 2 sequences per batch row through the model." in estimate.assumptions
        assert any("padded to the maximum length (5 tokens)" in a for a in estimate.assumptions)
        assert any("taken to be gated" in a for a in estimate.assumptions)
        assert any("upper bound" in a for a in estimate.assumptions)
        assert all(c.basis for c in estimate.components)

    def test_the_logits_basis_says_it_is_approximate(self) -> None:
        for method in ("sft", "dpo"):
            estimate = estimate_training_memory(_tiny(), _setup(method=method))
            logits = next(c for c in estimate.components if c.name == "logits")
            assert logits.basis.startswith("about ")


class TestPublishedReferences:
    """Figures the estimate must reproduce from real metadata."""

    @pytest.mark.parametrize(
        ("repo", "rank", "targets", "parameters"),
        [
            # peft's own report for Llama-2-7B: a rank-8 q/v adapter is 4,194,304 parameters, and a
            # rank-16 adapter on every linear layer is 39,976,960.
            ("meta-llama/Llama-2-7b-hf", 8, ("q_proj", "v_proj"), 4_194_304),
            ("meta-llama/Llama-2-7b-hf", 16, None, 39_976_960),
            ("meta-llama/Llama-2-7b-hf", 16, ("all-linear",), 39_976_960),
            ("Qwen/Qwen3-0.6B", 16, None, 10_092_544),
            ("Qwen/Qwen3-0.6B", 8, ("self_attn.q_proj", "self_attn.v_proj"), 1_146_880),
        ],
    )
    def test_lora_parameters(
        self, repo: str, rank: int, targets: tuple[str, ...] | None, parameters: int
    ) -> None:
        setup = _setup(lora_r=rank, target_modules=targets)
        adapter = _bytes(estimate_training_memory(_fixture(repo), setup))["adapter"]
        assert adapter == parameters * 4

    def test_the_header_and_the_config_formula_agree(self) -> None:
        entry = _FIXTURES["Qwen/Qwen3-0.6B"]
        from_counts = model_shape(entry["config"], parameter_counts={"BF16": 596_049_920})
        setup = _setup(adapter="qlora", lora_r=16)
        by_header = _bytes(estimate_training_memory(_fixture("Qwen/Qwen3-0.6B"), setup))
        by_formula = _bytes(estimate_training_memory(from_counts, setup))
        for name in ("adapter", "weights", "activations"):
            assert by_header[name] == by_formula[name]

    def test_llama_2_7b_weights(self) -> None:
        shape = _fixture("meta-llama/Llama-2-7b-hf")
        assert estimate_inference_memory(shape, dtype="checkpoint").total_bytes == (
            6_738_415_616 * 2
        )
        full = _bytes(estimate_training_memory(shape, _setup(adapter="none")))
        assert full["weights"] == full["gradients"] == 6_738_415_616 * 2
        assert full["optimizer"] == 6_738_415_616 * 4

    def test_a_classifier_drops_the_untied_head(self) -> None:
        shape = _fixture("meta-llama/Llama-2-7b-hf")
        weights = _bytes(estimate_training_memory(shape, _setup(method="seq_cls", adapter="none")))
        assert weights["weights"] == (6_738_415_616 - 32_000 * 4096) * 4

    def test_the_gptq_checkpoint_loads_at_its_stored_size(self) -> None:
        estimate = estimate_inference_memory(
            _fixture("TheBloke/Llama-2-7B-Chat-GPTQ"), dtype="vllm_auto"
        )
        assert estimate.total_bytes == 2048 * 4 + 816_963_584 * 4 + 314_363_904 * 2
        assert estimate.components[0].basis == "the checkpoint's stored bytes " + (
            "(quantization_config (gptq))"
        )

    def test_roberta_is_an_sdpa_encoder(self) -> None:
        setup = _setup(method="seq_cls", adapter="none", max_length=8)
        estimate = estimate_training_memory(_fixture("FacebookAI/roberta-base"), setup)
        assert _bytes(estimate)["activations"] is not None


class TestUnknowns:
    """An input the estimate cannot know is reported, never guessed."""

    def test_missing_dimensions_leave_activations_unknown(self) -> None:
        config = {k: v for k, v in _TINY_CONFIG.items() if k not in ("intermediate_size",)}
        shape = model_shape(config, parameter_counts={"BF16": 2000})
        estimate = estimate_training_memory(shape, _setup(adapter="none"))
        assert _bytes(estimate)["activations"] is None
        assert estimate.total_bytes is None
        assert estimate.weights_bytes == 4000
        assert "activations: the config does not give intermediate_size" in estimate.unknown

    @pytest.mark.parametrize(
        ("model_type", "shown"),
        [
            ("deberta-v2", "'deberta-v2'"),
            ("mamba", "'mamba'"),
            ("jamba", "'jamba'"),
            (None, "an unnamed model_type"),
        ],
    )
    def test_blocks_the_formula_does_not_describe_are_unknown(
        self, model_type: str | None, shown: str
    ) -> None:
        shape = _tiny(model_type=model_type)
        estimate = estimate_training_memory(shape, _setup())
        assert _bytes(estimate)["activations"] is None
        reason = f"activations: {shown} is not an architecture whose blocks the formula describes"
        assert reason in estimate.unknown

    def test_a_trainer_that_does_not_truncate_has_no_length(self) -> None:
        estimate = estimate_training_memory(_tiny(), _setup(max_length=None))
        values = _bytes(estimate)
        assert values["activations"] is None
        assert values["logits"] is None
        assert estimate.weights_bytes == 4000 + 2048

    @pytest.mark.parametrize(
        ("overrides", "reason"),
        [
            ({"use_liger_kernel": True}, "logits: the Liger kernel's fused loss is not modelled"),
            ({"loss_type": "made_up"}, "logits: loss_type 'made_up' is not modelled"),
            (
                {"activation_offloading": True},
                "activations: activation offloading to the CPU is not modelled",
            ),
        ],
    )
    def test_unmodelled_loss_and_offloading(self, overrides: dict[str, Any], reason: str) -> None:
        estimate = estimate_training_memory(_tiny(), _setup(**overrides))
        assert reason in estimate.unknown
        assert estimate.total_bytes is None

    def test_a_quantized_checkpoint_has_no_training_estimate(self) -> None:
        estimate = estimate_training_memory(
            _fixture("TheBloke/Llama-2-7B-Chat-GPTQ"), _setup(adapter="qlora")
        )
        values = _bytes(estimate)
        assert values["weights"] is None
        assert values["gradients"] is None
        assert estimate.total_bytes is None
        assert estimate.weights_bytes is None
        assert any("quantized" in reason for reason in estimate.unknown)

    def test_mixture_of_experts_activations_are_unknown(self) -> None:
        estimate = estimate_training_memory(_tiny(num_local_experts=8), _setup())
        assert _bytes(estimate)["activations"] is None
        assert "activations: mixture-of-experts blocks are not modelled" in estimate.unknown

    def test_an_unmodelled_optimizer_is_unknown(self) -> None:
        estimate = estimate_training_memory(_tiny(), _setup(optimizer="adafactor"))
        assert _bytes(estimate)["optimizer"] is None
        assert "optimizer: optimizer 'adafactor' is not modelled" in estimate.unknown

    def test_target_modules_matching_nothing_are_unknown(self) -> None:
        estimate = estimate_training_memory(_tiny(), _setup(target_modules=["c_attn"]))
        values = _bytes(estimate)
        assert values["adapter"] is values["gradients"] is values["optimizer"] is None
        assert "adapter: no linear layer matches target_modules ['c_attn']" in estimate.unknown

    def test_unknown_parameters(self) -> None:
        shape = model_shape(_TINY_CONFIG)
        training = estimate_training_memory(shape, _setup())
        assert training.total_bytes is None
        assert training.weights_bytes is None
        inference = estimate_inference_memory(shape, dtype="checkpoint")
        assert inference.total_bytes is None
        assert inference.unknown == ("weights: the model's parameter count is unknown",)

    def test_an_unknown_load_dtype(self) -> None:
        shape = model_shape(
            {k: v for k, v in _TINY_CONFIG.items() if k != "torch_dtype"},
            parameter_counts={"F64": 10},
        )
        assert shape.load_dtype is None
        assert estimate_inference_memory(shape, dtype="checkpoint").total_bytes is None
        assert estimate_inference_memory(shape, dtype="bfloat16").total_bytes == 20

    def test_a_disabled_method_is_refused(self) -> None:
        with pytest.raises(UnsupportedMethodError):
            estimate_training_memory(_tiny(), _setup(method="grpo"))


class TestInferenceDtypePolicy:
    """The engine's dtype policy decides the weights' width."""

    @pytest.mark.parametrize(
        ("dtype", "expected"),
        [
            ("checkpoint", 4 * 137_022_720),
            ("vllm_auto", 2 * 137_022_720),
            ("bfloat16", 2 * 137_022_720),
            ("float32", 4 * 137_022_720),
        ],
    )
    def test_a_float32_checkpoint(self, dtype: Any, expected: int) -> None:
        shape = _fixture("openai-community/gpt2")
        assert estimate_inference_memory(shape, dtype=dtype).total_bytes == expected

    def test_vllm_auto_keeps_a_16_bit_checkpoint(self) -> None:
        shape = _fixture("meta-llama/Llama-2-7b-hf")
        estimate = estimate_inference_memory(shape, dtype="vllm_auto")
        assert estimate.total_bytes == 6_738_415_616 * 2

    def test_vllm_auto_does_not_block_a_float32_checkpoint_that_fits_at_16_bits(self) -> None:
        shape = model_shape(
            _TINY_CONFIG | {"torch_dtype": "float32"}, parameter_counts={"F32": 10**10}
        )
        assert estimate_inference_memory(shape, dtype="checkpoint").fit(30 * 10**9).verdict == (
            "weights_exceed_gpu"
        )
        assert estimate_inference_memory(shape, dtype="vllm_auto").fit(30 * 10**9).verdict == "fits"


class TestFit:
    """The estimate held against one device's memory."""

    @pytest.mark.parametrize(
        ("total", "weights", "gpu", "verdict"),
        [
            (46, 17, 80, "fits"),
            (80, 17, 80, "fits"),
            (86, 17, 80, "may_not_fit"),
            (None, 17, 80, "unknown"),
            (None, 66, 24, "weights_exceed_gpu"),
            (70, 66, 24, "weights_exceed_gpu"),
            (46, 17, None, "unknown"),
            (46, 17, 0, "unknown"),
        ],
    )
    def test_verdicts(
        self, total: int | None, weights: int | None, gpu: int | None, verdict: str
    ) -> None:
        estimate = MemoryEstimate(
            kind="training",
            total_bytes=total,
            weights_bytes=weights,
            components=(),
            assumptions=(),
            unknown=(),
        )
        fit = estimate.fit(gpu)
        assert fit.verdict == verdict
        assert (fit.estimate_bytes, fit.weights_bytes) == (total, weights)

    def test_inference_weights_against_a_small_device(self) -> None:
        estimate = estimate_inference_memory(
            _fixture("meta-llama/Llama-2-7b-hf"), dtype="vllm_auto"
        )
        assert estimate.fit(24 * 10**9).verdict == "fits"
        assert estimate.fit(12 * 10**9).verdict == "weights_exceed_gpu"


class TestSetupFromConfig:
    """Settings read from a method's own config, as the trainer receives them."""

    def test_sft_defaults(self) -> None:
        setup = TrainingSetup.from_config(
            SFTConfig(model_id="m", output_dir="/o"), method="sft", adapter="lora"
        )
        assert (setup.per_device_batch_size, setup.max_length) == (1, 2048)
        assert (setup.precision, setup.gradient_checkpointing) == ("bf16", True)
        assert setup.optimizer is None
        assert setup.loss_type is None
        assert setup.lora_dropout == 0.05

    def test_fp32_renders_no_bf16_key_so_trl_trains_in_bf16(self) -> None:
        config = SFTConfig(model_id="m", output_dir="/o", precision="fp32")
        setup = TrainingSetup.from_config(config, method="sft", adapter="none")
        assert setup.precision == "bf16"

    def test_extra_trainer_args_win(self) -> None:
        config = SFTConfig(
            model_id="m",
            output_dir="/o",
            per_device_batch_size=2,
            extra_trainer_args={
                "per_device_train_batch_size": 16,
                "optim": "paged_adamw_8bit",
                "gradient_checkpointing": False,
                "bf16": False,
                "loss_type": "chunked_nll",
                "use_liger_kernel": True,
                "activation_offloading": True,
            },
        )
        setup = TrainingSetup.from_config(
            config, method="sft", adapter="qlora", lora_r=64, lora_dropout=0.0
        )
        assert setup.per_device_batch_size == 16
        assert setup.optimizer == "paged_adamw_8bit"
        assert not setup.gradient_checkpointing
        assert setup.precision == "fp32"
        assert (setup.lora_r, setup.lora_dropout) == (64, 0.0)
        assert setup.loss_type == "chunked_nll"
        assert setup.use_liger_kernel
        assert setup.activation_offloading

    def test_an_untruncated_max_length_is_unknown(self) -> None:
        config = SFTConfig(model_id="m", output_dir="/o", extra_trainer_args={"max_length": None})
        setup = TrainingSetup.from_config(config, method="sft", adapter="lora")
        assert setup.max_length is None

    def test_fsdp_activation_checkpointing_counts_as_checkpointing(self) -> None:
        config = SFTConfig(
            model_id="m",
            output_dir="/o",
            gradient_checkpointing=False,
            extra_trainer_args={"fsdp_config": {"activation_checkpointing": True}},
        )
        setup = TrainingSetup.from_config(config, method="sft", adapter="lora")
        assert setup.gradient_checkpointing

    def test_dpo_reads_its_max_length_and_precompute(self) -> None:
        config = DPOConfig(
            model_id="m",
            output_dir="/o",
            max_length=1024,
            precision="fp16",
            extra_trainer_args={"precompute_ref_log_probs": True},
        )
        setup = TrainingSetup.from_config(config, method="dpo", adapter="none")
        assert (setup.max_length, setup.precision) == (1024, "fp16")
        assert setup.precompute_ref_log_probs

    def test_seq_cls_reads_its_fields(self) -> None:
        config = SeqClsConfig(
            model_id="m",
            output_dir="/o",
            labels=("a", "b"),
            per_device_batch_size=8,
            max_length=512,
            precision="fp32",
            gradient_checkpointing=True,
        )
        setup = TrainingSetup.from_config(config, method="seq_cls", adapter="none")
        assert (setup.per_device_batch_size, setup.max_length) == (8, 512)
        assert (setup.precision, setup.gradient_checkpointing) == ("fp32", True)


def test_reference_methods_match_the_preference_runner() -> None:
    assert _REFERENCE_METHODS == preference._REFERENCE_METHODS  # pyright: ignore[reportPrivateUsage]
