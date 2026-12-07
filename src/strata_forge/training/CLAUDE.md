# Agent rules — strata_forge.training

`strata_forge.training` ships fine-tuning primitives: SFT, preference
tuning (DPO / ORPO / KTO / GRPO), sequence classification (``seq_cls``),
and PEFT (LoRA / QLoRA), plus
the supporting chat-template formatting and sequence-packing
helpers. The module wraps TRL / peft / transformers with typed
Pydantic configs and runner classes that defer all heavy imports
until ``train()`` is called.

## Purpose

- :class:`SFTConfig` + :class:`SFTRunner` + :class:`SFTRunResult`
  — TRL ``SFTTrainer`` wrapper.
- :class:`DPOConfig` / :class:`ORPOConfig` / :class:`KTOConfig` /
  :class:`GRPOConfig` + :class:`PreferenceRunner` +
  :class:`PreferenceRunResult` — preference-tuning dispatcher
  over TRL's family of preference trainers.
- :class:`SeqClsConfig` + :class:`SeqClsRunner` + :class:`SeqClsResult`
  — the classifier on ``transformers.Trainer`` (``seq_cls.py``), its
  objective (``classifier_loss.py``) and its heads, load guard and
  decoder LM-head initialisation (``classifier_heads.py``). The checks
  before step 0 (overflow, load guard, decoder step-0, memory
  preflight) are part of the method; gradient accumulation stays
  refused because the loss's means are over the declared batch. A new
  architecture is an explicit table entry plus a tiny synthetic test,
  never a key-name heuristic.
- :class:`LoRAConfig` / :class:`QLoRAConfig` — adapter configs
  with sensible Forge defaults; both expose ``to_peft_config``,
  QLoRA additionally exposes ``to_bnb_config``.
- :func:`apply_chat_template` / :func:`conversation_to_dicts` /
  :func:`conversation_to_text` — bridge Forge :class:`AnyMessage`
  conversations into the formats HF tokenizers and TRL want.
- :func:`pack_sequences` + :class:`PackedSequence` — greedy
  first-fit sequence packing for SFT throughput.
- :data:`METHODS` / :class:`MethodSpec` / :func:`pick_method` /
  :func:`enabled_methods` / :func:`check_format` — the method
  REGISTRY, and :data:`FORMATS` / :func:`validate_mapping` /
  :func:`build_training_rows` / :func:`sft_text_field` — the
  dataset-shape declaration. Together they let a caller holding a
  JSON job spec (an orchestrator, a CLI, a launch form) drive
  training without writing Python.
- :func:`model_shape` / :class:`ModelShape` / :class:`TrainingSetup` /
  :func:`estimate_training_memory` / :func:`estimate_inference_memory`
  (``memory.py``) — a run's peak GPU memory from the model's metadata
  (config plus safetensors header or Hub parameter counts, never
  weights), each component with its arithmetic, the assumptions
  listed, and an unknown input reported as unknown rather than
  guessed. Pure: no heavy import, no network, no device.

## Boundaries

- **Owns:** ``sft.py``, ``preference.py``, ``seq_cls.py``,
  ``classifier_loss.py``, ``classifier_heads.py``, ``peft.py``,
  ``chat_template.py``, ``packing.py``, ``methods.py``,
  ``dataset_format.py``, ``memory.py``.
- **Imports from inside ``forge``:** :mod:`strata_forge.llm.messages`
  for the conversation shapes consumed by
  :mod:`strata_forge.training.chat_template`, and
  :mod:`strata_forge.core.errors` for the ``ForgeError`` base of
  :class:`MissingBitsAndBytesError`. Nothing else.
- **Does NOT import** :mod:`strata_forge.tracing`, :mod:`strata_forge.agents`,
  :mod:`strata_forge.evals`, :mod:`strata_forge.rag`, :mod:`strata_forge.datasets`,
  :mod:`strata_forge.compute`. Trainer scripts that ride on
  :mod:`strata_forge.compute` live in ``examples/`` or in
  user-controlled scripts; the dependency arrow stays unbroken.
- **External deps:** Pydantic in the core install. ``torch``,
  ``transformers``, ``trl``, ``peft``, ``datasets``,
  ``accelerate``, ``bitsandbytes`` live behind the ``[finetuning]``
  extra and are lazy-imported inside the runner methods that touch
  them. ``bitsandbytes`` is never imported here at all: transformers
  imports it when it quantises, and :func:`require_bitsandbytes`
  only looks it up.

## Public API

The module's ``__init__.py`` re-exports:

- Configs: :class:`SFTConfig`, :class:`DPOConfig`,
  :class:`ORPOConfig`, :class:`KTOConfig`, :class:`GRPOConfig`,
  :class:`LoRAConfig`, :class:`QLoRAConfig`.
- QLoRA precondition: :func:`require_bitsandbytes`,
  :class:`MissingBitsAndBytesError`.
- Runners: :class:`SFTRunner`, :class:`PreferenceRunner`,
  :class:`SeqClsRunner` (with :class:`SeqClsConfig`,
  :class:`SeqClsResult`, :class:`PreflightError`, :class:`Step0Error`).
- Result types: :class:`SFTRunResult`,
  :class:`PreferenceRunResult`.
- Type alias: :data:`AnyPreferenceConfig`.
- Memory estimate: :func:`model_shape`, :class:`ModelShape`, :class:`LinearLayer`,
  :class:`TrainingSetup`, :func:`estimate_training_memory`,
  :func:`estimate_inference_memory`, :class:`MemoryEstimate`,
  :class:`MemoryComponent`, :class:`MemoryFit`.
- Helpers: :func:`apply_chat_template`,
  :func:`conversation_to_dicts`, :func:`conversation_to_text`,
  :func:`pack_sequences`, :class:`PackedSequence`.

Errors raised from this module are :class:`ValueError` for
input validation or :class:`ImportError` when the
``[finetuning]`` extra is missing. A missing ``bitsandbytes`` for
QLoRA, or one below the extra's floor (read from its metadata, never
imported), is :class:`MissingBitsAndBytesError` (a ``ForgeError``
and an ``ImportError``), raised before anything is downloaded: every QLoRA
entry point (``to_bnb_config``, the fine-tune runner's spec check,
the ``train`` CLI) calls :func:`require_bitsandbytes` first.

## Internal patterns

- **Configs are declarative data.** Pydantic ``frozen=True``,
  ``extra="forbid"``, ``Field(default=..., ...)`` everywhere.
  Each config has a ``to_trl_kwargs()`` (or ``to_peft_config()``)
  method that renders the typed shape into the kwargs TRL / peft
  expects. ``extra_trainer_args`` is the verbatim passthrough
  escape hatch for a Python caller. The fine-tuning VM runner
  refuses, from a run spec, the keys that load, push or report
  under other terms than the run's
  (``pipelines.finetune_runner._SPEC_REFUSED_TRAINER_ARGS``); add a
  TRL knob of that kind there when an upgrade introduces one.
- **Runners are thin orchestration.** No work in the constructor.
  ``_load_modules()`` lazy-imports the heavy stack; ``train()``
  builds the trainer, runs it, saves, and returns a Pydantic
  result. Callers can supply ``model=`` / ``tokenizer=`` /
  ``ref_model=`` to skip the default ``from_pretrained`` calls.
- **Every Hub load states its terms.** A ``from_pretrained`` call
  goes through ``loading.model_load_kwargs(token)`` /
  ``loading.tokenizer_load_kwargs(token)``: ``trust_remote_code=False``
  always, ``use_safetensors=True`` on models, and the caller's
  ``token``. The token is a keyword argument of ``build_trainer`` /
  ``train`` and is never a config field: a config's fields reach
  ``to_trl_kwargs`` and TRL pickles those into ``training_args.bin``.
  When a runner loads the DPO / KTO policy without an adapter it also
  loads the reference model itself, on the same terms; never leave
  that load to TRL, which re-downloads by name with none of them.
- **A load is complete or refused.** A load that reads a checkpoint
  into a model class passes ``output_loading_info=True`` and hands the
  report to ``loading.check_loading_info``, which refuses missing,
  shape-mismatched or errored weights and ignored head tensors, and
  returns the other ignored checkpoint keys for the caller to record.
- **PEFT is opt-in.** Runners accept ``peft_config=None``;
  when set, the adapter config flows into TRL's
  ``peft_config=`` and (for QLoRA) the BitsAndBytes config flows
  into ``from_pretrained`` via ``quantization_config``.
- **Method-specific dispatch on the preference side.**
  :class:`PreferenceRunner` reads ``config.method`` and selects
  the right TRL ``XxxTrainer`` / ``XxxConfig`` pair. ``ref_model``
  is forwarded only when the method needs it; ``reward_funcs``
  is required for GRPO and rejected otherwise.
- **One table, not a branch per caller.** ``methods.py`` is the
  single source for what a method NAME resolves to. A method that
  is not in it does not exist, and a method in it that cannot be
  driven from a spec carries a ``disabled_reason`` rather than
  going missing — GRPO is the one such entry, because its reward
  is a callable and a spec carries no code.
- **Dataset shapes are declared, then validated, then
  projected.** ``dataset_format.py`` never guesses. A caller says
  which format it has and maps columns onto that format's roles;
  :func:`validate_mapping` refuses a bad declaration against the
  split's real columns BEFORE any model is downloaded, and
  :func:`build_training_rows` drops every column outside the
  roles (a stray column changes what TRL infers).

## Test expectations

- Unit tests under ``tests/unit/training/``, one file per source
  module. ``transformers`` / ``trl`` / ``peft`` / ``torch`` /
  ``datasets`` are faked via ``sys.modules`` injection — no
  real ML imports in unit tests.
- Coverage target: ≥ 90 % line.
- Live integration tests (``@pytest.mark.live``) that exercise
  TRL against a tiny model can land in Phase 9.

## Gotchas

- **Heavy imports stay inside ``train``.** A top-level
  ``import transformers`` would break the "import ``strata_forge.training``
  without the extra" invariant. Always import inside the runner
  method that needs the dep.
- **Don't manually validate ``ref_model``-vs-PEFT.** TRL has
  branched semantics here (it'll synthesize a ref by disabling
  the adapter); :class:`PreferenceRunner` just forwards whatever
  the caller passes.
- **Pydantic ``Field`` uses keyword ``default=``** rather than
  positional defaults, so pyright recognises the field as
  optional.
- **Chat-template formatting is text-only.** Non-text content
  parts (images) collapse to ``[non-text: ClassName]``
  placeholders. Vision-instruction training needs its own path —
  out of scope here.

## When to update this file

- Changing what a method loads, keeps or puts through the model per
  batch row (a second model, a new dtype, a new sequence layout):
  ``memory.py``'s tables (``_SEQUENCES_PER_ROW``,
  ``_REFERENCE_METHODS``, the per-method logits bytes) follow in the
  same change, and a new method needs a row there or its activations
  read as unknown. Upgrading TRL, transformers or peft past their
  locked minors means re-reading how they keep logits, cast adapter
  inputs and resolve ``bf16`` against ``memory.py``'s model.

- Adding a new preference method. This means a ``methods.py``
  entry too — a method the registry does not list cannot be
  named by an orchestrator, a CLI or a form, so it is only
  half-added.
- Adding a dataset shape to ``dataset_format.py``, or changing
  which formats a method accepts.
- Adding a new top-level public class/function to
  ``__init__.py``.
- Changing the lazy-import boundary.
- Adding a new heavy dep to the ``[finetuning]`` extra.
- Adding a vision-aware training path (it would need its own
  module, not a chat-template extension).
