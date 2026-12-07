"""Generate, then score: one evaluation run that produces the outputs it scores.

Launched on the user's own machine by a control plane (``python -m
strata_forge.pipelines.generate_eval_runner``) with an INERT spec in ``STRATA_RUN_CONFIG``. The
run evaluates up to nine systems (a gold-label evaluation) or four (a graded one) over one pinned
gold split. Each system's outputs come from one of two sources:

- ``generate``: produced in this run by the batch-inference runner's own engine, from the
  system's model at a pinned commit, its prompt (a ``{name}`` template, or a compiled prompt build
  with an optional system prompt build) and its generation settings, over every row of the split
  at its pinned commit. A gold-label evaluation generates with a scoring engine (``hf_classify``
  or ``hf_label_logits``: each row's predicted label and its logits); a graded evaluation
  generates with the chat engine (``vllm_chat``: each row's reply).
- a pinned file (``predictions`` / ``outputs``): read exactly as the evaluation runner and the
  LLM grader read it, as when a system reuses a batch run's results.

The run has two passes:

1. **Generate.** The generated systems run one at a time, in the order listed. After a model
   server exits and before another model loads, the run waits for the GPU memory it held to
   come back (and warns, then goes on, when it does not). Each
   system's results file and manifest are kept on the machine (its model server's logs are set
   aside, so every server, the judge's included, reads only its own), and
   then all of them are pushed in ONE commit to the run's private output repo, at
   ``outputs/<system>/results.parquet`` and ``outputs/<system>/manifest.json``. A row whose
   generation failed stays in the file with its error, so the scorer sees it.
2. **Score.** The scoring settings are completed with each generated system's file at that commit
   and validated by the scorer's own model (:class:`~strata_forge.pipelines.eval_runner.EvalSettings`
   or :class:`~strata_forge.pipelines.grade_runner.GradeSettings`); the evaluation runner or the
   grader then runs unchanged on them. It downloads the generated files at their pinned commit
   exactly as it downloads a file a user supplied, and pushes its report to the same repo in a
   second commit, which the run's ``end`` event names (``<repo>@<commit>``). The report names
   the commit it read each generated file at; a reader takes the outputs from there, never from
   the report's own commit, which a push to the same repo in between could have changed.

Nothing about scoring changes: the reports are ``strata.eval.report/v1`` and
``strata.eval.grades/v1`` as those runners write them, every gold row is scored, and a case a
system has no output for is reported as those runners report it (the grader's ``output_missing``,
counted in coverage and never a pass).

The spec names the scorer's settings without their systems (``settings``) and the systems apart
(``systems``, the candidate first), so the settings a control plane stores for a suite are the
settings this run scores with. :meth:`GenerateEvalSpec.model_validate` checks everything a
launch can know: each generation as the batch-inference runner's own spec, and the completed
scoring settings with the scorer's own model, the generated files standing at a placeholder
commit only for that check.

Progress is ONE stream. Every event carries ``pipeline_pass`` in its metrics (``1`` while
generating, ``2`` while scoring; :data:`PIPELINE_PASSES` names them), except the final ``end``,
which is the scorer's own, unchanged. The run emits one ``start``, when the first generated
system has counted its rows: ``total_steps`` is that count times the number of generated
systems. Generation ``step`` events count outputs across every generated system (``step`` of
``total_steps``, also as ``generated`` of ``to_generate``) and name the system being generated
(``system``, 1-based, of ``systems``); each system's own counts ride its steps as the batch
runner reports them, and its final tally (``succeeded``, ``failed``, ``overflow``) ends its
stretch of steps. Scoring ``step`` events are the scorer's own (populations scored, or judge
answers). Stages never go backwards: writing a generated system's results is part of ``run``,
and only the report's upload reaches ``push``.

The token is needed: generated outputs are read back at a Hub commit, so a run without a write
token is refused before anything is generated.
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator, model_validator

from strata_forge.compute.backends.local import SERVE_STDERR_LOG, SERVE_STDOUT_LOG
from strata_forge.pipelines import eval_runner, grade_runner, inference_runner
from strata_forge.pipelines._common import (
    COMMIT_SHA_RE,
    MANIFEST_FILENAME,
    RECEIPT_FILENAME,
    SAFE_NAME_RE,
    RunError,
    RunSecrets,
    commit_oid,
    ensure_private_output,
    load_config,
    phase_sink,
    results_dir,
    runner_main,
    ticking_phase,
    validate_repo_id,
)
from strata_forge.pipelines.eval_runner import (
    CalibrationRef,
    EvalSettings,
    EvalSpec,
    PredictionSource,
)
from strata_forge.pipelines.grade_runner import GradedOutput, GradeSettings, GradeSpec
from strata_forge.pipelines.inference_runner import (
    FAILED_ROWS_FILENAME,
    Hyperparams,
    PromptSpec,
    RunSpec,
)
from strata_forge.prompts.compiled import PromptBuildError
from strata_forge.storage import HFHubClient
from strata_forge.training.progress import RUN_STAGES, JsonlProgressWriter, ProgressEvent

if TYPE_CHECKING:
    from strata_forge.training.progress import RunStage

__all__ = [
    "GENERATE_PASS",
    "OUTPUTS_DIR",
    "PIPELINE_PASSES",
    "PIPELINE_PASS_METRIC",
    "SCORE_PASS",
    "GenerateEvalSpec",
    "GeneratedPredictions",
    "GradedSystem",
    "GraderScoring",
    "LabelScoring",
    "LabelSystem",
    "ModelLoad",
    "SystemGeneration",
    "load_spec",
    "main",
    "models_in_order",
    "outputs_path",
]

#: The passes of a generate-then-score run, in order; an event's ``pipeline_pass`` metric is the
#: 1-based position of its pass here.
PIPELINE_PASSES: tuple[Literal["generate", "score"], ...] = ("generate", "score")
PIPELINE_PASS_METRIC = "pipeline_pass"  # noqa: S105 — a metric name, not a credential
GENERATE_PASS = 1.0
SCORE_PASS = 2.0
#: Where a generated system's files land in the output repo: ``outputs/<system>/``.
OUTPUTS_DIR = "outputs"
_RESULTS_FILENAME = "results.parquet"
_STAGING_DIR_NAME = "strata-generate-eval"
#: The most systems either scorer takes: the evaluation runner's candidate and eight baselines
#: (the grader allows four, and its own settings refuse more).
_MAX_SYSTEMS = 9
#: Stands in for the commit the outputs push will make, only while the completed scoring settings
#: are validated at spec load. A scorer never receives it: the run builds its settings again with
#: the commit the push returned.
_UNPUSHED = "0" * 40
#: The columns a scoring engine writes that the evaluation runner reads.
_SCORED_ID_COLUMN = "item_id"
_SCORED_PREDICTION_COLUMN = "pred"
_SCORED_OVERFLOW_COLUMN = "overflow"
#: Settings the run owns for a generated system. Every case is generated once: no row limit, and
#: no samples per row (a declared ``n`` adds a sample index the grader refuses). A scoring engine
#: names each row by the gold id column, which the run sets.
_LABEL_RESERVED = frozenset({"id_column", "row_limit"})
_GRADER_RESERVED = frozenset({"n", "row_limit"})
#: The column prefix a scoring engine writes each label's logit under.
_SCORED_LOGIT_PREFIX = "logit_"
#: After a model server exits, how long the run waits for the GPU memory it held to come back
#: before it starts the next one, and how often it looks.
_RELEASE_TIMEOUT_S = 180.0
_RELEASE_POLL_S = 2.0
#: Memory above the level measured just before the server loaded that still counts as released
#: (MB): a driver's own context and what an allocator keeps.
_RELEASE_SLACK_MB = 1024.0
#: How long one ``nvidia-smi`` reading may take; a wedged driver must not hold the run.
_SMI_TIMEOUT_S = 5.0
#: A GPU as ``CUDA_VISIBLE_DEVICES`` names it (an index, a UUID or a MIG UUID), passed on to
#: ``nvidia-smi --id`` only in this shape.
_GPU_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9:/._-]*")
#: Where each model server's logs are set aside, under the run's staging directory.
_LOGS_DIR = "logs"


def outputs_path(system: str, filename: str = _RESULTS_FILENAME) -> str:
    """The path of a generated system's file in the output repo."""
    return f"{OUTPUTS_DIR}/{system}/{filename}"


class SystemGeneration(BaseModel):
    """How one system's outputs are generated: a pinned model, its prompt and its settings.

    The fields are the batch-inference runner's own (``RunSpec``), checked by that model when the
    spec is loaded; the split, the row ids and where the results go belong to the run.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", protected_namespaces=())

    name: str = Field(min_length=1, max_length=32)
    model_id: str = Field(min_length=1, max_length=255)
    #: The model's full commit id: an evaluation never generates from a moving branch.
    model_revision: str
    template: str = ""
    column_mapping: dict[str, str] = Field(default_factory=dict[str, str])
    prompt: PromptSpec | None = None
    system_prompt: PromptSpec | None = None
    hyperparams: Hyperparams = Field(default_factory=Hyperparams)

    @field_validator("name")
    @classmethod
    def _safe_name(cls, value: str) -> str:
        if not SAFE_NAME_RE.fullmatch(value):
            msg = "a system name is letters, digits, '_' and '-'"
            raise ValueError(msg)
        return value

    @field_validator("model_revision")
    @classmethod
    def _pinned(cls, value: str) -> str:
        if not COMMIT_SHA_RE.fullmatch(value):
            msg = "model_revision must be a full 40-character lowercase commit id"
            raise ValueError(msg)
        return value


class GeneratedPredictions(SystemGeneration):
    """A gold-label system generated in this run, with what the evaluation runner reads beside it."""

    #: Prediction value -> declared label, for a system whose label spelling differs.
    label_aliases: dict[str, str] = Field(default_factory=dict[str, str])
    #: The system's own temperature, applied when calibration.apply_calibration is "auto".
    calibration_ref: CalibrationRef | None = None


class LabelSystem(BaseModel):
    """One system of a gold-label evaluation: generated here, or a pinned predictions file."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    generate: GeneratedPredictions | None = None
    predictions: PredictionSource | None = None

    @model_validator(mode="after")
    def _one_source(self) -> LabelSystem:
        if (self.generate is None) == (self.predictions is None):
            msg = "a system is either generated (generate) or read from a file (predictions)"
            raise ValueError(msg)
        return self

    @property
    def name(self) -> str:
        source = self.generate or self.predictions
        return cast("GeneratedPredictions | PredictionSource", source).name


class GradedSystem(BaseModel):
    """One system of a graded evaluation: generated here, or a pinned outputs file."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    generate: SystemGeneration | None = None
    outputs: GradedOutput | None = None

    @model_validator(mode="after")
    def _one_source(self) -> GradedSystem:
        if (self.generate is None) == (self.outputs is None):
            msg = "a system is either generated (generate) or read from a file (outputs)"
            raise ValueError(msg)
        return self

    @property
    def name(self) -> str:
        source = self.generate or self.outputs
        return cast("SystemGeneration | GradedOutput", source).name


class LabelScoring(BaseModel):
    """A gold-label evaluation: ``EvalSettings`` without its systems, and the systems."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: Every ``EvalSettings`` field but ``predictions`` and ``compare_to``.
    settings: dict[str, JsonValue]
    #: The candidate first, then every baseline it is compared to.
    systems: tuple[LabelSystem, ...] = Field(min_length=1, max_length=_MAX_SYSTEMS)

    @field_validator("settings")
    @classmethod
    def _no_systems(cls, value: dict[str, JsonValue]) -> dict[str, JsonValue]:
        taken = sorted({"predictions", "compare_to"} & set(value))
        if taken:
            msg = f"settings may not set {taken}: the systems are listed in systems"
            raise ValueError(msg)
        return value


class GraderScoring(BaseModel):
    """A graded evaluation: ``GradeSettings`` without its outputs, and the systems."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: Every ``GradeSettings`` field but ``outputs``.
    settings: dict[str, JsonValue]
    #: The candidate first, then every baseline it is compared to.
    systems: tuple[GradedSystem, ...] = Field(min_length=1, max_length=_MAX_SYSTEMS)

    @field_validator("settings")
    @classmethod
    def _no_systems(cls, value: dict[str, JsonValue]) -> dict[str, JsonValue]:
        if "outputs" in value:
            msg = "settings may not set ['outputs']: the systems are listed in systems"
            raise ValueError(msg)
        return value


class GenerateEvalSpec(BaseModel):
    """The inert generate-then-score spec a control plane delivers in ``STRATA_RUN_CONFIG``."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    engine_version: str | None = None
    dataset_id: str = Field(min_length=1, max_length=255)
    dataset_commit_sha: str
    dataset_config: str | None = None
    split: str = Field(min_length=1)
    #: Exactly one: a gold-label evaluation or a graded one.
    evaluation: LabelScoring | None = None
    grading: GraderScoring | None = None
    #: The private repo the generated outputs and then the report are pushed to. Required: the
    #: scorer reads every generated file back at the commit the outputs push made.
    output_repo_id: str = Field(min_length=1, max_length=255)
    progress_path: str | None = None
    run_id: str | None = None

    @field_validator("dataset_commit_sha")
    @classmethod
    def _pinned(cls, value: str) -> str:
        if not COMMIT_SHA_RE.fullmatch(value):
            msg = "dataset_commit_sha must be a full 40-character lowercase commit id"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _consistent(self) -> GenerateEvalSpec:
        if (self.evaluation is None) == (self.grading is None):
            msg = "a run is a gold-label evaluation (evaluation) or a graded one (grading)"
            raise ValueError(msg)
        names = [system.name for system in self.systems]
        if len(set(names)) != len(names):
            msg = "every system needs a distinct name"
            raise ValueError(msg)
        generations = self.generations
        if not generations:
            msg = (
                "no system is generated: a run that only reads pinned files is the evaluation "
                "runner's or the grader's"
            )
            raise ValueError(msg)
        reserved = _LABEL_RESERVED if self.evaluation is not None else _GRADER_RESERVED
        for generation in generations:
            engine = generation.hyperparams.engine
            if self.evaluation is not None and engine == "vllm_chat":
                msg = (
                    f"system {generation.name!r}: a gold-label evaluation generates its "
                    "predictions with a scoring engine (hf_classify or hf_label_logits)"
                )
                raise ValueError(msg)
            if self.grading is not None and engine != "vllm_chat":
                msg = (
                    f"system {generation.name!r}: a graded evaluation generates its outputs "
                    "with the chat engine (vllm_chat)"
                )
                raise ValueError(msg)
            taken = sorted(reserved & generation.hyperparams.model_fields_set)
            if taken:
                msg = (
                    f"system {generation.name!r}: hyperparams may not set {taken}; the run "
                    "generates one output for every case and names it by the case's id"
                )
                raise ValueError(msg)
        # The scorer's own model, over the completed settings: the generated files stand at a
        # placeholder commit for this check only.
        scoring = self.scoring_spec(_UNPUSHED)
        if isinstance(scoring, EvalSpec):
            for system in cast("LabelScoring", self.evaluation).systems:
                if system.generate is not None:
                    _check_generated_labels(system.generate, scoring.evaluation)
        if isinstance(scoring, GradeSpec) and any(
            criterion.gold_column for criterion in scoring.grading.rubric.criteria
        ):
            msg = (
                "a criterion's gold_column is read from each system's outputs file, and a "
                "generated file holds no human scores; grade agreement on supplied outputs"
            )
            raise ValueError(msg)
        for generation in generations:
            run_spec = self.generation_spec(generation)
            try:
                inference_runner._validate_template_coverage(run_spec)  # pyright: ignore[reportPrivateUsage]
            except RunError as exc:
                msg = f"system {generation.name!r}: {exc}"
                raise ValueError(msg) from None
        return self

    @property
    def systems(self) -> tuple[LabelSystem | GradedSystem, ...]:
        """Every system, the candidate first."""
        if self.evaluation is not None:
            return self.evaluation.systems
        return cast("GraderScoring", self.grading).systems

    @property
    def generations(self) -> tuple[SystemGeneration, ...]:
        """The systems generated in this run, in the order they are generated."""
        return tuple(s.generate for s in self.systems if s.generate is not None)

    def _case_id_column(self) -> str | None:
        """The gold column that names each case, as the scorer's settings declare it."""
        scoring = self.scoring_spec(_UNPUSHED)
        if isinstance(scoring, EvalSpec):
            return scoring.evaluation.id_column
        return scoring.grading.id_column

    def generation_spec(self, generation: SystemGeneration) -> RunSpec:
        """The batch-inference runner's spec for one generated system: every row of the pinned
        split, named by the case id column, results kept on the machine (the run pushes them)."""
        id_column = self._case_id_column()
        hyperparams = generation.hyperparams
        chat_id_column: str | None = None
        if self.evaluation is not None:
            # A scoring engine names each row by its hyperparams' id_column (``item_id`` column).
            hyperparams = Hyperparams.model_validate(
                {**hyperparams.model_dump(exclude_unset=True), "id_column": id_column}
            )
        else:
            chat_id_column = id_column
        return RunSpec(
            engine_version=self.engine_version,
            model_id=generation.model_id,
            model_revision=generation.model_revision,
            dataset_id=self.dataset_id,
            dataset_commit_sha=self.dataset_commit_sha,
            dataset_config=self.dataset_config,
            split=self.split,
            column_mapping=dict(generation.column_mapping),
            template=generation.template,
            prompt=generation.prompt,
            system_prompt=generation.system_prompt,
            hyperparams=hyperparams,
            output_repo_id=None,
            run_id=f"{self.run_id}-generate-{generation.name}" if self.run_id else None,
            id_column=chat_id_column,
        )

    def scoring_spec(self, outputs_commit: str) -> EvalSpec | GradeSpec:
        """The scorer's own spec, every generated system read from the output repo at
        ``outputs_commit`` (the commit the outputs push made)."""
        if self.evaluation is not None:
            sources: list[PredictionSource] = []
            candidate_model: str | None = None
            for index, system in enumerate(self.evaluation.systems):
                generated = system.generate
                if generated is None:
                    sources.append(cast("PredictionSource", system.predictions))
                    continue
                if index == 0:
                    candidate_model = generated.model_id
                sources.append(
                    PredictionSource(
                        name=generated.name,
                        repo_id=self.output_repo_id,
                        commit_sha=outputs_commit,
                        path=outputs_path(generated.name),
                        id_column=_SCORED_ID_COLUMN,
                        prediction_column=_SCORED_PREDICTION_COLUMN,
                        overflow_column=_SCORED_OVERFLOW_COLUMN,
                        label_aliases=dict(generated.label_aliases),
                        calibration_ref=generated.calibration_ref,
                    )
                )
            settings = EvalSettings.model_validate(
                {**self.evaluation.settings, "predictions": sources[0], "compare_to": sources[1:]}
            )
            return EvalSpec(
                engine_version=self.engine_version,
                model_id=candidate_model,
                dataset_id=self.dataset_id,
                dataset_commit_sha=self.dataset_commit_sha,
                dataset_config=self.dataset_config,
                split=self.split,
                evaluation=settings,
                output_repo_id=self.output_repo_id,
                run_id=self.run_id,
            )
        grading = cast("GraderScoring", self.grading)
        positional = grading.settings.get("id_column") is None
        outputs: list[GradedOutput] = []
        for system in grading.systems:
            generated = system.generate
            if generated is None:
                outputs.append(cast("GradedOutput", system.outputs))
                continue
            outputs.append(
                GradedOutput(
                    name=generated.name,
                    repo_id=self.output_repo_id,
                    commit_sha=outputs_commit,
                    path=outputs_path(generated.name),
                    # A chat run names each row by the gold id column's text, else by position.
                    id_column=None if positional else "custom_id",
                    output_column="output",
                    error_column="error",
                )
            )
        return GradeSpec(
            engine_version=self.engine_version,
            dataset_id=self.dataset_id,
            dataset_commit_sha=self.dataset_commit_sha,
            dataset_config=self.dataset_config,
            split=self.split,
            grading=GradeSettings.model_validate({**grading.settings, "outputs": outputs}),
            output_repo_id=self.output_repo_id,
            run_id=self.run_id,
        )


class ModelLoad(BaseModel):
    """One model the run loads: what a memory estimate needs to know about it."""

    model_config = ConfigDict(frozen=True, extra="forbid", protected_namespaces=())

    #: ``generate`` for a generated system's model (``system`` names it), ``judge`` for the grader's.
    role: Literal["generate", "judge"]
    system: str | None
    model_id: str
    commit: str
    engine: Literal["vllm_chat", "hf_classify", "hf_label_logits"]
    #: The precision requested (``None`` leaves it to the model server) and the GPUs it spans.
    dtype: str | None
    tensor_parallel_size: int


def models_in_order(spec: GenerateEvalSpec) -> tuple[ModelLoad, ...]:
    """Every model the run loads, in the order it loads them: each generated system's, then the
    judge's for a graded run. The run releases each model before it loads the next (and, after a
    model server, waits for the GPU memory it held to come back), so a memory estimate is the
    largest of them, never their sum."""
    models = [
        ModelLoad(
            role="generate",
            system=g.name,
            model_id=g.model_id,
            commit=g.model_revision,
            engine=g.hyperparams.engine,
            dtype=g.hyperparams.dtype,
            tensor_parallel_size=g.hyperparams.tensor_parallel_size,
        )
        for g in spec.generations
    ]
    if spec.grading is not None:
        grading = cast("GradeSpec", spec.scoring_spec(_UNPUSHED)).grading
        judge = grade_runner.judge_hyperparams(grading)
        models.append(
            ModelLoad(
                role="judge",
                system=None,
                model_id=grading.judge_model_id,
                commit=grading.judge_revision,
                engine=judge.engine,
                dtype=judge.dtype,
                tensor_parallel_size=judge.tensor_parallel_size,
            )
        )
    return tuple(models)


def _model_labels(generation: SystemGeneration) -> list[str] | None:
    """The labels a scoring engine names its predictions and logit columns by, in class order;
    ``None`` when only the checkpoint knows them (a trained verifier scored without an alias)."""
    hp = generation.hyperparams
    if hp.engine == "hf_label_logits":
        return [entry.label for entry in hp.label_tokens or []]
    if hp.label_alias is None:
        return None
    return [label for label in hp.label_alias.values() if label is not None]


def _check_generated_labels(generation: GeneratedPredictions, settings: EvalSettings) -> None:
    """Refuse, before any GPU time, a generated system whose predictions could never be read: a
    label outside the declared ones (after ``label_aliases``) is an invalid prediction on every
    row, and a calibrated read needs a logit column for every declared label."""
    labels = _model_labels(generation)
    if labels is None:
        return
    declared = set(settings.labels)
    undeclared = sorted({generation.label_aliases.get(label, label) for label in labels} - declared)
    if undeclared:
        msg = (
            f"system {generation.name!r} predicts labels the evaluation does not declare "
            f"(after label_aliases): {undeclared}"
        )
        raise ValueError(msg)
    calibration = settings.calibration
    if calibration is None:
        return
    if calibration.logit_prefix != _SCORED_LOGIT_PREFIX:
        msg = (
            f"system {generation.name!r}: a scoring engine writes its logits as "
            f"{_SCORED_LOGIT_PREFIX}<label>, not {calibration.logit_prefix}<label>"
        )
        raise ValueError(msg)
    missing = sorted(declared - set(labels))
    if missing:
        msg = (
            f"system {generation.name!r} writes no logit column for the declared label(s) "
            f"{missing}, which a calibrated read needs"
        )
        raise ValueError(msg)


def load_spec(*, writer: JsonlProgressWriter | None = None) -> GenerateEvalSpec:
    try:
        spec = load_config(GenerateEvalSpec, writer=writer)
    except PromptBuildError as exc:
        # A prompt build failed its own integrity check while the spec was parsed.
        raise RunError(str(exc)) from None
    validate_repo_id(spec.dataset_id, "dataset")
    validate_repo_id(spec.output_repo_id, "output repo")
    for generation in spec.generations:
        validate_repo_id(generation.model_id, "model")
    scoring = spec.scoring_spec(_UNPUSHED)
    if isinstance(scoring, EvalSpec):
        for source in scoring.evaluation.systems:
            validate_repo_id(source.repo_id, "predictions")
            if source.calibration_ref is not None:
                validate_repo_id(source.calibration_ref.repo_id, "calibration")
    else:
        validate_repo_id(scoring.grading.judge_model_id, "judge model")
        for output in scoring.grading.outputs:
            validate_repo_id(output.repo_id, "outputs")
    return spec


# ------------------------------------------------------------------ progress


class _Progress(JsonlProgressWriter):
    """The run's one progress stream, over its own events and the inner runners'.

    While generating, each inner run's ``start`` and ``end`` are its own business: the first
    ``start`` becomes the run's, counted over every generated system, and each ``end`` becomes the
    ``step`` that closes that system's stretch. While scoring, the scorer's ``start`` is dropped and
    its ``end`` is the run's, passed on unchanged. Every other event is tagged with its pass, and
    its stage is held monotone.
    """

    def __init__(self, inner: JsonlProgressWriter | None, generating: int) -> None:  # pyright: ignore[reportMissingSuperCall]
        self._inner = inner
        self._systems = generating
        self._pass = GENERATE_PASS
        self._system = 0
        self._done = 0
        self._totals: list[int] = []
        self._stage = -1

    def next_system(self) -> None:
        self._system += 1

    def scoring(self) -> None:
        self._pass = SCORE_PASS

    def _expected(self) -> int:
        """Outputs to generate: the systems counted so far, the rest at the first one's count."""
        if not self._totals:
            return 0
        return sum(self._totals) + self._totals[0] * (self._systems - len(self._totals))

    def _stage_of(self, stage: RunStage | None) -> RunStage | None:
        if stage is None:
            return None
        if self._pass == GENERATE_PASS and stage == "push":
            stage = "run"  # a generated system's results are written mid-run, not the report
        self._stage = max(self._stage, RUN_STAGES.index(stage))
        return RUN_STAGES[self._stage]

    def _tags(self) -> dict[str, float]:
        if self._pass == SCORE_PASS:
            return {PIPELINE_PASS_METRIC: SCORE_PASS}
        tags = {PIPELINE_PASS_METRIC: GENERATE_PASS, "systems": float(self._systems)}
        if self._system:
            tags["system"] = float(self._system)
        return tags

    def _counted(self, event: ProgressEvent, step: int) -> ProgressEvent:
        total = self._expected()
        return ProgressEvent(
            kind="step",
            stage=self._stage_of("run"),
            step=self._done + step,
            total_steps=total,
            metrics={
                **event.metrics,
                **self._tags(),
                "generated": float(self._done + step),
                "to_generate": float(total),
            },
        )

    def emit(self, event: ProgressEvent) -> None:
        if self._inner is None:
            return
        if self._pass == SCORE_PASS:
            if event.kind == "start":
                return
            if event.kind == "end":
                self._inner.emit(event.model_copy(update={"stage": self._stage_of(event.stage)}))
                return
        elif event.kind == "start":
            self._totals.append(event.total_steps or 0)
            if len(self._totals) == 1:
                self._inner.emit(
                    ProgressEvent(
                        kind="start",
                        stage=self._stage_of("run"),
                        step=0,
                        total_steps=self._expected(),
                        metrics={**self._tags(), "to_generate": float(self._expected())},
                    )
                )
            return
        elif event.kind == "step":
            self._inner.emit(self._counted(event, event.step or 0))
            return
        elif event.kind == "end":
            finished = event.step if event.step is not None else (self._totals or [0])[-1]
            self._inner.emit(self._counted(event, finished))
            self._done += finished
            return
        self._inner.emit(
            event.model_copy(
                update={
                    "stage": self._stage_of(event.stage),
                    "metrics": {**event.metrics, **self._tags()},
                }
            )
        )

    def close(self) -> None:
        return None


# ------------------------------------------------------------------ run


def _release_accelerator_memory() -> None:
    """Free what a finished in-process scoring engine left cached, before the next model loads.

    A chat model runs in a model server that exits with its context; a scoring engine runs in
    this process, so its tensors go only when nothing refers to them and the allocator lets go.
    """
    gc.collect()
    torch: Any = sys.modules.get("torch")  # pyright: ignore[reportAny] - optional extra
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _check_case_ids_are_text(
    spec: GenerateEvalSpec, column: str, token: str | Literal[False]
) -> None:
    """A generated chat output is named by its case id as text (``custom_id``), and the grader
    joins ids type-exactly, so an integer id would leave every generated output unjoined. Read
    the id column before any GPU time is spent."""
    try:
        datasets_mod: Any = __import__("datasets")  # pyright: ignore[reportAny] - optional extra
    except ImportError as exc:
        msg = "the [hf] extra is required to load datasets: pip install 'strata-forge[hf]'"
        raise RunError(msg) from exc
    dataset = datasets_mod.load_dataset(
        spec.dataset_id,
        name=spec.dataset_config,
        split=spec.split,
        revision=spec.dataset_commit_sha,
        token=token,
        streaming=False,
    )
    if column not in (dataset.column_names or []):
        msg = f"the gold split has no column(s): {[column]}"
        raise RunError(msg)
    values = cast("list[object]", dataset.select_columns([column]).to_dict()[column])
    if any(not isinstance(value, str) for value in values):
        msg = (
            f"id_column {column!r} holds values that are not text; a generated output names its "
            "case by the id as text, so a graded run that generates needs text ids (or no "
            "id_column, to join by position)"
        )
        raise RunError(msg)


def _keep(results: Path, staging: Path, name: str) -> dict[str, Path]:
    """Copy one generated system's results and manifest to the run's own staging directory, as
    the output repo lays them out, before the next system's run can write over its directory."""
    target = staging / OUTPUTS_DIR / name
    target.mkdir(parents=True, exist_ok=True)
    return {
        outputs_path(name): Path(shutil.copy2(results, target / _RESULTS_FILENAME)),
        outputs_path(name, MANIFEST_FILENAME): Path(
            shutil.copy2(results.parent / MANIFEST_FILENAME, target / MANIFEST_FILENAME)
        ),
    }


def _set_aside(staging: Path, name: str) -> None:
    """Clear the working directory of what one generation left in it, whether it succeeded or not.

    Its receipt and failed-row record describe its rows, not this run, and a control plane reads
    the working directory's as the run's own. Its model server's logs are moved to
    ``logs/<system>/`` under the staging directory: every model server appends to the same two
    files in the working directory, and a run reads the dtype it served from the first such line
    there, so the next server (the judge's included) must start with logs of its own.
    """
    workdir = Path.cwd()
    (workdir / RECEIPT_FILENAME).unlink(missing_ok=True)
    (workdir / FAILED_ROWS_FILENAME).unlink(missing_ok=True)
    logs = staging / _LOGS_DIR / name
    for log in (SERVE_STDOUT_LOG, SERVE_STDERR_LOG):
        source = workdir / log
        # A full disk or a permission error loses a log, never the run or the error it ended on.
        with contextlib.suppress(OSError):
            if source.exists():
                logs.mkdir(parents=True, exist_ok=True)
                shutil.move(source, logs / log)


def _nvidia_smi(args: list[str]) -> str | None:
    """``nvidia-smi``'s answer to ``args``, or ``None`` when the machine cannot give one in time.

    A child that will not die after its kill is abandoned rather than waited on: a wedged driver
    must not hold the run.
    """
    binary = shutil.which("nvidia-smi")
    if binary is None:
        return None
    try:
        proc = subprocess.Popen(  # noqa: S603 - resolved binary, checked arguments, no shell
            [binary, *args], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True
        )
    except OSError, ValueError:
        return None
    try:
        stdout, _ = proc.communicate(timeout=_SMI_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        proc.kill()
        with contextlib.suppress(subprocess.TimeoutExpired, OSError):
            proc.communicate(timeout=1.0)
        return None
    return stdout if proc.returncode == 0 else None


def _memory_in_use() -> float | None:
    """The GPU memory in use on this run's own GPUs (MB), or ``None`` when it is unknown.

    The run's GPUs are the ones ``CUDA_VISIBLE_DEVICES`` names (every GPU when it is unset), the
    ones its model servers start on, so a job on another GPU or MIG slice is never counted. A
    reading with any value the GPU does not report (``[N/A]``) is unknown, not a smaller sum.
    """
    args = ["--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        ids = [part.strip() for part in visible.split(",") if part.strip()]
        if not ids or not all(_GPU_ID_RE.fullmatch(gpu) for gpu in ids):
            return None  # no GPU for this run ("", "-1"), or a name nvidia-smi would not take
        args.insert(0, f"--id={','.join(ids)}")
    raw = _nvidia_smi(args)
    if raw is None:
        return None
    used: list[float] = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        try:
            used.append(float(line.strip()))
        except ValueError:
            return None
    return sum(used) if used else None


async def _wait_for_release(before: float) -> bool:
    """Wait for the GPU memory a model server held to come back; ``False`` if it did not in time.

    A server's processes are signalled and reaped when its run ends, but the driver frees their
    memory on its own time; a server started before then sees too little and fails, or sizes its
    cache to what is left. ``before`` is the run's GPUs' memory just before that server loaded. A
    reading that turns unknown ends the wait: there is nothing left to compare.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + _RELEASE_TIMEOUT_S
    while True:
        used = await asyncio.to_thread(_memory_in_use)
        if used is None or used <= before + _RELEASE_SLACK_MB:
            return True
        if loop.time() >= deadline:
            return False
        await asyncio.sleep(_RELEASE_POLL_S)


async def _push_outputs(spec: GenerateEvalSpec, files: dict[str, Path], hf_token: str) -> str:
    """Push every generated file in ONE commit and return that commit, which the scorer reads at."""
    out_repo = validate_repo_id(spec.output_repo_id, "output repo")
    hub = HFHubClient(token=hf_token)  # EXPLICIT write token, never the ambient HF_TOKEN
    await ensure_private_output(hub, out_repo)
    commit = commit_oid(
        await hub.upload_files(
            dict(files), out_repo, repo_type="dataset", commit_message="generated outputs"
        )
    )
    if commit is None:
        msg = (
            "the Hub did not report the commit the generated outputs landed in, so they cannot "
            "be pinned for scoring"
        )
        raise RunError(msg)
    return commit


async def _execute(
    spec: GenerateEvalSpec, secrets: RunSecrets, writer: JsonlProgressWriter | None
) -> str:
    hf_token = secrets.hf_token_value()
    if not hf_token:
        msg = (
            "a generate-then-score run pushes the outputs it generates and scores them at that "
            "commit, so it needs a write token"
        )
        raise RunError(msg)
    generations = spec.generations
    progress = _Progress(writer, len(generations))
    phase = phase_sink(progress, hf_token)
    out_repo = validate_repo_id(spec.output_repo_id, "output repo")

    async with ticking_phase(phase, "Checking the output repo", stage="load_model"):
        await ensure_private_output(HFHubClient(token=hf_token), out_repo)
    id_column = spec._case_id_column()  # pyright: ignore[reportPrivateUsage]
    if spec.grading is not None and id_column is not None:
        async with ticking_phase(phase, "Checking the case ids", stage="load_model"):
            await asyncio.to_thread(
                _check_case_ids_are_text, spec, id_column, secrets.hub_credential()
            )

    staging = results_dir(spec.run_id, name=_STAGING_DIR_NAME)
    files: dict[str, Path] = {}
    for index, generation in enumerate(generations):
        progress.next_system()
        # Only a model server (a chat system) is waited on, and only when another model loads
        # after it (the next system's, or the judge's); a scoring engine runs in this process and
        # is released below. The baseline is taken just before this server loads.
        serves = generation.hyperparams.engine == "vllm_chat"
        follows = index + 1 < len(generations) or spec.grading is not None
        before = await asyncio.to_thread(_memory_in_use) if serves and follows else None
        try:
            results = Path(
                await inference_runner._execute(  # pyright: ignore[reportPrivateUsage]
                    spec.generation_spec(generation), secrets, progress
                )
            )
        finally:
            await asyncio.to_thread(_set_aside, staging, generation.name)
        files.update(await asyncio.to_thread(_keep, results, staging, generation.name))
        await asyncio.to_thread(_release_accelerator_memory)
        if before is not None:
            async with ticking_phase(phase, "Waiting for GPU memory to be released", stage="run"):
                released = await _wait_for_release(before)
            if not released:
                # The next model server checks its own memory as it starts, and is the authority.
                phase(
                    f"Warning: the GPU memory {generation.name}'s model server held was not "
                    f"released within {_RELEASE_TIMEOUT_S:.0f} s; starting the next model anyway",
                    stage="run",
                )
    async with ticking_phase(phase, "Uploading the generated outputs to the Hub", stage="run"):
        commit = await _push_outputs(spec, files, hf_token)

    progress.scoring()
    scoring = spec.scoring_spec(commit)
    if isinstance(scoring, EvalSpec):
        return await eval_runner._execute(scoring, secrets, progress)  # pyright: ignore[reportPrivateUsage]
    return await grade_runner._execute(scoring, secrets, progress)  # pyright: ignore[reportPrivateUsage]


async def main() -> int:
    """Entry point: returns a process exit code (0 ok, 1 failure). Never leaks the token."""
    return await runner_main(
        lambda writer, secrets: _execute(load_spec(writer=writer), secrets, writer)
    )


if __name__ == "__main__":  # pragma: no cover
    sys.exit(asyncio.run(main()))
