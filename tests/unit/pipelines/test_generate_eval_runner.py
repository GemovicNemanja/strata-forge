"""Generate, then score, end to end over a synthetic split, a scripted engine and a Hub stand-in.

The Hub client, ``datasets`` and the batch-inference engine are replaced by local stand-ins: the
Hub keeps every pushed file at the commit its push made and serves a file only at a commit that
holds it, so a scorer that read a generated file anywhere but at its pinned commit fails. The
engine answers from the row and the model alone, so every expected prediction is known. The spec,
the generation specs, the outputs push, the progress stream and BOTH scorers (the evaluation
runner and the grader, with its judge scripted) are the runners' own code.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
import sys
import types
from typing import TYPE_CHECKING, Any, ClassVar

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pydantic import SecretStr, ValidationError

from strata_forge.metrics.classification import classification_report
from strata_forge.pipelines import eval_runner as er
from strata_forge.pipelines import generate_eval_runner as ge
from strata_forge.pipelines import grade_runner as gr
from strata_forge.pipelines import inference_runner
from strata_forge.pipelines._common import LEGACY_TOKEN_ENV, RunError, RunSecrets
from strata_forge.training.progress import RUN_STAGES, JsonlProgressWriter, ProgressEvent

if TYPE_CHECKING:
    from pathlib import Path

SHA_GOLD = "a" * 40
SHA_CAND = "b" * 40
SHA_BASE = "c" * 40
SHA_JUDGE = "d" * 40
SHA_MODEL = "1" * 40
SHA_MODEL_2 = "2" * 40
LABELS = ["entailment", "contradiction", "neutral"]
_TOKEN = "hf_secretwritetoken1234567890"
_N = 40
_GRADE_TEMPLATE = "Question: {question}\nAnswer: {output}\nGrade it on:\n{criteria}"


def _gold() -> dict[str, list[Any]]:
    return {
        "item_id": [f"it-{i:03d}" for i in range(_N)],
        "label": [LABELS[i % 3] for i in range(_N)],
        "premise": [f"synthetic premise {i}" for i in range(_N)],
        "hypothesis": [f"synthetic hypothesis {i}" for i in range(_N)],
        "question": [f"synthetic question {i}" for i in range(_N)],
        "group": [f"g-{i // 2:03d}" for i in range(_N)],
        "tier": ["easy" if i % 4 else "hard" for i in range(_N)],
    }


class _Split:
    def __init__(self, columns: dict[str, list[Any]]) -> None:
        self._columns = columns
        self.column_names = list(columns)

    def __len__(self) -> int:
        return len(next(iter(self._columns.values())))

    def select_columns(self, names: list[str]) -> _Split:
        return _Split({name: list(self._columns[name]) for name in names})

    def to_dict(self) -> dict[str, list[Any]]:
        return self._columns


class _Hub:
    """A Hub that keeps each pushed file at the commit its push made, and nowhere else."""

    named: ClassVar[dict[tuple[str, str, str], Path]] = {}
    calls: ClassVar[list[tuple[str, Any]]] = []
    commits: ClassVar[list[str]] = []
    root: ClassVar[Path | None] = None
    report_commit: ClassVar[bool] = True

    def __init__(self, token: Any = None) -> None:
        _Hub.calls.append(("init", token))

    async def download_file(self, repo_id: str, filename: str, **kwargs: Any) -> Path:
        _Hub.calls.append(("download_file", (repo_id, filename, kwargs["revision"])))
        return _Hub.named[(repo_id, kwargs["revision"], filename)]

    async def create_repo(self, repo_id: str, **kwargs: Any) -> None:
        _Hub.calls.append(("create_repo", (repo_id, kwargs)))

    async def is_private(self, repo_id: str, **kwargs: Any) -> bool:
        del repo_id, kwargs
        return True

    async def upload_files(self, files: Any, repo_id: str, **kwargs: Any) -> str:
        commit = hashlib.sha1(str(len(_Hub.commits)).encode(), usedforsecurity=False).hexdigest()
        previous = _Hub.commits[-1] if _Hub.commits else None
        _Hub.commits.append(commit)
        assert _Hub.root is not None
        # A commit holds what the repo held before it, plus what it pushed.
        if previous is not None:
            for (repo, rev, name), path in list(_Hub.named.items()):
                if repo == repo_id and rev == previous:
                    _Hub.named[(repo, commit, name)] = path
        for name, local in dict(files).items():
            target = _Hub.root / commit / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local, target)
            _Hub.named[(repo_id, commit, name)] = target
        _Hub.calls.append(("upload_files", (sorted(dict(files)), repo_id, kwargs)))
        if not _Hub.report_commit:
            return f"https://huggingface.co/datasets/{repo_id}/commit/unknown"
        return commit


def _label_for(model: str, i: int) -> str:
    """The scripted classifier: the candidate is wrong on every 5th row, the second model on
    every 2nd, each by naming the next label."""
    wrong = i % (5 if model == "org/cand" else 2) == 0
    return LABELS[(i + 1) % 3] if wrong else LABELS[i % 3]


def _answer(model: str, i: int) -> str:
    good = i % (5 if model == "org/cand" else 2) != 0
    return f"answer {i} {'GOOD' if good else 'BAD'} score={3 + (i % 3) if good else 1}"


def _judge_reply(text: str) -> str:
    good = "GOOD" in text
    score = int(text.split("score=")[1].split()[0])
    return json.dumps(
        {
            "rationale": f"the answer is {'fine' if good else 'wrong'}",
            "scores": {"policy": good, "helpfulness": score},
        }
    )


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    monkeypatch.delenv("FORGE_SECRETS_FILE", raising=False)
    monkeypatch.delenv(LEGACY_TOKEN_ENV, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    state: dict[str, Any] = {
        "gold": _gold(),
        "tmp": tmp_path,
        "generated": [],
        "judge": [],
        "order": [],
        "failing": set(),
    }
    fake = types.ModuleType("datasets")
    fake.load_dataset = lambda *a, **k: _Split(state["gold"])  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", fake)
    _Hub.named, _Hub.calls, _Hub.commits, _Hub.report_commit = {}, [], [], True
    _Hub.root = tmp_path / "hub"
    for module in (ge, er, gr):
        monkeypatch.setattr(module, "HFHubClient", _Hub)

    async def _engine(
        spec: inference_runner.RunSpec,
        secrets: RunSecrets,
        writer: JsonlProgressWriter | None,
        *,
        rows: list[dict[str, Any]] | None = None,
    ) -> str:
        assert secrets.hf_token_value() == _TOKEN
        if rows is not None:
            return _judge(spec, writer, rows)
        state["order"].append(("generate", spec.model_id))
        state["generated"].append(spec)
        return _generate(spec, writer)

    def _generate(spec: inference_runner.RunSpec, writer: JsonlProgressWriter | None) -> str:
        gold = state["gold"]
        n = len(gold["item_id"])
        scoring = spec.hyperparams.engine != "vllm_chat"
        out: dict[str, list[Any]] = {"custom_id": []}
        assert writer is not None
        writer.emit(ProgressEvent(kind="phase", stage="load_model", message="Loading the model"))
        writer.emit(ProgressEvent(kind="start", stage="run", total_steps=n))
        if scoring:
            column = spec.hyperparams.id_column
            assert column is not None
            out |= {"item_id": [], "input_tokens": [], "overflow": [], "pred": []}
            out |= {f"logit_{label}": [] for label in LABELS}
            for i in range(n):
                over = i == 3
                pred = None if over else _label_for(spec.model_id, i)
                out["custom_id"].append(f"row-{i}")
                out["item_id"].append(str(gold[column][i]))
                out["input_tokens"].append(None if over else 12)
                out["overflow"].append(over)
                out["pred"].append(pred)
                for label in LABELS:
                    out[f"logit_{label}"].append(None if over else (2.0 if label == pred else 0.0))
            tally = {"succeeded": float(n - 1), "failed": 0.0, "overflow": 1.0}
        else:
            out |= {"output": [], "error": []}
            rendered = []
            for i in range(n):
                row = {column: values[i] for column, values in gold.items()}
                rendered.append(
                    inference_runner.render_template(spec.template, row, spec.column_mapping)
                )
                custom = str(gold[spec.id_column][i]) if spec.id_column else f"row-{i}"
                failed = (spec.model_id, i) in state["failing"]
                out["custom_id"].append(custom)
                out["output"].append(None if failed else _answer(spec.model_id, i))
                out["error"].append("generation timed out" if failed else None)
            state.setdefault("rendered", {})[spec.model_id] = rendered
            bad = sum(1 for e in out["error"] if e is not None)
            tally = {"succeeded": float(n - bad), "failed": float(bad)}
        writer.emit(ProgressEvent(kind="step", stage="run", step=n // 2, total_steps=n))
        writer.emit(ProgressEvent(kind="step", stage="run", step=n, total_steps=n, metrics=tally))
        writer.emit(ProgressEvent(kind="phase", stage="push", message="Writing results"))
        # One directory per run id, as the real runner names it; without one, the working
        # directory, which every generated system then shares.
        directory = state["tmp"] / "inference" / (spec.run_id or "shared")
        directory.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pydict(out), str(directory / "results.parquet"))
        manifest = {
            "kind": "scoring" if scoring else "inference",
            "model": {"id": spec.model_id, "commit": spec.model_revision},
            "dataset": {
                "id": spec.dataset_id,
                "config": spec.dataset_config,
                "split": spec.split,
                "requested_revision": spec.dataset_commit_sha,
                "commit": spec.dataset_commit_sha,
            },
        }
        (directory / "manifest.json").write_text(json.dumps(manifest))
        # What a real generation leaves in the working directory, about its own rows.
        (state["tmp"] / "receipt.json").write_text('{"kind": "chat"}')
        (state["tmp"] / "failed_rows.json").write_text("{}")
        writer.emit(
            ProgressEvent(
                kind="end",
                stage="push",
                step=n,
                total_steps=n,
                metrics=tally,
                message=str(directory / "results.parquet"),
            )
        )
        return str(directory / "results.parquet")

    def _judge(
        spec: inference_runner.RunSpec,
        writer: JsonlProgressWriter | None,
        rows: list[dict[str, Any]],
    ) -> str:
        state["order"].append(("judge", spec.model_id))
        state["judge"].append({"spec": spec, "rows": rows})
        assert writer is not None
        writer.emit(ProgressEvent(kind="start", stage="run", total_steps=len(rows)))
        out: dict[str, list[Any]] = {
            "custom_id": [],
            "output": [],
            "error": [],
            "json_valid": [],
            "json_retried": [],
        }
        for index, row in enumerate(rows):
            text = inference_runner.render_template(spec.template, row, spec.column_mapping)
            out["custom_id"].append(f"row-{index}")
            out["output"].append(_judge_reply(text))
            out["error"].append(None)
            out["json_valid"].append(True)
            out["json_retried"].append(False)
        writer.emit(ProgressEvent(kind="step", stage="run", step=len(rows), total_steps=len(rows)))
        writer.emit(ProgressEvent(kind="end", stage="push", step=len(rows)))
        directory = state["tmp"] / "judge"
        directory.mkdir(exist_ok=True)
        pq.write_table(pa.Table.from_pydict(out), str(directory / "results.parquet"))
        (directory / "manifest.json").write_text(
            json.dumps({"model": {"commit": SHA_JUDGE}, "serving": {}, "counts": {}})
        )
        return str(directory / "results.parquet")

    monkeypatch.setattr(inference_runner, "_execute", _engine)
    return state


def _pinned_file(state: dict[str, Any], columns: dict[str, list[Any]], repo: str, sha: str) -> None:
    path = state["tmp"] / f"{repo.replace('/', '_')}.parquet"
    pq.write_table(pa.Table.from_pydict(columns), str(path))
    _Hub.named[(repo, sha, "results.parquet")] = path


def _baseline_predictions(state: dict[str, Any]) -> None:
    gold = state["gold"]
    _pinned_file(
        state,
        {
            "item_id": list(gold["item_id"]),
            "pred": [LABELS[i % 3] if i % 3 else LABELS[(i + 2) % 3] for i in range(_N)],
            "overflow": [False] * _N,
        },
        "u/base",
        SHA_BASE,
    )


def _baseline_outputs(state: dict[str, Any], *, by_id: bool = True) -> None:
    gold = state["gold"]
    columns: dict[str, list[Any]] = {
        "output": [_answer("org/base", i) for i in range(_N)],
        "error": [None] * _N,
    }
    if by_id:
        columns["uid"] = list(gold["item_id"])
    else:
        columns["custom_id"] = [f"row-{i}" for i in range(_N)]
        manifest = state["tmp"] / "base-manifest.json"
        manifest.write_text(
            json.dumps(
                {
                    "dataset": {
                        "id": "u/gold",
                        "config": None,
                        "split": "test",
                        "commit": SHA_GOLD,
                    }
                }
            )
        )
        _Hub.named[("u/base", SHA_BASE, "manifest.json")] = manifest
    _pinned_file(state, columns, "u/base", SHA_BASE)


def _classify(name: str = "candidate", model: str = "org/cand", **extra: Any) -> dict[str, Any]:
    return {
        "name": name,
        "model_id": model,
        "model_revision": SHA_MODEL,
        "template": "{premise}",
        "column_mapping": {"premise": "premise", "hypothesis": "hypothesis"},
        "hyperparams": {
            "engine": "hf_classify",
            "pair_template": "{hypothesis}",
            "label_alias": {"0": "entailment", "1": "contradiction", "2": "neutral"},
            "dtype": "float32",
            **extra,
        },
    }


def _chat(name: str = "candidate", model: str = "org/cand", **extra: Any) -> dict[str, Any]:
    return {
        "name": name,
        "model_id": model,
        "model_revision": SHA_MODEL,
        "template": "Answer the customer: {question}",
        "column_mapping": {"question": "question"},
        "hyperparams": {"max_tokens": 256, **extra},
    }


def _label_settings(**overrides: Any) -> dict[str, Any]:
    settings: dict[str, Any] = {
        "labels": LABELS,
        "gold_column": "label",
        "cluster_column": "group",
        "slice_columns": ["tier"],
        "seed": 20261104,
        "resamples": 200,
        "min_slice_rows": 5,
    }
    return settings | overrides


def _grade_settings(**overrides: Any) -> dict[str, Any]:
    settings: dict[str, Any] = {
        "rubric": {
            "name": "support quality",
            "template": _GRADE_TEMPLATE,
            "criteria": [
                {"id": "policy", "description": "Follows policy.", "scale": "pass_fail"},
                {
                    "id": "helpfulness",
                    "description": "Helpful.",
                    "scale": "ordinal",
                    "min": 1,
                    "max": 5,
                    "pass_at": 4,
                },
            ],
        },
        "judge_model_id": "org/judge",
        "judge_revision": SHA_JUDGE,
        "column_mapping": {"question": "question"},
        "id_column": "item_id",
        "cluster_column": "group",
        "slice_columns": ["tier"],
        "seed": 20261104,
        "resamples": 200,
        "min_slice_rows": 5,
    }
    return settings | overrides


def _spec_body(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "dataset_id": "u/gold",
        "dataset_commit_sha": SHA_GOLD,
        "split": "test",
        "output_repo_id": "u/evals",
        "run_id": "gen1",
    }
    return body | overrides


def _label_spec(
    systems: list[dict[str, Any]] | None = None, **overrides: Any
) -> ge.GenerateEvalSpec:
    systems = systems or [
        {"generate": _classify()},
        {"predictions": {"name": "baseline", "repo_id": "u/base", "commit_sha": SHA_BASE}},
    ]
    return ge.GenerateEvalSpec.model_validate(
        _spec_body(evaluation={"settings": _label_settings(), "systems": systems}, **overrides)
    )


def _grade_spec(
    systems: list[dict[str, Any]] | None = None, settings: dict[str, Any] | None = None
) -> ge.GenerateEvalSpec:
    systems = systems or [
        {"generate": _chat()},
        {
            "outputs": {
                "name": "baseline",
                "repo_id": "u/base",
                "commit_sha": SHA_BASE,
                "id_column": "uid",
            }
        },
    ]
    return ge.GenerateEvalSpec.model_validate(
        _spec_body(grading={"settings": settings or _grade_settings(), "systems": systems})
    )


def _run(
    spec: ge.GenerateEvalSpec, tmp: Path, *, token: str | None = _TOKEN
) -> tuple[str, list[dict[str, Any]]]:
    progress = tmp / "progress.jsonl"
    writer = JsonlProgressWriter(progress)
    secrets = RunSecrets(hf_token=SecretStr(token) if token else None)
    try:
        destination = asyncio.run(ge._execute(spec, secrets, writer))  # pyright: ignore[reportPrivateUsage]
    finally:
        writer.close()
    events = [json.loads(line) for line in progress.read_text().splitlines() if line.strip()]
    return destination, events


def _uploads() -> list[tuple[list[str], str]]:
    return [(c[1][0], c[1][1]) for c in _Hub.calls if c[0] == "upload_files"]


def _metrics(directory: str, run_id: str, tmp: Path) -> dict[str, Any]:
    return json.loads((tmp / "home" / directory / run_id / "metrics.json").read_text())


# ------------------------------------------------------------------ gold labels


def test_a_gold_label_run_generates_pushes_then_scores_at_the_outputs_commit(
    env: dict[str, Any],
) -> None:
    _baseline_predictions(env)
    spec = _label_spec()
    destination, events = _run(spec, env["tmp"])

    outputs_commit, report_commit = _Hub.commits
    assert destination == f"u/evals@{report_commit}"
    # The generated files in one commit, then the report in another, both in the run's repo.
    assert _uploads() == [
        (["outputs/candidate/manifest.json", "outputs/candidate/results.parquet"], "u/evals"),
        (["README.md", "items.parquet", "manifest.json", "metrics.json"], "u/evals"),
    ]
    # The candidate was generated at its pins, over the pinned split, every row, named by the
    # gold id column, and kept on the machine (the run, not the engine, pushes it).
    (generation,) = env["generated"]
    assert (generation.model_id, generation.model_revision) == ("org/cand", SHA_MODEL)
    assert (generation.dataset_id, generation.dataset_commit_sha) == ("u/gold", SHA_GOLD)
    assert generation.hyperparams.id_column == "item_id"
    assert generation.hyperparams.row_limit is None
    assert generation.output_repo_id is None
    # The scorer read the generated file at the commit the outputs push made, and the baseline
    # at its own pin.
    downloads = [c[1] for c in _Hub.calls if c[0] == "download_file"]
    assert ("u/evals", "outputs/candidate/results.parquet", outputs_commit) in downloads
    assert ("u/base", "results.parquet", SHA_BASE) in downloads

    report = _metrics("strata-eval-results", "gen1", env["tmp"])
    assert report["schema"] == "strata.eval.report/v1"
    assert report["model_id"] == "org/cand"
    candidate = report["systems"][0]
    assert (candidate["name"], candidate["repo_id"], candidate["commit"], candidate["path"]) == (
        "candidate",
        "u/evals",
        outputs_commit,
        "outputs/candidate/results.parquet",
    )
    # The overflowed row is the scorer's to count, as for any file a user supplied.
    assert candidate["counts"]["overflow"] == 1
    # The candidate's full-tier read is exactly the scripted predictions, its overflow invalid.
    full = report["slices"][0]["systems"]["candidate"]["full_tier"]
    preds = [None if i == 3 else _label_for("org/cand", i) for i in range(_N)]
    expected = classification_report(env["gold"]["label"], preds, labels=LABELS)
    assert full["accuracy"]["point"] == pytest.approx(expected.accuracy.value)

    # The run's receipt is the scorer's; nothing the generation left in the workdir survives it.
    receipt = json.loads((env["tmp"] / "receipt.json").read_text())
    assert receipt["kind"] == "eval"
    assert receipt["output"] == {"repo_id": "u/evals", "commit_sha": report_commit}
    assert not (env["tmp"] / "failed_rows.json").exists()

    end = events[-1]
    assert end["kind"] == "end"
    assert end["message"] == destination
    assert ge.PIPELINE_PASS_METRIC not in end["metrics"]


def test_scoring_is_exactly_the_scorer_over_the_same_pinned_files(env: dict[str, Any]) -> None:
    """The report equals the evaluation runner's own, run alone on the files the run pushed."""
    _baseline_predictions(env)
    spec = _label_spec()
    _run(spec, env["tmp"])
    outputs_commit = _Hub.commits[0]
    composed = _metrics("strata-eval-results", "gen1", env["tmp"])

    scoring = spec.scoring_spec(outputs_commit)
    assert isinstance(scoring, er.EvalSpec)
    alone = scoring.model_copy(update={"run_id": "alone"})
    asyncio.run(er._execute(alone, RunSecrets(hf_token=SecretStr(_TOKEN)), None))  # pyright: ignore[reportPrivateUsage]
    assert _metrics("strata-eval-results", "alone", env["tmp"]) == composed


def test_two_generated_systems_run_one_after_another_and_both_are_kept(
    env: dict[str, Any],
) -> None:
    """Without a run id both generations write to the same directory; each is kept first."""
    systems = [
        {"generate": _classify()},
        {"generate": {**_classify("second", "org/second"), "model_revision": SHA_MODEL_2}},
    ]
    destination, events = _run(_label_spec(systems, run_id=None), env["tmp"])
    assert destination.startswith("u/evals@")
    assert env["order"] == [("generate", "org/cand"), ("generate", "org/second")]
    (pushed, _), _report = _uploads()
    assert pushed == [
        "outputs/candidate/manifest.json",
        "outputs/candidate/results.parquet",
        "outputs/second/manifest.json",
        "outputs/second/results.parquet",
    ]
    outputs_commit = _Hub.commits[0]
    first = pq.read_table(
        str(_Hub.named[("u/evals", outputs_commit, "outputs/candidate/results.parquet")])
    ).to_pydict()
    second = pq.read_table(
        str(_Hub.named[("u/evals", outputs_commit, "outputs/second/results.parquet")])
    ).to_pydict()
    assert first["pred"][1] == _label_for("org/cand", 1)
    assert second["pred"][1] == _label_for("org/second", 1)
    assert first["pred"] != second["pred"]

    # One start, counted over both systems; generated outputs counted across them.
    starts = [e for e in events if e["kind"] == "start"]
    assert len(starts) == 1
    assert starts[0]["total_steps"] == 2 * _N
    generating = [
        e
        for e in events
        if e["kind"] == "step" and e["metrics"].get(ge.PIPELINE_PASS_METRIC) == ge.GENERATE_PASS
    ]
    assert [e["step"] for e in generating] == [20, 40, 40, 60, 80, 80]
    assert {e["total_steps"] for e in generating} == {2 * _N}
    assert [e["metrics"]["system"] for e in generating] == [1, 1, 1, 2, 2, 2]
    assert generating[2]["metrics"]["overflow"] == 1.0  # the first system's own tally
    assert generating[-1]["metrics"]["generated"] == 2 * _N


def test_progress_tags_each_pass_and_never_walks_a_stage_back(env: dict[str, Any]) -> None:
    _baseline_predictions(env)
    _, events = _run(_label_spec(), env["tmp"])
    tagged = [e for e in events[:-1] if e["kind"] != "error"]
    passes = [e["metrics"][ge.PIPELINE_PASS_METRIC] for e in tagged]
    assert passes == sorted(passes)
    assert set(passes) == {ge.GENERATE_PASS, ge.SCORE_PASS}
    assert len([e for e in events if e["kind"] == "end"]) == 1
    order = [RUN_STAGES.index(e["stage"]) for e in events if e["stage"] is not None]
    assert order == sorted(order)
    # Writing a generated system's results is mid-run; only the report's upload is `push`.
    last_generate = max(i for i, tag in enumerate(passes) if tag == ge.GENERATE_PASS)
    assert all(e["stage"] != "push" for e in tagged[: last_generate + 1])
    assert ge.PIPELINE_PASSES == ("generate", "score")


# ------------------------------------------------------------------ graded


def test_a_graded_run_generates_then_the_judge_grades_at_the_outputs_commit(
    env: dict[str, Any],
) -> None:
    _baseline_outputs(env)
    spec = _grade_spec()
    destination, _ = _run(spec, env["tmp"])
    outputs_commit, report_commit = _Hub.commits
    assert destination == f"u/evals@{report_commit}"
    # Generation first, then the judge: one model at a time.
    assert env["order"] == [("generate", "org/cand"), ("judge", "org/judge")]
    assert ge.models_in_order(spec) == (("org/cand", SHA_MODEL), ("org/judge", SHA_JUDGE))
    (generation,) = env["generated"]
    assert generation.id_column == "item_id"
    assert generation.hyperparams.engine == "vllm_chat"
    assert env["rendered"]["org/cand"][0] == "Answer the customer: synthetic question 0"
    downloads = [c[1] for c in _Hub.calls if c[0] == "download_file"]
    assert ("u/evals", "outputs/candidate/results.parquet", outputs_commit) in downloads

    report = _metrics("strata-grade-results", "gen1", env["tmp"])
    assert report["schema"] == "strata.eval.grades/v1"
    overall = report["slices"][0]
    cand = overall["systems"]["candidate"]
    assert (cand["n"], cand["graded"], cand["coverage"], cand["gate"]) == (_N, _N, 1.0, "resolved")
    assert cand["criteria"]["policy"]["mean"]["point"] == pytest.approx(0.8)
    assert overall["comparisons"][0]["criteria"]["policy"]["delta"]["point"] == pytest.approx(
        0.8 - 0.5
    )
    receipt = json.loads((env["tmp"] / "receipt.json").read_text())
    assert receipt["kind"] == "grade"

    scoring = spec.scoring_spec(outputs_commit)
    assert isinstance(scoring, gr.GradeSpec)
    alone = scoring.model_copy(update={"run_id": "alone"})
    asyncio.run(gr._execute(alone, RunSecrets(hf_token=SecretStr(_TOKEN)), None))  # pyright: ignore[reportPrivateUsage]
    assert _metrics("strata-grade-results", "alone", env["tmp"]) == report


def test_failed_generations_are_unscored_and_a_partial_read_decides_nothing(
    env: dict[str, Any],
) -> None:
    """Positional join, and two failed generations: the grader's output_missing, below full
    coverage, so the read is unresolved, never a pass."""
    _baseline_outputs(env, by_id=False)
    env["failing"] = {("org/cand", 7), ("org/cand", 8)}
    settings = _grade_settings()
    del settings["id_column"]
    spec = _grade_spec(
        systems=[
            {"generate": _chat()},
            {"outputs": {"name": "baseline", "repo_id": "u/base", "commit_sha": SHA_BASE}},
        ],
        settings=settings,
    )
    _, events = _run(spec, env["tmp"])
    (generation,) = env["generated"]
    assert generation.id_column is None
    report = _metrics("strata-grade-results", "gen1", env["tmp"])
    cand = report["slices"][0]["systems"]["candidate"]
    assert cand["graded"] == _N - 2
    assert cand["unscored"]["output_missing"] == 2
    assert cand["coverage"] < 1.0
    assert cand["gate"] == "unresolved"
    assert events[-1]["metrics"]["policy_unresolved"] == 1.0


def test_integer_case_ids_are_refused_before_anything_is_generated(env: dict[str, Any]) -> None:
    _baseline_outputs(env)
    env["gold"]["item_id"] = list(range(_N))
    with pytest.raises(RunError, match="not text"):
        _run(_grade_spec(), env["tmp"])
    assert env["generated"] == []


# ------------------------------------------------------------------ refusals at run time


def test_a_run_without_a_write_token_is_refused_before_generating(env: dict[str, Any]) -> None:
    with pytest.raises(RunError, match="write token"):
        _run(_label_spec(), env["tmp"], token=None)
    assert env["generated"] == []


def test_outputs_that_cannot_be_pinned_are_not_scored(env: dict[str, Any]) -> None:
    _baseline_predictions(env)
    _Hub.report_commit = False
    with pytest.raises(RunError, match="cannot be pinned"):
        _run(_label_spec(), env["tmp"])
    assert not any(c[1][0] == "u/evals" for c in _Hub.calls if c[0] == "download_file")


def test_load_spec_reads_the_inert_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    body = _spec_body(
        evaluation={"settings": _label_settings(), "systems": [{"generate": _classify()}]}
    )
    monkeypatch.setenv("STRATA_RUN_CONFIG", json.dumps(body))
    spec = ge.load_spec()
    assert [g.name for g in spec.generations] == ["candidate"]
    monkeypatch.setenv("STRATA_RUN_CONFIG", json.dumps({**body, "output_repo_id": "bad id"}))
    with pytest.raises(RunError, match="invalid output repo id"):
        ge.load_spec()


# ------------------------------------------------------------------ the spec


def _refused(body: dict[str, Any], match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        ge.GenerateEvalSpec.model_validate(_spec_body(**body))


def test_a_spec_needs_one_scoring_kind_and_a_generated_system() -> None:
    labels = {"settings": _label_settings(), "systems": [{"generate": _classify()}]}
    grading = {"settings": _grade_settings(), "systems": [{"generate": _chat()}]}
    _refused({}, "gold-label evaluation")
    _refused({"evaluation": labels, "grading": grading}, "gold-label evaluation")
    reuse_only = {
        "settings": _label_settings(),
        "systems": [{"predictions": {"name": "c", "repo_id": "u/c", "commit_sha": SHA_CAND}}],
    }
    _refused({"evaluation": reuse_only}, "no system is generated")
    both = {
        "generate": _classify(),
        "predictions": {"name": "c", "repo_id": "u/c", "commit_sha": SHA_CAND},
    }
    _refused({"evaluation": {**labels, "systems": [both]}}, "either generated")
    _refused({"evaluation": {**labels, "systems": [{}]}}, "either generated")


def test_each_kind_generates_with_its_own_engine() -> None:
    _refused(
        {"evaluation": {"settings": _label_settings(), "systems": [{"generate": _chat()}]}},
        "scoring engine",
    )
    _refused(
        {"grading": {"settings": _grade_settings(), "systems": [{"generate": _classify()}]}},
        "chat engine",
    )


@pytest.mark.parametrize(
    ("kind", "system", "match"),
    [
        ("evaluation", _classify(row_limit=10), "row_limit"),
        ("evaluation", _classify(id_column="item_id"), "id_column"),
        ("grading", _chat(n=1), "'n'"),
        ("grading", _chat(row_limit=5), "row_limit"),
    ],
)
def test_the_run_owns_row_limits_samples_and_ids(
    kind: str, system: dict[str, Any], match: str
) -> None:
    settings = _label_settings() if kind == "evaluation" else _grade_settings()
    _refused({kind: {"settings": settings, "systems": [{"generate": system}]}}, match)


def test_settings_carry_no_systems_and_the_scorer_validates_them() -> None:
    _refused(
        {
            "evaluation": {
                "settings": {**_label_settings(), "compare_to": []},
                "systems": [{"generate": _classify()}],
            }
        },
        "systems are listed in systems",
    )
    _refused(
        {
            "grading": {
                "settings": {**_grade_settings(), "outputs": []},
                "systems": [{"generate": _chat()}],
            }
        },
        "systems are listed in systems",
    )
    # The evaluation runner's own rule, reached through the completed settings.
    _refused(
        {
            "evaluation": {
                "settings": _label_settings(labels=["entailment", "entailment"]),
                "systems": [{"generate": _classify()}],
            }
        },
        "labels must be unique",
    )
    # The grader's own rule: with a gold id column, a reused file must name its own.
    _refused(
        {
            "grading": {
                "settings": _grade_settings(),
                "systems": [
                    {"generate": _chat()},
                    {"outputs": {"name": "b", "repo_id": "u/b", "commit_sha": SHA_BASE}},
                ],
            }
        },
        "need an id_column",
    )


def test_a_generation_is_held_to_the_batch_runners_own_spec() -> None:
    _refused(
        {
            "evaluation": {
                "settings": _label_settings(),
                "systems": [{"generate": {**_classify(), "model_revision": "main"}}],
            }
        },
        "model_revision must be a full",
    )
    _refused(
        {
            "grading": {
                "settings": _grade_settings(),
                "systems": [{"generate": {**_chat(), "column_mapping": {}}}],
            }
        },
        "no column_mapping entry",
    )
    _refused(
        {
            "grading": {
                "settings": _grade_settings(),
                "systems": [{"generate": {**_chat(), "template": ""}}],
            }
        },
        "a template or a prompt build",
    )
    _refused(
        {
            "evaluation": {
                "settings": _label_settings(),
                "systems": [
                    {"generate": _classify()},
                    {"generate": _classify()},
                ],
            }
        },
        "distinct name",
    )
    _refused({"dataset_commit_sha": "main"}, "dataset_commit_sha must be a full")


def test_generated_outputs_carry_no_human_scores_to_agree_with() -> None:
    settings = _grade_settings()
    settings["rubric"]["criteria"][0]["gold_column"] = "human_policy"
    _refused({"grading": {"settings": settings, "systems": [{"generate": _chat()}]}}, "gold_column")


def test_the_existing_specs_take_nothing_new() -> None:
    """The scorers' and the batch runner's specs are unchanged: a generate key is still unknown."""
    with pytest.raises(ValidationError, match="Extra inputs"):
        er.EvalSettings.model_validate(
            {
                **_label_settings(),
                "predictions": {"generate": _classify()},
            }
        )
    with pytest.raises(ValidationError, match="Extra inputs"):
        gr.GradeSpec.model_validate(
            {
                **_spec_body(),
                "grading": {**_grade_settings(), "outputs": [{"generate": _chat()}]},
            }
        )
    with pytest.raises(ValidationError):
        er.EvalSpec.model_validate({**_spec_body(), "evaluation": _label_settings()})
