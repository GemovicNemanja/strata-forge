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
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pydantic import SecretStr, ValidationError

from strata_forge.metrics.classification import classification_report
from strata_forge.pipelines import _scoring, inference_runner
from strata_forge.pipelines import eval_runner as er
from strata_forge.pipelines import generate_eval_runner as ge
from strata_forge.pipelines import grade_runner as gr
from strata_forge.pipelines._common import LEGACY_TOKEN_ENV, RunError, RunSecrets
from strata_forge.training.progress import RUN_STAGES, JsonlProgressWriter, ProgressEvent

if TYPE_CHECKING:
    from collections.abc import Iterator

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

    def __iter__(self) -> Iterator[dict[str, Any]]:
        names = list(self._columns)
        for i in range(len(self)):
            yield {name: self._columns[name][i] for name in names}


class _Table:
    """``datasets.Dataset`` as the batch runner writes its results: rows to one parquet file."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    @classmethod
    def from_list(cls, rows: list[dict[str, Any]]) -> _Table:
        return cls(rows)

    def to_parquet(self, path: str) -> None:
        pq.write_table(pa.Table.from_pylist(self._rows), path)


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


class _Scorer:
    """The scoring engine below the batch runner's real scoring path: it measures, scores and
    describes rows as the classifier does, from the scripted labels."""

    max_length = 64

    def __init__(self, model: str, *, too_long: bool) -> None:
        self._model = model
        self._too_long = too_long

    def lengths(self, inputs: Any) -> list[int | None]:
        n = len(inputs.texts)
        return [1000 if self._too_long or i == 3 else 12 for i in range(n)]

    def score(self, inputs: Any, batch: Any) -> list[list[float]]:
        del inputs
        return [
            [2.0 if label == _label_for(self._model, i) else 0.0 for label in LABELS] for i in batch
        ]

    def result_rows(self, lengths: Any, values: Any, inputs: Any) -> list[dict[str, Any]]:
        return _scoring.result_rows(lengths, values, LABELS, inputs)

    def manifest(
        self,
        spec: inference_runner.RunSpec,
        rows: Any,
        *,
        model_commit: str | None,
        dataset_commit: str | None,
        batches: Any,
    ) -> dict[str, Any]:
        del rows, batches
        return {
            "schema": "strata.run.manifest/v1",
            "kind": "scoring",
            "model": {"id": spec.model_id, "commit": model_commit},
            "dataset": {
                "id": spec.dataset_id,
                "config": spec.dataset_config,
                "split": spec.split,
                "requested_revision": spec.dataset_commit_sha,
                "commit": dataset_commit,
            },
        }


def _serve(model: str, dtypes: dict[str, str]) -> str | None:
    """What a chat run's model server leaves in the working directory: its start-up line, appended
    to the log every server shares there (as the local backend tees it), and the dtype the run
    then reads back from that log with the batch runner's own reader."""
    with (Path.cwd() / "serve.stdout.log").open("a") as log:
        log.write(f"INFO config: model={model} dtype=torch.{dtypes.get(model, 'bfloat16')}\n")
    (Path.cwd() / "serve.stderr.log").open("a").close()
    return inference_runner._served_dtype(Path.cwd())  # pyright: ignore[reportPrivateUsage]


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
        "too_long": False,
        "dtypes": {},
        "served": {},
    }
    fake = types.ModuleType("datasets")
    fake.load_dataset = lambda *a, **k: _Split(state["gold"])  # type: ignore[attr-defined]
    fake.Dataset = _Table  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", fake)
    _Hub.named, _Hub.calls, _Hub.commits, _Hub.report_commit = {}, [], [], True
    _Hub.root = tmp_path / "hub"
    for module in (ge, er, gr):
        monkeypatch.setattr(module, "HFHubClient", _Hub)
    # No accelerator to read: nothing to wait for between models unless a test says otherwise.
    monkeypatch.setattr(ge, "_memory_in_use", lambda: None)

    real_execute = inference_runner._execute  # pyright: ignore[reportPrivateUsage]

    async def _fetch_model(spec: inference_runner.RunSpec, *_: Any) -> Path:
        snapshot = tmp_path / "models" / spec.model_id.replace("/", "__")
        snapshot.mkdir(parents=True, exist_ok=True)
        return snapshot

    def _load_scorer(snapshot: Path, hp: Any) -> _Scorer:
        del hp
        return _Scorer(snapshot.name.replace("__", "/"), too_long=state["too_long"])

    monkeypatch.setattr(inference_runner, "_fetch_model", _fetch_model)
    monkeypatch.setattr(inference_runner, "_load_scorer", _load_scorer)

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
        if spec.hyperparams.engine != "vllm_chat":
            # The batch runner's real scoring path, with only the model download and the engine
            # replaced: its rows, results, manifest, receipt and failures are its own.
            return await real_execute(spec, secrets, writer)
        return _generate(spec, writer)

    def _generate(spec: inference_runner.RunSpec, writer: JsonlProgressWriter | None) -> str:
        gold = state["gold"]
        n = len(gold["item_id"])
        out: dict[str, list[Any]] = {"custom_id": [], "output": [], "error": []}
        assert writer is not None
        writer.emit(ProgressEvent(kind="phase", stage="load_model", message="Loading the model"))
        writer.emit(ProgressEvent(kind="start", stage="run", total_steps=n))
        served = _serve(spec.model_id, state["dtypes"])
        state["served"][spec.model_id] = served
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
            "kind": "inference",
            "model": {"id": spec.model_id, "commit": spec.model_revision},
            "dataset": {
                "id": spec.dataset_id,
                "config": spec.dataset_config,
                "split": spec.split,
                "requested_revision": spec.dataset_commit_sha,
                "commit": spec.dataset_commit_sha,
            },
            "serving": {"dtype": {"served": served}},
        }
        (directory / "manifest.json").write_text(json.dumps(manifest))
        # What a real chat run leaves in the working directory, about its own rows.
        (Path.cwd() / "receipt.json").write_text('{"kind": "chat"}')
        (Path.cwd() / "failed_rows.json").write_text("{}")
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
        if not n - bad:
            msg = "the run produced no usable output"
            raise RunError(msg)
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
        served = _serve(spec.model_id, state["dtypes"])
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
            json.dumps(
                {
                    "model": {"commit": SHA_JUDGE},
                    "serving": {"dtype": {"served": served}},
                    "counts": {},
                }
            )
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
    # The batch runner's own steps (one per batch of 16, its overflow counted from the start),
    # then each system's tally, counted across both systems.
    assert [e["step"] for e in generating] == [17, 33, 40, 40, 57, 73, 80, 80]
    assert {e["total_steps"] for e in generating} == {2 * _N}
    assert [e["metrics"]["system"] for e in generating] == [1, 1, 1, 1, 2, 2, 2, 2]
    assert generating[3]["metrics"]["overflow"] == 1.0  # the first system's own tally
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
    loads = ge.models_in_order(spec)
    assert [(m.role, m.system, m.model_id, m.commit, m.engine) for m in loads] == [
        ("generate", "candidate", "org/cand", SHA_MODEL, "vllm_chat"),
        ("judge", None, "org/judge", SHA_JUDGE, "vllm_chat"),
    ]
    assert [(m.dtype, m.tensor_parallel_size) for m in loads] == [(None, 1), (None, 1)]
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


# ------------------------------------------------------------------ one model at a time


def _two_graded_systems() -> list[dict[str, Any]]:
    return [
        {"generate": _chat()},
        {"generate": {**_chat("second", "org/second"), "model_revision": SHA_MODEL_2}},
    ]


def test_every_model_server_reads_only_its_own_log(env: dict[str, Any]) -> None:
    """Each server appends to the same two logs in the working directory and the run reads the
    first dtype line there, so without setting them aside the judge would be recorded as served
    in the candidate's dtype."""
    env["dtypes"] = {"org/cand": "float16", "org/second": "float32", "org/judge": "bfloat16"}
    _run(_grade_spec(systems=_two_graded_systems()), env["tmp"])
    assert env["served"] == {"org/cand": "float16", "org/second": "float32"}
    report = _metrics("strata-grade-results", "gen1", env["tmp"])
    assert report["judge"]["serving"]["dtype"]["served"] == "bfloat16"
    # Each generated system's manifest, as pushed, records its own server.
    outputs_commit = _Hub.commits[0]
    for name, dtype in (("candidate", "float16"), ("second", "float32")):
        path = _Hub.named[("u/evals", outputs_commit, f"outputs/{name}/manifest.json")]
        assert json.loads(path.read_text())["serving"]["dtype"]["served"] == dtype
        logs = env["tmp"] / "home" / "strata-generate-eval" / "gen1" / "logs" / name
        assert f"dtype=torch.{dtype}" in (logs / "serve.stdout.log").read_text()


@pytest.mark.parametrize("chat", [False, True])
def test_a_failed_generation_leaves_no_evidence_of_its_own_as_the_runs(
    env: dict[str, Any], chat: bool
) -> None:
    """The batch runner writes its receipt (and a chat run its failed rows) before it fails; the
    working directory must not offer them as this run's."""
    if chat:
        env["failing"] = {("org/cand", i) for i in range(_N)}
        spec = _grade_spec()
        _baseline_outputs(env)
    else:
        env["too_long"] = True  # every row over the limit: the real scoring path refuses the run
        spec = _label_spec()
        _baseline_predictions(env)
    with pytest.raises(RunError):
        _run(spec, env["tmp"])
    assert not (env["tmp"] / "receipt.json").exists()
    assert not (env["tmp"] / "failed_rows.json").exists()
    assert not (env["tmp"] / "serve.stdout.log").exists()
    assert _Hub.commits == []


def _readings(monkeypatch: pytest.MonkeyPatch, values: list[float | None]) -> list[float | None]:
    seen: list[float | None] = []

    def _read() -> float | None:
        value = values[min(len(seen), len(values) - 1)]
        seen.append(value)
        return value

    monkeypatch.setattr(ge, "_memory_in_use", _read)
    monkeypatch.setattr(ge, "_RELEASE_TIMEOUT_S", 0.05)
    monkeypatch.setattr(ge, "_RELEASE_POLL_S", 0.001)
    return seen


def _phases(events: list[dict[str, Any]]) -> list[str]:
    return [e["message"] for e in events if e["kind"] == "phase"]


def test_the_next_model_waits_for_the_last_servers_memory_from_just_before_it_loaded(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The first server: 1000 MB before it loads, held for two looks, then back. The second
    # server's baseline is taken again just before it loads (a co-tenant now holds 20 GB more),
    # and the run waits only for what that server held.
    seen = _readings(monkeypatch, [1000.0, 30000.0, 30000.0, 1500.0, 21000.0, 21500.0])
    _, events = _run(_grade_spec(systems=_two_graded_systems()), env["tmp"])
    assert env["order"] == [
        ("generate", "org/cand"),
        ("generate", "org/second"),
        ("judge", "org/judge"),
    ]
    assert seen == [1000.0, 30000.0, 30000.0, 1500.0, 21000.0, 21500.0]
    assert not any(m.startswith("Warning") for m in _phases(events))


def test_memory_that_never_comes_back_warns_and_the_next_server_decides(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Holding the run would discard everything generated; the next model server checks its own
    memory as it starts, so the run warns and goes on."""
    _readings(monkeypatch, [1000.0, 30000.0])
    _baseline_outputs(env)
    destination, events = _run(_grade_spec(), env["tmp"])
    assert destination.startswith("u/evals@")
    assert env["order"] == [("generate", "org/cand"), ("judge", "org/judge")]
    warnings = [m for m in _phases(events) if m.startswith("Warning")]
    assert len(warnings) == 1
    assert "candidate's model server" in warnings[0]


def test_an_in_process_scorer_is_never_waited_on(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scoring engine runs in this process and holds a CUDA context while it lives: its memory
    is released in-process, and comparing against it would only make a valid run wait."""
    seen = _readings(monkeypatch, [1000.0, 30000.0])
    systems = [
        {"generate": _classify()},
        {"generate": {**_classify("second", "org/second"), "model_revision": SHA_MODEL_2}},
    ]
    _run(_label_spec(systems), env["tmp"])
    assert seen == []


def test_memory_is_read_on_the_runs_own_gpus_only(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    answers = {"value": "1000\n2000\n"}

    def _smi(args: list[str]) -> str | None:
        calls.append(args)
        return answers["value"]

    monkeypatch.setattr(ge, "_nvidia_smi", _smi)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    assert ge._memory_in_use() == 3000.0  # pyright: ignore[reportPrivateUsage]
    assert calls[-1][0] == "--id=2,3"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "MIG-4f1c2a3b-0000-1111-2222-333344445555")
    ge._memory_in_use()  # pyright: ignore[reportPrivateUsage]
    assert calls[-1][0] == "--id=MIG-4f1c2a3b-0000-1111-2222-333344445555"
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    ge._memory_in_use()  # pyright: ignore[reportPrivateUsage]
    assert not calls[-1][0].startswith("--id")
    # No GPU for this run, or a name nvidia-smi would not take: unknown, and nothing is asked.
    asked = len(calls)
    for visible in ("", "-1", "0;rm"):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
        assert ge._memory_in_use() is None  # pyright: ignore[reportPrivateUsage]
    assert len(calls) == asked
    # A GPU that does not report its memory makes the whole reading unknown, never a smaller sum.
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    answers["value"] = "1000\n[N/A]\n"
    assert ge._memory_in_use() is None  # pyright: ignore[reportPrivateUsage]
    answers["value"] = ""
    assert ge._memory_in_use() is None  # pyright: ignore[reportPrivateUsage]


def test_a_log_that_cannot_be_moved_never_fails_the_run_or_hides_its_error(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    def _full(*_: Any, **__: Any) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(ge.shutil, "move", _full)
    _baseline_outputs(env)
    destination, _ = _run(_grade_spec(), env["tmp"])
    assert destination.startswith("u/evals@")
    env["failing"] = {("org/cand", i) for i in range(_N)}
    _Hub.commits.clear()
    with pytest.raises(RunError, match="no usable output"):
        _run(_grade_spec(), env["tmp"])


# ------------------------------------------------------------------ labels a run can read


def _label_refused(system: dict[str, Any], match: str, **settings: Any) -> None:
    _refused(
        {
            "evaluation": {
                "settings": _label_settings(**settings),
                "systems": [{"generate": system}],
            }
        },
        match,
    )


def test_generated_labels_must_be_declared_labels() -> None:
    renamed = _classify()
    renamed["hyperparams"]["label_alias"] = {"0": "ENT", "1": "contradiction", "2": "neutral"}
    _label_refused(renamed, r"does not declare.*\['ENT'\]")
    # label_aliases spell it as declared: accepted.
    ge.GenerateEvalSpec.model_validate(
        _spec_body(
            evaluation={
                "settings": _label_settings(),
                "systems": [{"generate": {**renamed, "label_aliases": {"ENT": "entailment"}}}],
            }
        )
    )
    tokens = {
        **_classify(),
        "hyperparams": {
            "engine": "hf_label_logits",
            "dtype": "float32",
            "label_tokens": [
                {"label": "yes", "token": " yes"},
                {"label": "no", "token": " no"},
            ],
        },
    }
    _label_refused(tokens, r"does not declare.*\['no', 'yes'\]")


def test_a_calibrated_read_needs_a_logit_column_for_every_declared_label() -> None:
    calibration = {"calibration": {"fit_column": "tier", "fit_value": "easy"}}
    excluded = _classify()
    excluded["hyperparams"]["label_alias"] = {"0": "entailment", "1": "contradiction", "2": None}
    _label_refused(excluded, r"no logit column.*\['neutral'\]", **calibration)
    # The same system without calibration is admitted: its neutral rows are simply never predicted.
    ge.GenerateEvalSpec.model_validate(
        _spec_body(evaluation={"settings": _label_settings(), "systems": [{"generate": excluded}]})
    )
    _label_refused(
        _classify(),
        "writes its logits as logit_",
        calibration={"logit_prefix": "score_"},
    )
