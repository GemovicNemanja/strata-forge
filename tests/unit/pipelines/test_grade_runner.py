"""The LLM grader, end to end over synthetic pinned files and a scripted judge.

The Hub client, ``datasets`` and the judge's chat run are replaced by local stand-ins; the spec,
the joins, the judge rows, the reading of the judge's results, the metrics, the agreement, the
items file, the manifest and the push are the runner's own code. The scripted judge answers
from the output text alone, so every expected score is known.
"""

from __future__ import annotations

import asyncio
import json
import sys
import types
from typing import TYPE_CHECKING, Any, ClassVar

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError

from strata_forge.metrics.cluster_bootstrap import cluster_mean_bootstrap
from strata_forge.metrics.judge_agreement import judge_agreement
from strata_forge.pipelines import grade_runner as gr
from strata_forge.pipelines import inference_runner
from strata_forge.pipelines._common import LEGACY_TOKEN_ENV, RunError, RunSecrets
from strata_forge.training.progress import JsonlProgressWriter

if TYPE_CHECKING:
    from pathlib import Path

SHA_GOLD = "a" * 40
SHA_CAND = "b" * 40
SHA_BASE = "c" * 40
SHA_JUDGE = "d" * 40
_TOKEN = "hf_secretwritetoken1234567890"
_N = 40
_TEMPLATE = "Question: {question}\nAnswer: {output}\nGrade it on:\n{criteria}"


def _gold() -> dict[str, list[Any]]:
    return {
        "uid": [f"q-{i:03d}" for i in range(_N)],
        "question": [f"synthetic question {i}" for i in range(_N)],
        "group": [f"g-{i // 2:03d}" for i in range(_N)],
        "tier": ["easy" if i % 4 else "hard" for i in range(_N)],
    }


def _answer(i: int, good: bool) -> str:
    # The scripted judge reads the verdict and the score from the text itself.
    return f"answer {i} {'GOOD' if good else 'BAD'} score={3 + (i % 3) if good else 1}"


def _outputs(good_every: int, *, missing: tuple[int, ...] = ()) -> dict[str, list[Any]]:
    return {
        "uid": [f"q-{i:03d}" for i in range(_N)],
        "output": [None if i in missing else _answer(i, i % good_every != 0) for i in range(_N)],
        "error": ["boom" if i in missing else None for i in range(_N)],
        "human_policy": [bool(i % good_every != 0) if i < 20 else None for i in range(_N)],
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
    named: ClassVar[dict[tuple[str, str, str], Path]] = {}
    calls: ClassVar[list[tuple[str, Any]]] = []

    def __init__(self, token: Any = None) -> None:
        _Hub.calls.append(("init", token))

    async def download_file(self, repo_id: str, filename: str, **kwargs: Any) -> Path:
        return _Hub.named[(repo_id, kwargs["revision"], filename)]

    async def create_repo(self, repo_id: str, **kwargs: Any) -> None:
        _Hub.calls.append(("create_repo", (repo_id, kwargs)))

    async def is_private(self, repo_id: str, **kwargs: Any) -> bool:
        del repo_id, kwargs
        return True

    async def upload_files(self, files: Any, repo_id: str, **kwargs: Any) -> str:
        _Hub.calls.append(("upload_files", (sorted(dict(files)), repo_id)))
        return "e" * 40


def _scripted_reply(text: str, mode: str) -> tuple[str | None, str | None, bool | None]:
    """(output, error, json_valid) for one judge row."""
    if mode == "error" and "answer 7 " in text:
        return None, "judge timeout", None
    if mode == "invalid" and "answer 8 " in text:
        return "{not json", None, False
    good = "GOOD" in text
    score = int(text.split("score=")[1].split()[0])
    reply: dict[str, Any] = {
        "rationale": f"the answer is {'fine' if good else 'wrong'}",
        "scores": {"policy": good, "helpfulness": score},
    }
    if "needs_review (" in text and mode != "no_mark":
        # The rubric asks for a mark. Case 10: both answers are bad and both are marked. Case 12:
        # only the baseline's answer is bad and marked. "baseline_mark" marks case 12 alone.
        marked = (
            ("answer 12 BAD",) if mode == "baseline_mark" else ("answer 10 BAD", "answer 12 BAD")
        )
        reply["needs_review"] = any(m in text for m in marked)
    return json.dumps(reply), None, True


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    monkeypatch.delenv("FORGE_SECRETS_FILE", raising=False)
    monkeypatch.delenv(LEGACY_TOKEN_ENV, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    state: dict[str, Any] = {"gold": _gold(), "tmp": tmp_path, "judge_mode": "ok", "judge": []}
    fake = types.ModuleType("datasets")
    fake.load_dataset = lambda *a, **k: _Split(state["gold"])  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", fake)
    _Hub.named, _Hub.calls = {}, []
    monkeypatch.setattr(gr, "HFHubClient", _Hub)

    async def _judge(spec: Any, secrets: Any, writer: Any, *, rows: list[dict[str, Any]]) -> str:
        state["judge"].append({"spec": spec, "rows": rows})
        rendered = [
            inference_runner.render_template(spec.template, row, spec.column_mapping)
            for row in rows
        ]
        state["rendered"] = rendered
        out = {"custom_id": [], "output": [], "error": [], "json_valid": [], "json_retried": []}
        for index, text in enumerate(rendered):
            output, error, valid = _scripted_reply(text, state["judge_mode"])
            out["custom_id"].append(f"row-{index}")
            out["output"].append(output)
            out["error"].append(error)
            out["json_valid"].append(valid)
            out["json_retried"].append(valid is False)
        directory = tmp_path / "judge"
        directory.mkdir(exist_ok=True)
        pq.write_table(pa.Table.from_pydict(out), str(directory / "results.parquet"))
        (directory / "manifest.json").write_text(
            json.dumps(
                {
                    "model": {"commit": SHA_JUDGE},
                    "serving": {"dtype": "bf16"},
                    "counts": {"rows": len(rows)},
                }
            )
        )
        return str(directory / "results.parquet")

    monkeypatch.setattr(inference_runner, "_execute", _judge)
    state["cand"] = _outputs(5)
    state["base"] = _outputs(2)
    return state


def _write(state: dict[str, Any]) -> None:
    for name, repo, sha in (("cand", "u/cand", SHA_CAND), ("base", "u/base", SHA_BASE)):
        path = state["tmp"] / f"{name}.parquet"
        pq.write_table(pa.Table.from_pydict(state[name]), str(path))
        _Hub.named[(repo, sha, "results.parquet")] = path


def _settings(**overrides: Any) -> dict[str, Any]:
    settings: dict[str, Any] = {
        "rubric": {
            "name": "support quality",
            "template": _TEMPLATE,
            "criteria": [
                {
                    "id": "policy",
                    "description": "Follows policy.",
                    "scale": "pass_fail",
                    "gold_column": "human_policy",
                },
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
        "outputs": [
            {"name": "candidate", "repo_id": "u/cand", "commit_sha": SHA_CAND, "id_column": "uid"},
            {"name": "baseline", "repo_id": "u/base", "commit_sha": SHA_BASE, "id_column": "uid"},
        ],
        "id_column": "uid",
        "cluster_column": "group",
        "slice_columns": ["tier"],
        "seed": 20261104,
        "resamples": 200,
        "min_slice_rows": 20,
    }
    return settings | overrides


def _spec(**overrides: Any) -> gr.GradeSpec:
    return gr.GradeSpec.model_validate(
        {
            "dataset_id": "u/gold",
            "dataset_commit_sha": SHA_GOLD,
            "split": "test",
            "grading": _settings(**overrides),
            "output_repo_id": "u/grades",
            "run_id": "grade1",
        }
    )


def _run(
    spec: gr.GradeSpec, tmp: Path, *, token: str | None = _TOKEN
) -> tuple[str, list[dict[str, Any]]]:
    from pydantic import SecretStr

    progress = tmp / "progress.jsonl"
    writer = JsonlProgressWriter(progress)
    secrets = RunSecrets(hf_token=SecretStr(token) if token else None)
    try:
        destination = asyncio.run(gr._execute(spec, secrets, writer))  # pyright: ignore[reportPrivateUsage]
    finally:
        writer.close()
    events = [json.loads(line) for line in progress.read_text().splitlines() if line.strip()]
    return destination, events


def _outdir(state: dict[str, Any]) -> Path:
    return state["tmp"] / "home" / "strata-grade-results" / "grade1"


# ------------------------------------------------------------------ the run


def test_a_graded_run_scores_aggregates_and_pushes_one_commit(env: dict[str, Any]) -> None:
    _write(env)
    destination, events = _run(_spec(), env["tmp"])
    assert destination == f"u/grades@{'e' * 40}"
    # The grading run's own receipt, over the judge's chat receipt, naming the commit it pushed;
    # the judge's failed-row record (the judge's rows, not this run's) is removed.
    receipt = json.loads((env["tmp"] / "receipt.json").read_text())
    assert receipt["kind"] == "grade"
    assert receipt["output"] == {"repo_id": "u/grades", "commit_sha": "e" * 40}
    assert receipt["dataset"]["commit"] == SHA_GOLD
    assert not (env["tmp"] / "failed_rows.json").exists()
    uploads = [c for c in _Hub.calls if c[0] == "upload_files"]
    assert uploads == [
        (
            "upload_files",
            (
                [
                    "README.md",
                    "items.parquet",
                    "manifest.json",
                    "metrics.json",
                    "rationales.parquet",
                ],
                "u/grades",
            ),
        )
    ]
    # One judge row per (case, system): every case had an output from both.
    (judge,) = env["judge"]
    assert len(judge["rows"]) == 2 * _N
    assert judge["spec"].model_id == "org/judge"
    assert judge["spec"].model_revision == SHA_JUDGE
    assert judge["spec"].hyperparams.temperature == 0.0
    assert judge["spec"].hyperparams.guided_json["required"] == ["rationale", "scores"]
    # The rubric was rendered over the gold question, the output and the criteria list.
    assert env["rendered"][0].startswith("Question: synthetic question 0\nAnswer: answer 0 BAD")
    assert "1. policy (true if it passes" in env["rendered"][0]

    report = json.loads((_outdir(env) / "metrics.json").read_text())
    assert report["schema"] == "strata.eval.grades/v1"
    assert report["judge"]["commit"] == SHA_JUDGE
    assert report["tier_rule"] is None
    overall = report["slices"][0]
    cand = overall["systems"]["candidate"]
    assert (cand["n"], cand["graded"], cand["coverage"], cand["gate"]) == (_N, _N, 1.0, "resolved")
    # Candidate fails every 5th case: pass rate 32/40, matching a direct cluster bootstrap.
    passes = [float(i % 5 != 0) for i in range(_N)]
    expected = cluster_mean_bootstrap(
        passes, clusters=[f"g-{i // 2:03d}" for i in range(_N)], seed=20261104, resamples=200
    ).interval
    assert cand["criteria"]["policy"]["mean"]["point"] == pytest.approx(0.8)
    assert cand["criteria"]["policy"]["mean"]["lower"] == expected.lower
    assert cand["criteria"]["policy"]["pass_rate"] is None
    assert cand["criteria"]["helpfulness"]["pass_rate"] is not None

    (comparison,) = overall["comparisons"]
    assert (comparison["baseline"], comparison["n"], comparison["gate"]) == (
        "baseline",
        _N,
        "resolved",
    )
    moves = comparison["criteria"]["policy"]["transitions"]
    # Baseline fails every 2nd case, candidate every 5th.
    assert moves["fail_to_pass"] == sum(1 for i in range(_N) if i % 2 == 0 and i % 5 != 0)
    assert moves["pass_to_fail"] == sum(1 for i in range(_N) if i % 2 != 0 and i % 5 == 0)
    assert comparison["criteria"]["policy"]["delta"]["point"] == pytest.approx(0.8 - 0.5)

    hard = next(s for s in report["slices"] if s["value"] == "hard")
    assert (hard["n"], hard["diagnostic"]) == (10, True)

    # Agreement with the human gold on the first 20 cases.
    agreement = report["agreement"]["candidate"]["policy"]
    gold = [int(i % 5 != 0) for i in range(20)]
    assert agreement["n"] == 20
    assert agreement["n_gold"] == 20
    assert (
        agreement["percent_agreement"]
        == judge_agreement(gold, gold, values=[0, 1], scale="pass_fail").percent_agreement
    )

    end = events[-1]
    assert end["kind"] == "end"
    assert end["metrics"]["policy"] == pytest.approx(0.8)
    assert end["metrics"]["coverage"] == 1.0
    assert end["metrics"]["agreement_policy"] == 1.0
    assert "delta_policy__baseline" in end["metrics"]
    assert len(end["metrics"]) <= 64
    # The judge's own start/end never reach this run's stream.
    assert [e["kind"] for e in events].count("end") == 1


def test_items_hold_statuses_and_scores_and_rationales_live_apart(env: dict[str, Any]) -> None:
    _write(env)
    _run(_spec(), env["tmp"])
    items = pq.read_table(str(_outdir(env) / "items.parquet")).to_pylist()
    assert len(items) == _N
    first = items[0]
    assert first["item_id"] == "q-000"
    assert first["status__candidate"] == "graded"
    assert first["score__policy__candidate"] == 0
    assert first["score__helpfulness__candidate"] == 1
    assert first["gold__policy__candidate"] == 0
    assert first["cluster"] == "g-000"
    flat = json.dumps(items)
    assert "synthetic question" not in flat
    assert "answer 0" not in flat
    assert "the answer is" not in flat
    assert not any(key.startswith("rationale") for key in first)
    rationales = pq.read_table(str(_outdir(env) / "rationales.parquet")).to_pylist()
    assert len(rationales) == 2 * _N
    assert rationales[0] == {
        "item_id": "q-000",
        "system": "candidate",
        "rationale": "the answer is wrong",
    }


def test_unscored_cases_stay_visible_and_never_pass(env: dict[str, Any]) -> None:
    env["cand"] = _outputs(5, missing=(3,))
    env["judge_mode"] = "error"
    _write(env)
    _run(_spec(), env["tmp"])
    report = json.loads((_outdir(env) / "metrics.json").read_text())
    cand = report["slices"][0]["systems"]["candidate"]
    assert cand["unscored"] == {"output_missing": 1, "judge_error": 1, "judge_invalid": 0}
    assert cand["graded"] == _N - 2
    assert cand["gate"] == "unresolved"
    graded = [i for i in range(_N) if i not in (3, 7)]
    assert cand["criteria"]["policy"]["mean"]["point"] == pytest.approx(
        sum(1 for i in graded if i % 5 != 0) / len(graded)
    )
    items = pq.read_table(str(_outdir(env) / "items.parquet")).to_pylist()
    assert items[3]["status__candidate"] == "output_missing"
    assert items[7]["status__candidate"] == "judge_error"
    assert items[7]["score__policy__candidate"] is None
    # A read over part of the cases carries no bounds and is marked unresolved, deltas too.
    headline = json.loads((env["tmp"] / "progress.jsonl").read_text().splitlines()[-1])["metrics"]
    assert "policy_lower" not in headline
    assert headline["policy_unresolved"] == 1.0
    assert headline["delta_policy_unresolved__baseline"] == 1.0


def test_an_invalid_judge_reply_is_unscored(env: dict[str, Any]) -> None:
    env["judge_mode"] = "invalid"
    _write(env)
    _run(_spec(), env["tmp"])
    report = json.loads((_outdir(env) / "metrics.json").read_text())
    assert report["slices"][0]["systems"]["candidate"]["unscored"]["judge_invalid"] == 1


# ------------------------------------------------------------------ joining by position


def _positional(env: dict[str, Any], manifest: dict[str, Any] | None) -> gr.GradeSpec:
    for name, repo, sha in (("cand", "u/cand", SHA_CAND),):
        data = dict(env[name])
        data["custom_id"] = [f"row-{i}" for i in range(_N)]
        del data["uid"]
        path = env["tmp"] / f"{name}.parquet"
        pq.write_table(pa.Table.from_pydict(data), str(path))
        _Hub.named[(repo, sha, "results.parquet")] = path
        if manifest is not None:
            mpath = env["tmp"] / f"{name}-manifest.json"
            mpath.write_text(json.dumps(manifest))
            _Hub.named[(repo, sha, "manifest.json")] = mpath
    return _spec(
        id_column=None,
        outputs=[{"name": "candidate", "repo_id": "u/cand", "commit_sha": SHA_CAND}],
    )


def test_a_positional_join_needs_the_same_split_at_the_same_commit(env: dict[str, Any]) -> None:
    same = {
        "dataset": {"id": "u/gold", "config": None, "split": "test", "requested_revision": SHA_GOLD}
    }
    _run(_positional(env, same), env["tmp"])
    report = json.loads((_outdir(env) / "metrics.json").read_text())
    assert report["systems"][0]["join"] == "position"
    assert report["slices"][0]["systems"]["candidate"]["graded"] == _N

    other = {
        "dataset": {
            "id": "u/gold",
            "config": None,
            "split": "train",
            "requested_revision": SHA_GOLD,
        }
    }
    with pytest.raises(RunError, match="wrong cases"):
        _run(_positional(env, other), env["tmp"])
    with pytest.raises(RunError, match="no readable manifest"):
        _run(_positional(env, {"model": {}}), env["tmp"])


def test_join_refusals(env: dict[str, Any]) -> None:
    env["cand"]["uid"][1] = "q-000"
    _write(env)
    with pytest.raises(RunError, match="repeats the id"):
        _run(_spec(), env["tmp"])
    env["cand"] = _outputs(5)
    env["cand"]["human_policy"] = [7 if i == 0 else None for i in range(_N)]
    _write(env)
    with pytest.raises(RunError, match="not on its scale"):
        _run(_spec(), env["tmp"])


# ------------------------------------------------------------------ the spec


def test_settings_refusals() -> None:
    with pytest.raises(ValidationError, match="exactly the rubric's column placeholders"):
        gr.GradeSettings.model_validate(_settings(column_mapping={}))
    with pytest.raises(ValidationError, match="filled by the grader"):
        gr.GradeSettings.model_validate(_settings(column_mapping={"question": "q", "output": "o"}))
    with pytest.raises(ValidationError, match="judge_revision"):
        gr.GradeSettings.model_validate(_settings(judge_revision="main"))
    with pytest.raises(ValidationError, match="may not set"):
        gr.GradeSettings.model_validate(_settings(judge_hyperparams={"guided_json": {}}))
    with pytest.raises(ValidationError, match="judge_hyperparams"):
        gr.GradeSettings.model_validate(_settings(judge_hyperparams={"not_a_knob": 1}))
    with pytest.raises(ValidationError, match="need an id_column"):
        gr.GradeSettings.model_validate(
            _settings(outputs=[{"name": "c", "repo_id": "u/c", "commit_sha": SHA_CAND}])
        )
    with pytest.raises(ValidationError, match="none may set id_column"):
        gr.GradeSettings.model_validate(_settings(id_column=None))
    with pytest.raises(ValidationError, match="distinct name"):
        gr.GradeSettings.model_validate(
            _settings(
                outputs=[
                    {"name": "c", "repo_id": "u/c", "commit_sha": SHA_CAND, "id_column": "uid"},
                    {"name": "c", "repo_id": "u/d", "commit_sha": SHA_BASE, "id_column": "uid"},
                ]
            )
        )


def test_the_judge_keeps_tuning_knobs_and_the_grader_owns_the_rest() -> None:
    settings = gr.GradeSettings.model_validate(
        _settings(judge_hyperparams={"max_tokens": 512, "temperature": 0.2})
    )
    hp = gr.judge_hyperparams(settings)
    assert (hp.engine, hp.max_tokens, hp.temperature) == ("vllm_chat", 512, 0.2)
    assert hp.guided_json is not None


def test_a_system_with_nothing_graded_reads_null_with_a_reason(env: dict[str, Any]) -> None:
    env["base"] = _outputs(2, missing=tuple(range(_N)))
    _write(env)
    _run(_spec(), env["tmp"])
    report = json.loads((_outdir(env) / "metrics.json").read_text())
    overall = report["slices"][0]
    base = overall["systems"]["baseline"]
    assert base["criteria"]["policy"] == {
        "mean": None,
        "pass_rate": None,
        "reason": "no_graded_cases",
    }
    (comparison,) = overall["comparisons"]
    assert comparison["criteria"]["policy"] == {
        "delta": None,
        "reason": "fewer_than_two_shared_cases",
    }


def test_ids_join_type_exactly(env: dict[str, Any]) -> None:
    env["gold"]["uid"] = list(range(_N))  # integers
    env["cand"]["uid"] = [str(i) for i in range(_N)]  # the same digits, as strings
    env["base"]["uid"] = [str(i) for i in range(_N)]
    _write(env)
    with pytest.raises(RunError, match="nothing to grade"):
        _run(_spec(), env["tmp"])


def test_a_slice_value_too_long_to_be_a_label_is_refused(env: dict[str, Any]) -> None:
    env["gold"]["tier"] = ["x" * 65] + ["easy"] * (_N - 1)
    _write(env)
    with pytest.raises(RunError, match="not a slice label"):
        _run(_spec(), env["tmp"])


def test_a_slice_column_with_too_many_values_is_refused(env: dict[str, Any]) -> None:
    n = 2 * _N
    env["gold"] = {
        "uid": [f"q-{i:03d}" for i in range(n)],
        "question": [f"synthetic question {i}" for i in range(n)],
        "group": [f"g-{i // 2:03d}" for i in range(n)],
        "tier": [f"free text {i}" for i in range(n)],
    }
    _write(env)
    with pytest.raises(RunError, match="not a slice label"):
        _run(_spec(), env["tmp"])


# ------------------------------------------------------------------ cases to review


def _expected_regressions(cand_missing: tuple[int, ...] = ()) -> dict[str, list[str]]:
    """The scripted judge's regressions: the baseline passes a criterion the candidate fails."""
    out: dict[str, list[str]] = {}
    for i in range(_N):
        if i in cand_missing:
            continue
        cand_good, base_good = i % 5 != 0, i % 2 != 0
        cand_score = 3 + (i % 3) if cand_good else 1
        base_score = 3 + (i % 3) if base_good else 1
        lost = [
            criterion
            for criterion, was, now in (
                ("policy", base_good, cand_good),
                ("helpfulness", base_score >= 4, cand_score >= 4),
            )
            if was and not now
        ]
        if lost:
            out[f"q-{i:03d}"] = lost
    return out


def test_the_report_names_the_regressions_a_person_should_review(env: dict[str, Any]) -> None:
    _write(env)
    _run(_spec(), env["tmp"])
    report = json.loads((_outdir(env) / "metrics.json").read_text())
    expected = _expected_regressions()
    assert expected  # the fixture has some, on both criteria
    review = report["review"]
    assert review["rule"] == "strata.eval.review/v1"
    assert review["count"] == len(expected)
    # The rubric asks for no mark: none was asked, which is not zero.
    assert review["reasons"] == {"regression": len(expected), "grader_flagged": None}
    assert review["cases"] == [
        {
            "item_id": item,
            "reasons": ["regression"],
            "regressions": [{"baseline": "baseline", "criteria": lost}],
        }
        for item, lost in expected.items()
    ]
    # The policy regressions are the comparison's pass-to-fail transitions.
    moves = report["slices"][0]["comparisons"][0]["criteria"]["policy"]["transitions"]
    assert moves["pass_to_fail"] == sum(1 for lost in expected.values() if "policy" in lost)
    items = pq.read_table(str(_outdir(env) / "items.parquet")).to_pylist()
    assert [row["item_id"] for row in items if row["to_review"]] == list(expected)
    flat = json.dumps(review)
    assert "the answer is" not in flat
    assert "answer 5" not in flat


def test_an_unscored_case_is_never_listed_for_being_unscored(env: dict[str, Any]) -> None:
    # Case 5 would be a regression; with no candidate output it is unscored instead.
    env["cand"] = _outputs(5, missing=(5,))
    _write(env)
    _run(_spec(), env["tmp"])
    report = json.loads((_outdir(env) / "metrics.json").read_text())
    expected = _expected_regressions(cand_missing=(5,))
    assert "q-005" in _expected_regressions()
    assert [case["item_id"] for case in report["review"]["cases"]] == list(expected)
    assert report["slices"][0]["systems"]["candidate"]["unscored"]["output_missing"] == 1


_INSTRUCTION = "Mark it when the answer needs a person's eyes."


def _marked_spec() -> gr.GradeSpec:
    return _spec(rubric={**_settings()["rubric"], "review_instruction": _INSTRUCTION})


def test_a_rubric_may_ask_the_judge_to_mark_cases_for_review(env: dict[str, Any]) -> None:
    _write(env)
    _run(_marked_spec(), env["tmp"])
    (judge,) = env["judge"]
    assert judge["spec"].hyperparams.guided_json["required"] == [
        "rationale",
        "scores",
        "needs_review",
    ]
    assert (
        f"needs_review (true to mark this case for a person's review, else false): {_INSTRUCTION}"
        in env["rendered"][0]
    )
    report = json.loads((_outdir(env) / "metrics.json").read_text())
    assert report["rubric"]["review_instruction"] == _INSTRUCTION
    review = report["review"]
    expected = _expected_regressions()
    # Neither marked case is a regression: the marks alone decide them.
    assert "q-010" not in expected
    assert "q-012" not in expected
    # Case 10's candidate answer was marked: it is to review. Case 12's only mark is on the
    # baseline's answer: it is not.
    assert review["reasons"] == {"regression": len(expected), "grader_flagged": 1}
    assert review["count"] == len(expected) + 1
    listed = {case["item_id"]: case for case in review["cases"]}
    assert listed["q-010"] == {
        "item_id": "q-010",
        "reasons": ["grader_flagged"],
        "regressions": [],
    }
    assert "q-012" not in listed
    # Cases stay in gold row order.
    order = [case["item_id"] for case in review["cases"]]
    assert order == sorted(order)
    items = pq.read_table(str(_outdir(env) / "items.parquet")).to_pylist()
    assert items[10]["to_review"] is True
    assert items[12]["to_review"] is False
    # Every mark rides with the rationale it belongs to, the baseline's included.
    rationales = pq.read_table(str(_outdir(env) / "rationales.parquet")).to_pylist()
    flagged = [(r["item_id"], r["system"]) for r in rationales if r["needs_review"]]
    assert flagged == [("q-010", "candidate"), ("q-010", "baseline"), ("q-012", "baseline")]
    assert all(isinstance(r["needs_review"], bool) for r in rationales)
    # The mark selects cases only: every score and aggregate is the unmarked run's.
    _run(_spec(), env["tmp"])
    plain = json.loads((_outdir(env) / "metrics.json").read_text())
    assert plain["slices"] == report["slices"]
    assert plain["agreement"] == report["agreement"]
    assert "review_instruction" not in plain["rubric"]


def test_a_mark_on_a_baseline_s_answer_alone_queues_nothing(env: dict[str, Any]) -> None:
    env["judge_mode"] = "baseline_mark"
    _write(env)
    _run(_marked_spec(), env["tmp"])
    review = json.loads((_outdir(env) / "metrics.json").read_text())["review"]
    expected = _expected_regressions()
    assert review["reasons"] == {"regression": len(expected), "grader_flagged": 0}
    assert [case["item_id"] for case in review["cases"]] == list(expected)
    rationales = pq.read_table(str(_outdir(env) / "rationales.parquet")).to_pylist()
    assert [(r["item_id"], r["system"]) for r in rationales if r["needs_review"]] == [
        ("q-012", "baseline")
    ]


def test_a_reply_without_the_asked_mark_is_unscored_and_never_fails_the_run(
    env: dict[str, Any],
) -> None:
    env["judge_mode"] = "no_mark"
    _write(env)
    destination, events = _run(_marked_spec(), env["tmp"])
    assert destination == f"u/grades@{'e' * 40}"
    assert events[-1]["kind"] == "end"
    report = json.loads((_outdir(env) / "metrics.json").read_text())
    cand = report["slices"][0]["systems"]["candidate"]
    assert cand["unscored"]["judge_invalid"] == _N
    assert cand["gate"] == "unresolved"
    assert report["review"]["count"] == 0
