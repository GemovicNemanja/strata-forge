"""The dataset save runner through its real ``main``, with real DuckDB over local Parquet and the
Hub replaced: downloads copy fixture files, the push records what it was given. No network.
"""

# ruff: noqa: S608 -- statements here are fixtures for the runner; the runner validates them.
from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path
from typing import Any, ClassVar

import duckdb
import pytest

from strata_forge.pipelines import SPEC_VERSION
from strata_forge.pipelines import dataset_save_runner as ds
from strata_forge.pipelines._common import LEGACY_TOKEN_ENV, RunError

_TOKEN = "hf_secretwritetoken1234567890"
_SHA = "0123456789abcdef0123456789abcdef01234567"
_SHA2 = "89abcdef0123456789abcdef0123456789abcdef"
_SECRET_TEXT = "row-text-that-never-leaves-the-machine"


def _write_fixtures(root: Path) -> None:
    con = duckdb.connect()
    tickets = root / "org/tickets" / _SHA / "data"
    tickets.mkdir(parents=True)
    for shard in range(2):
        con.execute(
            f"COPY (SELECT range + {shard * 6} AS ticket, "
            f"'{_SECRET_TEXT} ' || (range + {shard * 6}) AS text, "
            f"CASE WHEN (range + {shard * 6}) % 3 = 0 THEN 'es' ELSE 'en' END AS lang "
            f"FROM range(6)) TO '{tickets}/train-0000{shard}-of-00002.parquet' (FORMAT parquet)"
        )
    labels = root / "org/labels" / _SHA2 / "data"
    labels.mkdir(parents=True)
    con.execute(
        "COPY (SELECT range AS ticket, range % 2 = 0 AS urgent FROM range(12)) "
        f"TO '{labels}/train-00000-of-00001.parquet' (FORMAT parquet)"
    )
    held = root / "org/held" / _SHA / "data"
    held.mkdir(parents=True)
    con.execute(
        f"COPY (SELECT 99 AS ticket, 'held' AS text, 'en' AS lang) "
        f"TO '{held}/test-00000-of-00001.parquet' (FORMAT parquet)"
    )
    con.close()


class _Hub:
    calls: ClassVar[list[tuple[str, Any]]] = []
    private: ClassVar[bool] = True
    fixtures: ClassVar[Path] = Path()
    pushed: ClassVar[dict[str, bytes]] = {}

    def __init__(self, *, token: Any) -> None:
        _Hub.calls.append(("token", token))

    async def create_repo(self, repo_id: str, **_kw: Any) -> None:
        _Hub.calls.append(("create_repo", repo_id))

    async def is_private(self, repo_id: str, **_kw: Any) -> bool:
        return _Hub.private

    async def download_file(self, repo_id: str, filename: str, **kw: Any) -> Path:
        _Hub.calls.append(("download", (repo_id, filename, kw["revision"], kw["repo_type"])))
        source = _Hub.fixtures / repo_id / kw["revision"] / filename
        target = Path(kw["local_dir"]) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        return target

    async def replace_files(self, files: dict[str, str], repo_id: str, **kw: Any) -> str:
        _Hub.calls.append(("replace_files", (sorted(files), repo_id, kw)))
        _Hub.pushed = {name: Path(path).read_bytes() for name, path in files.items()}  # noqa: ASYNC240
        return "c" * 40


def _source(name: str, repo: str = "org/tickets", **kw: Any) -> dict[str, Any]:
    files = {
        "org/tickets": ["data/train-00000-of-00002.parquet", "data/train-00001-of-00002.parquet"],
        "org/labels": ["data/train-00000-of-00001.parquet"],
        "org/held": ["data/test-00000-of-00001.parquet"],
    }[repo]
    revision = _SHA2 if repo == "org/labels" else _SHA
    split = "test" if repo == "org/held" else "train"
    return {
        "name": name,
        "hf_repo_id": repo,
        "revision": revision,
        "split": split,
        "files": files,
    } | kw


def _spec(sql: str, **kw: Any) -> dict[str, Any]:
    return {
        "engine_version": SPEC_VERSION,
        "sources": [_source("tickets"), _source("labels", "org/labels")],
        "sql": sql,
        "output_repo_id": "me/urgent-english",
        "run_id": "run7",
    } | kw


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    monkeypatch.delenv(LEGACY_TOKEN_ENV, raising=False)
    fixtures = tmp_path / "hub"
    _write_fixtures(fixtures)
    job = tmp_path / "job"
    job.mkdir()
    monkeypatch.chdir(job)
    secrets = job / ".secrets.json"
    secrets.write_text(json.dumps({"HF_TOKEN": _TOKEN}))
    secrets.chmod(0o600)
    monkeypatch.setenv("FORGE_SECRETS_FILE", str(secrets))
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr("pathlib.Path.home", lambda: home)
    _Hub.calls = []
    _Hub.private = True
    _Hub.fixtures = fixtures
    _Hub.pushed = {}
    monkeypatch.setattr(ds, "HFHubClient", _Hub)
    return {"job": job, "home": home, "secrets": secrets, "progress": tmp_path / "progress.jsonl"}


def _launch(monkeypatch: pytest.MonkeyPatch, record: dict[str, Any], spec: dict[str, Any]) -> None:
    monkeypatch.setenv(
        "STRATA_RUN_CONFIG", json.dumps(spec | {"progress_path": str(record["progress"])})
    )


def _events(record: dict[str, Any]) -> list[dict[str, Any]]:
    return [json.loads(line) for line in record["progress"].read_text().splitlines() if line]


def _error(record: dict[str, Any]) -> str:
    return next(e for e in _events(record) if e["kind"] == "error")["message"]


def _pushed_rows(name: str) -> list[tuple[Any, ...]]:
    path = Path(_Hub.fixtures.parent / "readback.parquet")
    path.write_bytes(_Hub.pushed[name])
    return duckdb.sql(f"SELECT * FROM read_parquet('{path}') ORDER BY 1").fetchall()


_JOIN = (
    "SELECT t.ticket, t.text FROM tickets t JOIN labels l USING (ticket) "
    "WHERE l.urgent AND t.lang = 'en' ORDER BY t.ticket"
)


async def test_a_join_over_pinned_sources_is_saved_in_one_commit(
    monkeypatch: pytest.MonkeyPatch, run: dict[str, Any]
) -> None:
    _launch(monkeypatch, run, _spec(_JOIN))
    assert await ds.main() == 0
    assert not run["secrets"].exists()
    downloads = [c[1] for c in _Hub.calls if c[0] == "download"]
    assert sorted(downloads) == [
        ("org/labels", "data/train-00000-of-00001.parquet", _SHA2, "dataset"),
        ("org/tickets", "data/train-00000-of-00002.parquet", _SHA, "dataset"),
        ("org/tickets", "data/train-00001-of-00002.parquet", _SHA, "dataset"),
    ]
    # Every Hub client is given the run's token explicitly, never left to the machine's login.
    assert {c[1] for c in _Hub.calls if c[0] == "token"} == {_TOKEN}
    (_, (files, repo, kw)) = next(c for c in _Hub.calls if c[0] == "replace_files")
    assert repo == "me/urgent-english"
    assert files == [
        "README.md",
        "data/train-00000-of-00001.parquet",
        "manifest.json",
        "query.sql",
    ]
    assert kw["managed"] == ds.MANAGED_PATHS
    assert kw["branch"] is None
    assert kw["repo_type"] == "dataset"
    # Urgent (even) English (not divisible by 3) tickets: 2, 4, 8, 10.
    assert [r[0] for r in _pushed_rows("data/train-00000-of-00001.parquet")] == [2, 4, 8, 10]
    assert _Hub.pushed["query.sql"].decode() == _JOIN + "\n"
    card = _Hub.pushed["README.md"].decode()
    assert "path: data/train-*.parquet" in card
    manifest = json.loads(_Hub.pushed["manifest.json"])
    assert manifest["kind"] == "dataset_save"
    assert [(s["hf_repo_id"], s["revision"]) for s in manifest["sources"]] == [
        ("org/tickets", _SHA),
        ("org/labels", _SHA2),
    ]
    assert manifest["output"]["rows"] == 4
    assert manifest["engine"]["packages"]["duckdb"] == duckdb.__version__
    receipt = json.loads((run["job"] / "receipt.json").read_text())
    assert receipt["kind"] == "dataset_save"
    assert receipt["output"] == {"repo_id": "me/urgent-english", "commit_sha": "c" * 40}
    assert receipt["rows"] == {"train": 4}
    saved = receipt["dataset_save"]
    assert saved["files"] == ["data/train-00000-of-00001.parquet"]
    assert saved["bytes"] == len(_Hub.pushed["data/train-00000-of-00001.parquet"])
    assert saved["columns"] == [
        {"name": "ticket", "type": "BIGINT"},
        {"name": "text", "type": "VARCHAR"},
    ]
    assert saved["columns_total"] == 2
    assert saved["held_out"] is False
    assert saved["sql_sha256"] == manifest["sql_sha256"]
    assert receipt["manifest_sha256"]
    events = _events(run)
    assert [e["stage"] for e in events if e["kind"] == "phase" and e.get("stage")][:2] == [
        "load_model",
        "load_model",
    ]
    end = next(e for e in events if e["kind"] == "end")
    assert end["message"] == f"me/urgent-english@{'c' * 40}"
    assert end["metrics"]["rows"] == 4.0
    assert end["metrics"]["columns"] == 2.0
    text = run["progress"].read_text() + json.dumps(receipt)
    assert _TOKEN not in text
    assert _SECRET_TEXT not in text
    # The sources stay in the job's working directory; the result in the run's results directory.
    assert (run["job"] / "sources" / "tickets" / "data").is_dir()
    assert (run["home"] / "strata-dataset-saves" / "run7" / "data").is_dir()
    assert not (run["job"] / "dataset-save-scratch").exists()


async def test_a_large_result_is_written_in_hub_named_shards(
    monkeypatch: pytest.MonkeyPatch, run: dict[str, Any]
) -> None:
    monkeypatch.setattr(ds, "SHARD_BYTES", 1)
    monkeypatch.setattr(ds, "ROW_GROUP_ROWS", 16)
    sql = "SELECT t.*, l.urgent FROM tickets t, labels l ORDER BY t.ticket, l.ticket"
    _launch(monkeypatch, run, _spec(sql, output_split="combined"))
    assert await ds.main() == 0
    receipt = json.loads((run["job"] / "receipt.json").read_text())
    shards = receipt["dataset_save"]["files"]
    assert len(shards) > 1
    assert shards == [
        f"data/combined-{i:05d}-of-{len(shards):05d}.parquet" for i in range(len(shards))
    ]
    assert receipt["rows"] == {"combined": 144}
    total = sum(len(_pushed_rows(name)) for name in shards)
    assert total == 144
    assert "path: data/combined-*.parquet" in _Hub.pushed["README.md"].decode()


async def test_summarize_is_saved(monkeypatch: pytest.MonkeyPatch, run: dict[str, Any]) -> None:
    _launch(monkeypatch, run, _spec("SUMMARIZE tickets;"))
    assert await ds.main() == 0
    receipt = json.loads((run["job"] / "receipt.json").read_text())
    assert receipt["rows"] == {"train": 3}  # one row per column


@pytest.mark.parametrize(
    ("sql", "reason"),
    [
        ("SELECT * FROM read_csv('/etc/passwd')", "Disallowed function"),
        ("SELECT * FROM '/etc/hosts'", "string literal"),
        ("SELECT * FROM tickets; ATTACH 'x.db'", "One statement"),
        ("COPY tickets TO 'out.csv'", "Read-only queries only"),
        ("SELECT * FROM other", "Unknown table source other"),
        ("SELECT * FROM tickets t, range(3)", "Table functions"),
    ],
)
async def test_a_query_that_is_not_read_only_is_refused_before_anything_is_fetched(
    monkeypatch: pytest.MonkeyPatch, run: dict[str, Any], sql: str, reason: str
) -> None:
    _launch(monkeypatch, run, _spec(sql))
    assert await ds.main() == 1
    message = _error(run)
    assert "not a read-only query over the sources" in message
    assert reason in message
    assert not [c for c in _Hub.calls if c[0] in {"download", "replace_files", "create_repo"}]


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (
            {"sources": [_source("tickets"), _source("held", "org/held")]},
            "must be named as held out",
        ),
        ({"output_repo_id": "org/tickets"}, "never writes over what it reads"),
        ({"output_repo_id": "ORG/Tickets"}, "never writes over what it reads"),
        (
            {"sources": [_source("tickets", files=["../secret.parquet"])]},
            "not relative .parquet paths",
        ),
        ({"sources": [_source("tickets", files=["data/x.csv"])]}, "not relative .parquet"),
        ({"sources": [_source("tickets"), _source("tickets", "org/labels")]}, "share a name"),
        ({"sources": [_source("duckdb_settings")]}, "plain lowercase name"),
        ({"sources": [_source("tickets", revision="main")]}, "revision"),
        ({"sources": [_source(f"s{i}") for i in range(9)]}, "sources"),
        ({"sql": "x" * (ds.MAX_SQL_CHARS + 1)}, "sql"),
    ],
)
async def test_a_spec_that_could_leak_or_relabel_data_is_refused(
    monkeypatch: pytest.MonkeyPatch, run: dict[str, Any], change: dict[str, Any], reason: str
) -> None:
    _launch(monkeypatch, run, _spec("SELECT * FROM tickets") | change)
    assert await ds.main() == 1
    assert reason in _error(run)
    assert not [c for c in _Hub.calls if c[0] in {"download", "replace_files"}]


async def test_a_held_out_source_may_be_saved_as_a_held_out_split(
    monkeypatch: pytest.MonkeyPatch, run: dict[str, Any]
) -> None:
    spec = _spec(
        "SELECT * FROM tickets UNION ALL SELECT * FROM held",
        sources=[_source("tickets"), _source("held", "org/held")],
        output_split="test",
    )
    _launch(monkeypatch, run, spec)
    assert await ds.main() == 0
    receipt = json.loads((run["job"] / "receipt.json").read_text())
    assert receipt["rows"] == {"test": 13}
    assert receipt["dataset_save"]["held_out"] is True
    assert receipt["dataset_save"]["holdout_sources"] == ["held"]
    assert "held out" in _Hub.pushed["README.md"].decode()


async def test_a_public_output_repo_is_refused_before_any_source_is_read(
    monkeypatch: pytest.MonkeyPatch, run: dict[str, Any]
) -> None:
    _Hub.private = False
    _launch(monkeypatch, run, _spec(_JOIN))
    assert await ds.main() == 1
    assert "is public" in _error(run)
    assert not [c for c in _Hub.calls if c[0] == "download"]


async def test_a_save_without_a_write_token_is_refused(
    monkeypatch: pytest.MonkeyPatch, run: dict[str, Any]
) -> None:
    run["secrets"].write_text("{}")
    _launch(monkeypatch, run, _spec(_JOIN))
    assert await ds.main() == 1
    assert "write token" in _error(run)
    assert not [c for c in _Hub.calls if c[0] in {"download", "create_repo"}]


async def test_an_empty_result_is_not_saved(
    monkeypatch: pytest.MonkeyPatch, run: dict[str, Any]
) -> None:
    _launch(monkeypatch, run, _spec("SELECT * FROM tickets WHERE ticket < 0"))
    assert await ds.main() == 1
    assert "no rows" in _error(run)
    assert not [c for c in _Hub.calls if c[0] == "replace_files"]


async def test_a_result_past_the_row_cap_is_not_saved(
    monkeypatch: pytest.MonkeyPatch, run: dict[str, Any]
) -> None:
    _launch(monkeypatch, run, _spec("SELECT * FROM tickets", row_cap=11))
    assert await ds.main() == 1
    assert "row cap (11 rows)" in _error(run)
    assert not [c for c in _Hub.calls if c[0] == "replace_files"]
    assert not (run["home"] / "strata-dataset-saves" / "run7" / "data").exists()


async def test_an_engine_error_leaves_no_row_value_in_the_run_record(
    monkeypatch: pytest.MonkeyPatch, run: dict[str, Any]
) -> None:
    _launch(monkeypatch, run, _spec("SELECT CAST(text AS INTEGER) AS n FROM tickets"))
    assert await ds.main() == 1
    message = _error(run)
    assert message.startswith("the query failed: Conversion Error")
    assert _SECRET_TEXT not in run["progress"].read_text()
    assert not [c for c in _Hub.calls if c[0] == "replace_files"]


async def test_a_failed_push_says_where_the_result_is(
    monkeypatch: pytest.MonkeyPatch, run: dict[str, Any]
) -> None:
    async def _refuse(*_a: Any, **_kw: Any) -> str:
        raise RuntimeError(f"push refused for {_TOKEN}")

    monkeypatch.setattr(_Hub, "replace_files", _refuse)
    _launch(monkeypatch, run, _spec(_JOIN))
    assert await ds.main() == 1
    message = _error(run)
    assert "the push failed" in message
    assert "strata-dataset-saves/run7" in message
    assert _TOKEN not in run["progress"].read_text()


async def test_without_a_run_id_the_job_directory_is_never_cleared(
    monkeypatch: pytest.MonkeyPatch, run: dict[str, Any]
) -> None:
    keep = run["job"] / "keep.txt"
    keep.write_text("x")
    spec = _spec(_JOIN)
    del spec["run_id"]
    _launch(monkeypatch, run, spec)
    assert await ds.main() == 0
    assert keep.exists()
    assert (run["job"] / "dataset-save-output" / "data").is_dir()


# ------------------------------ the engine's own lockdown ------------------------------


def _locked(tmp_path: Path) -> tuple[Any, Path]:
    source = tmp_path / "src.parquet"
    duckdb.sql(f"COPY (SELECT 1 AS a) TO '{source}' (FORMAT parquet)")
    (tmp_path / "other.csv").write_text("a\n1\n")
    outdir = tmp_path / "out"
    outdir.mkdir()
    spec = ds.DatasetSaveSpec.model_validate(_spec("SELECT * FROM tickets"))
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    con = ds._connect(spec, scratch)  # pyright: ignore[reportPrivateUsage]
    ds._lock_down(con, {"tickets": [source]}, outdir)  # pyright: ignore[reportPrivateUsage]
    return con, tmp_path


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM read_csv('{root}/other.csv')",
        "SELECT * FROM '{root}/other.csv'",
        "SELECT * FROM read_parquet('https://example.com/x.parquet')",
        "SELECT * FROM glob('{root}/*')",
        "ATTACH '{root}/x.db'",
        "INSTALL httpfs",
        "LOAD httpfs",
        "SET enable_external_access = true",
        "SET lock_configuration = false",
        "RESET allowed_directories",
        "COPY (SELECT 1) TO '{root}/evil.parquet' (FORMAT parquet)",
    ],
)
def test_the_engine_itself_refuses_what_the_validator_refuses(tmp_path: Path, sql: str) -> None:
    con, root = _locked(tmp_path)
    assert con.sql("SELECT count(*) FROM tickets").fetchall() == [(1,)]
    with pytest.raises(duckdb.Error):
        con.execute(sql.format(root=root))
    assert not (root / "evil.parquet").exists()


def test_the_engine_reads_the_statement_as_exactly_one_select(tmp_path: Path) -> None:
    con, _ = _locked(tmp_path)
    ds._single_select(con, "SELECT * FROM tickets")  # pyright: ignore[reportPrivateUsage]
    ds._single_select(con, "SUMMARIZE tickets")  # pyright: ignore[reportPrivateUsage]
    # The engine's parse is a second check, not the first: it reads some non-SELECT forms
    # (`PRAGMA version`, `SHOW tables`) as SELECTs, which the validator refuses by their verb.
    for sql in ("SELECT 1; SELECT 2", "CREATE TABLE x AS SELECT 1", "EXPLAIN SELECT 1"):
        with pytest.raises(RunError, match="exactly one SELECT"):
            ds._single_select(con, sql)  # pyright: ignore[reportPrivateUsage]


async def test_a_query_past_its_time_limit_is_interrupted(tmp_path: Path) -> None:
    con, _ = _locked(tmp_path)
    spec = ds.DatasetSaveSpec.model_validate(_spec("SELECT * FROM tickets")).model_copy(
        update={"timeout_s": 0.2, "sql": "SELECT count(*) FROM range(1000000000000)"}
    )
    phases: list[str] = []

    def phase(message: str, *, stage: Any = None) -> None:
        phases.append(message)

    loop = asyncio.get_running_loop()
    started = loop.time()
    with pytest.raises(RunError, match="time limit"):
        await ds._execute_query(  # pyright: ignore[reportPrivateUsage]
            con, spec, tmp_path / "out" / "data", phase
        )
    assert loop.time() - started < 30
    assert phases[0] == "Running the query"


def test_engine_messages_mask_every_quoted_value() -> None:
    error = duckdb.ConversionException(
        "Conversion Error: Could not convert string 'my secret' to INT32\n\nLINE 1: SELECT ..."
    )
    assert ds.engine_message(error) == ("Conversion Error: Could not convert string '...' to INT32")
    json_error = duckdb.InvalidInputException(
        'Invalid Input Error: Malformed JSON at byte 0 of input: invalid literal.  Input: "row"'
    )
    assert "row" not in ds.engine_message(json_error)
    assert ds.engine_message(json_error).startswith("Invalid Input Error: Malformed JSON")
    assert len(ds.engine_message(RuntimeError("x" * 5000))) == 300
    # A value holding a quote or a line break cannot pair the quotes off and leak its tail.
    tricky = duckdb.ConversionException(
        "Conversion Error: Could not convert string 'it's\nsecret' to INT32\n\nLINE 1: SELECT 'x'"
    )
    assert ds.engine_message(tricky) == "Conversion Error: Could not convert string '...' to INT32"
    stray = duckdb.ConversionException("Conversion Error: Could not convert string 'unterminated")
    assert "unterminated" not in ds.engine_message(stray)
    assert ds.engine_message(RuntimeError("")) == "RuntimeError"
