"""The dataset save runner through its real ``main``, with real DuckDB over local Parquet and the
Hub replaced by an in-memory one that keeps every repo's commits. No network.
"""

# ruff: noqa: S608 -- statements here are fixtures for the runner; the runner validates them.
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time
import types
from pathlib import Path
from typing import Any, ClassVar

import duckdb
import pytest
import yaml

from strata_forge.pipelines import SPEC_VERSION
from strata_forge.pipelines import dataset_save_runner as ds
from strata_forge.pipelines._common import LEGACY_TOKEN_ENV, RunError
from strata_forge.storage.hf_hub import RepoHead

_TOKEN = "hf_secretwritetoken1234567890"
_SHA = "0123456789abcdef0123456789abcdef01234567"
_SHA2 = "89abcdef0123456789abcdef0123456789abcdef"
_SECRET_TEXT = "row-text-that-never-leaves-the-machine"
_OUT = "me/urgent-english"


def _parquet(tmp: Path, sql: str) -> bytes:
    path = tmp / "fixture.parquet"
    duckdb.sql(f"COPY ({sql}) TO '{path}' (FORMAT parquet)")
    data = path.read_bytes()
    path.unlink()
    return data


def _tickets(tmp: Path, shard: int) -> bytes:
    return _parquet(
        tmp,
        f"SELECT range + {shard * 6} AS ticket, '{_SECRET_TEXT} ' || (range + {shard * 6}) AS text, "
        f"CASE WHEN (range + {shard * 6}) % 3 = 0 THEN 'es' ELSE 'en' END AS lang FROM range(6)",
    )


class _Hub:
    """Repos as commit histories: ``repos[id] = {"private", "head", "history": {sha: files}}``."""

    repos: ClassVar[dict[str, dict[str, Any]]] = {}
    calls: ClassVar[list[tuple[str, Any]]] = []
    commits: ClassVar[int] = 0

    def __init__(self, *, token: Any) -> None:
        _Hub.calls.append(("token", token))

    @classmethod
    def add(cls, repo: str, sha: str, files: dict[str, bytes], *, private: bool = True) -> None:
        state = cls.repos.setdefault(repo, {"private": private, "head": sha, "history": {}})
        state["history"][sha] = dict(files)
        state["head"] = sha

    @classmethod
    def head_files(cls, repo: str) -> dict[str, bytes]:
        state = cls.repos[repo]
        return state["history"][state["head"]]

    async def repo_head(self, repo_id: str, **_kw: Any) -> RepoHead | None:
        _Hub.calls.append(("repo_head", repo_id))
        state = _Hub.repos.get(repo_id)
        return None if state is None else RepoHead(state["private"], state["head"])

    async def create_repo(self, repo_id: str, **kw: Any) -> None:
        _Hub.calls.append(("create_repo", repo_id))
        if repo_id not in _Hub.repos:
            assert kw["private"] is True
            _Hub.add(repo_id, "1" * 40, {".gitattributes": b""})

    async def is_private(self, repo_id: str, **_kw: Any) -> bool:
        return _Hub.repos[repo_id]["private"]

    async def list_repo_files(self, repo_id: str, **kw: Any) -> tuple[str, ...]:
        _Hub.calls.append(("list", (repo_id, kw["revision"])))
        return tuple(_Hub.repos[repo_id]["history"][kw["revision"]])

    async def download_file(self, repo_id: str, filename: str, **kw: Any) -> Path:
        _Hub.calls.append(("download", (repo_id, filename, kw["revision"], kw["repo_type"])))
        data = _Hub.repos[repo_id]["history"][kw["revision"]][filename]
        target = Path(kw["local_dir"]) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return target

    async def stage_file(self, local: Path, path: str, repo_id: str, **_kw: Any) -> Any:
        _Hub.calls.append(("stage", (repo_id, path)))
        return types.SimpleNamespace(path_in_repo=path, content=Path(local).read_bytes())  # noqa: ASYNC240

    async def commit_staged(self, staged: list[Any], repo_id: str, **kw: Any) -> str:
        files = {s.path_in_repo: s.content for s in staged}
        _Hub.calls.append(("commit_staged", (sorted(files), repo_id, kw)))
        state = _Hub.repos[repo_id]
        parent = kw["parent_commit"]
        before = state["history"][state["head"]]
        if all(before.get(k) == v for k, v in files.items()) and not set(kw["deletions"]) & set(
            before
        ):
            return state["head"]  # nothing changes: no commit, the current head is answered
        if state["head"] != parent:
            msg = "A commit has happened since the parent commit (412)"
            raise RuntimeError(msg)
        tree = {p: d for p, d in before.items() if p not in kw["deletions"]}
        tree.update(files)
        _Hub.commits += 1
        sha = f"{_Hub.commits:040x}"
        _Hub.add(repo_id, sha, tree)
        return sha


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
        "output_repo_id": _OUT,
        "run_id": "run7",
    } | kw


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    monkeypatch.delenv(LEGACY_TOKEN_ENV, raising=False)
    _Hub.repos = {}
    _Hub.calls = []
    _Hub.commits = 0
    _Hub.add(
        "org/tickets",
        _SHA,
        {
            "data/train-00000-of-00002.parquet": _tickets(tmp_path, 0),
            "data/train-00001-of-00002.parquet": _tickets(tmp_path, 1),
        },
    )
    _Hub.add(
        "org/labels",
        _SHA2,
        {
            "data/train-00000-of-00001.parquet": _parquet(
                tmp_path, "SELECT range AS ticket, range % 2 = 0 AS urgent FROM range(12)"
            ),
        },
    )
    _Hub.add(
        "org/held",
        _SHA,
        {
            "data/test-00000-of-00001.parquet": _parquet(
                tmp_path, "SELECT 99 AS ticket, 'held' AS text, 'en' AS lang"
            ),
        },
    )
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
    monkeypatch.setattr(ds, "HFHubClient", _Hub)
    return {
        "job": job,
        "home": home,
        "secrets": secrets,
        "tmp": tmp_path,
        "progress": tmp_path / "progress.jsonl",
    }


def _launch(monkeypatch: pytest.MonkeyPatch, record: dict[str, Any], spec: dict[str, Any]) -> None:
    monkeypatch.setenv(
        "STRATA_RUN_CONFIG", json.dumps(spec | {"progress_path": str(record["progress"])})
    )


def _events(record: dict[str, Any]) -> list[dict[str, Any]]:
    return [json.loads(line) for line in record["progress"].read_text().splitlines() if line]


def _error(record: dict[str, Any]) -> str:
    return next(e for e in _events(record) if e["kind"] == "error")["message"]


def _called(*names: str) -> list[tuple[str, Any]]:
    return [c for c in _Hub.calls if c[0] in names]


def _rows(record: dict[str, Any], data: bytes) -> list[tuple[Any, ...]]:
    path = record["tmp"] / "readback.parquet"
    path.write_bytes(data)
    return duckdb.sql(f"SELECT * FROM read_parquet('{path}') ORDER BY 1").fetchall()


def _card_meta(text: str) -> dict[str, Any]:
    return yaml.safe_load(text.split("---\n")[1])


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
    downloads = [c[1] for c in _called("download")]
    assert sorted(downloads) == [
        ("org/labels", "data/train-00000-of-00001.parquet", _SHA2, "dataset"),
        ("org/tickets", "data/train-00000-of-00002.parquet", _SHA, "dataset"),
        ("org/tickets", "data/train-00001-of-00002.parquet", _SHA, "dataset"),
    ]
    assert {c[1] for c in _called("token")} == {_TOKEN}
    # The repo is created only after the query has a result, never before a source is read.
    order = [c[0] for c in _Hub.calls if c[0] in {"download", "create_repo"}]
    assert order.index("create_repo") > max(i for i, n in enumerate(order) if n == "download")
    ((_, (files, repo, kw)),) = _called("commit_staged")
    assert repo == _OUT
    assert files == [
        "README.md",
        "data/train-00000-of-00001.parquet",
        "saves/train/manifest.json",
        "saves/train/query.sql",
    ]
    assert kw["parent_commit"] == "1" * 40  # the head of the repo the save just created
    assert kw["deletions"] == []
    assert kw["repo_type"] == "dataset"
    pushed = _Hub.head_files(_OUT)
    assert [r[0] for r in _rows(run, pushed["data/train-00000-of-00001.parquet"])] == [2, 4, 8, 10]
    assert pushed["saves/train/query.sql"] == (_JOIN + "\n").encode("utf-8")
    meta = _card_meta(pushed["README.md"].decode())
    assert meta["configs"] == [
        {
            "config_name": "default",
            "data_files": [{"split": "train", "path": ["data/train-00000-of-00001.parquet"]}],
        }
    ]
    manifest = json.loads(pushed["saves/train/manifest.json"])
    assert manifest["kind"] == "dataset_save"
    assert [(s["hf_repo_id"], s["revision"]) for s in manifest["sources"]] == [
        ("org/tickets", _SHA),
        ("org/labels", _SHA2),
    ]
    assert manifest["output"]["rows"] == 4
    assert manifest["engine"]["packages"]["duckdb"] == duckdb.__version__
    receipt = json.loads((run["job"] / "receipt.json").read_text())
    assert receipt["kind"] == "dataset_save"
    assert receipt["output"] == {"repo_id": _OUT, "commit_sha": _Hub.repos[_OUT]["head"]}
    assert receipt["rows"] == {"train": 4}
    saved = receipt["dataset_save"]
    assert saved["files"] == ["data/train-00000-of-00001.parquet"]
    assert saved["bytes"] == len(pushed["data/train-00000-of-00001.parquet"])
    assert saved["columns"] == [
        {"name": "ticket", "type": "BIGINT"},
        {"name": "text", "type": "VARCHAR"},
    ]
    assert saved["parent_commit"] == "1" * 40
    assert saved["already_present"] is False
    # The digest is of the exact bytes committed as query.sql.
    expected = hashlib.sha256(pushed["saves/train/query.sql"]).hexdigest()
    assert saved["query_sha256"] == expected == manifest["query_sha256"]
    end = next(e for e in _events(run) if e["kind"] == "end")
    assert end["message"] == f"{_OUT}@{_Hub.repos[_OUT]['head']}"
    assert end["metrics"]["rows"] == 4.0
    text = run["progress"].read_text() + json.dumps(receipt)
    assert _TOKEN not in text
    assert _SECRET_TEXT not in text
    assert not (run["job"] / "dataset-save-scratch").exists()


async def test_a_non_ascii_query_is_hashed_as_committed(
    monkeypatch: pytest.MonkeyPatch, run: dict[str, Any]
) -> None:
    sql = "SELECT text AS \"café\" FROM tickets WHERE text <> 'naïve'"
    _launch(monkeypatch, run, _spec(sql))
    assert await ds.main() == 0
    committed = _Hub.head_files(_OUT)["saves/train/query.sql"]
    assert committed == (sql + "\n").encode("utf-8")
    receipt = json.loads((run["job"] / "receipt.json").read_text())
    assert receipt["dataset_save"]["query_sha256"] == hashlib.sha256(committed).hexdigest()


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
    pushed = _Hub.head_files(_OUT)
    assert sum(len(_rows(run, pushed[name])) for name in shards) == 144
    data_files = _card_meta(pushed["README.md"].decode())["configs"][0]["data_files"]
    assert data_files == [{"split": "combined", "path": shards}]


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
        ("SELECT error(text) FROM tickets", "Disallowed function"),
        ("SELECT * FROM (PIVOT tickets ON text USING count(*))", "column names"),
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
    assert not _called("list", "download", "commit_staged", "create_repo", "repo_head")


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (
            {"sources": [_source("tickets"), _source("held", "org/held")]},
            "must be named as held out",
        ),
        (
            {
                "output_repo_id": "org/tickets",
                "output_split": "urgent",
                "sources": [_source("a"), _source("b", revision=_SHA2)],
                "sql": "SELECT * FROM a",
            },
            "two commits",
        ),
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
        ({"max_output_bytes": ds.MAX_OUTPUT_BYTES + 1}, "max_output_bytes"),
    ],
)
async def test_a_spec_that_could_leak_or_relabel_data_is_refused(
    monkeypatch: pytest.MonkeyPatch, run: dict[str, Any], change: dict[str, Any], reason: str
) -> None:
    _launch(monkeypatch, run, _spec("SELECT * FROM tickets") | change)
    assert await ds.main() == 1
    assert reason in _error(run)
    assert not _called("download", "commit_staged")


_TWO_SPLITS = (
    "configs:\n- config_name: default\n  data_files:\n  - split: train\n"
    "    path: data/train-*.parquet\n  - split: test\n    path: data/test-*.parquet\n"
)


@pytest.mark.parametrize(
    ("setup", "source", "reason"),
    [
        # The held-out rule's bypass: a test split's file declared as train, with no card.
        (None, _source("t", "org/held", split="train"), "are not shards of split 'train'"),
        (None, _source("t", files=["data/train-00009-of-00009.parquet"]), "are not in"),
        (_TWO_SPLITS, _source("t", "org/held", split="train"), "not data_files of split 'train'"),
        (
            "configs:\n- config_name: default\n  data_files:\n  - split: train\n"
            "    path: data/*.parquet\n  - split: test\n    path: data/test-*.parquet\n",
            _source("t", "org/held", split="train"),
            "another split",
        ),
        (
            "configs:\n- config_name: default\n  data_files:\n  - split: test\n"
            "    path: data/test-*.parquet\n",
            _source("t", "org/held", split="train"),
            "no data_files for split 'train'",
        ),
    ],
)
async def test_a_source_file_must_belong_to_its_declared_split_at_its_commit(
    monkeypatch: pytest.MonkeyPatch,
    run: dict[str, Any],
    setup: str | None,
    source: dict[str, Any],
    reason: str,
) -> None:
    if setup is not None:
        files = dict(_Hub.repos["org/held"]["history"][_SHA])
        files["README.md"] = f"---\n{setup}---\n".encode()
        _Hub.add("org/held", _SHA, files)
    _launch(monkeypatch, run, _spec("SELECT * FROM t", sources=[source]))
    assert await ds.main() == 1
    assert reason in _error(run)
    assert all(c[1][1] == "README.md" for c in _called("download"))
    assert not _called("create_repo", "commit_staged")


async def test_a_card_that_names_the_split_admits_its_files(
    monkeypatch: pytest.MonkeyPatch, run: dict[str, Any]
) -> None:
    files = dict(_Hub.repos["org/held"]["history"][_SHA])
    files["README.md"] = f"---\n{_TWO_SPLITS}---\n".encode()
    _Hub.add("org/held", _SHA, files)
    spec = _spec("SELECT * FROM t", sources=[_source("t", "org/held")], output_split="test")
    _launch(monkeypatch, run, spec)
    assert await ds.main() == 0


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
    assert "held out" in _Hub.head_files(_OUT)["README.md"].decode()


async def test_a_new_split_of_a_source_repo_keeps_every_other_split(
    monkeypatch: pytest.MonkeyPatch, run: dict[str, Any]
) -> None:
    before = dict(_Hub.repos["org/tickets"]["history"][_SHA])
    card = (
        "---\nlicense: mit\nconfigs:\n- config_name: default\n  data_files:\n  - split: train\n"
        "    path: data/train-*.parquet\n---\n\n# Tickets\n\nHand-written notes.\n"
    )
    before["README.md"] = card.encode()
    before["saves/other/query.sql"] = b"SELECT 1\n"
    _Hub.add("org/tickets", _SHA, before)
    spec = _spec(
        "SELECT * FROM tickets WHERE lang = 'es'",
        sources=[_source("tickets")],
        output_repo_id="org/tickets",
        output_split="urgent",
    )
    _launch(monkeypatch, run, spec)
    assert await ds.main() == 0
    ((_, (_files, _repo, kw)),) = _called("commit_staged")
    assert kw["parent_commit"] == _SHA
    after = _Hub.head_files("org/tickets")
    for path in ("data/train-00000-of-00002.parquet", "data/train-00001-of-00002.parquet"):
        assert after[path] == before[path]
    assert after["saves/other/query.sql"] == b"SELECT 1\n"
    assert [r[0] for r in _rows(run, after["data/urgent-00000-of-00001.parquet"])] == [0, 3, 6, 9]
    text = after["README.md"].decode()
    assert text.endswith("\n# Tickets\n\nHand-written notes.\n")
    meta = _card_meta(text)
    assert meta["license"] == "mit"
    assert meta["configs"][0]["data_files"] == [
        {"split": "train", "path": "data/train-*.parquet"},
        {"split": "urgent", "path": ["data/urgent-00000-of-00001.parquet"]},
    ]
    assert after["saves/urgent/query.sql"] == b"SELECT * FROM tickets WHERE lang = 'es'\n"
    receipt = json.loads((run["job"] / "receipt.json").read_text())
    assert receipt["dataset_save"]["config"] == "default"


async def test_a_split_that_was_read_may_be_saved_as_its_new_version(
    monkeypatch: pytest.MonkeyPatch, run: dict[str, Any]
) -> None:
    before = dict(_Hub.repos["org/tickets"]["history"][_SHA])
    spec = _spec(
        "SELECT * FROM tickets WHERE lang = 'en'",
        sources=[_source("tickets")],
        output_repo_id="org/tickets",
        output_split="train",
    )
    _launch(monkeypatch, run, spec)
    assert await ds.main() == 0
    ((_, (_files, _repo, kw)),) = _called("commit_staged")
    assert kw["parent_commit"] == _SHA
    # The two shards read are deleted in the same commit that adds the new version's one.
    assert sorted(kw["deletions"]) == [
        "data/train-00000-of-00002.parquet",
        "data/train-00001-of-00002.parquet",
    ]
    files = _Hub.head_files("org/tickets")
    for old in before:
        assert old not in files  # the two shards read are replaced by the new version's one
    assert len(_rows(run, files["data/train-00000-of-00001.parquet"])) == 8
    card = _card_meta(files["README.md"].decode())
    assert card["configs"][0]["data_files"] == [
        {"split": "train", "path": ["data/train-00000-of-00001.parquet"]}
    ]


async def test_a_split_read_through_another_config_does_not_replace_the_default_one(
    monkeypatch: pytest.MonkeyPatch, run: dict[str, Any]
) -> None:
    before = dict(_Hub.repos["org/tickets"]["history"][_SHA])
    before["raw/a.parquet"] = before["data/train-00000-of-00002.parquet"]
    before["README.md"] = (
        b"---\nconfigs:\n- config_name: default\n  data_files:\n  - split: train\n"
        b"    path: data/train-*.parquet\n- config_name: raw\n  data_files:\n  - split: train\n"
        b"    path: raw/*.parquet\n---\n"
    )
    _Hub.add("org/tickets", _SHA, before)
    spec = _spec(
        "SELECT * FROM tickets",
        sources=[_source("tickets", config="raw", files=["raw/a.parquet"])],
        output_repo_id="org/tickets",
        output_split="train",
    )
    _launch(monkeypatch, run, spec)
    assert await ds.main() == 1
    assert "did not read it" in _error(run)
    assert not _called("commit_staged")
    after = _Hub.head_files("org/tickets")
    assert after["data/train-00000-of-00002.parquet"] == before["data/train-00000-of-00002.parquet"]


async def test_an_existing_split_the_save_did_not_read_is_not_overwritten(
    monkeypatch: pytest.MonkeyPatch, run: dict[str, Any]
) -> None:
    before = dict(_Hub.repos["org/tickets"]["history"][_SHA])
    before["data/test-00000-of-00001.parquet"] = b"a sealed test split"
    _Hub.add("org/tickets", _SHA, before)
    spec = _spec(
        "SELECT * FROM tickets",
        sources=[_source("tickets")],
        output_repo_id="org/tickets",
        output_split="test",
    )
    _launch(monkeypatch, run, _spec("SELECT * FROM tickets") | spec)
    assert await ds.main() == 1
    assert "did not read it" in _error(run)
    assert not _called("commit_staged")
    assert (
        _Hub.head_files("org/tickets")["data/test-00000-of-00001.parquet"] == b"a sealed test split"
    )


async def test_a_moved_head_refuses_the_commit(
    monkeypatch: pytest.MonkeyPatch, run: dict[str, Any]
) -> None:
    moved = dict(_Hub.repos["org/tickets"]["history"][_SHA])
    moved["data/other-00000-of-00001.parquet"] = b"pushed by someone else"
    _Hub.add("org/tickets", "f" * 40, moved)  # the head moves past the pinned source commit
    spec = _spec(
        "SELECT * FROM tickets",
        sources=[_source("tickets")],
        output_repo_id="org/tickets",
        output_split="urgent",
    )
    _launch(monkeypatch, run, spec)
    assert await ds.main() == 1
    assert "has moved past the pinned commit 0123456" in _error(run)
    # Found before the query: nothing was downloaded or pushed.
    assert not _called("download", "commit_staged")
    assert _Hub.repos["org/tickets"]["head"] == "f" * 40


async def test_a_repo_whose_other_files_the_card_does_not_describe_is_not_written(
    monkeypatch: pytest.MonkeyPatch, run: dict[str, Any]
) -> None:
    _Hub.add(_OUT, "e" * 40, {".gitattributes": b"", "train.csv": b"a\n1\n"})
    _launch(monkeypatch, run, _spec(_JOIN))
    assert await ds.main() == 1
    assert "does not describe (train.csv)" in _error(run)
    assert not _called("commit_staged")


async def test_a_public_output_repo_is_refused_before_any_source_is_read(
    monkeypatch: pytest.MonkeyPatch, run: dict[str, Any]
) -> None:
    _Hub.add(_OUT, "e" * 40, {".gitattributes": b""}, private=False)
    _launch(monkeypatch, run, _spec(_JOIN))
    assert await ds.main() == 1
    assert "is public" in _error(run)
    assert not _called("list", "download", "create_repo")


async def test_a_save_without_a_write_token_is_refused(
    monkeypatch: pytest.MonkeyPatch, run: dict[str, Any]
) -> None:
    run["secrets"].write_text("{}")
    _launch(monkeypatch, run, _spec(_JOIN))
    assert await ds.main() == 1
    assert "write token" in _error(run)
    assert not _called("download", "create_repo", "repo_head")


async def test_an_empty_result_creates_no_repo_and_pushes_nothing(
    monkeypatch: pytest.MonkeyPatch, run: dict[str, Any]
) -> None:
    _launch(monkeypatch, run, _spec("SELECT * FROM tickets WHERE ticket < 0"))
    assert await ds.main() == 1
    assert "no rows" in _error(run)
    assert not _called("create_repo", "commit_staged")
    assert _OUT not in _Hub.repos


async def test_a_result_past_the_row_cap_is_not_saved(
    monkeypatch: pytest.MonkeyPatch, run: dict[str, Any]
) -> None:
    _launch(monkeypatch, run, _spec("SELECT * FROM tickets", row_cap=11))
    assert await ds.main() == 1
    assert "row cap (11 rows)" in _error(run)
    assert not _called("create_repo", "commit_staged")
    assert not (run["home"] / "strata-dataset-saves" / "run7" / "data").exists()


async def test_a_result_past_the_output_cap_is_not_saved(
    monkeypatch: pytest.MonkeyPatch, run: dict[str, Any]
) -> None:
    sql = (
        "SELECT md5(x::VARCHAR) || md5((x + 1)::VARCHAR) AS h "
        "FROM (SELECT unnest(range(60000)) AS x FROM tickets)"
    )
    _launch(monkeypatch, run, _spec(sql, max_output_bytes=1024**2))
    assert await ds.main() == 1
    assert "output cap (1048576 bytes)" in _error(run)
    assert not _called("create_repo", "commit_staged")


async def test_an_engine_error_leaves_no_row_value_in_the_run_record(
    monkeypatch: pytest.MonkeyPatch, run: dict[str, Any]
) -> None:
    _launch(monkeypatch, run, _spec("SELECT CAST(text AS INTEGER) AS n FROM tickets"))
    assert await ds.main() == 1
    message = _error(run)
    assert message == (
        "the query failed: Conversion Error: a value could not be converted to the type the "
        "query asks for"
    )
    assert _SECRET_TEXT not in run["progress"].read_text()
    assert not _called("create_repo", "commit_staged")


async def test_a_failed_push_says_where_the_result_is(
    monkeypatch: pytest.MonkeyPatch, run: dict[str, Any]
) -> None:
    async def _refuse(*_a: Any, **_kw: Any) -> str:
        raise RuntimeError(f"push refused for {_TOKEN}")

    monkeypatch.setattr(_Hub, "commit_staged", _refuse)
    _launch(monkeypatch, run, _spec(_JOIN))
    assert await ds.main() == 1
    message = _error(run)
    assert "the push failed" in message
    assert "strata-dataset-saves/run7" in message
    assert _TOKEN not in run["progress"].read_text()


async def test_a_commit_the_hub_did_not_make_is_recorded_as_already_present(
    monkeypatch: pytest.MonkeyPatch, run: dict[str, Any]
) -> None:
    async def _no_op(self: Any, staged: list[Any], repo_id: str, **kw: Any) -> str:
        del self, staged, repo_id
        return kw["parent_commit"]  # the Hub held this content already and answered its head

    monkeypatch.setattr(_Hub, "commit_staged", _no_op)
    _launch(monkeypatch, run, _spec(_JOIN))
    assert await ds.main() == 0
    receipt = json.loads((run["job"] / "receipt.json").read_text())
    assert receipt["dataset_save"]["already_present"] is True
    assert receipt["output"]["commit_sha"] == receipt["dataset_save"]["parent_commit"]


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


# ------------------------------ the engine ------------------------------


def _locked(tmp_path: Path, **kw: Any) -> tuple[Any, Path]:
    source = tmp_path / "src.parquet"
    duckdb.sql(
        f"COPY (SELECT range AS a, 'secret ' || range AS text, 300 + range AS big FROM range(12)) "
        f"TO '{source}' (FORMAT parquet)"
    )
    (tmp_path / "other.csv").write_text("a\n1\n")
    outdir = tmp_path / "out"
    outdir.mkdir()
    spec = ds.DatasetSaveSpec.model_validate(_spec("SELECT * FROM tickets", **kw))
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
        "SET max_temp_directory_size = '1TB'",
        "RESET allowed_directories",
        "COPY (SELECT 1) TO '{root}/evil.parquet' (FORMAT parquet)",
    ],
)
def test_the_engine_itself_refuses_what_the_validator_refuses(tmp_path: Path, sql: str) -> None:
    con, root = _locked(tmp_path)
    assert con.sql("SELECT count(*) FROM tickets").fetchall() == [(12,)]
    with pytest.raises(duckdb.Error):
        con.execute(sql.format(root=root))
    assert not (root / "evil.parquet").exists()


def test_the_spill_directory_is_bounded_by_the_output_cap(tmp_path: Path) -> None:
    con, _ = _locked(tmp_path, max_output_bytes=8 * 1024**2)
    assert con.sql("SELECT current_setting('max_temp_directory_size')").fetchall() == [("8.0 MiB",)]


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT error(text) FROM tickets",
        "SELECT strptime(text, '%Y') FROM tickets",
        "SELECT big::TINYINT FROM tickets",
        "SELECT a + 9223372036854775807 + big FROM tickets",
    ],
)
def test_engine_messages_carry_no_engine_text(tmp_path: Path, sql: str) -> None:
    con, _ = _locked(tmp_path)
    with pytest.raises(duckdb.Error) as caught:
        con.execute(sql).fetchall()
    raw = str(caught.value)
    assert "secret" in raw or "300" in raw or "9223372036854775807" in raw  # the engine leaks
    message = ds.engine_message(caught.value)
    label, _, hint = message.partition(": ")
    assert (label, hint) in set(ds._ENGINE_ERRORS.values())  # pyright: ignore[reportPrivateUsage]
    assert "secret" not in message
    assert not re.search(r"\d", message)


def test_an_unknown_engine_error_has_a_fixed_message() -> None:
    assert ds.engine_message(RuntimeError("secret 42")) == (
        "Engine Error: the query failed in the engine"
    )


def test_the_engine_reads_the_statement_as_exactly_one_select(tmp_path: Path) -> None:
    con, _ = _locked(tmp_path)
    ds._single_select(con, "SELECT * FROM tickets")  # pyright: ignore[reportPrivateUsage]
    ds._single_select(con, "SUMMARIZE tickets")  # pyright: ignore[reportPrivateUsage]
    # The engine's parse is a second check, not the first: it reads some non-SELECT forms
    # (`PRAGMA version`, `SHOW tables`) as SELECTs, which the validator refuses by their verb.
    for sql in ("SELECT 1; SELECT 2", "CREATE TABLE x AS SELECT 1", "EXPLAIN SELECT 1"):
        with pytest.raises(RunError, match="exactly one SELECT"):
            ds._single_select(con, sql)  # pyright: ignore[reportPrivateUsage]


def test_at_most_one_row_past_the_cap_is_written(tmp_path: Path) -> None:
    con, root = _locked(tmp_path)
    spec = ds.DatasetSaveSpec.model_validate(_spec("SELECT * FROM tickets", row_cap=3))
    result = ds._run_query(con, spec, root / "out" / "data")  # pyright: ignore[reportPrivateUsage]
    assert result["rows"] == 4
    written = duckdb.sql(
        f"SELECT count(*) FROM read_parquet('{root}/out/data/*.parquet')"
    ).fetchone()
    assert written == (4,)


def _phase_sink(phases: list[str]) -> Any:
    def phase(message: str, *, stage: Any = None) -> None:
        phases.append(message)

    return phase


async def test_a_query_past_its_time_limit_is_interrupted_quietly(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    con, _ = _locked(tmp_path)
    spec = ds.DatasetSaveSpec.model_validate(_spec("SELECT * FROM tickets")).model_copy(
        update={"timeout_s": 0.2, "sql": "SELECT count(*) FROM range(1000000000000)"}
    )
    phases: list[str] = []
    loop = asyncio.get_running_loop()
    started = loop.time()
    with caplog.at_level(logging.DEBUG, logger="asyncio"), pytest.raises(RunError, match="time"):
        await ds._execute_query(  # pyright: ignore[reportPrivateUsage]
            con, spec, tmp_path / "out" / "data", _phase_sink(phases)
        )
    assert loop.time() - started < 30
    assert phases[0] == "Running the query"
    # The interrupted worker's exception is taken, never reported as unretrieved.
    assert not [r for r in caplog.records if r.name == "asyncio"]


async def test_a_stop_between_statements_keeps_the_next_one_from_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    con, _ = _locked(tmp_path)
    real = ds._single_select  # pyright: ignore[reportPrivateUsage]

    def _slow(con: Any, sql: str) -> None:
        real(con, sql)
        time.sleep(0.5)  # the deadline passes here, while no statement is running

    monkeypatch.setattr(ds, "_single_select", _slow)
    spec = ds.DatasetSaveSpec.model_validate(_spec("SELECT * FROM tickets")).model_copy(
        update={
            "timeout_s": 0.1,
            "sql": "SELECT md5(range::VARCHAR) AS h FROM range(3000000000) ORDER BY h",
        }
    )
    started = time.monotonic()
    with pytest.raises(RunError, match="time limit"):
        await ds._execute_query(  # pyright: ignore[reportPrivateUsage]
            con, spec, tmp_path / "out" / "data", _phase_sink([])
        )
    assert time.monotonic() - started < 10
    assert not (tmp_path / "out" / "data").exists()


async def test_writing_past_the_output_cap_is_interrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ds, "_WATCH_INTERVAL_S", 0.01)
    monkeypatch.setattr(ds, "SHARD_BYTES", 1)
    monkeypatch.setattr(ds, "ROW_GROUP_ROWS", 2048)
    con, _ = _locked(tmp_path)
    spec = ds.DatasetSaveSpec.model_validate(_spec("SELECT * FROM tickets")).model_copy(
        update={
            "max_output_bytes": 1,
            "sql": "SELECT md5(range::VARCHAR) AS h FROM range(50000000)",
        }
    )
    with pytest.raises(RunError, match="while it was written"):
        await ds._execute_query(  # pyright: ignore[reportPrivateUsage]
            con, spec, tmp_path / "out" / "data", _phase_sink([])
        )
