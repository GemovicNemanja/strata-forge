"""Dataset save runner: run one read-only SQL query over pinned Parquet and push the result.

Spec: ``DatasetSaveSpec`` (inert JSON in ``STRATA_RUN_CONFIG``). It names the sources (each a Hub
dataset repo at a full 40-character commit, one split, and the Parquet files of that split at that
commit, each read as one named view), the statement, and a private output repo.

A save is for a result too large to build in a browser: the rows never pass through the control
plane. On the machine:

1. The output repo is checked (created private when missing, refused when public).
2. Every source file is downloaded at its commit with the run's Hub credential into the job's
   working directory, and nothing else is.
3. DuckDB opens in memory with extension autoloading and autoinstalling off, one view per source
   over exactly its downloaded files. Then external access is switched OFF, with the downloaded
   files and the output directory as the only allowed paths, and the configuration is LOCKED, so
   the statement cannot read another file or URL, attach a database, install or load an
   extension, or change a setting, whatever it says.
4. The statement has already passed :func:`~strata_forge.datasets.readonly_sql.validate_read_only_sql`
   over the source names when the spec was parsed (one ``SELECT`` / ``WITH`` / ``SUMMARIZE``, no
   file, URL, settings or catalog function, no relation but the views and its own CTEs); the
   engine then parses it again and it must be exactly one ``SELECT`` statement. It runs once, with
   a time limit, and its result is written as Parquet shards of about ``SHARD_BYTES``. A result
   with no rows, or with more than ``row_cap`` rows, is refused and nothing is pushed.
5. One commit makes the result the repo's managed content (``MANAGED_PATHS``):
   ``data/<split>-NNNNN-of-NNNNN.parquet``, ``query.sql`` (the statement), ``manifest.json`` (kind
   ``dataset_save``: every source pin and file, the statement's digest, the counts) and
   ``README.md`` (the card's split layout). Anything else in the repo is left alone.

Held-out data stays held out, as in a dataset recipe: a save that reads any split not classified
as training (:func:`~strata_forge.datasets.recipe.split_class`) must name its output split as held
out. Every declared source counts as read.

``receipt.json`` in the job's working directory records the output repo and the exact commit, the
row count, the bytes written, the files, and the columns with their types; it holds no row value.
An error from the engine is reported by its category with every quoted part masked, because an
engine message can quote a value from a row and a run's messages leave the machine.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import re
import shutil
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

from strata_forge.datasets.readonly_sql import is_relation_name, validate_read_only_sql
from strata_forge.datasets.recipe import split_class
from strata_forge.pipelines._common import (
    MANIFEST_FILENAME,
    MANIFEST_SCHEMA,
    RunError,
    build_receipt,
    commit_oid,
    emit,
    ensure_private_output,
    load_config,
    manifest_engine,
    phase_sink,
    pushed_at,
    results_dir,
    runner_main,
    ticking_phase,
    validate_repo_id,
    write_manifest,
    write_receipt,
)
from strata_forge.storage import HFHubClient
from strata_forge.training.progress import JsonlProgressWriter, ProgressEvent

if TYPE_CHECKING:
    from strata_forge.pipelines._common import PhaseSink, RunSecrets

__all__ = [
    "MANAGED_PATHS",
    "MAX_COLUMNS_RECORDED",
    "MAX_FILES_PER_SOURCE",
    "MAX_SOURCES",
    "MAX_SQL_CHARS",
    "ROW_GROUP_ROWS",
    "SHARD_BYTES",
    "DatasetSaveSpec",
    "SaveSource",
    "engine_message",
    "load_spec",
    "main",
]

_KIND = "dataset_save"
_RESULTS_DIR_NAME = "strata-dataset-saves"
#: The paths a save's commit owns in its repo; anything else there is left alone.
MANAGED_PATHS = ("data/", "query.sql", MANIFEST_FILENAME, "README.md")
#: At most this many sources (views) one statement reads.
MAX_SOURCES = 8
MAX_FILES_PER_SOURCE = 4096
MAX_SQL_CHARS = 32 * 1024
#: The size each output Parquet shard is cut at (DuckDB's ``FILE_SIZE_BYTES``, approximate).
SHARD_BYTES = 512 * 1024**2
#: Rows per Parquet row group (DuckDB's default); a shard is cut between row groups.
ROW_GROUP_ROWS = 122_880
#: The receipt lists at most this many columns (and always the total).
MAX_COLUMNS_RECORDED = 1024
#: How many source files download at once.
_DOWNLOAD_CONCURRENCY = 4
_MAX_ENGINE_MESSAGE_CHARS = 300
# The view the result is written from. A hyphen keeps it out of every source name.
_RESULT_VIEW = "strata-save-result"
_PACKAGES = ("duckdb", "huggingface_hub")

_NAME = r"^[a-z][a-z0-9_-]{0,63}$"
_SHA = r"^[0-9a-f]{40}$"
_REPO = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$"
_SPLIT = r"^[A-Za-z0-9_]+(?:[.-][A-Za-z0-9_]+)*$"
# A Parquet file's path in its repo: relative, segments that never start with a dot (so no `..`).
_PARQUET_PATH = re.compile(
    r"[A-Za-z0-9_-][A-Za-z0-9._-]*(?:/[A-Za-z0-9_-][A-Za-z0-9._-]*)*\.parquet"
)
_PART = re.compile(r"part-(\d+)\.parquet")
# Where DuckDB starts echoing the statement around an error (``LINE 1: ...`` and a caret).
_LINE_CONTEXT = re.compile(r"\n\s*LINE \d+:")
_VALUE_ECHO = re.compile(r"\s*\b(?:Input|input)\s*:.*$", re.DOTALL)


class SaveSource(BaseModel):
    """One pinned source: the Parquet files of one split of a Hub dataset at a full commit,
    read by the statement as the view ``name``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1, max_length=63)
    hf_repo_id: str = Field(pattern=_REPO)
    revision: str = Field(pattern=_SHA)
    config: str | None = Field(default=None, min_length=1, max_length=128)
    split: str = Field(min_length=1, max_length=128, pattern=_SPLIT)
    files: tuple[str, ...] = Field(min_length=1, max_length=MAX_FILES_PER_SOURCE)
    # The project dataset version this pin came from, when it came from one.
    dataset_version: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")

    @field_validator("name")
    @classmethod
    def _a_plain_view_name(cls, value: str) -> str:
        if not is_relation_name(value):
            msg = (
                f"source name {value!r} must be a plain lowercase name (letters, digits, '_') "
                "that is not a DuckDB catalog name"
            )
            raise ValueError(msg)
        return value

    @field_validator("files")
    @classmethod
    def _parquet_paths(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        bad = [p for p in value if len(p) > 512 or not _PARQUET_PATH.fullmatch(p)]
        if bad:
            msg = f"{len(bad)} file path(s) are not relative .parquet paths in the repo"
            raise ValueError(msg)
        if len(set(value)) != len(value):
            msg = "a source lists the same file twice"
            raise ValueError(msg)
        return value

    @property
    def holdout(self) -> bool:
        """Whether this split may hold held-out rows: anything not classified ``train``."""
        return split_class(self.split) != "train"


class DatasetSaveSpec(BaseModel):
    """The inert dataset-save spec the control plane delivers in ``STRATA_RUN_CONFIG``."""

    model_config = ConfigDict(extra="forbid")

    engine_version: str | None = None
    sources: tuple[SaveSource, ...] = Field(min_length=1, max_length=MAX_SOURCES)
    sql: str = Field(min_length=1, max_length=MAX_SQL_CHARS)
    output_repo_id: str = Field(pattern=_REPO)
    output_split: str = Field(default="train", pattern=_NAME)
    row_cap: StrictInt = Field(default=100_000_000, ge=1, le=2_000_000_000)
    memory_limit_mb: StrictInt | None = Field(default=None, ge=256, le=4 * 1024 * 1024)
    threads: StrictInt | None = Field(default=None, ge=1, le=256)
    timeout_s: float = Field(default=6 * 3600.0, ge=10, le=24 * 3600)
    progress_path: str | None = None
    run_id: str | None = None

    @model_validator(mode="after")
    def _a_read_only_save(self) -> DatasetSaveSpec:
        names = [s.name for s in self.sources]
        if len(set(names)) != len(names):
            msg = "two sources share a name"
            raise ValueError(msg)
        problem = validate_read_only_sql(self.sql, names)
        if problem is not None:
            msg = f"the query is not a read-only query over the sources: {problem}"
            raise ValueError(msg)
        lowered = self.output_repo_id.lower()
        if any(s.hf_repo_id.lower() == lowered for s in self.sources):
            msg = "the output repo is one of the sources; a save never writes over what it reads"
            raise ValueError(msg)
        held = self.holdout_sources
        if held and split_class(self.output_split) != "held_out":
            msg = (
                f"this save reads {', '.join(held)}, which is not a training split, so its output "
                f"split must be named as held out (such as test or validation); "
                f"{self.output_split!r} would relabel it"
            )
            raise ValueError(msg)
        return self

    @property
    def holdout_sources(self) -> tuple[str, ...]:
        return tuple(s.name for s in self.sources if s.holdout)

    @property
    def sql_sha256(self) -> str:
        return hashlib.sha256(self.sql.encode("utf-8")).hexdigest()


def load_spec(*, writer: JsonlProgressWriter | None = None) -> DatasetSaveSpec:
    spec = load_config(DatasetSaveSpec, writer=writer)
    validate_repo_id(spec.output_repo_id, "output repo")
    for source in spec.sources:
        validate_repo_id(source.hf_repo_id, "source dataset")
    return spec


def engine_message(exc: BaseException) -> str:
    """An engine error as it may leave the machine, with no value from a row in it.

    An engine message can quote a row value (``Could not convert string '...'``, a malformed JSON
    input), and a value can itself hold quotes or line breaks, so quotes are not paired: the text
    before the engine's ``LINE`` context is kept, anything after an ``Input:`` echo is dropped,
    and everything from the first quote character to the last is masked as one span. Whitespace
    is collapsed and the result capped.
    """
    text = _LINE_CONTEXT.split(str(exc), maxsplit=1)[0]
    text = _VALUE_ECHO.sub("", text)
    quotes = [i for i, ch in enumerate(text) if ch in "'\""]
    if quotes:
        first, last = quotes[0], quotes[-1]
        mark = text[first]
        text = text[:first] + mark + "..." + mark + (text[last + 1 :] if last > first else "")
    text = " ".join(text.split())
    return (text or type(exc).__name__)[:_MAX_ENGINE_MESSAGE_CHARS]


# ------------------------------ reading sources ------------------------------


async def _download_sources(
    spec: DatasetSaveSpec, token: str | Literal[False], root: Path
) -> dict[str, list[Path]]:
    """Every source file at its commit, under ``root/<source>/``; nothing else is fetched."""
    hub = HFHubClient(token=token)  # explicit: never the machine's own login
    gate = asyncio.Semaphore(_DOWNLOAD_CONCURRENCY)

    async def _one(source: SaveSource, path: str) -> Path:
        async with gate:
            try:
                local = await hub.download_file(
                    source.hf_repo_id,
                    path,
                    local_dir=root / source.name,
                    repo_type="dataset",
                    revision=source.revision,
                )
            except Exception as exc:
                msg = (
                    f"could not download {path} of source {source.name!r} "
                    f"({source.hf_repo_id}@{source.revision[:7]}): {exc}"
                )
                raise RunError(msg) from exc
        resolved = local.resolve()
        if not resolved.is_relative_to((root / source.name).resolve()) or not resolved.is_file():
            msg = f"source {source.name!r}: {path} did not download into the run's directory"
            raise RunError(msg)
        return resolved

    files: dict[str, list[Path]] = {}
    for source in spec.sources:
        files[source.name] = list(await asyncio.gather(*(_one(source, p) for p in source.files)))
    return files


# ------------------------------ the query ------------------------------


def _literal(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def _identifier(text: str) -> str:
    return '"' + text.replace('"', '""') + '"'


def _connect(spec: DatasetSaveSpec, scratch: Path) -> Any:
    try:
        duckdb: Any = __import__("duckdb")
    except ImportError as exc:
        msg = (
            "the [query] extra is required to run a dataset save: pip install 'strata-forge[query]'"
        )
        raise RunError(msg) from exc
    config: dict[str, Any] = {
        "autoinstall_known_extensions": False,
        "autoload_known_extensions": False,
        "allow_community_extensions": False,
        "temp_directory": str(scratch),
    }
    if spec.threads is not None:
        config["threads"] = spec.threads
    if spec.memory_limit_mb is not None:
        config["memory_limit"] = f"{spec.memory_limit_mb}MB"
    return duckdb.connect(":memory:", config=config)


def _lock_down(con: Any, sources: dict[str, list[Path]], outdir: Path) -> None:
    """One view per source over exactly its files, then external access off and the configuration
    locked: from here the connection reads those files and writes ``outdir`` and nothing else."""
    for name, paths in sources.items():
        listing = ", ".join(_literal(str(p)) for p in paths)
        # The name is a validated plain name and every path one this run downloaded, both quoted.
        con.execute(f"CREATE VIEW {_identifier(name)} AS SELECT * FROM read_parquet([{listing}])")  # noqa: S608
    con.execute("SET allowed_paths = ?", [[str(p) for paths in sources.values() for p in paths]])
    con.execute("SET allowed_directories = ?", [[str(outdir) + "/"]])
    con.execute("SET enable_external_access = false")
    con.execute("SET lock_configuration = true")


def _single_select(con: Any, sql: str) -> None:
    """The engine's own parse: exactly one statement, and a ``SELECT`` (SUMMARIZE is one)."""
    duckdb: Any = __import__("duckdb")
    statements: list[Any] = list(con.extract_statements(sql))
    if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
        msg = "the engine does not read the query as exactly one SELECT statement"
        raise RunError(msg)


def _shards(outdir: Path, split: str) -> list[Path]:
    """Rename DuckDB's ``part-<i>.parquet`` files to the Hub's ``<split>-NNNNN-of-NNNNN.parquet``."""
    if not outdir.is_dir():
        return []
    parts: list[tuple[int, Path]] = []
    for path in outdir.iterdir():
        found = _PART.fullmatch(path.name)
        if found is None:
            msg = f"unexpected file {path.name} in the output"
            raise RunError(msg)
        parts.append((int(found.group(1)), path))
    parts.sort()
    total = len(parts)
    named: list[Path] = []
    for index, (_, path) in enumerate(parts):
        target = path.with_name(f"{split}-{index:05d}-of-{total:05d}.parquet")
        path.rename(target)
        named.append(target)
    return named


def _run_query(con: Any, spec: DatasetSaveSpec, data_dir: Path) -> dict[str, Any]:
    """Run the statement once, write it as shards, and count what was written."""
    _single_select(con, spec.sql)
    result = con.sql(spec.sql)
    if result is None:  # pragma: no cover - a SELECT always yields a relation
        msg = "the query returned no relation"
        raise RunError(msg)
    columns = [
        {"name": str(name), "type": str(kind)}
        for name, kind in zip(result.columns, result.types, strict=True)
    ]
    # One row past the cap is enough to know the cap was passed.
    result.limit(spec.row_cap + 1).create_view(_RESULT_VIEW)
    con.execute(
        f"COPY (FROM {_identifier(_RESULT_VIEW)}) TO {_literal(str(data_dir))} "
        f"(FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE {ROW_GROUP_ROWS}, "
        f"FILE_SIZE_BYTES {SHARD_BYTES}, "
        f"FILENAME_PATTERN 'part-{{i}}')"
    )
    files = _shards(data_dir, spec.output_split)
    rows = 0
    if files:
        counted = con.read_parquet([str(p) for p in files]).aggregate("count(*)").fetchone()
        rows = int(counted[0]) if counted else 0
    return {"columns": columns, "files": files, "rows": rows}


async def _execute_query(
    con: Any, spec: DatasetSaveSpec, data_dir: Path, phase: PhaseSink
) -> dict[str, Any]:
    """:func:`_run_query` off the event loop, interrupted at ``timeout_s`` or on cancellation."""
    duckdb: Any = __import__("duckdb")
    work = asyncio.ensure_future(asyncio.to_thread(_run_query, con, spec, data_dir))
    try:
        async with ticking_phase(phase, "Running the query", stage="run"):
            return await asyncio.wait_for(asyncio.shield(work), spec.timeout_s)
    except TimeoutError:
        con.interrupt()
        with contextlib.suppress(Exception):
            await work
        msg = f"the query ran past its time limit ({spec.timeout_s:g} s) and was stopped"
        raise RunError(msg) from None
    except asyncio.CancelledError:
        con.interrupt()
        with contextlib.suppress(Exception):
            await work
        raise
    except RunError:
        raise
    except duckdb.Error as exc:
        msg = f"the query failed: {engine_message(exc)}"
        raise RunError(msg) from None


# ------------------------------ outputs ------------------------------


def _card(spec: DatasetSaveSpec) -> str:
    lines = [
        "---",
        "configs:",
        "- config_name: default",
        "  data_files:",
        f"  - split: {spec.output_split}",
        f"    path: data/{spec.output_split}-*.parquet",
        "---",
        "",
        "# Dataset save",
        "",
        "Saved by a Strata dataset save: `query.sql` is the read-only query that made it, and "
        "`manifest.json` records every source it read, each at a pinned commit.",
        "",
    ]
    if spec.holdout_sources:
        lines += [
            "It was made from data that is not a training split, so its split is held out.",
            "",
        ]
    return "\n".join(lines)


def _manifest(
    spec: DatasetSaveSpec, result: dict[str, Any], written: int, files: list[str]
) -> dict[str, Any]:
    return {
        "schema": MANIFEST_SCHEMA,
        "kind": _KIND,
        "engine": manifest_engine(spec.engine_version, _PACKAGES),
        "sql_sha256": spec.sql_sha256,
        "sources": [
            {
                "name": s.name,
                "hf_repo_id": s.hf_repo_id,
                "revision": s.revision,
                "config": s.config,
                "split": s.split,
                "files": list(s.files),
                "dataset_version": s.dataset_version,
            }
            for s in spec.sources
        ],
        "holdout_sources": list(spec.holdout_sources),
        "row_cap": spec.row_cap,
        "output": {
            "split": spec.output_split,
            "held_out": split_class(spec.output_split) == "held_out",
            "rows": result["rows"],
            "bytes": written,
            "files": files,
            "columns": result["columns"],
        },
        "files": {"data": files, "query": "query.sql"},
    }


def _fresh(path: Path) -> Path:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


# ------------------------------ execution ------------------------------


async def _execute(
    spec: DatasetSaveSpec, secrets: RunSecrets, writer: JsonlProgressWriter | None
) -> str:
    hf_token = secrets.hf_token_value()
    if not hf_token:
        msg = "a dataset save pushes its result, so it needs the account's Hugging Face write token"
        raise RunError(msg)
    phase = phase_sink(writer, hf_token)
    out_repo = validate_repo_id(spec.output_repo_id, "output repo")
    hub = HFHubClient(token=hf_token)  # EXPLICIT write token, never the ambient HF_TOKEN
    async with ticking_phase(phase, "Checking the output repo", stage="load_model"):
        await ensure_private_output(hub, out_repo)

    workdir = Path.cwd()
    outdir = results_dir(spec.run_id, name=_RESULTS_DIR_NAME)
    if outdir == workdir:  # no usable run id: never clear the job's own working directory
        outdir = workdir / "dataset-save-output"
    data_dir = outdir / "data"
    scratch = _fresh(workdir / "dataset-save-scratch")
    async with ticking_phase(phase, "Downloading the pinned sources", stage="load_model"):
        sources = await _download_sources(spec, secrets.hub_credential(), workdir / "sources")
    _fresh(outdir)

    emit(writer, ProgressEvent(kind="start", stage="run"))
    con = _connect(spec, scratch)
    try:
        try:
            await asyncio.to_thread(_lock_down, con, sources, outdir)
        except Exception as exc:
            msg = f"could not open the sources as views: {engine_message(exc)}"
            raise RunError(msg) from None
        result = await _execute_query(con, spec, data_dir, phase)
    finally:
        con.close()
        shutil.rmtree(scratch, ignore_errors=True)
    files: list[Path] = result["files"]
    if result["rows"] == 0:
        shutil.rmtree(data_dir, ignore_errors=True)
        msg = "the query returned no rows, so nothing was saved"
        raise RunError(msg)
    if result["rows"] > spec.row_cap:
        shutil.rmtree(data_dir, ignore_errors=True)
        msg = f"the query returned more than the save's row cap ({spec.row_cap} rows); nothing was saved"
        raise RunError(msg)

    async with ticking_phase(phase, "Writing the dataset", stage="push"):
        written = sum(p.stat().st_size for p in files)
        relative = [f"data/{p.name}" for p in files]
        upload: dict[str, Path] = dict(zip(relative, files, strict=True))
        query = outdir / "query.sql"
        query.write_text(spec.sql if spec.sql.endswith("\n") else spec.sql + "\n")
        upload["query.sql"] = query
        manifest = _manifest(spec, result, written, relative)
        upload[MANIFEST_FILENAME] = await asyncio.to_thread(write_manifest, manifest, outdir)
        card = outdir / "README.md"
        card.write_text(_card(spec))
        upload["README.md"] = card
    try:
        async with ticking_phase(phase, "Pushing the dataset to the Hub", stage="push"):
            await ensure_private_output(hub, out_repo)  # visibility can change during a run
            pushed = await hub.replace_files(
                {k: str(v) for k, v in upload.items()},
                out_repo,
                managed=MANAGED_PATHS,
                repo_type="dataset",
                commit_message=f"save a read-only query result ({result['rows']} rows)",
                branch=None,
            )
    except Exception as exc:
        msg = f"the dataset is on the machine at {outdir}, but the push failed: {exc}"
        raise RunError(msg) from exc
    # The exact commit the push made, or None when the Hub reported none: the control plane
    # records a dataset version only from an exact commit.
    commit = commit_oid(pushed)
    receipt = build_receipt(
        _KIND,
        upload[MANIFEST_FILENAME],
        (out_repo, commit),
        rows={spec.output_split: result["rows"]},
    )
    columns: list[dict[str, str]] = result["columns"]
    receipt["dataset_save"] = {
        "split": spec.output_split,
        "held_out": split_class(spec.output_split) == "held_out",
        "bytes": written,
        "files": relative,
        "columns": columns[:MAX_COLUMNS_RECORDED],
        "columns_total": len(columns),
        "sql_sha256": spec.sql_sha256,
        "holdout_sources": list(spec.holdout_sources),
        "sources": [
            {
                "name": s.name,
                "hf_repo_id": s.hf_repo_id,
                "revision": s.revision,
                "config": s.config,
                "split": s.split,
                "dataset_version": s.dataset_version,
            }
            for s in spec.sources
        ],
    }
    await asyncio.to_thread(write_receipt, receipt, workdir)
    metrics = {
        "rows": float(result["rows"]),
        "bytes": float(written),
        "files": float(len(files)),
        "columns": float(len(columns)),
    }
    emit(
        writer,
        ProgressEvent(
            kind="end", stage="push", metrics=metrics, message=pushed_at((out_repo, commit))
        ),
    )
    return out_repo


async def main() -> int:
    """Entry point: returns a process exit code (0 ok, 1 failure). Never leaks the token."""
    return await runner_main(
        lambda writer, secrets: _execute(load_spec(writer=writer), secrets, writer)
    )


if __name__ == "__main__":  # pragma: no cover
    sys.exit(asyncio.run(main()))
