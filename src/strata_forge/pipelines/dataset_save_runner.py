"""Dataset save runner: run one read-only SQL query over pinned Parquet and push the result.

Spec: ``DatasetSaveSpec`` (inert JSON in ``STRATA_RUN_CONFIG``). It names the sources (each a Hub
dataset repo at a full 40-character commit, one split, and the Parquet files of that split at that
commit, each read as one named view), the statement, a private output repo and the output split.

A save is for a result too large to build in a browser: the rows never pass through the control
plane. On the machine:

1. The output repo is looked up, never created yet: a public one is refused, and when it is also a
   source its head must still be the commit it is read at.
2. Every source is checked at its commit: each listed file must exist there and belong to the
   source's declared split, by the card's ``data_files`` at that commit or, with none, by the
   Hub's shard naming (:func:`~strata_forge.pipelines._dataset_card.check_split_files`). Then
   exactly those files are downloaded into the job's working directory with the run's credential.
3. DuckDB opens in memory with extension autoloading and autoinstalling off and a bounded spill
   directory, one view per source over exactly its downloaded files. Then external access is
   switched OFF, with the downloaded files and the output directory as the only allowed paths,
   and the configuration is LOCKED, so the statement cannot read another file or URL, attach a
   database, install or load an extension, or change a setting, whatever it says.
4. The statement has already passed :func:`~strata_forge.datasets.readonly_sql.validate_read_only_sql`
   over the source names when the spec was parsed; the engine parses it again and it must be
   exactly one ``SELECT``. It runs once and is written as Parquet shards, interrupted past
   ``timeout_s`` or as soon as what it wrote passes ``max_output_bytes``. A result with no rows,
   more than ``row_cap`` rows or more than ``max_output_bytes`` is refused and nothing is pushed.
5. Only then is the output repo created (private) when missing. One commit, on top of a known
   parent (the source's pinned commit when the output repo is also a source, else the head read
   just before), writes ``data/<split>-NNNNN-of-NNNNN.parquet``, replacing exactly that split's
   previous Hub-named shards, ``saves/<split>/query.sql`` and ``saves/<split>/manifest.json``, and
   the card with this split's ``data_files`` merged in. Every other split and file carries over
   unchanged; a moved head makes the Hub refuse the commit.

Held-out data stays held out, as in a dataset recipe: a save that reads any split not classified
as training (:func:`~strata_forge.datasets.recipe.split_class`) must name its output split as held
out. Every declared source counts as read. A save never overwrites a split it did not read: an
output split that already exists in the output repo is replaced only when the save read that split
from that repo through the same config (filter ``train``, save it as the new ``train``). The split is written into the
card's default config, which the receipt names.

``receipt.json`` in the job's working directory records the output repo and the exact commit, the
row count, the bytes written, the files, and the columns with their types; it holds no row value.
An error from the engine is reported by its class and a fixed explanation only, never the
engine's text, which can quote a row value.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
import shutil
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

from strata_forge.datasets.readonly_sql import is_relation_name, validate_read_only_sql
from strata_forge.datasets.recipe import split_class
from strata_forge.pipelines._common import (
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
from strata_forge.pipelines._dataset_card import (
    CardError,
    check_split_files,
    merge_card,
    shard_regex,
)
from strata_forge.storage import HFHubClient
from strata_forge.training.progress import JsonlProgressWriter, ProgressEvent

if TYPE_CHECKING:
    from strata_forge.pipelines._common import PhaseSink, RunSecrets

__all__ = [
    "DEFAULT_OUTPUT_BYTES",
    "MAX_COLUMNS_RECORDED",
    "MAX_FILES_PER_SOURCE",
    "MAX_OUTPUT_BYTES",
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
#: At most this many sources (views) one statement reads.
MAX_SOURCES = 8
MAX_FILES_PER_SOURCE = 4096
MAX_SQL_CHARS = 32 * 1024
#: The size each output Parquet shard is cut at (DuckDB's ``FILE_SIZE_BYTES``, approximate).
SHARD_BYTES = 512 * 1024**2
#: Rows per Parquet row group (DuckDB's default); a shard is cut between row groups.
ROW_GROUP_ROWS = 122_880
#: What a save may write, and spill, by default and at most.
DEFAULT_OUTPUT_BYTES = 50 * 1024**3
MAX_OUTPUT_BYTES = 1024**4
#: The receipt lists at most this many columns (and always the total).
MAX_COLUMNS_RECORDED = 1024
#: How many source files download at once.
_DOWNLOAD_CONCURRENCY = 4
#: How often the running query's output size and time are checked.
_WATCH_INTERVAL_S = 1.0
#: How often a stopping worker is interrupted again until it has stopped.
_INTERRUPT_POLL_S = 0.05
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

# Every engine error is reported as its class and one of these fixed explanations. The engine's
# own text never leaves the machine: it can quote a value (a cast's input, an `error()` argument,
# an overflowing number, the statement echoed around a caret).
_ENGINE_ERRORS: dict[str, tuple[str, str]] = {
    "ConversionException": (
        "Conversion Error",
        "a value could not be converted to the type the query asks for",
    ),
    "OutOfRangeException": (
        "Out of Range Error",
        "a value or a computed result is outside the range of its type",
    ),
    "InvalidInputException": (
        "Invalid Input Error",
        "a function was given input it cannot read",
    ),
    "TypeMismatchException": (
        "Type Mismatch Error",
        "the query combines values of incompatible types",
    ),
    "BinderException": (
        "Binder Error",
        "the query names a column, table or function that does not exist here, or calls one "
        "with arguments it does not take",
    ),
    "CatalogException": (
        "Catalog Error",
        "the query names a table, function or type that does not exist here",
    ),
    "ParserException": ("Parser Error", "the query is not valid DuckDB SQL"),
    "SyntaxException": ("Syntax Error", "the query is not valid DuckDB SQL"),
    "NotImplementedException": (
        "Not Implemented Error",
        "the query uses something DuckDB does not support",
    ),
    "OutOfMemoryException": (
        "Out of Memory Error",
        "the query needs more memory than the save allows; raise memory_limit_mb or narrow "
        "the query",
    ),
    "PermissionException": (
        "Permission Error",
        "the query tried to reach something other than its sources",
    ),
    "IOException": (
        "IO Error",
        "a source file could not be read or the output could not be written; the spill or "
        "output space may be full",
    ),
    "InterruptException": ("Interrupted", "the query was stopped"),
}
_ENGINE_FALLBACK = ("Engine Error", "the query failed in the engine")


class SaveSource(BaseModel):
    """One pinned source: the Parquet files of one split of a Hub dataset at a full commit,
    read by the statement as the view ``name``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1, max_length=63)
    hf_repo_id: str = Field(pattern=_REPO)
    revision: str = Field(pattern=_SHA)
    config: str | None = Field(default=None, min_length=1, max_length=128)
    split: str = Field(min_length=1, max_length=128, pattern=_SPLIT)
    # The split's Parquet files at `revision`. The runner checks each belongs to `split` there.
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
    # What the result may take on disk, and what the engine may spill while it runs.
    max_output_bytes: StrictInt = Field(
        default=DEFAULT_OUTPUT_BYTES, ge=1024**2, le=MAX_OUTPUT_BYTES
    )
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
        if len({s.revision for s in self.own_sources}) > 1:
            msg = "the output repo is read at two commits; a save into it needs one parent"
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
    def own_sources(self) -> tuple[SaveSource, ...]:
        """The sources read from the output repo itself (a new version of a dataset)."""
        lowered = self.output_repo_id.lower()
        return tuple(s for s in self.sources if s.hf_repo_id.lower() == lowered)


def load_spec(*, writer: JsonlProgressWriter | None = None) -> DatasetSaveSpec:
    spec = load_config(DatasetSaveSpec, writer=writer)
    validate_repo_id(spec.output_repo_id, "output repo")
    for source in spec.sources:
        validate_repo_id(source.hf_repo_id, "source dataset")
    return spec


def engine_message(exc: BaseException) -> str:
    """An engine error as it may leave the machine: its class and a fixed explanation only."""
    for cls in type(exc).__mro__:
        if cls.__name__ in _ENGINE_ERRORS:
            label, hint = _ENGINE_ERRORS[cls.__name__]
            return f"{label}: {hint}"
    label, hint = _ENGINE_FALLBACK
    return f"{label}: {hint}"


# ------------------------------ sources ------------------------------


async def _check_sources(
    spec: DatasetSaveSpec, hub: HFHubClient, cards: Path
) -> dict[tuple[str, str], set[str]]:
    """Every source's files exist at its commit and belong to its declared split there.

    Returns each pinned repo's file listing, which a save into a source's own repo reuses.
    """
    listings: dict[tuple[str, str], set[str]] = {}
    texts: dict[tuple[str, str], str | None] = {}
    for source in spec.sources:
        key = (source.hf_repo_id, source.revision)
        if key not in listings:
            try:
                listed = await hub.list_repo_files(
                    source.hf_repo_id, repo_type="dataset", revision=source.revision
                )
            except Exception as exc:
                msg = (
                    f"could not list source {source.name!r} "
                    f"({source.hf_repo_id}@{source.revision[:7]}): {exc}"
                )
                raise RunError(msg) from exc
            listings[key] = set(listed)
            texts[key] = None
            if "README.md" in listings[key]:
                path = await hub.download_file(
                    source.hf_repo_id,
                    "README.md",
                    local_dir=cards / f"{len(texts)}",
                    repo_type="dataset",
                    revision=source.revision,
                )
                texts[key] = path.read_text(encoding="utf-8")
        missing = [f for f in source.files if f not in listings[key]]
        if missing:
            msg = (
                f"source {source.name!r}: {len(missing)} file(s) are not in "
                f"{source.hf_repo_id} at {source.revision[:7]}"
            )
            raise RunError(msg)
        problem = check_split_files(texts[key], source.config, source.split, list(source.files))
        if problem is not None:
            msg = f"source {source.name!r} is not split {source.split!r} at its commit: {problem}"
            raise RunError(msg)
    return listings


async def _download_sources(
    spec: DatasetSaveSpec, hub: HFHubClient, root: Path
) -> dict[str, list[Path]]:
    """Every source file at its commit, under ``root/<source>/``; nothing else is fetched."""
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
        "max_temp_directory_size": f"{spec.max_output_bytes} bytes",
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


def _dir_bytes(path: Path) -> int:
    if not path.is_dir():
        return 0
    total = 0
    for child in path.iterdir():
        try:
            total += child.stat().st_size
        except OSError:  # a file renamed or removed while it is counted
            continue
    return total


def _run_query(
    con: Any, spec: DatasetSaveSpec, data_dir: Path, stop: threading.Event | None = None
) -> dict[str, Any]:
    """Run the statement once, write it as shards, and count what was written.

    ``stop`` is checked before every statement: an interrupt reaches only a statement that is
    running, so a stop that lands between two of them must keep the next one from starting.
    """
    halt = stop if stop is not None else threading.Event()

    def _go_on() -> None:
        if halt.is_set():
            msg = "the query was stopped"
            raise RunError(msg)

    _go_on()
    _single_select(con, spec.sql)
    _go_on()
    result = con.sql(spec.sql)
    if result is None:  # pragma: no cover - a SELECT always yields a relation
        msg = "the query returned no relation"
        raise RunError(msg)
    columns = [
        {"name": str(name), "type": str(kind)}
        for name, kind in zip(result.columns, result.types, strict=True)
    ]
    # One row past the cap is enough to know the cap was passed, and is all that is written.
    _go_on()
    result.limit(spec.row_cap + 1).create_view(_RESULT_VIEW)
    _go_on()
    con.execute(
        f"COPY (FROM {_identifier(_RESULT_VIEW)}) TO {_literal(str(data_dir))} "
        f"(FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE {ROW_GROUP_ROWS}, "
        f"FILE_SIZE_BYTES {SHARD_BYTES}, "
        f"FILENAME_PATTERN 'part-{{i}}')"
    )
    files = _shards(data_dir, spec.output_split)
    rows = 0
    if files:
        _go_on()
        counted = con.read_parquet([str(p) for p in files]).aggregate("count(*)").fetchone()
        rows = int(counted[0]) if counted else 0
    return {"columns": columns, "files": files, "rows": rows}


async def _settle(work: asyncio.Future[Any], con: Any, stop: threading.Event) -> None:
    """Stop the worker and wait for it, taking its exception so nothing reports it.

    The stop flag keeps a statement the worker has not begun from starting, and the interrupt
    is repeated while it runs, because an interrupt sent between two statements reaches neither.
    """
    stop.set()
    while not work.done():
        con.interrupt()
        await asyncio.wait({work}, timeout=_INTERRUPT_POLL_S)
    if not work.cancelled():
        work.exception()


async def _execute_query(
    con: Any, spec: DatasetSaveSpec, data_dir: Path, phase: PhaseSink
) -> dict[str, Any]:
    """:func:`_run_query` off the event loop, interrupted past ``timeout_s``, as soon as its
    output passes ``max_output_bytes``, or on cancellation."""
    duckdb: Any = __import__("duckdb")
    loop = asyncio.get_running_loop()
    deadline = loop.time() + spec.timeout_s
    stop = threading.Event()
    work = asyncio.ensure_future(asyncio.to_thread(_run_query, con, spec, data_dir, stop))
    stopped: str | None = None
    try:
        async with ticking_phase(phase, "Running the query", stage="run"):
            while not work.done():
                remaining = deadline - loop.time()
                if remaining <= 0:
                    stopped = (
                        f"the query ran past its time limit ({spec.timeout_s:g} s) and was stopped"
                    )
                elif _dir_bytes(data_dir) > spec.max_output_bytes:
                    stopped = (
                        f"the result passed the save's output cap ({spec.max_output_bytes} bytes) "
                        "while it was written, and the query was stopped"
                    )
                if stopped is not None:
                    await _settle(work, con, stop)
                    raise RunError(stopped)
                await asyncio.wait({work}, timeout=min(_WATCH_INTERVAL_S, remaining))
    except asyncio.CancelledError:
        await _settle(work, con, stop)
        raise
    try:
        return work.result()
    except RunError:
        raise
    except duckdb.Error as exc:
        msg = f"the query failed: {engine_message(exc)}"
        raise RunError(msg) from None


# ------------------------------ outputs ------------------------------


def _new_card_body(spec: DatasetSaveSpec) -> str:
    lines = [
        "",
        "# Dataset save",
        "",
        f"Saved by a Strata dataset save: `saves/{spec.output_split}/query.sql` is the read-only "
        f"query that made split `{spec.output_split}`, and `saves/{spec.output_split}/manifest.json` "
        "records every source it read, each at a pinned commit.",
        "",
    ]
    if spec.holdout_sources:
        lines += [
            "It was made from data that is not a training split, so its split is held out.",
            "",
        ]
    return "\n".join(lines)


def _manifest(
    spec: DatasetSaveSpec,
    result: dict[str, Any],
    written: int,
    files: list[str],
    query_sha256: str,
) -> dict[str, Any]:
    return {
        "schema": MANIFEST_SCHEMA,
        "kind": _KIND,
        "engine": manifest_engine(spec.engine_version, _PACKAGES),
        "query_sha256": query_sha256,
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
        "max_output_bytes": spec.max_output_bytes,
        "output": {
            "split": spec.output_split,
            "held_out": split_class(spec.output_split) == "held_out",
            "rows": result["rows"],
            "bytes": written,
            "files": files,
            "columns": result["columns"],
        },
        "files": {"data": files, "query": f"saves/{spec.output_split}/query.sql"},
    }


def _fresh(path: Path) -> Path:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


async def _parent(
    spec: DatasetSaveSpec, hub: HFHubClient, out_repo: str
) -> tuple[str, list[str], str | None]:
    """The commit the save builds on, the repo's paths there, and its card text (if any)."""
    own = spec.own_sources
    if own:
        parent: str | None = own[0].revision
    else:
        head = await hub.repo_head(out_repo, repo_type="dataset")
        parent = head.commit if head is not None else None
    if parent is None:
        msg = f"the output repo {out_repo} has no commit to build the save on"
        raise RunError(msg)
    listed = list(await hub.list_repo_files(out_repo, repo_type="dataset", revision=parent))
    card: str | None = None
    if "README.md" in listed:
        path = await hub.download_file(
            out_repo,
            "README.md",
            local_dir=Path.cwd() / "output-card",
            repo_type="dataset",
            revision=parent,
        )
        card = path.read_text(encoding="utf-8")
    return parent, listed, card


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
    reader = HFHubClient(token=secrets.hub_credential())
    async with ticking_phase(phase, "Checking the output repo", stage="load_model"):
        # Looked up, not created: the repo is created only once there is a result to push.
        try:
            head = await hub.repo_head(out_repo, repo_type="dataset")
        except Exception as exc:
            msg = f"could not read the output repo {out_repo}: {exc}"
            raise RunError(msg) from exc
        if head is not None and not head.private:
            msg = (
                f"the output repo {out_repo} is public; results are pushed only to a private "
                "repo. Make it private or choose another output repo"
            )
            raise RunError(msg)
        own = spec.own_sources
        if own and head is None:
            msg = f"the output repo {out_repo} is a source but could not be read"
            raise RunError(msg)
        if own and head is not None and head.commit != own[0].revision:
            # The commit would be refused at push time anyway; failing here spares the query.
            msg = (
                f"the output repo {out_repo} has moved past the pinned commit "
                f"{own[0].revision[:7]} it is read at; pin its head and save again"
            )
            raise RunError(msg)

    workdir = Path.cwd()
    outdir = results_dir(spec.run_id, name=_RESULTS_DIR_NAME)
    if outdir == workdir:  # no usable run id: never clear the job's own working directory
        outdir = workdir / "dataset-save-output"
    data_dir = outdir / "data"
    async with ticking_phase(phase, "Checking the pinned sources", stage="load_model"):
        await _check_sources(spec, reader, workdir / "source-cards")
    async with ticking_phase(phase, "Downloading the pinned sources", stage="load_model"):
        sources = await _download_sources(spec, reader, workdir / "sources")
    _fresh(outdir)
    scratch = _fresh(workdir / "dataset-save-scratch")

    emit(writer, ProgressEvent(kind="start", stage="run"))
    con = _connect(spec, scratch)
    try:
        try:
            await asyncio.to_thread(_lock_down, con, sources, outdir)
        except Exception as exc:
            msg = f"could not open the sources as views: {engine_message(exc)}"
            raise RunError(msg) from None
        result = await _execute_query(con, spec, data_dir, phase)
    except BaseException:
        shutil.rmtree(data_dir, ignore_errors=True)
        raise
    finally:
        con.close()
        shutil.rmtree(scratch, ignore_errors=True)
    files: list[Path] = result["files"]
    written = sum(p.stat().st_size for p in files)
    refusal: str | None = None
    if result["rows"] == 0:
        refusal = "the query returned no rows, so nothing was saved"
    elif result["rows"] > spec.row_cap:
        refusal = (
            f"the query returned more than the save's row cap ({spec.row_cap} rows); "
            "nothing was saved"
        )
    elif written > spec.max_output_bytes:
        refusal = (
            f"the result is larger than the save's output cap ({spec.max_output_bytes} bytes); "
            "nothing was saved"
        )
    if refusal is not None:
        shutil.rmtree(data_dir, ignore_errors=True)
        raise RunError(refusal)

    split = spec.output_split
    relative = [f"data/{p.name}" for p in files]
    saves = outdir / "saves" / split
    saves.mkdir(parents=True, exist_ok=True)
    query = saves / "query.sql"
    query.write_text(spec.sql if spec.sql.endswith("\n") else spec.sql + "\n", encoding="utf-8")
    query_sha256 = hashlib.sha256(query.read_bytes()).hexdigest()
    manifest = _manifest(spec, result, written, relative, query_sha256)
    manifest_path = await asyncio.to_thread(write_manifest, manifest, saves)
    upload: dict[str, Path] = dict(zip(relative, files, strict=True))
    upload[f"saves/{split}/query.sql"] = query
    upload[f"saves/{split}/manifest.json"] = manifest_path
    try:
        async with ticking_phase(phase, "Pushing the dataset to the Hub", stage="push"):
            # Created now, private, when missing; refused if it was made public meanwhile.
            await ensure_private_output(hub, out_repo)
            parent, existing, card = await _parent(spec, hub, out_repo)
            try:
                merged = merge_card(
                    card,
                    existing,
                    split,
                    relative,
                    list(upload),
                    _new_card_body(spec),
                    read=[(s.config, s.split) for s in spec.own_sources],
                )
            except CardError as exc:
                raise RunError(f"the save cannot update the repo's card: {exc}") from None
            card_path = outdir / "README.md"
            card_path.write_text(merged.text, encoding="utf-8")
            upload["README.md"] = card_path
            # Staged one file at a time (a large shard's content uploaded now, so a re-run does not
            # send it again), then ONE commit that also deletes this split's previous shards.
            staged = [
                await hub.stage_file(local, path, out_repo, repo_type="dataset")
                for path, local in upload.items()
            ]
            replaced = shard_regex(split)
            deletions = [p for p in existing if replaced.fullmatch(p) and p not in upload]
            pushed = await hub.commit_staged(
                staged,
                out_repo,
                repo_type="dataset",
                commit_message=f"save split {split} from a read-only query ({result['rows']} rows)",
                parent_commit=parent,
                deletions=deletions,
            )
    except RunError:
        raise
    except Exception as exc:
        msg = f"the dataset is on the machine at {outdir}, but the push failed: {exc}"
        raise RunError(msg) from exc
    # The exact commit the push made, or None when the Hub reported none: the control plane
    # records a dataset version only from an exact commit.
    commit = commit_oid(pushed)
    # When the parent already held exactly this content the Hub makes no commit and answers with
    # the head it has: the save's content is at that commit, and the receipt says so.
    already_present = commit is not None and commit == parent
    receipt = build_receipt(_KIND, manifest_path, (out_repo, commit), rows={split: result["rows"]})
    columns: list[dict[str, str]] = result["columns"]
    receipt["dataset_save"] = {
        "split": split,
        "config": merged.config,
        "held_out": split_class(split) == "held_out",
        "parent_commit": parent,
        "already_present": already_present,
        "bytes": written,
        "files": relative,
        "columns": columns[:MAX_COLUMNS_RECORDED],
        "columns_total": len(columns),
        "query_sha256": query_sha256,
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
