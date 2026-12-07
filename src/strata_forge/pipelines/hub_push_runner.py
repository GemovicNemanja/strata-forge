"""Hub push runner: push a checked folder on this machine to a Hugging Face repo in ONE commit.

Spec: ``HubPushSpec`` (inert JSON in ``STRATA_RUN_CONFIG``). It names an absolute ``folder``, the
destination ``repo_id`` and ``repo_type`` (``model`` or ``dataset``), whether the destination must
be private, a ``commit_message``, optionally the ``parent_commit`` the commit must be made on, and
``expected``: the files a control plane checked in that folder, each with its relative path, size
and modification time in nanoseconds. The commit holds exactly those files; anything else in the
folder is never read.

The runner never creates or deletes a repo: the destination must exist. It takes the write token
only from the job's secrets file, like every runner here, and every message it emits is scrubbed
of it.

1. **The folder is checked again** before anything is sent. Each expected file must still exist,
   resolve to a regular file inside the folder (a symlink whose target leaves the folder is
   refused) and have the size and modification time the control plane recorded; any difference
   refuses the push before any byte is uploaded, naming the files that drifted.
2. **What may be pushed.** No file in a pickle-capable format (``PICKLE_WEIGHT_PATTERNS``) is
   pushed to any repo, and a ``model`` push must carry at least one ``.safetensors`` file: a
   model's weights are pushed as safetensors only.
3. **Each file is staged without a commit** (:meth:`HFHubClient.stage_file`), one at a time, with a
   ``step`` event as it starts (``file_state`` 1, pushing) and as it is staged (``file_state`` 2,
   pushed); a file with no event yet is waiting. ``bytes_pushed`` advances when a file is staged:
   the Hub library reports no byte count inside a file. Each staged file is checked again after
   its upload, and every file and the destination's visibility once more before the commit.
4. **One commit at the end** (:meth:`HFHubClient.commit_staged`), on ``parent_commit`` when the spec
   names one. Its 40-character id is the ``end`` event's ``repo@commit`` message and is recorded
   with every file's SHA-256 in ``receipt.json`` (``strata.push.receipt/v1``) in the workdir.

A stopped or failed push commits nothing: a stop (SIGTERM) lands between operations, and the
commit is the last one. Re-running the same spec resumes, since content the Hub already holds is
not uploaded again. A stop that arrives while the commit request is already in flight cannot
recall it: the runner waits for the answer and reports the commit it made.
"""

from __future__ import annotations

import asyncio
import fnmatch
import json
import os
import stat
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

from strata_forge import __version__
from strata_forge.pipelines._common import (
    COMMIT_SHA_RE,
    MAX_PHASE_CHARS,
    PICKLE_WEIGHT_PATTERNS,
    RECEIPT_FILENAME,
    RunError,
    commit_oid,
    emit,
    load_config,
    phase_sink,
    run_redactor,
    runner_main,
    ticking_phase,
    validate_repo_id,
)
from strata_forge.storage import HFHubClient
from strata_forge.training.progress import JsonlProgressWriter, ProgressEvent

if TYPE_CHECKING:
    from strata_forge.core.redact import Redactor
    from strata_forge.pipelines._common import PhaseSink, RunSecrets

__all__ = [
    "FILE_PUSHED",
    "FILE_PUSHING",
    "MAX_COMMIT_MESSAGE_CHARS",
    "MAX_FILES",
    "MAX_PATH_CHARS",
    "PUSH_RECEIPT_SCHEMA",
    "ExpectedFile",
    "HubPushSpec",
    "load_spec",
    "main",
    "path_problem",
]

#: The most files one push carries. A model folder is a config, a tokenizer and its shards.
MAX_FILES = 256
#: The longest relative path, and the longest folder path, a spec may name.
MAX_PATH_CHARS = 1024
#: A commit message is one line of at most this many characters.
MAX_COMMIT_MESSAGE_CHARS = 200
#: ``file_state`` on a ``step`` event: the file's upload has started.
FILE_PUSHING = 1.0
#: ``file_state`` on a ``step`` event: the file is staged for the commit.
FILE_PUSHED = 2.0
PUSH_RECEIPT_SCHEMA = "strata.push.receipt/v1"
_RECEIPT_KIND = "hub_push"
# How many drifted or refused paths a refusal names; the count is always given.
_NAMED_PATHS = 5
# How much of a Hub error a failure message keeps, cut after scrubbing.
_ERROR_DETAIL_CHARS = 300


def _has_control(text: str) -> bool:
    return any(ord(c) < 32 or ord(c) == 127 for c in text)


def path_problem(path: str) -> str | None:
    """Why ``path`` is not a safe relative path inside the folder, or ``None`` when it is."""
    if _has_control(path):
        return "a path holds a control character"
    if "\\" in path:
        return "a path uses a backslash; paths are relative and use '/'"
    if path.startswith("/"):
        return "a path is absolute; paths are relative to the folder"
    parts = path.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        return "a path has an empty, '.' or '..' segment"
    if any(part.lower() == ".git" for part in parts):
        return "a path enters a .git directory"
    return None


class ExpectedFile(BaseModel):
    """One file the control plane checked: its path relative to the folder, size and mtime."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str = Field(min_length=1, max_length=MAX_PATH_CHARS)
    size: StrictInt = Field(ge=0)
    mtime_ns: StrictInt = Field(ge=0)

    @field_validator("path")
    @classmethod
    def _relative(cls, value: str) -> str:
        problem = path_problem(value)
        if problem is not None:
            raise ValueError(problem)
        return value


class HubPushSpec(BaseModel):
    """The inert push spec the control plane delivers in ``STRATA_RUN_CONFIG`` (no secrets)."""

    model_config = ConfigDict(extra="forbid")

    engine_version: str | None = None
    folder: str = Field(min_length=1, max_length=MAX_PATH_CHARS)
    repo_id: str
    repo_type: Literal["model", "dataset"]
    # True refuses a destination that is public, checked before the first upload and again at
    # the commit; False is the person's explicit choice of a public repository.
    private: bool = True
    expected: list[ExpectedFile] = Field(min_length=1, max_length=MAX_FILES)
    commit_message: str = Field(min_length=1, max_length=MAX_COMMIT_MESSAGE_CHARS)
    parent_commit: str | None = None
    progress_path: str | None = None
    run_id: str | None = None

    @field_validator("folder")
    @classmethod
    def _absolute(cls, value: str) -> str:
        if _has_control(value):
            msg = "the folder path holds a control character"
            raise ValueError(msg)
        if not PurePosixPath(value).is_absolute():
            msg = "the folder must be an absolute path"
            raise ValueError(msg)
        return value

    @field_validator("commit_message")
    @classmethod
    def _one_line(cls, value: str) -> str:
        if _has_control(value):
            msg = "the commit message is one line with no control characters"
            raise ValueError(msg)
        return value

    @field_validator("parent_commit")
    @classmethod
    def _full_commit(cls, value: str | None) -> str | None:
        if value is not None and not COMMIT_SHA_RE.fullmatch(value):
            msg = "parent_commit must be a full 40-character lowercase commit id"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _distinct_paths(self) -> HubPushSpec:
        paths = [f.path for f in self.expected]
        if len(set(paths)) != len(paths):
            msg = "expected names a path more than once"
            raise ValueError(msg)
        return self


@dataclass(frozen=True)
class _Local:
    """An expected file as found on this machine: the real path it resolves to and its identity."""

    path: str
    real: str
    size: int
    mtime_ns: int
    device: int
    inode: int


def load_spec(*, writer: JsonlProgressWriter | None = None) -> HubPushSpec:
    spec = load_config(HubPushSpec, writer=writer)
    validate_repo_id(spec.repo_id, "destination repo")
    if "/" not in spec.repo_id:
        msg = "the destination repo must be named owner/name"
        raise RunError(msg)
    return spec


def _named(paths: list[str]) -> str:
    shown = ", ".join(paths[:_NAMED_PATHS])
    more = len(paths) - _NAMED_PATHS
    return f"{shown} and {more} more" if more > 0 else shown


def _refuse_formats(spec: HubPushSpec) -> None:
    """Refuse pickle-capable files, and a model push without safetensors weights."""
    names = [(f.path, PurePosixPath(f.path).name.lower()) for f in spec.expected]
    pickles = [
        path
        for path, name in names
        if any(fnmatch.fnmatchcase(name, pattern) for pattern in PICKLE_WEIGHT_PATTERNS)
    ]
    if pickles:
        msg = (
            f"{len(pickles)} file(s) are in a format that can run code when loaded ({_named(pickles)}); "
            "convert the weights to safetensors and leave such files out"
        )
        raise RunError(msg)
    if spec.repo_type == "model" and not any(name.endswith(".safetensors") for _, name in names):
        msg = "a model push carries its weights as .safetensors, and this folder lists none"
        raise RunError(msg)


def _locate(root: str, expected: ExpectedFile) -> _Local | None:
    """The expected file as it is now, or ``None`` when it is missing, not a regular file, leaves
    the folder, or differs in size or modification time."""
    real = os.path.realpath(os.path.join(root, expected.path))  # noqa: PTH118 — realpath needs str
    if os.path.commonpath([root, real]) != root or real == root:
        return None
    try:
        info = os.stat(real)  # noqa: PTH116 — the identity fields of the resolved file
    except OSError:
        return None
    if not stat.S_ISREG(info.st_mode):
        return None
    if info.st_size != expected.size or info.st_mtime_ns != expected.mtime_ns:
        return None
    return _Local(
        path=expected.path,
        real=real,
        size=info.st_size,
        mtime_ns=info.st_mtime_ns,
        device=info.st_dev,
        inode=info.st_ino,
    )


def _check_folder(spec: HubPushSpec) -> list[_Local]:
    """Every expected file as it is now; refuses the push when any of them drifted."""
    folder = os.path.realpath(spec.folder)
    if not os.path.isdir(folder):  # noqa: PTH112
        msg = f"there is no folder at {spec.folder} on this machine"
        raise RunError(msg)
    found: list[_Local] = []
    drifted: list[str] = []
    for expected in spec.expected:
        local = _locate(folder, expected)
        if local is None:
            drifted.append(expected.path)
        else:
            found.append(local)
    if drifted:
        msg = (
            f"the folder changed since it was checked: {len(drifted)} file(s) are missing, "
            f"moved outside the folder or no longer match ({_named(drifted)}); check it again"
        )
        raise RunError(msg)
    return found


def _unchanged(folder: str, local: _Local) -> bool:
    """Whether ``local`` is still the same file it was when checked (same inode, size and mtime)."""
    now = _locate(
        os.path.realpath(folder),
        ExpectedFile(path=local.path, size=local.size, mtime_ns=local.mtime_ns),
    )
    return now is not None and (now.real, now.device, now.inode) == (
        local.real,
        local.device,
        local.inode,
    )


def _detail(redactor: Redactor, exc: BaseException) -> str:
    # Scrubbed BEFORE the cut, so a cut can never leave part of a token the scrubber would have
    # recognised whole.
    return redactor.redact(str(exc) or type(exc).__name__)[:_ERROR_DETAIL_CHARS]


async def _check_destination(hub: HFHubClient, spec: HubPushSpec, redactor: Redactor) -> None:
    try:
        private = await hub.is_private(spec.repo_id, repo_type=spec.repo_type)
    except Exception as exc:
        msg = f"the destination repo {spec.repo_id} could not be read: {_detail(redactor, exc)}"
        raise RunError(msg) from None
    if spec.private and not private:
        msg = (
            f"the destination repo {spec.repo_id} is public and this push is for a private repo; "
            "make it private or choose another repo"
        )
        raise RunError(msg)


def _file_event(
    index: int,
    local: _Local,
    state: float,
    done: int,
    count: int,
    bytes_: tuple[int, int],
    label: str,
) -> ProgressEvent:
    pushed, total = bytes_
    return ProgressEvent(
        kind="step",
        stage="push",
        step=done,
        total_steps=count,
        message=label,
        metrics={
            "file_index": float(index),
            "file_state": state,
            "file_bytes": float(local.size),
            "bytes_pushed": float(pushed),
            "bytes_total": float(total),
        },
    )


async def _commit(
    hub: HFHubClient, spec: HubPushSpec, staged: list[Any], phase: PhaseSink
) -> tuple[str, bool]:
    """Make the one commit. A stop that arrives while it is in flight waits for its answer: the
    request cannot be recalled, and a commit made must be reported, not hidden behind a cancel."""
    call = asyncio.ensure_future(
        hub.commit_staged(
            staged,
            spec.repo_id,
            repo_type=spec.repo_type,
            commit_message=spec.commit_message,
            parent_commit=spec.parent_commit,
        )
    )
    stopped = False
    task = asyncio.current_task()
    while True:
        try:
            return await asyncio.shield(call), stopped
        except asyncio.CancelledError:
            if call.cancelled():  # pragma: no cover — only this function holds the call
                raise
            if not stopped:
                phase(
                    "A stop arrived while the commit was being made; waiting for its answer",
                    stage="push",
                )
            stopped = True
            if task is not None:
                task.uncancel()


async def _execute(
    spec: HubPushSpec, secrets: RunSecrets, writer: JsonlProgressWriter | None
) -> str:
    token = secrets.hf_token_value()
    if not token:
        msg = "pushing to the Hub needs the account's Hugging Face write token"
        raise RunError(msg)
    redactor = run_redactor(token)
    phase = phase_sink(writer, token)
    _refuse_formats(spec)
    async with ticking_phase(phase, "Checking the folder", stage="load_model"):
        files = await asyncio.to_thread(_check_folder, spec)
    total = sum(local.size for local in files)
    hub = HFHubClient(token=token)  # EXPLICIT write token, never the ambient HF_TOKEN
    async with ticking_phase(phase, "Checking the destination repo", stage="load_model"):
        await _check_destination(hub, spec, redactor)
    count = len(files)
    emit(
        writer,
        ProgressEvent(
            kind="start",
            stage="push",
            step=0,
            total_steps=count,
            metrics={"files": float(count), "bytes_pushed": 0.0, "bytes_total": float(total)},
        ),
    )
    staged: list[Any] = []
    digests: list[str | None] = []
    pushed = 0
    try:
        for index, local in enumerate(files):
            label = redactor.redact(local.path)[:MAX_PHASE_CHARS]
            emit(
                writer,
                _file_event(index, local, FILE_PUSHING, index, count, (pushed, total), label),
            )
            async with ticking_phase(phase, f"Pushing {label}", stage="push"):
                addition = await hub.stage_file(
                    local.real, local.path, spec.repo_id, repo_type=spec.repo_type
                )
            if not await asyncio.to_thread(_unchanged, spec.folder, local):
                msg = f"{local.path} changed while it was being pushed; check the folder again"
                raise RunError(msg)
            staged.append(addition)
            digests.append(_sha256(addition))
            pushed += local.size
            emit(
                writer,
                _file_event(index, local, FILE_PUSHED, index + 1, count, (pushed, total), label),
            )
        async with ticking_phase(phase, "Checking the folder before the commit", stage="push"):
            drifted = [
                local.path
                for local in files
                if not await asyncio.to_thread(_unchanged, spec.folder, local)
            ]
            if drifted:
                msg = f"the folder changed during the push ({_named(drifted)}); check it again"
                raise RunError(msg)
            await _check_destination(hub, spec, redactor)
    except RunError as exc:
        msg = f"stopped at {pushed} of {total} bytes, nothing was committed: {exc}"
        raise RunError(msg, metrics=_bytes(pushed, total)) from None
    except Exception as exc:
        msg = (
            f"stopped at {pushed} of {total} bytes, nothing was committed: {_detail(redactor, exc)}"
        )
        raise RunError(msg, metrics=_bytes(pushed, total)) from None
    try:
        async with ticking_phase(phase, f"Committing {count} file(s)", stage="push"):
            answer, stopped = await _commit(hub, spec, staged, phase)
    except Exception as exc:
        msg = (
            f"all {total} bytes were uploaded but the commit was not confirmed: "
            f"{_detail(redactor, exc)}"
        )
        raise RunError(msg, metrics=_bytes(pushed, total)) from None
    commit = commit_oid(answer)
    receipt = {
        "schema": PUSH_RECEIPT_SCHEMA,
        "kind": _RECEIPT_KIND,
        "engine_version": __version__,
        "repo_id": spec.repo_id,
        "repo_type": spec.repo_type,
        "parent_commit": spec.parent_commit,
        "commit_sha": commit,
        "bytes": total,
        "files": [
            {"path": local.path, "size": local.size, "sha256": digest}
            for local, digest in zip(files, digests, strict=True)
        ],
        "stop_requested": stopped,
    }
    # Nothing after the commit awaits: a stop that lands now must not turn a commit that was made
    # into a run reported as cancelled.
    Path.cwd().joinpath(RECEIPT_FILENAME).write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    )
    emit(
        writer,
        ProgressEvent(
            kind="end",
            stage="push",
            step=count,
            total_steps=count,
            metrics={"files": float(count)} | _bytes(total, total),
            message=f"{spec.repo_id}@{commit}" if commit else spec.repo_id,
        ),
    )
    return spec.repo_id


def _bytes(pushed: int, total: int) -> dict[str, float]:
    return {"bytes_pushed": float(pushed), "bytes_total": float(total)}


def _sha256(addition: Any) -> str | None:
    """The SHA-256 the Hub library computed for a staged file, as lowercase hex, or ``None``."""
    info: Any = getattr(addition, "upload_info", None)
    digest: Any = getattr(info, "sha256", None)
    return digest.hex() if isinstance(digest, bytes) else None


async def main() -> int:
    """Entry point: returns a process exit code (0 ok, 1 failure). Never leaks the token."""
    return await runner_main(
        lambda writer, secrets: _execute(load_spec(writer=writer), secrets, writer)
    )


if __name__ == "__main__":  # pragma: no cover
    sys.exit(asyncio.run(main()))
