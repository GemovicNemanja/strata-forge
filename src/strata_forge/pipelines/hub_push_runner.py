"""Hub push runner: push a checked folder on this machine to a Hugging Face repo in ONE commit.

Spec: ``HubPushSpec`` (inert JSON in ``STRATA_RUN_CONFIG``). It names an absolute ``folder``, the
destination ``repo_id`` and ``repo_type`` (``model`` or ``dataset``), whether the destination must
be private, a ``commit_message``, optionally the ``parent_commit`` the commit must be made on, and
``expected``: the files a control plane checked in that folder (at most ``MAX_FILES``, together at
most ``MAX_TOTAL_BYTES``), each with its relative path, size and modification time in nanoseconds.
The commit holds exactly those files; nothing else in the folder is read.

The runner never creates or deletes a repo: the destination must exist. It takes the write token
only from the job's secrets file, like every runner here, and every message it emits is scrubbed
of it.

1. **The folder is checked again** before anything is sent. The folder may not be ``/``, the home
   directory, a system directory or an ancestor of one. Each expected file must still resolve to a
   regular file inside the folder with a single link (a symlink whose target leaves the folder, a
   hard link, a FIFO or a directory is refused) and the size and modification time the control
   plane recorded. Any difference refuses the push before a byte is uploaded, naming the files.
   Each file's inode change time is recorded too, and every later re-check holds to it.
2. **What may be pushed.** No path may look like a secret (a ``.env`` or ``.env.*`` segment,
   ``.ssh/``, ``.git/``, ``.netrc``, ``*.pem``, an SSH key file). No file in a pickle-capable format
   is pushed, by name (``PICKLE_WEIGHT_PATTERNS``) or by content (a protocol 2+ pickle opcode, or a
   ZIP holding a ``.pkl`` member). In a ``model`` push the only weight format is safetensors
   (``MODEL_WEIGHT_SUFFIXES`` names the others, all refused), and every ``.safetensors`` header
   must parse.
3. **Each file is staged without a commit** (:meth:`HFHubClient.stage_file`), one at a time, with a
   ``step`` event as it starts (``file_state`` 1, pushing) and as it is staged (``file_state`` 2,
   pushed); a file with no event yet is waiting. A file the repo's ``.gitignore`` excludes is
   refused rather than silently left out. A small file the commit carries inline is read once,
   checked against its hash and committed from those bytes. Each staged file is checked again
   after its upload, and every file and the destination's visibility once more before the commit.
4. **One commit at the end** (:meth:`HFHubClient.commit_staged`). The head is read first. When the
   head already holds exactly these files (the Hub reported them unchanged, or with a
   ``parent_commit`` the head moved), no commit is requested: ``already_present``. A moved head that
   does not hold them is refused. Before the request the receipt records ``commit_requested``, so a
   job killed while it is in flight reads as unknown, never as "nothing committed"; once answered
   it records the commit (``committed_unchecked``), then checks every file at it (size, and the LFS
   SHA-256 or git object id): ``committed`` (the ``end`` message is ``repo@commit``), or
   ``committed_unverified`` with the paths that differ, which fails the run.

A push that stops or fails before the commit request commits nothing, and says so. Re-running the
same spec resumes, since content the Hub already holds is not uploaded again, and it verifies an
earlier attempt whose outcome was unknown. A stop from the commit request on cannot recall the
commit: the runner waits for the request and its check, and reports them.
"""

from __future__ import annotations

import asyncio
import fnmatch
import json
import os
import stat
import struct
import sys
import zipfile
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
    from collections.abc import Coroutine

    from strata_forge.core.redact import Redactor
    from strata_forge.pipelines._common import PhaseSink, RunSecrets
    from strata_forge.storage import RemoteFile, StagedFile

__all__ = [
    "FILE_PUSHED",
    "FILE_PUSHING",
    "MAX_COMMIT_MESSAGE_CHARS",
    "MAX_FILES",
    "MAX_PATH_CHARS",
    "MAX_SAFETENSORS_HEADER_BYTES",
    "MAX_TOTAL_BYTES",
    "MODEL_WEIGHT_SUFFIXES",
    "PUSH_RECEIPT_SCHEMA",
    "ExpectedFile",
    "HubPushSpec",
    "folder_problem",
    "load_spec",
    "main",
    "path_problem",
]

#: The most files one push carries. A model folder is a config, a tokenizer and its shards.
MAX_FILES = 256
#: The most bytes one push carries: 10 GB, decimal.
MAX_TOTAL_BYTES = 10_000_000_000
#: The longest relative path, and the longest folder path, a spec may name.
MAX_PATH_CHARS = 1024
#: A commit message is one line of at most this many characters.
MAX_COMMIT_MESSAGE_CHARS = 200
#: The largest safetensors header read (the format's own reader refuses larger ones).
MAX_SAFETENSORS_HEADER_BYTES = 100_000_000
#: Suffixes of model weight formats. In a model push only ``.safetensors`` is accepted.
MODEL_WEIGHT_SUFFIXES = frozenset(
    {
        ".safetensors",
        ".bin",
        ".pt",
        ".pth",
        ".ckpt",
        ".pkl",
        ".pickle",
        ".joblib",
        ".dill",
        ".npy",
        ".npz",
        ".keras",
        ".h5",
        ".hdf5",
        ".gguf",
        ".ggml",
        ".onnx",
        ".msgpack",
        ".ot",
        ".tflite",
        ".pb",
        ".mlmodel",
        ".pdparams",
        ".nemo",
        ".llamafile",
    }
)
#: ``file_state`` on a ``step`` event: the file's upload has started.
FILE_PUSHING = 1.0
#: ``file_state`` on a ``step`` event: the file is staged for the commit.
FILE_PUSHED = 2.0
PUSH_RECEIPT_SCHEMA = "strata.push.receipt/v1"
_RECEIPT_KIND = "hub_push"
# How many refused paths a refusal names; the count is always given.
_NAMED_PATHS = 5
# How much of a Hub error a failure message keeps, cut after scrubbing.
_ERROR_DETAIL_CHARS = 300
# The first byte of every pickle from protocol 2 on (the PROTO opcode).
_PICKLE_PROTO = 0x80
_ZIP_MAGIC = b"PK\x03\x04"
# Directories a push folder may never be, or be an ancestor of; the home directory is added at
# run time. Each is compared by its real path, so /etc and /private/etc are one directory.
_SYSTEM_DIRS = (
    "/bin",
    "/boot",
    "/dev",
    "/etc",
    "/lib",
    "/lib64",
    "/proc",
    "/root",
    "/sbin",
    "/sys",
    "/usr",
    "/var",
)
# The names of SSH key files (with their ``.pub`` halves), refused as a path's last segment.
_SSH_KEY_PREFIXES = ("id_rsa", "id_dsa", "id_ecdsa", "id_ed25519")
# Directories a push folder may never be inside.
_NEVER_INSIDE = ("/boot", "/dev", "/etc", "/proc", "/sys")


def _has_control(text: str) -> bool:
    return any(ord(c) < 32 or ord(c) == 127 for c in text)


def path_problem(path: str) -> str | None:
    """Why ``path`` may not be pushed (unsafe as a relative path, or shaped like a secret)."""
    if _has_control(path):
        return "a path holds a control character"
    if "\\" in path:
        return "a path uses a backslash; paths are relative and use '/'"
    if path.startswith("/"):
        return "a path is absolute; paths are relative to the folder"
    parts = path.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        return "a path has an empty, '.' or '..' segment"
    lowered = [part.lower() for part in parts]
    if ".git" in lowered:
        return "a path enters a .git directory"
    name = lowered[-1]
    if (
        ".ssh" in lowered
        or any(part == ".env" or part.startswith(".env.") for part in lowered)
        or name == ".netrc"
        or name.endswith(".pem")
        or name.startswith(_SSH_KEY_PREFIXES)
    ):
        return "a path looks like a credential (.env, .env.*, .ssh/, .netrc, *.pem, an SSH key)"
    return None


def _inside(path: str, directory: str) -> bool:
    return os.path.commonpath([path, directory]) == directory


def folder_problem(folder: str, home: str | None) -> str | None:
    """Why the real path ``folder`` may not be pushed from, or ``None`` when it may.

    ``home`` is the real path of the home directory of the account the runner runs as, or
    ``None`` when it cannot be determined; the root and the system directories are refused
    either way.
    """
    if folder == "/":
        return "the folder is the file system root"
    # ``home`` arrives as a real path; the system directories are resolved here.
    protected = [(d, os.path.realpath(d)) for d in _SYSTEM_DIRS]
    if home is not None:
        protected.insert(0, (home, home))
    for directory, real in protected:
        if _inside(real, folder):
            return f"the folder is {directory} or one of its ancestors"
    for directory in _NEVER_INSIDE:
        if _inside(folder, os.path.realpath(directory)):
            return f"the folder is inside {directory}"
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
    def _bounded(self) -> HubPushSpec:
        paths = [f.path for f in self.expected]
        if len(set(paths)) != len(paths):
            msg = "expected names a path more than once"
            raise ValueError(msg)
        total = sum(f.size for f in self.expected)
        if total > MAX_TOTAL_BYTES:
            msg = f"expected totals {total} bytes; a push carries at most {MAX_TOTAL_BYTES}"
            raise ValueError(msg)
        return self


@dataclass(frozen=True)
class _Local:
    """An expected file as found on this machine: the real path it resolves to and its identity."""

    path: str
    real: str
    size: int
    mtime_ns: int
    # The inode change time, which every write and every timestamp reset moves: it is what tells
    # a same-size rewrite with its modification time put back from the file that was checked.
    ctime_ns: int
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


def _refuse_names(spec: HubPushSpec) -> None:
    """Refuse pickle-capable names, other weight formats in a model push, and a model push with
    no safetensors weights."""
    names = [(f.path, PurePosixPath(f.path).name.lower()) for f in spec.expected]
    refused = [
        path
        for path, name in names
        if any(fnmatch.fnmatchcase(name, pattern) for pattern in PICKLE_WEIGHT_PATTERNS)
        or (
            spec.repo_type == "model"
            and PurePosixPath(name).suffix in MODEL_WEIGHT_SUFFIXES
            and not name.endswith(".safetensors")
        )
    ]
    if refused:
        msg = (
            f"{len(refused)} file(s) are not safetensors weights or can run code when loaded "
            f"({_named(refused)}); convert the weights to safetensors and leave such files out"
        )
        raise RunError(msg)
    if spec.repo_type == "model" and not any(name.endswith(".safetensors") for _, name in names):
        msg = "a model push carries its weights as .safetensors, and this folder lists none"
        raise RunError(msg)


def _locate(root: str, expected: ExpectedFile) -> _Local | None:
    """The expected file as it is now, or ``None`` when it is missing, is not a single-link
    regular file, leaves the folder, or differs in size or modification time."""
    real = os.path.realpath(os.path.join(root, expected.path))  # noqa: PTH118 — realpath needs str
    if real == root or not _inside(real, root):
        return None
    try:
        info = os.stat(real)  # noqa: PTH116 — the identity fields of the resolved file
    except OSError:
        return None
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        return None
    if info.st_size != expected.size or info.st_mtime_ns != expected.mtime_ns:
        return None
    return _Local(
        path=expected.path,
        real=real,
        size=info.st_size,
        mtime_ns=info.st_mtime_ns,
        ctime_ns=info.st_ctime_ns,
        device=info.st_dev,
        inode=info.st_ino,
    )


def _content_problem(local: _Local) -> str | None:
    """Why the file's content may not be pushed: pickle-shaped, a ZIP holding a pickle, or a
    ``.safetensors`` file whose header does not parse. Read through a descriptor that is checked
    to be the located file, so nothing swapped in after the check is read."""
    try:
        fd = os.open(local.real, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    except OSError:
        return "it could not be opened"
    with os.fdopen(fd, "rb") as handle:
        info = os.fstat(handle.fileno())
        if (info.st_dev, info.st_ino) != (local.device, local.inode):
            return "it changed while it was being checked"
        head = handle.read(8)
        if local.path.lower().endswith(".safetensors"):
            # Its first eight bytes are the header length, so any byte may lead; the header
            # itself must parse.
            return _safetensors_problem(handle, head, local.size)
        if head[:1] == bytes([_PICKLE_PROTO]):
            return "it is a pickle"
        if head.startswith(_ZIP_MAGIC):
            try:
                handle.seek(0)
                with zipfile.ZipFile(handle) as archive:
                    members = archive.namelist()
            except zipfile.BadZipFile, OSError:
                return "it starts like a ZIP archive that cannot be read"
            if any(name.lower().endswith(".pkl") for name in members):
                return "it is a ZIP archive holding a pickle"
    return None


def _safetensors_problem(handle: Any, head: bytes, size: int) -> str | None:
    if len(head) < 8:
        return "its safetensors header is missing"
    (length,) = struct.unpack("<Q", head)
    if length < 2 or length > MAX_SAFETENSORS_HEADER_BYTES or 8 + length > size:
        return "its safetensors header length is out of bounds"
    raw: bytes = handle.read(length)
    try:
        parsed: object = json.loads(raw)
    except ValueError:
        return "its safetensors header is not JSON"
    if not isinstance(parsed, dict):
        return "its safetensors header is not a JSON object"
    return None


def _home() -> str | None:
    """The real path of this account's home directory, or ``None`` when it cannot be determined
    (no ``HOME`` and no password entry)."""
    try:
        return os.path.realpath(Path.home())
    except RuntimeError, KeyError, OSError:
        return None


def _check_folder(spec: HubPushSpec) -> list[_Local]:
    """Every expected file as it is now; refuses the push when the folder may not be pushed from,
    when any file drifted, or when any file's content may not be pushed."""
    folder = os.path.realpath(spec.folder)
    problem = folder_problem(folder, _home())
    if problem is not None:
        msg = f"refusing to push from {spec.folder}: {problem}"
        raise RunError(msg)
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
            f"not a single regular file inside the folder, or no longer match "
            f"({_named(drifted)}); check it again"
        )
        raise RunError(msg)
    refused = [(local.path, why) for local in found if (why := _content_problem(local))]
    if refused:
        named = "; ".join(f"{path}: {why}" for path, why in refused[:_NAMED_PATHS])
        msg = f"{len(refused)} file(s) may not be pushed ({named})"
        raise RunError(msg)
    return found


def _unchanged(folder: str, local: _Local) -> bool:
    """Whether ``local`` is still the same file it was when checked: the same inode, size,
    modification time and inode change time. The change time is what catches a rewrite that kept
    the size and put the modification time back, which the Hub could not catch for a large file:
    it records the hash the push declared, not one of the bytes it received."""
    now = _locate(
        os.path.realpath(folder),
        ExpectedFile(path=local.path, size=local.size, mtime_ns=local.mtime_ns),
    )
    return now is not None and (now.real, now.device, now.inode, now.ctime_ns) == (
        local.real,
        local.device,
        local.inode,
        local.ctime_ns,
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


def _matches(staged: StagedFile, remote: RemoteFile | None) -> bool:
    """Whether the repo holds exactly the staged content at this path."""
    if remote is None or remote.size != staged.size:
        return False
    if remote.lfs_sha256 is not None:
        return remote.lfs_sha256 == staged.sha256
    return staged.git_oid is not None and remote.blob_id == staged.git_oid


async def _mismatched(
    hub: HFHubClient, spec: HubPushSpec, revision: str, staged: list[StagedFile]
) -> list[str]:
    """The staged paths the repo does not hold exactly at ``revision``."""
    remote = await hub.paths_info(
        spec.repo_id,
        [f.path_in_repo for f in staged],
        repo_type=spec.repo_type,
        revision=revision,
    )
    return [f.path_in_repo for f in staged if not _matches(f, remote.get(f.path_in_repo))]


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


async def _through_a_stop[T](
    work: Coroutine[Any, Any, T], phase: PhaseSink, what: str
) -> tuple[T, bool]:
    """Run ``work`` to its end even when a stop arrives, and say whether one did.

    Used from the commit request on: the request cannot be recalled once sent, so a commit made
    must be reported and verified, not hidden behind a cancelled run.
    """
    call = asyncio.ensure_future(work)
    stopped = False
    task = asyncio.current_task()
    while True:
        try:
            return await asyncio.shield(call), stopped
        except asyncio.CancelledError:
            if call.cancelled():  # pragma: no cover — only this function holds the call
                raise
            if not stopped:
                phase(f"A stop arrived while {what}; waiting for its answer", stage="push")
            stopped = True
            if task is not None:
                task.uncancel()


def _bytes(pushed: int, total: int) -> dict[str, float]:
    return {"bytes_pushed": float(pushed), "bytes_total": float(total)}


def _write_receipt(receipt: dict[str, Any]) -> None:
    Path.cwd().joinpath(RECEIPT_FILENAME).write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    )


async def _stage_all(
    hub: HFHubClient,
    spec: HubPushSpec,
    files: list[_Local],
    writer: JsonlProgressWriter | None,
    phase: PhaseSink,
    redactor: Redactor,
) -> list[StagedFile]:
    count = len(files)
    total = sum(local.size for local in files)
    staged: list[StagedFile] = []
    pushed = 0
    try:
        for index, local in enumerate(files):
            label = redactor.redact(local.path)[:MAX_PHASE_CHARS]
            emit(
                writer,
                _file_event(index, local, FILE_PUSHING, index, count, (pushed, total), label),
            )
            async with ticking_phase(phase, f"Pushing {label}", stage="push"):
                one = await hub.stage_file(
                    local.real, local.path, spec.repo_id, repo_type=spec.repo_type
                )
            if one.ignored:
                msg = (
                    f"the destination repo's .gitignore excludes {local.path}, so the commit "
                    "would leave it out; change the repo's .gitignore or choose another repo"
                )
                raise RunError(msg)
            if not await asyncio.to_thread(_unchanged, spec.folder, local):
                msg = f"{local.path} changed while it was being pushed; check the folder again"
                raise RunError(msg)
            staged.append(one)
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
    return staged


async def _execute(
    spec: HubPushSpec, secrets: RunSecrets, writer: JsonlProgressWriter | None
) -> str:
    token = secrets.hf_token_value()
    if not token:
        msg = "pushing to the Hub needs the account's Hugging Face write token"
        raise RunError(msg)
    redactor = run_redactor(token)
    phase = phase_sink(writer, token)
    _refuse_names(spec)
    async with ticking_phase(phase, "Checking the folder", stage="load_model"):
        files = await asyncio.to_thread(_check_folder, spec)
    total = sum(local.size for local in files)
    count = len(files)
    hub = HFHubClient(token=token)  # EXPLICIT write token, never the ambient HF_TOKEN
    async with ticking_phase(phase, "Checking the destination repo", stage="load_model"):
        await _check_destination(hub, spec, redactor)
    emit(
        writer,
        ProgressEvent(
            kind="start",
            stage="push",
            step=0,
            total_steps=count,
            metrics={"files": float(count)} | _bytes(0, total),
        ),
    )
    staged = await _stage_all(hub, spec, files, writer, phase, redactor)
    receipt: dict[str, Any] = {
        "schema": PUSH_RECEIPT_SCHEMA,
        "kind": _RECEIPT_KIND,
        "engine_version": __version__,
        "repo_id": spec.repo_id,
        "repo_type": spec.repo_type,
        "parent_commit": spec.parent_commit,
        "bytes": total,
        "files": [
            {"path": local.path, "size": local.size, "sha256": one.sha256}
            for local, one in zip(files, staged, strict=True)
        ],
    }
    try:
        head = await hub.head_commit(spec.repo_id, repo_type=spec.repo_type)
        moved = spec.parent_commit is not None and head != spec.parent_commit
        # The Hub reported the head holding every file already (the case it would make no commit
        # for), or the head moved: either way, read what the head holds before deciding.
        present = all(one.unchanged for one in staged)
        already = (
            (present or moved)
            and head is not None
            and not await _mismatched(hub, spec, head, staged)
        )
    except Exception as exc:
        msg = (
            f"stopped at {total} of {total} bytes, nothing was committed: the repo's head could "
            f"not be read: {_detail(redactor, exc)}"
        )
        raise RunError(msg, metrics=_bytes(total, total)) from None
    if moved and not already:
        msg = (
            f"stopped at {total} of {total} bytes, nothing was committed: the repo's head is "
            f"{head}, not the parent commit {spec.parent_commit}, and it does not hold these "
            "files; someone else committed to it"
        )
        raise RunError(msg, metrics=_bytes(total, total))
    if present and not already:
        msg = (
            f"stopped at {total} of {total} bytes, nothing was committed: the Hub reported the "
            f"head holding these files, but the head {head} does not hold them as staged"
        )
        raise RunError(msg, metrics=_bytes(total, total))
    if already and head is not None:
        # Decided here, never inferred from a commit answer: no commit request is made.
        _write_receipt(
            receipt
            | {
                "outcome": "already_present",
                "committed": False,
                "commit_sha": None,
                "present_at": head,
                "stop_requested": False,
            }
        )
        _end(writer, count, total, f"already present: {spec.repo_id}@{head}", committed=False)
        return spec.repo_id
    # Written before the request: a job killed while it is in flight leaves this, so its outcome
    # reads as unknown rather than as nothing committed.
    _write_receipt(receipt | {"outcome": "commit_requested", "committed": None})
    emit(
        writer,
        ProgressEvent(
            kind="phase",
            stage="push",
            message=(
                "Committing; if this run ends without an answer the outcome is unknown, "
                "and re-running the push verifies the repo"
            )[:MAX_PHASE_CHARS],
            metrics={"commit_requested": 1.0},
        ),
    )
    try:
        async with ticking_phase(phase, f"Committing {count} file(s)", stage="push"):
            answer, stopped = await _through_a_stop(
                hub.commit_staged(
                    staged,
                    spec.repo_id,
                    repo_type=spec.repo_type,
                    commit_message=spec.commit_message,
                    parent_commit=spec.parent_commit,
                ),
                phase,
                "the commit was being made",
            )
    except Exception as exc:
        msg = (
            f"all {total} bytes were uploaded and the commit's outcome is unknown "
            f"({_detail(redactor, exc)}); re-running the push verifies the repo"
        )
        raise RunError(msg, metrics=_bytes(total, total)) from None
    commit = commit_oid(answer)
    if commit is None:
        msg = (
            "the Hub answered the commit without a commit id, so its outcome is unknown; "
            "re-running the push verifies the repo"
        )
        raise RunError(msg, metrics=_bytes(total, total))
    made = receipt | {"committed": True, "commit_sha": commit, "present_at": commit}
    # The commit exists from here on: record it before checking it, so nothing after this point
    # (a stop, a failed check) can leave it reading as unknown or as nothing committed.
    _write_receipt(made | {"outcome": "committed_unchecked", "stop_requested": stopped})
    try:
        async with ticking_phase(phase, f"Checking the commit {commit[:12]}", stage="push"):
            wrong, stopped_checking = await _through_a_stop(
                _mismatched(hub, spec, commit, staged), phase, "the commit was being checked"
            )
        stopped = stopped or stopped_checking
    except Exception as exc:
        _write_receipt(
            made | {"outcome": "committed_unverified", "differing": None, "stop_requested": stopped}
        )
        msg = (
            f"the commit {commit} was made but could not be checked ({_detail(redactor, exc)}); "
            "it must not be registered until it is"
        )
        raise RunError(msg, metrics=_bytes(total, total)) from None
    if wrong:
        _write_receipt(
            made
            | {"outcome": "committed_unverified", "differing": wrong, "stop_requested": stopped}
        )
        msg = (
            f"the commit {commit} was made, but it does not hold {len(wrong)} pushed file(s) as "
            f"staged ({_named(wrong)}); it must not be registered"
        )
        raise RunError(msg, metrics=_bytes(total, total))
    _write_receipt(made | {"outcome": "committed", "stop_requested": stopped})
    _end(writer, count, total, f"{spec.repo_id}@{commit}", committed=True)
    return spec.repo_id


def _end(
    writer: JsonlProgressWriter | None, count: int, total: int, message: str, *, committed: bool
) -> None:
    emit(
        writer,
        ProgressEvent(
            kind="end",
            stage="push",
            step=count,
            total_steps=count,
            metrics={"files": float(count), "committed": 1.0 if committed else 0.0}
            | _bytes(total, total),
            message=message,
        ),
    )


async def main() -> int:
    """Entry point: returns a process exit code (0 ok, 1 failure). Never leaks the token."""
    return await runner_main(
        lambda writer, secrets: _execute(load_spec(writer=writer), secrets, writer)
    )


if __name__ == "__main__":  # pragma: no cover
    sys.exit(asyncio.run(main()))
