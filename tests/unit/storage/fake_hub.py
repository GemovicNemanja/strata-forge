"""A fake ``huggingface_hub`` module modelling what huggingface_hub 1.x does on a push.

Modelled, because the push runner's guarantees depend on them:

- **Upload modes.** ``preupload_lfs_files`` asks the Hub how each new addition is stored: a file
  larger than ``REGULAR_LIMIT`` goes to LFS (its content uploaded now, the addition marked
  uploaded and, with ``free_memory``, emptied), a smaller or empty one is ``regular`` and is
  carried inline by the commit, read again then through ``b64content()``.
- **``.gitignore``.** The Hub marks an addition the repo's ``.gitignore`` matches
  ``_should_ignore``; its LFS content is not uploaded and the commit leaves it out WITHOUT an error.
- **Dedupe.** LFS content the Hub already holds is not sent again.
- **The no-op commit.** ``create_commit`` drops every addition whose remote oid equals its local
  oid (sha256 for LFS, the git object id for a regular file); when none is left it makes NO commit
  and answers with the current head, without checking ``parent_commit``. Otherwise a
  ``parent_commit`` other than the head is refused.
- **``get_paths_info``.** Files at a revision with their size, git object id and LFS SHA-256.

No network.
"""

# The fake reproduces the library's private per-operation state, which the Hub library itself sets
# from outside the operation class, so it reads and writes those names the same way.
# pyright: reportPrivateUsage=false

from __future__ import annotations

import base64
import contextlib
import fnmatch
import hashlib
import io
import types
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

REGULAR_LIMIT = 64
CREATED = "a" * 40


def git_hash(content: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(content) + content, usedforsecurity=False).hexdigest()


class Addition:
    """``CommitOperationAdd``: hashed when it is made; its private state set by the Hub."""

    def __init__(self, *, path_in_repo: str, path_or_fileobj: str | bytes) -> None:
        self.path_in_repo = path_in_repo
        self.path_or_fileobj: str | bytes = path_or_fileobj
        with self.as_file() as handle:
            content = handle.read()
        self.upload_info = types.SimpleNamespace(
            sha256=hashlib.sha256(content).digest(), size=len(content)
        )
        self._upload_mode: str | None = None
        self._should_ignore = False
        self._remote_oid: str | None = None
        self._is_uploaded = False
        self._is_committed = False

    @contextlib.contextmanager
    def as_file(self) -> Generator[Any]:
        if isinstance(self.path_or_fileobj, bytes):
            yield io.BytesIO(self.path_or_fileobj)
        else:
            with Path(self.path_or_fileobj).open("rb") as handle:
                yield handle

    def b64content(self) -> bytes:
        with self.as_file() as handle:
            return base64.b64encode(handle.read())

    @property
    def _local_oid(self) -> str | None:
        if self._upload_mode is None:
            return None
        if self._upload_mode == "lfs":
            return self.upload_info.sha256.hex()
        with self.as_file() as handle:
            return git_hash(handle.read())


class Deletion:
    """``CommitOperationDelete``: a path removed by the commit."""

    def __init__(self, *, path_in_repo: str) -> None:
        self.path_in_repo = path_in_repo


class Hub:
    """One repo on a fake Hub. It outlives every ``HfApi`` built against it, so a re-run sees
    what an earlier attempt uploaded or committed."""

    def __init__(self) -> None:
        self.trees: dict[str, dict[str, dict[str, Any]]] = {
            CREATED: {".gitattributes": _regular(b"*.safetensors filter=lfs\n")}
        }
        self.head = CREATED
        self.private = True
        self.gitignore: list[str] = []
        self.store: dict[str, bytes] = {}
        self.sent: list[tuple[str, int]] = []
        self.tokens: list[Any] = []
        self.on_preupload: Callable[[Addition], None] | None = None
        self.on_commit: Callable[[dict[str, Any]], None] | None = None
        self.after_commit: Callable[[str], Any] | None = None
        self.on_paths_info: Callable[[str], None] | None = None
        self.create_commit_calls = 0
        self.info_error: Exception | None = None
        self.commits: list[str] = []

    def module(self) -> types.ModuleType:
        module = types.ModuleType("huggingface_hub")
        module.HfApi = self.api  # type: ignore[attr-defined]
        module.CommitOperationAdd = Addition  # type: ignore[attr-defined]
        module.CommitOperationDelete = Deletion  # type: ignore[attr-defined]
        return module

    def api(self, **kwargs: Any) -> Api:
        self.tokens.append(kwargs.get("token"))
        return Api(self)

    def committed(self, path: str, revision: str | None = None) -> bytes | None:
        entry = self.trees[revision or self.head].get(path)
        if entry is None:
            return None
        return entry["content"] if entry["content"] is not None else self.store[entry["sha256"]]


def _regular(content: bytes) -> dict[str, Any]:
    return {
        "content": content,
        "size": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
        "lfs": False,
    }


class Api:
    def __init__(self, hub: Hub) -> None:
        self.hub = hub

    def repo_info(self, **_kw: Any) -> Any:
        if self.hub.info_error is not None:
            raise self.hub.info_error
        return types.SimpleNamespace(private=self.hub.private, sha=self.hub.head)

    def _remote_oid(self, path: str) -> str | None:
        entry = self.hub.trees[self.hub.head].get(path)
        if entry is None:
            return None
        return entry["sha256"] if entry["lfs"] else git_hash(entry["content"])

    def preupload_lfs_files(
        self,
        *,
        repo_id: str,
        additions: list[Addition],
        repo_type: str | None = None,
        free_memory: bool = True,
        **_kw: Any,
    ) -> None:
        new = [a for a in additions if not a._is_uploaded]
        for addition in new:
            if self.hub.on_preupload is not None:
                self.hub.on_preupload(addition)
            if addition._upload_mode is None:
                size = addition.upload_info.size
                addition._upload_mode = "lfs" if size > REGULAR_LIMIT else "regular"
                addition._should_ignore = any(
                    fnmatch.fnmatchcase(addition.path_in_repo, p) for p in self.hub.gitignore
                )
                addition._remote_oid = self._remote_oid(addition.path_in_repo)
        for addition in new:
            if addition._upload_mode != "lfs" or addition._should_ignore:
                continue
            oid = addition.upload_info.sha256.hex()
            if oid not in self.hub.store:
                with addition.as_file() as handle:
                    content = handle.read()
                self.hub.store[oid] = content
                self.hub.sent.append((addition.path_in_repo, len(content)))
            addition._is_uploaded = True
            if free_memory:
                addition.path_or_fileobj = b""

    def create_commit(self, **kwargs: Any) -> Any:
        self.hub.create_commit_calls += 1
        if self.hub.on_commit is not None:
            self.hub.on_commit(kwargs)
        everything: list[Any] = kwargs["operations"]
        operations: list[Addition] = [op for op in everything if isinstance(op, Addition)]
        deletions = [
            op.path_in_repo
            for op in everything
            if isinstance(op, Deletion) and op.path_in_repo in self.hub.trees[self.hub.head]
        ]
        self.preupload_lfs_files(repo_id=kwargs["repo_id"], additions=operations, free_memory=False)
        changed = [
            op for op in operations if op._remote_oid is None or op._remote_oid != op._local_oid
        ]
        if not changed and not deletions:
            return types.SimpleNamespace(oid=self.hub.head)
        parent = kwargs.get("parent_commit")
        if parent is not None and parent != self.hub.head:
            msg = "412 Precondition Failed: the branch head moved"
            raise RuntimeError(msg)
        tree = dict(self.hub.trees[self.hub.head])
        for path in deletions:
            del tree[path]
        for op in changed:
            if op._should_ignore:
                continue  # left out of the commit without an error, as the library does
            if op._upload_mode == "regular":
                tree[op.path_in_repo] = _regular(base64.b64decode(op.b64content()))
            else:
                sha = op.upload_info.sha256.hex()
                assert sha in self.hub.store
                tree[op.path_in_repo] = {
                    "content": None,
                    "size": op.upload_info.size,
                    "sha256": sha,
                    "lfs": True,
                }
            op._is_committed = True
        oid = hashlib.sha1(  # noqa: S324 — a fake commit id
            f"{self.hub.head}{len(self.hub.commits)}".encode()
        ).hexdigest()
        self.hub.trees[oid] = tree
        self.hub.head = oid
        self.hub.commits.append(oid)
        if self.hub.after_commit is not None:
            return self.hub.after_commit(oid)
        return types.SimpleNamespace(oid=oid)

    def get_paths_info(self, **kwargs: Any) -> list[Any]:
        if self.hub.on_paths_info is not None:
            self.hub.on_paths_info(kwargs["revision"])
        tree = self.hub.trees[kwargs["revision"]]
        out: list[Any] = []
        for path in kwargs["paths"]:
            entry = tree.get(path)
            if entry is None:
                continue
            if entry["lfs"]:
                pointer = f"oid sha256:{entry['sha256']}\nsize {entry['size']}\n".encode()
                out.append(
                    types.SimpleNamespace(
                        path=path,
                        size=entry["size"],
                        blob_id=git_hash(pointer),
                        lfs=types.SimpleNamespace(sha256=entry["sha256"], size=entry["size"]),
                    )
                )
            else:
                out.append(
                    types.SimpleNamespace(
                        path=path,
                        size=entry["size"],
                        blob_id=git_hash(entry["content"]),
                        lfs=None,
                    )
                )
        return out
