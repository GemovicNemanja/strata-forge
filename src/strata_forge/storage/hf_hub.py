"""HuggingFace Hub helpers for models, datasets, and individual files.

:class:`HFHubClient` wraps ``huggingface_hub.HfApi`` with an async
public surface and a small set of high-level operations Forge
needs day-to-day: push/pull whole repo snapshots, push/pull
individual files, create/delete repos, and list repo contents.
Every call off-loads the sync HfApi method via
``asyncio.to_thread``.

The ``huggingface_hub`` module is imported lazily inside
:meth:`HFHubClient._api`, so importing
:mod:`strata_forge.storage.hf_hub` works without the ``[storage]``
extra installed — the :class:`ImportError` surfaces only on
first network call.

This client is intentionally thin. Anything fancy (revisions,
LFS, allow/ignore patterns) is exposed via the ``extras={}``
passthroughs on each method — Forge never blocks you from the
full HfApi surface.
"""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

if TYPE_CHECKING:
    import re
    from collections.abc import Mapping, Sequence

__all__ = ["HFHubClient", "RemoteFile", "RepoHead", "RepoType", "StagedFile", "git_blob_oid"]


type RepoType = Literal["model", "dataset", "space"]
"""HuggingFace Hub repo categories. ``model`` is the default."""

# Paths asked about in one paths-info request.
_PATHS_INFO_BATCH = 100


def git_blob_oid(content: bytes) -> str:
    """The git object id of a file holding ``content`` (``git hash-object``), as the Hub reports it
    for a file stored in git rather than LFS."""
    return hashlib.sha1(b"blob %d\0" % len(content) + content, usedforsecurity=False).hexdigest()


def _read_exactly(path: Path, size: int) -> bytes | None:
    """The file's bytes when it holds exactly ``size`` of them, else ``None``."""
    with path.open("rb") as handle:
        content = handle.read(size + 1)
    return content if len(content) == size else None


@dataclass(frozen=True)
class StagedFile:
    """A file :meth:`HFHubClient.stage_file` staged for a commit.

    ``upload_mode`` is how the Hub stores it (``lfs`` or ``regular``); ``git_oid`` is the git
    object id of a ``regular`` file's content (the content the commit carries); ``ignored`` is set
    when the repo's ``.gitignore`` excludes the path; ``remote_oid`` is what the Hub reported the
    branch head holding at that path (the LFS SHA-256 or the git object id), ``None`` when it holds
    nothing there. ``addition`` is the Hub library's operation.
    """

    path_in_repo: str
    size: int
    sha256: str
    upload_mode: str | None
    ignored: bool
    git_oid: str | None
    remote_oid: str | None
    addition: Any

    @property
    def unchanged(self) -> bool:
        """Whether the branch head already holds exactly this content at this path: the case the
        Hub library leaves out of a commit, making no commit at all when every file is so."""
        local = self.sha256 if self.upload_mode == "lfs" else self.git_oid
        return self.remote_oid is not None and self.remote_oid == local


@dataclass(frozen=True)
class RemoteFile:
    """A file in a repo at a revision: its size, git object id and, when in LFS, its SHA-256."""

    path: str
    size: int
    blob_id: str | None
    lfs_sha256: str | None


@dataclass(frozen=True, slots=True)
class RepoHead:
    """What :meth:`HFHubClient.repo_head` reads: visibility and the default branch's commit."""

    private: bool
    commit: str | None


def _repo_not_found(exc: BaseException) -> bool:
    # Matched by name so the check holds whichever module path the Hub client exports it from.
    return any(cls.__name__ == "RepositoryNotFoundError" for cls in type(exc).__mro__)


class HFHubClient:
    """Async wrapper around ``huggingface_hub.HfApi``.

    Args:
        token: Hugging Face access token. When ``None``, falls back
            to :class:`strata_forge.config.HuggingFaceConfig` (which reads
            ``HF_TOKEN`` from the environment or ``.env``), then to
            the ``huggingface_hub`` library's own resolution (env
            var or cached login). ``False`` sends no token and skips
            every fallback: the request is anonymous whatever
            credential the machine holds (a download ``huggingface_hub``
            can answer from its local cache still succeeds).
        endpoint: Custom Hub endpoint URL. When ``None``, falls back
            to :class:`strata_forge.config.HuggingFaceConfig` (``HF_ENDPOINT``).
            Default is the public ``https://huggingface.co``.
        api: Optional pre-built ``HfApi`` instance — useful for
            tests and for sharing one API client across many
            calls. When set, ``token`` / ``endpoint`` are ignored.
    """

    def __init__(
        self,
        *,
        token: str | Literal[False] | None = None,
        endpoint: str | None = None,
        api: Any | None = None,
    ) -> None:
        self._token: str | Literal[False] | None = token
        self._endpoint = endpoint
        self._explicit_api = api
        self._api_cached: Any | None = None

    def _resolve_token_and_endpoint(self) -> tuple[str | Literal[False] | None, str | None]:
        """Apply strata_forge.config fallback for any kwarg left as ``None``.

        Settings are loaded lazily so importing :mod:`strata_forge.storage`
        stays free of side effects, and so tests can construct the
        client without configuring the settings singleton.
        """
        token = self._token
        endpoint = self._endpoint
        if token is None or endpoint is None:
            try:
                from strata_forge.config import get_settings

                cfg = get_settings().huggingface
            except Exception:
                # Settings load failures (missing .env, validation errors,
                # etc.) must not break a caller that passed an explicit
                # token or doesn't need auth (public read).
                cfg = None
            if cfg is not None:
                if token is None and cfg.token is not None:
                    token = cfg.token.get_secret_value()
                if endpoint is None and cfg.endpoint is not None:
                    endpoint = cfg.endpoint
        return token, endpoint

    def _import_hf(self) -> Any:
        try:
            return __import__("huggingface_hub")
        except ImportError as exc:
            msg = (
                "The [storage] extra is required for HFHubClient. "
                "Install it with: pip install 'strata-forge[storage]'."
            )
            raise ImportError(msg) from exc

    def _api(self) -> Any:
        if self._explicit_api is not None:
            return self._explicit_api
        if self._api_cached is not None:
            return self._api_cached
        hf_mod = self._import_hf()
        token, endpoint = self._resolve_token_and_endpoint()
        kwargs: dict[str, Any] = {}
        if token is not None:
            kwargs["token"] = token
        if endpoint is not None:
            kwargs["endpoint"] = endpoint
        self._api_cached = hf_mod.HfApi(**kwargs)
        return self._api_cached

    # -----------------------------------------------------------------
    # Repo lifecycle
    # -----------------------------------------------------------------

    async def create_repo(
        self,
        repo_id: str,
        *,
        repo_type: RepoType = "model",
        private: bool = False,
        exist_ok: bool = True,
        extras: Mapping[str, Any] | None = None,
    ) -> str:
        """Create a repo on the Hub. Returns the canonical repo URL.

        Args:
            repo_id: ``"owner/name"``.
            repo_type: ``"model"`` / ``"dataset"`` / ``"space"``.
            private: Visibility.
            exist_ok: Don't raise when the repo already exists.
            extras: Verbatim passthrough to ``HfApi.create_repo``
                (e.g. ``space_sdk=`` for spaces).
        """
        api = self._api()
        kwargs: dict[str, Any] = {
            "repo_id": repo_id,
            "repo_type": repo_type,
            "private": private,
            "exist_ok": exist_ok,
        }
        if extras:
            kwargs.update(extras)
        url: Any = await asyncio.to_thread(api.create_repo, **kwargs)
        return str(url)

    async def is_private(self, repo_id: str, *, repo_type: RepoType = "model") -> bool:
        """Whether the repo is private. Raises whatever the Hub client raises when it is missing.

        ``create_repo(private=True, exist_ok=True)`` leaves an EXISTING repo's visibility as it
        is, so a caller that must not publish needs to ask rather than assume.
        """
        api = self._api()
        info: Any = await asyncio.to_thread(api.repo_info, repo_id=repo_id, repo_type=repo_type)
        return bool(getattr(info, "private", False))

    async def repo_head(self, repo_id: str, *, repo_type: RepoType = "model") -> RepoHead | None:
        """The repo's visibility and head commit, or ``None`` when it does not exist (or the
        credential cannot see it). Any other failure is raised."""
        api = self._api()
        try:
            info: Any = await asyncio.to_thread(api.repo_info, repo_id=repo_id, repo_type=repo_type)
        except Exception as exc:
            if _repo_not_found(exc):
                return None
            raise
        sha: Any = getattr(info, "sha", None)
        return RepoHead(
            private=bool(getattr(info, "private", False)),
            commit=sha if isinstance(sha, str) and sha else None,
        )

    async def delete_repo(
        self,
        repo_id: str,
        *,
        repo_type: RepoType = "model",
    ) -> None:
        """Delete a repo from the Hub."""
        api = self._api()
        await asyncio.to_thread(api.delete_repo, repo_id=repo_id, repo_type=repo_type)

    async def list_repo_files(
        self,
        repo_id: str,
        *,
        repo_type: RepoType = "model",
        revision: str | None = None,
    ) -> tuple[str, ...]:
        """List file paths in a repo at the given revision."""
        api = self._api()
        kwargs: dict[str, Any] = {"repo_id": repo_id, "repo_type": repo_type}
        if revision is not None:
            kwargs["revision"] = revision
        raw: Any = await asyncio.to_thread(api.list_repo_files, **kwargs)
        return tuple(str(p) for p in raw)

    # -----------------------------------------------------------------
    # Single-file operations
    # -----------------------------------------------------------------

    async def download_file(
        self,
        repo_id: str,
        filename: str,
        *,
        local_dir: str | Path | None = None,
        repo_type: RepoType = "model",
        revision: str | None = None,
        extras: Mapping[str, Any] | None = None,
    ) -> Path:
        """Download one file from a repo. Returns the local path."""
        hf_mod = self._import_hf()
        kwargs: dict[str, Any] = {
            "repo_id": repo_id,
            "filename": filename,
            "repo_type": repo_type,
        }
        if local_dir is not None:
            kwargs["local_dir"] = str(local_dir)
        if revision is not None:
            kwargs["revision"] = revision
        token, endpoint = self._resolve_token_and_endpoint()
        if token is not None:
            kwargs["token"] = token
        if endpoint is not None:
            kwargs["endpoint"] = endpoint
        if extras:
            kwargs.update(extras)
        path: Any = await asyncio.to_thread(hf_mod.hf_hub_download, **kwargs)
        return Path(str(path))

    async def upload_file(
        self,
        local_path: str | Path,
        path_in_repo: str,
        repo_id: str,
        *,
        repo_type: RepoType = "model",
        commit_message: str | None = None,
        extras: Mapping[str, Any] | None = None,
    ) -> str:
        """Upload one file. Returns the resulting commit URL / hash."""
        api = self._api()
        kwargs: dict[str, Any] = {
            "path_or_fileobj": str(local_path),
            "path_in_repo": path_in_repo,
            "repo_id": repo_id,
            "repo_type": repo_type,
        }
        if commit_message is not None:
            kwargs["commit_message"] = commit_message
        if extras:
            kwargs.update(extras)
        result: Any = await asyncio.to_thread(api.upload_file, **kwargs)
        return str(result)

    # -----------------------------------------------------------------
    # Snapshot operations (whole models, whole datasets)
    # -----------------------------------------------------------------

    async def download_snapshot(
        self,
        repo_id: str,
        *,
        local_dir: str | Path | None = None,
        repo_type: RepoType = "model",
        revision: str | None = None,
        allow_patterns: tuple[str, ...] | None = None,
        ignore_patterns: tuple[str, ...] | None = None,
        extras: Mapping[str, Any] | None = None,
    ) -> Path:
        """Download an entire repo snapshot. Returns the local dir."""
        hf_mod = self._import_hf()
        kwargs: dict[str, Any] = {
            "repo_id": repo_id,
            "repo_type": repo_type,
        }
        if local_dir is not None:
            kwargs["local_dir"] = str(local_dir)
        if revision is not None:
            kwargs["revision"] = revision
        if allow_patterns is not None:
            kwargs["allow_patterns"] = list(allow_patterns)
        if ignore_patterns is not None:
            kwargs["ignore_patterns"] = list(ignore_patterns)
        token, endpoint = self._resolve_token_and_endpoint()
        if token is not None:
            kwargs["token"] = token
        if endpoint is not None:
            kwargs["endpoint"] = endpoint
        if extras:
            kwargs.update(extras)
        path: Any = await asyncio.to_thread(hf_mod.snapshot_download, **kwargs)
        return Path(str(path))

    async def upload_folder(
        self,
        local_dir: str | Path,
        repo_id: str,
        *,
        repo_type: RepoType = "model",
        path_in_repo: str | None = None,
        commit_message: str | None = None,
        allow_patterns: tuple[str, ...] | None = None,
        ignore_patterns: tuple[str, ...] | None = None,
        extras: Mapping[str, Any] | None = None,
    ) -> str:
        """Upload an entire directory. Returns the commit URL / hash."""
        api = self._api()
        kwargs: dict[str, Any] = {
            "folder_path": str(local_dir),
            "repo_id": repo_id,
            "repo_type": repo_type,
        }
        if path_in_repo is not None:
            kwargs["path_in_repo"] = path_in_repo
        if commit_message is not None:
            kwargs["commit_message"] = commit_message
        if allow_patterns is not None:
            kwargs["allow_patterns"] = list(allow_patterns)
        if ignore_patterns is not None:
            kwargs["ignore_patterns"] = list(ignore_patterns)
        if extras:
            kwargs.update(extras)
        result: Any = await asyncio.to_thread(api.upload_folder, **kwargs)
        return str(result)

    async def upload_files(
        self,
        files: Mapping[str, str | Path],
        repo_id: str,
        *,
        repo_type: RepoType = "model",
        commit_message: str | None = None,
    ) -> str:
        """Upload exactly ``files`` (``{path_in_repo: local_path}``) in ONE commit.

        Unlike :meth:`upload_folder`, nothing else is listed or considered: the commit is exactly
        these files, all or nothing. Returns the new commit's id when the Hub reports one, else
        the commit URL.
        """
        if not files:
            msg = "upload_files needs at least one file"
            raise ValueError(msg)
        hf_mod = self._import_hf()
        api = self._api()
        operations = [
            hf_mod.CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(local))
            for name, local in files.items()
        ]
        kwargs: dict[str, Any] = {
            "repo_id": repo_id,
            "repo_type": repo_type,
            "operations": operations,
            "commit_message": commit_message or f"upload {len(operations)} files",
        }
        result: Any = await asyncio.to_thread(api.create_commit, **kwargs)
        oid: Any = getattr(result, "oid", None)
        return str(oid) if isinstance(oid, str) and oid else str(result)

    async def stage_file(
        self,
        local_path: str | Path,
        path_in_repo: str,
        repo_id: str,
        *,
        repo_type: RepoType = "model",
    ) -> StagedFile:
        """Hash one file and upload its content to ``repo_id`` WITHOUT committing it.

        Returns what :meth:`commit_staged` commits. The Hub decides how the file is stored: a
        large one (``lfs``) has its content uploaded now (LFS or Xet), so the commit carries only
        its hash; a small one (``regular``) is carried inline by the commit, and its bytes are read
        here ONCE, checked against the hash and kept, so the commit sends exactly the content that
        was hashed rather than re-reading the file later. Content the Hub already holds is not sent
        again, which is what lets a stopped push be re-run from roughly where it stopped. Nothing
        is visible in the repo until a commit.

        ``ignored`` reports that the repo's ``.gitignore`` excludes the path: the Hub library
        would then leave the file out of the commit without an error.
        """
        hf_mod = self._import_hf()
        api = self._api()
        addition: Any = await asyncio.to_thread(
            hf_mod.CommitOperationAdd, path_in_repo=path_in_repo, path_or_fileobj=str(local_path)
        )
        await asyncio.to_thread(
            api.preupload_lfs_files, repo_id=repo_id, additions=[addition], repo_type=repo_type
        )
        info: Any = addition.upload_info
        size = int(info.size)
        sha256 = bytes(info.sha256).hex()
        mode: Any = getattr(addition, "_upload_mode", None)
        git_oid: str | None = None
        if mode == "regular":
            content = await asyncio.to_thread(_read_exactly, Path(local_path), size)
            if content is None or hashlib.sha256(content).hexdigest() != sha256:
                msg = f"{path_in_repo} changed after it was hashed"
                raise ValueError(msg)
            addition.path_or_fileobj = content
            git_oid = git_blob_oid(content)
        remote: Any = getattr(addition, "_remote_oid", None)
        return StagedFile(
            path_in_repo=path_in_repo,
            size=size,
            sha256=sha256,
            upload_mode=mode if isinstance(mode, str) else None,
            ignored=bool(getattr(addition, "_should_ignore", False)),
            git_oid=git_oid,
            remote_oid=remote if isinstance(remote, str) and remote else None,
            addition=addition,
        )

    async def commit_staged(
        self,
        staged: Sequence[StagedFile],
        repo_id: str,
        *,
        repo_type: RepoType = "model",
        commit_message: str,
        parent_commit: str | None = None,
    ) -> str:
        """Commit files staged by :meth:`stage_file` in ONE commit.

        A file the repo's ``.gitignore`` excludes is refused (``ValueError``) rather than left
        out. ``parent_commit`` makes the Hub refuse the commit when the branch head is no longer
        that commit. When every file is already in the repo unchanged, the Hub library makes no
        commit and answers with the CURRENT head, so a caller that must know whether it committed
        compares the answer with the head it read first (:meth:`head_commit`). Returns the
        commit's id when the Hub reports one, else the commit URL.
        """
        if not staged:
            msg = "commit_staged needs at least one staged file"
            raise ValueError(msg)
        ignored = [f.path_in_repo for f in staged if f.ignored]
        if ignored:
            msg = (
                f"the repo's .gitignore excludes {ignored!r}; they would be left out of the commit"
            )
            raise ValueError(msg)
        api = self._api()
        kwargs: dict[str, Any] = {
            "repo_id": repo_id,
            "repo_type": repo_type,
            "operations": [f.addition for f in staged],
            "commit_message": commit_message,
        }
        if parent_commit is not None:
            kwargs["parent_commit"] = parent_commit
        result: Any = await asyncio.to_thread(api.create_commit, **kwargs)
        oid: Any = getattr(result, "oid", None)
        return str(oid) if isinstance(oid, str) and oid else str(result)

    async def head_commit(self, repo_id: str, *, repo_type: RepoType = "model") -> str | None:
        """The commit the repo's default branch points at, or ``None`` when the Hub reports none."""
        api = self._api()
        info: Any = await asyncio.to_thread(api.repo_info, repo_id=repo_id, repo_type=repo_type)
        sha: Any = getattr(info, "sha", None)
        return sha if isinstance(sha, str) and sha else None

    async def paths_info(
        self,
        repo_id: str,
        paths: Sequence[str],
        *,
        repo_type: RepoType = "model",
        revision: str,
    ) -> dict[str, RemoteFile]:
        """The FILES among ``paths`` at ``revision``, by path: size, git oid and LFS hash.

        A path that is missing or is a folder is absent from the answer.
        """
        api = self._api()
        found: dict[str, RemoteFile] = {}
        names = list(paths)
        for start in range(0, len(names), _PATHS_INFO_BATCH):
            batch = names[start : start + _PATHS_INFO_BATCH]
            entries: Any = await asyncio.to_thread(
                api.get_paths_info,
                repo_id=repo_id,
                paths=batch,
                repo_type=repo_type,
                revision=revision,
            )
            for entry in list(entries):
                path: Any = getattr(entry, "path", None)
                size: Any = getattr(entry, "size", None)
                blob_id: Any = getattr(entry, "blob_id", None)
                if not isinstance(path, str) or not isinstance(size, int):
                    continue  # a folder: no size, no blob
                lfs: Any = getattr(entry, "lfs", None)
                lfs_sha: Any = getattr(lfs, "sha256", None) if lfs is not None else None
                found[path] = RemoteFile(
                    path=path,
                    size=size,
                    blob_id=blob_id if isinstance(blob_id, str) else None,
                    lfs_sha256=lfs_sha if isinstance(lfs_sha, str) else None,
                )
        return found

    async def replace_files(
        self,
        files: Mapping[str, str | Path],
        repo_id: str,
        *,
        managed: Sequence[str],
        repo_type: RepoType = "dataset",
        commit_message: str | None = None,
        branch: str | None = None,
        managed_pattern: re.Pattern[str] | None = None,
        parent_commit: str | None = None,
    ) -> str:
        """Make ``files`` the repo's managed content in ONE commit, deleting what they replace.

        Every existing file whose path equals or starts with one of ``managed``, or fully matches
        ``managed_pattern``, and is not in ``files`` is deleted in the same commit, so the commit
        holds exactly this content under those paths (a split that no longer exists leaves no
        stale file behind); other files are untouched. ``branch`` commits to that branch, creating
        it from the default branch if missing. ``parent_commit`` lists the existing files at that
        commit and makes the Hub refuse the commit when the head is no longer it, so nothing
        another writer pushed in between is built on unseen. Returns the new commit's id when the
        Hub reports one, else the commit URL.
        """
        if not files:
            msg = "replace_files needs at least one file"
            raise ValueError(msg)
        if parent_commit is not None and branch is not None:
            msg = "replace_files takes a parent_commit or a branch, not both"
            raise ValueError(msg)
        hf_mod = self._import_hf()
        api = self._api()
        if branch is not None:
            await asyncio.to_thread(
                lambda: api.create_branch(
                    repo_id=repo_id, branch=branch, repo_type=repo_type, exist_ok=True
                )
            )
        listing: dict[str, Any] = {"repo_id": repo_id, "repo_type": repo_type}
        if branch is not None or parent_commit is not None:
            listing["revision"] = parent_commit or branch
        existing: Any = await asyncio.to_thread(lambda: api.list_repo_files(**listing))
        stale = [
            path
            for path in cast("list[str]", list(existing))
            if path not in files
            and (
                any(path == m or path.startswith(m) for m in managed)
                or (managed_pattern is not None and managed_pattern.fullmatch(path) is not None)
            )
        ]
        operations: list[Any] = [
            hf_mod.CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(local))
            for name, local in files.items()
        ]
        operations += [hf_mod.CommitOperationDelete(path_in_repo=path) for path in stale]
        kwargs: dict[str, Any] = {
            "repo_id": repo_id,
            "repo_type": repo_type,
            "operations": operations,
            "commit_message": commit_message or f"replace {len(files)} files",
        }
        if branch is not None:
            kwargs["revision"] = branch
        if parent_commit is not None:
            kwargs["parent_commit"] = parent_commit
        result: Any = await asyncio.to_thread(api.create_commit, **kwargs)
        oid: Any = getattr(result, "oid", None)
        return str(oid) if isinstance(oid, str) and oid else str(result)

    # -----------------------------------------------------------------
    # Convenience wrappers
    # -----------------------------------------------------------------

    async def push_model(
        self,
        local_dir: str | Path,
        repo_id: str,
        *,
        commit_message: str | None = None,
        private: bool = False,
        allow_patterns: tuple[str, ...] | None = None,
        ignore_patterns: tuple[str, ...] | None = None,
    ) -> str:
        """Create-if-missing + upload a model directory to ``repo_id``.

        Convenience over :meth:`create_repo` + :meth:`upload_folder`.
        """
        await self.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
        return await self.upload_folder(
            local_dir,
            repo_id,
            repo_type="model",
            commit_message=commit_message,
            allow_patterns=allow_patterns,
            ignore_patterns=ignore_patterns,
        )

    async def pull_model(
        self,
        repo_id: str,
        local_dir: str | Path,
        *,
        revision: str | None = None,
        allow_patterns: tuple[str, ...] | None = None,
    ) -> Path:
        """Download a model snapshot to ``local_dir``."""
        return await self.download_snapshot(
            repo_id,
            local_dir=local_dir,
            repo_type="model",
            revision=revision,
            allow_patterns=allow_patterns,
        )

    async def push_dataset(
        self,
        local_dir: str | Path,
        repo_id: str,
        *,
        commit_message: str | None = None,
        private: bool = False,
    ) -> str:
        """Create-if-missing + upload a dataset directory to ``repo_id``."""
        await self.create_repo(repo_id, repo_type="dataset", private=private, exist_ok=True)
        return await self.upload_folder(
            local_dir,
            repo_id,
            repo_type="dataset",
            commit_message=commit_message,
        )

    async def pull_dataset(
        self,
        repo_id: str,
        local_dir: str | Path,
        *,
        revision: str | None = None,
    ) -> Path:
        """Download a dataset snapshot to ``local_dir``."""
        return await self.download_snapshot(
            repo_id,
            local_dir=local_dir,
            repo_type="dataset",
            revision=revision,
        )
