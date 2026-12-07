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
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

__all__ = ["HFHubClient", "RepoType"]


type RepoType = Literal["model", "dataset", "space"]
"""HuggingFace Hub repo categories. ``model`` is the default."""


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
    ) -> Any:
        """Hash one file and upload its content to ``repo_id`` WITHOUT committing it.

        Returns the staged addition to hand to :meth:`commit_staged`. A large file's content is
        uploaded now (LFS or Xet, as the Hub chooses), so the commit that follows carries only
        references; a small file the Hub keeps in git is carried inline by that commit. Content
        the Hub already holds is not sent again, which is what lets a stopped push be re-run
        from roughly where it stopped. Nothing is visible in the repo until a commit.
        """
        hf_mod = self._import_hf()
        api = self._api()
        addition: Any = await asyncio.to_thread(
            hf_mod.CommitOperationAdd, path_in_repo=path_in_repo, path_or_fileobj=str(local_path)
        )
        await asyncio.to_thread(
            api.preupload_lfs_files, repo_id=repo_id, additions=[addition], repo_type=repo_type
        )
        return addition

    async def commit_staged(
        self,
        additions: Sequence[Any],
        repo_id: str,
        *,
        repo_type: RepoType = "model",
        commit_message: str,
        parent_commit: str | None = None,
    ) -> str:
        """Commit additions staged by :meth:`stage_file` in ONE commit.

        ``parent_commit`` makes the Hub refuse the commit when the branch head is no longer that
        commit, so nothing another writer pushed in between is built on unseen. Returns the new
        commit's id when the Hub reports one, else the commit URL.
        """
        if not additions:
            msg = "commit_staged needs at least one staged file"
            raise ValueError(msg)
        api = self._api()
        kwargs: dict[str, Any] = {
            "repo_id": repo_id,
            "repo_type": repo_type,
            "operations": list(additions),
            "commit_message": commit_message,
        }
        if parent_commit is not None:
            kwargs["parent_commit"] = parent_commit
        result: Any = await asyncio.to_thread(api.create_commit, **kwargs)
        oid: Any = getattr(result, "oid", None)
        return str(oid) if isinstance(oid, str) and oid else str(result)

    async def replace_files(
        self,
        files: Mapping[str, str | Path],
        repo_id: str,
        *,
        managed: Sequence[str],
        repo_type: RepoType = "dataset",
        commit_message: str | None = None,
        branch: str | None = None,
    ) -> str:
        """Make ``files`` the repo's managed content in ONE commit, deleting what they replace.

        Every existing file whose path equals or starts with one of ``managed`` and is not in
        ``files`` is deleted in the same commit, so the commit holds exactly this content under
        those paths (a split that no longer exists leaves no stale file behind); other files are
        untouched. ``branch`` commits to that branch, creating it from the default branch if
        missing. Returns the new commit's id when the Hub reports one, else the commit URL.
        """
        if not files:
            msg = "replace_files needs at least one file"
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
        if branch is not None:
            listing["revision"] = branch
        existing: Any = await asyncio.to_thread(lambda: api.list_repo_files(**listing))
        stale = [
            path
            for path in cast("list[str]", list(existing))
            if path not in files and any(path == m or path.startswith(m) for m in managed)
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
