"""Unit tests for `strata_forge.storage.hf_hub.HFHubClient`."""

from __future__ import annotations

import hashlib
import re
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from strata_forge.storage import HFHubClient
from tests.unit.storage import fake_hub


class _FakeApi:
    """Fake HfApi capturing every call."""

    def __init__(self, **kwargs: Any) -> None:
        self.init_kwargs = kwargs
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def create_repo(self, **kwargs: Any) -> str:
        self.calls.append(("create_repo", kwargs))
        return f"https://huggingface.co/{kwargs['repo_id']}"

    def delete_repo(self, **kwargs: Any) -> None:
        self.calls.append(("delete_repo", kwargs))

    def repo_info(self, **kwargs: Any) -> Any:
        self.calls.append(("repo_info", kwargs))
        return types.SimpleNamespace(private=kwargs["repo_id"].endswith("-private"))

    def list_repo_files(self, **kwargs: Any) -> list[str]:
        self.calls.append(("list_repo_files", kwargs))
        return ["config.json", "model.safetensors", "tokenizer.json"]

    def upload_file(self, **kwargs: Any) -> str:
        self.calls.append(("upload_file", kwargs))
        return f"https://huggingface.co/{kwargs['repo_id']}/commit/abc"

    def upload_folder(self, **kwargs: Any) -> str:
        self.calls.append(("upload_folder", kwargs))
        return f"https://huggingface.co/{kwargs['repo_id']}/commit/def"

    def create_commit(self, **kwargs: Any) -> str:
        self.calls.append(("create_commit", kwargs))
        return f"https://huggingface.co/{kwargs['repo_id']}/commit/ghi"

    def create_branch(self, **kwargs: Any) -> None:
        self.calls.append(("create_branch", kwargs))


@pytest.fixture
def fake_hf(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {
        "snapshot_calls": [],
        "download_file_calls": [],
        "HfApi_kwargs": None,
        "last_api": None,
    }

    def _hf_hub_download(**kwargs: Any) -> str:
        state["download_file_calls"].append(kwargs)
        return f"/cache/{kwargs['filename']}"

    def _snapshot_download(**kwargs: Any) -> str:
        state["snapshot_calls"].append(kwargs)
        local = kwargs.get("local_dir", "/cache/" + kwargs["repo_id"])
        return str(local)

    def _make_api(**kwargs: Any) -> _FakeApi:
        state["HfApi_kwargs"] = kwargs
        api = _FakeApi(**kwargs)
        state["last_api"] = api
        return api

    fake = types.ModuleType("huggingface_hub")
    fake.hf_hub_download = _hf_hub_download  # type: ignore[attr-defined]
    fake.snapshot_download = _snapshot_download  # type: ignore[attr-defined]
    fake.HfApi = _make_api  # type: ignore[attr-defined]
    fake.CommitOperationAdd = lambda **kw: ("add", kw)  # type: ignore[attr-defined]
    fake.CommitOperationDelete = lambda **kw: ("delete", kw)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    return state


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch) -> fake_hub.Hub:
    fake = fake_hub.Hub()
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake.module())
    return fake


class TestStagedCommit:
    """``stage_file`` + ``commit_staged`` against a fake that models the Hub library's push."""

    async def test_a_large_file_is_uploaded_and_a_small_one_waits_for_the_commit(
        self, hub: fake_hub.Hub, tmp_path: Path
    ) -> None:
        big = tmp_path / "model.safetensors"
        big.write_bytes(b"w" * 200)
        small = tmp_path / "config.json"
        small.write_text("{}")
        client = HFHubClient(token="hf_x")
        staged_big = await client.stage_file(big, "model.safetensors", "me/m")
        staged_small = await client.stage_file(small, "config.json", "me/m")
        assert (staged_big.upload_mode, staged_small.upload_mode) == ("lfs", "regular")
        assert hub.sent == [("model.safetensors", 200)]
        assert staged_big.sha256 == hashlib.sha256(b"w" * 200).hexdigest()
        assert staged_big.git_oid is None
        assert staged_small.git_oid == fake_hub.git_hash(b"{}")
        assert hub.commits == []
        oid = await client.commit_staged(
            [staged_big, staged_small], "me/m", commit_message="m", parent_commit=fake_hub.CREATED
        )
        assert hub.commits == [oid]
        assert hub.committed("config.json") == b"{}"

    async def test_a_regular_file_is_committed_from_the_bytes_that_were_hashed(
        self, hub: fake_hub.Hub, tmp_path: Path
    ) -> None:
        small = tmp_path / "config.json"
        small.write_text('{"a": 1}')
        client = HFHubClient(token="hf_x")
        staged = await client.stage_file(small, "config.json", "me/m")
        small.write_text('{"a": 2}')  # rewritten after staging, before the commit
        await client.commit_staged([staged], "me/m", commit_message="m")
        assert hub.committed("config.json") == b'{"a": 1}'

    async def test_a_regular_file_changed_between_hash_and_read_is_refused(
        self, hub: fake_hub.Hub, tmp_path: Path
    ) -> None:
        small = tmp_path / "config.json"
        small.write_text('{"a": 1}')

        def _rewrite(_addition: Any) -> None:
            small.write_text('{"a": 2}')

        hub.on_preupload = _rewrite
        with pytest.raises(ValueError, match="changed after it was hashed"):
            await HFHubClient(token="hf_x").stage_file(small, "config.json", "me/m")

    async def test_an_ignored_file_is_reported_and_refused_at_the_commit(
        self, hub: fake_hub.Hub, tmp_path: Path
    ) -> None:
        hub.gitignore = ["*.json"]
        small = tmp_path / "config.json"
        small.write_text("{}")
        client = HFHubClient(token="hf_x")
        staged = await client.stage_file(small, "config.json", "me/m")
        assert staged.ignored
        with pytest.raises(ValueError, match="gitignore"):
            await client.commit_staged([staged], "me/m", commit_message="m")
        assert hub.commits == []

    async def test_an_unchanged_push_makes_no_commit_and_answers_the_head(
        self, hub: fake_hub.Hub, tmp_path: Path
    ) -> None:
        small = tmp_path / "config.json"
        small.write_text("{}")
        client = HFHubClient(token="hf_x")
        first = await client.commit_staged(
            [await client.stage_file(small, "config.json", "me/m")], "me/m", commit_message="m"
        )
        again = await client.commit_staged(
            [await client.stage_file(small, "config.json", "me/m")], "me/m", commit_message="m"
        )
        assert again == first == await client.head_commit("me/m")
        assert hub.commits == [first]

    async def test_paths_info_reports_size_git_oid_and_lfs_hash(
        self, hub: fake_hub.Hub, tmp_path: Path
    ) -> None:
        big = tmp_path / "model.safetensors"
        big.write_bytes(b"w" * 200)
        client = HFHubClient(token="hf_x")
        oid = await client.commit_staged(
            [await client.stage_file(big, "model.safetensors", "me/m")], "me/m", commit_message="m"
        )
        info = await client.paths_info(
            "me/m", [".gitattributes", "model.safetensors", "absent"], revision=oid
        )
        assert set(info) == {".gitattributes", "model.safetensors"}
        assert info["model.safetensors"].lfs_sha256 == hashlib.sha256(b"w" * 200).hexdigest()
        assert info[".gitattributes"].lfs_sha256 is None
        assert info[".gitattributes"].blob_id == fake_hub.git_hash(b"*.safetensors filter=lfs\n")

    async def test_commit_staged_refuses_an_empty_commit(self, hub: fake_hub.Hub) -> None:
        with pytest.raises(ValueError, match="at least one"):
            await HFHubClient(token="hf_x").commit_staged([], "me/m", commit_message="m")


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


class TestConstruction:
    async def test_lazy_api_construction(self, fake_hf: dict[str, Any]) -> None:
        client = HFHubClient(token="hf_xyz", endpoint="https://hub.example.com")
        # No HfApi until first use.
        assert fake_hf["HfApi_kwargs"] is None
        await client.create_repo("me/repo")
        assert fake_hf["HfApi_kwargs"] == {
            "token": "hf_xyz",
            "endpoint": "https://hub.example.com",
        }

    async def test_explicit_api_short_circuits_construction(self, fake_hf: dict[str, Any]) -> None:
        api = _FakeApi()
        client = HFHubClient(api=api)
        await client.delete_repo("me/repo")
        # HfApi was never invoked because we passed an explicit api=.
        assert fake_hf["HfApi_kwargs"] is None
        assert api.calls == [("delete_repo", {"repo_id": "me/repo", "repo_type": "model"})]

    async def test_api_cached_across_calls(self, fake_hf: dict[str, Any]) -> None:
        client = HFHubClient(token="t")
        await client.create_repo("a/b")
        first = fake_hf["last_api"]
        await client.delete_repo("a/b")
        second = fake_hf["last_api"]
        assert first is second

    def test_missing_extra_at_use(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import asyncio

        monkeypatch.setitem(sys.modules, "huggingface_hub", None)
        client = HFHubClient(token="t")
        with pytest.raises(ImportError, match=r"\[storage\] extra"):
            asyncio.run(client.create_repo("me/repo"))


# ---------------------------------------------------------------------------
# Repo lifecycle
# ---------------------------------------------------------------------------


class TestRepoLifecycle:
    async def test_create_repo_defaults(self, fake_hf: dict[str, Any]) -> None:
        client = HFHubClient()
        url = await client.create_repo("me/llama-finetune")
        assert url == "https://huggingface.co/me/llama-finetune"
        kwargs = fake_hf["last_api"].calls[0][1]
        assert kwargs["repo_type"] == "model"
        assert kwargs["private"] is False
        assert kwargs["exist_ok"] is True

    async def test_create_repo_private_dataset(self, fake_hf: dict[str, Any]) -> None:
        client = HFHubClient()
        await client.create_repo("me/private-ds", repo_type="dataset", private=True, exist_ok=False)
        kwargs = fake_hf["last_api"].calls[0][1]
        assert kwargs["repo_type"] == "dataset"
        assert kwargs["private"] is True
        assert kwargs["exist_ok"] is False

    async def test_is_private_reads_the_repo_visibility(self, fake_hf: dict[str, Any]) -> None:
        client = HFHubClient()
        assert await client.is_private("me/out-private", repo_type="dataset") is True
        assert await client.is_private("me/out-public", repo_type="dataset") is False
        assert fake_hf["last_api"].calls[0] == (
            "repo_info",
            {"repo_id": "me/out-private", "repo_type": "dataset"},
        )

    async def test_upload_files_is_one_commit_of_exactly_those_files(
        self, fake_hf: dict[str, Any]
    ) -> None:
        client = HFHubClient()
        await client.upload_files(
            {"results.parquet": "/r/results.parquet", "manifest.json": Path("/r/manifest.json")},
            "me/out",
            repo_type="dataset",
            commit_message="results",
        )
        ((name, kwargs),) = fake_hf["last_api"].calls
        assert name == "create_commit"
        assert kwargs["repo_id"] == "me/out"
        assert kwargs["repo_type"] == "dataset"
        assert kwargs["commit_message"] == "results"
        assert kwargs["operations"] == [
            ("add", {"path_in_repo": "results.parquet", "path_or_fileobj": "/r/results.parquet"}),
            ("add", {"path_in_repo": "manifest.json", "path_or_fileobj": "/r/manifest.json"}),
        ]

    async def test_upload_files_returns_the_commit_oid_when_the_hub_reports_one(
        self, fake_hf: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class _Info(str):
            oid = "f" * 40

        def _commit_info(self: object, **kwargs: object) -> _Info:
            del self, kwargs
            return _Info("https://huggingface.co/me/out/commit/fff")

        client = HFHubClient()
        # The first upload builds the fake api; its create_commit then reports a CommitInfo.
        assert "/commit/" in await client.upload_files({"a.json": "/a.json"}, "me/out")
        monkeypatch.setattr(
            type(fake_hf["last_api"]),
            "create_commit",
            _commit_info,
        )
        assert await client.upload_files({"a.json": "/a.json"}, "me/out") == "f" * 40

    async def test_replace_files_deletes_what_the_new_content_replaces_in_the_same_commit(
        self, fake_hf: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = HFHubClient()
        await client.create_repo("me/ds")
        api = fake_hf["last_api"]

        def _listing(**_kw: object) -> list[str]:
            return [".gitattributes", "data/train-0.parquet", "data/old-0.parquet", "notes.md"]

        monkeypatch.setattr(api, "list_repo_files", _listing)
        await client.replace_files(
            {"data/train-0.parquet": "/o/t.parquet", "manifest.json": "/o/m.json"},
            "me/ds",
            managed=["data/", "manifest.json"],
            commit_message="materialize",
            branch="preview-run1",
        )
        assert api.calls[1] == (
            "create_branch",
            {
                "repo_id": "me/ds",
                "branch": "preview-run1",
                "repo_type": "dataset",
                "exist_ok": True,
            },
        )
        (_, commit) = api.calls[-1]
        assert commit["revision"] == "preview-run1"
        assert commit["operations"] == [
            ("add", {"path_in_repo": "data/train-0.parquet", "path_or_fileobj": "/o/t.parquet"}),
            ("add", {"path_in_repo": "manifest.json", "path_or_fileobj": "/o/m.json"}),
            ("delete", {"path_in_repo": "data/old-0.parquet"}),
        ]

    async def test_replace_files_manages_a_pattern_at_a_parent_commit(
        self, fake_hf: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = HFHubClient()
        await client.create_repo("me/ds")
        api = fake_hf["last_api"]
        listed: list[dict[str, object]] = []

        def _listing(**kw: object) -> list[str]:
            listed.append(kw)
            return [
                "README.md",
                "data/train-00000-of-00001.parquet",
                "data/urgent-00000-of-00002.parquet",
                "data/urgent-00001-of-00002.parquet",
                "data/urgent-extra-00000-of-00001.parquet",
            ]

        monkeypatch.setattr(api, "list_repo_files", _listing)
        parent = "a" * 40
        await client.replace_files(
            {"data/urgent-00000-of-00001.parquet": "/o/u.parquet"},
            "me/ds",
            managed=(),
            managed_pattern=re.compile(r"data/urgent-\d{5}-of-\d{5}\.parquet"),
            parent_commit=parent,
        )
        assert listed[-1]["revision"] == parent
        (_, commit) = api.calls[-1]
        assert commit["parent_commit"] == parent
        assert "revision" not in commit
        assert commit["operations"] == [
            (
                "add",
                {
                    "path_in_repo": "data/urgent-00000-of-00001.parquet",
                    "path_or_fileobj": "/o/u.parquet",
                },
            ),
            ("delete", {"path_in_repo": "data/urgent-00000-of-00002.parquet"}),
            ("delete", {"path_in_repo": "data/urgent-00001-of-00002.parquet"}),
        ]

    async def test_replace_files_takes_a_parent_commit_or_a_branch(
        self, fake_hf: dict[str, Any]
    ) -> None:
        del fake_hf
        with pytest.raises(ValueError, match="not both"):
            await HFHubClient().replace_files(
                {"a": "/a"}, "me/ds", managed=(), branch="b", parent_commit="a" * 40
            )

    async def test_repo_head_reads_visibility_and_commit_and_none_when_missing(
        self, fake_hf: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = HFHubClient()
        await client.create_repo("me/ds")
        api = fake_hf["last_api"]

        class RepositoryNotFoundError(OSError):
            pass

        def _info(**kw: Any) -> Any:
            if kw["repo_id"] == "me/missing":
                raise RepositoryNotFoundError("404")
            if kw["repo_id"] == "me/broken":
                raise RuntimeError("500")
            return types.SimpleNamespace(private=True, sha="b" * 40)

        monkeypatch.setattr(api, "repo_info", _info)
        head = await client.repo_head("me/ds", repo_type="dataset")
        assert head is not None
        assert (head.private, head.commit) == (True, "b" * 40)
        assert await client.repo_head("me/missing", repo_type="dataset") is None
        with pytest.raises(RuntimeError):
            await client.repo_head("me/broken", repo_type="dataset")

    async def test_upload_files_refuses_an_empty_commit(self, fake_hf: dict[str, Any]) -> None:
        del fake_hf
        with pytest.raises(ValueError, match="at least one file"):
            await HFHubClient().upload_files({}, "me/out")

    async def test_create_repo_extras_forwarded(self, fake_hf: dict[str, Any]) -> None:
        client = HFHubClient()
        await client.create_repo("me/space", repo_type="space", extras={"space_sdk": "gradio"})
        kwargs = fake_hf["last_api"].calls[0][1]
        assert kwargs["space_sdk"] == "gradio"

    async def test_delete_repo(self, fake_hf: dict[str, Any]) -> None:
        client = HFHubClient()
        await client.delete_repo("me/old-thing", repo_type="dataset")
        assert fake_hf["last_api"].calls == [
            ("delete_repo", {"repo_id": "me/old-thing", "repo_type": "dataset"})
        ]

    async def test_list_repo_files(self, fake_hf: dict[str, Any]) -> None:
        client = HFHubClient()
        files = await client.list_repo_files("me/llama", revision="v1")
        assert files == ("config.json", "model.safetensors", "tokenizer.json")
        kwargs = fake_hf["last_api"].calls[0][1]
        assert kwargs["revision"] == "v1"


# ---------------------------------------------------------------------------
# Single-file ops
# ---------------------------------------------------------------------------


class TestSingleFile:
    async def test_download_file_defaults(self, fake_hf: dict[str, Any]) -> None:
        client = HFHubClient(token="hf_xyz")
        path = await client.download_file("me/llama", "config.json")
        assert isinstance(path, Path)
        assert str(path).endswith("config.json")
        kwargs = fake_hf["download_file_calls"][0]
        assert kwargs["repo_id"] == "me/llama"
        assert kwargs["filename"] == "config.json"
        assert kwargs["repo_type"] == "model"
        assert kwargs["token"] == "hf_xyz"

    async def test_download_file_with_local_dir_and_revision(self, fake_hf: dict[str, Any]) -> None:
        client = HFHubClient()
        await client.download_file(
            "me/llama",
            "model.safetensors",
            local_dir="./weights",
            revision="abc123",
            extras={"force_download": True},
        )
        kwargs = fake_hf["download_file_calls"][0]
        assert kwargs["local_dir"] == "./weights"
        assert kwargs["revision"] == "abc123"
        assert kwargs["force_download"] is True

    async def test_upload_file(self, fake_hf: dict[str, Any]) -> None:
        client = HFHubClient()
        commit = await client.upload_file(
            "./local/model.safetensors",
            "model.safetensors",
            "me/llama",
            commit_message="initial upload",
        )
        assert commit.endswith("/commit/abc")
        kwargs = fake_hf["last_api"].calls[0][1]
        assert kwargs["path_or_fileobj"] == "./local/model.safetensors"
        assert kwargs["path_in_repo"] == "model.safetensors"
        assert kwargs["repo_id"] == "me/llama"
        assert kwargs["commit_message"] == "initial upload"

    async def test_upload_file_extras_forwarded(self, fake_hf: dict[str, Any]) -> None:
        client = HFHubClient()
        await client.upload_file(
            "./x",
            "x",
            "me/r",
            extras={"create_pr": True},
        )
        kwargs = fake_hf["last_api"].calls[0][1]
        assert kwargs["create_pr"] is True


# ---------------------------------------------------------------------------
# Snapshot ops
# ---------------------------------------------------------------------------


class TestSnapshot:
    async def test_download_snapshot(self, fake_hf: dict[str, Any]) -> None:
        client = HFHubClient(token="hf_x")
        path = await client.download_snapshot(
            "me/llama",
            local_dir="./snap",
            revision="main",
            allow_patterns=("*.safetensors", "*.json"),
            ignore_patterns=("*.bin",),
        )
        assert path == Path("./snap")
        kwargs = fake_hf["snapshot_calls"][0]
        assert kwargs["repo_id"] == "me/llama"
        assert kwargs["local_dir"] == "./snap"
        assert kwargs["revision"] == "main"
        assert kwargs["allow_patterns"] == ["*.safetensors", "*.json"]
        assert kwargs["ignore_patterns"] == ["*.bin"]
        assert kwargs["token"] == "hf_x"

    async def test_upload_folder(self, fake_hf: dict[str, Any]) -> None:
        client = HFHubClient()
        commit = await client.upload_folder(
            "./checkpoints/llama",
            "me/llama",
            commit_message="snapshot 42",
            allow_patterns=("*.safetensors",),
        )
        assert commit.endswith("/commit/def")
        kwargs = fake_hf["last_api"].calls[0][1]
        assert kwargs["folder_path"] == "./checkpoints/llama"
        assert kwargs["commit_message"] == "snapshot 42"
        assert kwargs["allow_patterns"] == ["*.safetensors"]


# ---------------------------------------------------------------------------
# Convenience push/pull
# ---------------------------------------------------------------------------


class TestPushPull:
    async def test_push_model_creates_then_uploads(self, fake_hf: dict[str, Any]) -> None:
        client = HFHubClient()
        commit = await client.push_model(
            "./checkpoints/llama",
            "me/llama-sft",
            commit_message="first run",
            private=True,
        )
        assert "/commit/def" in commit
        # First call is create_repo, then upload_folder.
        calls = fake_hf["last_api"].calls
        names = [c[0] for c in calls]
        assert names == ["create_repo", "upload_folder"]
        assert calls[0][1]["private"] is True
        assert calls[1][1]["repo_type"] == "model"

    async def test_pull_model_delegates_to_snapshot(self, fake_hf: dict[str, Any]) -> None:
        client = HFHubClient()
        path = await client.pull_model(
            "me/llama", "./weights", revision="r2", allow_patterns=("*.bin",)
        )
        assert path == Path("./weights")
        kwargs = fake_hf["snapshot_calls"][0]
        assert kwargs["repo_type"] == "model"
        assert kwargs["revision"] == "r2"
        assert kwargs["allow_patterns"] == ["*.bin"]

    async def test_push_dataset(self, fake_hf: dict[str, Any]) -> None:
        client = HFHubClient()
        await client.push_dataset("./data", "me/eval-set")
        calls = fake_hf["last_api"].calls
        assert calls[0][1]["repo_type"] == "dataset"
        assert calls[1][1]["repo_type"] == "dataset"

    async def test_pull_dataset(self, fake_hf: dict[str, Any]) -> None:
        client = HFHubClient()
        await client.pull_dataset("me/eval-set", "./data")
        kwargs = fake_hf["snapshot_calls"][0]
        assert kwargs["repo_type"] == "dataset"


# ---------------------------------------------------------------------------
# Credential resolution
# ---------------------------------------------------------------------------

_AMBIENT = "hf_ambientsettingstoken0123456789"


class TestExplicitCredential:
    """An explicit token, or ``False``, is the whole of the call's authority."""

    async def test_an_explicit_token_beats_settings_and_the_environment(
        self, fake_hf: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HF_TOKEN", _AMBIENT)  # what forge settings would resolve
        await HFHubClient(token="hf_delivered").download_snapshot("me/gated")
        assert fake_hf["snapshot_calls"][0]["token"] == "hf_delivered"

    async def test_none_falls_back_to_settings(
        self, fake_hf: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HF_TOKEN", _AMBIENT)
        await HFHubClient().download_snapshot("me/model")
        assert fake_hf["snapshot_calls"][0]["token"] == _AMBIENT

    async def test_false_is_anonymous_whatever_the_machine_holds(
        self, fake_hf: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HF_TOKEN", _AMBIENT)
        client = HFHubClient(token=False)
        await client.download_snapshot("me/model")
        await client.download_file("me/model", "config.json")
        await client.create_repo("me/out")
        # `False` reaches the library, which reads it as "send no token" -- not `None`, which it
        # would read as "use the cached login".
        assert fake_hf["snapshot_calls"][0]["token"] is False
        assert fake_hf["download_file_calls"][0]["token"] is False
        assert fake_hf["HfApi_kwargs"]["token"] is False
