"""The hub push runner through its real ``main`` and the real ``HFHubClient``, with the
``huggingface_hub`` module replaced by a fake Hub: a content store that, like the Hub, does not take
content it already holds again, and a branch head a commit must name. No network.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from strata_forge.pipelines import SPEC_VERSION
from strata_forge.pipelines import hub_push_runner as hp
from strata_forge.pipelines._common import LEGACY_TOKEN_ENV

_TOKEN = "hf_secretwritetoken1234567890"
_CREATED = "a" * 40


class _Addition:
    """``CommitOperationAdd`` as the library builds it: the file is hashed when it is made."""

    def __init__(self, *, path_in_repo: str, path_or_fileobj: str) -> None:
        self.path_in_repo = path_in_repo
        self.path_or_fileobj = path_or_fileobj
        content = Path(path_or_fileobj).read_bytes()
        self.content = content
        self.upload_info = types.SimpleNamespace(sha256=hashlib.sha256(content).digest())


class _Hub:
    """One fake Hub repo, shared by every HfApi the runner builds (it survives a re-run)."""

    def __init__(self) -> None:
        self.store: dict[str, bytes] = {}
        self.sent: list[tuple[str, int]] = []
        self.commits: list[dict[str, Any]] = []
        self.head = _CREATED
        self.private = True
        self.tokens: list[Any] = []
        self.on_stage: Any = None
        self.on_commit: Any = None
        self.info_error: Exception | None = None

    def api(self, **kwargs: Any) -> Any:
        self.tokens.append(kwargs.get("token"))
        return _Api(self)


class _Api:
    def __init__(self, hub: _Hub) -> None:
        self.hub = hub

    def repo_info(self, **_kw: Any) -> Any:
        if self.hub.info_error is not None:
            raise self.hub.info_error
        return types.SimpleNamespace(private=self.hub.private)

    def preupload_lfs_files(self, *, repo_id: str, additions: list[Any], repo_type: str) -> None:
        for addition in additions:
            if self.hub.on_stage is not None:
                self.hub.on_stage(addition)
            oid = addition.upload_info.sha256.hex()
            if oid not in self.hub.store:  # content the Hub holds is not sent again
                self.hub.store[oid] = addition.content
                self.hub.sent.append((addition.path_in_repo, len(addition.content)))

    def create_commit(self, **kwargs: Any) -> Any:
        if self.hub.on_commit is not None:
            self.hub.on_commit(kwargs)
        parent = kwargs.get("parent_commit")
        if parent is not None and parent != self.hub.head:
            msg = "412 Precondition Failed: the branch head moved"
            raise RuntimeError(msg)
        for op in kwargs["operations"]:
            assert op.upload_info.sha256.hex() in self.hub.store
        oid = hashlib.sha1(str(len(self.hub.commits)).encode()).hexdigest()  # noqa: S324
        self.hub.commits.append(kwargs)
        self.hub.head = oid
        return types.SimpleNamespace(oid=oid)


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _Hub:
    fake = _Hub()
    module = types.ModuleType("huggingface_hub")
    module.HfApi = fake.api  # type: ignore[attr-defined]
    module.CommitOperationAdd = _Addition  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    monkeypatch.delenv(LEGACY_TOKEN_ENV, raising=False)
    return fake


def _secrets(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, token: str | None = _TOKEN) -> None:
    secrets = tmp_path / ".secrets.json"
    secrets.write_text(json.dumps({"HF_TOKEN": token} if token else {}))
    secrets.chmod(0o600)
    monkeypatch.setenv("FORGE_SECRETS_FILE", str(secrets))


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    root = tmp_path / "models" / "triage-router"
    (root / "tokenizer").mkdir(parents=True)
    (root / "config.json").write_text('{"model_type": "qwen3"}')
    (root / "model-00001-of-00002.safetensors").write_bytes(b"\x01" * 300)
    (root / "model-00002-of-00002.safetensors").write_bytes(b"\x02" * 200)
    (root / "tokenizer" / "tokenizer.json").write_text("{}")
    return root


def _manifest(root: Path, *paths: str) -> list[dict[str, Any]]:
    names = paths or (
        "config.json",
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
        "tokenizer/tokenizer.json",
    )
    out: list[dict[str, Any]] = []
    for name in names:
        info = (root / name).stat()
        out.append({"path": name, "size": info.st_size, "mtime_ns": info.st_mtime_ns})
    return out


def _spec(root: Path, **kw: Any) -> dict[str, Any]:
    return {
        "engine_version": SPEC_VERSION,
        "folder": str(root),
        "repo_id": "atlas-ai/triage-router",
        "repo_type": "model",
        "expected": _manifest(root),
        "commit_message": "Import triage-router",
        "parent_commit": _CREATED,
        "progress_path": str(root.parent.parent / "progress.jsonl"),
    } | kw


def _launch(
    monkeypatch: pytest.MonkeyPatch, spec: dict[str, Any], *, token: str | None = _TOKEN
) -> Path:
    """Set the spec and write the secrets file a job finds (the runner deletes it on start)."""
    monkeypatch.setenv("STRATA_RUN_CONFIG", json.dumps(spec))
    progress = Path(spec["progress_path"])
    _secrets(monkeypatch, progress.parent, token)
    progress.unlink(missing_ok=True)
    return progress


def _real(path: Path) -> str:
    return os.path.realpath(path)


def _events(progress: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in progress.read_text().splitlines() if line]


def _error(progress: Path) -> str:
    return next(e for e in _events(progress) if e["kind"] == "error")["message"]


async def test_the_folder_is_pushed_in_one_commit_and_the_commit_is_reported(
    monkeypatch: pytest.MonkeyPatch, hub: _Hub, folder: Path, tmp_path: Path
) -> None:
    (folder / "notes.txt").write_text("not checked, never pushed")
    progress = _launch(monkeypatch, _spec(folder))
    assert await hp.main() == 0
    assert hub.tokens == [_TOKEN]
    (commit,) = hub.commits
    assert [op.path_in_repo for op in commit["operations"]] == [
        "config.json",
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
        "tokenizer/tokenizer.json",
    ]
    assert commit["parent_commit"] == _CREATED
    assert commit["commit_message"] == "Import triage-router"
    assert commit["repo_type"] == "model"
    # Each file is staged from the real path it resolves to.
    assert commit["operations"][0].path_or_fileobj == _real(folder / "config.json")
    events = _events(progress)
    end = events[-1]
    assert end["kind"] == "end"
    assert end["message"] == f"atlas-ai/triage-router@{hub.head}"
    total = 23 + 300 + 200 + 2
    assert end["metrics"]["bytes_pushed"] == end["metrics"]["bytes_total"] == total
    steps = [e for e in events if e["kind"] == "step"]
    assert [(e["metrics"]["file_index"], e["metrics"]["file_state"]) for e in steps] == [
        (0, hp.FILE_PUSHING),
        (0, hp.FILE_PUSHED),
        (1, hp.FILE_PUSHING),
        (1, hp.FILE_PUSHED),
        (2, hp.FILE_PUSHING),
        (2, hp.FILE_PUSHED),
        (3, hp.FILE_PUSHING),
        (3, hp.FILE_PUSHED),
    ]
    assert [e["metrics"]["bytes_pushed"] for e in steps if e["metrics"]["file_state"] == 2] == [
        23,
        323,
        523,
        525,
    ]
    assert all(e["total_steps"] == 4 for e in steps)
    receipt = json.loads((tmp_path / "receipt.json").read_text())
    assert receipt["schema"] == hp.PUSH_RECEIPT_SCHEMA
    assert receipt["commit_sha"] == hub.head
    assert receipt["files"][1] == {
        "path": "model-00001-of-00002.safetensors",
        "size": 300,
        "sha256": hashlib.sha256(b"\x01" * 300).hexdigest(),
    }
    assert receipt["stop_requested"] is False
    assert _TOKEN not in progress.read_text()
    assert _TOKEN not in (tmp_path / "receipt.json").read_text()


async def test_a_folder_that_drifted_since_the_check_is_refused_before_any_upload(
    monkeypatch: pytest.MonkeyPatch, hub: _Hub, folder: Path
) -> None:
    spec = _spec(folder)
    (folder / "model-00002-of-00002.safetensors").write_bytes(b"\x02" * 201)
    progress = _launch(monkeypatch, spec)
    assert await hp.main() == 1
    assert "folder changed since it was checked" in _error(progress)
    assert "model-00002-of-00002.safetensors" in _error(progress)
    assert hub.sent == []
    assert hub.commits == []


async def test_a_changed_mtime_or_a_missing_file_is_drift(
    monkeypatch: pytest.MonkeyPatch, hub: _Hub, folder: Path
) -> None:
    spec = _spec(folder)
    info = (folder / "config.json").stat()
    os.utime(folder / "config.json", ns=(info.st_atime_ns, info.st_mtime_ns + 1))
    (folder / "tokenizer" / "tokenizer.json").unlink()
    progress = _launch(monkeypatch, spec)
    assert await hp.main() == 1
    assert "2 file(s)" in _error(progress)
    assert hub.commits == []


async def test_a_symlink_that_leaves_the_folder_is_refused(
    monkeypatch: pytest.MonkeyPatch, hub: _Hub, folder: Path, tmp_path: Path
) -> None:
    outside = tmp_path / "id_ed25519"
    outside.write_text("private key")
    (folder / "extra.safetensors").symlink_to(outside)
    spec = _spec(folder, expected=_manifest(folder, "config.json", "extra.safetensors"))
    progress = _launch(monkeypatch, spec)
    assert await hp.main() == 1
    assert "outside the folder" in _error(progress)
    assert hub.sent == []
    assert hub.commits == []


async def test_a_symlink_inside_the_folder_is_pushed_as_its_target(
    monkeypatch: pytest.MonkeyPatch, hub: _Hub, folder: Path
) -> None:
    (folder / "alias.safetensors").symlink_to(folder / "model-00002-of-00002.safetensors")
    spec = _spec(folder, expected=_manifest(folder, "config.json", "alias.safetensors"))
    _launch(monkeypatch, spec)
    assert await hp.main() == 0
    (commit,) = hub.commits
    assert commit["operations"][1].path_or_fileobj == _real(
        folder / "model-00002-of-00002.safetensors"
    )


@pytest.mark.parametrize("repo_type", ["model", "dataset"])
@pytest.mark.parametrize("name", ["pytorch_model.bin", "training_args.BIN", "optimizer.pt"])
async def test_pickle_capable_files_are_never_pushed(
    monkeypatch: pytest.MonkeyPatch, hub: _Hub, folder: Path, repo_type: str, name: str
) -> None:
    (folder / name).write_bytes(b"pickle")
    spec = _spec(folder, repo_type=repo_type)
    spec["expected"] = [*spec["expected"], *_manifest(folder, name)]
    progress = _launch(monkeypatch, spec)
    assert await hp.main() == 1
    assert "convert the weights to safetensors" in _error(progress)
    assert name in _error(progress)
    assert hub.sent == []
    assert hub.commits == []


async def test_a_model_push_needs_safetensors_weights(
    monkeypatch: pytest.MonkeyPatch, hub: _Hub, folder: Path
) -> None:
    progress = _launch(monkeypatch, _spec(folder, expected=_manifest(folder, "config.json")))
    assert await hp.main() == 1
    assert "lists none" in _error(progress)


async def test_a_dataset_push_needs_no_safetensors(
    monkeypatch: pytest.MonkeyPatch, hub: _Hub, folder: Path
) -> None:
    spec = _spec(folder, repo_type="dataset", expected=_manifest(folder, "config.json"))
    _launch(monkeypatch, spec)
    assert await hp.main() == 0
    assert hub.commits[0]["repo_type"] == "dataset"


async def test_a_public_destination_is_refused_unless_the_spec_chose_public(
    monkeypatch: pytest.MonkeyPatch, hub: _Hub, folder: Path
) -> None:
    hub.private = False
    progress = _launch(monkeypatch, _spec(folder))
    assert await hp.main() == 1
    assert "is public" in _error(progress)
    assert hub.sent == []
    _launch(monkeypatch, _spec(folder, private=False))
    assert await hp.main() == 0


async def test_a_destination_made_public_during_the_push_is_refused_at_the_commit(
    monkeypatch: pytest.MonkeyPatch, hub: _Hub, folder: Path
) -> None:
    def _publish(addition: Any) -> None:
        if addition.path_in_repo == "tokenizer/tokenizer.json":
            hub.private = False

    hub.on_stage = _publish
    progress = _launch(monkeypatch, _spec(folder))
    assert await hp.main() == 1
    assert "nothing was committed" in _error(progress)
    assert hub.commits == []


async def test_a_file_changed_during_its_upload_is_refused(
    monkeypatch: pytest.MonkeyPatch, hub: _Hub, folder: Path
) -> None:
    def _rewrite(addition: Any) -> None:
        if addition.path_in_repo == "config.json":
            (folder / "config.json").write_text('{"model_type": "other!"}')

    hub.on_stage = _rewrite
    progress = _launch(monkeypatch, _spec(folder))
    assert await hp.main() == 1
    assert "changed while it was being pushed" in _error(progress)
    assert hub.commits == []


async def test_a_failed_push_commits_nothing_and_a_rerun_resumes(
    monkeypatch: pytest.MonkeyPatch, hub: _Hub, folder: Path, tmp_path: Path
) -> None:
    spec = _spec(folder)

    def _drop(addition: Any) -> None:
        if addition.path_in_repo == "model-00002-of-00002.safetensors":
            msg = f"connection reset while sending with Bearer {_TOKEN}"
            raise ConnectionError(msg)

    hub.on_stage = _drop
    progress = _launch(monkeypatch, spec)
    assert await hp.main() == 1
    message = _error(progress)
    assert message.startswith("stopped at 323 of 525 bytes, nothing was committed")
    assert _TOKEN not in progress.read_text()
    error = next(e for e in _events(progress) if e["kind"] == "error")
    assert error["metrics"] == {"bytes_pushed": 323.0, "bytes_total": 525.0}
    assert hub.commits == []
    assert hub.head == _CREATED
    assert sorted(path for path, _ in hub.sent) == [
        "config.json",
        "model-00001-of-00002.safetensors",
    ]

    # Attempt 2: the same spec. What the Hub already holds is not sent again.
    hub.on_stage = None
    _launch(monkeypatch, spec)
    assert await hp.main() == 0
    assert len(hub.commits) == 1
    assert sorted(path for path, _ in hub.sent) == [
        "config.json",
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
        "tokenizer/tokenizer.json",
    ]
    assert sum(size for _, size in hub.sent) == 525


async def test_a_stop_before_the_commit_commits_nothing(
    monkeypatch: pytest.MonkeyPatch, hub: _Hub, folder: Path
) -> None:
    loop = asyncio.get_running_loop()
    progress = _launch(monkeypatch, _spec(folder))
    task = asyncio.ensure_future(hp.main())

    def _stop(addition: Any) -> None:
        if addition.path_in_repo == "model-00002-of-00002.safetensors":
            # What runner_main's SIGTERM handler does: cancel the run's task.
            loop.call_soon_threadsafe(task.cancel)

    hub.on_stage = _stop
    assert await task == 1
    assert _error(progress) == "run cancelled"
    assert hub.commits == []
    assert not any(e["kind"] == "end" for e in _events(progress))


async def test_a_stop_during_the_commit_reports_the_commit_it_made(
    monkeypatch: pytest.MonkeyPatch, hub: _Hub, folder: Path, tmp_path: Path
) -> None:
    loop = asyncio.get_running_loop()
    progress = _launch(monkeypatch, _spec(folder))
    task = asyncio.ensure_future(hp.main())

    def _stop(_kwargs: dict[str, Any]) -> None:
        loop.call_soon_threadsafe(task.cancel)

    hub.on_commit = _stop
    assert await task == 0
    assert len(hub.commits) == 1
    end = _events(progress)[-1]
    assert end["kind"] == "end"
    assert end["message"] == f"atlas-ai/triage-router@{hub.head}"
    receipt = json.loads((tmp_path / "receipt.json").read_text())
    assert receipt["stop_requested"] is True


async def test_a_moved_head_refuses_the_commit(
    monkeypatch: pytest.MonkeyPatch, hub: _Hub, folder: Path
) -> None:
    hub.head = "b" * 40
    progress = _launch(monkeypatch, _spec(folder))
    assert await hp.main() == 1
    assert "commit was not confirmed" in _error(progress)
    assert "head moved" in _error(progress)
    assert hub.commits == []


async def test_without_a_parent_the_commit_lands_on_the_current_head(
    monkeypatch: pytest.MonkeyPatch, hub: _Hub, folder: Path
) -> None:
    hub.head = "b" * 40
    spec = _spec(folder)
    del spec["parent_commit"]
    _launch(monkeypatch, spec)
    assert await hp.main() == 0
    assert "parent_commit" not in hub.commits[0]


async def test_a_push_needs_the_write_token(
    monkeypatch: pytest.MonkeyPatch, hub: _Hub, folder: Path, tmp_path: Path
) -> None:
    progress = _launch(monkeypatch, _spec(folder), token=None)
    assert await hp.main() == 1
    assert "write token" in _error(progress)
    assert hub.tokens == []


async def test_an_unreadable_destination_is_named_and_scrubbed(
    monkeypatch: pytest.MonkeyPatch, hub: _Hub, folder: Path
) -> None:
    hub.info_error = RuntimeError(f"404 Repository Not Found (token {_TOKEN})")
    progress = _launch(monkeypatch, _spec(folder))
    assert await hp.main() == 1
    assert "could not be read" in _error(progress)
    assert _TOKEN not in progress.read_text()


async def test_a_missing_folder_is_named(
    monkeypatch: pytest.MonkeyPatch, hub: _Hub, folder: Path
) -> None:
    spec = _spec(folder, folder=str(folder.parent / "absent"))
    progress = _launch(monkeypatch, spec)
    assert await hp.main() == 1
    assert "there is no folder at" in _error(progress)


@pytest.mark.parametrize(
    ("path", "problem"),
    [
        ("../secrets.safetensors", "'..'"),
        ("/etc/passwd", "absolute"),
        ("a//b", "empty"),
        ("./a", "'.'"),
        ("a\\b", "backslash"),
        ("a\nb", "control"),
        (".git/config", ".git"),
        ("sub/.GIT/hooks", ".git"),
    ],
)
def test_unsafe_relative_paths_are_refused(path: str, problem: str) -> None:
    found = hp.path_problem(path)
    assert found is not None
    assert problem in found


def test_safe_relative_paths_pass() -> None:
    for path in ("config.json", "tokenizer/tokenizer.json", "a/b/c.safetensors", ".gitattributes"):
        assert hp.path_problem(path) is None


@pytest.mark.parametrize(
    ("change", "fragment"),
    [
        ({"folder": "models/relative"}, "absolute path"),
        ({"repo_id": "no-owner"}, "owner/name"),
        ({"repo_id": "../x"}, "invalid destination repo id"),
        ({"repo_type": "space"}, "repo_type"),
        ({"parent_commit": "abc123"}, "parent_commit"),
        ({"commit_message": "two\nlines"}, "one line"),
        ({"commit_message": "x" * 201}, "commit_message"),
        ({"expected": []}, "expected"),
        ({"surprise": 1}, "surprise"),
    ],
)
async def test_a_malformed_spec_is_refused_before_anything_runs(
    monkeypatch: pytest.MonkeyPatch,
    hub: _Hub,
    folder: Path,
    change: dict[str, Any],
    fragment: str,
) -> None:
    progress = _launch(monkeypatch, _spec(folder) | change)
    assert await hp.main() == 1
    assert fragment in _error(progress)
    assert hub.tokens == []
    assert hub.commits == []


async def test_too_many_files_or_a_repeated_path_is_refused(
    monkeypatch: pytest.MonkeyPatch, hub: _Hub, folder: Path
) -> None:
    one = _manifest(folder, "config.json")[0]
    many = [one | {"path": f"f{i}.json"} for i in range(hp.MAX_FILES + 1)]
    progress = _launch(monkeypatch, _spec(folder, expected=many))
    assert await hp.main() == 1
    assert "expected" in _error(progress)
    progress = _launch(monkeypatch, _spec(folder, expected=[one, one]))
    assert await hp.main() == 1
    assert "more than once" in _error(progress)
