"""The hub push runner through its real ``main`` and the real ``HFHubClient``, against a fake
``huggingface_hub`` that models the library's push (upload modes, ``.gitignore``, dedupe, the no-op
commit, paths info; see ``tests/unit/storage/fake_hub.py``). No network.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import struct
import sys
import types
import zipfile
from pathlib import Path
from typing import Any

import pytest

from strata_forge.pipelines import SPEC_VERSION
from strata_forge.pipelines import hub_push_runner as hp
from strata_forge.pipelines._common import LEGACY_TOKEN_ENV
from tests.unit.storage import fake_hub

_TOKEN = "hf_secretwritetoken1234567890"
_CREATED = fake_hub.CREATED


class _Killed(BaseException):
    """Stands in for the process being killed: no ``except Exception`` catches it."""


def _safetensors(fill: bytes, n: int) -> bytes:
    header = json.dumps(
        {"w": {"dtype": "U8", "shape": [n], "data_offsets": [0, n]}}, separators=(",", ":")
    ).encode()
    return struct.pack("<Q", len(header)) + header + fill * n


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch) -> fake_hub.Hub:
    fake = fake_hub.Hub()
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake.module())
    monkeypatch.delenv(LEGACY_TOKEN_ENV, raising=False)
    return fake


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    root = tmp_path / "models" / "triage-router"
    (root / "tokenizer").mkdir(parents=True)
    (root / "config.json").write_text('{"model_type": "qwen3"}')
    (root / "model-00001-of-00002.safetensors").write_bytes(_safetensors(b"\x01", 300))
    (root / "model-00002-of-00002.safetensors").write_bytes(_safetensors(b"\x02", 200))
    (root / "tokenizer" / "tokenizer.json").write_text("{}")
    return root


_FILES = (
    "config.json",
    "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors",
    "tokenizer/tokenizer.json",
)


def _manifest(root: Path, *paths: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for name in paths or _FILES:
        info = (root / name).stat()
        out.append({"path": name, "size": info.st_size, "mtime_ns": info.st_mtime_ns})
    return out


def _total(root: Path) -> int:
    return sum((root / name).stat().st_size for name in _FILES)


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


def _secrets(monkeypatch: pytest.MonkeyPatch, where: Path, token: str | None) -> None:
    secrets = where / ".secrets.json"
    secrets.write_text(json.dumps({"HF_TOKEN": token} if token else {}))
    secrets.chmod(0o600)
    monkeypatch.setenv("FORGE_SECRETS_FILE", str(secrets))


def _launch(
    monkeypatch: pytest.MonkeyPatch, spec: dict[str, Any], *, token: str | None = _TOKEN
) -> Path:
    """Set the spec and write the secrets file a job finds (the runner deletes it on start)."""
    monkeypatch.setenv("STRATA_RUN_CONFIG", json.dumps(spec))
    progress = Path(spec["progress_path"])
    progress.unlink(missing_ok=True)
    _secrets(monkeypatch, progress.parent, token)
    return progress


def _real(path: str) -> str:
    return os.path.realpath(path)


def _events(progress: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in progress.read_text().splitlines() if line]


def _error(progress: Path) -> str:
    return next(e for e in _events(progress) if e["kind"] == "error")["message"]


def _receipt(tmp_path: Path) -> dict[str, Any]:
    return json.loads((tmp_path / "receipt.json").read_text())


def _touch(path: Path) -> None:
    info = path.stat()
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000))


# ------------------------------ the push ------------------------------


async def test_the_folder_is_pushed_in_one_commit_and_the_commit_is_reported(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path, tmp_path: Path
) -> None:
    (folder / "notes.txt").write_text("not checked, never pushed")
    progress = _launch(monkeypatch, _spec(folder))
    assert await hp.main() == 0
    assert hub.tokens == [_TOKEN]
    (commit,) = hub.commits
    assert set(hub.trees[commit]) == {".gitattributes", *_FILES}
    for name in _FILES:
        assert hub.committed(name) == (folder / name).read_bytes()
    # The shards went to LFS, the small files inline.
    assert sorted(path for path, _ in hub.sent) == [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ]
    events = _events(progress)
    end = events[-1]
    assert end["kind"] == "end"
    assert end["message"] == f"atlas-ai/triage-router@{commit}"
    assert end["metrics"]["committed"] == 1.0
    total = _total(folder)
    assert end["metrics"]["bytes_pushed"] == end["metrics"]["bytes_total"] == total
    steps = [e for e in events if e["kind"] == "step"]
    assert [(e["metrics"]["file_index"], e["metrics"]["file_state"]) for e in steps] == [
        (i, state) for i in range(4) for state in (hp.FILE_PUSHING, hp.FILE_PUSHED)
    ]
    assert steps[-1]["metrics"]["bytes_pushed"] == total
    assert any(e["metrics"].get("commit_requested") == 1.0 for e in events if e["kind"] == "phase")
    receipt = _receipt(tmp_path)
    assert receipt["schema"] == hp.PUSH_RECEIPT_SCHEMA
    assert receipt["outcome"] == "committed"
    assert receipt["committed"] is True
    assert receipt["commit_sha"] == receipt["present_at"] == commit
    shard = (folder / "model-00001-of-00002.safetensors").read_bytes()
    assert receipt["files"][1] == {
        "path": "model-00001-of-00002.safetensors",
        "size": len(shard),
        "sha256": hashlib.sha256(shard).hexdigest(),
    }
    assert receipt["stop_requested"] is False
    assert _TOKEN not in progress.read_text()
    assert _TOKEN not in (tmp_path / "receipt.json").read_text()


async def test_a_symlink_inside_the_folder_is_pushed_as_its_target(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path
) -> None:
    (folder / "alias.safetensors").symlink_to(folder / "model-00002-of-00002.safetensors")
    spec = _spec(folder, expected=_manifest(folder, "config.json", "alias.safetensors"))
    _launch(monkeypatch, spec)
    assert await hp.main() == 0
    assert (
        hub.committed("alias.safetensors")
        == (folder / "model-00002-of-00002.safetensors").read_bytes()
    )


async def test_a_dataset_push_needs_no_safetensors(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path
) -> None:
    spec = _spec(folder, repo_type="dataset", expected=_manifest(folder, "config.json"))
    _launch(monkeypatch, spec)
    assert await hp.main() == 0


async def test_without_a_parent_the_commit_lands_on_the_current_head(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path, tmp_path: Path
) -> None:
    hub.trees["b" * 40] = dict(hub.trees[_CREATED])
    hub.head = "b" * 40
    spec = _spec(folder)
    del spec["parent_commit"]
    _launch(monkeypatch, spec)
    assert await hp.main() == 0
    assert _receipt(tmp_path)["committed"] is True


# ------------------------------ the folder ------------------------------


async def test_a_folder_that_drifted_since_the_check_is_refused_before_any_upload(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path
) -> None:
    spec = _spec(folder)
    (folder / "tokenizer" / "tokenizer.json").write_text("{ }")
    progress = _launch(monkeypatch, spec)
    assert await hp.main() == 1
    assert "folder changed since it was checked" in _error(progress)
    assert "tokenizer/tokenizer.json" in _error(progress)
    assert hub.sent == []
    assert hub.commits == []


async def test_a_changed_mtime_or_a_missing_file_is_drift(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path
) -> None:
    spec = _spec(folder)
    _touch(folder / "config.json")
    (folder / "tokenizer" / "tokenizer.json").unlink()
    progress = _launch(monkeypatch, spec)
    assert await hp.main() == 1
    assert "2 file(s)" in _error(progress)
    assert hub.commits == []


async def test_a_symlink_that_leaves_the_folder_is_refused(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path, tmp_path: Path
) -> None:
    outside = tmp_path / "elsewhere.safetensors"
    outside.write_bytes(_safetensors(b"\x03", 10))
    (folder / "extra.safetensors").symlink_to(outside)
    spec = _spec(folder, expected=_manifest(folder, "config.json", "extra.safetensors"))
    progress = _launch(monkeypatch, spec)
    assert await hp.main() == 1
    assert "extra.safetensors" in _error(progress)
    assert hub.sent == []
    assert hub.commits == []


async def test_a_hard_link_is_refused(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path, tmp_path: Path
) -> None:
    outside = tmp_path / "elsewhere.safetensors"
    outside.write_bytes(_safetensors(b"\x03", 10))
    (folder / "linked.safetensors").hardlink_to(outside)
    spec = _spec(folder, expected=_manifest(folder, "config.json", "linked.safetensors"))
    progress = _launch(monkeypatch, spec)
    assert await hp.main() == 1
    assert "linked.safetensors" in _error(progress)
    assert hub.commits == []


async def test_a_directory_in_place_of_a_file_is_refused(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path
) -> None:
    special = folder / "special.json"
    special.mkdir()
    info = special.stat()
    spec = _spec(folder)
    spec["expected"] = [
        *spec["expected"],
        {"path": "special.json", "size": info.st_size, "mtime_ns": info.st_mtime_ns},
    ]
    progress = _launch(monkeypatch, spec)
    assert await hp.main() == 1
    assert "not a single regular file" in _error(progress)
    assert "special.json" in _error(progress)
    assert hub.sent == []


def test_a_fifo_or_a_directory_is_not_a_file_to_push(folder: Path) -> None:
    # Checked on the locator itself: hashing a FIFO would block on open, so a missing check
    # must fail here rather than hang a run. A directory has more than one link as well, so
    # the regular-file test is what refuses a FIFO, which has one.
    os.mkfifo(folder / "pipe.json")
    (folder / "dir.json").mkdir()
    root = os.path.realpath(folder)
    for name in ("pipe.json", "dir.json"):
        info = (folder / name).stat()
        expected = hp.ExpectedFile(path=name, size=info.st_size, mtime_ns=info.st_mtime_ns)
        assert hp._locate(root, expected) is None  # pyright: ignore[reportPrivateUsage]


async def test_the_root_is_never_a_push_folder(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path
) -> None:
    progress = _launch(monkeypatch, _spec(folder, folder="/"))
    assert await hp.main() == 1
    assert "file system root" in _error(progress)


async def test_home_or_an_ancestor_of_it_is_never_a_push_folder(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path, tmp_path: Path
) -> None:
    home = tmp_path / "models" / "home"
    home.mkdir()
    monkeypatch.setattr("pathlib.Path.home", lambda: home)
    for candidate in (tmp_path / "models", home):
        progress = _launch(monkeypatch, _spec(folder, folder=str(candidate)))
        assert await hp.main() == 1
        assert "or one of its ancestors" in _error(progress)


async def test_an_unknown_home_still_refuses_the_root_and_system_folders(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path
) -> None:
    def _no_home() -> Path:
        msg = "Could not determine home directory."
        raise RuntimeError(msg)

    monkeypatch.setattr("pathlib.Path.home", _no_home)
    _launch(monkeypatch, _spec(folder))
    assert await hp.main() == 0
    progress = _launch(monkeypatch, _spec(folder, folder="/"))
    assert await hp.main() == 1
    assert "file system root" in _error(progress)
    assert hp.folder_problem(_real("/usr"), None) is not None


def test_system_directories_are_never_push_folders() -> None:
    home = "/home/runner"
    assert hp.folder_problem("/", home) is not None
    assert hp.folder_problem("/home", home) is not None
    assert hp.folder_problem(os.path.realpath("/usr"), home) is not None
    assert hp.folder_problem(os.path.realpath("/etc") + "/ssl", home) is not None
    assert hp.folder_problem("/home/runner/models/triage-router", home) is None


# ------------------------------ what may be pushed ------------------------------


@pytest.mark.parametrize("repo_type", ["model", "dataset"])
@pytest.mark.parametrize("name", ["pytorch_model.bin", "training_args.BIN", "optimizer.pt"])
async def test_pickle_capable_names_are_never_pushed(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path, repo_type: str, name: str
) -> None:
    (folder / name).write_bytes(b"weights")
    spec = _spec(folder, repo_type=repo_type)
    spec["expected"] = [*spec["expected"], *_manifest(folder, name)]
    progress = _launch(monkeypatch, spec)
    assert await hp.main() == 1
    assert "convert the weights to safetensors" in _error(progress)
    assert name in _error(progress)
    assert hub.sent == []
    assert hub.commits == []


@pytest.mark.parametrize("name", ["model.gguf", "model.onnx", "flax_model.msgpack"])
async def test_a_model_push_carries_no_other_weight_format(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path, name: str
) -> None:
    (folder / name).write_bytes(b"weights")
    spec = _spec(folder)
    spec["expected"] = [*spec["expected"], *_manifest(folder, name)]
    progress = _launch(monkeypatch, spec)
    assert await hp.main() == 1
    assert name in _error(progress)


async def test_a_model_push_needs_safetensors_weights(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path
) -> None:
    progress = _launch(monkeypatch, _spec(folder, expected=_manifest(folder, "config.json")))
    assert await hp.main() == 1
    assert "lists none" in _error(progress)


@pytest.mark.parametrize("repo_type", ["model", "dataset"])
async def test_a_pickle_under_another_name_is_refused_by_content(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path, repo_type: str
) -> None:
    (folder / "extra.json").write_bytes(b"\x80\x04\x95payload")
    spec = _spec(folder, repo_type=repo_type)
    spec["expected"] = [*spec["expected"], *_manifest(folder, "extra.json")]
    progress = _launch(monkeypatch, spec)
    assert await hp.main() == 1
    assert "extra.json: it is a pickle" in _error(progress)
    assert hub.sent == []


@pytest.mark.parametrize("repo_type", ["model", "dataset"])
async def test_a_zip_holding_a_pickle_is_refused(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path, repo_type: str
) -> None:
    with zipfile.ZipFile(folder / "archive.data", "w") as archive:
        archive.writestr("archive/data.pkl", b"\x80\x02")
    spec = _spec(folder, repo_type=repo_type)
    spec["expected"] = [*spec["expected"], *_manifest(folder, "archive.data")]
    progress = _launch(monkeypatch, spec)
    assert await hp.main() == 1
    assert "ZIP archive holding a pickle" in _error(progress)


async def test_a_zip_without_a_pickle_may_be_pushed(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path
) -> None:
    with zipfile.ZipFile(folder / "images.zip", "w") as archive:
        archive.writestr("a.txt", b"text")
    spec = _spec(folder, repo_type="dataset")
    spec["expected"] = [*spec["expected"], *_manifest(folder, "images.zip")]
    _launch(monkeypatch, spec)
    assert await hp.main() == 0


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (b"\x01\x02", "header is missing"),
        (struct.pack("<Q", 10**12) + b"{}", "header length is out of bounds"),
        (struct.pack("<Q", 4) + b"nope", "header is not JSON"),
        (struct.pack("<Q", 2) + b"[]", "header is not a JSON object"),
    ],
)
async def test_every_safetensors_header_must_parse(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path, content: bytes, reason: str
) -> None:
    (folder / "broken.safetensors").write_bytes(content)
    spec = _spec(folder)
    spec["expected"] = [*spec["expected"], *_manifest(folder, "broken.safetensors")]
    progress = _launch(monkeypatch, spec)
    assert await hp.main() == 1
    assert f"broken.safetensors: its safetensors {reason}" in _error(progress)
    assert hub.sent == []


async def test_a_safetensors_header_length_may_lead_with_any_byte(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path
) -> None:
    header = b"{" + b" " * (0x80 - 2) + b"}"  # 128 bytes: the length's first byte is 0x80
    (folder / "padded.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)
    spec = _spec(folder, expected=_manifest(folder, "config.json", "padded.safetensors"))
    _launch(monkeypatch, spec)
    assert await hp.main() == 0


# ------------------------------ the Hub ------------------------------


async def test_a_file_the_repo_gitignore_excludes_is_refused_by_name(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path
) -> None:
    hub.gitignore = ["tokenizer/*"]
    progress = _launch(monkeypatch, _spec(folder))
    assert await hp.main() == 1
    assert ".gitignore excludes tokenizer/tokenizer.json" in _error(progress)
    assert "nothing was committed" in _error(progress)
    assert hub.commits == []


async def test_a_commit_that_does_not_hold_the_staged_files_fails_the_run(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path, tmp_path: Path
) -> None:
    def _drop(kwargs: dict[str, Any]) -> None:
        # The Hub library leaving a file out of the commit silently, after it was checked.
        kwargs["operations"][2]._should_ignore = True

    hub.on_commit = _drop
    progress = _launch(monkeypatch, _spec(folder))
    assert await hp.main() == 1
    assert "does not hold 1 pushed file(s)" in _error(progress)
    assert "must not be registered" in _error(progress)
    (commit,) = hub.commits
    receipt = _receipt(tmp_path)
    assert receipt["outcome"] == "committed_unverified"
    assert receipt["commit_sha"] == commit
    assert receipt["parent_commit"] == _CREATED
    assert receipt["differing"] == ["model-00002-of-00002.safetensors"]


async def test_a_commit_that_cannot_be_checked_is_recorded_as_made_and_unverified(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path, tmp_path: Path
) -> None:
    def _down(_revision: str) -> None:
        msg = "503 Service Unavailable"
        raise RuntimeError(msg)

    hub.on_paths_info = _down
    progress = _launch(monkeypatch, _spec(folder))
    assert await hp.main() == 1
    (commit,) = hub.commits
    assert f"the commit {commit} was made but could not be checked" in _error(progress)
    assert "nothing was committed" not in _error(progress)
    receipt = _receipt(tmp_path)
    assert receipt["outcome"] == "committed_unverified"
    assert receipt["commit_sha"] == commit
    assert receipt["differing"] is None


async def test_a_stop_during_the_commit_check_still_reports_the_commit(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path, tmp_path: Path
) -> None:
    loop = asyncio.get_running_loop()
    progress = _launch(monkeypatch, _spec(folder))
    task = asyncio.ensure_future(hp.main())

    def _stop(_revision: str) -> None:
        loop.call_soon_threadsafe(task.cancel)

    hub.on_paths_info = _stop
    assert await task == 0
    (commit,) = hub.commits
    end = _events(progress)[-1]
    assert end["kind"] == "end"
    assert end["message"] == f"atlas-ai/triage-router@{commit}"
    receipt = _receipt(tmp_path)
    assert receipt["outcome"] == "committed"
    assert receipt["commit_sha"] == commit
    assert receipt["stop_requested"] is True


async def test_a_small_file_rewritten_after_the_last_check_commits_the_checked_bytes(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path
) -> None:
    original = (folder / "config.json").read_bytes()

    def _rewrite(_kwargs: dict[str, Any]) -> None:
        # Same size, same mtime: nothing a stat could see.
        path = folder / "config.json"
        info = path.stat()
        path.write_bytes(original.replace(b"qwen3", b"QWEN3"))
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))

    hub.on_commit = _rewrite
    _launch(monkeypatch, _spec(folder))
    assert await hp.main() == 0
    assert hub.committed("config.json") == original


async def test_a_public_destination_is_refused_unless_the_spec_chose_public(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path
) -> None:
    hub.private = False
    progress = _launch(monkeypatch, _spec(folder))
    assert await hp.main() == 1
    assert "is public" in _error(progress)
    assert hub.sent == []
    _launch(monkeypatch, _spec(folder, private=False))
    assert await hp.main() == 0


async def test_a_destination_made_public_during_the_push_is_refused_at_the_commit(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path
) -> None:
    def _publish(addition: Any) -> None:
        if addition.path_in_repo == "tokenizer/tokenizer.json":
            hub.private = False

    hub.on_preupload = _publish
    progress = _launch(monkeypatch, _spec(folder))
    assert await hp.main() == 1
    assert "nothing was committed" in _error(progress)
    assert hub.commits == []


async def test_a_file_changed_during_its_own_upload_is_refused(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path
) -> None:
    def _touch_it(addition: Any) -> None:
        if addition.path_in_repo == "model-00001-of-00002.safetensors":
            _touch(folder / "model-00001-of-00002.safetensors")

    hub.on_preupload = _touch_it
    progress = _launch(monkeypatch, _spec(folder))
    assert await hp.main() == 1
    assert "changed while it was being pushed" in _error(progress)
    assert hub.commits == []


async def test_a_job_that_dies_during_the_commit_check_leaves_the_commit_recorded(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path, tmp_path: Path
) -> None:
    def _die(_revision: str) -> None:
        # The process ending where it stands (a SIGKILL after the grace period): nothing the
        # runner catches, so no handler of its runs.
        raise _Killed

    hub.on_paths_info = _die
    _launch(monkeypatch, _spec(folder))
    with pytest.raises(_Killed):
        await hp.main()
    (commit,) = hub.commits
    receipt = _receipt(tmp_path)
    assert receipt["outcome"] == "committed_unchecked"
    assert receipt["commit_sha"] == commit


async def test_a_rewrite_that_keeps_size_and_mtime_is_caught(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path
) -> None:
    shard = folder / "model-00001-of-00002.safetensors"
    original = shard.read_bytes()

    def _swap(addition: Any) -> None:
        # Rewritten between the hash and the upload, same size, modification time put back: the
        # Hub records the hash the push declared, so only the inode change time can tell.
        if addition.path_in_repo == shard.name:
            info = shard.stat()
            shard.write_bytes(original[:-1] + b"\xff")
            os.utime(shard, ns=(info.st_atime_ns, info.st_mtime_ns))

    hub.on_preupload = _swap
    progress = _launch(monkeypatch, _spec(folder))
    assert await hp.main() == 1
    assert "changed while it was being pushed" in _error(progress)
    assert hub.commits == []


async def test_a_file_changed_after_its_own_upload_is_caught_before_the_commit(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path
) -> None:
    def _touch_earlier(addition: Any) -> None:
        if addition.path_in_repo == "tokenizer/tokenizer.json":
            _touch(folder / "model-00001-of-00002.safetensors")

    hub.on_preupload = _touch_earlier
    progress = _launch(monkeypatch, _spec(folder))
    assert await hp.main() == 1
    assert "the folder changed during the push" in _error(progress)
    assert "model-00001-of-00002.safetensors" in _error(progress)
    assert hub.commits == []


async def test_a_moved_head_without_these_files_refuses_the_commit(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path
) -> None:
    hub.trees["b" * 40] = dict(hub.trees[_CREATED])
    hub.head = "b" * 40
    progress = _launch(monkeypatch, _spec(folder))
    assert await hp.main() == 1
    assert f"the repo's head is {'b' * 40}, not the parent commit" in _error(progress)
    assert "nothing was committed" in _error(progress)
    assert hub.commits == []


async def test_an_unchanged_push_is_already_present_not_a_new_commit(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path, tmp_path: Path
) -> None:
    spec = _spec(folder)
    del spec["parent_commit"]
    _launch(monkeypatch, spec)
    assert await hp.main() == 0
    (first,) = hub.commits
    calls = hub.create_commit_calls
    progress = _launch(monkeypatch, spec)
    assert await hp.main() == 0
    assert hub.commits == [first]
    # Decided before any commit request, not inferred from the Hub's no-op answer.
    assert hub.create_commit_calls == calls
    end = _events(progress)[-1]
    assert end["message"] == f"already present: atlas-ai/triage-router@{first}"
    assert end["metrics"]["committed"] == 0.0
    receipt = _receipt(tmp_path)
    assert receipt["outcome"] == "already_present"
    assert receipt["committed"] is False
    assert receipt["commit_sha"] is None
    assert receipt["present_at"] == first


async def test_a_lost_commit_answer_reads_unknown_and_the_rerun_verifies_it(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path, tmp_path: Path
) -> None:
    spec = _spec(folder)

    def _lost(_oid: str) -> Any:
        msg = "connection reset after the commit request was sent"
        raise ConnectionError(msg)

    hub.after_commit = _lost
    progress = _launch(monkeypatch, spec)
    assert await hp.main() == 1
    assert "outcome is unknown" in _error(progress)
    assert "nothing was committed" not in _error(progress)
    assert _receipt(tmp_path)["outcome"] == "commit_requested"
    (landed,) = hub.commits

    # Attempt 2, same spec and parent: the head moved, and it holds exactly these files.
    hub.after_commit = None
    progress = _launch(monkeypatch, spec)
    assert await hp.main() == 0
    assert hub.commits == [landed]
    assert _events(progress)[-1]["message"] == f"already present: atlas-ai/triage-router@{landed}"
    assert _receipt(tmp_path)["present_at"] == landed


async def test_a_commit_answer_without_an_id_fails_the_run(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path, tmp_path: Path
) -> None:
    def _no_id(_oid: str) -> Any:
        return types.SimpleNamespace(oid=None)

    hub.after_commit = _no_id
    progress = _launch(monkeypatch, _spec(folder))
    assert await hp.main() == 1
    assert "without a commit id" in _error(progress)
    assert _receipt(tmp_path)["outcome"] == "commit_requested"


async def test_a_failed_push_commits_nothing_and_a_rerun_resumes(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path
) -> None:
    spec = _spec(folder)
    first_shard = (folder / "model-00001-of-00002.safetensors").stat().st_size
    done = len('{"model_type": "qwen3"}') + first_shard

    def _drop(addition: Any) -> None:
        if addition.path_in_repo == "model-00002-of-00002.safetensors":
            msg = f"connection reset while sending with Bearer {_TOKEN}"
            raise ConnectionError(msg)

    hub.on_preupload = _drop
    progress = _launch(monkeypatch, spec)
    assert await hp.main() == 1
    total = _total(folder)
    assert _error(progress).startswith(f"stopped at {done} of {total} bytes, nothing was committed")
    assert _TOKEN not in progress.read_text()
    error = next(e for e in _events(progress) if e["kind"] == "error")
    assert error["metrics"] == {"bytes_pushed": float(done), "bytes_total": float(total)}
    assert hub.commits == []
    assert hub.sent == [("model-00001-of-00002.safetensors", first_shard)]

    # Attempt 2: the same spec. What the Hub already holds is not sent again.
    hub.on_preupload = None
    _launch(monkeypatch, spec)
    assert await hp.main() == 0
    assert len(hub.commits) == 1
    assert [path for path, _ in hub.sent] == [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ]


async def test_a_stop_before_the_commit_commits_nothing(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path, tmp_path: Path
) -> None:
    loop = asyncio.get_running_loop()
    progress = _launch(monkeypatch, _spec(folder))
    task = asyncio.ensure_future(hp.main())

    def _stop(addition: Any) -> None:
        if addition.path_in_repo == "model-00002-of-00002.safetensors":
            # What runner_main's SIGTERM handler does: cancel the run's task.
            loop.call_soon_threadsafe(task.cancel)

    hub.on_preupload = _stop
    assert await task == 1
    assert _error(progress) == "run cancelled"
    assert hub.commits == []
    assert not (tmp_path / "receipt.json").exists()
    assert not any(e["kind"] == "end" for e in _events(progress))


async def test_a_stop_during_the_commit_reports_the_commit_it_made(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path, tmp_path: Path
) -> None:
    loop = asyncio.get_running_loop()
    progress = _launch(monkeypatch, _spec(folder))
    task = asyncio.ensure_future(hp.main())

    def _stop(_kwargs: dict[str, Any]) -> None:
        loop.call_soon_threadsafe(task.cancel)

    hub.on_commit = _stop
    assert await task == 0
    (commit,) = hub.commits
    end = _events(progress)[-1]
    assert end["kind"] == "end"
    assert end["message"] == f"atlas-ai/triage-router@{commit}"
    assert _receipt(tmp_path)["stop_requested"] is True


async def test_a_push_needs_the_write_token(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path
) -> None:
    progress = _launch(monkeypatch, _spec(folder), token=None)
    assert await hp.main() == 1
    assert "write token" in _error(progress)
    assert hub.tokens == []


async def test_an_unreadable_destination_is_named_and_scrubbed(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path
) -> None:
    hub.info_error = RuntimeError(f"404 Repository Not Found (token {_TOKEN})")
    progress = _launch(monkeypatch, _spec(folder))
    assert await hp.main() == 1
    assert "could not be read" in _error(progress)
    assert _TOKEN not in progress.read_text()


async def test_a_missing_folder_is_named(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path
) -> None:
    spec = _spec(folder, folder=str(folder.parent / "absent"))
    progress = _launch(monkeypatch, spec)
    assert await hp.main() == 1
    assert "there is no folder at" in _error(progress)


# ------------------------------ the spec ------------------------------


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
        (".env", "credential"),
        ("config/.env.production", "credential"),
        (".env.local/x", "credential"),
        (".ssh/known_hosts", "credential"),
        ("home/.netrc", "credential"),
        ("certs/server.PEM", "credential"),
        ("id_ed25519", "credential"),
        ("keys/id_rsa.pub", "credential"),
        ("id_ecdsa_sk", "credential"),
        ("id_dsa", "credential"),
    ],
)
def test_unsafe_or_secret_shaped_paths_are_refused(path: str, problem: str) -> None:
    found = hp.path_problem(path)
    assert found is not None
    assert problem in found


@pytest.mark.parametrize(
    "path",
    [
        "config.json",
        "tokenizer/tokenizer.json",
        "a/b/c.safetensors",
        ".gitattributes",
        "id_to_label.json",
        "tokenizer/id_map.txt",
        "assets/.envelope.png",
        ".environment/notes.md",
    ],
)
def test_safe_relative_paths_pass(path: str) -> None:
    assert hp.path_problem(path) is None


async def test_model_files_that_only_resemble_secrets_are_pushed(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path
) -> None:
    names = ("id_to_label.json", "tokenizer/id_map.txt", "assets/.envelope.png")
    (folder / "assets").mkdir()
    for name in names:
        (folder / name).write_text("{}")
    spec = _spec(folder)
    spec["expected"] = [*spec["expected"], *_manifest(folder, *names)]
    _launch(monkeypatch, spec)
    assert await hp.main() == 0
    for name in names:
        assert hub.committed(name) == b"{}"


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
    hub: fake_hub.Hub,
    folder: Path,
    change: dict[str, Any],
    fragment: str,
) -> None:
    progress = _launch(monkeypatch, _spec(folder) | change)
    assert await hp.main() == 1
    assert fragment in _error(progress)
    assert hub.tokens == []
    assert hub.commits == []


async def test_too_many_files_too_many_bytes_or_a_repeated_path_is_refused(
    monkeypatch: pytest.MonkeyPatch, hub: fake_hub.Hub, folder: Path
) -> None:
    one = _manifest(folder, "config.json")[0]
    many = [one | {"path": f"f{i}.json"} for i in range(hp.MAX_FILES + 1)]
    progress = _launch(monkeypatch, _spec(folder, expected=many))
    assert await hp.main() == 1
    assert "expected" in _error(progress)
    large = [one | {"path": f"s{i}.safetensors", "size": 4_000_000_000} for i in range(3)]
    progress = _launch(monkeypatch, _spec(folder, expected=large))
    assert await hp.main() == 1
    assert f"at most {hp.MAX_TOTAL_BYTES}" in _error(progress)
    progress = _launch(monkeypatch, _spec(folder, expected=[one, one]))
    assert await hp.main() == 1
    assert "more than once" in _error(progress)
    assert hub.tokens == []
