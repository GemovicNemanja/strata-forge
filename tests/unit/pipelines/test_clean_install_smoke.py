"""The inputs of the nightly clean-install smoke (``scripts/smoke_clean_install.py``).

The smoke itself runs only in a fresh venv with the heavy extras, once a night. Its INPUTS are pure
and are checked here instead, against the runners' own validation, so a change to a runner spec or
a registry that would break the smoke fails the pull request that makes it rather than the next
night's job. The smoke is registry-driven: these tests also pin that a matrix leg can never
quietly select nothing to check.
"""

from __future__ import annotations

import importlib.util
import itertools
import os
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import pytest

from strata_forge.pipelines import eval_runner, inference_runner
from strata_forge.training.dataset_format import (
    FORMATS,
    build_training_rows,
    pick_format,
    validate_mapping,
)
from strata_forge.training.methods import enabled_methods

if TYPE_CHECKING:
    from collections.abc import Callable

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "smoke_clean_install.py"


def _load_script() -> Any:
    spec = importlib.util.spec_from_file_location("smoke_clean_install", _SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


smoke = _load_script()


class TestFinetuneCases:
    def test_covers_every_enabled_method_format_and_adapter(self) -> None:
        expected = {
            (method.name, fmt, adapter)
            for method in enabled_methods()
            for fmt in method.formats
            # A full-weight method is checked with no adapter: its runner refuses the others.
            for adapter in (
                ("none",) if method.task_type == "SEQ_CLS" else ("none", "lora", "qlora")
            )
        }
        assert set(smoke.finetune_cases()) == expected

    def test_every_dataset_format_is_reached(self) -> None:
        reached = {fmt for _, fmt, _ in smoke.finetune_cases()}
        # A format no enabled method trains on would be untested by the smoke; there is none.
        assert reached == set(FORMATS)

    # The runner refuses a qlora spec on a machine without bitsandbytes, and the dev environment
    # does not install [finetuning]; the clean install the smoke runs in does.
    @pytest.mark.usefixtures("bitsandbytes_installed")
    @pytest.mark.parametrize(("method", "fmt", "adapter"), smoke.finetune_cases())
    def test_spec_passes_the_runner_and_builds_its_config(
        self, method: str, fmt: str, adapter: str, tmp_path: Path
    ) -> None:
        built_method, config, peft = smoke.build_finetune_config(
            smoke.finetune_spec(method, fmt, adapter), tmp_path / "out"
        )
        assert built_method.name == method
        assert config.model_id == "smoke-org/smoke-model"
        assert (peft is None) == (adapter == "none")
        if built_method.task_type == "SEQ_CLS":
            assert config.output_dir == str(tmp_path / "out")
        else:
            assert "output_dir" in config.to_trl_kwargs()

    @pytest.mark.parametrize("fmt", sorted(FORMATS))
    def test_rows_map_every_role_and_drop_the_rest(self, fmt: str) -> None:
        spec = smoke.finetune_spec("sft", fmt, "none")
        rows = smoke.finetune_rows(fmt)
        validate_mapping(fmt, spec["column_mapping"], list(rows[0]))
        built = build_training_rows(rows, fmt, spec["column_mapping"])
        assert [set(row) for row in built] == [set(pick_format(fmt).roles)] * len(rows)


class TestInference:
    def test_spec_passes_the_runner(self) -> None:
        with smoke.run_config(smoke.inference_spec()):
            spec = inference_runner.load_spec()
        assert spec.output_repo_id == "smoke-org/smoke-output"

    def test_serving_command_carries_every_optional_flag(self) -> None:
        argv = smoke.vllm_command()
        assert argv[:2] == [sys.executable, "-m"]
        for flag in ("--model", "--host", "--port", "--tensor-parallel-size"):
            assert flag in argv
        # Both optional flags are switched on, so vLLM's parser sees everything the runner emits.
        assert argv[argv.index("--max-model-len") + 1] == "4096"
        assert argv[argv.index("--dtype") + 1] == "bfloat16"


class TestEvaluation:
    def test_spec_passes_the_runner(self) -> None:
        with smoke.run_config(smoke.eval_spec()):
            spec = eval_runner.load_spec()
        assert [source.name for source in spec.evaluation.systems] == ["candidate", "baseline"]

    def test_check_runs_offline(self) -> None:
        smoke.check_eval_spec()

    def test_eval_leg_checks_evaluation_and_no_serving(self) -> None:
        names = [name for name, _ in smoke.plan(smoke.selected_extras("scoring,storage,hf"))]
        assert "evaluation spec, predictions, bootstrap and items" in names
        assert not any(name.startswith("finetune ") or "vllm" in name for name in names)

    def test_only_a_machine_with_the_scorer_and_the_evaluator_runs_them_together(self) -> None:
        check = "evaluation reads an hf_classify scoring output as written"
        assert check in [name for name, _ in smoke.plan(smoke.selected_extras("all"))]
        for extras in ("scoring,storage,hf", "serving,storage,hf"):
            assert check not in [name for name, _ in smoke.plan(smoke.selected_extras(extras))]

    def test_only_the_all_leg_trains_scores_and_evaluates_a_verifier(self) -> None:
        check = "evaluation reads a trained verifier's scores and calibration"
        assert check in [name for name, _ in smoke.plan(smoke.selected_extras("all"))]
        for extras in ("scoring,storage,hf", "serving,storage,hf", "finetuning,storage"):
            assert check not in [name for name, _ in smoke.plan(smoke.selected_extras(extras))]


class TestDatasetSave:
    def test_check_runs_offline(self) -> None:
        smoke.check_dataset_save()

    def test_only_a_machine_with_the_query_extra_runs_it(self) -> None:
        check = "a dataset save runs its query on a locked engine"
        for extras in ("query,storage", "all"):
            assert check in [name for name, _ in smoke.plan(smoke.selected_extras(extras))]
        for extras in ("storage,hf", "scoring,storage,hf", "serving,storage,hf"):
            assert check not in [name for name, _ in smoke.plan(smoke.selected_extras(extras))]


class TestRunConfig:
    def test_restores_the_previous_value(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("STRATA_RUN_CONFIG", "before")
        with smoke.run_config({"a": 1}):
            assert os.environ["STRATA_RUN_CONFIG"] == '{"a": 1}'
        assert os.environ["STRATA_RUN_CONFIG"] == "before"

    def test_removes_a_value_it_introduced(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("STRATA_RUN_CONFIG", raising=False)
        with smoke.run_config({"a": 1}):
            pass
        assert "STRATA_RUN_CONFIG" not in os.environ


class TestPlan:
    @staticmethod
    def _names(extras: str) -> list[str]:
        return [name for name, _ in smoke.plan(smoke.selected_extras(extras))]

    def test_finetune_leg_checks_every_case_and_no_serving(self) -> None:
        names = self._names("finetuning,storage")
        assert sum(name.startswith("finetune ") for name in names) == len(smoke.finetune_cases())
        assert not any("vllm" in name or "inference" in name for name in names)

    def test_inference_leg_checks_serving_and_no_training(self) -> None:
        names = self._names("serving,storage,hf")
        assert "inference spec, requests and results" in names
        assert "hf_classify scores a saved classifier exactly" in names
        assert "vllm accepts the serving command line" in names
        assert not any(name.startswith("finetune ") for name in names)

    def test_all_expands_to_every_declared_extra(self) -> None:
        extras = smoke.selected_extras("all")
        assert {"finetuning", "serving", "storage", "hf", "scoring"} <= extras
        names = self._names("all")
        assert "vllm accepts the serving command line" in names
        assert "classification point metrics and temperature" in names
        assert any(name.startswith("finetune ") for name in names)

    def test_hub_push_leg_checks_the_push_and_nothing_heavy(self) -> None:
        names = self._names("storage")
        assert "a folder push stages and commits as the hub library takes it" in names
        assert not any(name.startswith("finetune ") or "vllm" in name for name in names)
        assert "a dataset recipe writes and reads back its Parquet" not in names

    def test_only_a_cuda_stack_checks_the_published_cuda_major(self) -> None:
        check = "torch is the published CUDA major"
        for extras in ("serving,storage,hf", "finetuning,storage", "all"):
            assert check in self._names(extras)
        for extras in ("scoring,storage,hf", "storage", "query,storage", "storage,hf"):
            assert check not in self._names(extras)

    def test_hub_push_check_runs_against_the_installed_library(self) -> None:
        smoke.check_hub_push()

    def test_scoring_leg_checks_only_the_numerical_surface(self) -> None:
        names = self._names("scoring")
        assert "classification point metrics and temperature" in names
        assert not any(name.startswith("finetune ") or "vllm" in name for name in names)


def _which(name: str) -> str:
    return f"/bin/{name}"


def _no_which(name: str) -> None:
    del name


_PYPROJECT = Path(smoke.__file__).resolve().parents[1] / "pyproject.toml"


def _base_pins(**extra: str) -> str:
    """A resolve's output pinning every project dependency, plus ``extra``."""
    pins = dict.fromkeys(sorted(smoke.direct_dependencies(_PYPROJECT)), "1.0") | extra
    return "".join(f"{name}=={version}\n" for name, version in pins.items())


class TestGlibcFloor:
    def test_a_leg_is_held_to_its_strictest_containing_stack(self) -> None:
        assert smoke.glibc_floor_for({"serving", "storage", "hf"}, "aarch64") == (2, 34)
        assert smoke.glibc_floor_for({"serving", "storage", "hf"}, "x86_64") == (2, 31)
        assert smoke.glibc_floor_for({"storage"}, "x86_64") == (2, 28)
        # `storage` sits inside every stack, so the strictest (lowest) floor applies.
        assert smoke.glibc_floor_for({"storage"}, "aarch64") == (2, 28)
        assert smoke.glibc_floor_for({"serving", "finetuning"}, "x86_64") is None
        assert smoke.glibc_floor_for({"storage"}, "riscv64") is None

    def test_every_architecture_with_a_floor_is_resolved(self) -> None:
        platforms = smoke.floor_platforms({"serving", "storage", "hf"})
        assert [p.split("-")[0] for p in platforms] == ["x86_64", "aarch64"]
        assert "aarch64-manylinux_2_34" in platforms
        assert smoke.floor_platforms(smoke.selected_extras("all")) == []

    def test_the_binary_resolve_is_fresh_binary_only_and_for_the_floor(self) -> None:
        command = smoke.floor_resolve_command(
            "uv",
            {"storage", "hf"},
            "x86_64-manylinux_2_28",
            pyproject=Path("/repo/pyproject.toml"),
            index="https://pypi.org/simple",
            exclude_newer="2026-12-15T09:00:00Z",
        )
        assert command[:4] == ["uv", "pip", "compile", "/repo/pyproject.toml"]
        pairs = dict(itertools.pairwise(command))
        assert pairs["--exclude-newer"] == "2026-12-15T09:00:00Z"
        assert pairs["--python-platform"] == "x86_64-manylinux_2_28"
        assert pairs["--python-version"] == "3.14"
        assert pairs["--only-binary"] == ":all:"
        assert pairs["--default-index"] == "https://pypi.org/simple"
        assert "--no-config" in command
        assert [command[i + 1] for i, a in enumerate(command) if a == "--extra"] == [
            "hf",
            "storage",
        ]
        # No lockfile and no constraints: what a run's machine resolves.
        assert not any(
            a.startswith(("--constraint", "-c", "--locked", "--frozen")) for a in command
        )

    def test_the_installer_resolve_admits_sdists(self) -> None:
        command = smoke.floor_resolve_command(
            "uv",
            {"storage"},
            "x86_64-manylinux_2_28",
            pyproject=Path("/repo/pyproject.toml"),
            index="https://pypi.org/simple",
            exclude_newer="2026-12-15T09:00:00Z",
            binary_only=False,
        )
        assert "--only-binary" not in command
        assert dict(itertools.pairwise(command))["--python-platform"] == "x86_64-manylinux_2_28"

    def test_pins_are_read_and_compared_by_normalised_name(self) -> None:
        pins = smoke.resolved_pins("Foo_Bar==1.0\n# comment\nbaz[x]==2.0  # via q\n\n")
        assert pins == {"foo-bar": "1.0", "baz": "2.0"}
        assert smoke.pin_differences({"a": "1", "b": "2"}, {"a": "1", "b": "1", "c": "3"}) == [
            "b 2 -> 1",
            "c absent -> 3",
        ]

    @staticmethod
    def _fake_uv(
        monkeypatch: pytest.MonkeyPatch, answer: Callable[[list[str]], tuple[int, str]]
    ) -> list[list[str]]:
        ran: list[list[str]] = []

        class Done:
            def __init__(self, returncode: int, stdout: str) -> None:
                self.returncode = returncode
                self.stdout = stdout

        def run(argv: list[str], *, check: bool, stdout: int, text: bool) -> Done:
            ran.append(argv)
            return Done(*answer(argv))

        monkeypatch.setattr(smoke.shutil, "which", _which)
        monkeypatch.setattr(smoke.subprocess, "run", run)
        return ran

    def test_a_failed_resolve_fails_the_step(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        ran = self._fake_uv(
            monkeypatch,
            lambda argv: (1, "") if "aarch64-manylinux_2_34" in argv else (0, _base_pins(vllm="1")),
        )
        assert smoke.resolve_on_floor("serving,storage,hf") == 1
        assert len(ran) == 4  # an installer's and a binary-only resolve per floor
        out = capsys.readouterr().out
        assert "ok    serving,storage,hf resolves with binary wheels on x86_64-manylinux_" in out
        assert (
            "FAIL  serving,storage,hf resolves with binary wheels on aarch64-manylinux_2_34" in out
        )

    def test_a_binary_only_backtrack_fails_naming_the_package(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """An installer takes the newest version's sdist and compiles it; binary-only quietly
        settles on an older wheel. The difference is the finding."""

        def answer(argv: list[str]) -> tuple[int, str]:
            if "--only-binary" in argv:
                return 0, _base_pins(pydantic="2.14.4", **{"native-ext": "1.2.0"})
            return 0, _base_pins(pydantic="2.14.4", **{"native-ext": "1.3.0"})

        self._fake_uv(monkeypatch, answer)
        assert smoke.resolve_on_floor("storage") == 1
        out = capsys.readouterr().out
        assert "native-ext 1.3.0 -> 1.2.0" in out
        assert "pydantic" not in out.split("FAIL", 1)[1].split("\n", 1)[0]

    def test_every_resolve_agreeing_passes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._fake_uv(monkeypatch, lambda argv: (0, _base_pins(pydantic="2.14.4")))
        assert smoke.resolve_on_floor("storage") == 0

    def test_two_empty_resolves_do_not_agree_into_a_pass(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """uv exiting 0 with nothing on stdout pins nothing, and nothing equals nothing."""
        self._fake_uv(monkeypatch, lambda argv: (0, ""))
        assert smoke.resolve_on_floor("storage") == 1
        out = capsys.readouterr().out
        assert "an installer's resolve pins none of " in out
        assert "a binary-only resolve pins none of " in out
        assert "pydantic" in out

    def test_a_resolve_missing_one_direct_dependency_fails_naming_it(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        full = _base_pins()
        partial = "".join(line + "\n" for line in full.splitlines() if "jinja2" not in line)
        self._fake_uv(monkeypatch, lambda argv: (0, partial if "--only-binary" in argv else full))
        assert smoke.resolve_on_floor("storage") == 1
        assert "a binary-only resolve pins none of jinja2" in capsys.readouterr().out

    def test_every_resolve_of_a_step_shares_one_exclude_newer(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ran = self._fake_uv(monkeypatch, lambda argv: (0, _base_pins()))
        assert smoke.resolve_on_floor("serving,storage,hf") == 0
        instants = {dict(itertools.pairwise(argv))["--exclude-newer"] for argv in ran}
        assert len(ran) == 4
        assert len(instants) == 1
        assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", instants.pop())

    def test_direct_dependencies_are_the_project_dependencies_by_normalised_name(
        self, tmp_path: Path
    ) -> None:
        pyproject = tmp_path / "pyproject.toml"
        pyproject.write_text(
            '[project]\ndependencies = ["Foo_Bar>=1,<2", "baz[x] ; python_version>\'3\'"]\n'
        )
        assert smoke.direct_dependencies(pyproject) == {"foo-bar", "baz"}
        assert "pydantic" in smoke.direct_dependencies(_PYPROJECT)

    def test_the_all_leg_is_skipped_not_passed(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert smoke.resolve_on_floor("all") == 0
        assert "skip  resolve on the published glibc floor" in capsys.readouterr().out

    def test_no_uv_fails(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(smoke.shutil, "which", _no_which)
        assert smoke.resolve_on_floor("storage") == 1

    def test_main_dispatches_the_flag(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: list[tuple[str, ...]] = []

        def resolve(*args: str) -> int:
            seen.append(args)
            return 0

        monkeypatch.setattr(smoke, "resolve_on_floor", resolve)
        assert smoke.main(["--resolve-on-floor", "storage"]) == 0
        assert seen == [("storage",)]
        assert smoke.main(["--resolve-on-floor"]) == 2


def test_scoring_smoke_uses_analytic_reference_values() -> None:
    smoke.check_scoring()


def test_install_check_refuses_a_source_tree_import() -> None:
    # The unit suite imports strata_forge from the checkout (an editable install), which is
    # exactly the situation in which the smoke would prove nothing about a clean install.
    with pytest.raises(smoke.SmokeError, match="not from an installed distribution"):
        smoke.check_install()


class TestOverride:
    @pytest.mark.parametrize(
        "text",
        [
            "",
            "transformers==4.57.6 huggingface-hub==0.36.0",
            "torch>=2.9,<3",
            "trl~=1.14\nPEFT!=0.21.0",
            "strata_forge[serving,hf]==0.2.0",
            "transformers==5.*",
        ],
    )
    def test_accepts_plain_pins(self, text: str) -> None:
        assert smoke.override_requirements(text) == text.split()

    @pytest.mark.parametrize(
        "token",
        [
            "six@https://example.invalid/six.whl",
            "--index-url=https://example.invalid/simple",
            "--extra-index-url",
            "-e",
            "./six-1.0-py3-none-any.whl",
            "https://example.invalid/six.whl",
            "git+https://example.invalid/six.git",
            "file:///tmp/six.whl",
            "transformers",
            'transformers==4.57.6;python_version>"3"',
            "transformers==4.57.6@https://example.invalid/x.whl",
        ],
    )
    def test_refuses_anything_that_is_not_a_pin(self, token: str) -> None:
        with pytest.raises(smoke.SmokeError, match="override refused"):
            smoke.override_requirements(f"transformers==4.57.6 {token}")

    def test_writes_one_requirement_a_line(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        target = tmp_path / "override.txt"
        assert smoke.main(["--write-override", str(target), " a==1\n b>=2,<3 "]) == 0
        assert target.read_text(encoding="utf-8") == "a==1\nb>=2,<3\n"
        assert (
            "::warning title=Override drill::resolving with: a==1 b>=2,<3"
            in capsys.readouterr().out
        )

    def test_a_refused_override_writes_nothing(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        target = tmp_path / "override.txt"
        assert smoke.main(["--write-override", str(target), "six@https://example.invalid/x"]) == 2
        assert not target.exists()
        assert "::error title=Override refused::" in capsys.readouterr().out


class TestRunChecks:
    @staticmethod
    def _fail() -> None:
        raise smoke.SmokeError("broken")

    @staticmethod
    def _exit_green() -> None:
        raise SystemExit(0)

    def test_all_passing_exits_zero(self) -> None:
        assert smoke.run_checks([("a", lambda: None), ("b", lambda: None)]) == 0

    def test_a_failing_check_exits_one_and_the_rest_still_run(self) -> None:
        ran: list[str] = []
        checks = [("a", self._fail), ("b", lambda: ran.append("b"))]
        assert smoke.run_checks(checks) == 1
        assert ran == ["b"]

    def test_a_dependency_exiting_zero_is_a_failure(self) -> None:
        ran: list[str] = []
        checks = [("a", self._exit_green), ("b", lambda: ran.append("b"))]
        assert smoke.run_checks(checks) == 1
        assert ran == ["b"]

    def test_an_empty_plan_is_a_failure(self) -> None:
        assert smoke.run_checks([]) == 1

    def test_a_skipped_check_is_reported_as_skipped_not_passed(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        def skip() -> None:
            raise smoke.SmokeSkipped("not this machine")

        assert smoke.run_checks([("a", lambda: None), ("b", skip)]) == 0
        out = capsys.readouterr().out
        assert "skip  b: not this machine" in out
        assert "ok    b" not in out
        assert "1 passed, 0 failed, 1 skipped of 2" in out


class TestBindingOnly:
    class _Trainer:
        def __init__(self, model: Any, args: Any, processing_class: Any = None) -> None:
            raise AssertionError("the real constructor must not run")

    class _Inherits(_Trainer):
        pass

    #: The keywords a runner would pass after TRL renamed ``tokenizer`` to ``processing_class``.
    _DROPPED: ClassVar[dict[str, Any]] = {"model": 1, "args": 2, "tokenizer": 3}

    def test_binds_the_runner_keywords_then_stops(self) -> None:
        with smoke.binding_only(self._Trainer), pytest.raises(smoke._Constructed):
            self._Trainer(model=1, args=2, processing_class=3)

    def test_a_keyword_the_class_dropped_fails(self) -> None:
        with (
            smoke.binding_only(self._Trainer),
            pytest.raises(smoke.SmokeError, match="no longer accepts the runner's arguments"),
        ):
            self._Trainer(**self._DROPPED)

    def test_restores_the_constructor(self) -> None:
        original = self._Trainer.__init__
        with smoke.binding_only(self._Trainer):
            pass
        assert self._Trainer.__init__ is original
        with smoke.binding_only(self._Inherits):
            pass
        assert "__init__" not in vars(self._Inherits)


def _installed(_name: str) -> object:
    """A ``find_spec`` that finds every package."""
    return object()


class TestQLoRA:
    @pytest.mark.parametrize(
        ("requires", "declared"),
        [
            (['bitsandbytes>=0.45,<1; extra == "finetuning"'], True),
            (["bitsandbytes>=0.45,<1 ; extra == 'finetuning'"], True),
            (['bitsandbytes>=0.45,<1; extra == "serving"'], False),
            (['bitsandbytes-extras>=1; extra == "finetuning"'], False),
            (['peft>=0.13; extra == "finetuning"'], False),
            ([], False),
        ],
    )
    def test_reads_the_finetuning_extra(
        self, monkeypatch: pytest.MonkeyPatch, requires: list[str], declared: bool
    ) -> None:
        def fake_requires(_name: str) -> list[str]:
            return requires

        monkeypatch.setattr(smoke.importlib.metadata, "requires", fake_requires)
        assert smoke.bitsandbytes_declared() is declared

    def test_a_declared_but_missing_bitsandbytes_fails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(smoke, "bitsandbytes_declared", lambda: True)

        def not_installed(_name: str) -> None:
            return None

        monkeypatch.setattr(smoke.importlib.util, "find_spec", not_installed)
        with pytest.raises(smoke.SmokeError, match="names bitsandbytes"):
            smoke.check_qlora_loadable()

    def test_an_undeclared_bitsandbytes_fails(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Even with the package present: the run's machine installs only what the extra names.
        monkeypatch.setattr(smoke, "bitsandbytes_declared", lambda: False)
        monkeypatch.setattr(smoke.importlib.util, "find_spec", _installed)
        with pytest.raises(smoke.SmokeError, match="does not name bitsandbytes"):
            smoke.check_qlora_loadable()

    def test_a_declared_and_installed_bitsandbytes_passes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(smoke, "bitsandbytes_declared", lambda: True)
        monkeypatch.setattr(smoke.importlib.util, "find_spec", _installed)
        smoke.check_qlora_loadable()

    def test_the_finetuning_extra_names_it(self) -> None:
        # The distribution this suite runs against; the smoke reads the same metadata.
        assert smoke.bitsandbytes_declared() is True

    def test_a_qlora_case_checks_bitsandbytes_before_anything_else(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def missing() -> None:
            raise smoke.SmokeError("bitsandbytes gap")

        def unreachable(*_args: object) -> None:
            pytest.fail("the case built its config before checking bitsandbytes")

        monkeypatch.setattr(smoke, "check_qlora_loadable", missing)
        monkeypatch.setattr(smoke, "build_finetune_config", unreachable)
        # The dataset library is the case's first import; reaching it would also be too late.
        monkeypatch.setitem(sys.modules, "datasets", None)
        with pytest.raises(smoke.SmokeError, match="bitsandbytes gap"):
            smoke.check_finetune_case("sft", "text", "qlora")

    @pytest.mark.parametrize("adapter", ["none", "lora"])
    def test_only_a_qlora_case_checks_bitsandbytes(
        self, monkeypatch: pytest.MonkeyPatch, adapter: str
    ) -> None:
        def unexpected() -> None:
            pytest.fail(f"a {adapter} case checked bitsandbytes")

        monkeypatch.setattr(smoke, "check_qlora_loadable", unexpected)
        monkeypatch.setitem(sys.modules, "datasets", None)
        with pytest.raises(ImportError):
            smoke.check_finetune_case("sft", "text", adapter)


def test_probe_carries_every_vllm_variable_the_runner_sets() -> None:
    # vLLM ignores a variable it does not know, so the probe checks the runner's are still read;
    # a variable added to the runner without being added to the smoke would go unchecked.
    source = Path(inference_runner.__file__).read_text(encoding="utf-8")
    runner_env = dict(re.findall(r'"(VLLM_[A-Z0-9_]+)":\s*"([^"]*)"', source))
    smoke_env = {k: v for k, v in smoke._RUNNER_SERVE_ENV.items() if k.startswith("VLLM_")}
    assert runner_env
    assert runner_env == smoke_env
