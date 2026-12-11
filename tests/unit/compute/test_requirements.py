"""The runner requirements agree with the package's metadata, its lockfile and its code.

Each published value is re-derived here from its source: ``requires-python``, the wheels
``uv.lock`` resolves for each stack on Linux, and the binaries the source shells out to. A
dependency change that moves a floor (a torch on a new CUDA major, a wheel that needs a newer
glibc, a new ``shutil.which``) fails here until the contract says so.
"""

from __future__ import annotations

import ast
import re
import tomllib
from functools import cache
from pathlib import Path
from typing import Any

import pytest
import yaml
from packaging.markers import Marker
from packaging.specifiers import SpecifierSet

from strata_forge.compute import RUNNER_REQUIREMENTS, RunnerRequirements, runner_requirements
from strata_forge.compute.backends.ssh import REMOTE_COMMANDS
from strata_forge.compute.requirements import CUDA_DRIVER_FLOOR, RUNNER_REQUIREMENTS_VERSION

_ROOT = Path(__file__).resolve().parents[3]
_SRC = _ROOT / "src" / "strata_forge"
_ARCHES = ("x86_64", "aarch64")


@cache
def _pyproject() -> dict[str, Any]:
    return tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))


@cache
def _lock() -> dict[str, list[dict[str, Any]]]:
    data = tomllib.loads((_ROOT / "uv.lock").read_text(encoding="utf-8"))
    by_name: dict[str, list[dict[str, Any]]] = {}
    for package in data["package"]:
        by_name.setdefault(package["name"], []).append(package)
    return by_name


def _environment(arch: str) -> dict[str, str]:
    return {
        "os_name": "posix",
        "sys_platform": "linux",
        "platform_system": "Linux",
        "platform_machine": arch,
        "platform_release": "",
        "platform_version": "",
        "implementation_name": "cpython",
        "implementation_version": "3.14.0",
        "platform_python_implementation": "CPython",
        "python_version": "3.14",
        "python_full_version": "3.14.0",
        "extra": "",
    }


def _applies(marker: str | None, env: dict[str, str]) -> bool:
    return marker is None or Marker(marker).evaluate(env)


def _resolve(dep: dict[str, Any], env: dict[str, str]) -> dict[str, Any]:
    candidates = _lock()[dep["name"]]
    if "version" in dep:
        candidates = [p for p in candidates if p["version"] == dep["version"]]
    if len(candidates) > 1:
        candidates = [
            p
            for p in candidates
            if any(_applies(m, env) for m in p.get("resolution-markers", [None]))
        ]
    assert len(candidates) == 1, f"{dep['name']} does not resolve to one locked version"
    return candidates[0]


@cache
def _closure(extras: tuple[str, ...], arch: str) -> dict[str, dict[str, Any]]:
    """Every locked package ``strata-forge[extras]`` installs on Linux ``arch``, by name."""
    env = _environment(arch)
    root = _lock()["strata-forge"][0]
    todo = list(root.get("dependencies", []))
    for extra in extras:
        todo += root["optional-dependencies"][extra]
    found: dict[str, dict[str, Any]] = {}
    expanded: set[tuple[str, str, str | None]] = set()
    while todo:
        dep = todo.pop()
        if not _applies(dep.get("marker"), env):
            continue
        package = _resolve(dep, env)
        found[package["name"]] = package
        for extra in (None, *dep.get("extra", [])):
            key = (package["name"], package["version"], extra)
            if key in expanded:
                continue
            expanded.add(key)
            if extra is None:
                todo += package.get("dependencies", [])
            else:
                todo += package.get("optional-dependencies", {}).get(extra, [])
    return found


def _runs_on_cpython_314(python_tags: str, abi_tags: str) -> bool:
    """Whether a wheel with these (possibly compressed, ``.``-joined) tags loads in the runners'
    interpreter: CPython 3.14 with the GIL. A free-threaded ``cp314t`` wheel does not, and an
    ``abi3`` wheel does only when built for 3.14 or earlier."""
    for python in python_tags.split("."):
        for abi in abi_tags.split("."):
            if abi == "cp314" and python == "cp314":
                return True
            if abi == "abi3" and re.fullmatch(r"cp3(\d+)", python) and int(python[3:]) <= 14:
                return True
            if abi == "none" and (
                python in {"py3", "cp314"}
                or (re.fullmatch(r"py3(\d+)", python) is not None and int(python[3:]) <= 14)
            ):
                return True
    return False


def _wheel_glibc(package: dict[str, Any], arch: str) -> tuple[int, int] | None:
    """The lowest glibc any of the package's wheels installs on for CPython 3.14 on ``arch``;
    (0, 0) for a pure wheel, None when no wheel fits (pip would have to build it)."""
    best: tuple[int, int] | None = None
    for wheel in package.get("wheels", []):
        python, abi, platform = wheel["url"].rsplit("/", 1)[1].removesuffix(".whl").split("-")[-3:]
        if not _runs_on_cpython_314(python, abi):
            continue
        if platform == "any":
            return (0, 0)
        if arch not in platform:
            continue
        floors = [(int(a), int(b)) for a, b in re.findall(r"manylinux_(\d+)_(\d+)", platform)]
        legacy = {"manylinux2014": (2, 17), "manylinux2010": (2, 12), "manylinux1": (2, 5)}
        floors += [v for tag, v in legacy.items() if tag in platform]
        if floors and (best is None or min(floors) < best):
            best = min(floors)
    return best


def test_only_wheels_the_interpreter_loads_count() -> None:
    assert _runs_on_cpython_314("cp314", "cp314")
    assert _runs_on_cpython_314("cp39", "abi3")
    assert _runs_on_cpython_314("py3", "none")
    assert _runs_on_cpython_314("py37", "none")
    assert _runs_on_cpython_314("py2.py3", "none")
    assert not _runs_on_cpython_314("cp314", "cp314t")
    assert not _runs_on_cpython_314("cp315", "abi3.abi3t")
    # llguidance 1.7.6's x86_64 wheels: a free-threaded one for an old glibc, abi3 for 2.31.
    llguidance = {
        "wheels": [
            {
                "url": "x/llguidance-1.7.6-cp314-cp314t-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
            },
            {"url": "x/llguidance-1.7.6-cp39-abi3-manylinux_2_31_x86_64.whl"},
        ]
    }
    assert _wheel_glibc(llguidance, "x86_64") == (2, 31)


def test_the_function_returns_the_published_constant() -> None:
    assert runner_requirements() is RUNNER_REQUIREMENTS
    assert RUNNER_REQUIREMENTS.version == RUNNER_REQUIREMENTS_VERSION


def test_the_contract_round_trips_as_json() -> None:
    wire = RUNNER_REQUIREMENTS.model_dump_json()
    assert RunnerRequirements.model_validate_json(wire) == RUNNER_REQUIREMENTS


def test_python_minimum_is_requires_python() -> None:
    spec = SpecifierSet(_pyproject()["project"]["requires-python"])
    major, minor = RUNNER_REQUIREMENTS.python.minimum
    assert f"{major}.{minor}" in spec
    assert f"{major}.{minor - 1}" not in spec


def test_every_stack_names_declared_extras() -> None:
    declared = set(_pyproject()["project"]["optional-dependencies"])
    for stack in RUNNER_REQUIREMENTS.stacks:
        assert set(stack.extras) <= declared, stack.name


def test_every_extras_string_a_run_installs_is_inside_one_stack() -> None:
    """The clean-install matrix is, verbatim, what a run's machine installs."""
    workflow = yaml.safe_load(
        (_ROOT / ".github" / "workflows" / "clean-install.yml").read_text(encoding="utf-8")
    )
    legs = [
        leg
        for job in workflow["jobs"].values()
        for leg in job.get("strategy", {}).get("matrix", {}).get("extras", [])
    ]
    assert legs
    for leg in legs:
        if leg == "all":
            continue
        extras = set(leg.split(","))
        assert any(extras <= set(s.extras) for s in RUNNER_REQUIREMENTS.stacks), leg


@pytest.mark.parametrize("arch", _ARCHES)
def test_platform_covers_every_architecture_with_glibc_floors(arch: str) -> None:
    assert arch in RUNNER_REQUIREMENTS.platform.architectures
    for stack in RUNNER_REQUIREMENTS.stacks:
        assert [f.architecture for f in stack.glibc].count(arch) == 1, stack.name


@pytest.mark.parametrize("arch", _ARCHES)
@pytest.mark.parametrize("stack", [s.name for s in RUNNER_REQUIREMENTS.stacks])
def test_glibc_floor_is_what_the_locked_wheels_need(stack: str, arch: str) -> None:
    published = RUNNER_REQUIREMENTS.stack(stack)  # pyright: ignore[reportArgumentType]
    closure = _closure(published.extras, arch)
    floors = {name: _wheel_glibc(package, arch) for name, package in closure.items()}
    needs_a_build = sorted(name for name, floor in floors.items() if floor is None)
    assert not needs_a_build, f"no {arch} Linux wheel, a compiler would be needed: {needs_a_build}"
    derived = max(floor for floor in floors.values() if floor is not None)
    expected = next(f.minimum for f in published.glibc if f.architecture == arch)
    assert derived == expected


@pytest.mark.parametrize("stack", [s.name for s in RUNNER_REQUIREMENTS.stacks])
def test_tested_against_is_the_lockfile(stack: str) -> None:
    published = RUNNER_REQUIREMENTS.stack(stack)  # pyright: ignore[reportArgumentType]
    for arch in _ARCHES:
        closure = _closure(published.extras, arch)
        for name, version in published.tested_against:
            assert closure[name]["version"] == version, (name, arch)
        assert ("torch" in closure) == published.cuda, arch


@pytest.mark.parametrize("arch", _ARCHES)
@pytest.mark.parametrize("stack", [s.name for s in RUNNER_REQUIREMENTS.stacks if s.cuda])
def test_cuda_runtime_and_driver_floor_follow_the_locked_torch(stack: str, arch: str) -> None:
    gpu = RUNNER_REQUIREMENTS.gpu
    closure = _closure(RUNNER_REQUIREMENTS.stack(stack).extras, arch)  # pyright: ignore[reportArgumentType]
    torch_deps = {d["name"] for d in closure["torch"].get("dependencies", [])}
    assert "cuda-toolkit" in torch_deps, "torch is no longer a CUDA build from cuda-toolkit"
    runtime = closure["nvidia-cuda-runtime"]["version"]
    assert runtime == gpu.cuda_runtime
    assert int(runtime.split(".")[0]) == gpu.cuda_major
    assert gpu.cuda_major in CUDA_DRIVER_FLOOR, "add NVIDIA's driver floor for this CUDA major"
    # Torch's own CUDA libraries are one major, the runtime's.
    cuda_libs = [n for n in torch_deps if re.fullmatch(r"nvidia-.+-cu\d+", n)]
    assert cuda_libs
    assert all(n.endswith(f"-cu{gpu.cuda_major}") for n in cuda_libs), cuda_libs


def test_driver_floors_are_nvidias_table() -> None:
    """NVIDIA CUDA Toolkit release notes, Table 3, "CUDA Toolkit and Minimum Required Driver
    Version for CUDA Minor Version Compatibility". Restated here so an edit to the published table
    is a deliberate change made against NVIDIA's, never a typo."""
    assert dict(CUDA_DRIVER_FLOOR) == {13: 580}
    assert RUNNER_REQUIREMENTS.gpu.driver_minimum == 580


def test_the_cpu_stack_installs_no_cuda() -> None:
    for arch in _ARCHES:
        closure = _closure(RUNNER_REQUIREMENTS.stack("cpu").extras, arch)
        assert not [n for n in closure if n == "torch" or n.startswith("nvidia-")], arch


def test_unknown_floors_say_why_and_known_ones_do_not() -> None:
    gpu, disk = RUNNER_REQUIREMENTS.gpu, RUNNER_REQUIREMENTS.disk
    assert (gpu.compute_capability_minimum is None) == bool(gpu.compute_capability_unknown_because)
    assert (disk.free_bytes_minimum is None) == bool(disk.unknown_because)


def test_every_binary_the_source_looks_up_is_published() -> None:
    sources = [path.read_text(encoding="utf-8") for path in _SRC.rglob("*.py")]
    looked_up = {m for text in sources for m in re.findall(r'shutil\.which\("([^"]+)"\)', text)}
    # A program run through `sudo -n` is looked up by sudo, not by shutil.which.
    run_by_sudo = {m for text in sources for m in re.findall(r'sudo,\s*"-n",\s*"([^"]+)"', text)}
    assert looked_up
    assert run_by_sudo
    published = {tool.name for tool in RUNNER_REQUIREMENTS.tools}
    assert looked_up | run_by_sudo <= published, sorted((looked_up | run_by_sudo) - published)


# What the remote scripts may use without it being a prerequisite: shell keywords and builtins.
_SHELL_BUILTINS = frozenset(
    {
        "break", "case", "cd", "do", "done", "echo", "esac", "exit", "export", "fi", "for", "if",
        "kill", "printf", "pwd", "set", "test", "then", "trap", "true", "umask", "unset", "while",
    }
)  # fmt: skip
_SHELL_SYNTAX = re.compile(r"[;|&>\n]|\$\(|\s-c\s")
_COMMAND_WORD = re.compile(
    r"(?:^|\n|;|&&|\|\||\||\$\(|\(\s|\{\s|\b(?:then|do|else)\s)\s*([A-Za-z_][\w.-]*)(?![\w.-]*=)"
)
# The calls whose first argument is a whole remote command, however plain it looks.
_COMMAND_CALLS = frozenset({"_run_remote", "_run_remote_bounded", "_bash"})


def _text(node: ast.AST) -> str | None:
    """A string literal's text, an f-string's interpolations read as ``@`` (which no command word
    starts with); None for anything else."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(str(v.value) if isinstance(v, ast.Constant) else " @ " for v in node.values)
    return None


def _shell_strings(path: Path) -> list[str]:
    """The shell in ``path``'s string literals, never its comments, docstrings or error messages.

    Two kinds of literal count: one that contains shell syntax (a separator, a redirection, a
    newline, ``$(``, ``-c``), and the first argument of a call in :data:`_COMMAND_CALLS` whatever it
    contains, or the literals assigned to the name passed there within the same function.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    parent = {id(c): n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
    docstrings = {
        id(n.body[0].value)
        for n in ast.walk(tree)
        if isinstance(n, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
        and n.body
        and isinstance(n.body[0], ast.Expr)
        and isinstance(n.body[0].value, ast.Constant)
    }

    def is_message(node: ast.AST) -> bool:
        while id(node) in parent:
            node = parent[id(node)]
            if isinstance(node, ast.Raise):
                return True
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id in {"err", "msg"} for t in node.targets
            ):
                return True
        return False

    def enclosing_function(node: ast.AST) -> ast.AST:
        while id(node) in parent:
            node = parent[id(node)]
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                return node
        return tree

    commands: list[str] = []
    for call in ast.walk(tree):
        if not isinstance(call, ast.Call) or not call.args:
            continue
        func = call.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        if name not in _COMMAND_CALLS:
            continue
        arg = call.args[0]
        if (text := _text(arg)) is not None:
            commands.append(text)
        elif isinstance(arg, ast.Name):
            for assign in ast.walk(enclosing_function(call)):
                if (
                    isinstance(assign, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == arg.id for t in assign.targets)
                    and (text := _text(assign.value)) is not None
                ):
                    commands.append(text)

    parts = {id(v) for n in ast.walk(tree) if isinstance(n, ast.JoinedStr) for v in n.values}
    texts: list[str] = []
    for node in ast.walk(tree):
        if id(node) in docstrings or id(node) in parts or is_message(node):
            continue
        if (text := _text(node)) is not None and _SHELL_SYNTAX.search(text):
            texts.append(text)
    return texts + commands


def _commands(texts: list[str]) -> set[str]:
    return {word for text in texts for word in _COMMAND_WORD.findall(text)} - _SHELL_BUILTINS


def test_the_command_scan_sees_a_new_program() -> None:
    assert _commands(["touch @ 2>/dev/null; timeout 5 stat @; kill -TERM -- @"]) == {
        "touch",
        "timeout",
    }
    assert _commands(["bash -c @"]) == {"bash"}
    assert _commands(["set -e\nstat @\ntrue"]) == {"stat"}


def test_the_ssh_scripts_use_exactly_the_remote_commands() -> None:
    """Every program the SSH backend's remote scripts start (the secrets guard in ``base.py``
    included) is in ``REMOTE_COMMANDS``, and every entry there is used."""
    backends = _SRC / "compute" / "backends"
    used = _commands(_shell_strings(backends / "ssh.py") + _shell_strings(backends / "base.py"))
    assert used == set(REMOTE_COMMANDS)


def test_the_published_ssh_tools_are_the_remote_commands() -> None:
    ssh_tools = [t.name for t in RUNNER_REQUIREMENTS.tools if t.scope == "ssh_backend"]
    assert sorted(ssh_tools) == sorted(REMOTE_COMMANDS)
    assert all(t.required for t in RUNNER_REQUIREMENTS.tools if t.scope == "ssh_backend")


def test_tool_names_are_unique() -> None:
    names = [tool.name for tool in RUNNER_REQUIREMENTS.tools]
    assert len(names) == len(set(names))
