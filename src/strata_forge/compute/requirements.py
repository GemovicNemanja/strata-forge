"""What a machine needs to run the engine's remote runners, published as one typed contract.

A control plane that runs :mod:`strata_forge.pipelines` runners on machines it does not own reads
:func:`runner_requirements` to check a machine and to say what it needs, rather than keeping a
copy of these facts that drifts from the engine. Every value is derived from this package's own
metadata, its code, or the wheels its lockfile resolves; a floor none of those determine is
``None`` with the reason beside it, never a guess.

Where each value comes from:

- **Python.** ``requires-python`` in ``pyproject.toml`` (``>=3.14``). The engine installs with
  ``python -m pip``, so the interpreter needs a working pip. A host does not have to provide it:
  a control plane may install a standalone CPython into its own environment when the host has
  none (with uv, for example), and that interpreter is what the runners use. A plugin run also
  creates a virtual environment with the interpreter's own ``venv`` and ``ensurepip`` modules,
  which some distribution builds of Python ship separately.
- **Operating system and architecture.** The CUDA stacks (``serving``: vLLM and torch;
  ``finetuning``: torch, TRL, peft, bitsandbytes) resolve to ``manylinux`` wheels for ``x86_64``
  and ``aarch64`` only. The CPU stack is not limited by wheels, but the runners are exercised only
  on Linux (the clean-install job and the SSH backend's POSIX scripts), so Linux is what is
  published.
- **glibc.** For each stack and architecture, the highest of the lowest ``manylinux_2_X`` tag
  each locked wheel in that stack's dependency closure offers for CPython 3.14 (a free-threaded
  ``cp314t`` wheel, or an ``abi3`` one built for a newer Python, does not count). Serving needs
  2.31 on ``x86_64`` because llguidance, which vLLM requires, ships only ``manylinux_2_31`` for
  CPython 3.14 there, and 2.34 on ``aarch64`` because tilelang, z3-solver and pynvvideocodec do
  likewise. These are floors
  of the LOCKED, tested wheels. A run installs without the lockfile, so the nightly clean install
  also resolves each stack's extras afresh, binary wheels only, for each published floor on both
  architectures.
- **CUDA and the NVIDIA driver.** The locked torch is a CUDA 13 build (its ``cuda-toolkit``
  dependency resolves ``nvidia-cuda-runtime`` 13.0), and the locked vLLM runs on that torch.
  NVIDIA's CUDA Toolkit release notes, Table 3 ("CUDA Toolkit and Minimum Required Driver Version
  for CUDA Minor Version Compatibility"), give driver ``>= 580`` for CUDA 13.x; that is
  :data:`CUDA_DRIVER_FLOOR`. A run installs the engine fresh, without the lockfile, so the
  nightly clean install checks that a fresh torch is still a build of :attr:`GpuRequirement.cuda_major`.
- **GPU compute capability.** Unknown: which architectures the torch and vLLM wheels carry
  kernels for is in the wheels' build configuration, not in their metadata or the lockfile.
- **Free disk.** Unknown: the engine declares no disk floor and checks none, and the model cache
  a run fills depends on the model it names.
- **Tools.** The binaries the code shells out to: the SSH backend's job scripts (exactly
  ``backends.ssh.REMOTE_COMMANDS``), the runners' GPU readings (``nvidia-smi``), and a plugin
  run's source fetch and sandbox (``git``, ``bwrap``, ``sudo``, ``setpriv``, ``kill``).

:data:`RUNNER_REQUIREMENTS_VERSION` counts the contract's SHAPE; the values move with the
package's dependencies and are read from the installed release.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "CUDA_DRIVER_FLOOR",
    "RUNNER_REQUIREMENTS",
    "RUNNER_REQUIREMENTS_VERSION",
    "Architecture",
    "DiskRequirement",
    "GlibcFloor",
    "GpuRequirement",
    "PlatformRequirement",
    "PythonRequirement",
    "RunnerRequirements",
    "RunnerStack",
    "StackName",
    "ToolRequirement",
    "ToolScope",
    "runner_requirements",
]

#: The contract's shape version. Raised when a field is added, removed or changes meaning.
RUNNER_REQUIREMENTS_VERSION: Final = 1

#: The lowest NVIDIA driver branch each CUDA major runs on under minor version compatibility, from
#: NVIDIA's CUDA Toolkit release notes, Table 3. A lockfile that moves torch to a CUDA major not
#: listed here fails the contract's test until the row is added from that table.
CUDA_DRIVER_FLOOR: Final[MappingProxyType[int, int]] = MappingProxyType({13: 580})

StackName = Literal["serving", "finetuning", "cpu"]
Architecture = Literal["x86_64", "aarch64"]
#: Who runs a tool: the SSH backend's job scripts (every SSH-launched run), the runners
#: themselves, or only a plugin run.
ToolScope = Literal["ssh_backend", "runners", "plugin_runs"]

_FROZEN = ConfigDict(frozen=True, extra="forbid")


class PythonRequirement(BaseModel):
    """The interpreter the runners use."""

    model_config = _FROZEN

    minimum: tuple[int, int] = Field(description="Lowest (major, minor), from requires-python.")
    needs_pip: bool = Field(description="The engine is installed with `python -m pip`.")
    host_must_provide: bool = Field(
        description=(
            "False: a control plane may install a standalone interpreter into its own "
            "environment when the host has none."
        )
    )
    needs_venv: bool = Field(
        description=(
            "A plugin run creates a virtual environment with `python -I -m venv`, so the "
            "interpreter needs its venv and ensurepip modules."
        )
    )


class GlibcFloor(BaseModel):
    """The lowest glibc a stack's locked, tested wheels install on, for one architecture."""

    model_config = _FROZEN

    architecture: Architecture
    minimum: tuple[int, int] = Field(
        description=(
            "(major, minor) glibc floor of the locked, tested wheels; the clean install also "
            "checks that a fresh, binary-only resolve succeeds on it."
        )
    )


class RunnerStack(BaseModel):
    """One set of runners that install the same heavy dependencies.

    ``extras`` is the union of the extras its runners install, which is the closure the glibc
    floors are computed over; a machine installing any subset of it needs no more.
    """

    model_config = _FROZEN

    name: StackName
    extras: tuple[str, ...]
    cuda: bool = Field(description="Whether the stack installs CUDA builds of torch.")
    glibc: tuple[GlibcFloor, ...]
    tested_against: tuple[tuple[str, str], ...] = Field(
        description="(distribution, version) of the heavy pins the lockfile resolves."
    )


class PlatformRequirement(BaseModel):
    """Operating system and CPU architecture."""

    model_config = _FROZEN

    os: Literal["linux"]
    architectures: tuple[Architecture, ...]


class GpuRequirement(BaseModel):
    """What a GPU used by a CUDA stack needs. ``None`` means unknown, with the reason."""

    model_config = _FROZEN

    vendor: Literal["nvidia"]
    cuda_major: int
    cuda_runtime: str = Field(description="The nvidia-cuda-runtime version the lockfile resolves.")
    driver_minimum: int = Field(
        description="Lowest NVIDIA driver branch (the major of nvidia-smi's driver_version)."
    )
    driver_source: str
    compute_capability_minimum: tuple[int, int] | None
    compute_capability_unknown_because: str | None


class DiskRequirement(BaseModel):
    """Free disk where runs work. ``None`` means unknown, with the reason."""

    model_config = _FROZEN

    free_bytes_minimum: int | None
    unknown_because: str | None


class ToolRequirement(BaseModel):
    """A binary the engine runs on the machine."""

    model_config = _FROZEN

    name: str
    scope: ToolScope
    required: bool = Field(description="False: the runner works without it, with less.")
    needed_for: str


class RunnerRequirements(BaseModel):
    """Everything :func:`runner_requirements` publishes."""

    model_config = _FROZEN

    version: int
    python: PythonRequirement
    platform: PlatformRequirement
    stacks: tuple[RunnerStack, ...]
    gpu: GpuRequirement
    disk: DiskRequirement
    tools: tuple[ToolRequirement, ...]

    def stack(self, name: StackName) -> RunnerStack:
        """The stack called ``name``."""
        return next(s for s in self.stacks if s.name == name)


_CUDA_MAJOR: Final = 13
_POSIX_USERLAND: Final = (
    "base64",
    "cat",
    "chmod",
    "find",
    "head",
    "mkdir",
    "nohup",
    "ps",
    "rm",
    "seq",
    "sleep",
    "tail",
    "touch",
    "tr",
    "wc",
)

RUNNER_REQUIREMENTS: Final = RunnerRequirements(
    version=RUNNER_REQUIREMENTS_VERSION,
    python=PythonRequirement(
        minimum=(3, 14), needs_pip=True, host_must_provide=False, needs_venv=True
    ),
    platform=PlatformRequirement(os="linux", architectures=("x86_64", "aarch64")),
    stacks=(
        RunnerStack(
            name="serving",
            extras=("serving", "scoring", "storage", "hf"),
            cuda=True,
            glibc=(
                GlibcFloor(architecture="x86_64", minimum=(2, 31)),
                GlibcFloor(architecture="aarch64", minimum=(2, 34)),
            ),
            tested_against=(("torch", "2.13.0"), ("vllm", "0.27.1")),
        ),
        RunnerStack(
            name="finetuning",
            extras=("finetuning", "storage"),
            cuda=True,
            glibc=(
                GlibcFloor(architecture="x86_64", minimum=(2, 28)),
                GlibcFloor(architecture="aarch64", minimum=(2, 28)),
            ),
            tested_against=(("torch", "2.13.0"), ("bitsandbytes", "0.50.2")),
        ),
        RunnerStack(
            name="cpu",
            extras=("query", "scoring", "storage", "hf"),
            cuda=False,
            glibc=(
                GlibcFloor(architecture="x86_64", minimum=(2, 28)),
                GlibcFloor(architecture="aarch64", minimum=(2, 28)),
            ),
            tested_against=(),
        ),
    ),
    gpu=GpuRequirement(
        vendor="nvidia",
        cuda_major=_CUDA_MAJOR,
        cuda_runtime="13.0.96",
        driver_minimum=CUDA_DRIVER_FLOOR[_CUDA_MAJOR],
        driver_source=(
            "NVIDIA CUDA Toolkit release notes, Table 3: CUDA Toolkit and Minimum Required Driver "
            "Version for CUDA Minor Version Compatibility (CUDA 13.x: >= 580)"
        ),
        compute_capability_minimum=None,
        compute_capability_unknown_because=(
            "the GPU architectures torch and vLLM carry kernels for are set by their build "
            "configuration, which neither their metadata nor the lockfile records"
        ),
    ),
    disk=DiskRequirement(
        free_bytes_minimum=None,
        unknown_because=(
            "the engine declares and checks no disk floor, and the model cache a run fills "
            "depends on the model it names"
        ),
    ),
    tools=(
        ToolRequirement(
            name="bash",
            scope="ssh_backend",
            required=True,
            needed_for="the SSH backend launches every job under bash and runs it as a bash script",
        ),
        ToolRequirement(
            name="sh",
            scope="ssh_backend",
            required=True,
            needed_for="the SSH backend removes a job's directory with a POSIX sh script",
        ),
        *(
            ToolRequirement(
                name=name,
                scope="ssh_backend",
                required=True,
                needed_for="the SSH backend's job bookkeeping, console reads and cleanup",
            )
            for name in _POSIX_USERLAND
        ),
        ToolRequirement(
            name="nvidia-smi",
            scope="runners",
            required=False,
            needed_for=(
                "GPU facts recorded with a run, GPU utilisation and memory sampling, and the "
                "benchmark's idle-GPU check (without it a benchmark has no headline read)"
            ),
        ),
        ToolRequirement(
            name="git",
            scope="plugin_runs",
            required=False,
            needed_for="a plugin run whose build is a git source fetches it at its pinned commit",
        ),
        ToolRequirement(
            name="bwrap",
            scope="plugin_runs",
            required=False,
            needed_for="a plugin run's sandbox; with no working sandbox, plugin runs are refused",
        ),
        ToolRequirement(
            name="sudo",
            scope="plugin_runs",
            required=False,
            needed_for=(
                "a plugin run's stronger uid sandbox: passwordless sudo for bwrap, for kill (ending "
                "the sandbox's process group) and for rm (removing files the nobody uid wrote)"
            ),
        ),
        ToolRequirement(
            name="setpriv",
            scope="plugin_runs",
            required=False,
            needed_for="a plugin run's stronger uid sandbox (dropping to the nobody uid)",
        ),
        ToolRequirement(
            name="kill",
            scope="plugin_runs",
            required=False,
            needed_for=(
                "a plugin run's stronger uid sandbox ends the sandbox's process group with "
                "`sudo -n kill`, which runs the kill program rather than a shell builtin"
            ),
        ),
    ),
)


def runner_requirements() -> RunnerRequirements:
    """What a machine needs to run this release's remote runners (see the module docstring)."""
    return RUNNER_REQUIREMENTS
