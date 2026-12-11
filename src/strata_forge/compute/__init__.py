"""Remote compute orchestration.

The module ships typed shapes (:class:`Task`, :class:`ResourceSpec`,
:class:`Job`, :class:`JobStatus`), a :class:`Backend` Protocol, a
YAML task loader, three concrete backends (:class:`LocalBackend`,
:class:`SSHBackend`, :class:`SkyPilotBackend`), and a
:class:`BatchInferenceRunner` that fans many prompts out across a
shared :class:`LLMClient` with bounded concurrency.

:func:`runner_requirements` publishes what a machine needs to run the
engine's remote runners (Python, platform, glibc, CUDA driver, tools).

The :class:`SSHBackend` and :class:`SkyPilotBackend` lazy-import
their SDKs behind the ``[compute]`` extra; the local backend and
the batch runner are dep-free.
"""

from strata_forge.compute.backends import (
    MAX_CONSOLE_CHUNK_BYTES,
    Backend,
    CleanupError,
    LocalBackend,
    SkyPilotBackend,
    SSHBackend,
    SubmitCleanupError,
    safe_workdir_relpath,
)
from strata_forge.compute.batch import BatchInferenceResult, BatchInferenceRunner
from strata_forge.compute.job import ConsoleChunk, Job, JobState, JobStatus
from strata_forge.compute.requirements import (
    RUNNER_REQUIREMENTS,
    RUNNER_REQUIREMENTS_VERSION,
    RunnerRequirements,
    runner_requirements,
)
from strata_forge.compute.serving import (
    ServingEndpoint,
    build_sglang_task,
    build_tgi_task,
    build_vllm_task,
    serving_endpoint,
    wait_for_endpoint,
)
from strata_forge.compute.task import SECRETS_FILE_ENV, SECRETS_FILE_NAME, ResourceSpec, Task

__all__ = [
    "MAX_CONSOLE_CHUNK_BYTES",
    "RUNNER_REQUIREMENTS",
    "RUNNER_REQUIREMENTS_VERSION",
    "SECRETS_FILE_ENV",
    "SECRETS_FILE_NAME",
    "Backend",
    "BatchInferenceResult",
    "BatchInferenceRunner",
    "CleanupError",
    "ConsoleChunk",
    "Job",
    "JobState",
    "JobStatus",
    "LocalBackend",
    "ResourceSpec",
    "RunnerRequirements",
    "SSHBackend",
    "ServingEndpoint",
    "SkyPilotBackend",
    "SubmitCleanupError",
    "Task",
    "build_sglang_task",
    "build_tgi_task",
    "build_vllm_task",
    "runner_requirements",
    "safe_workdir_relpath",
    "serving_endpoint",
    "wait_for_endpoint",
]
