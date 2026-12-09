# Agent rules — strata_forge.compute

`strata_forge.compute` is the remote-compute orchestration layer. It owns
typed task / job / status shapes, a YAML task loader, and a
:class:`Backend` Protocol with concrete in-process, SSH, and
SkyPilot implementations. See
[ADR 0013](../../../docs/architecture/adr/0013-compute-task-and-backend-shapes.md)
for the task-as-data + Protocol design rationale.

## Purpose

- :class:`Task` + :class:`ResourceSpec` — declarative Pydantic
  shapes describing what to run and what hardware it wants.
- YAML loader (``Task.from_yaml``, ``Task.from_yaml_str``,
  ``Task.to_yaml``) for the SkyPilot-task-YAML subset.
- :class:`Job` + :class:`JobStatus` — opaque handle plus a
  five-state lifecycle (``pending``, ``running``, ``succeeded``,
  ``failed``, ``cancelled``).
- :class:`Backend` Protocol — async ``submit`` / ``status`` /
  ``logs`` / ``cancel`` / ``cleanup``.
- :class:`LocalBackend`, :class:`SSHBackend`,
  :class:`SkyPilotBackend` — three concrete backends.
- :class:`BatchInferenceRunner` — concurrency-bounded async
  fan-out over a shared :class:`LLMClient`.
- Serving task builders: :func:`build_vllm_task`,
  :func:`build_tgi_task`, :func:`build_sglang_task` plus the
  :func:`serving_endpoint` async context manager.

## Boundaries

- **Owns:** ``task.py``, ``job.py``, ``backends/`` (local +
  ssh + skypilot), ``batch.py``, ``serving.py``, ``requirements.py``, helper YAML /
  lifecycle utilities.
- **Imports from inside ``forge``:** :mod:`strata_forge.core` (errors,
  ids), :mod:`strata_forge.config` (settings — backends pick up host /
  credentials from there), :mod:`strata_forge.llm` (for the batch
  inference runner's :class:`LLMClient` type).
- **Does NOT import** :mod:`strata_forge.tracing`, :mod:`strata_forge.agents`,
  :mod:`strata_forge.evals`, :mod:`strata_forge.rag`, :mod:`strata_forge.datasets`,
  :mod:`strata_forge.training`. The dependency arrow points downward —
  higher-level modules consume :mod:`strata_forge.compute`, not the
  other way around.
- **External deps:** Pydantic + PyYAML in the core install (both
  already in core). ``asyncssh`` and ``skypilot`` are behind the
  ``[compute]`` extra; both are lazy-imported inside the backend
  constructors so ``import strata_forge.compute`` works without them.

## Public API

The module's ``__init__.py`` re-exports:

- Data shapes: :class:`Task`, :class:`ResourceSpec`,
  :class:`Job`, :class:`JobStatus`, :data:`JobState`.
- Secret delivery names: :data:`SECRETS_FILE_ENV` (the variable
  holding the secrets file's absolute path) and
  :data:`SECRETS_FILE_NAME` (its basename).
- Protocol: :class:`Backend`.
- Errors: :class:`CleanupError` (``cleanup`` ran and the job's
  state survived it; also an ``OSError``) and :class:`SubmitCleanupError` (a failed
  submit left state behind; its ``job`` is the handle to clean).
- Backend implementations: :class:`LocalBackend`,
  :class:`SSHBackend`, :class:`SkyPilotBackend`.
- Batch inference: :class:`BatchInferenceRunner`,
  :class:`BatchInferenceResult`.
- Runner requirements: :func:`runner_requirements`,
  :data:`RUNNER_REQUIREMENTS`, :data:`RUNNER_REQUIREMENTS_VERSION`,
  :class:`RunnerRequirements` (``requirements.py``: what a machine
  needs to run the remote runners, every value derived from
  ``requires-python``, ``uv.lock`` or the source, an underivable floor
  ``None`` with its reason).
- Serving helpers: :func:`build_vllm_task`,
  :func:`build_tgi_task`, :func:`build_sglang_task`,
  :func:`serving_endpoint`, :func:`wait_for_endpoint`,
  :class:`ServingEndpoint`.

Errors raised from this module are :class:`ForgeError` subclasses
or :class:`ValueError` for input validation.

## Internal patterns

- **Tasks are declarative data.** No function decorators, no
  callable-as-task; the task is a frozen Pydantic instance that
  serializes to YAML/JSON. Backends produce :class:`Job` handles
  from :class:`Task` instances; everything else flows through
  those two shapes.
- **Backends own their own scheduling.** :class:`Backend` is a
  thin Protocol; SkyPilot's queue, SSH's PID-file-on-host, and
  the local subprocess dict aren't unified — each backend uses
  whatever's native to its substrate.
- **Lifecycle is mandatory.** Every backend implements every
  method on the Protocol. Methods that don't make sense for a
  backend (e.g. ``cleanup`` on a serverless backend with no
  cleanup work) raise :class:`NotImplementedError` rather than
  silently passing — callers can catch it explicitly.
- **Five canonical states.** ``pending`` / ``running`` /
  ``succeeded`` / ``failed`` / ``cancelled``. Backend-specific
  nuance (SkyPilot's ``SETTING_UP``, SSH's
  process-exists-vs-writers-closed) lands in
  :attr:`JobStatus.message` rather than expanding the state set.
- **Secrets travel beside the task, never in it**
  ([ADR 0019](../../../docs/architecture/adr/0019-secrets-travel-beside-the-task.md)).
  A credential a job needs goes in :attr:`Task.secrets`
  (``SecretStr`` values, excluded from ``model_dump``, ``to_yaml``,
  ``repr`` and YAML loading), never in :attr:`Task.env`, a command
  string, a generated script or :attr:`Job.metadata`. Every backend
  delivers it as a 0600 file in a 0700 directory whose path the job
  finds in ``FORGE_SECRETS_FILE``, writing the bytes through a
  channel no other user can read (SSH stdin; an ``O_EXCL`` local
  write), and removes the file on exit through a trap in an OUTER
  shell, with the task's ``setup`` and ``run`` in a subshell below it
  (``backends.base.secrets_guarded_script``): a ``trap ... EXIT`` the
  task sets would otherwise replace the removal. Only ``run`` is given
  the path. Every backend re-validates the task first
  (``Task.revalidated()``), since ``model_copy`` skips validators. A
  backend with no such channel raises on non-empty ``secrets``
  (SkyPilot does) rather than falling back to the environment.
- **Cleanup is verified.** ``cleanup`` returns only once the job's
  backend-side state is gone (that state may hold its secrets
  file), raises :class:`CleanupError` when the state survived, and
  treats state that is already gone as success. The error names the
  job and an exit status or exception type, never the remote's
  output or the state's contents. A transport failure propagates as
  itself. A backend never forgets a job it could not clean, since a
  retry needs something that still names the state.
- **Frozen tuple-typed collections** as elsewhere in
  :mod:`strata_forge.*` (datasets, evals, agents, rag). Pydantic
  ``frozen=True`` plus ``extra="forbid"``.

## Test expectations

- Unit tests under ``tests/unit/compute/``, one file per source
  module.
- Coverage target: ≥ 90 % line.
- :class:`LocalBackend` is exercised with real subprocesses
  (cheap, deterministic).
- Phase 5.2 backends use ``sys.modules``-injected fake
  ``asyncssh`` / ``sky.api.sdk`` for unit tests; one
  ``@pytest.mark.integration`` test per backend exercises a live
  target.

## Gotchas

- **Don't let backends import each other.** Each
  ``backends/*.py`` is self-contained — adding a feature to SSH
  shouldn't require touching SkyPilot. Shared utility code goes
  in a private ``_helpers.py`` only if at least two backends
  need it.
- **Don't put heavy lifting in the constructor.** Backends are
  often constructed in dependency-injection paths where construction
  must be cheap; defer SDK imports and network calls until first
  use (``_get_client`` pattern).
- **Don't expose the underlying SDK in the public surface.**
  Backends accept SDK clients via an explicit ``client=`` kwarg
  for tests and for users who want to share connections, but the
  return type is always Forge-owned shapes (:class:`Job`,
  :class:`JobStatus`) — never an SDK object.
- **Never put a secret in a command string.** A remote command is
  readable by every user on the host in ``/proc/<pid>/cmdline``
  while it runs; file contents go over the channel's stdin
  (``_run_remote(..., stdin=...)``), never a heredoc.
- **Name the shell in every remote command.** sshd hands a command to
  the account's login shell, which may be fish or tcsh; wrap a script
  in ``_bash`` (``bash -c`` with one ``shlex``-quoted argument) or
  POSIX ``sh -c``. A test sends a whole job lifecycle and refuses any
  other command shape.
- **Never block the event loop in async methods.** Subprocess
  spawning goes through ``asyncio.create_subprocess_exec``;
  ``asyncssh`` is async-native; SkyPilot's sync calls (when
  needed) wrap in ``asyncio.to_thread``.

## When to update this file

- Adding a new backend.
- Adding a new optional dep to ``[compute]``.
- Changing the lifecycle state machine.
- Adding a new top-level public class/function to ``__init__.py``.
- A dependency change that moves a runner requirement, a new
  ``shutil.which`` or ``sudo -n`` program, or a new program in the SSH
  backend's remote scripts: update ``requirements.py`` (and, for the
  SSH scripts, ``backends/ssh.py``'s ``REMOTE_COMMANDS``) in the same
  change. ``tests/unit/compute/test_requirements.py`` enforces exactly
  those: the lockfile-derived values, those two lookups in the source,
  and the remote scripts' programs (string literals with shell syntax,
  and literals passed to ``_run_remote`` / ``_run_remote_bounded`` /
  ``_bash`` directly or through a name assigned in the same function)
  against ``REMOTE_COMMANDS`` against the published ``ssh_backend``
  tools. A command assembled any other way, or a binary run any other way, is
  not caught, so add it by hand.
