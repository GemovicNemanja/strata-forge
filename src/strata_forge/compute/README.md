# strata_forge.compute

Remote compute orchestration. The module ships typed `Task` /
`ResourceSpec` / `Job` / `JobStatus` shapes, a YAML task loader for
the SkyPilot-task-YAML subset, a `Backend` Protocol that every
implementation satisfies, and an in-process `LocalBackend` for
tests and ad-hoc local runs.

The SSH and SkyPilot backends sit behind the lazy `[compute]` extra,
alongside a batch inference runner that consumes any `Backend`, and
vLLM / TGI / SGLang serving adapters that present as
`strata_forge.llm` `openai_compat` providers. The training runners
(SFT, DPO/ORPO/KTO, PEFT/LoRA/QLoRA) live under
`strata_forge.training`.

Credentials a job needs travel beside the task, never in it:
`Task.secrets` holds them as `SecretStr` values that are never
serialised, rendered or logged, and every backend delivers them as a
private file the job finds through `FORGE_SECRETS_FILE`, never as an
environment variable or on a command line. A backend with no private
channel (SkyPilot) refuses a task that carries secrets.

Cleanup is verified: `cleanup` returns only once a job's backend-side
state (its remote workdir, and any secrets file left in it) is gone,
raises `CleanupError` when that state survived, and treats state that
is already gone as success, so an orchestrator can retry it until it
succeeds.

A model server holds no credential at all: the batch-inference runner
downloads the model's safetensors weights, configs and tokenizer files
itself, with the run's own token, and serves that local snapshot with
the Hub switched off. `build_vllm_task(served_model_name=...)` keeps
the served model addressable by its Hub id.

`runner_requirements()` publishes what a machine needs to run the
remote runners: Python, platform and glibc, the CUDA major and NVIDIA
driver floor of the pinned torch, and the binaries the engine runs. A
floor nothing in the package determines (free disk, GPU compute
capability) is published as unknown with its reason.

See [ADR 0013](../../../docs/architecture/adr/0013-compute-task-and-backend-shapes.md)
for the task-as-data + Protocol design rationale,
[ADR 0019](../../../docs/architecture/adr/0019-secrets-travel-beside-the-task.md)
for secret delivery, and `docs/roadmap.md` for the current status.
