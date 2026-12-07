# `strata_forge.datasets` — typed dataset shapes, versioning, and pluggable backends

`strata_forge.datasets` is the dataset layer the eval runner consumes. It
ships a small core of typed Pydantic models, content-hash versioning,
an abstract `DatasetStore` plus two concrete backends, and a
bidirectional bridge to Hugging Face Datasets. Two synthetic-data
helpers built on `strata_forge.llm` round out the surface. See
[ADR 0009](../architecture/adr/0009-datasets-langfuse-canonical-hf-exchange.md)
for the canonical-store + exchange-format decision.

Five integration points ship:

- `Dataset` / `DatasetItem` — frozen Pydantic models with
  content-hash IDs and tuple-typed item collections (structural
  immutability).
- `dataset_version` / `diff` / `DatasetDelta` — versioning by
  canonical content hash plus a partition into
  added / removed / unchanged.
- `DatasetStore` (abstract) + `InMemoryDatasetStore` /
  `LangfuseDatasetStore` — pluggable persistence with content-hash
  versioning on both backends.
- `to_hf_dataset` / `from_hf_dataset` — bidirectional Hugging Face
  Datasets bridge (lazy import behind the `[hf]` extra).
- `self_instruct` / `distill` — async synthetic-data helpers built
  on `LLMClient`.

Module rules: [`src/strata_forge/datasets/CLAUDE.md`](../../src/strata_forge/datasets/CLAUDE.md).
Source: [`src/strata_forge/datasets/`](../../src/strata_forge/datasets/).

---

## Contents

- [Quickstart](#quickstart)
- [Data shapes](#data-shapes)
- [Versioning and diffing](#versioning-and-diffing)
- [Stores](#stores)
- [The Hugging Face bridge](#the-hugging-face-bridge)
- [Synthetic-data primitives](#synthetic-data-primitives)
- [Dataset recipes](#dataset-recipes)
- [Read-only SQL](#read-only-sql)
- [Lazy-import contract](#lazy-import-contract)
- [Troubleshooting](#troubleshooting)

---

## Quickstart

```python
import asyncio
from strata_forge.datasets import (
    Dataset,
    DatasetItem,
    InMemoryDatasetStore,
    dataset_version,
    diff,
)

async def main() -> None:
    items = (
        DatasetItem.from_input(
            {"question": "What is the capital of France?"},
            expected_output="Paris",
        ),
        DatasetItem.from_input(
            {"question": "What is 2 + 2?"},
            expected_output="4",
        ),
    )
    ds = Dataset(name="trivia", items=items)

    store = InMemoryDatasetStore()
    version = await store.put(ds)          # content-hash
    retrieved = await store.get("trivia")   # latest
    assert retrieved == ds

asyncio.run(main())
```

End-to-end demos:

- [`examples/17_dataset_basics.py`](../../examples/17_dataset_basics.py)
  — schema, store, versioning, diff.
- [`examples/18_dataset_hf_bridge.py`](../../examples/18_dataset_hf_bridge.py)
  — Forge ↔ Hugging Face Datasets round-trip.
- [`examples/19_dataset_synthetic.py`](../../examples/19_dataset_synthetic.py)
  — `self_instruct` + `distill` against a real LLM.

---

## Data shapes

Both models are Pydantic v2 with `frozen=True` and
`extra="forbid"` — wire shapes are stable, attribute reassignment
raises `pydantic.ValidationError`.

### `DatasetItem`

```python
class DatasetItem(BaseModel):
    id: str
    input: dict[str, Any]
    expected_output: Any | None = None
    metadata: dict[str, Any] = Field(default={})
```

Construct directly with an explicit `id`, or via
`DatasetItem.from_input(...)` which derives a SHA-256 content hash
from `input + expected_output`. The hash **excludes** `metadata` so
re-annotating an item (tier tags, source provenance, …) doesn't
invalidate its ID.

```python
a = DatasetItem.from_input({"q": "hi"}, expected_output="hello")
b = DatasetItem.from_input({"q": "hi"}, expected_output="hello",
                            metadata={"tier": "easy"})
assert a.id == b.id  # metadata doesn't change the ID
```

### `Dataset`

```python
class Dataset(BaseModel):
    name: str = Field(min_length=1)
    items: tuple[DatasetItem, ...] = ()
    description: str = ""
    metadata: dict[str, Any] = Field(default={})
```

Item collections are `tuple[...]`, not `list[...]` — Pydantic's
`frozen=True` only prevents attribute reassignment; a tuple field
also prevents in-place `.append` mutation through the attribute.
Construction fails with `strata_forge.core.errors.ValidationError` when two
items share an `id`.

---

## Versioning and diffing

A dataset's version is the SHA-256 of its canonical content:

```python
from strata_forge.datasets import dataset_version

version = dataset_version(ds)  # hashes name + sorted item IDs + metadata
```

The hash **excludes** `description` (free-form prose) and per-item
`metadata` (re-tagging items shouldn't invalidate cached eval
results). Two structurally-identical datasets produce the same
version regardless of how they were assembled — natural
deduplication.

`diff(old, new)` returns a `DatasetDelta` partitioning items by ID:

```python
from strata_forge.datasets import diff

delta = diff(v1, v2)
print(f"added: {len(delta.added)}, removed: {len(delta.removed)}")
print(f"unchanged: {len(delta.unchanged)}")  # carries the NEW item (any metadata updates visible)
if delta.is_empty:
    ...  # no IDs added or removed; metadata may still have changed
```

---

## Stores

Both backends implement the same async ABC:

```python
class DatasetStore(ABC):
    async def get(self, name: str, version: str | None = None) -> Dataset: ...
    async def put(self, dataset: Dataset) -> str: ...
    async def versions(self, name: str) -> list[str]: ...           # newest first
    async def list_names(self) -> list[str]: ...                     # sorted
    async def delete(self, name: str, version: str | None = None) -> None: ...
```

`get(version=None)` returns the latest version. `delete(version=None)`
removes every version of the name. Deleting an unknown name is a
no-op; deleting a known name with an unknown version raises
`DatasetNotFoundError`.

### `InMemoryDatasetStore`

Dict-backed, content-hash versioning, natural dedup. Good for
tests, notebooks, and prototyping.

```python
from strata_forge.datasets import InMemoryDatasetStore

store = InMemoryDatasetStore()
v = await store.put(ds)
again = await store.put(ds)
assert v == again  # identical content -> same version
```

### `LangfuseDatasetStore`

Persists into Langfuse Datasets. Each Forge version is a distinct
Langfuse dataset named `{forge_name}__v{version}` — visible in the
Langfuse UI and addressable via the Langfuse SDK without
out-of-band bookkeeping.

```python
from strata_forge.datasets import LangfuseDatasetStore

# Uses LANGFUSE_HOST / LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY by default.
store = LangfuseDatasetStore()

# Or inject an already-built client (useful for tests, or when sharing
# the Langfuse client with strata_forge.tracing).
store = LangfuseDatasetStore(client=my_langfuse_client)
```

The Langfuse SDK is sync; the store wraps every call in
`asyncio.to_thread` to keep the public surface async-only. Requires
the `[langfuse]` extra:

```
pip install 'ai-forge[langfuse]'
```

Importing `strata_forge.datasets.stores.langfuse` works without the extra —
the `ImportError` surfaces only when a caller actually constructs
the store and triggers the lazy SDK import.

---

## The Hugging Face bridge

```python
from strata_forge.datasets import to_hf_dataset, from_hf_dataset

hf_ds = to_hf_dataset(forge_dataset)
# ... ship to HF Hub, write to parquet, hand to the training pipeline ...

# Ingest any HF Dataset back:
forge_ds = from_hf_dataset(
    hf_ds,
    name="my-set",
    description="optional",
    metadata={"source": "hf-hub"},
    # Custom column names for non-Forge HF datasets:
    id_column="uuid",
    input_column="prompt",
    expected_output_column="answer",
    metadata_column=None,  # ignore even if a 'metadata' column exists
)
```

`to_hf_dataset` produces an HF `Dataset` with four columns —
`id`, `input`, `expected_output`, `metadata` — and stashes the
Forge-level `name` / `description` on `Dataset.info`.

`from_hf_dataset` does the inverse. Rows without an `id_column`
value (missing column OR per-row `None`) get content-hash IDs via
`DatasetItem.from_input`.

Requires the `[hf]` extra: `pip install 'ai-forge[hf]'`. Importing
`strata_forge.datasets.hf_bridge` works without it; the `ImportError`
surfaces only when a caller invokes `to_hf_dataset`.

---

## Synthetic-data primitives

Both helpers are pure async functions that return a fresh `Dataset` —
no mutation of inputs.

### `self_instruct`

Generates new items from seed examples by prompting the LLM with
the seeds and an instruction. Batches generation via
`LLMClient.complete_structured` against a `SelfInstructBatch`
wrapper schema, dedupes by content-hash ID against seeds + prior
batches, and bails out early when a whole batch yields no novel
items. Capped by `max_attempts`.

```python
from strata_forge.datasets import self_instruct
from strata_forge.llm.client import LLMClient

client = LLMClient(model="claude-opus-4-7", provider="anthropic")
new_items = await self_instruct(
    seeds=existing_dataset,
    instructions="produce one-fact trivia Q&A items in the same shape",
    n=50,
    client=client,
    name="trivia-synth",
    batch_size=10,
    temperature=0.9,
)
```

### `distill`

Runs a teacher LLM over each item's input to populate
`expected_output`. Concurrency-bounded via an `asyncio.Semaphore`;
preserves input order. `skip_existing=True` (default) means items
that already carry a non-`None` `expected_output` pass through
unchanged.

```python
from strata_forge.datasets import distill

labeled = await distill(
    inputs=unlabeled_dataset,
    teacher=client,
    name="labeled-set",
    concurrency=5,
    skip_existing=True,
)
```

---

## Dataset recipes

`strata_forge.datasets.recipe` is a declarative, versioned record that turns pinned source
datasets into a new one (`schema` `strata.dataset_recipe/v1`). A `Recipe` names its `sources`
(each a Hub dataset repo at a full 40-character `revision`, one `config` and one `split`, an
optional column list, and optionally the id of the project dataset version it came from). A
`split` is one split name with at most a `[start:end]` row slice (`train`, `train[0:5000]`),
parsed with the split-syntax parser in `pipelines/_split_overlap.py` (`parse_single_split`); `+`
combinations, percent and negative slices and roundings are refused and an ordered list
of `steps` over one working table:

| Step | What it does |
|---|---|
| `load` | Starts the table from a source. Always the first step, and only the first. |
| `concat` | Appends another source's rows; columns are the union, a missing one is null. |
| `join` | Matches another source's rows on key columns (`inner` or `left`, SQL semantics: a null key matches nothing, one row per match). Right-side columns that clash take `suffix`. |
| `filter` | Keeps rows meeting `all` or `any` of its conditions (`eq`, `ne`, `lt`, `le`, `gt`, `ge`, `in`, `not_in`, `contains`, `is_null`, `not_null`). A null meets only `is_null`; a boolean equals only a boolean. |
| `map_columns` | Derives columns (`templates` filling `{column}` from the same row, `constants`), then `select`s, then `rename`s. |
| `dedupe` | Keeps the first row of each key (`exact`, or `casefold_whitespace` for text). |
| `split` | Assigns output splits: a `seed`ed shuffle cut by `ratios` (largest-remainder, so the counts are exact), per stratum when `stratify_by` names a column. The last step when present; otherwise the output is one split, `default_split` (`train`). |
| `synthesize` | Generates candidates from the first `max_seed_rows` rows with a pinned model (`model_id` + 40-character `model_revision`): `n` requests per row, request `j` of row `i` seeded `seed + i*n + j`, the `prompt_template` filled from the row, and the output held to `output_schema` (sent as guided JSON). `output_columns` maps its keys to columns and `keep_columns` copies seed columns; `replace` (default) or `append`. |

**Row ids and exclusions.** A source row's id is `<source>:<index>` in its pinned split, a joined
row's `<left>+<right>`, a generated row's `gen:<seed row id>:<sample>`. Every row a step drops is an
`Exclusion` (`filtered`, `no_join_match`, `duplicate_of:<kept row id>`, `generation_failed`,
`invalid_output`) and every step a `StepCount` (rows in and out, excluded, generated), so a
materialized version states what it left out. Output records carry the recipe's columns and three
engine columns: `_row_id`, `_synthetic` (true for every generated row) and `_seed_row_id`.

**Rules the engine enforces.** Held-out data never reaches generation and is never relabelled as
training data. `split_class(name)` classifies a split's name by normalized tokens (NFKC-normalized,
case-folded, cut at non-word characters, case changes and letter/digit boundaries): `held_out` when
any token signals
test, validation, dev, eval or held-out (`private_test`, `public_test`, `held_out`, `hold-out`,
`devSet`, `testset`, even `train_test`, and full-width or superscript spellings, which NFKC reads
as ASCII), then `ambiguous` when any token is still not ASCII (another script's word for test, a
non-ASCII digit), `train` when a training token is accompanied only by ASCII version numbers
(`train`, `train_v2`), and `ambiguous` otherwise. Only the sources a step reads
count (`Recipe.used_sources`):

- a recipe that generates reads `train` sources only; an ambiguous name is refused like a held-out
  one, and each `synthesize` step re-checks every seed row's origin;
- a recipe that reads any source not classified `train` must name every output split
  (`Recipe.output_splits`) as held out, so a later recipe cannot read its output as training data.
  `Recipe.holdout_sources` lists those sources for the run's records.

A table past `row_cap` rows, or whose rows would take more than `byte_cap` bytes of memory (the
values' estimated size times `MEMORY_FACTOR`, 7, set above the 1.5x to 6.3x measured with
`tracemalloc`), is refused, never truncated, and both are checked while a source loads and while a join grows, so a
many-to-many join stops at the cap rather than after it. A recipe's text is bounded: templates
20,000 characters, string constants and condition values 10,000, condition lists 1,000 values,
the whole canonical document `MAX_RECIPE_BYTES` (256 KiB), and a `synthesize` step's
`output_schema` must pass the guided-JSON schema check. Column errors name the step, never row
content.

**Execution.** `execute(recipe, read, generate=None, row_cap=1_000_000, byte_cap=2 GiB)`: `read(source)` returns
the pinned split's rows (the caller reads the commit), and `generate(step, requests)` runs a
synthesize step's `GenerationRequest`s in order, one `GenerationResult` each. The module loads no
model and opens no file.

**Review.** `profile_table` (per column rows, nulls, distinct, numeric min / mean / max, top values)
and `diff_tables` (rows added, removed and changed by row id, columns added and removed).

**Revisions.** `recipe_sha256(recipe)` hashes the canonical JSON (`recipe.canonical()`), so a
control plane can record exactly which recipe produced a version. The golden fixture
`tests/unit/datasets/recipe_golden.json` is the contract the app's browser preview is tested
against: a semantic change regenerates it (`STRATA_WRITE_GOLDEN=1`) in the same change.

## Read-only SQL

`strata_forge.datasets.readonly_sql.validate_read_only_sql(sql, sources)` decides, without running
anything, whether a statement is ONE read-only DuckDB query that reads only the relations named in
`sources` (plain lowercase names; default `{"dataset"}`) and the CTEs it defines. It returns the
reason it is not, or `None`. It is a port of the Strata web app's browser validator, rule for rule,
plus two rules the app does not have yet: `error()` and `PIVOT` / `UNPIVOT` are refused, because a
saved result's error messages and column names leave the user's machine. The rules:

- tokens follow DuckDB's lexer (plain, `E''` and dollar-quoted strings, quoted identifiers, `--`
  and nesting `/* */` comments); anything unterminated, any control character other than tab,
  newline, carriage return and form feed, and any non-ASCII character outside quotes is refused;
- one statement opening with `SELECT`, `WITH` or `SUMMARIZE`, at most one trailing `;`;
- no call to a file, URL, settings or catalog function (`read_parquet`, `read_csv`, `glob`,
  `query`, `getenv`, `current_setting`, `error`, `duckdb_*`, `pragma_*`, ...), and no write, DDL
  or session verb anywhere (`INSERT`, `COPY`, `ATTACH`, `INSTALL`, `LOAD`, `PRAGMA`, `SET`, ...),
  nor `PIVOT` / `UNPIVOT`: a column with such a name is double-quoted;
- every table source is a subquery, an allowed name or a CTE in scope, never a string literal
  (DuckDB reads `FROM 'x.parquet'` as that file), a table function, a qualified name or a catalog
  object.

`is_relation_name` says whether a name may be offered as a source. The
[dataset save runner](compute.md#dataset-save-runner-dataset_save_runner) runs a statement this
accepts on an engine that is locked down as well.

## Lazy-import contract

`import strata_forge.datasets` works without `[langfuse]` or `[hf]`
installed. Both SDKs are imported lazily inside the functions that
need them; the `ImportError` surfaces only when a caller actually
constructs a `LangfuseDatasetStore` or invokes `to_hf_dataset`.

The error message names the missing extra so the fix is obvious:

```
ImportError: The [hf] extra is required for hf_bridge.
Install it with: pip install 'ai-forge[hf]'.
```

---

## Troubleshooting

- **"`Langfuse is not configured`"**: the `LangfuseDatasetStore`
  needs `LANGFUSE_HOST`, `LANGFUSE_PUBLIC_KEY`, and
  `LANGFUSE_SECRET_KEY`. Either set them in `.env` / process env, or
  pass an explicit `client=...` to the constructor.
- **Same dataset content, different versions**: check that you
  aren't perturbing `metadata` at the dataset level (per-item
  metadata is fine — only dataset-level `metadata` enters the hash).
- **`DatasetNotFoundError` on `delete`**: deleting an unknown
  *name* is a no-op; deleting a known name with an unknown
  *version* raises. Drop the `version=` argument to remove every
  version of the name.
- **`self_instruct` returns fewer items than `n`**: the LLM ran out
  of novel patterns within `max_attempts`. Increase `max_attempts`,
  raise `temperature`, or supply more diverse seeds.
- **`distill` raises**: the teacher's `LLMClient.complete` exception
  propagates verbatim. Inspect via `strata_forge.llm.errors` —
  `ProviderError` subclasses tell you exactly what failed.
