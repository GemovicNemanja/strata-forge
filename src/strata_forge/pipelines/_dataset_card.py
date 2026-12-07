"""Read and update the ``configs`` / ``data_files`` block of a Hub dataset card, exactly.

A dataset save needs two things from a card, and gets both wrong only by reading a repo's files
in a way the Hub would not:

- **Which split a file belongs to** (:func:`check_split_files`). A source declares its split, and
  the held-out rule trusts that label, so every file a source lists must be one the card's
  ``data_files`` give to that split at the pinned commit, and no other split; with no ``configs``
  in the card, the Hub's own shard naming (``<split>-NNNNN-of-NNNNN.parquet``) is the rule.
- **A card that adds one split and keeps every other** (:func:`merge_card`). A save writes one
  split into a repo that may hold others; the card's YAML is merged rather than replaced, the new
  split is listed by its exact file paths, and a merge that would make any other split or config
  read the save's files (or that cannot tell what the repo's other files are) is refused.

Patterns follow the Hub's ``data_files`` globs: ``*`` and ``?`` stay inside one path segment,
``**`` crosses segments, ``[...]`` is a character class. Pure: text in, text out.
"""

from __future__ import annotations

import re
from typing import Any, cast

import yaml

__all__ = [
    "DATA_EXTENSIONS",
    "CardError",
    "card_parts",
    "check_split_files",
    "glob_regex",
    "merge_card",
    "shard_regex",
]

#: File extensions the Hub's loaders read as data when a card names no ``data_files``.
DATA_EXTENSIONS = frozenset(
    {
        ".parquet",
        ".arrow",
        ".csv",
        ".tsv",
        ".json",
        ".jsonl",
        ".ndjson",
        ".txt",
        ".xml",
        ".zip",
        ".tar",
        ".gz",
        ".xz",
        ".zst",
        ".bz2",
        ".h5",
        ".hdf5",
        ".npz",
        ".wav",
        ".mp3",
        ".flac",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".pdf",
        ".lance",
    }
)
_FRONT = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)
_HUB_SHARD = re.compile(r"^data/(?P<split>.+)-\d{5}-of-\d{5}\.parquet$")
#: Paths a save owns besides its shards, never data to the Hub's loaders once a card lists files.
_PROVENANCE_PREFIX = "saves/"


class CardError(ValueError):
    """A card or layout the save cannot read or update exactly; the message says why."""


def shard_regex(split: str) -> re.Pattern[str]:
    """Exactly the Hub-named shards of ``split`` under ``data/``, and nothing of another split."""
    return re.compile(rf"data/{re.escape(split)}-\d{{5}}-of-\d{{5}}\.parquet")


def glob_regex(pattern: str) -> re.Pattern[str]:
    """A Hub ``data_files`` glob as an anchored regex over repo paths."""
    text = pattern.removeprefix("./")
    out: list[str] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if text.startswith("**", i):
            out.append(".*")
            i += 2
            if i < len(text) and text[i] == "/":
                out[-1] = "(?:.*/)?"
                i += 1
            continue
        if ch == "*":
            out.append("[^/]*")
        elif ch == "?":
            out.append("[^/]")
        elif ch == "[":
            close = text.find("]", i + 1)
            if close < 0:
                out.append(re.escape(ch))
            else:
                body = text[i + 1 : close]
                negate = body.startswith("!")
                body = body[1:] if negate else body
                out.append("[" + ("^" if negate else "") + body.replace("\\", "\\\\") + "]")
                i = close
        else:
            out.append(re.escape(ch))
        i += 1
    return re.compile("".join(out))


def card_parts(text: str | None) -> tuple[dict[str, Any], str]:
    """The card's YAML front matter (``{}`` when it has none) and the body after it."""
    if not text:
        return {}, ""
    found = _FRONT.match(text)
    if found is None:
        return {}, text
    try:
        meta: object = yaml.safe_load(found.group(1))
    except yaml.YAMLError as exc:
        msg = "the dataset card's YAML header does not parse"
        raise CardError(msg) from exc
    if meta is None:
        meta = {}
    if not isinstance(meta, dict):
        msg = "the dataset card's YAML header is not a mapping"
        raise CardError(msg)
    return cast("dict[str, Any]", meta), text[found.end() :]


def _configs(meta: dict[str, Any]) -> list[dict[str, Any]] | None:
    raw = meta.get("configs")
    if raw is None:
        return None
    if not isinstance(raw, list) or not all(isinstance(c, dict) for c in cast("list[Any]", raw)):
        msg = "the dataset card's configs is not a list of configs"
        raise CardError(msg)
    return cast("list[dict[str, Any]]", raw)


def _entries(config: dict[str, Any]) -> list[tuple[str, list[str]]]:
    """A config's ``data_files`` as ``(split, patterns)`` pairs, in the card's order."""
    raw: object = config.get("data_files")
    if isinstance(raw, str):
        return [("train", [raw])]
    if not isinstance(raw, list):
        msg = (
            f"config {config.get('config_name')!r} has data_files in a shape this save cannot read"
        )
        raise CardError(msg)
    items = cast("list[Any]", raw)
    if not items:
        return []
    if all(isinstance(p, str) for p in items):
        return [("train", cast("list[str]", items))]
    pairs: list[tuple[str, list[str]]] = []
    for item in items:
        if not isinstance(item, dict):
            msg = f"config {config.get('config_name')!r} mixes data_files shapes"
            raise CardError(msg)
        entry = cast("dict[str, Any]", item)
        split, path = entry.get("split"), entry.get("path")
        paths = [path] if isinstance(path, str) else path
        if (
            not isinstance(split, str)
            or not isinstance(paths, list)
            or not all(isinstance(p, str) for p in cast("list[Any]", paths))
        ):
            msg = (
                f"config {config.get('config_name')!r} has a data_files entry this save cannot read"
            )
            raise CardError(msg)
        pairs.append((split, cast("list[str]", paths)))
    return pairs


def _pick(configs: list[dict[str, Any]], name: str | None) -> dict[str, Any] | None:
    if name is not None:
        return next((c for c in configs if c.get("config_name") == name), None)
    marked = [c for c in configs if c.get("default") is True]
    if marked:
        return marked[0]
    named = next((c for c in configs if c.get("config_name") == "default"), None)
    if named is not None:
        return named
    return configs[0] if len(configs) == 1 else None


def _matches(path: str, patterns: list[str]) -> bool:
    return any(glob_regex(p).fullmatch(path) for p in patterns)


def check_split_files(
    card: str | None, config: str | None, split: str, files: list[str]
) -> str | None:
    """Why ``files`` are not exactly files of ``split`` at this commit, or ``None`` when they are.

    With ``configs`` in the card, every file must match a ``data_files`` pattern of ``split`` in
    the chosen config (``config``, else the one marked default, else ``default``, else the only
    one) and no pattern of another split there. With none, every file must be named as the Hub
    names a shard of ``split``: ``<split>-NNNNN-of-NNNNN.parquet``.
    """
    try:
        meta, _ = card_parts(card)
        configs = _configs(meta)
    except CardError as exc:
        return str(exc)
    if configs is None:
        named = re.compile(rf"{re.escape(split)}-\d{{5}}-of-\d{{5}}\.parquet")
        stray = [f for f in files if not named.fullmatch(f.rsplit("/", 1)[-1])]
        if stray:
            return (
                f"{len(stray)} file(s) are not named as shards of split {split!r} "
                f"({split}-NNNNN-of-NNNNN.parquet), and the card lists no data_files"
            )
        return None
    chosen = _pick(configs, config)
    if chosen is None:
        return f"the dataset card has no config {config or 'marked default'}"
    try:
        entries = _entries(chosen)
    except CardError as exc:
        return str(exc)
    own = [p for s, ps in entries if s == split for p in ps]
    if not own:
        return f"the dataset card lists no data_files for split {split!r}"
    others = [p for s, ps in entries if s != split for p in ps]
    stray = [f for f in files if not _matches(f, own)]
    if stray:
        return f"{len(stray)} file(s) are not data_files of split {split!r} in the card"
    shared = [f for f in files if _matches(f, others)]
    if shared:
        return f"{len(shared)} file(s) are data_files of another split in the card as well"
    return None


def _data_like(path: str) -> bool:
    name = path.rsplit("/", 1)[-1].lower()
    return any(name.endswith(ext) for ext in DATA_EXTENSIONS)


def merge_card(
    card: str | None,
    existing: list[str],
    split: str,
    shards: list[str],
    owned: list[str],
    body: str,
) -> str:
    """The card after this save: ``split`` listed by its exact ``shards``, everything else kept.

    ``existing`` are the repo's paths at the parent commit and ``owned`` every path the save
    writes. With ``configs`` in the card, the default config's entry for ``split`` is replaced;
    with none, the repo's other splits are listed from their Hub-named shards, and any other
    data-like file is refused, since the Hub would have read it under a naming rule this save
    would turn off. Any other split or config whose patterns would match a path the save writes
    is refused, so no other split's content changes. ``body`` is used only for a new card.
    """
    meta, old_body = card_parts(card)
    configs = _configs(meta)
    previous = shard_regex(split)
    kept = [p for p in existing if not previous.fullmatch(p)]
    if configs is None:
        listed: dict[str, list[str]] = {}
        for path in kept:
            if path.startswith(_PROVENANCE_PREFIX) or path in {"README.md", ".gitattributes"}:
                continue
            found = _HUB_SHARD.match(path)
            if found is not None:
                listed.setdefault(found.group("split"), []).append(path)
            elif _data_like(path):
                msg = (
                    f"the repo holds data files its card does not describe ({path}); add "
                    "configs with data_files to its card before saving into it"
                )
                raise CardError(msg)
        entries: list[dict[str, Any]] = [
            {"split": name, "path": sorted(paths)} for name, paths in listed.items()
        ]
        configs = [{"config_name": "default", "data_files": cast("list[Any]", entries)}]
        meta["configs"] = configs
    picked = _pick(configs, None)
    target: dict[str, Any] = (
        picked if picked is not None else {"config_name": "default", "data_files": []}
    )
    if picked is None:
        configs.append(target)
    for config in configs:
        for name, patterns in _entries(config) if config.get("data_files") is not None else []:
            if config is target and name == split:
                continue
            caught = [p for p in owned if _matches(p, patterns)]
            if caught:
                msg = (
                    f"split {name!r} of config {config.get('config_name')!r} would also read "
                    f"{caught[0]}; this save would change it"
                )
                raise CardError(msg)
    rebuilt = [
        {"split": name, "path": patterns[0] if len(patterns) == 1 else patterns}
        for name, patterns in (_entries(target) if target.get("data_files") is not None else [])
        if name != split
    ]
    rebuilt.append({"split": split, "path": list(shards)})
    target["data_files"] = rebuilt
    header = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True, width=1000)
    return f"---\n{header}---\n{old_body if card else body}"
