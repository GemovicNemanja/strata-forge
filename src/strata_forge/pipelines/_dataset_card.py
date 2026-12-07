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

Patterns follow the Hub's ``data_files`` globs: ``*`` and ``?`` stay inside one path segment, a
``**`` segment matches any number of segments, ``[...]`` is a character class. They are matched
without regular expressions or backtracking (:func:`glob_match`, quadratic at worst), because a
card is third-party text and a crafted pattern must not stall a run; a pattern longer than
``MAX_PATTERN_CHARS`` or with a malformed class is a :class:`CardError`. Pure: text in, text out.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import yaml

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "DATA_EXTENSIONS",
    "MAX_PATTERN_CHARS",
    "CardError",
    "MergedCard",
    "card_parts",
    "check_split_files",
    "glob_match",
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


#: The longest ``data_files`` pattern a card may hold.
MAX_PATTERN_CHARS = 1024

type _Token = str | tuple[bool, tuple[tuple[str, str], ...]] | None
# A segment token: a literal character, a class ``(negated, ranges)``, ``"?"`` as ANY, or ``None``
# for ``*``. ``"?"`` itself is never a literal here: a literal ``?`` cannot appear in a repo path.
_ANY = "?"


def _class(
    text: str, start: int, pattern: str
) -> tuple[tuple[bool, tuple[tuple[str, str], ...]], int]:
    """The class opening at ``text[start]`` (a ``[``) and the index after its ``]``."""
    i = start + 1
    negate = i < len(text) and text[i] in "!^"
    if negate:
        i += 1
    ranges: list[tuple[str, str]] = []
    first = True
    while i < len(text) and (text[i] != "]" or first):
        lo = text[i]
        if i + 2 < len(text) and text[i + 1] == "-" and text[i + 2] != "]":
            hi = text[i + 2]
            if hi < lo:
                msg = f"data_files pattern {pattern!r} has a reversed range"
                raise CardError(msg)
            ranges.append((lo, hi))
            i += 3
        else:
            ranges.append((lo, lo))
            i += 1
        first = False
    if i >= len(text) or not ranges:
        msg = f"data_files pattern {pattern!r} has an unclosed or empty character class"
        raise CardError(msg)
    return (negate, tuple(ranges)), i + 1


def _segment_tokens(text: str, pattern: str) -> list[_Token]:
    tokens: list[_Token] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "*":
            if not tokens or tokens[-1] is not None:
                tokens.append(None)
            i += 1
        elif ch == "?":
            tokens.append(_ANY)
            i += 1
        elif ch == "[":
            klass, i = _class(text, i, pattern)
            tokens.append(klass)
        else:
            tokens.append(ch)
            i += 1
    return tokens


def _token_matches(token: _Token, ch: str) -> bool:
    if token == _ANY:
        return True
    if isinstance(token, tuple):
        negate, ranges = token
        return any(lo <= ch <= hi for lo, hi in ranges) != negate
    return token == ch


def _segment_match(tokens: list[_Token], name: str) -> bool:
    """Wildcard matching of one path segment, greedy with one star mark: no backtracking stack."""
    ti = ni = 0
    star = -1
    mark = 0
    while ni < len(name):
        if ti < len(tokens) and tokens[ti] is not None and _token_matches(tokens[ti], name[ni]):
            ti += 1
            ni += 1
        elif ti < len(tokens) and tokens[ti] is None:
            star = ti
            mark = ni
            ti += 1
        elif star >= 0:
            ti = star + 1
            mark += 1
            ni = mark
        else:
            return False
    while ti < len(tokens) and tokens[ti] is None:
        ti += 1
    return ti == len(tokens)


def _compile(pattern: str) -> list[list[_Token] | None]:
    """A pattern as its segments; ``None`` is a ``**`` segment. Raises :class:`CardError`."""
    if len(pattern) > MAX_PATTERN_CHARS:
        msg = f"a data_files pattern is longer than {MAX_PATTERN_CHARS} characters"
        raise CardError(msg)
    segments: list[list[_Token] | None] = []
    for part in pattern.removeprefix("./").split("/"):
        if part == "**":
            if not segments or segments[-1] is not None:
                segments.append(None)
        else:
            # A `**` inside a segment matches as `*` does: it never crosses a `/`.
            segments.append(_segment_tokens(part, pattern))
    return segments


def glob_match(pattern: str, path: str) -> bool:
    """Whether ``path`` matches the Hub ``data_files`` glob ``pattern``.

    Matched segment by segment over a table of (pattern segment, path segment) positions, so the
    cost is bounded by the product of their lengths whatever the pattern holds. Raises
    :class:`CardError` for a pattern that is too long or has a malformed class.
    """
    segments = _compile(pattern)
    names = path.split("/")
    # reach[j]: the pattern's first i segments can match the path's first j segments.
    reach = [True] + [False] * len(names)
    for segment in segments:
        nxt = [False] * (len(names) + 1)
        if segment is None:
            seen = False
            for j in range(len(names) + 1):
                seen = seen or reach[j]
                nxt[j] = seen
        else:
            for j in range(len(names)):
                if reach[j] and _segment_match(segment, names[j]):
                    nxt[j + 1] = True
        reach = nxt
    return reach[len(names)]


def card_parts(text: str | None) -> tuple[dict[str, Any], str]:
    """The card's YAML front matter (``{}`` when it has none) and the body after it."""
    if not text:
        return {}, ""
    text = text.removeprefix("\ufeff")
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
    return any(glob_match(p, path) for p in patterns)


def check_split_files(
    card: str | None, config: str | None, split: str, files: list[str]
) -> str | None:
    """Why ``files`` are not exactly files of ``split`` at this commit, or ``None`` when they are.

    With ``configs`` in the card, every file must match a ``data_files`` pattern of ``split`` in
    the chosen config (``config``, else the one marked default, else ``default``, else the only
    one) and no pattern of another split there. With none, every file must be a Hub-named shard
    of ``split`` at its full path: ``data/<split>-NNNNN-of-NNNNN.parquet``.
    """
    try:
        return _split_problem(card, config, split, files)
    except CardError as exc:
        return str(exc)


def _split_problem(
    card: str | None, config: str | None, split: str, files: list[str]
) -> str | None:
    meta, _ = card_parts(card)
    configs = _configs(meta)
    if configs is None:
        named = shard_regex(split)
        stray = [f for f in files if not named.fullmatch(f)]
        if stray:
            return (
                f"{len(stray)} file(s) are not shards of split {split!r} "
                f"(data/{split}-NNNNN-of-NNNNN.parquet), and the card lists no data_files"
            )
        return None
    chosen = _pick(configs, config)
    if chosen is None:
        return f"the dataset card has no config {config or 'marked default'}"
    entries = _entries(chosen)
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


@dataclass(frozen=True, slots=True)
class MergedCard:
    """The card a save commits, and the config its split was written into."""

    text: str
    config: str


def merge_card(
    card: str | None,
    existing: list[str],
    split: str,
    shards: list[str],
    owned: list[str],
    body: str,
    *,
    read: Sequence[tuple[str | None, str]],
) -> MergedCard:
    """The card after this save: ``split`` listed by its exact ``shards``, everything else kept.

    ``existing`` are the repo's paths at the parent commit, ``owned`` every path the save
    writes, and ``read`` the ``(config, split)`` pairs the save read from this repo at that
    commit. The split is written into the card's default config: the config marked ``default``,
    else the one named ``default``, else the only config, else a new ``default`` config. With no
    ``configs`` in the card, the repo's other splits are listed from their Hub-named shards, and
    any other data-like file is refused, since the Hub would have read it under a naming rule this
    save would turn off.

    Refused, so that no other split's content changes and nothing is overwritten unseen:

    - ``split`` already exists (in the default config, or as Hub-named shards) and the save did
      not read that split THROUGH that config: reading ``train`` of another config (``raw``,
      say) grants nothing over the default config's ``train``;
    - another split or config would read a path the save writes, or lists a file it deletes
      (this split's previous Hub-named shards).

    ``body`` is used only for a new card.
    """
    meta, old_body = card_parts(card)
    configs = _configs(meta)
    described = configs is not None
    previous = shard_regex(split)
    deleted = [p for p in existing if previous.fullmatch(p) and p not in owned]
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
    current = _entries(target) if target.get("data_files") is not None else []
    exists = (
        any(name == split for name, _ in current)
        or bool(deleted)
        or any(p in owned for p in existing if previous.fullmatch(p))
    )
    # A source config resolves as check_split_files resolved it: through the card's configs, or,
    # with none, to the one config the Hub then exposes, `default`.
    read_here = any(
        name == split and (_pick(configs, cfg) is target if described else cfg in {None, "default"})
        for cfg, name in read
    )
    if exists and not read_here:
        msg = (
            f"split {split!r} already exists in this repo and the save did not read it; "
            "save it under a new split name, or read that split to replace it"
        )
        raise CardError(msg)
    touched = [*owned, *deleted]
    for config in configs:
        for name, patterns in _entries(config) if config.get("data_files") is not None else []:
            if config is target and name == split:
                continue
            caught = [p for p in touched if _matches(p, patterns)]
            if caught:
                msg = (
                    f"split {name!r} of config {config.get('config_name')!r} reads "
                    f"{caught[0]}, which this save writes or deletes"
                )
                raise CardError(msg)
    rebuilt = [
        {"split": name, "path": patterns[0] if len(patterns) == 1 else patterns}
        for name, patterns in current
        if name != split
    ]
    rebuilt.append({"split": split, "path": list(shards)})
    target["data_files"] = rebuilt
    header = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True, width=1000)
    name = target.get("config_name")
    return MergedCard(
        text=f"---\n{header}---\n{old_body if card else body}",
        config=name if isinstance(name, str) else "default",
    )
