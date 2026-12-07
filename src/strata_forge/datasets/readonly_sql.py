"""Validate a SQL statement as one read-only DuckDB query over named relations only.

A dataset save runs a statement a person wrote against pinned Parquet views. This module decides,
without running anything, whether the text is a single read-only query that reads nothing but the
views it is given (and the CTEs it defines itself). The engine is locked down as well (the dataset
save runner switches external access off and locks the configuration before the statement runs);
this check is what keeps a statement from even reaching the engine when it names a file, a URL, a
catalog object or a write.

The rules, over a token stream rather than regex-stripped text:

- **Tokens** follow DuckDB's lexer: ``'text'`` (``''`` escapes), ``E'text'`` (backslash escapes),
  ``"ident"`` (``""`` escapes), ``$$text$$`` / ``$tag$text$tag$``, ``--`` line comments and
  NESTING ``/* */`` block comments. Anything unterminated is refused. Control characters other
  than tab, newline, carriage return and form feed are refused anywhere, and outside quotes and
  comments only ASCII is accepted (DuckDB lexes bytes, so a Unicode space could split a word
  differently for the engine than for this check).
- **One statement**, opening with ``SELECT``, ``WITH`` or ``SUMMARIZE``; at most one ``;``, last.
- **Denied calls**: file and URL readers (``read_parquet``, ``read_csv``, ``glob``, ...), ``query``
  and ``query_table`` (they run a SQL string this check never sees), settings and environment
  readers, ``error`` (its message is its argument), and every ``duckdb_*`` / ``pragma_*``
  function. A name counts when it is called.
- **Denied verbs** anywhere as bare words: writes, DDL, ``ATTACH``, ``COPY``, ``INSTALL``,
  ``LOAD``, ``PRAGMA``, ``SET``, ``CALL``, ``EXPORT`` / ``IMPORT`` and the rest, and ``PIVOT`` /
  ``UNPIVOT`` (they turn row values into column names, which leave the machine as schema). A
  column that shares a name with one is double-quoted.
- **Table sources**: every relation in table-source position (after ``FROM`` / ``JOIN``, a comma
  in a FROM list, ``LATERAL``, or a statement-form ``SUMMARIZE`` / ``DESCRIBE`` / ``SHOW`` /
  ``TABLE`` / ``PIVOT``) is a subquery, an allowed relation name or a CTE in scope, never followed
  by ``(`` (a table function) or ``.`` (a qualified name, which DuckDB may read as a file). A string
  literal there is refused (DuckDB reads ``FROM 'x.parquet'`` as that file), and so is any
  catalog-looking name (``duckdb_*``, ``sqlite_*``, ``pragma_*``, ``pg_*``,
  ``information_schema``).

This is a port of the Strata web app's browser-side validator, kept rule for rule, plus two rules
the app does not have yet (``error`` and ``PIVOT`` / ``UNPIVOT`` are refused here, because a
saved result's error messages and column names leave the user's machine).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Iterable, Set

__all__ = [
    "DEFAULT_SOURCES",
    "SqlToken",
    "is_relation_name",
    "leading_keyword",
    "tokenize_sql",
    "validate_read_only_sql",
]

type SqlTokenKind = Literal["word", "ident", "string", "number", "param", "punct"]


@dataclass(frozen=True, slots=True)
class SqlToken:
    """One token: ``word`` text is lowercased, ``string``/``ident`` text is the unescaped content."""

    kind: SqlTokenKind
    text: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class _Tokenized:
    tokens: list[SqlToken]
    line_comment: bool


_SPACE = frozenset(" \t\n\r\f")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0e-\x1f\x7f]")
_IDENT_START = re.compile(r"[A-Za-z_]")
_IDENT_CONT = re.compile(r"[A-Za-z0-9_$]")
_DOLLAR_TAG = re.compile(r"\$(?:[A-Za-z_][A-Za-z0-9_]*)?\$")
_PARAM_CONT = re.compile(r"[A-Za-z0-9_]")
_NUMBER = re.compile(r"(?:\d[\d_]*(?:\.[\d_]*)?|\.\d[\d_]*)(?:[eE][+-]?\d+)?")
_DIGIT = re.compile(r"\d")


def _ascii_trim(text: str) -> str:
    """Trim ASCII whitespace only: ``str.strip`` also strips U+2028 and friends, which the
    tokenizer refuses, so trimming them would validate text other than what runs."""
    return text.strip(" \t\n\r\f")


def _read_quoted(sql: str, start: int, quote: str, *, backslash: bool) -> tuple[int, str] | None:
    """Read a quoted run opening at ``start``: the index past the closing quote and the content,
    or ``None`` when it never closes."""
    out: list[str] = []
    j = start + 1
    n = len(sql)
    while j < n:
        ch = sql[j]
        if backslash and ch == "\\":
            if j + 1 >= n:
                return None
            j += 1
            out.append(sql[j])
        elif ch == quote:
            if j + 1 < n and sql[j + 1] == quote:
                out.append(quote)
                j += 1
            else:
                return j + 1, "".join(out)
        else:
            out.append(ch)
        j += 1
    return None


def _hex(ch: str) -> str:
    return f"U+{ord(ch):04X}"


def tokenize_sql(sql: str) -> _Tokenized | str:
    """Tokenize ``sql`` as DuckDB lexes it; an error message instead when it cannot be tokenized."""
    control = _CONTROL.search(sql)
    if control:
        return (
            f"Control character {_hex(control.group())} in the SQL. Remove it (only tab, "
            "newline, carriage return and form feed are allowed)."
        )
    tokens: list[SqlToken] = []
    line_comment = False
    n = len(sql)
    i = 0
    while i < n:
        ch = sql[i]
        two = sql[i : i + 2]
        if ch in _SPACE:
            i += 1
        elif ord(ch) > 0x7F:
            return (
                f"Non-ASCII character {_hex(ch)} outside quotes. Put non-ASCII text in a "
                "'string' and double-quote a non-ASCII column name."
            )
        elif two == "--":
            line_comment = True
            while i < n and sql[i] not in "\n\r":
                i += 1
        elif two == "/*":
            depth = 1
            j = i + 2
            while j < n and depth > 0:
                pair = sql[j : j + 2]
                if pair == "/*":
                    depth += 1
                    j += 2
                elif pair == "*/":
                    depth -= 1
                    j += 2
                else:
                    j += 1
            if depth > 0:
                return "Unterminated /* comment."
            i = j
        elif ch == "'":
            quoted = _read_quoted(sql, i, "'", backslash=False)
            if quoted is None:
                return "Unterminated string literal."
            tokens.append(SqlToken("string", quoted[1], i, quoted[0]))
            i = quoted[0]
        elif ch == '"':
            quoted = _read_quoted(sql, i, '"', backslash=False)
            if quoted is None:
                return "Unterminated quoted identifier."
            tokens.append(SqlToken("ident", quoted[1], i, quoted[0]))
            i = quoted[0]
        elif ch == "$":
            tag = _DOLLAR_TAG.match(sql, i)
            if tag:
                close = sql.find(tag.group(), tag.end())
                if close < 0:
                    return "Unterminated dollar-quoted string."
                end = close + len(tag.group())
                tokens.append(SqlToken("string", sql[tag.end() : close], i, end))
                i = end
            else:
                j = i + 1
                while j < n and _PARAM_CONT.match(sql[j]):
                    j += 1
                tokens.append(SqlToken("param", sql[i:j], i, j))
                i = j
        elif _IDENT_START.match(ch):
            j = i + 1
            while j < n and _IDENT_CONT.match(sql[j]):
                j += 1
            word = sql[i:j]
            if word in {"e", "E"} and j < n and sql[j] == "'":
                quoted = _read_quoted(sql, j, "'", backslash=True)
                if quoted is None:
                    return "Unterminated string literal."
                tokens.append(SqlToken("string", quoted[1], i, quoted[0]))
                i = quoted[0]
            else:
                tokens.append(SqlToken("word", word.lower(), i, j))
                i = j
        elif _DIGIT.match(ch) or (ch == "." and i + 1 < n and _DIGIT.match(sql[i + 1])):
            found = _NUMBER.match(sql, i)
            num = found.group() if found else ch
            tokens.append(SqlToken("number", num, i, i + len(num)))
            i += len(num)
        else:
            tokens.append(SqlToken("punct", ch, i, i + 1))
            i += 1
    return _Tokenized(tokens, line_comment)


_DENY_FUNCTIONS = frozenset(
    {
        "read_parquet",
        "parquet_scan",
        "read_csv",
        "read_csv_auto",
        "read_json",
        "read_json_auto",
        "read_json_objects",
        "read_ndjson",
        "read_ndjson_auto",
        "read_text",
        "read_blob",
        "read_xlsx",
        "glob",
        "parquet_metadata",
        "parquet_schema",
        "parquet_file_metadata",
        "parquet_kv_metadata",
        "getenv",
        "which_secret",
        "sniff_csv",
        "query",
        "query_table",
        "current_setting",
        "getvariable",
        # Raises with its argument as the message, which would carry a row value out in an error.
        "error",
    }
)
_DENY_FUNCTION_PREFIXES = ("duckdb_", "pragma_")
_DENY_VERBS = frozenset(
    {
        "insert",
        "update",
        "delete",
        "drop",
        "alter",
        "attach",
        "detach",
        "copy",
        "install",
        "load",
        "pragma",
        "export",
        "import",
        "vacuum",
        "checkpoint",
        "truncate",
        "grant",
        "revoke",
        "call",
        "set",
        "create",
        "merge",
    }
)
# PIVOT and UNPIVOT turn row values into column NAMES, and a result's column names are schema that
# leaves the machine (receipts, manifests) where its values never do. Refused as bare words.
_DENY_PIVOT = frozenset({"pivot", "unpivot", "pivot_wider", "pivot_longer"})
_QUERY_WORDS = frozenset(
    {
        "select",
        "with",
        "values",
        "from",
        "table",
        "summarize",
        "describe",
        "show",
        "pivot",
        "unpivot",
        "pivot_wider",
        "pivot_longer",
    }
)
_SOURCE_STATEMENTS = frozenset({"table", "summarize", "describe", "show"})
_PIVOT_WORDS = frozenset({"pivot", "unpivot", "pivot_wider", "pivot_longer"})
_SET_OPS = frozenset({"union", "intersect", "except"})
_STATEMENT_AFTER = frozenset({"union", "intersect", "except", "all", "distinct", "name"})
_ENDS_FROM_CLAUSE = frozenset(
    {
        "where",
        "group",
        "having",
        "qualify",
        "window",
        "order",
        "limit",
        "offset",
        "select",
        "values",
        "with",
        "union",
        "intersect",
        "except",
        "returning",
    }
)
_PLAIN_NAME = re.compile(r"[a-z_][a-z0-9_]*")
_CATALOG_NAME = re.compile(r"^(?:duckdb_|sqlite_|pragma_|pg_)|^information_schema$")
_ENDS_WITH_LIST = frozenset(
    {
        "select",
        "values",
        "from",
        "table",
        "summarize",
        "describe",
        "pivot",
        "unpivot",
        "pivot_wider",
        "pivot_longer",
    }
)

#: The relations a statement may read when the caller names none.
DEFAULT_SOURCES: frozenset[str] = frozenset({"dataset"})
_SOURCE_HINT = "Read FROM the allowed tables (or a CTE defined in this query) only."


def is_relation_name(name: str) -> bool:
    """Whether ``name`` may be offered as a readable relation: a plain lowercase name that is not
    catalog-looking (a relation the validator would refuse to read is never one a caller offers)."""
    return bool(_PLAIN_NAME.fullmatch(name)) and not _CATALOG_NAME.search(name)


def _denied_function(name: str) -> bool:
    return name in _DENY_FUNCTIONS or name.startswith(_DENY_FUNCTION_PREFIXES)


@dataclass(slots=True)
class _Frame:
    in_from: bool
    query: bool
    first: bool = True
    in_with: bool = False
    ctes: set[str] = field(default_factory=set[str])


def _token_at(tokens: list[SqlToken], index: int) -> SqlToken | None:
    return tokens[index] if 0 <= index < len(tokens) else None


def _is_word(token: SqlToken | None, word: str) -> bool:
    return token is not None and token.kind == "word" and token.text == word


def _is_punct(token: SqlToken | None, punct: str) -> bool:
    return token is not None and token.kind == "punct" and token.text == punct


def _before_group(tokens: list[SqlToken], close: int) -> int:
    """The index just before the paren group that closes at ``tokens[close]``."""
    depth = 0
    j = close
    while j >= 0:
        if _is_punct(tokens[j], ")"):
            depth += 1
        elif _is_punct(tokens[j], "("):
            depth -= 1
            if depth == 0:
                break
        j -= 1
    return j - 1


def _cte_name_at(tokens: list[SqlToken], open_index: int) -> str | None:
    """The lowercased CTE name when ``tokens[open_index]`` opens a CTE body
    (``name [(cols)] [USING KEY (cols)] AS [NOT] [MATERIALIZED] (``), else ``None``."""
    j = open_index - 1
    if _is_word(_token_at(tokens, j), "materialized"):
        j -= 1
    if _is_word(_token_at(tokens, j), "not"):
        j -= 1
    if not _is_word(_token_at(tokens, j), "as"):
        return None
    j -= 1
    if _is_punct(_token_at(tokens, j), ")"):
        j = _before_group(tokens, j)
    if _is_word(_token_at(tokens, j), "key") and _is_word(_token_at(tokens, j - 1), "using"):
        j -= 2
        if _is_punct(_token_at(tokens, j), ")"):
            j = _before_group(tokens, j)
    token = _token_at(tokens, j)
    if token is not None and token.kind in {"word", "ident"}:
        return token.text.lower()
    return None


def _source_refusal(token: SqlToken, following: SqlToken | None) -> str:
    if token.kind == "string":
        return f"A string literal can't be a table source. {_SOURCE_HINT}"
    named = token.kind in {"word", "ident"}
    name = f'"{token.text}"' if token.kind == "ident" else token.text
    if named and _CATALOG_NAME.search(token.text.lower()):
        return f"DuckDB catalog objects ({name}) aren't readable. {_SOURCE_HINT}"
    if named and _is_punct(following, "("):
        return (
            f"Table functions aren't allowed in FROM ({name}(...)). {_SOURCE_HINT} To expand a "
            "list, call unnest() in the SELECT list."
        )
    if named and _is_punct(following, "."):
        return f"Qualified table names aren't allowed ({name}...). {_SOURCE_HINT}"
    if named:
        return f"Unknown table source {name}. {_SOURCE_HINT}"
    return f'Unexpected "{token.text}" where a table source belongs. {_SOURCE_HINT}'


def _check_tokens(tokens: list[SqlToken], sources: Set[str]) -> str | None:
    for i, token in enumerate(tokens):
        called = _is_punct(_token_at(tokens, i + 1), "(")
        if token.kind in {"word", "ident"} and called and _denied_function(token.text.lower()):
            return (
                f'Disallowed function "{token.text.lower()}". Read from the allowed tables only: '
                "no file, URL or settings functions."
            )
        if token.kind == "word" and token.text in _DENY_PIVOT:
            return (
                f'Disallowed keyword "{token.text.upper()}": it turns row values into column '
                f'names. If it is a column name, double-quote it ("{token.text}").'
            )
        if token.kind == "word" and token.text in _DENY_VERBS:
            return (
                f'Disallowed keyword "{token.text.upper()}". Only read-only queries (SELECT, '
                f"WITH, SUMMARIZE) are permitted. If it is a column name, double-quote it "
                f'("{token.text}").'
            )

    stack: list[_Frame] = [_Frame(in_from=False, query=True)]

    def readable(name: str) -> bool:
        return is_relation_name(name) and (
            name in sources or any(name in frame.ctes for frame in stack)
        )

    expect_source = False
    prev: SqlToken | None = None
    for i, token in enumerate(tokens):
        following = _token_at(tokens, i + 1)
        frame = stack[-1]
        first_in_frame = frame.first
        frame.first = False
        forced_statement = False

        if expect_source:
            expect_source = False
            if _is_punct(token, "("):
                stack.append(_Frame(in_from=True, query=False))
                expect_source = True
                prev = token
                continue
            if _is_word(token, "lateral"):
                expect_source = True
                prev = token
                continue
            if token.kind == "word" and token.text in _QUERY_WORDS:
                forced_statement = True
            elif token.kind in {"word", "ident"} and readable(token.text.lower()):
                if _is_punct(following, "(") or _is_punct(following, "."):
                    return _source_refusal(token, following)
                prev = token
                continue
            else:
                return _source_refusal(token, following)

        if token.kind == "punct":
            if token.text == "(":
                if frame.in_with:
                    cte = _cte_name_at(tokens, i)
                    if cte and _PLAIN_NAME.fullmatch(cte):
                        frame.ctes.add(cte)
                stack.append(_Frame(in_from=False, query=False))
            elif token.text == ")":
                stack.pop()
                if not stack:
                    return "Unbalanced parentheses: a ')' has no matching '('."
            elif token.text == "," and frame.in_from:
                expect_source = True
        elif token.kind == "word":
            word = token.text
            statement_pos = (
                forced_statement
                or first_in_frame
                or _is_punct(prev, ")")
                or (prev is not None and prev.kind == "word" and prev.text in _STATEMENT_AFTER)
            )
            if frame.in_with and word in _ENDS_WITH_LIST:
                frame.in_with = False
            distinct_from = _is_word(_token_at(tokens, i - 1), "distinct") and (
                _is_word(_token_at(tokens, i - 2), "is")
                or (
                    _is_word(_token_at(tokens, i - 2), "not")
                    and _is_word(_token_at(tokens, i - 3), "is")
                )
            )
            if word == "with":
                frame.in_with = True
            if word == "from":
                if not distinct_from and (frame.query or first_in_frame or forced_statement):
                    frame.query = True
                    frame.in_from = True
                    expect_source = True
            elif word == "join":
                frame.in_from = True
                expect_source = True
            elif (word in _SOURCE_STATEMENTS and statement_pos) or (
                # A statement-form PIVOT reads a new source; the FROM-clause operator form
                # (`FROM t PIVOT (...)`) does not.
                word in _PIVOT_WORDS
                and statement_pos
                and (forced_statement or first_in_frame or not frame.in_from)
            ):
                frame.query = True
                frame.in_from = False
                expect_source = True
            else:
                if word in {"select", "with", "values"} or word in _SET_OPS:
                    frame.query = True
                if word in _ENDS_FROM_CLAUSE:
                    frame.in_from = False
        prev = token
    if expect_source:
        return f"The query ends where a table source belongs. {_SOURCE_HINT}"
    if len(stack) != 1:
        return "Unbalanced parentheses: a '(' is never closed."
    return None


def leading_keyword(sql: str) -> str:
    """The statement's first keyword (comments skipped), uppercased; ``""`` when there is none."""
    result = tokenize_sql(sql)
    if isinstance(result, str) or not result.tokens:
        return ""
    first = result.tokens[0]
    return first.text.upper() if first.kind == "word" else ""


def validate_read_only_sql(sql: str, sources: Iterable[str] = DEFAULT_SOURCES) -> str | None:
    """Why ``sql`` is not one read-only query over ``sources``, or ``None`` when it is.

    ``sources`` are the relation names the statement may read (plain lowercase names; any other
    is never readable). The message names the problem and never quotes the statement back.
    """
    allowed = frozenset(sources)
    raw = _ascii_trim(sql)
    if not raw:
        return "Empty SQL."
    result = tokenize_sql(raw)
    if isinstance(result, str):
        return result
    tokens = result.tokens
    if not tokens:
        return "Empty SQL."
    semi = next((i for i, t in enumerate(tokens) if _is_punct(t, ";")), -1)
    if semi >= 0 and semi != len(tokens) - 1:
        return "One statement only: remove the ';' and any statements after it."
    body = tokens[:semi] if semi >= 0 else tokens
    first = body[0] if body else None
    if first is None or first.kind != "word" or first.text not in {"select", "with", "summarize"}:
        return "Read-only queries only: start with SELECT, WITH, or SUMMARIZE."
    return _check_tokens(body, allowed)
