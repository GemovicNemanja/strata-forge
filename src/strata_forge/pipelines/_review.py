"""Which cases of an evaluation report a person should review, and the report block naming them.

A case is TO REVIEW when the candidate is wrong where a baseline was right (a regression), or
when the grader marked the CANDIDATE's answer for review. A mark on a baseline's answer is
recorded beside that rationale and puts no case in the queue. Being unscored is not a reason: a
case no system could be read on is never listed for that alone. What counts as right is each
runner's own rule (:mod:`strata_forge.pipelines.eval_runner` for gold labels, the criteria's pass
rules in :mod:`strata_forge.pipelines.grade_runner`); this module only records the cases and
bounds the list.

The block (``review`` in ``metrics.json``) names cases by id only, never by text, in gold row
order. ``count`` and ``reasons`` always cover every case; the listed ``cases`` are bounded three
ways, and ``unlisted`` / ``truncated`` say when the list falls short:

- at most :data:`REVIEW_MAX_CASES` cases;
- at most ``max_bytes`` of them as the report writes them: :data:`REVIEW_MAX_BYTES`, or less when
  the rest of the report leaves less room under :data:`REPORT_READ_MAX` (what a control plane
  reads of a ``metrics.json``), so the block never makes a readable report unreadable; with no room it
  lists nothing. For short ids the byte cap binds well before the case cap;
- an id longer than :data:`REVIEW_MAX_ID_CHARS` is never listed (an id column holding text would
  otherwise copy it into a file read without the row-level checks), only counted.

The items file's ``to_review`` column marks every case, listed or not. The block changes no
metric: it is derived from the same predictions and grades after the scores are computed. A
report without a ``review`` block predates it: a reader treats it as not computed, never as zero.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "REPORT_READ_MAX",
    "REVIEW_MAX_BYTES",
    "REVIEW_MAX_CASES",
    "REVIEW_MAX_ID_CHARS",
    "REVIEW_RULE",
    "CaseReview",
    "Regression",
    "review_block",
    "review_budget",
]

#: Versions the block and the rule it applies: regressions against a baseline, or a grader's
#: mark on the candidate's answer.
REVIEW_RULE = "strata.eval.review/v1"
REVIEW_MAX_CASES = 10_000
REVIEW_MAX_BYTES = 1024 * 1024
REVIEW_MAX_ID_CHARS = 128
#: The most of a ``metrics.json`` a control plane reads; a larger report is not judged at all.
REPORT_READ_MAX = 4 * 1024 * 1024
#: Room kept under :data:`REPORT_READ_MAX` for the block's own keys and the report's growth.
_REPORT_MARGIN = 64 * 1024
#: The report is written with a two-space indent; a listed case sits three levels deep, inside
#: the list's own ``[`` and indented ``]``.
_CASE_INDENT = 6
_LIST_BRACKETS = len("[\n") + len("\n    ]")

type ReviewReason = Literal["regression", "grader_flagged"]


class Regression(BaseModel):
    """A baseline the candidate regressed against on one case.

    ``criteria`` names the graded criteria the baseline passed and the candidate failed; it is
    None for a gold-label report, where a prediction is right or wrong as a whole."""

    model_config = ConfigDict(frozen=True)

    baseline: str
    criteria: tuple[str, ...] | None = None


class CaseReview(BaseModel):
    """One case to review: its id, the baselines it regressed against and the grader's mark."""

    model_config = ConfigDict(frozen=True)

    #: The case's position in the gold split; it marks the items file's row and is not listed.
    row: int
    item_id: str
    regressions: tuple[Regression, ...] = ()
    #: Whether the grader marked the candidate's answer for review.
    flagged: bool = False

    def reasons(self) -> list[ReviewReason]:
        out: list[ReviewReason] = []
        if self.regressions:
            out.append("regression")
        if self.flagged:
            out.append("grader_flagged")
        return out

    def entry(self) -> dict[str, Any]:
        regressions: list[dict[str, Any]] = []
        for regression in self.regressions:
            item: dict[str, Any] = {"baseline": regression.baseline}
            if regression.criteria is not None:
                item["criteria"] = list(regression.criteria)
            regressions.append(item)
        return {"item_id": self.item_id, "reasons": self.reasons(), "regressions": regressions}


def _written_size(entry: dict[str, Any]) -> int:
    """The bytes one listed case takes in the report as written (indented, ASCII-escaped)."""
    text = json.dumps(entry, indent=2, sort_keys=True)
    return len(text) + _CASE_INDENT * (text.count("\n") + 1) + 2


def review_budget(report: dict[str, Any]) -> int:
    """The bytes the listed cases may take in ``report``, written without its ``review`` block:
    :data:`REVIEW_MAX_BYTES`, or what is left under :data:`REPORT_READ_MAX` after the report and a
    margin, never below 0."""
    written = len(json.dumps(report, indent=2, sort_keys=True)) + 1
    return max(0, min(REVIEW_MAX_BYTES, REPORT_READ_MAX - _REPORT_MARGIN - written))


def review_block(
    cases: Sequence[CaseReview], *, grader_flags: bool | None = None, max_bytes: int
) -> dict[str, Any]:
    """The report's ``review`` block over every case to review, listed up to the bounds.

    ``grader_flags`` is None for a gold-label report (there is no grader), False for a graded
    report whose rubric asks the judge for no mark (``grader_flagged`` is then null: not asked,
    which is not zero) and True when it does. ``max_bytes`` comes from :func:`review_budget`."""
    to_review = [case for case in cases if case.regressions or case.flagged]
    reasons: dict[str, int | None] = {
        "regression": sum(1 for case in to_review if case.regressions)
    }
    if grader_flags is not None:
        reasons["grader_flagged"] = (
            sum(1 for case in to_review if case.flagged) if grader_flags else None
        )
    listed: list[dict[str, Any]] = []
    size = _LIST_BRACKETS
    for case in to_review:
        if len(case.item_id) > REVIEW_MAX_ID_CHARS:
            continue
        entry = case.entry()
        size += _written_size(entry)
        if len(listed) == REVIEW_MAX_CASES or size > max_bytes:
            break
        listed.append(entry)
    unlisted = len(to_review) - len(listed)
    return {
        "rule": REVIEW_RULE,
        "count": len(to_review),
        "reasons": reasons,
        "cases": listed,
        "unlisted": unlisted,
        "truncated": unlisted > 0,
        "max_cases": REVIEW_MAX_CASES,
        "max_bytes": max_bytes,
        "max_id_chars": REVIEW_MAX_ID_CHARS,
    }
