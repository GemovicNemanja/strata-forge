"""Which cases of an evaluation report a person should review, and the report block naming them.

A case is TO REVIEW when the candidate is wrong where a baseline was right (a regression), or
when a grader rationale marks it for review. Being unscored is not a reason: a case no system
could be read on is never listed for that alone. What counts as right is each runner's own rule
(:mod:`strata_forge.pipelines.eval_runner` for gold labels, the criteria's pass rules in
:mod:`strata_forge.pipelines.grade_runner`); this module only records the cases and bounds the
list.

The block (``review`` in ``metrics.json``) names cases by id only, never by text, in gold row
order. It lists at most :data:`REVIEW_MAX_CASES` cases and at most :data:`REVIEW_MAX_BYTES` of
them as the report writes them, so a report with many regressions stays far below what a reader
of ``metrics.json`` accepts; ``count`` and ``reasons`` always cover every case, ``truncated``
says when the list stops short, and the items file's ``to_review`` column marks every case.
Reading the block changes no metric: it is derived from the same predictions and grades after
the scores are computed.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "REVIEW_MAX_BYTES",
    "REVIEW_MAX_CASES",
    "REVIEW_RULE",
    "CaseReview",
    "Regression",
    "review_block",
]

#: Names the rule the block applies: regressions against a baseline, or a grader's mark.
REVIEW_RULE = "strata.eval.review/v1"
REVIEW_MAX_CASES = 10_000
REVIEW_MAX_BYTES = 1024 * 1024
#: The report is written with a two-space indent; a listed case sits three levels deep.
_CASE_INDENT = 6

type ReviewReason = Literal["regression", "grader_flagged"]


class Regression(BaseModel):
    """A baseline the candidate regressed against on one case.

    ``criteria`` names the graded criteria the baseline passed and the candidate failed; it is
    None for a gold-label report, where a prediction is right or wrong as a whole."""

    model_config = ConfigDict(frozen=True)

    baseline: str
    criteria: tuple[str, ...] | None = None


class CaseReview(BaseModel):
    """One case to review: its id, the baselines it regressed against and who flagged it."""

    model_config = ConfigDict(frozen=True)

    #: The case's position in the gold split; it marks the items file's row and is not listed.
    row: int
    item_id: str
    regressions: tuple[Regression, ...] = ()
    #: The systems whose graded rationale marked the case for review.
    flagged_by: tuple[str, ...] = ()

    def reasons(self) -> list[ReviewReason]:
        out: list[ReviewReason] = []
        if self.regressions:
            out.append("regression")
        if self.flagged_by:
            out.append("grader_flagged")
        return out

    def entry(self, *, graded: bool) -> dict[str, Any]:
        regressions: list[dict[str, Any]] = []
        for regression in self.regressions:
            item: dict[str, Any] = {"baseline": regression.baseline}
            if regression.criteria is not None:
                item["criteria"] = list(regression.criteria)
            regressions.append(item)
        out: dict[str, Any] = {
            "item_id": self.item_id,
            "reasons": list(self.reasons()),
            "regressions": regressions,
        }
        if graded:
            out["flagged_by"] = list(self.flagged_by)
        return out


def _written_size(entry: dict[str, Any]) -> int:
    """The bytes one listed case takes in the report as written (indented, ASCII-escaped)."""
    text = json.dumps(entry, indent=2, sort_keys=True)
    return len(text) + _CASE_INDENT * (text.count("\n") + 1) + 2


def review_block(
    cases: Sequence[CaseReview], *, grader_flags: bool | None = None
) -> dict[str, Any]:
    """The report's ``review`` block over every case to review, listed up to the bounds.

    ``grader_flags`` is None for a gold-label report (there is no grader), False for a graded
    report whose rubric asks the judge for no review mark (``grader_flagged`` is then null: not
    asked, which is not zero) and True when it does."""
    to_review = [case for case in cases if case.regressions or case.flagged_by]
    reasons: dict[str, int | None] = {
        "regression": sum(1 for case in to_review if case.regressions)
    }
    if grader_flags is not None:
        reasons["grader_flagged"] = (
            sum(1 for case in to_review if case.flagged_by) if grader_flags else None
        )
    listed: list[dict[str, Any]] = []
    size = 0
    for case in to_review[:REVIEW_MAX_CASES]:
        entry = case.entry(graded=grader_flags is not None)
        size += _written_size(entry)
        if size > REVIEW_MAX_BYTES:
            break
        listed.append(entry)
    return {
        "rule": REVIEW_RULE,
        "count": len(to_review),
        "reasons": reasons,
        "cases": listed,
        "truncated": len(listed) < len(to_review),
        "max_cases": REVIEW_MAX_CASES,
    }
