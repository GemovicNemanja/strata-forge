"""The report's ``review`` block: what it counts, what it lists and how it is bounded."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from strata_forge.pipelines import _review
from strata_forge.pipelines._review import (
    REVIEW_MAX_BYTES,
    REVIEW_RULE,
    CaseReview,
    Regression,
    review_block,
)

if TYPE_CHECKING:
    import pytest


def _regressed(row: int, item: str | None = None) -> CaseReview:
    return CaseReview(
        row=row, item_id=item or f"case-{row:04d}", regressions=(Regression(baseline="base"),)
    )


def test_a_gold_label_block_lists_ids_and_baselines_only() -> None:
    block = review_block([_regressed(3), _regressed(9)])
    assert block == {
        "rule": REVIEW_RULE,
        "count": 2,
        "reasons": {"regression": 2},
        "cases": [
            {
                "item_id": "case-0003",
                "reasons": ["regression"],
                "regressions": [{"baseline": "base"}],
            },
            {
                "item_id": "case-0009",
                "reasons": ["regression"],
                "regressions": [{"baseline": "base"}],
            },
        ],
        "truncated": False,
        "max_cases": _review.REVIEW_MAX_CASES,
    }


def test_a_graded_block_counts_marks_apart_and_says_when_none_were_asked() -> None:
    cases = [
        CaseReview(
            row=0,
            item_id="a",
            regressions=(Regression(baseline="base", criteria=("policy",)),),
            flagged_by=("candidate",),
        ),
        CaseReview(row=1, item_id="b", flagged_by=("base",)),
        # Neither a regression nor a mark: never counted.
        CaseReview(row=2, item_id="c"),
    ]
    block = review_block(cases, grader_flags=True)
    assert block["count"] == 2
    assert block["reasons"] == {"regression": 1, "grader_flagged": 2}
    assert block["cases"][0] == {
        "item_id": "a",
        "reasons": ["regression", "grader_flagged"],
        "regressions": [{"baseline": "base", "criteria": ["policy"]}],
        "flagged_by": ["candidate"],
    }
    assert block["cases"][1]["reasons"] == ["grader_flagged"]
    unasked = review_block(cases[:1], grader_flags=False)
    # Not asked is not zero.
    assert unasked["reasons"] == {"regression": 1, "grader_flagged": None}


def test_the_list_stops_at_the_case_cap_and_the_count_does_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_review, "REVIEW_MAX_CASES", 5)
    block = review_block([_regressed(i) for i in range(12)])
    assert block["count"] == 12
    assert block["reasons"] == {"regression": 12}
    assert [case["item_id"] for case in block["cases"]] == [f"case-{i:04d}" for i in range(5)]
    assert block["truncated"] is True
    assert block["max_cases"] == 5


def _listed_bytes(block: dict[str, Any]) -> int:
    """The bytes of the ``cases`` list inside a report written the way the runners write it."""
    written = json.dumps({"review": block}, indent=2, sort_keys=True)
    return len(written[written.index('"cases": [') : written.index('"count":')].encode())


def test_the_list_stops_within_its_byte_budget_as_the_report_writes_it() -> None:
    # Long ids of characters JSON escapes: the budget is measured as written, escapes included.
    cases = [_regressed(i, item=f"{i:06d}" + "é" * 250) for i in range(2000)]
    block = review_block(cases)
    assert block["truncated"] is True
    assert 0 < len(block["cases"]) < 2000
    assert block["count"] == 2000
    # The list in place inside a report written the way the runners write it.
    assert _listed_bytes(block) <= REVIEW_MAX_BYTES
    # One more case would not have fit.
    one_more = {**block, "cases": [*block["cases"], cases[len(block["cases"])].entry(graded=False)]}
    assert _listed_bytes(one_more) > REVIEW_MAX_BYTES
    # Cases keep gold row order: the listed ones are the first ones.
    assert block["cases"][0]["item_id"].startswith("000000")
