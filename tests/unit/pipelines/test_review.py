"""The report's ``review`` block: what it counts, what it lists and how it is bounded."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from strata_forge.pipelines import _review
from strata_forge.pipelines._review import (
    REPORT_READ_MAX,
    REVIEW_MAX_BYTES,
    REVIEW_MAX_ID_CHARS,
    REVIEW_RULE,
    CaseReview,
    Regression,
    review_block,
    review_budget,
)

if TYPE_CHECKING:
    import pytest


def _regressed(row: int, item: str | None = None) -> CaseReview:
    return CaseReview(
        row=row, item_id=item or f"case-{row:04d}", regressions=(Regression(baseline="base"),)
    )


def _block(cases: list[CaseReview], **kwargs: Any) -> dict[str, Any]:
    return review_block(cases, max_bytes=REVIEW_MAX_BYTES, **kwargs)


def test_a_gold_label_block_lists_ids_and_baselines_only() -> None:
    block = _block([_regressed(3), _regressed(9)])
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
        "unlisted": 0,
        "truncated": False,
        "max_cases": _review.REVIEW_MAX_CASES,
        "max_bytes": REVIEW_MAX_BYTES,
        "max_id_chars": REVIEW_MAX_ID_CHARS,
    }


def test_a_graded_block_counts_marks_apart_and_says_when_none_were_asked() -> None:
    cases = [
        CaseReview(
            row=0,
            item_id="a",
            regressions=(Regression(baseline="base", criteria=("policy",)),),
            flagged=True,
        ),
        CaseReview(row=1, item_id="b", flagged=True),
        # Neither a regression nor a mark on the candidate's answer: never counted.
        CaseReview(row=2, item_id="c"),
    ]
    block = _block(cases, grader_flags=True)
    assert block["count"] == 2
    assert block["reasons"] == {"regression": 1, "grader_flagged": 2}
    assert block["cases"][0] == {
        "item_id": "a",
        "reasons": ["regression", "grader_flagged"],
        "regressions": [{"baseline": "base", "criteria": ["policy"]}],
    }
    assert block["cases"][1]["reasons"] == ["grader_flagged"]
    unasked = _block(cases[:1], grader_flags=False)
    # Not asked is not zero.
    assert unasked["reasons"] == {"regression": 1, "grader_flagged": None}


def test_the_list_stops_at_the_case_cap_and_the_count_does_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_review, "REVIEW_MAX_CASES", 5)
    block = _block([_regressed(i) for i in range(12)])
    assert block["count"] == 12
    assert block["reasons"] == {"regression": 12}
    assert [case["item_id"] for case in block["cases"]] == [f"case-{i:04d}" for i in range(5)]
    assert (block["unlisted"], block["truncated"]) == (7, True)
    assert block["max_cases"] == 5


def _listed_bytes(block: dict[str, Any]) -> int:
    """The bytes of the ``cases`` list, ``[`` to ``]``, in a report written as the runners do."""
    written = json.dumps({"slices": [], "review": block}, indent=2, sort_keys=True)
    start = written.index('"cases": [') + len('"cases": ')
    end = written.index("\n    ]", start) + len("\n    ]") if block["cases"] else start + 2
    return len(written[start:end].encode())


def test_the_list_stops_within_its_byte_budget_as_the_report_writes_it() -> None:
    # Ids of characters JSON escapes: the budget is measured as written, escapes included.
    cases = [_regressed(i, item=f"{i:06d}" + "é" * 120) for i in range(3000)]
    block = _block(cases)
    assert block["truncated"] is True
    assert 0 < len(block["cases"]) < 3000
    assert block["unlisted"] == 3000 - len(block["cases"])
    assert block["count"] == 3000
    assert _listed_bytes(block) <= REVIEW_MAX_BYTES
    # One more case would not have fit.
    following = cases[len(block["cases"])].entry()
    assert _listed_bytes({**block, "cases": [*block["cases"], following]}) > REVIEW_MAX_BYTES
    # Cases keep gold row order: the listed ones are the first ones.
    assert block["cases"][0]["item_id"].startswith("000000")


def test_an_id_too_long_to_be_an_identifier_is_counted_never_listed() -> None:
    fits = "x" * REVIEW_MAX_ID_CHARS
    text = "a sentence copied from a row " * 5
    assert len(text) > REVIEW_MAX_ID_CHARS
    block = _block([_regressed(0, item=text), _regressed(1, item=fits), _regressed(2)])
    assert [case["item_id"] for case in block["cases"]] == [fits, "case-0002"]
    assert block["count"] == 3
    assert (block["unlisted"], block["truncated"]) == (1, True)
    assert "sentence" not in json.dumps(block)


def test_the_budget_leaves_a_readable_report_readable() -> None:
    small = {"slices": [{"n": 1}]}
    assert review_budget(small) == REVIEW_MAX_BYTES
    # A report already close to what a reader accepts leaves the block less room...
    near: dict[str, Any] = {"slices": "x" * (REPORT_READ_MAX - REVIEW_MAX_BYTES // 2)}
    budget = review_budget(near)
    assert 0 < budget < REVIEW_MAX_BYTES // 2
    # ...and one past it, none: nothing is listed, and the list says it is short.
    full = {"slices": "x" * REPORT_READ_MAX}
    assert review_budget(full) == 0
    block = review_block([_regressed(0)], max_bytes=review_budget(full))
    assert block["cases"] == []
    assert (block["count"], block["unlisted"], block["truncated"]) == (1, 1, True)
    # With the block in, the report as written stays under the read limit.
    near["review"] = review_block([_regressed(i) for i in range(20_000)], max_bytes=budget)
    assert near["review"]["truncated"] is True
    assert len(json.dumps(near, indent=2, sort_keys=True)) + 1 <= REPORT_READ_MAX
