from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from strata_forge.pipelines._grading import (
    Rubric,
    parse_grade,
    render_criteria,
    rubric_digest,
    rubric_schema,
)
from strata_forge.pipelines._guided import OutputValidator, schema_digest, schema_problem

_TEMPLATE = "Question: {question}\nAnswer: {output}\nScore it on:\n{criteria}"


def _rubric(**overrides: Any) -> Rubric:
    base: dict[str, Any] = {
        "name": "support quality",
        "template": _TEMPLATE,
        "criteria": [
            {"id": "policy", "description": "Follows the refund policy.", "scale": "pass_fail"},
            {
                "id": "helpfulness",
                "description": "How helpful the answer is.",
                "scale": "ordinal",
                "min": 1,
                "max": 5,
                "pass_at": 4,
            },
        ],
    }
    return Rubric.model_validate(base | overrides)


def test_the_template_must_show_the_output_and_the_criteria() -> None:
    with pytest.raises(ValidationError, match=r"\{output\}"):
        _rubric(template="Score {criteria}")
    with pytest.raises(ValidationError, match=r"\{criteria\}"):
        _rubric(template="Score {output}")
    assert _rubric().column_placeholders() == {"question"}


@pytest.mark.parametrize(
    ("criterion", "message"),
    [
        ({"id": "Bad", "description": "x", "scale": "pass_fail"}, "lowercase"),
        ({"id": "a", "description": "x", "scale": "pass_fail", "min": 0}, "takes no min"),
        ({"id": "a", "description": "x", "scale": "ordinal", "min": 1}, "needs min and max"),
        ({"id": "a", "description": "x", "scale": "ordinal", "min": 0, "max": 100}, "<= 10"),
        (
            {"id": "a", "description": "x", "scale": "ordinal", "min": 1, "max": 5, "pass_at": 1},
            "pass_at",
        ),
    ],
)
def test_criterion_refusals(criterion: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        _rubric(criteria=[criterion])


@pytest.mark.parametrize(
    "reserved",
    [
        "cases",
        "graded",
        "coverage",
        "delta_policy",
        "agreement_policy",
        "tone_lower",
        "tone_upper",
        "tone_unresolved",
        "a__b",
    ],
)
def test_criterion_ids_cannot_take_a_headline_key(reserved: str) -> None:
    criterion = {"id": reserved, "description": "Anything.", "scale": "pass_fail"}
    with pytest.raises(ValidationError, match="reserved for the run's headline figures"):
        _rubric(criteria=[criterion])


def test_a_criterion_id_may_contain_a_reserved_word_inside_it() -> None:
    criterion = {"id": "coverage_of_policy", "description": "Anything.", "scale": "pass_fail"}
    assert _rubric(criteria=[criterion]).criteria[0].id == "coverage_of_policy"


def test_criterion_ids_are_unique() -> None:
    same = {"id": "a", "description": "x", "scale": "pass_fail"}
    with pytest.raises(ValidationError, match="unique"):
        _rubric(criteria=[same, same])


def test_the_schema_is_a_guided_json_schema_with_the_rationale_first() -> None:
    schema = rubric_schema(_rubric())
    assert schema_problem(schema) is None
    assert list(schema["properties"]) == ["rationale", "scores"]
    validator = OutputValidator(schema)
    good = {"rationale": "cites the policy", "scores": {"policy": True, "helpfulness": 4}}
    assert validator.error(json.dumps(good)) is None
    for bad in (
        {**good, "scores": {"policy": True, "helpfulness": 6}},
        {**good, "scores": {"policy": 1, "helpfulness": 4}},
        {**good, "extra": 1},
        {"scores": good["scores"]},
    ):
        assert validator.error(json.dumps(bad)) is not None, bad


def test_parse_grade_reads_a_complete_answer_only() -> None:
    rubric = _rubric()
    grade = parse_grade(
        json.dumps({"rationale": "ok", "scores": {"policy": False, "helpfulness": 5}}), rubric
    )
    assert grade is not None
    assert grade.scores == {"policy": 0, "helpfulness": 5}
    for bad in (
        None,
        "",
        "not json",
        "[]",
        json.dumps({"rationale": "", "scores": {"policy": True, "helpfulness": 3}}),
        json.dumps({"rationale": "x", "scores": {"policy": True}}),
        json.dumps({"rationale": "x", "scores": {"policy": 1, "helpfulness": 3}}),
        json.dumps({"rationale": "x", "scores": {"policy": True, "helpfulness": True}}),
        json.dumps({"rationale": "x", "scores": {"policy": True, "helpfulness": 0}}),
        json.dumps({"rationale": "x", "scores": {"policy": True, "helpfulness": 3, "x": 1}}),
        json.dumps({"rationale": "   ", "scores": {"policy": True, "helpfulness": 3}}),
        json.dumps({"rationale": "x", "scores": {"policy": True, "helpfulness": 3}, "extra": 1}),
        '{"rationale": "x", "scores": {"policy": true, "policy": false, "helpfulness": 3}}',
        '{"rationale": "x", "rationale": "y", "scores": {"policy": true, "helpfulness": 3}}',
    ):
        assert parse_grade(bad, rubric) is None, bad


def test_scales_passes_and_the_criteria_text() -> None:
    rubric = _rubric()
    policy, helpful = rubric.criteria
    assert policy.values() == [0, 1]
    assert helpful.values() == [1, 2, 3, 4, 5]
    assert (policy.passes(1), policy.passes(0)) == (True, False)
    assert (helpful.passes(4), helpful.passes(3)) == (True, False)
    assert render_criteria(rubric) == (
        "1. policy (true if it passes, false if it fails): Follows the refund policy.\n"
        "2. helpfulness (an integer from 1 to 5): How helpful the answer is."
    )


def test_rationales_are_bounded() -> None:
    with pytest.raises(ValidationError):
        _rubric(rationale_max_chars=2001)
    rubric = _rubric(rationale_max_chars=5)
    grade = parse_grade(
        json.dumps({"rationale": "abcdefgh", "scores": {"policy": True, "helpfulness": 3}}), rubric
    )
    assert grade is not None
    assert grade.rationale == "abcde"


def test_the_digest_pins_the_rubric() -> None:
    assert rubric_digest(_rubric()) == rubric_digest(_rubric())
    assert rubric_digest(_rubric()) != rubric_digest(_rubric(name="other"))


_REVIEW = "Mark it when the answer quotes a refund amount the policy does not state."


def test_a_rubric_without_a_review_instruction_is_unchanged() -> None:
    rubric = _rubric()
    assert rubric.review_instruction is None
    assert "review_instruction" not in rubric.model_dump(mode="json")
    # The digests this rubric had before the field existed, computed on the code without it.
    assert rubric_digest(rubric) == (
        "a9f88f0217366814ae28741f4d2fed60a6d49ecead1cb806ead0c1222cedacf3"
    )
    assert schema_digest(rubric_schema(rubric)) == (
        "656b87656451478c5194a189fa23dfafde4d62d3e01dc4e1157353b84afcff65"
    )
    assert rubric_schema(rubric)["required"] == ["rationale", "scores"]
    grade = parse_grade(
        json.dumps({"rationale": "ok", "scores": {"policy": True, "helpfulness": 4}}), rubric
    )
    assert grade is not None
    assert grade.needs_review is None
    assert "needs_review" not in render_criteria(rubric)


def test_a_review_instruction_asks_the_judge_for_a_boolean_mark() -> None:
    rubric = _rubric(review_instruction=_REVIEW)
    assert rubric_digest(rubric) != rubric_digest(_rubric())
    assert rubric.model_dump(mode="json")["review_instruction"] == _REVIEW
    schema = rubric_schema(rubric)
    assert schema_problem(schema) is None
    assert list(schema["properties"]) == ["rationale", "scores", "needs_review"]
    assert schema["required"] == ["rationale", "scores", "needs_review"]
    assert schema["properties"]["needs_review"] == {"type": "boolean"}
    validator = OutputValidator(schema)
    good = {"rationale": "x", "scores": {"policy": True, "helpfulness": 4}, "needs_review": True}
    assert validator.error(json.dumps(good)) is None
    assert validator.error(json.dumps({**good, "needs_review": "yes"})) is not None
    assert validator.error(json.dumps({k: v for k, v in good.items() if k != "needs_review"}))
    assert render_criteria(rubric).splitlines()[-1] == (
        "needs_review (true to mark this case for a person's review, else false): " + _REVIEW
    )
    # The numbered criteria are the ones a rubric without a mark renders.
    assert render_criteria(rubric).startswith(render_criteria(_rubric()) + "\n")


def test_parse_grade_reads_the_mark_only_when_the_rubric_asks_for_it() -> None:
    rubric = _rubric(review_instruction=_REVIEW)
    scores = {"policy": False, "helpfulness": 2}
    for mark in (True, False):
        grade = parse_grade(
            json.dumps({"rationale": "x", "scores": scores, "needs_review": mark}), rubric
        )
        assert grade is not None
        assert grade.needs_review is mark
        assert grade.scores == {"policy": 0, "helpfulness": 2}
    for bad in (
        json.dumps({"rationale": "x", "scores": scores}),
        json.dumps({"rationale": "x", "scores": scores, "needs_review": 1}),
        json.dumps({"rationale": "x", "scores": scores, "needs_review": None}),
        json.dumps({"rationale": "x", "scores": scores, "needs_review": "true"}),
        '{"rationale": "x", "scores": {"policy": false, "helpfulness": 2}, '
        '"needs_review": true, "needs_review": false}',
    ):
        assert parse_grade(bad, rubric) is None, bad
    # A rubric that asks for no mark refuses one.
    reply = json.dumps({"rationale": "x", "scores": scores, "needs_review": True})
    assert parse_grade(reply, _rubric()) is None


@pytest.mark.parametrize(
    ("value", "kind"), [("", "string_too_short"), ("x" * 2001, "string_too_long")]
)
def test_a_review_instruction_is_bounded_text(value: str, kind: str) -> None:
    with pytest.raises(ValidationError) as caught:
        _rubric(review_instruction=value)
    assert [(e["type"], e["loc"]) for e in caught.value.errors()] == [
        (kind, ("review_instruction",))
    ]
    assert _rubric(review_instruction="x" * 2000).review_instruction == "x" * 2000
