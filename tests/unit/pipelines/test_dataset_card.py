"""Reading a dataset card's split layout and merging one split into it, exactly."""

from __future__ import annotations

from typing import Any

import pytest
import yaml

from strata_forge.pipelines._dataset_card import (
    CardError,
    card_parts,
    check_split_files,
    glob_regex,
    merge_card,
    shard_regex,
)


def _card(meta: dict[str, Any], body: str = "\nNotes.\n") -> str:
    return f"---\n{yaml.safe_dump(meta, sort_keys=False)}---\n{body}"


def _meta(text: str) -> dict[str, Any]:
    meta, _ = card_parts(text)
    return meta


@pytest.mark.parametrize(
    ("pattern", "path", "matches"),
    [
        ("data/train-*.parquet", "data/train-00000-of-00001.parquet", True),
        ("data/train-*.parquet", "data/sub/train-0.parquet", False),
        ("data/**/*.parquet", "data/a/b/c.parquet", True),
        ("**/*.parquet", "x.parquet", True),
        ("data/train-?.parquet", "data/train-1.parquet", True),
        ("data/[!t]*.parquet", "data/train.parquet", False),
        ("data/[ab]*.parquet", "data/a1.parquet", True),
        ("./data/x.parquet", "data/x.parquet", True),
        ("data/x.parquet", "data/xxparquet", False),
    ],
)
def test_globs_match_as_the_hub_reads_them(pattern: str, path: str, matches: bool) -> None:
    assert (glob_regex(pattern).fullmatch(path) is not None) is matches


def test_shard_regex_takes_only_its_own_split() -> None:
    regex = shard_regex("train")
    assert regex.fullmatch("data/train-00000-of-00002.parquet")
    assert not regex.fullmatch("data/train-extra-00000-of-00001.parquet")
    assert not regex.fullmatch("data/sub/train-00000-of-00001.parquet")
    assert not regex.fullmatch("data/train-0-of-1.parquet")


def test_card_parts_reads_the_header_and_keeps_the_body() -> None:
    assert card_parts(None) == ({}, "")
    assert card_parts("# No header\n") == ({}, "# No header\n")
    meta, body = card_parts("---\nlicense: mit\n---\n# Title\n")
    assert (meta, body) == ({"license": "mit"}, "# Title\n")
    with pytest.raises(CardError):
        card_parts("---\n- a list\n---\n")
    with pytest.raises(CardError):
        card_parts("---\nkey: [unclosed\n---\n")


class TestCheckSplitFiles:
    def test_without_configs_the_hub_naming_decides(self) -> None:
        assert check_split_files(None, None, "train", ["data/train-00000-of-00001.parquet"]) is None
        assert check_split_files(None, None, "train", ["x/train-00000-of-00001.parquet"]) is None
        problem = check_split_files(None, None, "train", ["data/test-00000-of-00001.parquet"])
        assert problem is not None
        assert "not named as shards" in problem
        assert check_split_files(None, None, "train", ["data/train.parquet"]) is not None

    def test_with_configs_the_card_decides(self) -> None:
        card = _card(
            {
                "configs": [
                    {
                        "config_name": "default",
                        "data_files": [
                            {"split": "train", "path": ["a/*.parquet", "b/*.parquet"]},
                            {"split": "test", "path": "t/*.parquet"},
                        ],
                    },
                    {"config_name": "other", "data_files": "o/*.parquet"},
                ]
            }
        )
        assert check_split_files(card, None, "train", ["a/1.parquet", "b/2.parquet"]) is None
        assert check_split_files(card, None, "train", ["t/1.parquet"]) is not None
        assert check_split_files(card, "other", "train", ["o/1.parquet"]) is None
        missing = check_split_files(card, "nope", "train", ["a/1.parquet"])
        assert missing is not None
        assert "no config nope" in missing

    def test_a_file_two_splits_read_is_refused(self) -> None:
        card = _card(
            {
                "configs": [
                    {
                        "config_name": "default",
                        "data_files": [
                            {"split": "train", "path": "data/*.parquet"},
                            {"split": "test", "path": "data/test*.parquet"},
                        ],
                    }
                ]
            }
        )
        problem = check_split_files(card, None, "train", ["data/test-0.parquet"])
        assert problem is not None
        assert "another split" in problem

    def test_an_unreadable_card_is_a_refusal(self) -> None:
        card = _card({"configs": [{"config_name": "default", "data_files": {"train": "x"}}]})
        assert check_split_files(card, None, "train", ["x"]) is not None


class TestMergeCard:
    def test_a_new_card_lists_the_split_and_the_repos_hub_named_splits(self) -> None:
        merged = merge_card(
            None,
            [".gitattributes", "data/test-00000-of-00001.parquet", "LICENSE"],
            "train",
            ["data/train-00000-of-00001.parquet"],
            ["data/train-00000-of-00001.parquet", "saves/train/query.sql"],
            "\n# New\n",
        )
        assert _meta(merged)["configs"] == [
            {
                "config_name": "default",
                "data_files": [
                    {"split": "test", "path": "data/test-00000-of-00001.parquet"},
                    {"split": "train", "path": ["data/train-00000-of-00001.parquet"]},
                ],
            }
        ]
        assert merged.endswith("---\n\n# New\n")

    def test_previous_shards_of_the_split_are_not_listed_again(self) -> None:
        merged = merge_card(
            None,
            ["data/train-00000-of-00002.parquet", "data/train-00001-of-00002.parquet"],
            "train",
            ["data/train-00000-of-00001.parquet"],
            ["data/train-00000-of-00001.parquet"],
            "",
        )
        assert _meta(merged)["configs"][0]["data_files"] == [
            {"split": "train", "path": ["data/train-00000-of-00001.parquet"]}
        ]

    def test_an_existing_card_keeps_its_keys_body_and_other_splits(self) -> None:
        card = _card(
            {
                "license": "mit",
                "configs": [
                    {
                        "config_name": "default",
                        "default": True,
                        "data_files": [
                            {"split": "train", "path": "data/train-*.parquet"},
                            {"split": "urgent", "path": "old/urgent/*.parquet"},
                        ],
                    },
                    {"config_name": "raw", "data_files": "raw/*.jsonl"},
                ],
            },
            body="\n# Tickets\n",
        )
        merged = merge_card(
            card,
            [],
            "urgent",
            ["data/urgent-00000-of-00001.parquet"],
            ["data/urgent-00000-of-00001.parquet"],
            "ignored",
        )
        meta = _meta(merged)
        assert meta["license"] == "mit"
        assert meta["configs"][0]["data_files"] == [
            {"split": "train", "path": "data/train-*.parquet"},
            {"split": "urgent", "path": ["data/urgent-00000-of-00001.parquet"]},
        ]
        assert meta["configs"][1] == {"config_name": "raw", "data_files": "raw/*.jsonl"}
        assert merged.endswith("---\n\n# Tickets\n")

    @pytest.mark.parametrize(
        "data_files",
        [
            [{"split": "train", "path": "data/*.parquet"}],
            [{"split": "train", "path": "**"}],
            "saves/**",
        ],
    )
    def test_a_merge_that_would_change_another_split_is_refused(self, data_files: Any) -> None:
        card = _card({"configs": [{"config_name": "default", "data_files": data_files}]})
        with pytest.raises(CardError, match="would also read"):
            merge_card(
                card,
                [],
                "urgent",
                ["data/urgent-00000-of-00001.parquet"],
                ["data/urgent-00000-of-00001.parquet", "saves/urgent/query.sql"],
                "",
            )

    def test_another_config_reading_the_saves_files_is_refused(self) -> None:
        card = _card(
            {
                "configs": [
                    {"config_name": "default", "data_files": [{"split": "a", "path": "a/*"}]},
                    {"config_name": "all", "data_files": "data/*.parquet"},
                ]
            }
        )
        with pytest.raises(CardError, match="config 'all'"):
            merge_card(
                card,
                [],
                "urgent",
                ["data/urgent-00000-of-00001.parquet"],
                ["data/urgent-00000-of-00001.parquet"],
                "",
            )

    def test_undescribed_data_files_are_refused(self) -> None:
        with pytest.raises(CardError, match="does not describe"):
            merge_card(None, ["train.csv"], "urgent", ["data/u.parquet"], ["data/u.parquet"], "")
        with pytest.raises(CardError, match="does not describe"):
            merge_card(
                None, ["data/train.parquet"], "urgent", ["data/u.parquet"], ["data/u.parquet"], ""
            )

    def test_earlier_saves_are_provenance_not_data(self) -> None:
        merged = merge_card(
            None,
            ["saves/other/query.sql", "saves/other/manifest.json"],
            "urgent",
            ["data/urgent-00000-of-00001.parquet"],
            ["data/urgent-00000-of-00001.parquet"],
            "",
        )
        assert _meta(merged)["configs"][0]["data_files"] == [
            {"split": "urgent", "path": ["data/urgent-00000-of-00001.parquet"]}
        ]
