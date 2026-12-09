"""Reading a dataset card's split layout and merging one split into it, exactly."""

from __future__ import annotations

import time
from typing import Any

import pytest
import yaml

from strata_forge.pipelines._dataset_card import (
    CardError,
    card_parts,
    check_split_files,
    glob_match,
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
    assert glob_match(pattern, path) is matches


@pytest.mark.parametrize(
    ("pattern", "path", "matches"),
    [
        ("**", "a/b/c.parquet", True),
        ("saves/**", "saves/urgent/query.sql", True),
        ("data/**/x.parquet", "data/x.parquet", True),
        ("data/a**b.parquet", "data/a/b.parquet", False),
        ("data/[0-9][0-9].parquet", "data/42.parquet", True),
        ("data/[^0-9]*.parquet", "data/42.parquet", False),
        ("data/*a*a*a*a*b", "data/" + "a" * 40, False),
    ],
)
def test_globstars_classes_and_stars(pattern: str, path: str, matches: bool) -> None:
    assert glob_match(pattern, path) is matches


def test_a_crafted_pattern_cannot_stall_the_run() -> None:
    started = time.monotonic()
    path = "/".join(["d"] * 40)
    assert glob_match("**/" * 18 + "x.parquet", path) is False
    assert glob_match("*" + "a*" * 400 + "b", "a" * 500) is False
    assert time.monotonic() - started < 1.0


@pytest.mark.parametrize(
    "pattern", ["[^]x", "data/[x", "data/[]", "data/[z-a].parquet", "x" * 2000]
)
def test_a_malformed_pattern_is_a_card_error(pattern: str) -> None:
    with pytest.raises(CardError):
        glob_match(pattern, "data/x.parquet")
    card = _card(
        {
            "configs": [
                {"config_name": "default", "data_files": [{"split": "train", "path": pattern}]}
            ]
        }
    )
    problem = check_split_files(card, None, "train", ["data/x.parquet"])
    assert problem is not None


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
    # A byte order mark before the header does not hide it.
    assert card_parts("\ufeff---\nlicense: mit\n---\n")[0] == {"license": "mit"}
    with pytest.raises(CardError):
        card_parts("---\n- a list\n---\n")
    with pytest.raises(CardError):
        card_parts("---\nkey: [unclosed\n---\n")


class TestCheckSplitFiles:
    def test_without_configs_the_hub_naming_decides(self) -> None:
        assert check_split_files(None, None, "train", ["data/train-00000-of-00001.parquet"]) is None
        # The full path decides, not the base name: a test directory's shard is not train.
        assert check_split_files(None, None, "train", ["test/train-00000-of-00001.parquet"])
        assert check_split_files(None, None, "train", ["x/train-00000-of-00001.parquet"])
        problem = check_split_files(None, None, "train", ["data/test-00000-of-00001.parquet"])
        assert problem is not None
        assert "are not shards of split" in problem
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
            read=[],
        )
        assert _meta(merged.text)["configs"] == [
            {
                "config_name": "default",
                "data_files": [
                    {"split": "test", "path": "data/test-00000-of-00001.parquet"},
                    {"split": "train", "path": ["data/train-00000-of-00001.parquet"]},
                ],
            }
        ]
        assert merged.text.endswith("---\n\n# New\n")

    def test_previous_shards_of_the_split_are_not_listed_again(self) -> None:
        merged = merge_card(
            None,
            ["data/train-00000-of-00002.parquet", "data/train-00001-of-00002.parquet"],
            "train",
            ["data/train-00000-of-00001.parquet"],
            ["data/train-00000-of-00001.parquet"],
            "",
            read=[(None, "train")],
        )
        assert _meta(merged.text)["configs"][0]["data_files"] == [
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
            read=[(None, "urgent")],
        )
        meta = _meta(merged.text)
        assert meta["license"] == "mit"
        assert meta["configs"][0]["data_files"] == [
            {"split": "train", "path": "data/train-*.parquet"},
            {"split": "urgent", "path": ["data/urgent-00000-of-00001.parquet"]},
        ]
        assert meta["configs"][1] == {"config_name": "raw", "data_files": "raw/*.jsonl"}
        assert merged.text.endswith("---\n\n# Tickets\n")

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
        with pytest.raises(CardError, match="writes or deletes"):
            merge_card(
                card,
                [],
                "urgent",
                ["data/urgent-00000-of-00001.parquet"],
                ["data/urgent-00000-of-00001.parquet", "saves/urgent/query.sql"],
                "",
                read=[],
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
                read=[],
            )

    def test_undescribed_data_files_are_refused(self) -> None:
        with pytest.raises(CardError, match="does not describe"):
            merge_card(
                None,
                ["train.csv"],
                "urgent",
                ["data/u.parquet"],
                ["data/u.parquet"],
                "",
                read=[],
            )
        with pytest.raises(CardError, match="does not describe"):
            merge_card(
                None,
                ["data/train.parquet"],
                "urgent",
                ["data/u.parquet"],
                ["data/u.parquet"],
                "",
                read=[],
            )

    def test_an_existing_split_the_save_did_not_read_is_never_overwritten(self) -> None:
        shards = ["data/test-00000-of-00001.parquet"]
        as_files = ["data/test-00000-of-00003.parquet"]
        as_card = _card(
            {
                "configs": [
                    {"config_name": "default", "data_files": [{"split": "test", "path": "t/*"}]}
                ]
            }
        )
        for card, existing in ((None, as_files), (as_card, [])):
            with pytest.raises(CardError, match="did not read it"):
                merge_card(card, existing, "test", shards, shards, "", read=[])
            merged = merge_card(card, existing, "test", shards, shards, "", read=[(None, "test")])
            assert _meta(merged.text)["configs"][0]["data_files"][-1]["path"] == shards

    def test_reading_a_split_through_another_config_grants_nothing(self) -> None:
        card = _card(
            {
                "configs": [
                    {
                        "config_name": "default",
                        "data_files": [{"split": "train", "path": "data/train-*.parquet"}],
                    },
                    {"config_name": "raw", "data_files": [{"split": "train", "path": "raw/*"}]},
                ]
            }
        )
        existing = ["data/train-00000-of-00001.parquet", "raw/a.parquet"]
        shards = ["data/train-00000-of-00002.parquet", "data/train-00001-of-00002.parquet"]
        with pytest.raises(CardError, match="did not read it"):
            merge_card(card, existing, "train", shards, shards, "", read=[("raw", "train")])
        for read in ([(None, "train")], [("default", "train")]):
            merged = merge_card(card, existing, "train", shards, shards, "", read=read)
            assert merged.config == "default"
        # With no configs in the card the Hub exposes only `default`: a named config grants nothing.
        hub_named = ["data/train-00000-of-00001.parquet"]
        with pytest.raises(CardError, match="did not read it"):
            merge_card(None, hub_named, "train", shards, shards, "", read=[("raw", "train")])
        merge_card(None, hub_named, "train", shards, shards, "", read=[("default", "train")])

    def test_a_config_listing_a_file_the_save_deletes_is_refused(self) -> None:
        card = _card(
            {
                "configs": [
                    {
                        "config_name": "default",
                        "data_files": [{"split": "clean", "path": "data/clean-*.parquet"}],
                    },
                    {
                        "config_name": "pinned",
                        "data_files": [
                            {"split": "train", "path": "data/clean-00000-of-00002.parquet"}
                        ],
                    },
                ]
            }
        )
        existing = ["data/clean-00000-of-00002.parquet", "data/clean-00001-of-00002.parquet"]
        shards = ["data/clean-00000-of-00001.parquet"]
        with pytest.raises(CardError, match="writes or deletes"):
            merge_card(card, existing, "clean", shards, shards, "", read=[(None, "clean")])

    def test_the_split_lands_in_the_default_config_and_says_which(self) -> None:
        card = _card(
            {
                "configs": [
                    {"config_name": "raw", "data_files": [{"split": "a", "path": "r/*"}]},
                    {
                        "config_name": "main",
                        "default": True,
                        "data_files": [{"split": "a", "path": "m/*"}],
                    },
                ]
            }
        )
        merged = merge_card(card, [], "new", ["data/n.parquet"], ["data/n.parquet"], "", read=[])
        assert merged.config == "main"
        assert _meta(merged.text)["configs"][1]["data_files"][-1] == {
            "split": "new",
            "path": ["data/n.parquet"],
        }
        fresh = merge_card(None, [], "new", ["data/n.parquet"], ["data/n.parquet"], "", read=[])
        assert fresh.config == "default"

    def test_earlier_saves_are_provenance_not_data(self) -> None:
        merged = merge_card(
            None,
            ["saves/other/query.sql", "saves/other/manifest.json"],
            "urgent",
            ["data/urgent-00000-of-00001.parquet"],
            ["data/urgent-00000-of-00001.parquet"],
            "",
            read=[],
        )
        assert _meta(merged.text)["configs"][0]["data_files"] == [
            {"split": "urgent", "path": ["data/urgent-00000-of-00001.parquet"]}
        ]
