"""The read-only SQL validator, case for case with the web app's browser-side validator.

Every refused shape below either reaches a file or URL, escapes the allowed views, or writes.
"""

# ruff: noqa: S608 -- the statements under test are built by hand on purpose; none is executed.
from __future__ import annotations

import pytest

from strata_forge.datasets.readonly_sql import (
    is_relation_name,
    leading_keyword,
    validate_read_only_sql,
)

ok = validate_read_only_sql


def refused(sql: str, *sources: str) -> str:
    message = validate_read_only_sql(sql, sources or {"dataset"})
    assert message is not None, sql
    return message


class TestShape:
    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT * FROM dataset",
            "WITH x AS (SELECT 1 AS a) SELECT * FROM x",
            "SUMMARIZE dataset",
            "SELECT 1;",
            'SELECT length("text") AS l, regexp_matches("text", \'x\') FROM dataset',
        ],
    )
    def test_select_with_and_summarize_are_accepted(self, sql: str) -> None:
        assert ok(sql) is None

    @pytest.mark.parametrize("sql", ["", "   ", "\n\t", "-- only a comment", "/* x */"])
    def test_an_empty_statement_is_refused(self, sql: str) -> None:
        assert refused(sql)

    def test_stacked_statements_are_refused(self) -> None:
        assert "One statement" in refused("SELECT 1; DROP TABLE x")
        assert "One statement" in refused("SELECT 1;;")

    @pytest.mark.parametrize(
        "sql",
        [
            "DELETE FROM dataset",
            "UPDATE dataset SET x = 1",
            "CREATE TABLE x AS SELECT 1",
            "ATTACH 'evil.db'",
            "COPY dataset TO 'x.parquet'",
            "INSTALL httpfs",
            "LOAD httpfs",
            "PRAGMA version",
            "SET enable_external_access = true",
            "DESCRIBE dataset",
            "VALUES (1)",
            "FROM dataset",
        ],
    )
    def test_any_other_leading_verb_is_refused(self, sql: str) -> None:
        assert refused(sql)

    @pytest.mark.parametrize(
        "sql",
        [
            "WITH x AS (SELECT 1) INSERT INTO y VALUES (1)",
            "SELECT 1 FROM dataset WHERE 1 IN (SELECT 1); ATTACH 'x'",
            "WITH x AS (SELECT 1) COPY x TO 'out.csv'",
            "SELECT * FROM dataset UNION ALL SELECT * FROM dataset WHERE 1 = (CALL x())",
        ],
    )
    def test_a_write_hidden_after_a_read_is_refused(self, sql: str) -> None:
        assert refused(sql)

    def test_leading_keyword_skips_comments(self) -> None:
        assert leading_keyword("  /* c */ with x as (select 1) select * from x") == "WITH"
        assert leading_keyword("-- note\nSUMMARIZE dataset") == "SUMMARIZE"
        assert leading_keyword("'x'") == ""
        assert leading_keyword("'unterminated") == ""


class TestFilesAndUrls:
    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT * FROM read_csv('http://evil/x.csv')",
            "SELECT * FROM read_parquet('http://evil/x.parquet')",
            "SELECT getenv('PATH')",
            "SELECT * FROM glob('/**')",
            "SELECT * FROM dataset WHERE 1 IN (SELECT 1 FROM read_csv('http://u'))",
            "SELECT (SELECT count(*) FROM \"read_csv\"('https://host/x')) FROM dataset",
            "SELECT getenv /* gap */ ('HOME') FROM dataset",
            "SELECT current_setting('threads') FROM dataset",
            "SELECT getvariable('x') FROM dataset",
            "SELECT (SELECT count(*) FROM duckdb_settings()) FROM dataset",
            "SELECT duckdb_extensions() FROM dataset",
            "SELECT pragma_version() FROM dataset",
            "SELECT which_secret('s3://b', 's3') FROM dataset",
        ],
    )
    def test_file_url_settings_and_catalog_functions_are_refused(self, sql: str) -> None:
        assert refused(sql)

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT * FROM 'https://host/x.parquet'",
            "SELECT * FROM dataset JOIN 'https://host/x.csv' USING (id)",
            "SELECT * FROM dataset, 'https://host/x.csv'",
            "SELECT * FROM dataset WHERE 1 IN (FROM 'https://host/x.csv')",
            "SELECT * FROM (('https://host/x.csv'))",
            "SELECT 1 UNION FROM 'https://host/x.csv'",
            "SUMMARIZE 'https://host/x.csv'",
            "SELECT * FROM (DESCRIBE 'https://host/x.csv')",
            "SELECT * FROM dataset POSITIONAL JOIN LATERAL 'https://host/x.csv'",
            'SELECT * FROM "https://host/x.parquet"',
            "SELECT * FROM x.parquet",
            "SELECT * FROM dataset.parquet",
            "SELECT * FROM other_table",
            "SELECT * FROM read_parquet('https://host/x.parquet')",
            "SELECT * FROM main.read_csv('https://host/x.csv')",
            "SELECT * FROM query('SELECT 1')",
            "SELECT * FROM range(10)",
            "SELECT * FROM dataset, unnest([1, 2])",
            "SELECT * FROM dataset WHERE label IS DISTINCT FROM (SELECT 1 FROM 'x.csv')",
            "SELECT * FROM dataset WHERE 1 IN (SELECT DISTINCT FROM 'x.csv')",
        ],
    )
    def test_only_the_allowed_relations_are_table_sources(self, sql: str) -> None:
        assert refused(sql)

    def test_the_refusal_says_why(self) -> None:
        assert "string literal" in refused("SELECT * FROM 'x.parquet'")
        assert "Table functions" in refused("SELECT * FROM range(3)")
        assert "Qualified" in refused("SELECT * FROM dataset.parquet")
        assert "Unknown table source other" in refused("SELECT * FROM other")
        assert "Disallowed function" in refused("SELECT getenv('HOME')")
        assert "ends where a table source" in refused("SELECT * FROM")


class TestTokenizer:
    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT \"a--\" AS x, read_csv('https://evil/x') FROM dataset",
            "SELECT \"a/*\" AS x, read_csv('https://evil/x') FROM dataset -- */",
            "SELECT '--' AS x, * FROM read_csv('https://evil/x')",
            "SELECT '/*' AS x, * FROM read_csv('https://evil/x') /* */",
            'WITH "https://host/x.parquet" AS (SELECT 1) SELECT * FROM "https://host/x.parquet"',
            "SELECT 1) AS a, 'https://host/x.csv' AS b, (SELECT 1",
            "SELECT (1",
            "SELECT 'abc FROM dataset",
            'SELECT "abc FROM dataset',
            "SELECT $$abc FROM dataset",
            "SELECT 1 FROM dataset /* abc",
            "SELECT E'abc\\' FROM dataset",
            "SELECT $1$x$1$ FROM dataset",
            "SELECT $t$ x $t$ AS s FROM read_csv('https://host/x')",
            "SELECT 'a\\' , read_csv('https://host/x') AS s FROM dataset",
            "SELECT 1 AS a /* /* */ */ , * FROM read_csv('https://host/x')",
        ],
    )
    def test_quotes_and_comments_cannot_hide_a_source(self, sql: str) -> None:
        assert refused(sql)

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT * FROM dataset WHERE x = 'a;b'",
            "SELECT * FROM dataset WHERE t = 'insert'",
            "SELECT 1 -- ; DROP TABLE x\nFROM dataset",
            "SELECT $$it's -- read_csv('x')$$ AS s FROM dataset",
            "SELECT $q$ $$ ; DROP TABLE x $q$ AS s FROM dataset",
            "SELECT E'a\\' , read_csv(1) --' AS s FROM dataset",
            "SELECT 1 AS a /* outer /* inner */ still a comment */ FROM dataset",
            "SELECT 1 AS a /* /* */ read_csv('x') */ FROM dataset",
            'SELECT "a;b" FROM dataset',
            'SELECT "a"";b" FROM dataset',
        ],
    )
    def test_literals_and_comments_are_text(self, sql: str) -> None:
        assert ok(sql) is None

    @pytest.mark.parametrize("space", [chr(c) for c in (0x1680, 0x2028, 0x2029, 0x00A0, 0x3000)])
    def test_non_ascii_outside_quotes_is_refused(self, space: str) -> None:
        assert "Non-ASCII" in refused(
            f"SELECT 1 AS {space}$x$, 42 AS hidden FROM range(3) --$x$ FROM dataset"
        )
        assert "Non-ASCII" in refused(
            f"SELECT 1 AS a, {space}E'\\' , 42 AS hidden FROM range(3) --' FROM dataset"
        )
        assert "Non-ASCII" in refused(f"SELECT 1 FROM dataset{space}")
        assert "Non-ASCII" in refused(f"{space}SELECT 1 FROM dataset")

    def test_non_ascii_is_fine_quoted(self) -> None:
        assert "double-quote" in refused("SELECT café FROM dataset")
        assert ok('SELECT "café" FROM dataset WHERE "text" = \'naïve\' -- über') is None

    @pytest.mark.parametrize("char", ["\x00", "\x01", "\x08", "\x0b", "\x0e", "\x1f", "\x7f"])
    def test_control_characters_are_refused_anywhere(self, char: str) -> None:
        for sql in (
            f"SELECT * FROM dataset{char}",
            f"SELECT 1 AS a{char}, 2 FROM dataset",
            f"SELECT 'a{char}b' FROM dataset",
            f"SELECT 1 FROM dataset -- {char}",
        ):
            assert "Control character" in refused(sql)

    def test_tab_newline_carriage_return_and_form_feed_are_whitespace(self) -> None:
        assert ok("SELECT\t*\r\nFROM\fdataset\n") is None


class TestValuesNeverBecomeNamesOrMessages:
    @pytest.mark.parametrize(
        "sql",
        [
            "WITH c AS (SELECT label, score FROM dataset) PIVOT c ON label USING avg(score)",
            "SELECT * FROM dataset PIVOT (count(*) FOR label IN (0, 1))",
            "SELECT * FROM (PIVOT dataset ON email USING sum(n))",
            "WITH c AS (SELECT a, b FROM dataset) UNPIVOT c ON a, b INTO NAME k VALUE v",
            "SELECT * FROM (UNPIVOT dataset ON COLUMNS(*) INTO NAME k VALUE v)",
            "SELECT * FROM dataset PIVOT_WIDER ON label USING count(*)",
            "SELECT * FROM (PIVOT_LONGER dataset ON a INTO NAME k VALUE v)",
        ],
    )
    def test_pivot_and_unpivot_are_refused(self, sql: str) -> None:
        assert "column names" in refused(sql)

    def test_a_column_named_pivot_is_double_quoted(self) -> None:
        assert ok('SELECT "pivot", "unpivot" FROM dataset') is None

    def test_error_is_refused(self) -> None:
        assert "Disallowed function" in refused("SELECT error(text) FROM dataset")
        assert "Disallowed function" in refused('SELECT "error"(text) FROM dataset')
        assert ok('SELECT "error" FROM dataset') is None


class TestScope:
    def test_distinct_from_is_an_operator(self) -> None:
        assert ok("SELECT * FROM dataset WHERE label IS DISTINCT FROM score") is None
        assert ok("SELECT * FROM dataset WHERE label IS NOT DISTINCT FROM 1") is None

    def test_a_cte_is_scoped_to_the_group_that_defines_it(self) -> None:
        assert refused(
            "SELECT * FROM (WITH duckdb_views AS (SELECT 1) SELECT 1) AS a, duckdb_views"
        )
        assert "Unknown table source c" in refused(
            "SELECT * FROM (WITH c AS (SELECT 1) SELECT 1) AS a, c"
        )
        assert ok("WITH a AS (SELECT * FROM dataset) SELECT * FROM (SELECT * FROM a) AS s") is None
        assert ok("WITH a AS (SELECT 1 AS x), b AS (SELECT * FROM a) SELECT * FROM b") is None
        assert ok("WITH RECURSIVE t(x) USING KEY (x) AS (SELECT 1) SELECT * FROM t") is None
        assert ok("WITH RECURSIVE t USING KEY (x) AS (SELECT 1 AS x) SELECT * FROM t") is None
        assert refused("WITH RECURSIVE t(x) USING KEY (x) AS (SELECT 1) SELECT * FROM key")

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT * FROM duckdb_views",
            "SELECT * FROM pg_class",
            "SELECT * FROM sqlite_master",
            "SELECT * FROM information_schema.tables",
            "WITH duckdb_views AS (SELECT 1) SELECT * FROM duckdb_views",
        ],
    )
    def test_catalog_objects_are_never_sources(self, sql: str) -> None:
        assert refused(sql)

    @pytest.mark.parametrize(
        "word", ["set", "load", "copy", "call", "merge", "update", "export", "import"]
    )
    def test_a_reserved_word_column_is_double_quoted(self, word: str) -> None:
        assert f'double-quote it ("{word}")' in refused(f"SELECT {word} FROM dataset")
        assert ok(f'SELECT "{word}" FROM dataset') is None

    def test_several_named_views_are_readable_and_nothing_else(self) -> None:
        views = {"conv_v12_train", "conv_v12_test"}
        sql = "SELECT * FROM conv_v12_train UNION ALL SELECT * FROM conv_v12_test"
        assert validate_read_only_sql(sql, views) is None
        assert validate_read_only_sql("SELECT * FROM conv_v11_train", views) is not None
        # The default relation is not readable unless named.
        assert validate_read_only_sql("SELECT * FROM dataset", views) is not None
        # A name offered as a source that is not a plain name is still never readable.
        assert validate_read_only_sql("SELECT * FROM duckdb_views", {"duckdb_views"}) is not None
        assert validate_read_only_sql('SELECT * FROM "Mixed"', {"Mixed"}) is not None

    def test_relation_names(self) -> None:
        assert is_relation_name("conv_v12_train")
        assert not is_relation_name("Conv")
        assert not is_relation_name("duckdb_x")
        assert not is_relation_name("information_schema")
        assert not is_relation_name("a-b")
        assert not is_relation_name("1a")


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM dataset",
        'SELECT "label", count(*) AS n FROM dataset GROUP BY 1 ORDER BY n DESC',
        'SELECT (floor(length("text")/50)*50) AS len, count(*) AS n FROM dataset GROUP BY 1',
        "SUMMARIZE dataset",
        "SUMMARIZE SELECT label FROM dataset",
        "summarize dataset;",
        "WITH a AS (SELECT * FROM dataset), b AS MATERIALIZED (SELECT * FROM a) "
        'SELECT * FROM b JOIN a USING ("label")',
        "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n < 5) "
        "SELECT * FROM r",
        'SELECT * FROM "dataset" AS d LEFT JOIN (SELECT "label", count(*) AS n FROM DATASET '
        'GROUP BY 1) c ON d."label" = c."label"',
        "SELECT * FROM dataset a, dataset b WHERE a.label = b.label LIMIT 5",
        "SELECT * FROM dataset t(x, y) LIMIT 5",
        "SELECT * FROM dataset, LATERAL (SELECT 1 AS one)",
        "SELECT * FROM (VALUES (1, 'a'), (2, 'b')) AS v(id, name)",
        "SELECT quantile_cont(score, [0.25, 0.5, 0.75]) AS q FROM dataset",
        'SELECT "text", row_number() OVER (PARTITION BY "label" ORDER BY "score" DESC) AS rk '
        "FROM dataset QUALIFY rk <= 3",
        'SELECT extract(year FROM ts) AS y, substring("text" FROM 1 FOR 5) AS head FROM dataset',
        "SELECT unnest(string_split(\"text\", ' ')) AS word FROM dataset",
        "SELECT * FROM dataset WHERE \"text\" = '-- not a comment' OR \"text\" LIKE '%read_csv(%'",
        "SELECT * FROM dataset WHERE \"text\" = 'x; FROM ''https://h/x.parquet''' -- trailing",
        'SELECT "update", "from", "insert" FROM dataset',
    ],
)
def test_legitimate_queries_are_accepted(sql: str) -> None:
    assert ok(sql) is None
