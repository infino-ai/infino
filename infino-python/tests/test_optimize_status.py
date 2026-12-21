"""`optimize_status`, and `optimize` bringing an old table to the current format."""

import pathlib
import shutil

import infino
import pyarrow as pa
import pytest

# A three-superfile table whose full-text index an older engine wrote, so it
# is genuinely behind what this engine writes. Shared with the crate's tests.
OLD_FORMAT_FIXTURE = (
    pathlib.Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "old_format_fts_table"
)
# Superfiles in that fixture.
OLD_FORMAT_SUPERFILES = 3
# A term every row of the fixture carries.
SHARED_TERM = "shared"
# Upper bound on hits for a fixture-wide search; above its row count.
ALL_HITS = 1000
# A seal-takeover age past what 32 bits of milliseconds can hold (~49 days).
LONG_SEAL_TIMEOUT_MS = 2**40
# Where the catalog keeps its own records, beside each table's subtree.
CATALOG_DIR = "_catalog"
# Options that also re-tokenize superfiles an older analysis wrote.
REANALYZING = infino.OptimizeOptions(reanalyze=True)


def _title_schema() -> pa.Schema:
    return pa.schema([pa.field("title", pa.large_utf8(), nullable=False)])


def _old_format_table(root: pathlib.Path) -> infino.Table:
    """Register a `title` table under `root`, then swap its subtree for a copy
    of the old-format fixture, so the catalog opens the stale table."""
    db = infino.connect(str(root))
    db.create_table("legacy", _title_schema(), infino.IndexSpec().fts("title"))
    [location] = [p for p in root.iterdir() if p.name != CATALOG_DIR]
    shutil.rmtree(location)
    shutil.copytree(OLD_FORMAT_FIXTURE, location)
    # A fresh connection, so no handle cached over the replaced subtree.
    return infino.connect(str(root)).open_table("legacy")


def _hits(table: infino.Table, term: str) -> int:
    return table.bm25_search("title", term, k=ALL_HITS).num_rows


def test_a_memory_table_has_no_status():
    db = infino.connect("memory://")
    table = db.create_table("docs", _title_schema(), infino.IndexSpec().fts("title"))
    with pytest.raises(RuntimeError, match="requires a storage backend"):
        table.optimize_status()


def test_a_table_this_engine_wrote_is_current(tmp_path):
    table = infino.connect(str(tmp_path)).create_table(
        "docs", _title_schema(), infino.IndexSpec().fts("title")
    )
    table.append([{"title": "a fresh row"}])
    table.append([{"title": "another fresh row"}])

    status = table.optimize_status()
    assert status.is_current
    assert status.superfiles == 2
    assert status.needing_upgrade == 0
    assert status.awaiting_reanalysis == 0
    assert status.bytes_to_upgrade == 0
    assert status.unrepairable_columns == []
    assert status.inconsistent_footers == []


def test_a_reanalyzing_optimize_upgrades_what_the_status_names(tmp_path):
    table = _old_format_table(tmp_path)
    before = _hits(table, SHARED_TERM)
    assert before > 0

    status = table.optimize_status(REANALYZING)
    assert not status.is_current, status
    assert status.superfiles == OLD_FORMAT_SUPERFILES
    assert status.needing_upgrade == OLD_FORMAT_SUPERFILES
    assert status.bytes_to_upgrade > 0
    assert status.awaiting_reanalysis == 0

    table.optimize(REANALYZING)

    assert table.optimize_status(REANALYZING).is_current
    assert table.optimize_status().is_current
    assert _hits(table, SHARED_TERM) == before


def test_a_default_optimize_reports_terms_it_leaves_stale(tmp_path):
    # Every fixture superfile holds terms an older analysis produced, which
    # only a re-analyzing optimize repairs: a default one brings the layout
    # current and reports the terms it left.
    table = _old_format_table(tmp_path)

    status = table.optimize_status()
    assert not status.is_current
    assert status.awaiting_reanalysis == OLD_FORMAT_SUPERFILES

    table.optimize()

    after = table.optimize_status()
    assert after.needing_upgrade == 0
    assert after.bytes_to_upgrade == 0
    assert after.awaiting_reanalysis > 0
    assert not after.is_current


def test_a_long_seal_timeout_is_passed_through(tmp_path):
    table = _old_format_table(tmp_path)
    table.optimize(
        infino.OptimizeOptions(reanalyze=True, stale_seal_timeout_ms=LONG_SEAL_TIMEOUT_MS)
    )
    assert table.optimize_status(REANALYZING).is_current


def test_a_negative_seal_timeout_is_rejected():
    with pytest.raises(OverflowError):
        infino.OptimizeOptions(stale_seal_timeout_ms=-1)
