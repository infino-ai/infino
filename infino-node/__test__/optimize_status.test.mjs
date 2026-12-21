// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors
//
// `optimizeStatus`, and `optimize` bringing an old table to the current
// format. Mirrors infino-python/tests/test_optimize_status.py.

import test from "node:test";
import assert from "node:assert/strict";
import { cpSync, mkdtempSync, readdirSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

import { connect, IndexSpec } from "../infino/index.js";
import { Schema, Field, LargeUtf8 } from "apache-arrow";

// A three-superfile table whose full-text index an older engine wrote, so it
// is genuinely behind what this engine writes. Shared with the crate's tests.
const OLD_FORMAT_FIXTURE = fileURLToPath(
  new URL("../../tests/fixtures/old_format_fts_table", import.meta.url),
);
// Superfiles in that fixture.
const OLD_FORMAT_SUPERFILES = 3;
// A term every row of the fixture carries.
const SHARED_TERM = "shared";
// Upper bound on hits for a fixture-wide search; above its row count.
const ALL_HITS = 1000;
// A seal-takeover age past what 32 bits of milliseconds can hold (~49 days).
const LONG_SEAL_TIMEOUT_MS = 2 ** 40;
// Where the catalog keeps its own records, beside each table's subtree.
const CATALOG_DIR = "_catalog";
// Options that also re-tokenize superfiles an older analysis wrote.
const REANALYZING = { reanalyze: true };

const titleSchema = () => new Schema([new Field("title", new LargeUtf8(), false)]);

const tempRoot = () => mkdtempSync(join(tmpdir(), "infino-node-optimize-"));

// Register a `title` table under `root`, then swap its subtree for a copy of
// the old-format fixture, so the catalog opens the stale table.
function oldFormatTable(root) {
  connect(root).createTable("legacy", titleSchema(), new IndexSpec().fts("title"));
  const [location] = readdirSync(root).filter((name) => name !== CATALOG_DIR);
  rmSync(join(root, location), { recursive: true });
  cpSync(OLD_FORMAT_FIXTURE, join(root, location), { recursive: true });
  // A fresh connection, so no handle cached over the replaced subtree.
  return connect(root).openTable("legacy");
}

const hits = (table, term) => table.bm25Search("title", term, ALL_HITS).length;

test("a memory table has no status", () => {
  const table = connect("memory://").createTable("docs", titleSchema(), new IndexSpec().fts("title"));
  assert.throws(() => table.optimizeStatus(), (e) => {
    assert.equal(e.code, "InvalidArg");
    assert.match(e.message, /requires durable storage/);
    return true;
  });
});

test("a table this engine wrote is current", () => {
  const table = connect(tempRoot()).createTable("docs", titleSchema(), new IndexSpec().fts("title"));
  table.append([{ title: "a fresh row" }]);
  table.append([{ title: "another fresh row" }]);

  assert.deepEqual(table.optimizeStatus(), {
    superfiles: 2,
    needingUpgrade: 0,
    bytesToUpgrade: 0,
    awaitingReanalysis: 0,
    unrepairableColumns: [],
    inconsistentFooters: [],
    isCurrent: true,
  });
});

test("a reanalyzing optimize upgrades what the status names", () => {
  const table = oldFormatTable(tempRoot());
  const before = hits(table, SHARED_TERM);
  assert.ok(before > 0);

  const status = table.optimizeStatus(REANALYZING);
  assert.equal(status.isCurrent, false);
  assert.equal(status.superfiles, OLD_FORMAT_SUPERFILES);
  assert.equal(status.needingUpgrade, OLD_FORMAT_SUPERFILES);
  assert.ok(status.bytesToUpgrade > 0);
  assert.equal(status.awaitingReanalysis, 0);

  table.optimize(REANALYZING);

  assert.equal(table.optimizeStatus(REANALYZING).isCurrent, true);
  assert.equal(table.optimizeStatus().isCurrent, true);
  assert.equal(hits(table, SHARED_TERM), before);
});

test("a default optimize reports terms it leaves stale", () => {
  // Every fixture superfile holds terms an older analysis produced, which
  // only a re-analyzing optimize repairs: a default one brings the layout
  // current and reports the terms it left.
  const table = oldFormatTable(tempRoot());

  const status = table.optimizeStatus();
  assert.equal(status.isCurrent, false);
  assert.equal(status.awaitingReanalysis, OLD_FORMAT_SUPERFILES);

  table.optimize();

  const after = table.optimizeStatus();
  assert.equal(after.needingUpgrade, 0);
  assert.equal(after.bytesToUpgrade, 0);
  assert.ok(after.awaitingReanalysis > 0);
  assert.equal(after.isCurrent, false);
});

test("a long seal timeout is passed through", () => {
  const table = oldFormatTable(tempRoot());
  table.optimize({ ...REANALYZING, staleSealTimeoutMs: LONG_SEAL_TIMEOUT_MS });
  assert.equal(table.optimizeStatus(REANALYZING).isCurrent, true);
});

test("a negative seal timeout is rejected", () => {
  const table = oldFormatTable(tempRoot());
  assert.throws(() => table.optimizeStatus({ staleSealTimeoutMs: -1 }), (e) => {
    assert.equal(e.code, "InvalidArg");
    assert.match(e.message, /must not be negative/);
    return true;
  });
});
