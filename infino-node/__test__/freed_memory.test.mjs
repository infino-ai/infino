// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors
//
// Memory the process freed, but glibc still holds, counts against the process memory limit. A
// query that finds the process over its limit for that alone gives it back to the OS, and runs.
//
// The engine's own tests run on mimalloc; the addon uses Node's allocator.

import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const LIMIT_BYTES = 400 * 1024 * 1024;
/** The script takes about a second. */
const TIMEOUT_MS = 120_000;

// Its own process: the limit is read from the config once, and belongs to the whole process.
const SCRIPT = String.raw`
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { setTimeout as delay } from "node:timers/promises";
import { Field, Int32, Schema } from "apache-arrow";
import { connect, IndexSpec } from "../infino/index.js";

const [uri, limit] = [process.argv[1], Number(process.argv[2])];
const anonBytes = () =>
  Number(/^RssAnon:\s+(\d+)/m.exec(readFileSync("/proc/self/status", "utf8"))[1]) * 1024;

const db = connect(uri);
const schema = new Schema([new Field("n", new Int32(), false)]);
db.createTable("numbers", schema, new IndexSpec()).append([{ n: 7 }]);

// Pieces small enough for glibc to keep, and one more left in use above them, so freeing the rest
// does not shrink the heap.
const PIECE = 64 * 1024;
let pieces = Array.from({ length: (limit * 1.5) / PIECE }, () => new Uint8Array(PIECE).fill(1));
const inUse = new Uint8Array(PIECE).fill(1);
pieces = null;
// V8 frees what it collected on another thread.
for (let i = 0; i < 5; i++) {
  globalThis.gc();
  await delay(100);
}
assert.ok(process.memoryUsage().arrayBuffers < limit / 10, "V8 still holds the pieces");
assert.ok(anonBytes() > limit, "glibc gave the memory back itself");

db.querySql("SELECT n FROM numbers WHERE n = 7");
assert.ok(anonBytes() < limit, "not given back");
assert.equal(inUse[0], 1);
`;

test(
  "a query gives freed memory back before it is refused",
  { skip: !process.report.getReport().header.glibcVersionRuntime },
  () => {
    const dir = mkdtempSync(join(tmpdir(), "infino-freed-"));
    mkdirSync(join(dir, "config", "infino"), { recursive: true });
    writeFileSync(
      join(dir, "config", "infino", "config.yaml"),
      `memory:\n  process_limit_bytes: ${LIMIT_BYTES}\n`,
    );
    const done = spawnSync(
      process.execPath,
      ["--expose-gc", "--input-type=module", "-e", SCRIPT, join(dir, "db"), String(LIMIT_BYTES)],
      {
        cwd: fileURLToPath(new URL(".", import.meta.url)),
        env: { ...process.env, XDG_CONFIG_HOME: join(dir, "config") },
        encoding: "utf8",
        timeout: TIMEOUT_MS,
      },
    );
    assert.equal(done.status, 0, done.stderr || String(done.error));
  },
);
