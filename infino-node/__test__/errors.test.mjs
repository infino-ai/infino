// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors
//
// Hosted-API error status. A failure the hosted service reported is
// rethrown unchanged except for one added property: `status`, the HTTP
// status the API actually returned, so callers branch on a number instead
// of regexing message text. Local (embedded) connections are untouched.
//
// The hosted-path tests run a stub API server on a worker thread — the
// SDK's calls are synchronous and would deadlock a same-thread server.

import test from "node:test";
import assert from "node:assert/strict";
import { Worker } from "node:worker_threads";

import { connect, IndexSpec } from "../infino/index.js";

// A one-route HTTP stub: every request gets `status` + `body` back.
const SERVER_SRC = `
  const { parentPort, workerData } = require("node:worker_threads");
  const http = require("node:http");
  const server = http.createServer((req, res) => {
    res.writeHead(workerData.status, { "content-type": "application/json" });
    res.end(workerData.body);
  });
  server.listen(0, "127.0.0.1", () => parentPort.postMessage(server.address().port));
`;

async function withStubApi(status, body, run) {
  const worker = new Worker(SERVER_SRC, { eval: true, workerData: { status, body } });
  const port = await new Promise((resolve) => worker.once("message", resolve));
  try {
    run(connect(`http://127.0.0.1:${port}/yelp`, { apiKey: "test-key" }));
  } finally {
    await worker.terminate();
  }
}

const throws = (fn) => {
  try {
    fn();
  } catch (e) {
    return e;
  }
  assert.fail("expected the call to throw");
};

// --- hosted path: `.status` = what the API returned ---

test("hosted 409 create carries status 409 and the API's message", async () => {
  await withStubApi(409, '{"error":"database already exists: cust_x/yelp"}', (db) => {
    const e = throws(() => db.createDatabase());
    assert.equal(e.status, 409);
    // The stable message prefix separates a duplicate from a bad argument.
    assert.match(e.message, /^AlreadyExists: /);
    // The API's own words stay visible.
    assert.match(e.message, /database already exists/);
  });
});

test("hosted 404 carries status 404", async () => {
  await withStubApi(404, '{"error":"database does not exist"}', (db) => {
    const e = throws(() => db.openTable("t"));
    assert.equal(e.status, 404);
  });
});

test("hosted 503 carries status 503 (transient — caller can retry)", async () => {
  await withStubApi(503, '{"error":"no capacity to activate database"}', (db) => {
    const e = throws(() => db.listTables());
    assert.equal(e.status, 503);
    // Typed by prefix, so a caller can tell it apart and retry.
    assert.match(e.message, /^Unavailable: /);
    assert.match(e.message, /no capacity/);
  });
});

test("hosted 500 carries status 500", async () => {
  await withStubApi(500, '{"error":"boom"}', (db) => {
    const e = throws(() => db.listTables());
    assert.equal(e.status, 500);
  });
});

test("hosted 401 carries status 401 and says the key was refused", async () => {
  await withStubApi(401, '{"error":"invalid api key"}', (db) => {
    const e = throws(() => db.listTables());
    assert.equal(e.status, 401);
    assert.match(e.message, /the key was refused for this call/);
    assert.match(e.message, /invalid api key/);
  });
});

test("hosted 403 carries status 403 and the API's own reason", async () => {
  await withStubApi(403, '{"error":"free plan row limit reached: 1000 of 1000 rows stored"}', (db) => {
    const e = throws(() => db.listTables());
    assert.equal(e.status, 403);
    assert.match(e.message, /row limit reached/);
  });
});

// A stub that accepts the connection and never answers.
const SILENT_SRC = `
  const { parentPort } = require("node:worker_threads");
  const net = require("node:net");
  const server = net.createServer(() => {});
  server.listen(0, "127.0.0.1", () => parentPort.postMessage(server.address().port));
`;

test("hosted request past requestTimeoutMs throws Unavailable", async () => {
  const worker = new Worker(SILENT_SRC, { eval: true });
  const port = await new Promise((resolve) => worker.once("message", resolve));
  try {
    const db = connect(`http://127.0.0.1:${port}/yelp`, {
      apiKey: "test-key",
      requestTimeoutMs: 300,
    });
    const start = Date.now();
    const e = throws(() => db.listTables());
    assert.ok(Date.now() - start < 4000, `waited ${Date.now() - start} ms`);
    assert.match(e.message, /^Unavailable: /);
  } finally {
    await worker.terminate();
  }
});

test("a zero or negative requestTimeoutMs is refused at connect", () => {
  for (const requestTimeoutMs of [0, -1]) {
    const e = throws(() =>
      connect("http://127.0.0.1:1/yelp", { apiKey: "test-key", requestTimeoutMs }),
    );
    assert.equal(e.code, "InvalidArg");
  }
});

test("plain http to a remote host needs allowHttp", () => {
  // `.invalid` never resolves; connect does not touch the network.
  const uri = "http://search.invalid:8080/yelp";
  const e = throws(() => connect(uri, { apiKey: "test-key" }));
  assert.match(e.message, /allow-http/);
  connect(uri, { apiKey: "test-key", allowHttp: true });
});

// --- local path: untouched — no status, addon error rethrown as-is ---

test("local duplicate createTable throws the addon error with no status", () => {
  const db = connect("memory://");
  const make = () => db.createTable("docs", { title: "large_utf8" }, new IndexSpec().fts("title"));
  make();
  const e = throws(make);
  assert.equal(e.status, undefined);
  assert.equal(e.code, "InvalidArg");
  assert.match(e.message, /^AlreadyExists: /);
});

test("local openTable of a missing table throws the addon error with no status", () => {
  const db = connect("memory://");
  const e = throws(() => db.openTable("missing"));
  assert.equal(e.status, undefined);
  assert.equal(e.code, "GenericFailure");
  assert.match(e.message, /^NotFound: /);
});

test("local unimplemented SQL throws an Unsupported error", () => {
  // A valid read the engine does not implement: not a bad argument
  // (InvalidArg), and prefixed so a caller can tell it apart. A write is a
  // bad argument, refused as read-only.
  const db = connect("memory://");
  db.createTable("docs", { title: "large_utf8" }, new IndexSpec().fts("title"));
  const e = throws(() =>
    db.querySql("SELECT title FROM docs ORDER BY title FETCH FIRST 1 ROWS WITH TIES"),
  );
  assert.equal(e.code, "GenericFailure");
  assert.match(e.message, /^Unsupported: /);
  const write = throws(() => db.querySql("ALTER TABLE docs ADD COLUMN y int"));
  assert.equal(write.code, "InvalidArg");
  assert.match(write.message, /read-only/);
});

test("local query failures are untouched", () => {
  const db = connect("memory://");
  const e = throws(() => db.querySql("definitely not sql"));
  assert.equal(e.status, undefined);
  assert.equal(typeof e.code, "string");
});
