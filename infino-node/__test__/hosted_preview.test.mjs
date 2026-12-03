// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors
//
// The preview operations of Infino Cloud, from Node. A local connection
// refuses every one of them. Against a stub endpoint, each sends the request
// its route takes and returns the service's JSON as an object.
//
// The stub runs on a worker thread: the SDK's calls are synchronous and
// would deadlock a same-thread server.

import test from "node:test";
import assert from "node:assert/strict";
import { Worker } from "node:worker_threads";

import { connect } from "../infino/index.js";

const JOB = "hydrate/cust_example/analytics/support_tickets";

// Every preview operation, as a call on a connection.
const CALLS = {
  find: (db) => db.find("t", "body", "x"),
  validate: (db) => db.validate("t", "body", "SELECT 1", [{ id: 1 }]),
  joinKeys: (db) => db.joinKeys(["a", "b"]),
  tableCard: (db) => db.tableCard("t"),
  promptCards: (db) => db.promptCards(["a", "b"]),
  subAgent: (db) => db.subAgent("why?"),
  graphExpand: (db) => db.graphExpand("t", [{ id: 1 }]),
  graphFacts: (db) => db.graphFacts("SELECT 1 FROM facts"),
  load: (db) => db.load({ source: { kind: "prefix", prefix: "staged/" } }),
  loadStatus: (db) => db.loadStatus("t"),
  loadPlanStatus: (db) => db.loadPlanStatus("p"),
  cancelLoad: (db) => db.cancelLoad("t"),
  sync: (db) => db.sync("t"),
};

const throws = (fn) => {
  try {
    fn();
  } catch (e) {
    return e;
  }
  assert.fail("expected the call to throw");
};

test("a local connection refuses every preview operation", () => {
  const db = connect("memory://");
  for (const [name, call] of Object.entries(CALLS)) {
    const e = throws(() => call(db));
    assert.match(e.message, /^Unsupported: /, name);
    assert.match(e.message, /needs an Infino Cloud connection/, name);
    assert.equal(e.status, undefined, name);
  }
});

test("every preview operation is a method of Connection", () => {
  const db = connect("memory://");
  for (const name of Object.keys(CALLS)) assert.equal(typeof db[name], "function", name);
});

// A one-request stub: answers `status` + `body` and reports what it was sent.
const SERVER_SRC = `
  const { parentPort, workerData } = require("node:worker_threads");
  const http = require("node:http");
  const server = http.createServer((req, res) => {
    let body = "";
    req.on("data", (chunk) => (body += chunk));
    req.on("end", () => {
      parentPort.postMessage({ seen: { method: req.method, url: req.url, auth: req.headers.authorization, body } });
      res.writeHead(workerData.status, { "content-type": "application/json" });
      res.end(workerData.body);
    });
  });
  server.listen(0, "127.0.0.1", () => parentPort.postMessage({ port: server.address().port }));
`;

async function withStubApi(status, answer, run) {
  const body = answer === undefined ? "" : JSON.stringify(answer);
  const worker = new Worker(SERVER_SRC, { eval: true, workerData: { status, body } });
  const messages = [];
  let wake;
  worker.on("message", (m) => {
    messages.push(m);
    wake?.();
  });
  const next = async () => {
    while (messages.length === 0) await new Promise((resolve) => (wake = resolve));
    return messages.shift();
  };
  const { port } = await next();
  try {
    const result = run(connect(`http://127.0.0.1:${port}/db`, { apiKey: "ik_test" }));
    const { seen } = await next();
    return { result, seen };
  } finally {
    await worker.terminate();
  }
}

test("find sends the request and returns an object", async () => {
  const answer = {
    total: 1,
    truncated: false,
    lines: [{ columns: { path: "a.rs" }, line_index: 3, line: "let x1 = 1;" }],
    groups_total: 1,
    groups: [{ value: "a.rs", lines: 1 }],
  };
  const { result, seen } = await withStubApi(200, answer, (db) =>
    db.find("code", "content", "x1", { projection: ["path"], group_by: "path", limit: 2 }),
  );
  assert.equal(seen.method, "POST");
  assert.equal(seen.url, "/v1/find/db");
  assert.equal(seen.auth, "Bearer ik_test");
  assert.deepEqual(JSON.parse(seen.body), {
    table_name: "code",
    field_name: "content",
    literal: "x1",
    projection: ["path"],
    group_by: "path",
    limit: 2,
  });
  assert.deepEqual(result, answer);
});

// A field this version does not name is kept, at any depth, and an optional
// field the service left out is absent rather than null.
test("an agent answer comes back as the service sent it", async () => {
  const answer = {
    total: 1,
    truncated: false,
    lines: [{ columns: {}, line_index: 0, line: "x", later_field: [1, 2] }],
    groups_total: 0,
    later_top_level: { nested: true },
  };
  const { result } = await withStubApi(200, answer, (db) => db.find("t", "body", "x"));
  assert.deepEqual(result, answer);
  assert.deepEqual(result.later_top_level, { nested: true });
  assert.deepEqual(result.lines[0].later_field, [1, 2]);
  assert.equal("file_line" in result.lines[0], false);
  assert.equal("groups" in result, false);
});

test("a load answer comes back as the service sent it", async () => {
  const answer = {
    job: JOB,
    state: "paused_for_review",
    request: { source: { kind: "prefix", prefix: "staged/" }, format: "avro" },
    progress: { rows_committed: 5, later_counter: 9 },
    started_ms: 1,
    updated_ms: 2,
    later_top_level: ["x"],
  };
  const { result, seen } = await withStubApi(200, answer, (db) => db.loadStatus("support_tickets"));
  assert.equal(seen.method, "GET");
  assert.equal(seen.url, "/v1/hydrate/db?table=support_tickets");
  assert.deepEqual(result, answer);
  assert.deepEqual(result.progress, { rows_committed: 5, later_counter: 9 });
  assert.equal("error" in result, false);
  assert.equal("usage" in result, false);
  assert.equal("table" in result.request, false);
});

test("load sends the request object as given", async () => {
  const request = {
    table: "support_tickets",
    source: { kind: "bucket", bucket: "example-exports", prefix: "tickets/2026/" },
    format: "ndjson",
    fts: [{ column: "body" }],
  };
  const { result, seen } = await withStubApi(202, { job: JOB, state: "admitting" }, (db) => db.load(request));
  assert.equal(seen.method, "POST");
  assert.equal(seen.url, "/v1/hydrate/db");
  assert.deepEqual(JSON.parse(seen.body), request);
  assert.deepEqual(result, { job: JOB, state: "admitting" });
});

test("cancelLoad tells a cancel from a clear", async () => {
  const live = await withStubApi(202, { job: JOB, state: "cancelling" }, (db) => db.cancelLoad("support_tickets"));
  assert.equal(live.seen.method, "DELETE");
  assert.equal(live.seen.url, "/v1/hydrate/db?table=support_tickets");
  assert.deepEqual(live.result, { job: JOB, state: "cancelling" });
  const ended = await withStubApi(200, undefined, (db) => db.cancelLoad("support_tickets"));
  assert.equal(ended.result, null);
});

test("sync posts to the table", async () => {
  const answer = { job: JOB, state: "synced", new: [], rewritten: [], gone: [], dry_run: true };
  const { result, seen } = await withStubApi(200, answer, (db) => db.sync("support_tickets", true));
  assert.equal(seen.method, "POST");
  assert.equal(seen.url, "/v1/hydrate/db/support_tickets/sync?dry_run=true");
  assert.equal(seen.body, "");
  assert.equal(result.state, "synced");
});

test("an agent route 403 carries status 403 and the service's message", async () => {
  await assert.rejects(
    withStubApi(403, { error: "the agent APIs are not enabled for this account" }, (db) => db.subAgent("why?")),
    (e) => {
      assert.equal(e.status, 403);
      assert.match(e.message, /agent APIs are not enabled/);
      return true;
    },
  );
});

test("a table with no card carries status 404", async () => {
  await assert.rejects(
    withStubApi(404, { error: "no card is stored for the table" }, (db) => db.tableCard("t")),
    (e) => {
      assert.equal(e.status, 404);
      assert.match(e.message, /^NotFound: /);
      return true;
    },
  );
});

test("an unknown option is refused before any request", () => {
  const db = connect("memory://");
  const e = throws(() => db.find("t", "body", "x", { limt: 2 }));
  assert.match(e.message, /find options: unknown field `limt`/);
});
