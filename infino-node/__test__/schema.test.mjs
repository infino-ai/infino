// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors
//
// The schema document: read, grown from data, and changed through one write.
// Mirrors infino-python/tests/test_schema.py.

import test from "node:test";
import assert from "node:assert/strict";

import { connect, IndexSpec } from "../infino/index.js";
import { Schema, Field, LargeUtf8, Int64, Binary, FixedSizeList, Float32, Table, RecordBatch, Struct, makeData, tableToIPC, vectorFromArray } from "apache-arrow";

const titleSchema = () => new Schema([new Field("title", new LargeUtf8(), false)]);
const names = (doc) => doc.fields.map((f) => [f.name, f.id]);

test("the schema grows from data and reads back", () => {
  const db = connect("memory://");
  const docs = db.createTable("docs", titleSchema(), new IndexSpec().fts("title"));
  const before = db.schema("docs");
  assert.deepEqual(names(before), [["title", 1]]);
  assert.equal(before.schema_id, 1);
  assert.equal(before.fields[0].type, "large_utf8");
  assert.equal(before.fields[0].index.kind, "fts");

  docs.append([{ title: "a" }]);
  // Arrow-typed input carries columns the table has not seen; record input
  // is shaped by the table's schema.
  const grown = new Table({
    title: vectorFromArray(["b"], new LargeUtf8()),
    score: vectorFromArray([7n], new Int64()),
  });
  docs.append(Buffer.from(tableToIPC(grown, "stream")));
  const after = db.schema("docs");
  assert.deepEqual(names(after), [["title", 1], ["score", 2]]);
  assert.equal(after.fields[1].nullable, true);
  assert.equal(after.schema_id, 2);

  const rows = db.querySql("SELECT title, score FROM docs ORDER BY title");
  assert.equal(rows.length, 2);
  assert.equal(rows[0].title, "a");
  assert.equal(rows[0].score, null);
  assert.equal(rows[1].title, "b");
});

test("the schema write adds, renames, drops and guards with the expected id", () => {
  const db = connect("memory://");
  db.createTable("docs", titleSchema(), new IndexSpec().fts("title"));

  const doc = db.schema("docs", { fields: [{ name: "score", type: "i64" }] });
  assert.deepEqual(names(doc), [["title", 1], ["score", 2]]);
  // The read document applies as a no-op.
  assert.deepEqual(db.schema("docs", doc), doc);

  const renamed = db.schema("docs", { fields: [{ id: 2, name: "points" }] }, doc.schema_id);
  assert.deepEqual(names(renamed), [["title", 1], ["points", 2]]);

  assert.throws(
    () => db.schema("docs", { fields: [{ name: "tag", type: "large_utf8" }] }, doc.schema_id),
    /Conflict/,
  );

  const dropped = db.schema("docs", { fields: [{ name: "points", dropped: true }] });
  assert.deepEqual(names(dropped), [["title", 1]]);
  assert.deepEqual(dropped.tombstoned, [2]);
});

test("the schema write creates an absent table", () => {
  const db = connect("memory://");
  const doc = db.schema("fresh", {
    fields: [
      { name: "title", type: "large_utf8", nullable: false },
      { name: "score", type: "i64" },
    ],
    max_fields: 50,
  });
  assert.deepEqual(names(doc), [["title", 1], ["score", 2]]);
  assert.equal(doc.max_fields, 50);
  assert.deepEqual(db.listTables(), ["fresh"]);
  assert.throws(() => db.createTable("fresh", titleSchema(), new IndexSpec()), /AlreadyExists/);
});

// A vector column's `rot_seed` is a u64 whose default is far past the 2^53 a
// JavaScript number holds exactly. The document spells it as a decimal
// string: as a number, `JSON.parse` would round it, and handing the rounded
// value back would read as an attempt to change the column's identity, which
// the engine refuses. No test created a vector column before, so the loss
// went unnoticed on this side.
test("a vector table's document reads back as a no-op", () => {
  const db = connect("memory://");
  const schema = new Schema([
    new Field("emb", new FixedSizeList(16, new Field("item", new Float32(), true)), true),
  ]);
  db.createTable("vecs", schema, new IndexSpec().vector("emb", 16, "cosine"));

  const doc = db.schema("vecs");
  const emb = doc.fields.find((f) => f.name === "emb");
  assert.equal(typeof emb.index.rot_seed, "string", "the seed crosses as a string");
  assert.ok(
    BigInt(emb.index.rot_seed) > BigInt(Number.MAX_SAFE_INTEGER),
    `the default seed is past MAX_SAFE_INTEGER: ${emb.index.rot_seed}`,
  );

  // The document is its own patch; applying it changes nothing.
  const after = db.schema("vecs", doc);
  assert.equal(after.schema_id, doc.schema_id);
  assert.equal(after.fields.find((f) => f.name === "emb").index.rot_seed, emb.index.rot_seed);
});

// A Buffer stringifies to `{"type":"Buffer","data":[...]}` and a Date to a
// string, so neither throws on the document path and neither arrives as what
// it was. They are refused with the route that carries them, rather than
// written as whatever JSON made of them. Ordinary rows are untouched.
test("a row value JSON cannot spell is refused, not silently converted", () => {
  const db = connect("memory://");
  const t = db.createTable("docs", titleSchema(), new IndexSpec());

  assert.throws(
    () => t.append([{ title: "a", payload: Buffer.from([0, 1, 2]) }]),
    /Buffer has no document form/,
  );
  assert.throws(() => t.append([{ title: "a", seen: new Date() }]), /Date has no document form/);

  // Ordinary rows still take the document path and still grow the schema.
  t.append([{ title: "b", extra: 7 }]);
  assert.ok(db.schema("docs").fields.some((f) => f.name === "extra"));
});

test("a column sets its dictionary in its field metadata", () => {
  const dictionary = (choice) => new Map([["infino:dictionary", choice]]);
  const schema = new Schema([
    new Field("title", new LargeUtf8(), false),
    new Field("body", new LargeUtf8(), true, dictionary("off")),
    new Field("tag", new LargeUtf8(), true, dictionary("on")),
  ]);
  const db = connect("memory://");
  const docs = db.createTable("docs", schema, new IndexSpec().fts("title"));
  docs.append([{ title: "a", body: "x", tag: "t" }]);
  const fields = Object.fromEntries(db.schema("docs").fields.map((f) => [f.name, f]));
  assert.deepEqual(fields.body.metadata, { "infino:dictionary": "off" });
  assert.deepEqual(fields.tag.metadata, { "infino:dictionary": "on" });
  assert.deepEqual(
    db.querySql("SELECT body, tag FROM docs").map((r) => ({ body: r.body, tag: r.tag })),
    [{ body: "x", tag: "t" }],
  );

  const added = new Schema([
    new Field("title", new LargeUtf8(), false),
    new Field("note", new LargeUtf8(), true, dictionary("off")),
  ]);
  const children = [vectorFromArray(["b"], new LargeUtf8()), vectorFromArray(["n"], new LargeUtf8())];
  const struct = makeData({
    type: new Struct(added.fields),
    length: 1,
    nullCount: 0,
    children: children.map((c) => c.data[0]),
  });
  docs.append(new Table([new RecordBatch(added, struct)]));
  const note = db.schema("docs").fields.find((f) => f.name === "note");
  assert.deepEqual(note.metadata, { "infino:dictionary": "off" });

  const bad = new Schema([new Field("title", new LargeUtf8(), false, dictionary("plain"))]);
  assert.throws(() => db.createTable("bad", bad, new IndexSpec().fts("title")), /use `on`, `off` or `auto`/);
});
