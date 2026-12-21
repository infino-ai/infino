# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Infino Authors
"""The preview operations of Infino Cloud, from Python.

A local connection refuses every one of them. Against a stub endpoint on a
loopback port, each sends the request its route takes and returns the
service's JSON as a dict, so these run with no real endpoint.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import infino
import pytest

JOB = "hydrate/cust_example/analytics/support_tickets"

# How long a test waits for its stub to have served its one request.
STUB_JOIN_SECONDS = 10

# Every preview operation, as a call on a connection.
CALLS = {
    "find": lambda db: db.find("t", "body", "x"),
    "validate": lambda db: db.validate("t", "body", "SELECT 1", [{"id": 1}]),
    "join_keys": lambda db: db.join_keys(["a", "b"]),
    "table_card": lambda db: db.table_card("t"),
    "prompt_cards": lambda db: db.prompt_cards(["a", "b"]),
    "sub_agent": lambda db: db.sub_agent("why?"),
    "graph_expand": lambda db: db.graph_expand("t", [{"id": 1}]),
    "graph_facts": lambda db: db.graph_facts("SELECT 1 FROM facts"),
    "load": lambda db: db.load({"source": {"kind": "prefix", "prefix": "staged/"}}),
    "load_status": lambda db: db.load_status("t"),
    "load_plan_status": lambda db: db.load_plan_status("p"),
    "cancel_load": lambda db: db.cancel_load("t"),
    "sync": lambda db: db.sync("t"),
}


@pytest.mark.parametrize("name", sorted(CALLS))
def test_a_local_connection_refuses_every_preview_operation(name):
    db = infino.connect("memory://")
    with pytest.raises(NotImplementedError, match="needs an Infino Cloud connection") as e:
        CALLS[name](db)
    assert name in str(e.value)


def _stub(status, answer):
    """Serve one request on a loopback port with `status` and `answer` (JSON,
    or no body when None). Returns the connect URL, the record the request
    is written to, and the server thread."""
    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def _answer(self):
            length = int(self.headers.get("content-length") or 0)
            body = self.rfile.read(length)
            seen.update(
                method=self.command,
                path=self.path,
                auth=self.headers.get("authorization"),
                body=json.loads(body) if body else None,
            )
            payload = b"" if answer is None else json.dumps(answer).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)

        do_GET = do_POST = do_DELETE = _answer

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.handle_request, daemon=True)
    thread.start()
    return f"http://127.0.0.1:{server.server_port}/db", seen, thread


def _call(status, answer, call):
    url, seen, thread = _stub(status, answer)
    try:
        return call(infino.connect(url, api_key="ik_test")), seen
    finally:
        # Bounded, so a call that never reaches the stub fails the test
        # instead of hanging the run.
        thread.join(timeout=STUB_JOIN_SECONDS)
        assert not thread.is_alive(), "the stub was never called"


def test_find_sends_the_request_and_returns_a_dict():
    answer = {
        "total": 1,
        "truncated": False,
        "lines": [{"columns": {"path": "a.rs"}, "line_index": 3, "line": "let x1 = 1;"}],
        "groups_total": 1,
        "groups": [{"value": "a.rs", "lines": 1}],
    }
    found, seen = _call(
        200,
        answer,
        lambda db: db.find(
            "code", "content", "x1", projection=["path"], group_by="path", limit=2,
            rerank={"question": "where is x1 set?"},
        ),
    )
    assert (seen["method"], seen["path"]) == ("POST", "/v1/find/db")
    assert seen["auth"] == "Bearer ik_test"
    assert seen["body"] == {
        "table_name": "code",
        "field_name": "content",
        "literal": "x1",
        "projection": ["path"],
        "group_by": "path",
        "limit": 2,
        "rerank": {"question": "where is x1 set?"},
    }
    assert found == answer


def test_an_agent_answer_comes_back_as_the_service_sent_it():
    # A field this version does not name is kept, at any depth, and an
    # optional field the service left out (`file_line`, `groups`) is absent
    # rather than None.
    answer = {
        "total": 1,
        "truncated": False,
        "lines": [{"columns": {}, "line_index": 0, "line": "x", "later_field": [1, 2]}],
        "groups_total": 0,
        "later_top_level": {"nested": True},
    }
    found, _ = _call(200, answer, lambda db: db.find("t", "body", "x"))
    assert found == answer
    assert found["later_top_level"] == {"nested": True}
    assert found["lines"][0]["later_field"] == [1, 2]
    assert "file_line" not in found["lines"][0]
    assert "groups" not in found


def test_a_load_answer_comes_back_as_the_service_sent_it():
    answer = {
        "job": JOB,
        "state": "paused_for_review",
        "request": {"source": {"kind": "prefix", "prefix": "staged/"}, "format": "avro"},
        "progress": {"rows_committed": 5, "later_counter": 9},
        "started_ms": 1,
        "updated_ms": 2,
        "later_top_level": ["x"],
    }
    status, seen = _call(200, answer, lambda db: db.load_status("support_tickets"))
    assert (seen["method"], seen["path"]) == ("GET", "/v1/hydrate/db?table=support_tickets")
    assert status == answer
    assert status["later_top_level"] == ["x"]
    assert status["progress"] == {"rows_committed": 5, "later_counter": 9}
    assert "error" not in status and "usage" not in status
    assert "table" not in status["request"]


def test_table_card_sends_its_options_as_the_query():
    answer = {"card": {"table": "issues", "rows": 3}, "built_ms": 1, "storage_bytes": 2}
    record, seen = _call(200, answer, lambda db: db.table_card("issues", tier="enriched"))
    assert (seen["method"], seen["path"]) == ("GET", "/v1/table_card/db?table=issues&tier=enriched")
    assert record["card"] == {"table": "issues", "rows": 3}


def test_load_sends_the_request_dict_as_given():
    request = {
        "table": "support_tickets",
        "source": {"kind": "bucket", "bucket": "example-exports", "prefix": "tickets/2026/"},
        "format": "ndjson",
        "fts": [{"column": "body"}],
    }
    submitted, seen = _call(202, {"job": JOB, "state": "admitting"}, lambda db: db.load(request))
    assert (seen["method"], seen["path"]) == ("POST", "/v1/hydrate/db")
    assert seen["body"] == request
    assert submitted == {"job": JOB, "state": "admitting"}


def test_cancel_load_tells_a_cancel_from_a_clear():
    cancelled, seen = _call(
        202, {"job": JOB, "state": "cancelling"}, lambda db: db.cancel_load("support_tickets")
    )
    assert (seen["method"], seen["path"]) == ("DELETE", "/v1/hydrate/db?table=support_tickets")
    assert cancelled == {"job": JOB, "state": "cancelling"}
    cleared, _ = _call(200, None, lambda db: db.cancel_load("support_tickets"))
    assert cleared is None


def test_sync_posts_to_the_table():
    answer = {"job": JOB, "state": "synced", "new": [], "rewritten": [], "gone": [], "dry_run": True}
    report, seen = _call(200, answer, lambda db: db.sync("support_tickets", dry_run=True))
    assert (seen["method"], seen["path"]) == (
        "POST",
        "/v1/hydrate/db/support_tickets/sync?dry_run=true",
    )
    assert seen["body"] is None
    assert report["state"] == "synced" and report["dry_run"] is True


def test_an_agent_route_403_raises_with_the_status():
    with pytest.raises(RuntimeError, match="server returned 403.*agent APIs are not enabled"):
        _call(
            403,
            {"error": "the agent APIs are not enabled for this account"},
            lambda db: db.sub_agent("why?"),
        )


def test_a_table_with_no_card_raises_key_error():
    with pytest.raises(KeyError, match="no card"):
        _call(404, {"error": "no card is stored for the table"}, lambda db: db.table_card("t"))


def test_an_unknown_option_is_refused_before_any_request():
    db = infino.connect("memory://")
    with pytest.raises(TypeError, match=r"find\(\) got an unexpected keyword argument 'limt'"):
        db.find("t", "body", "x", limt=2)
    # A key a nested dict does not take, or a value out of range, is a
    # ValueError: the keyword itself was a valid one.
    with pytest.raises(ValueError, match="find: unknown field `kk`"):
        db.find("t", "body", "x", rerank={"question": "q", "kk": 1})
    with pytest.raises(ValueError, match="sub_agent: "):
        db.sub_agent("why?", max_wall_secs=-1)
