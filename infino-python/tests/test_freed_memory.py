# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Infino Authors
"""Memory the process freed, but glibc still holds, counts against the process memory limit. A
query that finds the process over its limit for that alone gives it back to the OS, and runs.

The engine's own tests run on mimalloc; the wheel uses the interpreter's allocator.
"""

import os
import platform
import subprocess
import sys

import pytest

MIB = 1024 * 1024
LIMIT_BYTES = 400 * MIB
# The script takes about a second.
TIMEOUT_S = 120

# Its own process: the limit is read from the config once, and belongs to the whole process.
SCRIPT = """
import ctypes, sys
import infino, pyarrow as pa

uri, limit = sys.argv[1], int(sys.argv[2])

def anon_bytes():
    for line in open("/proc/self/status"):
        if line.startswith("RssAnon:"):
            return int(line.split()[1]) * 1024

schema = pa.schema([pa.field("n", pa.int64(), nullable=False)])
db = infino.connect(uri)
db.create_table("numbers", schema, infino.IndexSpec()).append(
    pa.record_batch([pa.array(range(1024), pa.int64())], schema=schema))

# Pieces small enough for glibc to keep, and one more left in use above them, so freeing the rest
# does not shrink the heap.
PIECE = 64 * 1024
libc = ctypes.CDLL(None)
libc.malloc.restype = ctypes.c_void_p
libc.malloc.argtypes = [ctypes.c_size_t]
libc.free.argtypes = [ctypes.c_void_p]
pieces = [libc.malloc(PIECE) for _ in range(limit * 3 // 2 // PIECE)]
for piece in pieces:
    ctypes.memset(piece, 1, PIECE)
in_use = libc.malloc(PIECE)
for piece in pieces:
    libc.free(piece)
assert anon_bytes() > limit, "glibc gave the memory back itself"

db.query_sql("SELECT n FROM numbers WHERE n = 7")
assert anon_bytes() < limit, "not given back"
"""


@pytest.mark.skipif(
    platform.libc_ver()[0] != "glibc", reason="only glibc keeps and gives back memory this way"
)
def test_a_query_gives_freed_memory_back_before_it_is_refused(tmp_path):
    config = tmp_path / "config" / "infino"
    config.mkdir(parents=True)
    (config / "config.yaml").write_text(f"memory:\n  process_limit_bytes: {LIMIT_BYTES}\n")
    done = subprocess.run(
        [sys.executable, "-c", SCRIPT, str(tmp_path / "db"), str(LIMIT_BYTES)],
        env={**os.environ, "XDG_CONFIG_HOME": str(tmp_path / "config")},
        capture_output=True,
        text=True,
        timeout=TIMEOUT_S,
    )
    assert done.returncode == 0, done.stderr
