#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Infino Authors

"""Refresh SBG_ROWS in bench_data.py from the published benchmark run.

Fetches the latest Search Benchmark, the Game results and recomputes the
full-text comparison chart's rows with the dashboard's own summary formula,
so the chart prints the numbers a reader sees on the dashboard: each query
shape's average latency relative to Lucene's, then the mean of those ratios
over the top-k shapes and over the count shapes. The engines are
the newest published infino crate, the Lucene baseline, and the newest
Tantivy — the same roster the chart has always shown. Run generate.py
afterwards to redraw the SVG.
"""

from __future__ import annotations

import json
import re
import sys
import urllib.request
from pathlib import Path

RESULTS_URL = "https://infino-ai.github.io/search-benchmark-game/results.json"
BENCH_DATA = Path(__file__).resolve().parent / "bench_data.py"


def version_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def newest(engines: list[str], prefix: str) -> str:
    """The highest plain `<prefix>-X.Y[.Z]` engine; variants like `-bp` or
    `-main` are excluded so every row is a released build."""
    pattern = re.compile(rf"^{prefix}-(\d+(?:\.\d+)*)$")
    versions = [m.group(1) for name in engines if (m := pattern.match(name))]
    if not versions:
        raise SystemExit(f"no released {prefix} engine in the results")
    return f"{prefix}-{max(versions, key=version_key)}"


def shape_average(results: dict, command: str, engine: str) -> float | None:
    """Mean over queries of each query's mean timing, as the dashboard's
    AVERAGE row computes it. None when the engine skips any query in the
    shape (unsupported), so a partial shape never reads as fast."""
    queries = results[command].get(engine) or []
    if not queries or any(not q["duration"] for q in queries):
        return None
    return sum(sum(q["duration"]) / len(q["duration"]) for q in queries) / len(queries)


def family_ratio(results: dict, commands: list[str], engine: str, baseline: str) -> float:
    """Mean, over the shapes in one family, of the engine's shape average
    relative to the baseline's: every shape weighs the same."""
    ratios = []
    for command in commands:
        value = shape_average(results, command, engine)
        base = shape_average(results, command, baseline)
        if value is not None and base:
            ratios.append(value / base)
    if not ratios:
        raise SystemExit(f"{engine} has no supported shape in {commands}")
    return sum(ratios) / len(ratios)


def main() -> None:
    url = sys.argv[1] if len(sys.argv) > 1 else RESULTS_URL
    with urllib.request.urlopen(url) as response:
        results = json.load(response)["results"]

    # Chart columns: "search (top-k)" and "count". Like the dashboard, any
    # shape whose name mentions COUNT (COUNT, TOP_*_COUNT) is a count shape.
    count_shapes = [c for c in results if "COUNT" in c.upper()]
    families = ([c for c in results if c not in count_shapes], count_shapes)

    engines = sorted(results[families[0][0]].keys())
    baseline = newest(engines, "lucene")
    roster = [
        ("Infino", newest(engines, "infino"), True),
        ("Lucene", baseline, False),
        ("Tantivy", newest(engines, "tantivy"), False),
    ]

    rows = []
    for name, engine, is_infino in roster:
        search, count = (
            family_ratio(results, family, engine, baseline) for family in families
        )
        version = engine.split("-", 1)[1]
        rows.append(f'    ("{name}", "{version}", {search:.2f}, {count:.2f}, {is_infino}),')

    source = BENCH_DATA.read_text()
    block = "SBG_ROWS: list[tuple[str, str, float, float, bool]] = [\n" + "\n".join(rows) + "\n]"
    updated, substitutions = re.subn(
        r"SBG_ROWS: list\[tuple\[str, str, float, float, bool\]\] = \[\n(?:.*?\n)*?\]",
        block,
        source,
        count=1,
    )
    if substitutions != 1:
        raise SystemExit("SBG_ROWS block not found in bench_data.py")
    BENCH_DATA.write_text(updated)
    print(block)


if __name__ == "__main__":
    main()
