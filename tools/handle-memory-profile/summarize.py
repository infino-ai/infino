"""Print the program points holding the most bytes at the end of a dhat profile.

usage: python3 summarize.py dhat-<index>-<mode>.json [top]
"""

import json
import sys

SKIP = ("alloc::", "core::", "std::", "dhat::", "<alloc::", "<core::", "<std::", "<dhat::", "hashbrown::", "[root]", "__rust", "<hashbrown")


def frames(ftbl, indices, limit=8):
    out = []
    for i in indices:
        frame = ftbl[i]
        name = frame.split(": ", 1)[-1] if ": " in frame else frame
        if name.lstrip().startswith(SKIP):
            continue
        out.append(frame)
        if len(out) == limit:
            break
    return out


def main():
    path = sys.argv[1]
    top = int(sys.argv[2]) if len(sys.argv) > 2 else 25
    with open(path) as f:
        data = json.load(f)
    pps, ftbl = data["pps"], data["ftbl"]
    total_end = sum(pp["eb"] for pp in pps)
    print(f"== {path}: {total_end / 2**20:.1f} MiB live at end, "
          f"{sum(pp['gb'] for pp in pps) / 2**20:.1f} MiB at peak, {len(pps)} program points")
    for pp in sorted(pps, key=lambda pp: pp["eb"], reverse=True)[:top]:
        print(f"-- {pp['eb'] / 2**20:8.2f} MiB in {pp['ebk']} blocks at end "
              f"({pp['eb'] / max(total_end, 1):.1%})")
        for frame in frames(ftbl, pp["fs"]):
            print(f"     {frame}")


main()
