"""Program points holding the most bytes at the end of a dhat profile, with their engine callers.

usage: python3 summarize.py dhat-<index>-<mode>.json [top]
"""
import json, sys, re
d = json.load(open(sys.argv[1])); top = int(sys.argv[2]) if len(sys.argv) > 2 else 25
pps, ftbl = d["pps"], d["ftbl"]
tot = sum(p["eb"] for p in pps)
print(f"== {sys.argv[1]}: {tot/2**20:.1f} MiB live at end")
for p in sorted(pps, key=lambda p: p["eb"], reverse=True)[:top]:
    fr = [re.sub(r"^0x[0-9a-f]+: ", "", ftbl[i]) for i in p["fs"]]
    ours = [f for f in fr if re.search(r"infino::[a-z_:]+::[A-Za-z_]", f)]
    seen=[]; 
    for f in ours:
        m = re.search(r"(infino::[\w:{}#<>]+?)(?:\s|\(|<)", f)
        name = (m.group(1) if m else f)[:120] + "  " + (re.search(r"\(([^()]*\.rs:\d+)", f).group(1) if re.search(r"\(([^()]*\.rs:\d+)", f) else "")
        if name not in seen: seen.append(name)
    print(f"-- {p['eb']/2**20:7.2f} MiB {p['ebk']:6d} blocks")
    for n in seen[:12]: print("      ", n)
