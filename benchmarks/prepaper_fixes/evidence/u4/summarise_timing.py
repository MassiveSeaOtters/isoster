"""Median over rounds of each timing in timing.out, before (d108d77) and after (4e2952c)."""
import re
import statistics
import sys
from pathlib import Path

times = {}
checkout = None
for line in Path(sys.argv[1]).read_text().splitlines():
    if line.startswith("=== round"):
        checkout = line.rstrip().rsplit("/", 1)[-1]
    match = re.match(r"(\w+)\s+(?:total )?([\d.]+) ms", line)
    if match and checkout:
        times.setdefault((match.group(1), checkout), []).append(float(match.group(2)))
print(f"{'set':<14} {'before ms':>10} {'after ms':>10} {'extra':>7}   (median of {len(times[('large_map', 'before')])} alternating rounds)")
for name in ("sb_sga_map", "sb_sga_nomap", "large_nomap", "large_map"):
    before, after = statistics.median(times[(name, "before")]), statistics.median(times[(name, "after")])
    print(f"{name:<14} {before:>10.1f} {after:>10.1f} {100 * (after / before - 1):>6.1f}%")
