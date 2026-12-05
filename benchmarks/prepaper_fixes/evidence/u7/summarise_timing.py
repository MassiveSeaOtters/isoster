"""Median over alternating rounds of each timing line, per checkout. Usage: summarise_timing.py LOG [LABEL=DIR ...]."""

import re
import sys
from collections import defaultdict

import numpy as np

log, labels = sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:])
values = defaultdict(lambda: defaultdict(list))
checkout = None
for line in open(log):
    if line.startswith("=== round"):
        checkout = line.split(": ", 1)[1].strip()
        continue
    match = re.match(r"(\S+)\s+(?:total|median)\s+([\d.]+) ms", line)
    if match and checkout:
        values[match.group(1)][checkout].append(float(match.group(2)))
names = list(labels) or sorted({c for v in values.values() for c in v})
directories = [labels.get(n, n) for n in names]
first = directories[0]
print(f"{'set':<16}" + "".join(f"{n:>14}" for n in names) + "   change vs first   (median of rounds)")
for key, per_checkout in values.items():
    medians = [float(np.median(per_checkout[d])) for d in directories]
    change = "  ".join(f"{(m / medians[0] - 1) * 100:+.1f}%" for m in medians[1:])
    print(f"{key:<16}" + "".join(f"{m:14.1f}" for m in medians) + f"   {change}   rounds {len(per_checkout[first])}")
