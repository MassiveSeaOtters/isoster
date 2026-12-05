"""Table of the alternating timing rounds in timing_rounds.log (run_timing.sh).

Prints, per measurement and checkout, every round's value and their median, and the
median relative to pre-U2. Usage: python summarize_timing.py [LOG]
"""

import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

log = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("timing_rounds.log"))
values = defaultdict(list)  # (measurement, checkout) -> values
order = []
section = checkout = None


def add(measurement, value):
    if measurement not in order:
        order.append(measurement)
    values[(measurement, checkout)].append(value)


for line in log.read_text().splitlines():
    header = re.match(r"=== round (\d+): (.*), (\S+)$", line)
    if header:
        section, checkout = header.group(2), Path(header.group(3)).name
        continue
    found = re.match(r"(ols|wls|loose_ols)\s+rows=\d+ median ([\d.]+) ms", line)
    if found:
        key = f"57-ring fit, {found.group(1)} (ms, median of 7)"
        add(key, float(found.group(2)))
    found = re.match(r"joint \d-band fit : median\s+([\d.]+) ms\s+total\s+([\d.]+) s", line)
    if found:
        add("SGA 40 g+r joint fit, median per galaxy (ms)", float(found.group(1)))
        add("SGA 40 g+r joint fits, total (s)", float(found.group(2)))
    found = re.match(r"\d+ separate fits\s+: median\s+([\d.]+) ms", line)
    if found:
        add("SGA 40 g+r separate single-band fits, median (ms; control)", float(found.group(1)))
    found = re.search(r"joint fits without timers ([\d.]+) s", line)
    if found:
        add(f"{section}: fits without timers (s)", float(found.group(1)))
    found = re.match(r"\s+error step: covariance of the solve \(1.6.0\)\s+[\d.]+\s+[\d.]+ %\s+\d+\s+([\d.]+)", line)
    if found:
        add(f"{section}: error step (us per ring)", float(found.group(1)))
    found = re.match(r"\s+output row of the reported iteration\s+[\d.]+\s+[\d.]+ %\s+\d+\s+([\d.]+)", line)
    if found:
        add(f"{section}: output row (us per ring)", float(found.group(1)))

checkouts = ["pre_u2", "u2", "u2b", "u2b_final"]
labels = {"pre_u2": "pre-U2 (ac94373)", "u2": "U2 (a3181f0)", "u2b": "U2b first (7b46776)", "u2b_final": "U2b (1afc264)"}
print(f"log: {log}")
for measurement in order:
    print(f"\n{measurement}")
    baseline = np.median(values[(measurement, "pre_u2")]) if values[(measurement, "pre_u2")] else None
    for checkout in checkouts:
        runs = values[(measurement, checkout)]
        if not runs:
            continue
        median = np.median(runs)
        relative = f"  {median / baseline - 1:+.1%} vs pre-U2" if baseline and checkout != "pre_u2" else ""
        print(f"  {labels[checkout]:<20} rounds {', '.join(f'{v:g}' for v in runs):<28} median {median:g}{relative}")
