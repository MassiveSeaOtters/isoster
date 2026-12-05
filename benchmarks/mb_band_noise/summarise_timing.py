"""Median over rounds of each workload in the ``timing.py`` logs of two or more frozen copies.

Usage: uv run --extra dev python benchmarks/mb_band_noise/summarise_timing.py LOG [LOG ...]
The first log is the reference; the change of each other log is relative to it.
"""

import re
import sys
from collections import defaultdict

import numpy as np

LINE = re.compile(r"^(\S+)\s+rows=\s*(\d+)\s+([0-9.]+) ms")


def read(path):
    times, rows, header = defaultdict(list), {}, None
    for line in open(path):
        if line.startswith("isoster ") and header is None:
            header = line.strip()
        match = LINE.match(line)
        if match:
            times[match[1]].append(float(match[3]))
            rows[match[1]] = int(match[2])
    return header, times, rows


def main(paths):
    logs = [read(path) for path in paths]
    for path, (header, times, _) in zip(paths, logs):
        print(f"{path}: {header}; rounds {max(len(v) for v in times.values())}")
    reference = logs[0][1]
    print(f"{'workload':<18}{'rows':>6}" + "".join(f"{'median ms':>12}{'change':>9}" for _ in logs))
    for name in reference:
        cells = []
        for _, times, _ in logs:
            median = float(np.median(times[name]))
            change = 100.0 * (median / float(np.median(reference[name])) - 1.0)
            cells.append(f"{median:>12.1f}{change:>+8.1f}%")
        print(f"{name:<18}{logs[0][2][name]:>6}" + "".join(cells))


if __name__ == "__main__":
    main(sys.argv[1:])
