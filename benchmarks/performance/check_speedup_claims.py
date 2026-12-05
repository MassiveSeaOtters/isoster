"""Check the speedup figures quoted in the repo against the archived sweep.

The README, ``CLAUDE.md``, ``CITATION.cff``, the documentation home page
(``docs/index.md``), the publication status table
(``docs/publication/README.md``) and the consistency audit all quote a
photutils speedup. Those numbers are transcribed by hand from
``benchmarks/performance/reference_speedup.json``, and a transcription that
drifts is worse than no number at all -- it still looks measured. This rebuilds
each quoted clause from the archive and asserts the file contains it verbatim.

Each clause carries the label of the run it comes from, "measured with isoster
<version> on <date>" (the audit and the status table also name the package
commit), built from the archive's ``provenance`` block. A number that is right
but labelled with an older run fails, and so does any other "measured with
isoster X on DATE" (or "measured with version X") on a guarded page that names
a different version or date. An archive without the block cannot be checked
this way and is refused.

It is the same contract ``benchmarks/draft_timings/check_draft_numbers.py``
enforces for the technical chapter, applied to the one headline number that
lives outside it. Both run in the docs CI job.

Usage::

    uv run python benchmarks/performance/check_speedup_claims.py

Exits non-zero if any claim no longer matches the archive.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Callable, Union

REPO_ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = Path(__file__).resolve().parent / "reference_speedup.json"

# How a guarded page labels the run behind its number. Every such label on a
# guarded page must name the archive's version and date; a label without a
# date, or in the older "measured with version X" wording, matches with the
# date missing and so fails too.
SPEED_STAMP = re.compile(r"measured with (?:isoster|version) (\d+(?:\.\d+)*)(?: on (\d{4}-\d{2}-\d{2}))?")


class PageRule:
    """A named predicate on a page's whitespace-squashed text, for checks that are not one quotation."""

    def __init__(self, description: str, predicate: Callable[[str], bool]):
        self.description = description
        self.predicate = predicate

    def __call__(self, squashed_page: str) -> bool:
        return self.predicate(squashed_page)

    def __repr__(self) -> str:
        return self.description


def _squash(text: str) -> str:
    """Collapse whitespace so line-wrapping cannot hide or fake a match."""
    return re.sub(r"\s+", " ", text)


def build_checks(archive: dict) -> list[tuple[str, str, Union[str, PageRule]]]:
    """(name, relative path, expected verbatim text or rule) for each quoted claim.

    Whole clauses, never fragments. An earlier version of this checker matched
    "median 46x over the 237", which left the grid size unguarded: changing 243
    to 999 in CITATION.cff passed every check. Anything short of a complete
    claim can pass by accident, so each expected string here carries every
    number the sentence asserts, and the label of the run it comes from.
    """
    speed = archive["speedup"]
    median = round(speed["median"])
    q1, q3, slowest = round(speed["q1"]), round(speed["q3"]), round(speed["min"])
    attempted = archive["attempted_cases"]
    completed = archive["completed_cases"]
    failed = archive["photutils_failures"]
    isoster_failed = archive.get("isoster_failures")
    excluded = archive.get("excluded_cases", failed)
    provenance = archive["provenance"]
    version, date = provenance["isoster_version"], provenance["date"]
    commit, repeats = provenance["package_commit"], provenance["repeats"]
    stamp = f"measured with isoster {version} on {date}"

    # Coverage wording follows the archive: a page that says only photutils
    # failed must fail if isoster failed too.
    if isoster_failed == 0:
        isoster_coverage = f"`isoster` fitted all {attempted}"
        excluded_clause = f"the {failed} that photutils could not fit are excluded"
    else:
        isoster_coverage = f"`isoster` could not fit {isoster_failed}"
        excluded_clause = f"the {excluded} that either tool could not fit are excluded"

    claims = [
        (
            "README headline: median, IQR, slowest and label",
            "README.md",
            f"a median of ${median}\\times$ on a synthetic Sérsic sweep (interquartile range "
            f"${q1}$–${q3}\\times$; slowest case ${slowest}\\times$; {stamp})",
        ),
        (
            "README coverage clause",
            "README.md",
            f"Of {attempted} attempted configurations, `photutils` could not fit {failed}",
        ),
        (
            "README isoster coverage and completed-case count",
            "README.md",
            f"and {isoster_coverage}; the {excluded} are excluded from the statistics, "
            f"and the remaining {completed} all passed",
        ),
        (
            "README repeat count",
            "README.md",
            f"Each configuration is fitted {repeats} times by each tool",
        ),
        (
            "README feature bullet median and label",
            "README.md",
            f"(median ${median}\\times$ on the synthetic Sérsic sweep, {stamp}; see above)",
        ),
        (
            "CLAUDE.md median, coverage and repeat count",
            "CLAUDE.md",
            f"median {median}x over the {completed} of {attempted} synthetic Sersic configurations "
            f"photutils could fit; median of {repeats} timings per case",
        ),
        ("CLAUDE.md label", "CLAUDE.md", stamp),
        (
            "CITATION.cff median, coverage and label",
            "CITATION.cff",
            f"median {median}x over the {completed} of {attempted} synthetic Sersic "
            f"configurations photutils could fit; {stamp}",
        ),
        (
            "docs home page: median, IQR, slowest, coverage and label",
            "docs/index.md",
            f"it runs a median of {median} times faster than `photutils.isophote` "
            f"(interquartile range {q1} to {q3} times, slowest case {slowest} times; "
            f"{completed} of {attempted} configurations, {excluded_clause}; {stamp})",
        ),
        (
            "publication status table: median, coverage and label",
            "docs/publication/README.md",
            f"| Median {median}x over `photutils.isophote` ({completed} of {attempted} configurations) "
            f"| `benchmarks/performance/reference_speedup.json` | {stamp} (package code at git `{commit}`) |",
        ),
        (
            "consistency audit: label",
            "docs/publication/method-code-consistency-audit.md",
            f"({stamp}, package code at git `{commit}`",
        ),
        (
            "consistency audit: median, IQR and slowest",
            "docs/publication/method-code-consistency-audit.md",
            f"**median {median}x** (IQR {q1}--{q3}x, slowest {slowest}x)",
        ),
        (
            "consistency audit: coverage",
            "docs/publication/method-code-consistency-audit.md",
            f"over the **{completed} of {attempted}** configurations photutils could fit",
        ),
        (
            "consistency audit: repeat count",
            "docs/publication/method-code-consistency-audit.md",
            f"Each configuration is fitted {repeats} times by each tool",
        ),
        (
            "consistency audit: excluded-case count",
            "docs/publication/method-code-consistency-audit.md",
            f"The {failed} excluded configurations are systematic, not random"
            if isoster_failed == 0
            else f"The {excluded} excluded configurations",
        ),
        (
            "consistency audit: coverage figures restated in prose",
            "docs/publication/method-code-consistency-audit.md",
            f"including the {attempted}/{completed}/{failed} coverage figures",
        ),
        (
            "consistency audit: evidence-status row",
            "docs/publication/method-code-consistency-audit.md",
            "| Speed vs photutils | `benchmarks/performance/reference_speedup.json` (guarded by "
            f"`check_speedup_claims.py`) | {version} (`{commit}`), {date} |",
        ),
    ]

    # Every guarded page: no label names another run.
    for relative in sorted({relative for _, relative, _ in claims}):
        claims.append(
            (
                f"no other speed label on {relative}",
                relative,
                PageRule(
                    f"every 'measured with isoster X on DATE' names {version} and {date}",
                    lambda squashed, v=version, d=date: all(
                        match.groups() == (v, d) for match in SPEED_STAMP.finditer(squashed)
                    ),
                ),
            )
        )
    return claims


def self_test(archive: dict) -> int:
    """Perturb one numeric occurrence at a time and require a check to notice.

    A checker nobody has tried to fool is not evidence. This walks every number
    in each guarded file, changes just that occurrence, and reports the ones no
    check objects to. Most are legitimately out of scope -- this file guards
    only the speedup claims -- so the output is a coverage map. What it must not
    contain is a speedup figure.
    """
    guarded = sorted({relative for _, relative, _ in build_checks(archive)})
    unguarded: list[tuple[str, str, str]] = []
    total = 0

    for relative in guarded:
        path = REPO_ROOT / relative
        text = path.read_text()
        for match in re.finditer(r"\d+(?:\.\d+)?", text):
            total += 1
            token = match.group()
            if "." in token:
                bumped = f"{float(token) + 1.0:.{len(token.split('.')[1])}f}"
            else:
                bumped = str(int(token) + 1)
            mutated = {relative: text[: match.start()] + bumped + text[match.end() :]}
            if not _run(build_checks(archive), mutated, verbose=False):
                context = re.sub(r"\s+", " ", text[max(0, match.start() - 45) : match.end() + 25]).strip()
                unguarded.append((relative, token, context))

    print(f"self-test: perturbed {total} numeric occurrences, one at a time")
    print(f"  {total - len(unguarded)} were caught by at least one check; {len(unguarded)} were not")
    if unguarded:
        print("\ncoverage: occurrences no check speaks for (expected for anything")
        print("unrelated to the speedup claims; a speedup figure here is a bug)")
        by_file: dict[str, int] = {}
        for relative, _, _ in unguarded:
            by_file[relative] = by_file.get(relative, 0) + 1
        for relative, count in sorted(by_file.items()):
            print(f"  {relative}: {count}")
    return 0


def _run(
    checks: list[tuple[str, str, Union[str, PageRule]]], overrides: dict[str, str], verbose: bool = True
) -> list[str]:
    """Run every check, reading overridden files from memory rather than disk."""
    failures: list[str] = []
    for name, relative, expected in checks:
        text = overrides.get(relative)
        if text is None:
            text = (REPO_ROOT / relative).read_text()
        squashed = _squash(text)
        ok = expected(squashed) if isinstance(expected, PageRule) else _squash(expected) in squashed
        if verbose:
            print(f"{'OK  ' if ok else 'FAIL'} {name}  [{relative}]")
            if not ok:
                label = "expected" if isinstance(expected, PageRule) else "expected verbatim"
                print(f"       {label}: {expected!r}")
        if not ok:
            failures.append(name)
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Verify the checks fail on corrupted text.")
    args = parser.parse_args()

    if not ARCHIVE.is_file():
        raise SystemExit(
            f"archive not found: {ARCHIVE}\nRun benchmarks/performance/bench_vs_photutils.py, then archive_speedup.py."
        )
    archive = json.loads(ARCHIVE.read_text())

    # The archive must not silently shrink its own grid: the coverage numbers
    # are part of the claim, not decoration.
    completed = archive["completed_cases"]
    attempted = archive["attempted_cases"]
    excluded = archive.get("excluded_cases", archive["photutils_failures"])
    if completed + excluded != attempted:
        raise SystemExit(
            f"archive is internally inconsistent: {completed} completed + {excluded} excluded != {attempted} attempted"
        )
    provenance = archive.get("provenance") or {}
    missing = [key for key in ("isoster_version", "date", "package_commit", "repeats") if not provenance.get(key)]
    if missing:
        raise SystemExit(
            f"archive provenance lacks {missing}: the version and date labels cannot be checked. "
            "Re-archive a run made by the current bench_vs_photutils.py."
        )
    if not archive["all_completed_cases_passed"]:
        raise SystemExit("archive records a completed case that failed its accuracy criteria")
    if archive.get("provenance_warning"):
        print(f"WARNING: {archive['provenance_warning']}\n")

    # A file this checker guards but CI does not watch is a check that never
    # runs when it matters. Verify the two lists agree rather than trusting
    # that someone remembered to update the workflow.
    workflow = REPO_ROOT / ".github" / "workflows" / "docs.yml"
    if workflow.is_file():
        watched = workflow.read_text()
        unwatched = sorted(
            {relative for _, relative, _ in build_checks(archive)}
            - {relative for relative in {r for _, r, _ in build_checks(archive)} if f'"{relative}"' in watched}
        )
        # docs/** is watched as a glob, so anything under docs/ is covered.
        unwatched = [relative for relative in unwatched if not relative.startswith("docs/")]
        if unwatched:
            raise SystemExit(
                "these files are checked here but are not in the docs workflow's "
                f"trigger paths, so CI would not run on a change to them: {unwatched}"
            )

    if args.self_test:
        sys.exit(self_test(archive))

    checks = build_checks(archive)
    failed = _run(checks, overrides={})
    print(f"\n{len(checks) - len(failed)}/{len(checks)} checks passed")
    if failed:
        print("\nQuoted speedups no longer match the archived sweep:")
        for name in failed:
            print(f"  - {name}")
        sys.exit(1)


if __name__ == "__main__":
    main()
