"""The photutils speedup is quoted with the label of the run it comes from.

``benchmarks/performance/check_speedup_claims.py`` rebuilds every quoted clause
from ``reference_speedup.json``, including "measured with isoster <version> on
<date>", and rejects any other such label on a guarded page. These tests pin
that a stale label fails even when the number is right, and that
``archive_speedup.py`` refuses a pilot subset and counts the configurations
either tool could not fit.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "benchmarks" / "performance"))

from archive_speedup import describe_failures, summarize  # noqa: E402
from check_speedup_claims import SPEED_STAMP, PageRule, _run, build_checks  # noqa: E402

ARCHIVE = PROJECT_ROOT / "benchmarks" / "performance" / "reference_speedup.json"


@pytest.fixture
def archive() -> dict:
    if not ARCHIVE.is_file():
        pytest.skip(f"{ARCHIVE} not present")
    loaded = json.loads(ARCHIVE.read_text())
    if not (loaded.get("provenance") or {}).get("isoster_version"):
        pytest.skip("archive predates the provenance block")
    return loaded


def _label_rule(archive: dict, relative: str) -> PageRule:
    return next(
        expected
        for name, path, expected in build_checks(archive)
        if path == relative and isinstance(expected, PageRule)
    )


class TestLabelRule:
    def test_current_label_passes(self, archive):
        provenance = archive["provenance"]
        page = f"median 1x, measured with isoster {provenance['isoster_version']} on {provenance['date']}."
        assert _label_rule(archive, "docs/index.md")(page)

    @pytest.mark.parametrize(
        "stale",
        [
            "measured with isoster 1.1.0 on 2026-10-11",
            "measured with version 1.1.0",
            "measured with isoster 0.0.1 on 2026-12-05",
        ],
    )
    def test_stale_label_fails(self, archive, stale):
        provenance = archive["provenance"]
        page = f"measured with isoster {provenance['isoster_version']} on {provenance['date']}; {stale}."
        assert not _label_rule(archive, "docs/index.md")(page)

    def test_pattern_reads_version_and_date(self):
        match = SPEED_STAMP.search("x; measured with isoster 1.7.0 on 2026-12-05).")
        assert match.groups() == ("1.7.0", "2026-12-05")

    def test_right_number_wrong_label_fails_the_quoted_clause(self, archive):
        """Swap only the version in the home-page sentence: a check must notice."""
        relative = "docs/index.md"
        text = (PROJECT_ROOT / relative).read_text()
        version = archive["provenance"]["isoster_version"]
        page_checks = [check for check in build_checks(archive) if check[1] == relative]
        assert not _run(page_checks, {relative: text}, verbose=False)
        mutated = text.replace(f"isoster {version} on", "isoster 0.0.1 on")
        assert _run(page_checks, {relative: mutated}, verbose=False)


class TestArchiveCoverage:
    def _run_file(self, tmp_path, every: int, isoster_failed: list[dict]) -> Path:
        cases = [
            {
                "params": {
                    "n": 1.0,
                    "R_e": 20,
                    "eps": 0.3,
                    "pa": 0.0,
                    "noise_snr": None,
                    "image_size": 512,
                    "seed": 42,
                },
                "speedup": 50.0 + index,
            }
            for index in range(5)
        ]
        for index, case in enumerate(cases):
            case["params"]["R_e"] = 20 + index
        failure = {
            "n": 1.0,
            "R_e": 99,
            "eps": 0.0,
            "pa": 0.0,
            "noise_snr": 50,
            "image_size": 512,
            "seed": 42,
            "exception_type": "ValueError",
            "message": "x",
        }
        run = {
            "provenance": {"every": every, "protocol": "controlled", "repeats": 5, "git_head": "abc"},
            "environment": {"git_worktree": {"dirty": False}},
            "summary": {
                "attempted_cases": 6,
                "failed_configurations": [failure],
                "isoster_failed_configurations": isoster_failed,
                "all_completed_cases_passed": True,
            },
            "test_cases": cases,
        }
        path = tmp_path / "run.json"
        path.write_text(json.dumps(run))
        return path

    def test_pilot_subset_is_refused(self, tmp_path):
        with pytest.raises(SystemExit, match="pilot"):
            summarize(self._run_file(tmp_path, every=25, isoster_failed=[]))

    def test_a_configuration_both_tools_fail_is_excluded_once(self, tmp_path):
        failure = {
            "n": 1.0,
            "R_e": 99,
            "eps": 0.0,
            "pa": 0.0,
            "noise_snr": 50,
            "image_size": 512,
            "seed": 42,
            "exception_type": "RuntimeError",
            "message": "y",
        }
        archived = summarize(self._run_file(tmp_path, every=1, isoster_failed=[failure]))
        assert archived["excluded_cases"] == 1
        assert archived["isoster_failures"] == 1
        assert archived["photutils_failures"] == 1

    def test_failures_are_described_per_tool(self):
        text = describe_failures([], 243, 243, isoster_failures=[])
        assert "photutils fitted all 243" in text and "isoster fitted all 243" in text
        assert "not recorded" in describe_failures([], 243, 243, isoster_failures=None)
