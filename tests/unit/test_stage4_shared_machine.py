"""Session B shared-machine rules for the Stage 4 timing campaign, and its report."""

from __future__ import annotations

import pytest

from benchmarks.timing.preflight import evaluate, load_machine_policy
from benchmarks.timing.run_stage2_calibration import _indicator_sample
from benchmarks.timing.summarize_stage4_three_way import report

POLICY = load_machine_policy()
NO_THERMAL = {"warnings_recorded": False, "detail": []}


def test_shared_policy_ceiling_replaces_the_august_bound_only_when_passed():
    busy = {"median": 7.3, "min": 6.0, "max": 9.0}
    assert evaluate(busy, [], NO_THERMAL, load_limit=POLICY["baseline_median_max"]) == []
    assert evaluate(busy, [], NO_THERMAL)  # August contract still refuses it
    over = {**busy, "median": POLICY["baseline_median_max"] + 0.1}
    assert evaluate(over, [], NO_THERMAL, load_limit=POLICY["baseline_median_max"])


@pytest.mark.parametrize("thermal, contaminated", [(NO_THERMAL, False), ({"warnings_recorded": True}, True)])
def test_shared_monitor_ignores_named_processes_and_stops_only_on_heat(monkeypatch, thermal, contaminated):
    module = "benchmarks.timing.run_stage2_calibration"
    monkeypatch.setattr(f"{module}.load_average", lambda: 13.0)
    monkeypatch.setattr(f"{module}.thermal_warnings", lambda: thermal)
    monkeypatch.setattr(f"{module}.busiest_processes", lambda count: ["claude (40.0%)"][:count])
    monkeypatch.setattr(f"{module}.competing_processes", lambda: pytest.fail("names are not judged"))
    sample = _indicator_sample(POLICY)
    assert sample["contaminated"] is contaminated
    assert sample["busiest_processes"] == ["claude (40.0%)"]


def _summary(photutils_factor_at_load):
    """3 sessions x 4 rounds; isoster 1 s, photutils factor(load) s; load rises round by round."""
    records, trace = [], []
    for session in range(3):
        for realization in range(4):
            when = 1000.0 * session + 10.0 * realization
            load = 2.0 + 4.0 * realization
            trace.append({"time": when, "load": load})
            for tool, seconds in (("isoster", 1.0), ("photutils", photutils_factor_at_load(load))):
                records.append(
                    {
                        "scope": "end_to_end",
                        "fixture": "f",
                        "noise_arm": "n",
                        "harmonics_enabled": False,
                        "tool": tool,
                        "session_index": session,
                        "realization_index": realization,
                        "fit_plus_harness_s": seconds,
                        "timing_eligible": True,
                        "finished_unix_time": when + 1.0,
                    }
                )
    return {
        "records": records,
        "accepted_attempt": "x/attempt_01",
        "attempts": [{"attempt": 1, "trace": trace}],
    }


def test_report_settles_a_load_independent_ratio_and_flags_a_load_dependent_one():
    steady = report(_summary(lambda load: 10.0))
    (row,) = steady["ratios"]
    assert row["ratio_of_medians"] == pytest.approx(10.0)
    assert row["half_spread"] == pytest.approx(0.0)
    assert row["settled"] is True
    assert steady["load"]["fraction_above_high_load"] == pytest.approx(0.0)

    drifting = report(_summary(lambda load: 10.0 * (1.0 + load / 20.0)))
    (row,) = drifting["ratios"]
    assert row["half_median_loads"][0] < row["half_median_loads"][1]
    assert row["half_spread"] > 0.10
    assert row["settled"] is False
