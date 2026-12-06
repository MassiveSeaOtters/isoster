"""Load and validate the frozen Stage 3 timing parameters.

Two plans exist, each fingerprinted and never edited in place:

- ``frozen_stage3_parameters.json`` (2026-08-26, fingerprint ``aa979185be5dbab4``):
  the August plan, 132 arms, three tools. It produced the August Stage 4 run and
  stays loadable so that run can be reproduced.
- ``frozen_stage3_parameters_v2.json`` (2026-12-06): amendment 1, which times
  isoster with both read methods (its cubic default and the bilinear read of
  isoster 1.0.0). It names the plan it amends and that plan's fingerprint, and
  says what changed and why. New Stage 4 runs use it by default.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from benchmarks.timing.stage1_fixtures import ENSEMBLE_REALIZATIONS, NOISE_ARMS, SEED_BLOCKS, stage1_fixtures

AUGUST_STAGE3_PARAMETERS = Path(__file__).with_name("frozen_stage3_parameters.json")
AMENDED_STAGE3_PARAMETERS = Path(__file__).with_name("frozen_stage3_parameters_v2.json")
#: The plan a new Stage 4 run uses when ``--parameters`` is not given.
FROZEN_STAGE3_PARAMETERS = AMENDED_STAGE3_PARAMETERS

#: Tool labels of the August plan, which has no ``tools`` field.
AUGUST_TOOLS = ("isoster", "photutils", "autoprof")
#: The August plan's isoster arm runs isoster with its defaults.
AUGUST_ISOSTER_CONFIG_BY_TOOL = {"isoster": {}}
NON_ISOSTER_TOOLS = ("photutils", "autoprof")


def _fingerprint(parameters):
    payload = {key: value for key, value in parameters.items() if key != "fingerprint"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(canonical).hexdigest()[:16]


def plan_tools(parameters) -> tuple[str, ...]:
    """Tool labels of a plan, in the order the session runner shuffles them."""
    return tuple(parameters.get("tools", AUGUST_TOOLS))


def isoster_config_by_tool(parameters) -> dict[str, dict]:
    """``IsosterConfig`` overrides for each isoster tool label of a plan."""
    return dict(parameters.get("isoster_config_by_tool", AUGUST_ISOSTER_CONFIG_BY_TOOL))


def _expected_arm_labels(tools):
    labels = set()
    for scope in ("fixed_aperture", "end_to_end"):
        for fixture, spec in stage1_fixtures().items():
            if scope == "fixed_aperture" and spec["scope"] == "end_to_end":
                continue
            for noise_arm in NOISE_ARMS:
                for harmonics_enabled in (False, True):
                    for tool in tools:
                        labels.add("|".join((scope, tool, fixture, noise_arm, str(harmonics_enabled))))
    return labels


def load_stage3_parameters(path=FROZEN_STAGE3_PARAMETERS):
    path = Path(path)
    parameters = json.loads(path.read_text())
    if parameters.get("fingerprint") != _fingerprint(parameters):
        raise ValueError("Stage 3 parameter fingerprint does not match its contents")
    if parameters.get("sessions") != 3 or parameters.get("repetitions_per_session") != ENSEMBLE_REALIZATIONS:
        raise ValueError("Stage 3 session or repetition count differs from the frozen decision")
    if parameters.get("campaign_seed_block") != SEED_BLOCKS["campaign"]:
        raise ValueError("Stage 3 campaign seed block differs from the frozen Stage 1 seed")
    tools = plan_tools(parameters)
    isoster_tools = isoster_config_by_tool(parameters)
    if len(set(tools)) != len(tools):
        raise ValueError(f"Stage 3 tool list repeats a tool: {tools}")
    for tool in tools:
        if tool not in NON_ISOSTER_TOOLS and tool not in isoster_tools:
            raise ValueError(f"Stage 3 tool {tool!r} is neither photutils, AutoProf nor a configured isoster arm")
    for tool, overrides in isoster_tools.items():
        if not tool.startswith("isoster") or not isinstance(overrides, dict):
            raise ValueError(f"Stage 3 isoster configuration for {tool!r} is malformed")
    batches = parameters.get("calls_per_batch_by_arm", {})
    expected = _expected_arm_labels(tools)
    if set(batches) != expected:
        raise ValueError(f"Stage 3 batch table does not contain exactly the {len(expected)} arms of tools {tools}")
    if any(not isinstance(value, int) or value < 1 for value in batches.values()):
        raise ValueError("Stage 3 batch counts must be positive integers")
    amends = parameters.get("amends")
    if amends is not None:
        amended = load_stage3_parameters(path.with_name(amends["file"]))
        if amended["fingerprint"] != amends["fingerprint"]:
            raise ValueError(
                f"Stage 3 amendment names fingerprint {amends['fingerprint']} for {amends['file']}, "
                f"which now has {amended['fingerprint']}"
            )
    return parameters
