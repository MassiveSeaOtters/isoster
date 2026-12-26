#!/usr/bin/env bash
# Launch the session B three-way timing campaign (unit B7): isoster (cubic default and
# bilinear read), photutils and AutoProf, under the amended Stage 3 plan
# (frozen_stage3_parameters_v2.json). Plain-English instructions:
# docs/agent/b7-three-way-timing-launch.md.
#
# Usage, from anywhere:
#   launch_stage4_session_b.sh [--check] [--package-commit COMMIT] [NEW_FOLDER]
#
#   --check                  every check, in a temporary folder; no campaign
#   --package-commit COMMIT  the isoster/ code to time; it must be the code that is checked out.
#                            Default: 7f72433, the 1.7.0 code of the run of 2026-12-08.
#                            Use HEAD to time the current commit.
#   NEW_FOLDER               run folder, for example for a restart. Default: a folder under
#                            ~/.cache/isoster named after the version and, for other code than
#                            the default, the commit.
#
# The two interpreters can be set with ISOSTER_PYTHON and AUTOPROF_PYTHON.
#
# The real run:
#   1. refuses if the run folder exists, if isoster/ differs from the chosen package commit,
#      if the scripts the run uses have uncommitted changes, if an interpreter is missing,
#      if the disk is short of space, or if a one-reading machine probe finds another machine
#      than the plan was frozen for (Mac13,2 with 20 cores), a thermal warning or a load above
#      the shared-machine ceiling (12);
#   2. exports the committed code with `git archive` into RUN_FOLDER/source, so later edits
#      in the live folder cannot reach the running campaign;
#   3. prints isoster.__version__ and isoster.__file__ from that export (refusing unless they
#      are the version of the package commit and inside the export), the package versions and
#      the plan's dry run;
#   4. starts the campaign detached (nohup, with caffeinate against idle sleep), writing
#      everything to RUN_FOLDER/launch.log and the campaign to RUN_FOLDER/campaign.
# The campaign runs under the shared-machine rules (shared_machine_policy.json, decided
# 2026-12-08): a 5-minute baseline with median load at or below 12; then every 10 s the load
# and the five busiest processes are recorded, and only a thermal warning stops a session.
# Agent sessions and other users' work are allowed; the report
# (summarize_stage4_three_way.py) gives the load, the spreads and whether each ratio is settled.

set -euo pipefail

FROZEN_PACKAGE_COMMIT=7f72433
RUN_FOLDER_PARENT="$HOME/.cache/isoster"
# August used 24.7 GiB of per-call AutoProf files (three session workspaces); ask for room to spare.
MIN_FREE_GIGABYTES=60
# Paths the campaign imports; they must match the commit that is exported.
RUN_PATHS=(isoster benchmarks/__init__.py benchmarks/autoprof_env.py benchmarks/timing benchmarks/harmonic_scale benchmarks/utils)

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# The project's environment, one per Mac and outside Dropbox. Called directly, not through
# `uv run`, so that nothing re-syncs the environment while the campaign runs.
PROJECT_INTERPRETER="${ISOSTER_PYTHON:-$HOME/Development/venvs/otters/isoster/bin/python}"
# The AutoProf environment of the August and December runs where it exists, else the
# project's usual one (benchmarks/autoprof_env.py). Both hold AutoProf 1.3.4.
AUTOPROF_INTERPRETER="$HOME/.venvs/isoster_autoprof_py310/bin/python"
[ -x "$AUTOPROF_INTERPRETER" ] || AUTOPROF_INTERPRETER="$HOME/.venvs/autoprof_venv/bin/python"
AUTOPROF_INTERPRETER="${AUTOPROF_PYTHON:-$AUTOPROF_INTERPRETER}"
MACHINE_POLICY=benchmarks/timing/shared_machine_policy.json

say() { echo "[launch] $*"; }
refuse() {
    echo "[launch] REFUSING: $*" >&2
    exit 1
}

CHECK_ONLY=0
PACKAGE_COMMIT="$FROZEN_PACKAGE_COMMIT"
RUN_FOLDER=""
while [ $# -gt 0 ]; do
    case "$1" in
        --check) CHECK_ONLY=1 ;;
        --package-commit)
            [ $# -ge 2 ] || refuse "--package-commit needs a commit"
            PACKAGE_COMMIT="$2"
            shift
            ;;
        -*) refuse "unknown option $1" ;;
        *)
            [ -z "$RUN_FOLDER" ] || refuse "more than one run folder given: $RUN_FOLDER and $1"
            RUN_FOLDER="$1"
            ;;
    esac
    shift
done
case "$RUN_FOLDER" in
    /* | "") ;;
    *) RUN_FOLDER="$PWD/$RUN_FOLDER" ;;
esac

cd "$REPO"

# --- 1. checks that create nothing -------------------------------------------------------
PACKAGE_COMMIT="$(git rev-parse --verify --quiet --short "$PACKAGE_COMMIT^{commit}")" ||
    refuse "no such commit in this repository; see --package-commit"
EXPECTED_ISOSTER_VERSION="$(git show "$PACKAGE_COMMIT:pyproject.toml" | sed -n 's/^version = "\(.*\)"/\1/p')"
[ -n "$EXPECTED_ISOSTER_VERSION" ] || refuse "no version found in pyproject.toml at $PACKAGE_COMMIT"
IS_FROZEN_PACKAGE=0
[ "$PACKAGE_COMMIT" != "$(git rev-parse --short "$FROZEN_PACKAGE_COMMIT")" ] || IS_FROZEN_PACKAGE=1

if [ -n "$RUN_FOLDER" ]; then
    [ -d "$(dirname "$RUN_FOLDER")" ] || refuse "parent folder $(dirname "$RUN_FOLDER") does not exist"
else
    RUN_FOLDER="$RUN_FOLDER_PARENT/stage4_session_b_${EXPECTED_ISOSTER_VERSION//./_}"
    [ "$IS_FROZEN_PACKAGE" = 1 ] || RUN_FOLDER="${RUN_FOLDER}_$PACKAGE_COMMIT"
fi
if [ -e "$RUN_FOLDER" ]; then
    if [ "$CHECK_ONLY" = 1 ]; then
        say "note: $RUN_FOLDER already exists; the real run would refuse it"
    else
        refuse "$RUN_FOLDER already exists. Nothing is overwritten: pass a new folder, e.g. ${RUN_FOLDER}_try2"
    fi
fi
# The default parent is made in step 2; until then, measure the disk it will be on.
RUN_PARENT="$(dirname "$RUN_FOLDER")"
while [ ! -d "$RUN_PARENT" ]; do RUN_PARENT="$(dirname "$RUN_PARENT")"; done

git diff --quiet "$PACKAGE_COMMIT" HEAD -- isoster/ ||
    refuse "isoster/ at HEAD differs from the package commit $PACKAGE_COMMIT. To time the current commit, add: --package-commit HEAD"
git diff --quiet HEAD -- "${RUN_PATHS[@]}" ||
    refuse "uncommitted changes in the paths the campaign uses (${RUN_PATHS[*]}); commit or stash them"
untracked="$(git ls-files --others --exclude-standard -- "${RUN_PATHS[@]}")"
[ -z "$untracked" ] || refuse "untracked files in the paths the campaign uses: $untracked"
COMMIT="$(git rev-parse HEAD)"
BRANCH="$(git rev-parse --abbrev-ref HEAD)"

[ -x "$PROJECT_INTERPRETER" ] || refuse "project interpreter not found: $PROJECT_INTERPRETER (in the project folder run: uv sync --extra dev --extra docs)"
[ -x "$AUTOPROF_INTERPRETER" ] || refuse "AutoProf interpreter not found: $AUTOPROF_INTERPRETER (recipe: benchmarks/exhausted/README.md; or set AUTOPROF_PYTHON)"

free_gigabytes="$(df -g "$RUN_PARENT" | awk 'NR == 2 {print $4}')"
[ "$free_gigabytes" -ge "$MIN_FREE_GIGABYTES" ] ||
    refuse "only $free_gigabytes GB free under $RUN_PARENT; the campaign needs at least $MIN_FREE_GIGABYTES GB"

# One instantaneous reading; the campaign's own 5-minute baseline comes later. Refusing here
# keeps a busy machine from using up the run folder name.
if probe_output="$(PYTHONDONTWRITEBYTECODE=1 "$PROJECT_INTERPRETER" benchmarks/timing/preflight.py --probe --shared-machine 2>&1)"; then
    probe_status=0
else
    probe_status=$?
fi
if [ "$probe_status" != 0 ] && [ "$CHECK_ONLY" = 0 ]; then
    echo "$probe_output"
    refuse "the machine check failed for the reasons above. A high load or heat passes with time; another machine than the plan was frozen for does not"
fi

# --- 2. run folder, frozen source export, log ---------------------------------------------
if [ "$CHECK_ONLY" = 1 ]; then
    RUN_FOLDER="$(mktemp -d "${TMPDIR:-/tmp}/stage4_session_b_check.XXXXXX")"
else
    mkdir -p "$(dirname "$RUN_FOLDER")"
    mkdir "$RUN_FOLDER"
fi
SOURCE="$RUN_FOLDER/source"
CAMPAIGN="$RUN_FOLDER/campaign"
LOG="$RUN_FOLDER/launch.log"
mkdir "$SOURCE"
git archive "$COMMIT" | tar -x -C "$SOURCE"
echo "$COMMIT" >"$SOURCE/SOURCE_COMMIT"
exec > >(tee -a "$LOG") 2>&1

say "mode: $([ "$CHECK_ONLY" = 1 ] && echo 'check only (no campaign)' || echo 'campaign')"
say "date: $(date '+%Y-%m-%d %H:%M:%S %Z')"
say "uptime: $(uptime)"
say "run folder: $RUN_FOLDER"
say "source: git archive of $COMMIT (branch $BRANCH) in $SOURCE"
say "isoster/ identical to $PACKAGE_COMMIT: yes (git diff --quiet $PACKAGE_COMMIT -- isoster/)"
if [ "$IS_FROZEN_PACKAGE" = 0 ]; then
    say "note: this is not the code the plan names ($FROZEN_PACKAGE_COMMIT, 1.7.0); quote its commit with the times"
fi
say "free disk under $RUN_PARENT: $free_gigabytes GB"
say "project interpreter: $PROJECT_INTERPRETER"
say "AutoProf interpreter: $AUTOPROF_INTERPRETER"
echo "$probe_output" | sed 's/^/[launch] probe: /'
say "busiest processes at launch (other users' jobs are named in the record):"
{ ps -Ao user,pid,pcpu,etime,comm -r || true; } | sed -n '1,15s/^/[launch]   /p'

# --- 3. what the export imports -----------------------------------------------------------
cd "$SOURCE"
"$PROJECT_INTERPRETER" - "$SOURCE" "$EXPECTED_ISOSTER_VERSION" <<'PYTHON'
import importlib.metadata
import sys
from pathlib import Path

source, expected_version = Path(sys.argv[1]).resolve(), sys.argv[2]
sys.path.insert(0, str(source))
import isoster  # noqa: E402
from isoster.config import IsosterConfig  # noqa: E402

print(f"[launch] python {sys.version.split()[0]} at {sys.executable}")
print(f"[launch] isoster.__version__ = {isoster.__version__}")
print(f"[launch] isoster.__file__ = {isoster.__file__}")
print(f"[launch] isoster default sampling_interpolation = {IsosterConfig().sampling_interpolation}")
for name in ("numpy", "scipy", "astropy", "photutils", "numba", "llvmlite"):
    print(f"[launch] {name} {importlib.metadata.version(name)}")
if isoster.__version__ != expected_version:
    raise SystemExit(f"[launch] REFUSING: isoster.__version__ is {isoster.__version__}, expected {expected_version}")
if source not in Path(isoster.__file__).resolve().parents:
    raise SystemExit(f"[launch] REFUSING: isoster was imported from outside the export {source}")
PYTHON
"$PROJECT_INTERPRETER" "$SOURCE/benchmarks/timing/run_stage4_campaign.py" --output "$CAMPAIGN" --dry-run \
    --shared-machine-policy "$SOURCE/$MACHINE_POLICY"

if [ "$CHECK_ONLY" = 1 ]; then
    if [ "$probe_status" != 0 ]; then
        say "the machine probe would refuse a real launch now (see the probe lines above)"
    fi
    say "check finished; nothing was launched. Temporary folder: $RUN_FOLDER"
    exit 0
fi

# --- 4. the campaign, detached --------------------------------------------------------------
nohup caffeinate -i bash -c '
    "$@"
    status=$?
    echo "[launch] runner exited with code $status at $(date "+%Y-%m-%d %H:%M:%S %Z")"
    echo "[launch] uptime at the end: $(uptime)"
    echo "[launch] busiest processes at the end:"
    ps -Ao user,pid,pcpu,etime,comm -r | head -15 | sed "s/^/[launch]   /"
' launch_stage4_session_b \
    "$PROJECT_INTERPRETER" "$SOURCE/benchmarks/timing/run_stage4_campaign.py" \
    --output "$CAMPAIGN" --autoprof-python "$AUTOPROF_INTERPRETER" \
    --shared-machine-policy "$SOURCE/$MACHINE_POLICY" \
    </dev/null >>"$LOG" 2>&1 &
echo "$!" >"$RUN_FOLDER/launcher.pid"
say "campaign started in the background (launcher pid $(cat "$RUN_FOLDER/launcher.pid"))"
say "follow it with:  tail -f $LOG"
say "other work may run; please start no heavy jobs of our own (fits, test suites, docs builds) until the log ends with 'runner exited with code'"
