# Session B: re-measure the paper's evidence on 1.7.0 (branch `session-b-evidence`)

Status: agreed with the user on 2026-12-05; complete on 2026-12-09. Units B1-B6 and B8 on
2026-12-06 (records `docs/publication/reference/2026-12-05-*.md`); B7, the three-way timing, run
on 2026-12-08 under the shared-machine rules below (record
`docs/publication/reference/2026-12-08-three-way-timing-1-7-0.md`); B9, the independent check,
on 2026-12-09: two read-only reviewers on the frozen export `fa8bc14` recomputed a sample of
numbers from every record (their scripts in `outputs/benchmark_session_b/b9/`, untracked); no
number was wrong; one miscount and some wording were corrected,
and the OS upgrade of 2026-12-06 (macOS 15.7.3, as recorded by B1-B3 on 2026-12-05, to 27.2.1 for B7) is recorded. Source: items N1-N9 of the
pre-drafting review (`docs/archive/review-pre-drafting-2026-12-03.md`, rows N1-N9), the status
table in `docs/publication/README.md`, and the session B inventory (journal
`docs/agent/journal/2026-12-05-session-b-evidence.md`). Session A (1.6.0, `1ccde25`) and the
1.7.0 follow-up (`7f72433`) are merged; this session measures, it does not change the fitter.

## Rules for this session

- **The package is frozen.** `isoster/` stays byte-identical to `7f72433` for the whole session;
  every record states "isoster 1.7.0, package code at git 7f72433" and is produced only after
  `git diff --quiet 7f72433 -- isoster/` succeeds. A bug found in the package stops the unit and
  comes back to the user; it is not fixed here.
- **Every number has a script and a printed source.** Each record gives the command, the git
  commit of the scripts, the date, the machine (Mac13,2, 20 CPUs), the load average at the start
  (`uptime`) and the output folder. Quote only printed numbers.
- **Timings and campaigns never overlap.** No timing run while a campaign of ours runs; each
  timing record states the load average before and after. Other users' jobs are named in the
  record when present.
- **Long campaigns run from a frozen `git archive` export** of the branch at the commit where
  their scripts were finished (print `isoster.__file__`), so editing scripts in the live folder
  cannot reach a running campaign. One code-writing agent in the live folder at a time.
- **Nothing is overwritten or deleted.** Re-fits go to new folders with new campaign names;
  results of other tools are linked, not copied or moved.
- New records go in `docs/publication/reference/` (dated); a record they replace says so at its
  top; `docs/publication/README.md`'s table is updated at the end.

## Decisions (user, 2026-12-05)

1. **Scope: everything, in order.** Quick isoster-only items first; then the mock and SGA
   re-fits (they tolerate a busy machine); the three-way timing last, started only when the
   machine is quiet (load checked first).
2. **Speed against photutils (N1a): controlled repeats.** A warm-up, the order of the two tools
   alternating, several repeats per configuration, the median per configuration; isoster with its
   default settings as users run them (the 1.6.0 error column included).
3. **SGA-2020 re-fit (N4): a new campaign folder**, photutils and AutoProf results linked; the
   1.2.3 results untouched. The four arms using options removed in 1.3.0 (`reg_outer_damp`,
   `reg_outer_strong`, `reg_outer_center_heavy_5x`, `stack_all`) are dropped; the record says so.
4. **docs/08 (N8):** port the HSC nine-galaxy script to the current settings and re-measure
   every current-rule number on 1.7.0; the rows of the rule before 1.3.0 (including 0.203) stay
   as history, labelled with experiment commit `31f5f82`.

## Work units

| Unit | Content | Acceptance |
|---|---|---|
| B1 | Technical-chapter timings (N1c, N6): count samples on the compiled path (169 against 467); replace the band-scaling table, which times a function the default fit no longer calls, with the default multi-band fit; fix the iteration-0 description (geometry steps since 1.6.0); bring the numbers outside the checker under it or drop them (110 ms, 20 ms per megapixel, 1.25 / 1.32, 1-3 %, 0.11 ms per ring, "414 against 414"); re-archive `reference_timings.json` with version, commit and date (18 sessions); apply the checker's replacements | `check_draft_numbers.py` passes with the new archive; Sphinx -E -W |
| B2 | Quick isoster-only items: multi-band joint/separate ratio on 1.7.0 (N7); SGA cubic spot check on 1.7.0, with what `cubic_nan_masked` tests since 1.6.0 (N5); N9 (`sga_check.py fit 200`, `mock_truth_mb.py`, `flux_scale_dependence.py`; `check_speedup_claims.py` also covering `docs/index.md`); the unlabelled numbers in `docs/10-multiband.md` (about lines 491-500) and `docs/07-lsb-features.md` (runtime table, drift table): re-measure or label | A dated record per item; documents updated |
| B3 | Speed against photutils (N1a), decision 2: protocol added to `bench_vs_photutils.py`, run, archived with version and commit; `check_speedup_claims.py` checks the version label; README, `docs/index.md`, `CITATION.cff` and the audit updated (`CLAUDE.md` line 7 by the main session) | New `reference_speedup.json`; record; checker passes |
| B4 | docs/08 (N8), decision 4: HSC script ported into `benchmarks/outer_regularization/`; mock tables, SGA fractions (with the `sga_isoster` script) and 5.0e-14 re-measured; old-rule rows labelled | Every docs/08 number has a printed source on 1.7.0 or a `31f5f82` label |
| B5 | Round-2 mock accuracy (N2, N3): isoster arms only, new campaign names (`skip_existing` would keep the 1.0.0 profiles otherwise), photutils and AutoProf folders linked; time a small sample first; scoring (`round2_small_sample`, `round2_rescore_tables`), switch radius, combined summary; new records superseding the 2026-11-29 rescore and the 2026-10-11 summary | Records; both headline arms reported (`samp_cubic_ea` and the default configuration) |
| B6 | SGA-2020 round 2 (N4), decision 3: re-fit into a new campaign folder, metrics re-rendered, Phase 4 scripts; the 1,333 / 1,523 mix in the old record resolved | Record superseding the first section of the 2026-10-13 record |
| B7 | Three-way timing (N1b): `run_stage4_campaign.py --shared-machine-policy` into a new folder (shared-machine rules, 2026-12-08); report with `summarize_stage4_three_way.py`; LaTeX `timing-benchmark.tex` and the record updated | Record; load range stated; spreads and settled ratios reported |
| B8 | Documents: `docs/publication/README.md` table, superseded-record notes, the audit, the paper planning notes; Sphinx -E -W, `check_draft_numbers.py`, `check_speedup_claims.py` | Gates pass |
| B9 | Independent review on a frozen export: re-derive a sample of the new numbers from the raw outputs; check every quoted number has a source; final report | No merge or push without the user's approval |

## Amendment, 2026-12-08: B7 on a shared machine

Decided by the user: a quiet machine cannot be had here, and users do not run isoster on one, so
the run-to-run variation under ordinary load is part of the measurement. B7 runs with
`benchmarks/timing/shared_machine_policy.json` (the August contract `frozen_stage1_contract.json`
and its fingerprint are unchanged, and remain the runner's default):

- start: median load of 30 readings over 5 minutes at or below 12 (August: 4), leaving at least
  4 of the 16 performance cores free; agent sessions and other users' work are allowed;
- during: every 10 s the load and the five busiest processes are recorded, and every record
  carries its finish time; only a thermal warning stops a session (then retried, as in August);
  our own heavy work is not run at the same time (a rule for us, not a check);
- report (`benchmarks/timing/summarize_stage4_three_way.py`): each tool's median with its middle
  half and 5-95 % range; each ratio as August defined it and per round (the tools run back to
  back in shuffled order, so a round's ratio sees one load); the load over the run; the
  photutils and AutoProf times against August's (both unchanged, so this is the shared machine's
  slowdown); records finished above load 15 are counted;
- a ratio is settled when its three session values and its values from the quieter and busier
  half of the rounds agree within 10 % (largest / smallest - 1); one that is not is reported as
  such, not as a single number.
