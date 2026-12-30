# Working on MOABB

Follow [CONTRIBUTING.md](CONTRIBUTING.md). Target `develop`. Keep one purpose per PR.

1. Read the issue, PR and review threads. State the expected result and reproduce
   the current behavior. Compare every hunk to that promise. Split unrelated work.
   Agree on scope changes with the author before cutting promised behavior.
2. Trace callers, tests and examples with `rg -n 'Symbol|old_name' moabb examples docs`.
   Check downstream users such as Braindecode when changing a public interface.
3. Apply YAGNI before DRY. What breaks today if this hunk is omitted?
   Drop speculative options, wrappers and dependencies. Name the current caller
   or documented requirement. Extract a helper only for a shared rule or a
   distinct operation. Reuse MOABB, MNE, scikit-learn or pyRiemann.
   Fix shared behavior once at its source. Try an optional upstream estimator
   in an example before adding a MOABB interface. State the gap it fills.
4. Separate blockers (wrong result, leakage, broken API) from questions and style
   suggestions. Give a failing input and the smallest correction for each blocker.

## Make each test earn its place

- Search `moabb/tests` first. Extend an existing test file instead of creating
  standalone per-issue files (`test_issue_NNN_*.py`). Collapse related cases
  into one `@pytest.mark.parametrize` test with `FakeDataset` or a tiny offline
  fixture rather than duplicating setup across many small functions.
- Favor minimal, high-signal tests over coverage padding. Keep test diffs
  proportionate to the change: name the distinct defect each case catches, and
  avoid tests that just restate the implementation or inflate line counts.
- Run `python -m pytest -vv -rfEs NODEID` before and after a fix. Require the
  intended assertion to fail, then pass. Check the selected IDs and skips.
- Use independent expectations. Forenzo LR target 1 means right per [KiltHub](https://doi.org/10.1184/R1/23677098.v1).
  Two copies of the same mapping can agree while both hands are reversed.
- Before removing or weakening an assertion, restore the defect in a disposable
  checkout and name the remaining test that catches it. For refactors compare
  public outputs on identical inputs. Measure speed separately from unit tests.

## Run the affected modules and examples

| Change | Evidence and starting points in `moabb/tests/` |
|---|---|
| Dataset or provider | Verify real events against the codebook. Check units, exact subject/session pairs, trial counts and provider fallback through `get_data`. See `test_datasets.py`, `test_download.py`, `test_summary_trials.py`. |
| Paradigm or splitter | Check labels and channel order in `test_paradigms.py`. Split on indices. Verify exact folds and held-out groups or time boundaries in `test_splits.py` or `test_purged_epoch_minimal.py`. |
| Evaluation or cache | Change one setting. With that setting and a fixed seed, compare scores in the reused directory and an empty directory. Verify old results remain readable. See `test_evaluations.py`, `test_analysis.py`. |
| Estimator | Check a non-default value, invalid input and a known numerical result in `test_classification.py` or the relevant pipeline tests. |
| Docs or examples | Run the changed example separately. Inspect rendered output with `make -C docs html-noplot`, which skips gallery execution. For comparisons, keep the test trials fixed and report exclusions, errors and abstentions. |

For NEMAR-backed datasets, pin `MOABB_DOWNLOAD_PROVIDER=nemar` and test `auto`
fallback separately. Run Tutorial 5 with fresh results using
`MOABB_DOWNLOAD_PROVIDER=nemar MOABB_RESULTS="$(mktemp -d)" python examples/tutorials/tutorial_5_combining_datasets.py`.
Verify that Cattan loads from NEMAR without contacting Zenodo.

Use `--dl-data` or `--run-slow` for relevant marked cases. Report unverified paths.
Update the dataset summary when counts change and `docs/source/whats_new.rst` for user-visible changes.

## Before approval or merge

- Run `git fetch origin develop`. Read `git diff origin/develop...HEAD`, `git diff HEAD`
  and `git status --short`. Run `git diff --check origin/develop...HEAD` and
  `pre-commit run --from-ref origin/develop --to-ref HEAD`.
- In the PR, pair each behavior claim with a reproducer, before/after results,
  commands, counts and skips. Name unreviewed files. Keep exploratory results
  separate from held-out evidence. Recheck the combined tree after updates.
  For overlapping PRs use `git merge-tree --write-tree SHA1 SHA2` to find
  conflicts before merging. Test resolved changes in a separate worktree.
- Leave drafts to their authors. Inspect failed logs before retrying. A fork
  awaiting permission can show only pre-commit and still exit zero from
  `gh pr checks NUMBER --required`. Inspect the diff before starting fork CI.
- From the reviewed checkout, run `python -I /trusted/moabb/scripts/check_pr.py NUMBER`
  with authenticated `gh`. Use the path to a trusted copy outside the PR.
  It exits nonzero for blockers or incomplete evidence and never merges.
- Check `gh pr view NUMBER --json headRefOid,isDraft,reviewDecision,mergeStateStatus,reviews`.
  If approval survived a push, review `git diff APPROVED_SHA HEAD` using the
  approving review's `commit.oid`. Resolve open threads with the author.
  If you contributed a fix, leave approval to another maintainer.
- Require a current branch, independent approval and all required checks passing.
  Match `git rev-parse HEAD` to the live PR and pin the merge with
  `--match-head-commit SHA`. Recheck after every push. Repository admins may
  explicitly choose to merge their own verified PRs directly with `--admin`
  once all required checks pass; automated agents must not bypass branch
  protection.
