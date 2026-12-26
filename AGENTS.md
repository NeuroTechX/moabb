# Working on MOABB

Follow [CONTRIBUTING.md](CONTRIBUTING.md). Target `develop`. Keep one purpose per PR.

1. Read the issue, PR and review threads. State the expected result and reproduce
   the current behavior. Compare every hunk to that promise. Split unrelated work.
   Agree on scope changes with the author before cutting promised behavior.
2. Trace callers, tests and examples with `rg -n 'Symbol|old_name' moabb examples docs`.
   Check downstream users such as Braindecode when changing a public interface.
3. Delete redundant work first. Reuse MOABB, MNE, scikit-learn or pyRiemann.
   Fix shared behavior once at its source. Name the caller for each new option,
   the repeated logic for each helper and the gap for each dependency.
4. Separate blockers (wrong result, leakage, broken API) from questions and style
   suggestions. Give a failing input and the smallest correction for each blocker.

## Make each test earn its place

- Search `moabb/tests` first. Extend an existing case or parameterize shared
  setup with `FakeDataset` or a tiny offline fixture. Keep distinct failures.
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
| Docs or examples | Inspect rendered output with `make -C docs html-noplot`. It skips gallery execution. Run the changed example separately. |

Use `--dl-data` or `--run-slow` for relevant marked cases. Report unverified paths.
Update the dataset summary when counts change and `docs/source/whats_new.rst` for user-visible changes.

## Before approval or merge

- Run `git fetch origin develop`. Read `git diff origin/develop...HEAD`, `git diff HEAD`
  and `git status --short`. Run `git diff --check origin/develop...HEAD` and
  `pre-commit run --from-ref origin/develop --to-ref HEAD`.
- Report the reproducer, before/after results, commands, counts, skips and any
  unreviewed files. Recheck the combined tree after updating the branch.
- Check `gh pr view NUMBER --json headRefOid,isDraft,reviewDecision,mergeStateStatus,reviews`.
  Match `headRefOid` to `git rev-parse HEAD`. Approval can survive a push.
  Review changes since the approving review’s `commit.oid`. Leave drafts to authors.
- Require a current branch, independent approval and passing `gh pr checks NUMBER --required`.
  Pin the merge with `--match-head-commit SHA`. Recheck after every push.
