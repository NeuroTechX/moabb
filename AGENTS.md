# Working on MOABB

Follow [CONTRIBUTING.md](CONTRIBUTING.md). Target `develop`.

## Decide what belongs

1. Read the issue, PR and review threads. State the expected result and reproduce
   the current behavior. Compare every hunk to that promise. Split unrelated work.
   Flag lost behavior before trimming. Agree on scope changes with the author.
2. Trace callers, tests and examples with `rg -n 'Symbol|old_name' moabb examples docs`.
   Check downstream users such as Braindecode when changing a public interface.
3. Delete redundant work first. Reuse MOABB, MNE, scikit-learn or pyRiemann.
   Fix shared behavior once at its source. Name the caller for each new option,
   the repeated logic for each helper and the gap for each dependency.
4. Separate blockers (wrong result, leakage, broken API) from questions and style
   suggestions. Give a failing input and the smallest correction for each blocker.

## Make each test earn its place

1. Find coverage with `rg -n 'symbol|fixture' moabb/tests`. Extend a case or
   parameter table before adding a function. Reuse `FakeDataset` or a tiny
   offline fixture. Keep downloads, timing loops and audits out of unit tests.
2. Name the wrong result the test catches. Run `python -m pytest -q -rfEs NODEID`
   before and after the fix. Check that the intended assertion fails first.
   A collection error, a skip or zero selected tests proves nothing.
3. Assert the public outcome against an independent expectation. For example,
   pass target code 1 through the loader and check the hand name from the
   codebook. Comparing two copies of the same mapping misses a swapped label.
4. Remove redundant new cases. Before deleting existing coverage, undo the fix
   locally and show which remaining test still catches the defect.

## Review the whole PR

- Run `git diff --stat origin/develop...HEAD`, then read `git diff origin/develop...HEAD`.
  Include local edits with `git diff HEAD` and check `git status --short`.
  If tests dwarf the fix, look for repeated setup and assertions. Keep distinct
  failure cases. Never compress code into unreadable lines to hit a quota.
- Run the affected test modules, `git diff --check origin/develop...HEAD` and
  `pre-commit run --from-ref origin/develop --to-ref HEAD`. Update
  `docs/source/whats_new.rst` for user-visible changes.
- Report the reproducer, before/after result, commands and relevant skips.
  Check `gh pr checks NUMBER` and the reviewed head SHA before merging.
