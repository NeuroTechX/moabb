# Working on MOABB

Follow [CONTRIBUTING.md](CONTRIBUTING.md). Target `develop`. Keep one observable
change per PR. Start by reproducing the problem on the current base.

## Find the smallest fix

- Run `rg -n 'symbol|behavior' moabb docs/source examples` with the actual names.
  Trace callers, existing fixtures and the public API before editing.
- Prefer deletion, then reuse, then a small change where the behavior lives.
  Check MOABB, MNE, scikit-learn and pyRiemann before writing a helper.
- Keep one source of truth for labels, units and splits. Avoid wrappers, new
  flags or dependencies without a concrete caller. Leave unrelated cleanup out.
- Preserve validation, data provenance, cache compatibility and leakage checks.
  For label changes, verify the source codebook and an actual event table.
  For cache changes, compare a reused directory with a fresh run.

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
