# SpECTRE Code Review

**Arguments**: $ARGUMENTS
**Current branch**: !`git branch --show-current`

Perform a thorough code review of SpECTRE changes. Follow every step below
precisely. The full SpECTRE code rules reference (provide to review agents):
!`tail -n +5 .claude/rules/Cxx.md`

Each shell command runs in a new shell, so variables set in one command are
gone in the next. Where a step sets a shell variable that a later command
uses (e.g. `WORKTREE`), print its value and write the literal value into the
later commands.

## Step 1: Parse Arguments & Acquire Diff

Parse `$ARGUMENTS`:
- **Number present** (e.g. `1234`): PR mode. Fetch with:
  `gh pr diff <N> --repo sxs-collaboration/spectre` and
  `gh pr view <N> --repo sxs-collaboration/spectre --json
  title,body,headRefName,baseRefName,headRefOid`
  Then set up the review root as described in "PR mode: review root" below.
- **No number**: Local mode. Use `git diff develop...HEAD` for committed
  changes, plus `git diff` and `git diff --cached` for uncommitted changes. If
  no diff, fall back to `git diff HEAD~1`. The review root is the repository
  top level.
- **"clang-tidy" present**: Enable the clang-tidy step.
- **"coverage" present**: Enable the targeted code coverage step.

Save the diff. Extract the list of changed files categorized by type (C++
`.cpp/.hpp/.tpp`, Python `.py`, CMake `CMakeLists.txt`, other).

Create a task list tracking all review steps.

### PR mode: review root

The **review root** is the one source tree that all later steps read. It must
be at the PR head commit (`headRefOid`), so that files and line numbers match
the diff. Never stash, check out a branch, or otherwise change the main
checkout to get there.

- **In place**: if the main checkout is at the PR head and has no changes to
  tracked files, i.e. this succeeds:
  ```
  [ "$(git rev-parse HEAD)" = "<headRefOid>" ] &&
    [ -z "$(git status --porcelain --untracked-files=no)" ]
  ```
  then the review root is the repository top level. Do not create a worktree.
- **Worktree**: otherwise fetch the PR head and check it out, detached, in a
  git-ignored directory:
  ```
  git fetch https://github.com/sxs-collaboration/spectre.git pull/<N>/head
  ROOT=$(git rev-parse --show-toplevel)
  WORKTREE="$ROOT/build-review-pr-<N>"
  git worktree remove --force "$WORKTREE" 2>/dev/null
  git worktree prune
  git worktree add --detach "$WORKTREE" <headRefOid>
  echo "$WORKTREE"
  ```
  The `git worktree remove` clears a leftover of an earlier run that did not
  finish. If `git rev-parse FETCH_HEAD` is not `headRefOid` (the PR was pushed
  to in between), fetch the diff and PR data again and repeat, once. The
  review root is `$WORKTREE`. Remove it in Step 9, and also if a later step
  aborts the review: `git worktree remove --force "$WORKTREE"`.

Read, grep, and run tools on the changed files only under the review root. In
findings and in the report, give paths relative to the repository top level
(`src/...`), never with the worktree prefix.

## Step 2: Formatting Checks (run in parallel)

Run these on the files under the review root.

### C++ (clang-format)
For each changed C++ file:
1. Parse diff hunk headers (`@@ +START,COUNT @@`) to get changed line ranges
2. Expand each range by +/-4 lines (clamped to file bounds)
3. Run: `clang-format -style=file --lines=START:END [--lines=...] FILEPATH`
4. Diff against original. Collect any formatting differences.

### Python (black + isort)
For each changed `.py` file (excluding `external/`):
```
black --check --diff FILEPATH
isort --check-only --diff FILEPATH
```

## Step 3: CI Pre-Checks on Changed Files (run in parallel)

Check each changed file (under the review root) for issues that SpECTRE CI
(`tools/FileTestDefs.sh`, `tools/CheckFiles.sh`) will flag. Only check
lines/patterns introduced in the diff, not pre-existing issues.

**All files**: lines >80 chars (excluding URLs, NOLINT, #include, \snippet,
\image, \link, import); missing MIT license header; no final newline; tabs;
trailing whitespace; carriage returns

**C++ files (.cpp/.hpp/.tpp)**:
- Missing `#pragma once` in headers
- `#include <iostream>` -> use `Parallel/Printf/Printf.hpp`
- `#include <lrtslock.h>` -> use `<converse.h>`
- `std::enable_if` -> use `requires`
- `namespace _details` -> use `_detail`
- `struct TD;` / `class TD;` (debug artifacts)
- `.ckLocal()` -> `Parallel::local()`
- `.ckLocalBranch()` -> `Parallel::local_branch()`
- `return Py_None;` -> `Py_RETURN_NONE`
- Text after `/*!` on same line
- `Ls` abbreviation -> use `List`
- Doxygen (`///` or `/*!`) in `.cpp` files (only use `//` comments in cpp)
- Top-level `const` on value parameters in function declarations (`.hpp`) ->
  remove `const` from the declaration (keep in definition)
- TODO/FIXME comments (not allowed)

**Test files**:
- `TEST_CASE` instead of `SPECTRE_TEST_CASE`
- `Approx(` instead of `approx`

**CMake**: New C++ files in a directory must be listed in that directory's
CMakeLists.txt; removed files must be removed; entries should be alphabetical.

**LLM Comments**: Identify comments that seem like notes from a coding agent
during its thinking process.

### Include Order (C++ files in diff)
Verify:
1. (Tests) `"Framework/TestingFramework.hpp"` first, then blank line
2. (`.cpp` with `.hpp`) Corresponding `.hpp`, then blank line
3. STL/external `<headers>` alphabetical
4. Blank line
5. SpECTRE `"headers"` alphabetical

### Commit Messages (local mode only)
Check no commit starts with (case-insensitive): fixup, wip, fixme, deleteme,
rebaseme, testing, rebase.

## Step 4: Code Review (2 Parallel Agents)

Launch 2 parallel agents. Provide each with the full diff and the
SpECTRE code rules reference shown above. Give each the absolute path of the
review root and tell it to read and search source files only under that path
(the `src/...` and `tests/...` paths below are relative to it), and to report
paths relative to the repository top level. Give both this bar:
- Report only issues with a realistic failure scenario: a concrete input or
  usage that can actually occur in this project (e.g. the options in the
  input files under `tests/InputFiles/`, 1D/2D/3D instantiations, the
  supported bases, quadratures, and coordinate maps, points on an axis or at
  the origin of a coordinate system, running on several cores or nodes with
  migration and checkpoint/restart, CI runs of this repository) and what then
  goes wrong.
- A violation of the code rules reference is always a finding; it does not
  need a failure scenario.
- Other issues without a scenario (theoretical inputs, hypothetical misuse,
  unlikely combinations of external states) are not findings. List them, if
  at all, in one line each as edge cases.
- Do not aim for a number of findings: "no issues" is a valid result.

### Agent A: Style, Patterns & Idioms
Instructions for the agent:
- Check the diff against every rule in **Banned Patterns** and **Style Rules**
- Check for **Prefer-Library Patterns** (manual tensor loops that should use
  EagerMath)
- When you spot a suspicious pattern NOT in the checklist (e.g., a manual matrix
  operation, a loop that looks like it reimplements an existing utility), use
  `grep -r` in `src/DataStructures/Tensor/EagerMath/`, `src/DataStructures/`,
  `src/NumericalAlgorithms/`, or `src/Utilities/` to find an existing utility
- Only flag issues in lines that the diff introduces (not pre-existing code)
- For each finding: `file:line`, severity (`critical`/`important`/`suggestion`),
  the rule it violates or its realistic failure scenario, explanation

### Agent B: Bugs, Logic, Tests & Documentation
Instructions for the agent:
- Read each changed file in full (not just the diff) to understand surrounding
  context
- Look for: logic errors, off-by-one, uninitialized variables, NaN handling,
  race conditions, incorrect template instantiations, virtual inheritance issues
  (most-derived must init virtual bases)
- Check that new/changed public API in `.hpp` files has Doxygen documentation
- Check that new source files have corresponding tests (`src/Foo/Bar.hpp` ->
  `tests/Unit/Foo/Test_Bar.cpp`)
- Check that new `.cpp`/`.hpp` files are listed in their `CMakeLists.txt`
- Only flag issues introduced by the diff
- For each finding: `file:line`, severity, realistic failure scenario,
  explanation
- Check for potentially problematic floating point math like:
  - Catastrophic cancellation: subtraction of nearly-equal values
    (`a - b` where `a ~ b`).
  - Division by near-zero: a denominator that approaches zero for certain
    inputs (e.g., near coordinate boundaries, poles, or special points).
  - Naive summation of many terms: summing a long list of floating-point
    numbers accumulates round-off.
  - Unstable polynomial evaluation: monomial form
    (`a*x^3 + b*x^2 + c*x + d`), instead use Horner's method,
    `evaluate_polynomial()` from `src/Utilities/Math.hpp`
  - Numerically unstable quadratic formula: the standard formula
    `(-b +/- sqrt(b^2 - 4ac)) / 2a` loses precision.
  - Accumulation of terms with widely varying magnitudes: adding a tiny
    correction to a large value drops the correction entirely.
  - Make sure the code always uses `atan2` instead of `atan`, `log1p(x)` instead
    of `log(1+x)`, `expm1(x)` instead of `exp(x)-1`, `hypot(x,y)` instead of
    `sqrt(x*x+y*y)`.

## Step 5: clang-tidy (if requested, run in parallel)

If "clang-tidy" was in arguments:

In PR mode with a worktree review root, skip this step and report: "clang-tidy
skipped: it needs a build of the PR. Check out the PR
(`gh pr checkout <N>`), build, and re-run."

Otherwise:
1. Check for `build/compile_commands.json`. If missing, report that clang-tidy
   requires a configured build directory and skip.
2. For each changed `.cpp` file: `clang-tidy -p build/ FILEPATH 2>&1`
3. Filter output to only warnings on lines in the diff.

## Step 6: Code Coverage (if requested, run in parallel)

If "coverage" was in arguments:

In PR mode with a worktree review root, skip this step and report: "Coverage
skipped: it needs a build of the PR. Check out the PR
(`gh pr checkout <N>`), build, and re-run in local mode."

Otherwise read `references/coverage-steps.md` and follow those instructions
exactly.

## Step 7: Self-Review Prune

Combine the findings of Steps 3 and 4. The output of the tools in Steps 2, 5,
and 6 (clang-format, black, isort, clang-tidy, coverage) is not pruned; it
goes to the report as is. Review each finding and REMOVE only clear
non-issues:
- False positives (pattern match that isn't the actual flagged issue)
- Pre-existing issues not introduced by this diff, except missing includes
- Issues suppressed by `// NOLINT(...)` comments
- Exact duplicates between agents or between agents and formatting/CI checks
- Findings without a realistic failure scenario (rule violations excepted);
  keep them only as one-line edge cases

Assign each remaining finding a confidence score (0-100). Remove findings
below 50.

## Step 8: Verify Findings

The findings to verify are those of Step 3 and Step 4 that survived Step 7.
Output of tools (clang-format, black, isort, clang-tidy, coverage) is not
verified; it goes to the report as is. If there are no findings to verify,
skip this step.

Spawn one fresh agent using the same model that ran the review agents in Step 4
(do not select a cheaper or smaller model: a weaker critic prunes real issues
and keeps false positives). Provide it with:
- The SpECTRE code rules reference (from Step 1)
- The full diff, as given to the agents in Step 4
- The absolute path of the review root, with the same instructions as in
  Step 4: read and search source files only under that path, and report paths
  relative to the repository top level
- The findings to verify, each with `file:line`, severity, the rule it
  violates or its realistic failure scenario, and the explanation. Do not
  include the confidence scores of Step 7 or which step or agent produced a
  finding.
- The bar for findings from Step 4

Instructions for the agent:
- Try to refute each finding by reading the code. Do not judge a finding by
  how plausible it sounds.
- Only read and search. Do not build, run tests, edit files, or change the
  git state.
- For each finding, read the cited file at the cited line and as much of the
  surrounding code as needed to decide (callers, definitions of what is
  called, the tests). Check that:
  - the code at `file:line` is what the finding says it is, and the line is
    introduced by the diff;
  - for an issue with a failure scenario: the scenario can occur in this
    project. Look for what would prevent it, such as a check or `ASSERT`
    earlier in the function or in the callers, option parsing that rejects
    the input, or a type or template constraint that excludes the case;
  - for a violation of the code rules reference: the rule applies to this
    line. No failure scenario is needed;
  - for a suggestion to use an existing utility: the utility exists under
    the review root and does what the code needs.
- Return one verdict per finding, with the `file:line` of the code read that
  decides it and a one-line reason:
  - `CONFIRMED`: the code was read and the finding holds.
  - `REFUTED`: the cited code shows that the finding is wrong or that its
    scenario cannot occur.
  - `UNVERIFIED`: reading the code does not decide it (e.g. it would need a
    build or a run).
- Do not search for further issues. If an issue that is not in the list is
  noticed while reading, report it separately in the format of Step 4, with
  the `file:line` that shows it.

After receiving the verdicts:
- `CONFIRMED`: keep the finding at its severity.
- `REFUTED`: read the code the agent cites. If it shows what the agent
  claims, remove the finding. Otherwise treat the finding as `UNVERIFIED`.
- `UNVERIFIED`: downgrade the severity by one level (critical -> important ->
  suggestion; a suggestion stays a suggestion) and mark the finding
  "(unverified)" in the report.
- Issues the agent added: read the code yourself and add only those that
  hold and meet the bar of Step 4.

Keep the number of findings checked, confirmed, refuted, and unverified for
the report.

## Step 9: Final Report

Read `references/report-template.md` and present the report in that format.

If a worktree was created in Step 1, remove it now:
`git worktree remove --force "$WORKTREE"`.
