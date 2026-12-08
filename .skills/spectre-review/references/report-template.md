# Final Report Template

Present a clean report in the format below. Be brief and specific. No emojis.
Link to files and lines.

```
### SpECTRE Code Review

**Reviewing**: [PR #N: title | local changes on branch `name`]
**Files changed**: N (X C++, Y Python, Z CMake)
**Math & tests review**: [ran (papers fetched: ...; not readable: ...) |
skipped (no math or tests in the diff)]
[If findings were verified in Step 8:]
**Verification**: N findings checked, X confirmed, Y refuted, Z unverified

#### Formatting
[clang-format / black / isort changes, or "No formatting issues."]

#### Critical Issues
N. **Description** `file:line`
   Explanation and suggested fix.

#### Important Issues
N. **Description** `file:line`
   Explanation.

#### Suggestions
N. **Description** `file:line`
   Explanation.

[If any:]
#### Edge Cases (not acted on)
N. One line each, numbered.

#### CI Pre-Check Warnings
[Issues that CI will flag, or "None."]

[If clang-tidy ran, or was requested and skipped:]
#### clang-tidy
[Findings, "No issues.", or the reason it was skipped]

[If coverage ran, or was requested and skipped:]
#### Code Coverage (changed lines)
[Uncovered changed lines per file, "All changed lines are covered by tests.",
or the reason it was skipped]
[Files with no test target: "Coverage not checked: file1.cpp, file2.hpp (no test
target found)"]
```

Add "(unverified)" after the description of each finding that Step 8 could
not verify. Do not list refuted findings.

If no issues at all: "No issues found. Checked style, patterns, bugs,
formatting, and CI compliance." If Agent C ran, add "math against the
documentation, test quality," after "bugs,".
