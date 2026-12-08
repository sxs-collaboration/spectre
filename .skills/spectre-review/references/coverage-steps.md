# Code Coverage Steps

These instructions are followed by the orchestrator when "coverage" was in
the review arguments. Execute all sub-steps below exactly as written.

These steps run in the main checkout, which is at the reviewed code: either
local mode, or PR mode with the PR head already checked out. Never stash or
check out another branch here.

### 6a. Prerequisites & Build Verification

1. Check `build/compile_commands.json` exists. If missing, skip with: "Coverage
   requires a configured build directory."
2. Check `build/CMakeCache.txt` for `COVERAGE:BOOL=ON`. If not found, skip with:
   "Build not compiled with -DCOVERAGE=ON. Rebuild with
   `cmake -DCOVERAGE=ON ..` to enable coverage."
3. Check `lcov` is available.
4. **Verify the gcov wrapper is functional.** For Clang builds,
   `build/llvm-gcov.sh` may contain `LLVM_COV_BIN-NOTFOUND` if `llvm-cov` was
   not found at CMake configure time. Check:
   ```bash
   grep "NOTFOUND" build/llvm-gcov.sh
   ```
   If found, locate the correct binary and fix the wrapper in-place:
   ```bash
   LLVM_VER=$(clang++ --version | grep -oP '\d+' | head -1)
   LLVM_COV=$(which llvm-cov-${LLVM_VER} 2>/dev/null || which llvm-cov)
   printf '#!/bin/bash\nexec %s gcov "$@"\n' "$LLVM_COV" > build/llvm-gcov.sh
   chmod +x build/llvm-gcov.sh
   ```
5. Determine the gcov tool and **always use its absolute path** to avoid lcov
   failing with "No such file or directory" when it resolves relative paths
   from a different working directory:
   - Clang: `GCOV=$(realpath build/llvm-gcov.sh)`
   - GNU: `GCOV=$(which gcov)`
6. **Verify objects are instrumented.** Pick one `.o` file for a changed source
   and check it has coverage symbols:
   ```bash
   nm <path/to/the_file.cpp.o> 2>/dev/null | grep -c "__llvm_gcov_ctr\|__gcov_"
   ```
   If the count is 0, objects were compiled before coverage was enabled —
   rebuild the relevant test targets:
   ```bash
   cmake --build build --target <TestTarget> -- -j$(nproc)
   ```
   Re-check instrumentation after the rebuild. If still 0, skip coverage with:
   "Objects lack coverage instrumentation even after rebuild. Check that the
   build was configured with -DCOVERAGE=ON before compiling."

### 6b. Map changed files to test targets
For each changed C++ file under `src/`:
1. Find the corresponding test directory: `src/A/B/C.hpp` -> `tests/Unit/A/B/`
2. Walk up directories reading `CMakeLists.txt` files for `set(LIBRARY
   "Test_...")` to find the test binary name. Test naming is NOT a simple
   transform (e.g., `Test_DomainCreators`, `Test_EllipticDG`, `Test_DgSubcell`),
   so CMakeLists.txt parsing is required.
3. Verify each binary exists in `build/bin/`. If not, build it: `cmake --build
   build --target <Target> -- -j$(nproc)`
4. If >5 unique test targets, ask the user before proceeding.

### 6c. Run tests and capture coverage
For each test target (using `$GCOV` absolute path from Step 6a):
```bash
lcov --gcov-tool $GCOV --directory build/ --zerocounters
build/bin/<TestTarget>
lcov --gcov-tool $GCOV --capture --rc lcov_branch_coverage=0 \
  --directory build/ --output-file /tmp/coverage_<TestTarget>.info
```
After the lcov capture, verify `.gcda` files were actually produced:
```bash
find build/ -name "*.gcda" | grep -q .
```
If no `.gcda` files are found, report:
> "No coverage data files (.gcda) generated. Possible causes: (1) objects were
> not compiled with --coverage (rebuild required after confirming
> -DCOVERAGE=ON), (2) test binary exited before writing data, (3) build
> directory path mismatch between compile and run."
Then skip remaining coverage steps (but still run Step 6e).

### 6d. Filter to changed lines only
1. Merge .info files: `lcov --add-tracefile ... --output-file
   /tmp/coverage_merged.info`
2. Extract only changed source files: `lcov --extract /tmp/coverage_merged.info
   '<abs-path-to-file>' ... -o /tmp/coverage_filtered.info`
3. Parse `DA:<line>,<count>` entries from the filtered .info file
4. Cross-reference with diff hunk headers: only report lines that are both NEW
   in the diff AND have execution_count == 0. **Use new-file line numbers from
   the diff** — these match the files on disk. Do not use base-branch line
   numbers, which are offset from the reviewed code.
5. Group uncovered lines into contiguous ranges

### 6e. Cleanup
Remove temporary .info files to avoid polluting subsequent builds:
```bash
rm -f /tmp/coverage_*.info /tmp/coverage_merged.info /tmp/coverage_filtered.info
```
