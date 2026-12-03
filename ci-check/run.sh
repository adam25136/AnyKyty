#!/usr/bin/env bash
set -u
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 PYTHONUTF8=1
grep PRETTY_NAME /etc/os-release; python3 --version; git --version
git log -3 --format='%h %s'
run() { for t in tools/tests/test_sanitizer_report.py; do echo "-- $t"; python3 "$t" -v 2>&1 | grep -E '^(Ran |OK|FAILED)|\.\.\. (FAIL|ERROR)|Error:'; echo "exit ${PIPESTATUS[0]}"; done; }
echo "== with the change"; git ls-files -s -- .github/sanitizer-known-failures.txt | cut -c1-6,48-; run
git checkout HEAD~2 -- .github/sanitizer-known-failures.txt
echo "== without the change (HEAD~2)"; git ls-files -s -- .github/sanitizer-known-failures.txt | cut -c1-6,48-; run
git checkout HEAD -- .github/sanitizer-known-failures.txt
