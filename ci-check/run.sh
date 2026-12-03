#!/usr/bin/env bash
set -u
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 PYTHONUTF8=1
grep PRETTY_NAME /etc/os-release; python3 --version; git --version
git log -3 --format='%h %s'
run() { for t in tools/tests/test_tool_script_modes.py tools/tests/test_check_conventions_git.py; do echo "-- $t"; python3 "$t" -v 2>&1 | grep -E '^(Ran |OK|FAILED)|\.\.\. (FAIL|ERROR)|Error:'; echo "exit ${PIPESTATUS[0]}"; done; }
echo "== with the change"; git ls-files -s -- tools/frame-profile.py tools/kyty_pgo.py tools/stall-report.py | cut -c1-6,48-; run
git checkout HEAD~2 -- tools/frame-profile.py tools/kyty_pgo.py tools/stall-report.py
echo "== without the change (HEAD~2)"; git ls-files -s -- tools/frame-profile.py tools/kyty_pgo.py tools/stall-report.py | cut -c1-6,48-; run
git checkout HEAD -- tools/frame-profile.py tools/kyty_pgo.py tools/stall-report.py
