#!/usr/bin/env bash
set -u
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 PYTHONUTF8=1
base=HEAD~3
grep PRETTY_NAME /etc/os-release; python3 --version; git --version
git log -4 --format='%h %s'
python3 -c "import ctypes.util; print('xxhash', ctypes.util.find_library('xxhash'))"
python3 -c "import tkinter; print('tkinter', tkinter.TkVersion)" 2>&1 | tail -1
echo "DISPLAY=${DISPLAY:-unset}"
one() { echo "-- $1${2:+ with DISPLAY=$2}"; s=$(date +%s.%N); if [ -n "${2:-}" ]; then DISPLAY="$2" python3 "$1" -v > /tmp/out.txt 2>&1; else python3 "$1" -v > /tmp/out.txt 2>&1; fi; rc=$?; grep -E '^(Ran |OK|FAILED)|\.\.\. (FAIL|ERROR|skipped)|^[A-Za-z]+Error' /tmp/out.txt; echo "exit $rc, $(python3 -c "import sys; print(round(float(sys.argv[2]) - float(sys.argv[1]), 2))" "$s" "$(date +%s.%N)") s"; }
check() { echo "-- tools/check_test_registration.py --scripts"; python3 tools/check_test_registration.py --scripts; echo "exit $?"; }
echo "== with the change"; check
for t in tools/tests/test_frame_live.py tools/tests/test_graphics_effects.py tools/tests/test_kyty_residency_replay.py; do one "$t"; done
one tools/tests/test_frame_live.py :99
git checkout $base -- CMakeLists.txt tools/tests/test_frame_live.py
echo "== without the change (CMakeLists.txt and test_frame_live.py from $(git rev-parse --short $base))"; check
one tools/tests/test_frame_live.py :99
git checkout HEAD -- CMakeLists.txt tools/tests/test_frame_live.py
