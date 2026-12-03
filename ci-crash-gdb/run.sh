#!/usr/bin/env bash
set -u
uname -sr; grep PRETTY_NAME /etc/os-release
gdb --version | head -1; g++ --version | head -1; python3 --version
git log -3 --format='%h %s'
base=$(git rev-parse HEAD~2)
echo "== changed script: test file"
python3 tools/tests/test_precache_crash_gdb.py -v 2>&1; echo "test file exit $?"
work=$(mktemp -d)
python3 - "$work/probe.cpp" <<'PY'
import importlib.util, sys
spec = importlib.util.spec_from_file_location("t", "tools/tests/test_precache_crash_gdb.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
open(sys.argv[1], "w").write(m.SOURCE)
PY
g++ -g -O0 -std=c++20 "$work/probe.cpp" -o "$work/probe"
git show "$base:tools/precache/crash_gdb.py" > "$work/crash_gdb_stock.py"
for script in tools/precache/crash_gdb.py "$work/crash_gdb_stock.py"; do
  for a in "" graphics plain exit; do
    env -u DEBUGINFOD_URLS timeout 60 gdb -q -nx -batch -x "$script" --args "$work/probe" $a > "$work/out.txt" 2>&1
    code=$?
    echo "$(basename "$script") arg '${a}': gdb exit $code; precook lines: $(grep -c '^\[precook-crash\]' "$work/out.txt")"
    grep '^\[precook-crash\]' "$work/out.txt"
  done
done
echo "== stock script: test file"
cp "$work/crash_gdb_stock.py" tools/precache/crash_gdb.py
python3 tools/tests/test_precache_crash_gdb.py -v 2>&1; echo "test file exit $?"
git checkout -- tools/precache/crash_gdb.py
