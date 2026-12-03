#!/usr/bin/env bash
set -u
uname -sr; grep PRETTY_NAME /etc/os-release; python3 --version
git log -3 --format='%h %s'
for lib in zstd xxhash; do python3 -c "import ctypes.util,sys; print(sys.argv[1], ctypes.util.find_library(sys.argv[1]))" $lib; done
echo "== with the change"
python3 tools/tests/test_precache_store.py -v 2>&1; echo "test file exit $?"
echo "== without the change"
git show HEAD~2:tools/tests/test_precache_store.py > tools/tests/test_precache_store.py
python3 tools/tests/test_precache_store.py -v 2>&1; echo "test file exit $?"
git checkout -- tools/tests/test_precache_store.py
