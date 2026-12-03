#!/usr/bin/env bash
set -u
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 PYTHONUTF8=1
base=HEAD~2
grep PRETTY_NAME /etc/os-release; python3 --version; git --version
git log -3 --format='%h %s'
one() { python3 "$1" -v > /tmp/out.txt 2>&1; rc=$?; grep -E '^(Ran |OK|FAILED)|bot_workflow_only|^AssertionError' /tmp/out.txt; echo "exit $rc"; }
echo "== with the change"; one tools/tests/test_pr_ready.py
layout=$(mktemp -d); mkdir -p "$layout/tools/tests" "$layout/.github/workflows"
cp tools/*.py "$layout/tools/"; cp tools/tests/test_pr_ready.py "$layout/tools/tests/"
for f in .github/workflows/*.yml; do case "$(basename "$f")" in anykyty.yml|offline-checks.yml|pr-ready-linux.yml) ;; *) cp "$f" "$layout/.github/workflows/";; esac; done
echo "== with the change, workflows without anykyty.yml and offline-checks.yml ($(ls "$layout/.github/workflows" | wc -l) files)"; (cd "$layout" && one tools/tests/test_pr_ready.py)
git checkout $base -- tools/tests/test_pr_ready.py
echo "== without the change (test_pr_ready.py from $(git rev-parse --short $base))"; one tools/tests/test_pr_ready.py
git checkout HEAD -- tools/tests/test_pr_ready.py
