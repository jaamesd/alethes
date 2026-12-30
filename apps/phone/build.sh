#!/bin/sh
# Build (or run a swift subcommand) with compiler noise reduced to unique errors and warnings.
cd "$(dirname "$0")/AlethesKit" || exit 1
swift "${@:-build}" 2>&1 | grep -E "error:|warning:|Build complete|passed|failed|✘" | grep -v "ld: warning" | sed -e 's/.*\/AlethesKit\/Sources\///' -e 's/\x1b\[[0-9;]*m//g' | cut -c1-260 | sort -u
