#!/usr/bin/env bash
# Publish the raw Finlex downloads + manifest as the `finlex-raw` release asset. The scheduled update workflow
# restores them so it only fetches new amendments (data/ is git-ignored). Run once to seed; the workflow re-uploads.
set -euo pipefail
cd "$(dirname "$0")/.."
tar czf /tmp/finlex-raw.tar.gz data/finlex
ls -lh /tmp/finlex-raw.tar.gz
if gh release view data-snapshot >/dev/null 2>&1; then
  gh release upload data-snapshot /tmp/finlex-raw.tar.gz --clobber
else
  echo "run scripts/make_snapshot.sh first (creates the data-snapshot release)"; exit 1
fi
